"""Measure one local CPU configuration using fixed train and validation samples."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import resource
import statistics
import sys
import time

import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


HYPOTHESIS = "This email is a phishing attempt."
BASE_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
BASE_REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
VARIANTS = {"head_128": (128, False), "head_256": (256, False), "head_tail_256": (256, True)}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def sampled_rows(data_path, split, per_stratum, seed):
    selected = defaultdict(list)
    # Read only train and validation. Keep the held-out test rows out of the pilot.
    for row in pq.read_table(data_path, filters=[("split", "=", split)]).to_pylist():
        selected[(row["source"], row["label"])].append(row)
    rng = random.Random(seed)
    rows = []
    for key, candidates in sorted(selected.items()):
        if len(candidates) < per_stratum:
            raise ValueError(f"Not enough {split} rows in {key}")
        rows.extend(rng.sample(candidates, per_stratum))
    rng.shuffle(rows)
    return rows


def prepare_inputs(tokenizer, rows, max_tokens, keep_tail):
    hypothesis = tokenizer.encode(HYPOTHESIS, add_special_tokens=False)
    budget = max_tokens - len(hypothesis) - tokenizer.num_special_tokens_to_add(pair=True)
    tokenized = tokenizer(
        [f"{row['subject']}\n{row['body']}" for row in rows],
        add_special_tokens=False, verbose=False,
    )["input_ids"]
    inputs = []
    for row, tokens in zip(rows, tokenized):
        if len(tokens) > budget and keep_tail:
            head = int(budget * 0.65)
            trimmed = tokens[:head] + tokens[-(budget - head):]
        else:
            trimmed = tokens[:budget]
        ids = tokenizer.build_inputs_with_special_tokens(trimmed, hypothesis)
        assert len(ids) <= max_tokens
        inputs.append((row, ids, len(tokens) - len(trimmed)))
    return inputs


def batches(inputs, batch_size, pad_id):
    for start in range(0, len(inputs), batch_size):
        items = inputs[start:start + batch_size]
        width = max(len(ids) for _, ids, _ in items)
        tokens = [ids + [pad_id] * (width - len(ids)) for _, ids, _ in items]
        mask = [[1] * len(ids) + [0] * (width - len(ids)) for _, ids, _ in items]
        yield items, torch.tensor(tokens), torch.tensor(mask)


def evaluate(model, inputs, tokenizer, batch_size, label_ids):
    model.eval()
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode():
        for items, ids, mask in batches(inputs, batch_size, tokenizer.pad_token_id):
            logits = model(input_ids=ids, attention_mask=mask).logits
            scores = logits[:, label_ids].softmax(dim=-1)[:, 1].tolist()
            predictions.extend(scores)
    elapsed = time.perf_counter() - started
    truth = [row["label"] for row, _, _ in inputs]
    predictions_binary = [int(value >= 0.5) for value in predictions]
    tn = sum(a == b == 0 for a, b in zip(truth, predictions_binary))
    tp = sum(a == b == 1 for a, b in zip(truth, predictions_binary))
    fp = sum(a == 0 and b == 1 for a, b in zip(truth, predictions_binary))
    fn = sum(a == 1 and b == 0 for a, b in zip(truth, predictions_binary))
    metrics = {"accuracy": (tp + tn) / len(truth), "recall": tp / (tp + fn) if tp + fn else None,
               "false_positive_rate": fp / (fp + tn) if fp + tn else None, "inference_seconds": elapsed,
               "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}
    return metrics, predictions


def train(model, inputs, tokenizer, batch_size, label_ids, learning_rate):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    step_seconds, losses = [], []
    for samples, ids, mask in batches(inputs, batch_size, tokenizer.pad_token_id):
        started = time.perf_counter()
        targets = torch.tensor([label_ids[row["label"]] for row, _, _ in samples])
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, attention_mask=mask, labels=targets).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        step_seconds.append(time.perf_counter() - started)
    return losses, step_seconds


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def peak_memory_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--per-stratum", type=int, default=24)
    parser.add_argument("--seed", type=int, default=5160)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    args = parser.parse_args()
    if args.base_model != BASE_MODEL and args.base_revision == BASE_REVISION:
        parser.error("--base-revision is required for an alternate checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    max_tokens, keep_tail = VARIANTS[args.variant]
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train_rows = sampled_rows(args.data, "train", args.per_stratum, args.seed)
    validation_rows = sampled_rows(args.data, "validation", args.per_stratum, args.seed + 1)
    assert not {row["group_id"] for row in train_rows} & {row["group_id"] for row in validation_rows}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, dtype=torch.float32,
    )
    label_map = {label.lower(): value for label, value in model.config.label2id.items()}
    label_ids = [label_map["contradiction"], label_map["entailment"]]
    config = {
        "variant": args.variant, "max_tokens_per_pair": max_tokens, "hypothesis": HYPOTHESIS,
        "head_fraction_when_truncated": 0.65 if keep_tail else 1.0,
        "base_model": args.base_model, "base_revision": args.base_revision, "dtype": "float32",
        "base_weights_sha256": digest(args.model / "model.safetensors"), "dataset_sha256": digest(args.data),
        "seed": args.seed, "per_stratum": args.per_stratum, "batch_size": args.batch_size,
        "threads": args.threads, "learning_rate": args.learning_rate, "epochs": 1,
        "evaluation_threshold": 0.5, "label_mapping": label_map,
        "scoring": "softmax over contradiction and entailment logits; phishing score is entailment",
        "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "system": platform.platform(),
    }
    save_json(args.output / "config.json", config)
    save_json(args.output / "samples.json", {split: [
        {key: row[key] for key in ("email_id", "source_row", "source", "label", "group_id")} for row in rows
    ] for split, rows in (("train", train_rows), ("validation", validation_rows))})

    started = time.perf_counter()
    train_inputs = prepare_inputs(tokenizer, train_rows, max_tokens, keep_tail)
    val_inputs = prepare_inputs(tokenizer, validation_rows, max_tokens, keep_tail)
    tokenization_seconds = time.perf_counter() - started
    print(f"{args.variant}: {len(train_rows)} train, {len(validation_rows)} validation", flush=True)
    before, before_scores = evaluate(model, val_inputs, tokenizer, args.batch_size, label_ids)
    losses, timings = train(model, train_inputs, tokenizer, args.batch_size, label_ids, args.learning_rate)
    after, after_scores = evaluate(model, val_inputs, tokenizer, args.batch_size, label_ids)
    assert any(abs(a - b) > 1e-6 for a, b in zip(before_scores, after_scores))
    peak_mib = peak_memory_mib()
    save_json(args.output / "steps.json", [{"step": i, "loss": loss, "seconds": elapsed}
              for i, (loss, elapsed) in enumerate(zip(losses, timings), 1)])
    save_json(args.output / "validation_predictions.json", [
        {"email_id": row["email_id"], "source_row": row["source_row"], "source": row["source"],
         "label": row["label"], "truncated_tokens": removed,
         "score_before": a, "score_after": b}
        for (row, _, removed), a, b in zip(val_inputs, before_scores, after_scores)
    ])
    checkpoint = args.output / "checkpoint"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    reloaded = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    _, reload_scores = evaluate(reloaded, val_inputs[:args.batch_size], tokenizer, args.batch_size, label_ids)
    assert all(abs(a - b) <= 1e-6 for a, b in zip(after_scores[:args.batch_size], reload_scores))
    weights = checkpoint / "model.safetensors"
    metrics = {
        "variant": args.variant, "train_rows": len(train_rows), "validation_rows": len(validation_rows),
        "test_rows_used": 0, "tokenization_seconds": tokenization_seconds,
        "truncated_train_rows": sum(removed > 0 for _, _, removed in train_inputs),
        "truncated_validation_rows": sum(removed > 0 for _, _, removed in val_inputs),
        "train_seconds": sum(timings), "train_steps": len(timings),
        "median_step_seconds": statistics.median(timings), "peak_mib_before_save": peak_mib,
        "peak_mib_after_reload": peak_memory_mib(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "before": before, "after": after, "checkpoint_reloaded": True,
        "weights_mib": weights.stat().st_size / 1024**2, "weights_sha256": digest(weights),
    }
    save_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

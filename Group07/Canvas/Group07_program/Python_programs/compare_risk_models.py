"""Compare offline NLI checkpoints on the same MeAJOR validation samples."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


HYPOTHESIS = "This email is a phishing attempt."
MAX_TOKENS = 128
THREADS = 4
BATCH_SIZE = 4
FPR_LIMIT = 0.10


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def score_summary(rows):
    ranked = Counter()
    confusion = Counter()
    for row in rows:
        score, label = row["score"], row["label"]
        ranked[(score, label)] += 1
        confusion[(label, int(score >= 0.5))] += 1
    tn, fp, fn, tp = [confusion[key] for key in ((0, 0), (0, 1), (1, 0), (1, 1))]
    positives, negatives = tp + fn, tn + fp
    assert positives and negatives
    # All examples with equal scores cross a threshold together.
    count_pos = count_neg = 0
    auc = ap = 0.0
    best = {"threshold": None, "recall": 0.0, "false_positive_rate": 0.0, "tp": 0, "fp": 0}
    for score in sorted({score for score, _ in ranked}, reverse=True):
        pos, neg = ranked[score, 1], ranked[score, 0]
        auc += neg * (count_pos + pos / 2) / (positives * negatives)
        count_pos += pos
        count_neg += neg
        ap += pos / positives * count_pos / (count_pos + count_neg)
        if count_neg / negatives <= FPR_LIMIT and count_pos > best["tp"]:
            best = {"threshold": score, "recall": count_pos / positives,
                    "false_positive_rate": count_neg / negatives, "tp": count_pos, "fp": count_neg}
    return {"fixed_threshold": 0.5, "accuracy": (tp + tn) / len(rows), "recall": tp / positives,
            "false_positive_rate": fp / negatives, "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc_auc": auc, "average_precision": ap, "validation_operating_point": best,
            "operating_point_fpr_limit": FPR_LIMIT}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(THREADS)
    data = pq.read_table(args.data, filters=[("split", "=", "validation")]).to_pylist()
    assert len(data) == 630 and Counter(row["label"] for row in data) == {0: 315, 1: 315}
    assert all(row["split"] == "validation" for row in data)

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.weights, local_files_only=True, use_safetensors=True, dtype=torch.float32,
    ).eval()
    load_seconds = time.perf_counter() - started
    label_ids = {k.casefold(): v for k, v in model.config.label2id.items()}
    contradiction, entailment = label_ids["contradiction"], label_ids["entailment"]

    def predict(batch):
        texts = [f"{row['subject']}\n{row['body']}" for row in batch]
        encoded = tokenizer(texts, [HYPOTHESIS] * len(texts), truncation="only_first",
                            max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        started_forward = time.perf_counter()
        logits = model(**encoded).logits[:, [contradiction, entailment]]
        scores = logits.softmax(-1)[:, 1]
        assert scores.isfinite().all()
        return scores.tolist(), time.perf_counter() - started_forward

    print(f"{args.model}: loaded in {load_seconds:.2f}s; {len(data)} validation rows", flush=True)
    predictions = []
    forward_seconds = 0.0
    with torch.inference_mode():
        predict(data[:BATCH_SIZE])
        started = time.perf_counter()
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i:i + BATCH_SIZE]
            scores, duration = predict(batch)
            forward_seconds += duration
            predictions.extend({"email_id": row["email_id"], "source_row": row["source_row"],
                                "label": row["label"], "score": score} for row, score in zip(batch, scores))
        runtime_seconds = time.perf_counter() - started

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    weights = args.weights / "model.safetensors"
    report = {"model": args.model, "revision": args.revision, "rows": len(predictions),
              "split": "validation", "test_rows_used": 0, "dataset_sha256": sha256(args.data),
              "weights_mib": weights.stat().st_size / (1024 * 1024), "weights_sha256": sha256(weights),
              "parameter_count": sum(param.numel() for param in model.parameters()),
              "load_seconds": load_seconds, "total_inference_seconds": runtime_seconds,
              "forward_seconds": forward_seconds, "peak_mib_before_hashing": peak_mib,
              "warmup_rows_excluded_from_timing": BATCH_SIZE, "max_tokens": MAX_TOKENS,
              "cpu_threads": THREADS, "batch_size": BATCH_SIZE, "hypothesis": HYPOTHESIS,
              "label_mapping": label_ids, "torch": str(torch.__version__),
              "transformers": transformers.__version__, "system": platform.platform(),
              **score_summary(predictions)}
    for name, value in (("metrics.json", report), ("predictions.json", predictions)):
        (args.output / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

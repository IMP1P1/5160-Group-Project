"""Build a versioned English email subset and keep related templates in one split."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq


SOURCE_MD5 = "78e397ad8447bcdba5a98097921ba8bd"
SOURCE_URL = "https://zenodo.org/records/18471483"
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
TEMPLATE_SIMILARITY = 0.80
TOKEN_RE = re.compile(r"\[[a-z_]+\]|[a-z]+|\d+", flags=re.IGNORECASE)
SPACE = re.compile(r"\s+")
CONTACT_MASKS = (
    (re.compile(r"\b(?:https?://|hxxps?://|www\.)[^\s<>]+", re.IGNORECASE), "[URL]"),
    (re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"), "[EMAIL_ADDRESS]"),
    (re.compile(r"(?<!\w)(?:\+?\d[ ().-]*){9,}\d(?!\w)"), "[NUMBER]"),
)


def clean_text(value):
    """Normalize text and mask obvious direct contact details without accessing them."""
    text = unicodedata.normalize("NFKC", value or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc")
    for pattern, replacement in CONTACT_MASKS:
        text = pattern.sub(replacement, text)
    return text.strip()


def canonical(text):
    return SPACE.sub(" ", text.casefold()).strip()


def stable_id(subject, body):
    return hashlib.sha256(f"{canonical(subject)}\0{canonical(body)}".encode()).hexdigest()


def load_subset(path, per_stratum, rng):
    counts = Counter()
    records = {}
    conflicts = set()
    columns = ["subject", "body", "language", "source", "label"]
    source_file = pq.ParquetFile(path)
    for batch in source_file.iter_batches(batch_size=4096, columns=columns):
        for row in batch.to_pylist():
            source_row = counts["input_rows"]
            counts["input_rows"] += 1
            if row["label"] not in (0, 1) or not row["source"]:
                counts["invalid_label_or_source"] += 1
                continue
            languages = str(row["language"] or "").lower().split(";")
            if not all(code.strip() == "en" for code in languages):
                counts["excluded_non_english_metadata"] += 1
                continue
            subject, body = clean_text(row["subject"]), clean_text(row["body"])
            if not body:
                counts["empty_body"] += 1
                continue
            if re.search(r"\bhsbc\b", f"{subject}\n{body}", re.IGNORECASE):
                counts["excluded_hsbc_mentions"] += 1
                continue
            email_id = stable_id(subject, body)
            label = int(row["label"])
            if email_id in records:
                counts["exact_duplicate_extra_rows"] += 1
                if label != records[email_id]["label"]:
                    conflicts.add(email_id)
                continue
            records[email_id] = {
                "email_id": email_id, "subject": subject, "body": body,
                "source": row["source"], "label": label, "source_row": source_row,
            }

    strata = defaultdict(list)
    for email_id, row in records.items():
        if email_id not in conflicts:
            strata[(row["source"], row["label"])].append(row)
    counts["conflicting_exact_groups_removed"] = len(conflicts)
    counts["eligible_unique_rows"] = sum(map(len, strata.values()))
    subset = []
    available = {}
    for key, rows in sorted(strata.items()):
        available[f"{key[0]}:{key[1]}"] = len(rows)
        subset.extend(rng.sample(rows, min(per_stratum, len(rows))))
    return subset, counts, available


def template_shingles(row):
    tokens = TOKEN_RE.findall(f"{row['subject']}\n{row['body']}".casefold())
    tokens = ["[number]" if token.isdigit() else token for token in tokens]
    if len(tokens) < 5:
        return frozenset([tuple(tokens)]) if tokens else frozenset()
    if len(tokens) > 1200:
        tokens = tokens[:600] + tokens[-600:]
    return frozenset(zip(tokens, tokens[1:], tokens[2:]))


def group_templates(rows):
    """Find Jaccard matches using rare-first prefix indexing, then group transitively."""
    features = [template_shingles(row) for row in rows]
    frequencies = Counter(shingle for feature in features for shingle in feature)
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    index = defaultdict(list)
    matches = 0
    for i, feature in enumerate(features):
        if not feature:
            continue
        prefix_size = len(feature) - math.ceil(TEMPLATE_SIMILARITY * len(feature)) + 1
        prefix = sorted(feature, key=lambda value: (frequencies[value], value))[:prefix_size]
        candidates = {j for token in prefix for j in index[token]}
        for j in sorted(candidates):
            other = features[j]
            if min(len(feature), len(other)) / max(len(feature), len(other)) < TEMPLATE_SIMILARITY:
                continue
            common = len(feature & other)
            if common / (len(feature) + len(other) - common) >= TEMPLATE_SIMILARITY:
                a, b = root(i), root(j)
                parents[max(a, b)] = min(a, b)
                matches += 1
        for token in prefix:
            index[token].append(i)

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    return list(groups.values()), matches


def assign_splits(groups, rng):
    totals = Counter((row["source"], row["label"]) for group in groups for row in group)
    assigned = {split: Counter() for split in SPLIT_RATIOS}
    targets = {
        split: {key: ratio * total for key, total in totals.items()}
        for split, ratio in SPLIT_RATIOS.items()
    }
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    rows = []
    for group in groups:
        weights = Counter((row["source"], row["label"]) for row in group)

        def cost(split):
            return sum(
                ((assigned[split][key] + size - targets[split][key]) ** 2
                 - (assigned[split][key] - targets[split][key]) ** 2) / targets[split][key]
                for key, size in weights.items()
            )

        split = min(assigned, key=cost)
        group_id = min(row["email_id"] for row in group)
        assigned[split].update(weights)
        rows.extend(dict(row, group_id=group_id, split=split) for row in group)
    return sorted(rows, key=lambda row: (row["split"], row["email_id"])), assigned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-stratum", type=int, default=700)
    parser.add_argument("--seed", type=int, default=5160)
    args = parser.parse_args()
    with args.source.open("rb") as file:
        checksum = hashlib.file_digest(file, "md5").hexdigest()
    if checksum != SOURCE_MD5:
        raise ValueError("The input does not match the MeAJOR v2 Parquet release checksum")

    rng = random.Random(args.seed)
    subset, counts, available = load_subset(args.source, args.per_stratum, rng)
    groups, pair_matches = group_templates(subset)
    rows, assigned = assign_splits(groups, rng)
    assert len(rows) == len({row["email_id"] for row in rows})
    assert len({row["group_id"] for row in rows}) == len({(row["group_id"], row["split"]) for row in rows})
    assert all(assigned[split][key] for split in assigned for key in {(row["source"], row["label"]) for row in rows})
    args.output.mkdir(parents=True, exist_ok=False)
    data_path = args.output / "english_subset.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data_path, compression="zstd")
    with data_path.open("rb") as file:
        data_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "source_url": SOURCE_URL, "source_doi": "10.5281/zenodo.18471483", "source_version": "2.0",
        "source_md5": checksum, "source_row_basis": "zero-based row offset in the original Parquet file",
        "subset_sha256": data_sha256, "pyarrow_version": pa.__version__,
        "seed": args.seed, "sampling": "up to N rows per source and label", "per_stratum": args.per_stratum,
        "cleaning_counts": dict(counts), "available_by_stratum": available,
        "subset_rows": len(rows), "template_groups": len(groups),
        "multirow_template_groups": sum(len(group) > 1 for group in groups),
        "largest_group": max(map(len, groups)), "matching_pairs": pair_matches,
        "template_rule": {"representation": "word trigrams after number masking; head and tail for long emails",
                          "jaccard_minimum": TEMPLATE_SIMILARITY},
        "split_ratios": SPLIT_RATIOS,
        "split_counts": {split: {f"{source}:{label}": n for (source, label), n in sorted(stats.items())}
                         for split, stats in assigned.items()},
    }
    summary = json.dumps(report, indent=2, sort_keys=True)
    (args.output / "manifest.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

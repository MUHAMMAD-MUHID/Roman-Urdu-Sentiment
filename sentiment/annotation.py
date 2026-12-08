import csv
import json
import random
from pathlib import Path

from .dataset import SEED, load, split
from .text import LABELS, spreadsheet_text


def export(archive, output, per_label, include_challenge):
    corpus, challenge, _ = load(archive)
    _, sample = split(corpus, per_label)
    if include_challenge:
        sample.extend(challenge)
    random.Random(SEED).shuffle(sample)
    output.mkdir(parents=True, exist_ok=True)
    sheets = [output / name for name in ("annotator-a.csv", "annotator-b.csv")]
    if any(path.exists() for path in sheets):
        raise FileExistsError(f"Annotation sheets already exist in {output}; choose a new directory")
    for path in sheets:
        with path.open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=["id", "text", "label"])
            writer.writeheader()
            for row in sample:
                writer.writerow({"id": row["id"], "text": spreadsheet_text(row["text"]), "label": ""})
    return len(sample)


def read_labels(path):
    labels = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            label = row["label"].strip().lower()
            if not row["id"] or row["id"] in labels or label not in LABELS:
                raise ValueError(f"{path}: empty or duplicate ID, or invalid label on {row['id']!r}")
            labels[row["id"]] = label
    return labels


def agreement(first, second):
    left, right = read_labels(first), read_labels(second)
    if left.keys() != right.keys() or not left:
        raise ValueError("Both sheets must contain labels for the same nonempty set of IDs")
    matrix = {actual: dict.fromkeys(LABELS, 0) for actual in LABELS}
    for key in left:
        matrix[left[key]][right[key]] += 1
    n = len(left)
    observed = sum(matrix[label][label] for label in LABELS) / n
    expected = sum(sum(matrix[label].values()) * sum(matrix[other][label] for other in LABELS)
                   for label in LABELS) / n**2
    return {
        "items": n, "percent_agreement": round(100 * observed, 2),
        "cohens_kappa": round((observed - expected) / (1 - expected), 4) if expected < 1 else None,
        "confusion": matrix,
        "disagreements": [{"id": key, "annotator_a": left[key], "annotator_b": right[key]}
                          for key in left if left[key] != right[key]],
    }


def write_agreement(first, second, out, archive=None, annotators="human"):
    report = agreement(first, second)
    report["annotators"] = annotators
    if archive is not None:
        corpus, challenge, _ = load(archive)
        reference = {row["id"]: row["label"] for row in corpus}
        known_ids = reference.keys() | {row["id"] for row in challenge}
        comparisons = {}
        for name, path in (("annotator_a", first), ("annotator_b", second)):
            labels = read_labels(path)
            if labels.keys() - known_ids:
                raise ValueError(f"{path}: unknown IDs in annotation sheet")
            matched = labels.keys() & reference.keys()
            correct = sum(labels[key] == reference[key] for key in matched)
            comparisons[name] = {
                "items": len(matched),
                "matches": correct,
                "percent_agreement": round(100 * correct / len(matched), 2) if matched else None,
            }
        report["uci_source_comparison"] = comparisons
    result = json.dumps(report, indent=2)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result + "\n", encoding="utf-8")
    print(result)

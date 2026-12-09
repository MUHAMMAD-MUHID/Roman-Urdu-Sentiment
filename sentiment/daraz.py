"""Fourth labeled source: Daraz.pk product reviews, mostly English and code-mixed Roman Urdu.

Kaggle dataset `yrrebeere/daraz-code-mixed-product-reviews` (about 17,000 reviews labeled positive, neutral or
negative). Kaggle shows no license for it, so the file is never committed or redistributed: download it yourself
with the Kaggle CLI (see `download_help`) and keep it in data/raw/.

It fills a gap: the other corpora are Roman Urdu, so this is the only source for "English and mixed" text. A
balanced test slice is held out for benchmarking and the rest is used for training only. Any text that also
appears in UCI, the challenge set or the silver corpus is removed first, so no benchmark row can leak.
"""
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from . import silver
from .dataset import ROOT, load, split
from .text import LABELS, duplicate_key

SLUG = "yrrebeere/daraz-code-mixed-product-reviews"
PATH = ROOT / "data/raw/daraz.csv"
SHA256 = "971059e464e950da253472c14a58e802fd7d3a8e668c5cb3153f15b1b408d442"


def download_help():
    return (f"Daraz reviews not found at {PATH}. Download them with the Kaggle CLI, then copy the CSV there:\n"
            f"  kaggle datasets download -d {SLUG} --unzip -p data/raw/daraz\n"
            f"  copy data/raw/daraz/daraz-code-mixed-product-reviews.csv data/raw/daraz.csv")


def checksum(path=PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_daraz(path, blocked):
    """Cleaned Daraz rows plus counts. Conflicting duplicates are dropped, repeats collapsed, blocked texts removed."""
    counts = Counter()
    groups = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.DictReader(source), 1):
            counts["source_rows"] += 1
            text, label = (row.get("Reviews") or "").strip(), (row.get("Sentiments") or "").strip().lower()
            key = duplicate_key(text)
            if not key or label not in LABELS:
                counts["invalid_rows"] += 1
                continue
            groups[key].append({"id": f"daraz-{line:06}", "text": text, "label": label})
    rows = []
    for key, items in groups.items():
        if key in blocked:
            counts["shared_with_other_corpora_rows"] += len(items)
        elif len({item["label"] for item in items}) > 1:
            counts["conflicting_rows"] += len(items)
        else:
            counts["duplicate_rows"] += len(items) - 1
            rows.append(items[0])
    counts["retained_rows"] = len(rows)
    return rows, dict(counts)


def daraz_split(test_per_label=100, path=PATH, archive=None, silver_path=silver.PATH):
    """Training rows, a balanced test slice and the cleaning counts."""
    if not Path(path).is_file():
        raise SystemExit(download_help())
    if checksum(path) != SHA256:
        raise ValueError("The Daraz file does not match the pinned checksum, so the splits would change")
    corpus, challenge, _ = load(archive) if archive else load()
    silver_rows, _ = silver.load_silver(silver_path, archive)
    blocked = {duplicate_key(row["text"]) for rows in (corpus, challenge, silver_rows) for row in rows}
    rows, counts = load_daraz(path, blocked)
    train, test = split(rows, test_per_label)
    return train, test, counts

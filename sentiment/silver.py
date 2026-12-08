"""Second labeled source: the Inferencelab Roman Urdu corpus (Apache 2.0).

Its labels were produced with LLM assistance and agree with the UCI labels on only about 78% of
the rows the two share, so it is used as "silver" training data and never as the gold test set.
"""
import csv
import hashlib
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import ROOT, load, split
from .text import LABELS, duplicate_key

REVISION = "618f089f05bd0934a2261cb23a214d2a99692d9b"
URL = (f"https://huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus/resolve/{REVISION}/"
       "RomanUrdu_NLP_Sentiment-Corpus.csv")
SHA256 = "e7cb2ff9a976f58ad3d1e8936994530433cc98736071849cf7a7cc7f3564efbb"
PATH = ROOT / "data/raw/inferencelab.csv"


def download(path=PATH):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("The downloaded silver corpus does not match the pinned checksum")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    return path


def load_silver(path=PATH, archive=None):
    """Return cleaned silver rows plus cleaning counts.

    Rows are grouped by normalized text. Groups with conflicting labels are dropped, repeats are
    collapsed, and any text that also appears in UCI or in the challenge set is removed so the
    gold test sets cannot leak into training.
    """
    if not Path(path).is_file():
        raise SystemExit(f"Silver corpus not found at {path}. Run: python -m sentiment download --silver")
    corpus, challenge, _ = load(archive) if archive else load()
    blocked = {duplicate_key(row["text"]) for row in corpus} | {duplicate_key(row["text"]) for row in challenge}
    counts = Counter()
    groups = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.DictReader(source), 1):
            counts["source_rows"] += 1
            text, label = (row.get("message") or "").strip(), (row.get("label") or "").strip().lower()
            key = duplicate_key(text)
            if not key or label not in LABELS:
                counts["invalid_rows"] += 1
                continue
            groups[key].append({"id": f"silver-{line:06}", "text": text, "label": label})
    rows = []
    for key, items in groups.items():
        if key in blocked:
            counts["shared_with_gold_rows"] += len(items)
        elif len({item["label"] for item in items}) > 1:
            counts["conflicting_rows"] += len(items)
        else:
            counts["duplicate_rows"] += len(items) - 1
            rows.append(items[0])
    counts["retained_rows"] = len(rows)
    return rows, dict(counts)


def silver_split(test_per_label, path=PATH, archive=None):
    rows, counts = load_silver(path, archive)
    train, test = split(rows, test_per_label)
    return train, test, counts

import csv
import hashlib
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from .text import LABELS, duplicate_key

ROOT = Path(__file__).resolve().parents[1]
UCI_URL = "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip"
ARCHIVE = ROOT / "data/raw/uci458.zip"
CHALLENGE = ROOT / "data/challenge.jsonl"
SEED = 42


def load(archive=ARCHIVE):
    if not Path(archive).is_file():
        raise SystemExit(f"Dataset not found at {archive}. Run: python -m sentiment download")
    groups = defaultdict(list)
    counts = Counter()
    with ZipFile(archive) as zipped, zipped.open("Roman Urdu DataSet.csv") as raw:
        for line, row in enumerate(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig")), 1):
            counts["source_rows"] += 1
            if len(row) < 2:
                counts["invalid_rows"] += 1
                continue
            text, label = row[0].strip(), row[1].strip().lower()
            if label == "neative":
                label = "negative"
                counts["corrected_source_labels"] += 1
            key = duplicate_key(text)
            if not key or label not in LABELS:
                counts["invalid_rows"] += 1
                continue
            groups[key].append({"id": f"uci-{line:05}", "text": text, "label": label})
    challenge = []
    for line, record in enumerate(CHALLENGE.read_text(encoding="utf-8").splitlines(), 1):
        challenge.append({"id": f"challenge-{line:03}", **json.loads(record)})
    for row in challenge:
        counts["challenge_overlap_rows"] += len(groups.pop(duplicate_key(row["text"]), ()))
    corpus = []
    for rows in groups.values():
        if len({row["label"] for row in rows}) > 1:
            counts["conflicting_rows"] += len(rows)
            continue
        counts["duplicate_rows"] += len(rows) - 1
        corpus.append(rows[0])
    counts["retained_rows"] = len(corpus)
    return corpus, challenge, {
        **dict(counts), "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()
    }


def split(rows, test_per_label, train_limit_per_label=0):
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    rng = random.Random(SEED)
    train, test = [], []
    for label in LABELS:
        group = by_label[label]
        if len(group) <= test_per_label:
            raise ValueError(f"Need more {label!r} rows than the requested test size")
        rng.shuffle(group)
        test.extend(group[:test_per_label])
        available = group[test_per_label:]
        train.extend(available[:train_limit_per_label] if train_limit_per_label else available)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def download(path=ARCHIVE):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UCI_URL, timeout=45) as response:
            payload = response.read()
        with ZipFile(io.BytesIO(payload)) as zipped:
            if "Roman Urdu DataSet.csv" not in zipped.namelist():
                raise ValueError("Unexpected UCI archive contents")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    return path

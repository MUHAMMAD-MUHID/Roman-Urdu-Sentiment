"""Write the exact train and test splits used by `evaluate` as CSV files for GPU training elsewhere."""
import csv
import json
from pathlib import Path

from . import daraz, silver
from .dataset import SEED, load, split


def write(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["id", "text", "label"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in ("id", "text", "label")} for row in rows)


def export_training_data(args):
    corpus, challenge, _ = load(args.archive)
    train, test = split(corpus, args.test_per_label)
    silver_train, silver_test, _ = silver.silver_split(args.silver_test_per_label, args.silver, args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    parts = {"train_gold": train, "train_silver": silver_train, "test_uci": test,
             "test_challenge": challenge, "test_silver": silver_test}
    if args.daraz.is_file():  # English and code-mixed product reviews, kept private (no license shown)
        parts["train_daraz"], parts["test_daraz"], counts = daraz.daraz_split(
            args.daraz_test_per_label, args.daraz, args.archive, args.silver)
        print("daraz cleaning:", counts)
    else:
        print(daraz.download_help())
    for name, rows in parts.items():
        write(args.out / f"{name}.csv", rows)
    (args.out / "manifest.json").write_text(json.dumps(
        {"seed": SEED, "rows": {name: len(rows) for name, rows in parts.items()}}, indent=2) + "\n",
        encoding="utf-8")
    for name, rows in parts.items():
        print(f"{name:15} {len(rows):7,} rows")

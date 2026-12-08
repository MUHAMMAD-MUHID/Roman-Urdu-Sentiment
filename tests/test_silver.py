import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from sentiment import silver


class SilverTests(unittest.TestCase):
    def build(self, folder, uci_rows, silver_rows):
        archive = Path(folder) / "uci.zip"
        with ZipFile(archive, "w") as zipped:
            zipped.writestr("Roman Urdu DataSet.csv", "\n".join(f"{text},{label}" for text, label in uci_rows))
        path = Path(folder) / "silver.csv"
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["message", "label"])
            writer.writerows(silver_rows)
        return path, archive

    def test_cleaning_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            path, archive = self.build(folder, [("Service bht acha", "Positive")], [
                ("service bohat achha!", "Negative"),   # same text as a UCI row: removed
                ("Delivery late thi", "Negative"),
                ("delivery LATE thi", "Negative"),      # repeat: collapsed
                ("Packing theek hai", "Neutral"),
                ("packing theek hai", "Positive"),      # conflicting labels: dropped
                ("kuch bhi", "Mixed"),                  # invalid label
                ("", "Positive"),                       # empty text
            ])
            rows, counts = silver.load_silver(path, archive)
        self.assertEqual([row["text"] for row in rows], ["Delivery late thi"])
        self.assertEqual(counts["shared_with_gold_rows"], 1)
        self.assertEqual(counts["duplicate_rows"], 1)
        self.assertEqual(counts["conflicting_rows"], 2)
        self.assertEqual(counts["invalid_rows"], 2)
        self.assertEqual(counts["retained_rows"], 1)

    def test_ids_are_stable_and_prefixed(self):
        with tempfile.TemporaryDirectory() as folder:
            path, archive = self.build(folder, [("x y", "Positive")], [("pehli baat", "Neutral")])
            rows, _ = silver.load_silver(path, archive)
        self.assertEqual(rows[0]["id"], "silver-000001")


if __name__ == "__main__":
    unittest.main()

import csv
import tempfile
import unittest
from pathlib import Path

from sentiment import daraz
from sentiment.text import duplicate_key


class DarazTests(unittest.TestCase):
    def write(self, folder, rows):
        path = Path(folder) / "daraz.csv"
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["Sentiments", "Reviews"])
            writer.writerows(rows)
        return path

    def test_cleaning_drops_conflicts_repeats_invalid_and_blocked_texts(self):
        rows = [("positive", "Great product, fast delivery"), ("positive", "great product fast delivery!"),
                ("negative", "Broke after a day"), ("positive", "Broke after a day"),
                ("neutral", "Arrived as described"), ("angry", "Not a valid label"), ("positive", "   "),
                ("negative", "Already in the benchmark")]
        with tempfile.TemporaryDirectory() as folder:
            kept, counts = daraz.load_daraz(self.write(folder, rows), {duplicate_key("Already in the benchmark")})
        self.assertEqual(sorted(row["text"] for row in kept), ["Arrived as described", "Great product, fast delivery"])
        self.assertEqual(counts["conflicting_rows"], 2)
        self.assertEqual(counts["duplicate_rows"], 1)
        self.assertEqual(counts["invalid_rows"], 2)
        self.assertEqual(counts["shared_with_other_corpora_rows"], 1)
        self.assertTrue(all(row["id"].startswith("daraz-") for row in kept))

    def test_missing_file_explains_how_to_download_it(self):
        with self.assertRaises(SystemExit) as context:
            daraz.daraz_split(path=Path(tempfile.gettempdir()) / "no-such-daraz-file.csv")
        self.assertIn("kaggle datasets download", str(context.exception))


if __name__ == "__main__":
    unittest.main()

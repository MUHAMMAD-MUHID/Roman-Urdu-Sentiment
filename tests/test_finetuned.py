import csv
import tempfile
import unittest
from pathlib import Path

from sentiment import evaluate, modeling, scoring


def write_predictions(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["id", "spark", "transformer"])
        writer.writeheader()
        writer.writerows(rows)


class FinetunedTests(unittest.TestCase):
    def test_reused_predictions_follow_evaluation_order(self):
        evaluation = [{"id": "b"}, {"id": "a"}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.csv"
            write_predictions(path, [
                {"id": "a", "spark": "positive", "transformer": "neutral"},
                {"id": "b", "spark": "negative", "transformer": "positive"},
            ])
            result = evaluate.reused_predictions(path, evaluation)
        self.assertEqual(result["spark"], ["negative", "positive"])
        self.assertEqual(result["transformer"], ["positive", "neutral"])

    def test_reused_predictions_reject_missing_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.csv"
            write_predictions(path, [{"id": "a", "spark": "positive", "transformer": "neutral"}])
            with self.assertRaises(SystemExit):
                evaluate.reused_predictions(path, [{"id": "a"}, {"id": "missing"}])

    def test_finetuned_model_is_scored_one_text_at_a_time(self):
        # Quantized scores shift with batch composition, so the benchmark and the Playground must match.
        self.assertEqual(modeling.FINETUNED_BATCH, 1)

    def test_finetuned_is_a_known_method_and_needs_files_or_a_url(self):
        self.assertIn("finetuned", scoring.METHODS)
        with tempfile.TemporaryDirectory() as folder:
            original = (modeling.FINETUNED_DIR, modeling.FINETUNED_URL)
            modeling.FINETUNED_DIR, modeling.FINETUNED_URL = Path(folder), ""
            try:
                self.assertFalse(modeling.finetuned_ready())
                modeling.FINETUNED_URL = "https://example.invalid/model"
                self.assertTrue(modeling.finetuned_ready())
            finally:
                modeling.FINETUNED_DIR, modeling.FINETUNED_URL = original


if __name__ == "__main__":
    unittest.main()

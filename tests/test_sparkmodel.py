import tempfile
import unittest
from pathlib import Path

import numpy as np

from sentiment import sparkmodel
from sentiment.text import LABELS


class HashTests(unittest.TestCase):
    def test_reference_vectors(self):
        # Published MurmurHash3 x86 32 values with seed 0.
        self.assertEqual(sparkmodel.murmur3(b"", 0), 0)
        self.assertEqual(sparkmodel.murmur3(b"hello", 0), 613153351)
        self.assertEqual(sparkmodel.murmur3(b"The quick brown fox jumps over the lazy dog", 0), 0x2E4FF723)

    def test_result_is_signed_32_bit(self):
        for word in ("nahi", "bohat", "achhi", "عربی"):
            self.assertTrue(-(1 << 31) <= sparkmodel.murmur3(word.encode("utf-8")) < 1 << 31)


class ModelTests(unittest.TestCase):
    def model(self, weights):
        size = 1 << 8
        coefficients = np.zeros((3, size))
        for label, term in weights:
            coefficients[LABELS.index(label), sparkmodel.murmur3(term.encode()) % size] = 5
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            np.savez(path, num_features=np.int64(size), idf=np.ones(size), coefficients=coefficients,
                     intercepts=np.zeros(3))
            return sparkmodel.SparkLinearModel(path)

    def test_prediction_follows_weights(self):
        model = self.model([("positive", "achhi"), ("negative", "kharab")])
        self.assertEqual(model.predict("service achhi hai"), "positive")
        self.assertEqual(model.predict("service kharab hai"), "negative")

    def test_empty_features_use_the_intercept(self):
        model = self.model([])
        self.assertEqual(model.predict("!!!"), LABELS[0])

    def test_probabilities_sum_to_one(self):
        model = self.model([("positive", "achhi")])
        self.assertAlmostEqual(sum(model.probabilities("achhi").values()), 1.0)


if __name__ == "__main__":
    unittest.main()


class SparkAgreementTests(unittest.TestCase):
    """The exported weights must reproduce the labels Spark itself produced."""

    def test_challenge_predictions_match_spark(self):
        import csv

        root = Path(__file__).resolve().parents[1]
        predictions = root / "artifacts/evaluation/predictions.csv"
        for column, folder in (("spark", "spark-gold"), ("spark_silver", "spark-gold-plus-silver")):
            weights = root / "artifacts/models" / folder / "model.npz"
            if not (predictions.is_file() and weights.is_file()):
                self.skipTest("evaluation outputs are not present")
            model = sparkmodel.SparkLinearModel(weights)
            with predictions.open(encoding="utf-8-sig", newline="") as source:
                rows = [row for row in csv.DictReader(source) if row["set"] == "challenge" and row.get(column)]
            self.assertEqual(len(rows), 30)
            for row in rows:
                self.assertEqual(model.predict(row["text"]), row[column], row["id"])

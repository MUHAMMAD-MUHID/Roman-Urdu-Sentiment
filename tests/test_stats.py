import unittest

from sentiment import stats


class StatsTests(unittest.TestCase):
    def test_mcnemar_exact_values(self):
        gold = ["positive"] * 10
        first = ["positive"] * 8 + ["negative"] * 2
        second = ["positive"] * 2 + ["negative"] * 8
        result = stats.mcnemar(gold, first, second)
        self.assertEqual((result["first_only"], result["second_only"]), (6, 0))
        self.assertAlmostEqual(result["p"], 2 * (1 / 64), places=6)

    def test_mcnemar_identical_models(self):
        gold = ["positive", "negative"]
        self.assertEqual(stats.mcnemar(gold, gold, gold)["p"], 1.0)

    def test_bootstrap_brackets_the_estimate(self):
        gold = ["positive", "neutral", "negative"] * 40
        guess = [g if i % 3 else "neutral" for i, g in enumerate(gold)]
        result = stats.bootstrap(gold, guess, resamples=300)
        for metric in result.values():
            self.assertLessEqual(metric["low"], metric["value"])
            self.assertLessEqual(metric["value"], metric["high"])

    def test_perfect_predictions_have_zero_width(self):
        gold = ["positive", "neutral", "negative"] * 10
        accuracy = stats.bootstrap(gold, gold, resamples=100)["accuracy"]
        self.assertEqual((accuracy["low"], accuracy["high"]), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()

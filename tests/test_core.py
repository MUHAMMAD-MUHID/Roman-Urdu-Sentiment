"""Fast checks with no third-party packages: python -m unittest discover tests"""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from sentiment import annotation, evaluate, lexicon, stream
from sentiment.text import duplicate_key, normalize


class Message:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def value(self):
        return self.payload


class TextTests(unittest.TestCase):
    def test_spelling_aliases(self):
        self.assertEqual(normalize("bht nhi"), ("bohat", "nahi"))

    def test_duplicate_key_ignores_case_punctuation_and_spelling(self):
        self.assertEqual(duplicate_key("BHT acha!"), duplicate_key("bohat achha"))


class LexiconTests(unittest.TestCase):
    def test_polarity_and_negation(self):
        self.assertEqual(lexicon.predict("Service achhi hai"), "positive")
        self.assertEqual(lexicon.predict("Picture quality achi nahi hai."), "negative")
        self.assertEqual(lexicon.predict("Meeting 3 baje hai."), "neutral")

    def test_each_stage_keeps_the_previous_words(self):
        stages = list(lexicon.STAGES.values())
        for (positive, negative), (more_positive, more_negative) in zip(stages, stages[1:]):
            self.assertLess(positive, more_positive)
            self.assertLess(negative, more_negative)

    def test_no_word_has_both_polarities(self):
        self.assertFalse(lexicon.POSITIVE & lexicon.NEGATIVE)


class MetricTests(unittest.TestCase):
    def test_all_neutral_baseline(self):
        rows = [{"label": label, "m": "neutral"} for label in ("negative", "neutral", "positive")]
        score = evaluate.metrics(rows, "m")
        self.assertAlmostEqual(score["accuracy"], 1 / 3)
        self.assertAlmostEqual(score["macro_f1"], 1 / 6)


class AgreementTests(unittest.TestCase):
    def sheet(self, folder, name, labels):
        path = Path(folder) / name
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["id", "text", "label"])
            writer.writerows([index, "x", label] for index, label in enumerate(labels))
        return path

    def test_kappa(self):
        with tempfile.TemporaryDirectory() as folder:
            first = self.sheet(folder, "a.csv", ["positive", "positive", "negative", "negative"])
            second = self.sheet(folder, "b.csv", ["positive", "negative", "negative", "negative"])
            result = annotation.agreement(first, second)
        self.assertEqual(result["percent_agreement"], 75.0)
        self.assertEqual(result["cohens_kappa"], 0.5)
        self.assertEqual(len(result["disagreements"]), 1)

    def test_report_records_who_labeled(self):
        with tempfile.TemporaryDirectory() as folder:
            first = self.sheet(folder, "a.csv", ["positive", "negative"])
            second = self.sheet(folder, "b.csv", ["positive", "negative"])
            out = Path(folder) / "agreement.json"
            with contextlib.redirect_stdout(io.StringIO()):
                annotation.write_agreement(first, second, out, annotators="ai")
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["annotators"], "ai")

    def test_unfilled_sheet_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                annotation.read_labels(self.sheet(folder, "a.csv", [""]))


class StreamTests(unittest.TestCase):
    def test_process_keeps_event_id(self):
        result = stream.process(Message({"id": "e1", "text": "Delivery bht fast thi."}))
        self.assertEqual((result["id"], result["sentiment"]), ("e1", "positive"))

    def test_invalid_events_raise(self):
        for payload in ([], {"text": "hello"}, {"id": "e1", "text": "!!!"}):
            with self.assertRaises(ValueError):
                stream.process(Message(payload))


if __name__ == "__main__":
    unittest.main()

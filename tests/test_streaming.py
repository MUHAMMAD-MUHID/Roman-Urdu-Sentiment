import json
import unittest
from datetime import datetime, timezone

from sentiment import streaming


def row(offset, payload):
    value = payload if isinstance(payload, str) else json.dumps(payload)
    return {"value": value, "topic": "roman-urdu-text", "partition": 0, "offset": offset,
            "timestamp": datetime(2026, 12, 8, 10, 30, 45, tzinfo=timezone.utc)}


class SplitBatchTests(unittest.TestCase):
    def test_valid_invalid_and_metrics(self):
        events, invalid, metrics = streaming.split_batch([
            row(0, {"id": "a", "text": "Service achhi hai"}),
            row(1, {"id": "b", "text": "Picture quality achi nahi hai."}),
            row(2, "not json"),
            row(3, {"id": "c"}),
        ], ["lexicon"], "lexicon")
        self.assertEqual([event["id"] for event in events], ["a", "b"])
        self.assertEqual([event["sentiment"] for event in events], ["positive", "negative"])
        self.assertEqual(events[0]["normalized"], "service achhi hai")
        self.assertIsNone(events[0]["spark"])
        self.assertEqual({record["source"] for record in invalid}, {"roman-urdu-text:0:2", "roman-urdu-text:0:3"})
        self.assertEqual(sorted((m["label"], m["events"]) for m in metrics), [("negative", 1), ("positive", 1)])
        self.assertTrue(all(m["minute"].second == 0 for m in metrics))

    def test_empty_batch(self):
        self.assertEqual(streaming.split_batch([], ["lexicon"], "lexicon"), ([], [], []))


if __name__ == "__main__":
    unittest.main()


class SummaryTests(unittest.TestCase):
    def test_totals_and_latency(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            summary = streaming.Summary(Path(folder) / "summary.json")
            events, invalid, metrics = streaming.split_batch(
                [row(0, {"id": "a", "text": "Service achhi hai"}), row(1, "bad")], ["lexicon"], "lexicon")
            now = datetime(2026, 12, 8, 10, 30, 46, tzinfo=timezone.utc)
            summary.update(events, invalid, metrics, 0.5, now)
            summary.update([], [], [], 0.1, now)
            saved = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["events"], saved["invalid"], saved["batches"]), (1, 1, 2))
        self.assertEqual(saved["by_method"], {"lexicon": {"positive": 1}})
        self.assertEqual(saved["last_batch"]["events"], 0)
        self.assertEqual(sum(saved["per_minute"].values()), 1)

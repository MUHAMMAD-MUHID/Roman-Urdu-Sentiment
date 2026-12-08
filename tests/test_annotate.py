import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from sentiment import annotate


def make_sheet(folder, rows=3):
    path = Path(folder) / "annotator-a.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "text", "label"])
        for number in range(rows):
            writer.writerow([f"uci-{number}", f"Message {number}", ""])
        writer.writerow(["challenge-1", "'=SUM(A1)", ""])
    return path


class SheetTests(unittest.TestCase):
    def test_labels_persist_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            source, done = make_sheet(folder), Path(folder) / "done" / "annotator-a.csv"
            sheet = annotate.Sheet(source, done)
            self.assertEqual(sheet.set_label("uci-0", "positive"), {"done": 1, "total": 4})
            sheet.set_label("uci-1", "negative")
            resumed = annotate.Sheet(source, done)
            self.assertEqual(resumed.labels, {"uci-0": "positive", "uci-1": "negative"})
            resumed.set_label("uci-1", "")
            self.assertEqual(resumed.progress()["done"], 1)

    def test_rejects_unknown_ids_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            sheet = annotate.Sheet(make_sheet(folder), Path(folder) / "out.csv")
            with self.assertRaises(ValueError):
                sheet.set_label("nope", "positive")
            with self.assertRaises(ValueError):
                sheet.set_label("uci-0", "great")

    def test_spreadsheet_escape_is_hidden_on_screen_but_kept_in_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            sheet = annotate.Sheet(make_sheet(folder), Path(folder) / "out.csv")
            self.assertEqual(sheet.items()[-1]["text"], "=SUM(A1)")
            sheet.set_label("challenge-1", "neutral")
            saved = list(csv.DictReader((Path(folder) / "out.csv").open(encoding="utf-8-sig")))
            self.assertEqual(saved[-1]["text"], "'=SUM(A1)")

    def test_completed_file_works_with_the_agreement_command(self):
        from sentiment import annotation

        with tempfile.TemporaryDirectory() as folder:
            first = annotate.Sheet(make_sheet(folder), Path(folder) / "a.csv")
            second = annotate.Sheet(make_sheet(folder), Path(folder) / "b.csv")
            for sheet, labels in ((first, ["positive", "neutral", "negative", "neutral"]),
                                  (second, ["positive", "neutral", "positive", "neutral"])):
                for row, label in zip(sheet.rows, labels):
                    sheet.set_label(row["id"], label)
            result = annotation.agreement(Path(folder) / "a.csv", Path(folder) / "b.csv")
        self.assertEqual(result["percent_agreement"], 75.0)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.server = annotate.make_server("a", make_sheet(self.folder.name), Path(self.folder.name) / "out.csv", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def post(self, body):
        request = urllib.request.Request(self.base + "/api/label", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        return urllib.request.urlopen(request)

    def test_sheet_exposes_only_ids_and_text(self):
        data = json.load(urllib.request.urlopen(self.base + "/api/sheet"))
        self.assertEqual(set(data["items"][0]), {"id", "text"})
        self.assertEqual(data["total"], 4)

    def test_label_round_trip_and_download(self):
        self.assertEqual(json.load(self.post({"id": "uci-2", "label": "Negative"}))["done"], 1)
        body = urllib.request.urlopen(self.base + "/download.csv").read().decode("utf-8-sig")
        self.assertIn("uci-2,Message 2,negative", body)

    def test_bad_label_is_a_400(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"id": "uci-0", "label": "love"})
        self.assertEqual(caught.exception.code, 400)

    def test_nothing_else_is_served(self):
        for path in ("/api/benchmark", "/files/errors.csv", "/api/analyze"):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(self.base + path)
            self.assertEqual(caught.exception.code, 404)


if __name__ == "__main__":
    unittest.main()

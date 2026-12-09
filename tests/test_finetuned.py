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

    def test_gpu_summary_reads_every_later_round_and_keeps_the_scores_compact(self):
        import json

        score = {"n": 300, "accuracy": 0.75, "macro_f1": 0.74, "confusion": {"negative": {}}}
        run = {"checkpoint": "big", "batch_size": 16, "stages": [], "history": [], "train_seconds": 9,
               "test": {"uci": score}, "dev": {"uci": score}, "onnx_bytes": 1, "onnx_test": {"uci": {**score, "accuracy": 0.7}}}
        later = {"gpu": "T4", "seed": 42, "dev_rows": {"uci": 953}, "set_rows": {"daraz": 15011}, "runs": {"big": run},
                 "ensemble": {"test": {"uci": score}}}
        first = {"checkpoint": "c", "seed": 42, "batch_size": 16, "max_length": 128, "learning_rate": 1e-5,
                 "torch": "2", "gpu": "T4", "dev_rows": {}, "runs": {"gold": {
                     "train_rows": 1, "epochs": 1, "history": [], "train_seconds": 1, "onnx_bytes": 1, "test": {"uci": score}}}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results.json").write_text(json.dumps(first), encoding="utf-8")
            self.assertNotIn("scale", evaluate.gpu_summary(root))
            for name in ("improve", "scale"):
                (root / name).mkdir()
                (root / name / "results.json").write_text(json.dumps(later), encoding="utf-8")
            summary = evaluate.gpu_summary(root)
        for name in ("improve", "scale"):
            big = summary[name]["runs"]["big"]
            self.assertEqual(big["test_before_quantization"]["uci"], {"n": 300, "accuracy": 0.75, "macro_f1": 0.74})
            self.assertEqual(big["test_after_quantization"]["uci"]["accuracy"], 0.7)
            self.assertNotIn("confusion", big["test_before_quantization"]["uci"])
            self.assertEqual(summary[name]["ensemble_test_before_quantization"]["uci"]["accuracy"], 0.75)
        self.assertEqual(summary["scale"]["set_rows"], {"daraz": 15011})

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

    @unittest.skipUnless(all((modeling.FINETUNED_DIR / name).is_file() for name in modeling.FINETUNED_FILES),
                         "needs the fine-tuned model files in artifacts/models/xlmr-finetuned")
    def test_download_stays_in_memory_and_matches_the_local_folder(self):
        # On Vercel /tmp is small, so a model fetched from FINETUNED_URL must never be written to disk.
        import functools
        import http.server
        import threading

        rows = [{"text": "yeh film bohat zabardast thi"}, {"text": "bakwas service, paisay zaya"}]
        local = modeling.transformer_predictions(rows, 1, lambda: modeling.finetuned_session())
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        handler = functools.partial(Quiet, directory=str(modeling.FINETUNED_DIR))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        original = (modeling.FINETUNED_DIR, modeling.FINETUNED_URL, tempfile.tempdir)
        with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryDirectory() as scratch:
            modeling.FINETUNED_DIR = Path(empty)
            modeling.FINETUNED_URL = f"http://127.0.0.1:{server.server_port}"
            tempfile.tempdir = scratch  # any file the loader writes to the temp directory lands here
            modeling.finetuned_session.cache_clear()
            try:
                remote = modeling.transformer_predictions(rows, 1, lambda: modeling.finetuned_session())
            finally:
                modeling.FINETUNED_DIR, modeling.FINETUNED_URL, tempfile.tempdir = original
                modeling.finetuned_session.cache_clear()
                server.shutdown()
                server.server_close()
            self.assertEqual(list(Path(scratch).iterdir()), [], "the download must not touch the temp directory")
            self.assertEqual(list(Path(empty).iterdir()), [], "the download must not fill the model folder")
        self.assertEqual(remote, local)

    def test_stream_lake_keeps_a_column_for_every_method(self):
        # A method missing here is scored by the stream but silently dropped from the Parquet lake.
        from sentiment import streaming

        columns = {part.split()[0] for part in streaming.EVENT_SCHEMA.split(",")}
        self.assertLessEqual(set(scoring.METHODS), columns)


    def test_every_fine_tuned_benchmark_model_is_listed_everywhere(self):
        # A model missing from one of these lists is scored but not shown, or shown without statistics.
        import re

        from sentiment import stats

        web = Path(modeling.__file__).parent / "web" / "app.js"
        order = re.search(r"const modelOrder = \[(.*?)\];", web.read_text(encoding="utf-8"), re.S).group(1)
        listed = set(re.findall(r'"(\w+)"', order))
        for name in modeling.FINETUNED_DIRS:
            self.assertIn(name, stats.MODELS)
            self.assertIn(name, listed)


if __name__ == "__main__":
    unittest.main()

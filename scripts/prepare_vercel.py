"""Stage the hosted dashboard and its Python runtime in a fresh directory."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copy2, copytree


ROOT = Path(__file__).resolve().parents[1]


def copy_challenge_rows(name, destination, authored):
    with (ROOT / "artifacts/evaluation" / name).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        with destination.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows.fieldnames)
            writer.writeheader()
            for row in rows:
                if row["set"] == "challenge" and authored.get(row["id"]) == row["text"]:
                    writer.writerow(row)


def prepare(destination, finetuned_url=""):
    destination.mkdir(parents=True)
    copytree(ROOT / "sentiment", destination / "sentiment",
             ignore=lambda directory, names: set(names) & {"__pycache__", "web"})
    copytree(ROOT / "sentiment/web", destination / "public",
             ignore=lambda directory, names: {name for name in names if name.startswith("annotate.")})
    index = destination / "public/index.html"
    index.write_text(index.read_text(encoding="utf-8").replace(
        "Download all errors as CSV", "Download challenge errors as CSV",
    ), encoding="utf-8")
    evaluation = destination / "artifacts/evaluation"
    evaluation.mkdir(parents=True)
    authored = {
        f"challenge-{line:03}": json.loads(record)["text"]
        for line, record in enumerate((ROOT / "data/challenge.jsonl").read_text(encoding="utf-8").splitlines(), 1)
        if record.strip()
    }
    copy2(ROOT / "artifacts/evaluation/evaluation.json", evaluation)
    copy2(ROOT / "artifacts/evaluation/stats.json", evaluation)
    agreement = ROOT / "artifacts/annotation/agreement.json"
    if agreement.is_file():  # aggregate agreement only; the labeling sheets stay local
        (destination / "artifacts/annotation").mkdir(parents=True)
        copy2(agreement, destination / "artifacts/annotation")
    weights = destination / "artifacts/models/spark-gold-plus-silver"
    weights.mkdir(parents=True)
    copy2(ROOT / "artifacts/models/spark-gold-plus-silver/model.npz", weights)
    copy_challenge_rows("predictions.csv", evaluation / "predictions.csv", authored)
    errors = destination / "public/files"
    errors.mkdir()
    copy_challenge_rows("errors.csv", errors / "errors.csv", authored)

    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    inference = [line for line in requirements if not line.startswith(("pyspark==", "confluent-kafka=="))]
    (destination / "requirements.txt").write_text("\n".join(inference) + "\n", encoding="utf-8")
    (destination / ".python-version").write_text("3.12\n", encoding="utf-8")
    api = destination / "api"
    api.mkdir()
    # Where the fine-tuned XLM-R files (config.json, tokenizer.json, model_quantized.onnx) can be fetched.
    # Empty means the hosted site skips that method and shows its saved benchmark scores only.
    url_line = f'os.environ.setdefault("FINETUNED_URL", {finetuned_url!r})\n' if finetuned_url else ""
    (api / "analyze.py").write_text(
        'import os\n\n'
        'os.environ.setdefault("HF_HOME", "/tmp/sentiment-hf")\n' + url_line + '\n'
        'from sentiment.dashboard import DashboardHandler\n\n\n'
        'class handler(DashboardHandler):\n'
        '    def do_POST(self):\n'
        '        self.path = "/api/analyze"\n'
        '        super().do_POST()\n',
        encoding="utf-8",
    )
    (api / "benchmark.py").write_text(
        'from sentiment.dashboard import DashboardHandler\n\n\n'
        'class handler(DashboardHandler):\n'
        '    def do_GET(self):\n'
        '        self.path = "/api/benchmark"\n'
        '        super().do_GET()\n',
        encoding="utf-8",
    )
    (api / "methods.py").write_text(
        'import os\n\n' + url_line + '\n'
        'from sentiment.dashboard import DashboardHandler\n\n\n'
        'class handler(DashboardHandler):\n'
        '    def do_GET(self):\n'
        '        self.path = "/api/methods"\n'
        '        super().do_GET()\n',
        encoding="utf-8",
    )
    (api / "kafka.py").write_text(
        'from sentiment.dashboard import DashboardHandler\n\n\n'
        'class handler(DashboardHandler):\n'
        '    def do_GET(self):\n'
        '        self.json_response({"status": "hosted", "events": []})\n\n'
        '    def do_POST(self):\n'
        '        self.json_response({"error": "Use the local Kafka demo to publish."}, 503)\n',
        encoding="utf-8",
    )
    config = {
        "framework": None,
        "outputDirectory": "public",
        "functions": {
            "api/analyze.py": {"maxDuration": 60, "includeFiles": "artifacts/models/**"},
            "api/methods.py": {"includeFiles": "artifacts/models/**"},
            "api/benchmark.py": {"includeFiles": "artifacts/{evaluation,models,annotation}/**"},
        },
    }
    (destination / "vercel.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="a new directory for the deployment files")
    parser.add_argument("--finetuned-url", default="",
                        help="folder URL that serves the fine-tuned model files; enables that method on the hosted site")
    args = parser.parse_args()
    prepare(args.destination, args.finetuned_url.rstrip("/"))
    print(args.destination.resolve())

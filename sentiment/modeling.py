import json
import os
import sys
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from .dataset import ROOT
from .text import LABELS, features

CHECKPOINT = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
ONNX_CHECKPOINT = "onnx-community/twitter-xlm-roberta-base-sentiment-ONNX"
REVISION = "3112e85dea04f0019bf01282916588e3c9dd9bc8"
WEIGHTS = "onnx/model_quantized.onnx"


def spark_session():
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    context = (SparkSession.builder.master("local[2]").appName("RomanUrduSentiment")
               .config("spark.ui.enabled", "false")
               .config("spark.ui.showConsoleProgress", "false")
               .config("spark.sql.shuffle.partitions", "4").getOrCreate())
    context.sparkContext.setLogLevel("ERROR")
    return context


def spark_predictions(train: Sequence[dict], evaluation: Sequence[dict], save_to=None):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import HashingTF, IDF

    spark = spark_session()
    try:
        pipeline = Pipeline(stages=[
            HashingTF(inputCol="tokens", outputCol="tf", numFeatures=1 << 16),
            IDF(inputCol="tf", outputCol="features", minDocFreq=2),
            LogisticRegression(maxIter=35, regParam=0.05, family="multinomial"),
        ])
        # Spark reads the prepared features on the JVM, so local runners need no Python worker subprocesses.
        with tempfile.TemporaryDirectory(prefix="roman-urdu-spark-") as directory:
            training_path = Path(directory) / "train.jsonl"
            evaluation_path = Path(directory) / "evaluation.jsonl"
            with training_path.open("w", encoding="utf-8") as output:
                for row in train:
                    output.write(json.dumps({"tokens": features(row["text"]),
                                             "label": LABELS.index(row["label"])}) + "\n")
            with evaluation_path.open("w", encoding="utf-8") as output:
                for row in evaluation:
                    output.write(json.dumps({"id": row["id"], "tokens": features(row["text"])}) + "\n")
            train_df = spark.read.schema("tokens array<string>, label double").json(training_path.as_uri())
            evaluation_df = spark.read.schema("id string, tokens array<string>").json(evaluation_path.as_uri())
            fitted = pipeline.fit(train_df)
            if save_to is not None:
                fitted.write().overwrite().save(Path(save_to).resolve().as_uri())
                from . import sparkmodel

                sparkmodel.export(fitted, Path(save_to) / "model.npz")
            results = fitted.transform(evaluation_df).select("id", "prediction").collect()
        mapped = {row.id: LABELS[int(row.prediction)] for row in results}
        return [mapped[row["id"]] for row in evaluation]
    finally:
        spark.stop()


def export_spark_model(directory):
    """Write model.npz for a Spark pipeline that was saved earlier."""
    from pyspark.ml import PipelineModel

    from . import sparkmodel

    spark = spark_session()
    try:
        directory = Path(directory)
        return sparkmodel.export(PipelineModel.load(directory.resolve().as_uri()), directory / "model.npz")
    finally:
        spark.stop()


@lru_cache(maxsize=1)
def transformer_session():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    files = ["config.json", "tokenizer.json", WEIGHTS]
    cache_dir = None if os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE") else ROOT / "artifacts/hf/hub"
    download_options = {"revision": REVISION, "allow_patterns": files, "cache_dir": cache_dir}
    try:
        snapshot = Path(snapshot_download(ONNX_CHECKPOINT, local_files_only=True, **download_options))
    except LocalEntryNotFoundError:
        snapshot = None
    if snapshot is None or not all((snapshot / name).is_file() for name in files):
        snapshot = Path(snapshot_download(ONNX_CHECKPOINT, **download_options))
    return onnx_session(snapshot, WEIGHTS)


def onnx_session(snapshot, weights):
    """Tokenizer, ONNX session and label map for a folder holding config.json, tokenizer.json and the weights."""
    from tokenizers import Tokenizer

    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    return assemble_session(config, tokenizer, str(snapshot / weights))


def assemble_session(config, tokenizer, model):
    """Wire a tokenizer and an ONNX session; `model` is a file path or the bytes of the ONNX file."""
    import onnxruntime as ort

    label_map = {int(index): label.lower() for index, label in config["id2label"].items()}
    if set(label_map.values()) != set(LABELS):
        raise ValueError(f"Unexpected checkpoint labels: {label_map}")
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=config["pad_token_id"], pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    return tokenizer, session, label_map


FINETUNED_FILES = ("config.json", "tokenizer.json", "model_quantized.onnx")
FINETUNED_DIR = Path(os.environ.get("FINETUNED_MODEL", ROOT / "artifacts/models/xlmr-finetuned"))
FINETUNED_URL = os.environ.get("FINETUNED_URL", "").rstrip("/")
# The second fine-tuned model (UCI plus silver data) sits next to the first, for benchmarking.
FINETUNED_DIRS = {"transformer_ft": FINETUNED_DIR,
                  "transformer_ft_silver": FINETUNED_DIR.with_name(FINETUNED_DIR.name + "-silver"),
                  # XLM-R large, trained on silver then UCI (kaggle/improve). 562 MB, so benchmark only on Vercel.
                  "transformer_ft_large": FINETUNED_DIR.with_name(FINETUNED_DIR.name + "-large")}
# Dynamic INT8 quantization picks activation scales per batch, so labels shift slightly with batch
# size. Scoring one text at a time makes the benchmark match what the Playground returns.
FINETUNED_BATCH = 1


def finetuned_ready():
    return all((FINETUNED_DIR / name).is_file() for name in FINETUNED_FILES) or bool(FINETUNED_URL)


@lru_cache(maxsize=2)
def finetuned_session(folder=None):
    """An XLM-R copy fine-tuned on Kaggle. Use the local folder, else fetch it once from FINETUNED_URL.

    A download is kept in memory, never written to disk: Vercel's /tmp holds about 500 MB, which
    the zero-shot model's own download already mostly fills."""
    folder = Path(folder or FINETUNED_DIR)
    if all((folder / name).is_file() for name in FINETUNED_FILES):
        return onnx_session(folder, "model_quantized.onnx")
    if not FINETUNED_URL:
        raise FileNotFoundError(f"No fine-tuned model in {folder}. See kaggle/README.md.")
    import urllib.request

    from tokenizers import Tokenizer

    def fetch(name):
        with urllib.request.urlopen(f"{FINETUNED_URL}/{name}", timeout=120) as response:
            return response.read()

    config = json.loads(fetch("config.json"))
    tokenizer = Tokenizer.from_buffer(fetch("tokenizer.json"))
    return assemble_session(config, tokenizer, fetch("model_quantized.onnx"))


def transformer_predictions(rows, batch_size, session=None):
    import numpy as np

    tokenizer, model, label_map = (session or transformer_session)()
    predictions = []
    for start in range(0, len(rows), batch_size):
        texts = [row["text"] for row in rows[start:start + batch_size]]
        texts = [" ".join("@user" if word.startswith("@") else "http" if word.startswith("http")
                          else word for word in text.split()) for text in texts]
        encoded = tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.asarray([row.ids for row in encoded], dtype=np.int64),
            "attention_mask": np.asarray([row.attention_mask for row in encoded], dtype=np.int64),
        }
        logits, = model.run(["logits"], inputs)
        predictions.extend(label_map[index] for index in logits.argmax(axis=1))
    return predictions

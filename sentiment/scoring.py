"""One place that turns texts into labels, whichever method is asked for."""
import os
from functools import lru_cache
from pathlib import Path

from . import lexicon
from .dataset import ROOT

METHODS = ("lexicon", "spark", "transformer", "finetuned")
SPARK_MODEL = Path(os.environ.get("SPARK_MODEL", ROOT / "artifacts/models/spark-gold-plus-silver/model.npz"))


@lru_cache(maxsize=1)
def spark_model():
    from .sparkmodel import SparkLinearModel

    if not SPARK_MODEL.is_file():
        raise FileNotFoundError(f"No exported Spark model at {SPARK_MODEL}. Run `python -m sentiment export-model`.")
    return SparkLinearModel(SPARK_MODEL)


def available():
    """Methods that can run in this environment without extra setup."""
    names = ["lexicon"]
    if SPARK_MODEL.is_file():
        names.append("spark")
    try:
        import onnxruntime  # noqa: F401
        names.append("transformer")
        from .modeling import finetuned_ready

        if finetuned_ready():
            names.append("finetuned")
    except ImportError:
        pass
    return names


def classify(texts, method="lexicon", batch_size=16):
    texts = list(texts)
    if method == "lexicon":
        return [lexicon.predict(text) for text in texts]
    if method == "spark":
        model = spark_model()
        return [model.predict(text) for text in texts]
    if method == "transformer":
        from .modeling import transformer_predictions

        return transformer_predictions([{"text": text} for text in texts], batch_size)
    if method == "finetuned":
        from .modeling import finetuned_session, transformer_predictions

        from .modeling import FINETUNED_BATCH

        return transformer_predictions([{"text": text} for text in texts], FINETUNED_BATCH, finetuned_session)
    raise ValueError(f"Unknown method {method!r}")


def classify_all(texts, methods=None):
    texts = list(texts)
    return {method: classify(texts, method) for method in (methods or available())}

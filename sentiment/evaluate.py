import csv
import json
from collections import Counter, defaultdict

from . import lexicon
from .dataset import SEED, load, split
from .silver import silver_split
from .modeling import (CHECKPOINT, FINETUNED_BATCH, FINETUNED_DIRS, FINETUNED_FILES, ONNX_CHECKPOINT, REVISION,
                       finetuned_session, spark_predictions, transformer_predictions)
from .text import CONTRAST, LABELS, NEGATORS, normalize, spreadsheet_text, tokens

URDU_CUES = set("hai hain tha thi thay ka ke ki ko mein mera meri mujhe nahi aur se bohat".split())
ENGLISH_CUES = set(
    "delivery support refund quality battery screen product service performance customer update app "
    "software review movie online internet package looks happy time life country news film match team "
    "city police mobile government book phone thanks please download site hospital project chance "
    "result school business job company good bad best happy video comments vote election".split()
)


def metrics(rows, model):
    confusion = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    for row in rows:
        confusion[row["label"]][row[model]] += 1
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[other][label] for other in LABELS)
        per_class[label] = {
            "precision": tp / predicted if predicted else 0,
            "recall": tp / support if support else 0,
            "f1": 2 * tp / (predicted + support) if predicted + support else 0,
            "support": support,
        }
    return {
        "n": len(rows),
        "accuracy": sum(confusion[label][label] for label in LABELS) / len(rows),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(LABELS),
        "per_class": per_class, "confusion": confusion,
    }


def corpus_tags(text):
    normalized = normalize(text)
    words = set(normalized)
    tags = []
    if normalized != tokens(text):
        tags.append("spelling_variant")
    if words & NEGATORS:
        tags.append("negation")
    if words & CONTRAST:
        tags.append("contrast")
    if words & lexicon.POSITIVE and words & lexicon.NEGATIVE:
        tags.append("opposite_polarity_keywords")
    if words & URDU_CUES and words & ENGLISH_CUES:
        tags.append("possible_code_switch")
    return tags


def analysis(rows, models):
    slices = defaultdict(list)
    for row in rows:
        for tag in row["tags"]:
            slices[tag].append(row)
    return {
        "overall": {model: metrics(rows, model) for model in models},
        "slices": {
            tag: {
                "n": len(items),
                "models": {model: {"errors": sum(row[model] != row["label"] for row in items),
                                   **metrics(items, model)} for model in models},
            }
            for tag, items in sorted(slices.items())
        },
        "most_common_confusions": {
            model: [
                {"gold": gold, "predicted": pred, "n": n}
                for (gold, pred), n in Counter((r["label"], r[model]) for r in rows
                                             if r["label"] != r[model]).most_common()
            ]
            for model in models
        },
        "missed_by_every_model": sum(all(row[model] != row["label"] for model in models) for row in rows),
    }


FINETUNED = tuple(FINETUNED_DIRS)


def reused_predictions(path, evaluation):
    """Model columns from an earlier predictions.csv, so Spark and XLM-R need not be run again."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        old = {row["id"]: row for row in csv.DictReader(handle)}
    missing = [row["id"] for row in evaluation if row["id"] not in old]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} evaluation rows, for example {missing[0]}")
    columns = [name for name in ("spark", "spark_silver", "transformer") if name in next(iter(old.values()))]
    return {name: [old[row["id"]][name] for row in evaluation] for name in columns}


def score_summary(block):
    return {name: {key: score[key] for key in ("n", "accuracy", "macro_f1")} for name, score in block.items()}


def follow_up_summary(path):
    """Compact view of a later Kaggle round (kaggle/improve or kaggle/scale): per-run history, scores and the ensemble."""
    more = json.loads(path.read_text(encoding="utf-8"))
    runs = {}
    for name, run in more["runs"].items():
        runs[name] = {"checkpoint": run["checkpoint"], "batch_size": run["batch_size"], "stages": run["stages"],
                      "history": run["history"], "train_seconds": run["train_seconds"],
                      "onnx_bytes": run.get("onnx_bytes"), "test_before_quantization": score_summary(run["test"])}
        if "onnx_test" in run:
            runs[name]["test_after_quantization"] = score_summary(run["onnx_test"])
    summary = {"gpu": more["gpu"], "seed": more["seed"], "dev_rows": more["dev_rows"], "runs": runs,
               "ensemble_test_before_quantization": score_summary(more.get("ensemble", {}).get("test", {}))}
    if "set_rows" in more:
        summary["set_rows"] = more["set_rows"]
    return summary


def gpu_summary(folder):
    path = folder / "results.json"
    if not path.is_file():
        return None
    results = json.loads(path.read_text(encoding="utf-8"))
    keep = ("checkpoint", "seed", "batch_size", "max_length", "learning_rate", "torch", "gpu", "dev_rows")
    runs = {name: {**{key: run[key] for key in ("train_rows", "epochs", "history", "train_seconds", "onnx_bytes")},
                   "test_before_quantization": score_summary(run["test"])}
            for name, run in results["runs"].items()}
    summary = {**{key: results[key] for key in keep}, "runs": runs}
    # kaggle/improve: silver then UCI, base and large. kaggle/scale: Daraz added, XLM-R large and MuRIL large.
    for key, round_folder in (("improve", "improve"), ("scale", "scale")):
        follow_up = folder / round_folder / "results.json"
        if follow_up.is_file():
            summary[key] = follow_up_summary(follow_up)
    return summary


def evaluate(args):
    corpus, challenge, cleaning = load(args.archive)
    train, test = split(corpus, args.test_per_label, args.train_per_label or 0)
    evaluation = [
        {**row, "set": "uci", "tags": corpus_tags(row["text"])} for row in test
    ] + [{**row, "set": "challenge"} for row in challenge]
    silver_train = []
    if args.silver:
        silver_train, silver_test, cleaning["silver"] = silver_split(args.silver_test_per_label, args.silver, args.archive)
        evaluation += [{**row, "set": "silver", "tags": corpus_tags(row["text"])} for row in silver_test]
    set_names = ["uci", "challenge"] + (["silver"] if args.silver else [])
    predictions = {}
    if "lexicon" in args.models:
        predictions["lexicon"] = [lexicon.predict(row["text"]) for row in evaluation]
    if "spark" in args.models:
        print(f"Fitting Spark MLlib on {len(train):,} training records", flush=True)
        save = args.save_models
        predictions["spark"] = spark_predictions(train, evaluation, save / "spark-gold" if save else None)
        if args.silver:
            print(f"Fitting Spark MLlib on {len(train) + len(silver_train):,} gold and silver records", flush=True)
            predictions["spark_silver"] = spark_predictions(
                train + silver_train, evaluation, save / "spark-gold-plus-silver" if save else None)
    if "transformer" in args.models:
        print(f"Scoring {len(evaluation):,} records with multilingual XLM-R", flush=True)
        predictions["transformer"] = transformer_predictions(evaluation, args.batch_size)
    if args.reuse:
        for name, labels in reused_predictions(args.reuse, evaluation).items():
            predictions.setdefault(name, labels)
    if "finetuned" in args.models:
        for name, folder in FINETUNED_DIRS.items():
            if not all((folder / file).is_file() for file in FINETUNED_FILES):
                print(f"Skipping {name}: no model in {folder}", flush=True)
                continue
            print(f"Scoring {len(evaluation):,} records with {name} (one text at a time)", flush=True)
            predictions[name] = transformer_predictions(
                evaluation, FINETUNED_BATCH, lambda folder=folder: finetuned_session(folder))
    order = ["lexicon", "spark", "spark_silver", "transformer", *FINETUNED]
    predictions = {name: predictions[name] for name in order if name in predictions}
    for model, labels in predictions.items():
        for row, label in zip(evaluation, labels, strict=True):
            row[model] = label
    report = {
        "seed": SEED, "finetuning": gpu_summary(args.gpu_results) if args.gpu_results else None,
        "transformer_checkpoint": CHECKPOINT if "transformer" in predictions else None,
        "transformer_export": ONNX_CHECKPOINT if "transformer" in predictions else None,
        "transformer_revision": REVISION if "transformer" in predictions else None,
        "cleaning": cleaning, "train_counts": dict(Counter(row["label"] for row in train)),
        "silver_train_counts": dict(Counter(row["label"] for row in silver_train)) if args.silver else None,
        "sets": {
            name: analysis([row for row in evaluation if row["set"] == name], predictions)
            for name in set_names
        },
    }
    if "lexicon" in predictions:
        # Ablation: how much each vocabulary extension adds, with the same rules.
        report["lexicon_stages"] = {}
        for name in set_names:
            rows = [row for row in evaluation if row["set"] == name]
            report["lexicon_stages"][name] = {}
            for stage in lexicon.STAGES:
                staged = [{**row, "stage": lexicon.predict(row["text"], stage)} for row in rows]
                score = metrics(staged, "stage")
                report["lexicon_stages"][name][stage] = {
                    "accuracy": score["accuracy"], "macro_f1": score["macro_f1"]}
                print(f"{name:10} lexicon:{stage:18} accuracy={score['accuracy']:.3f} "
                      f"macro-F1={score['macro_f1']:.3f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = ["id", "set", "text", "label", "tags", *predictions]
    for filename, rows in (
        ("predictions.csv", evaluation),
        ("errors.csv", [row for row in evaluation if any(row[m] != row["label"] for m in predictions)]),
    ):
        with (args.out / filename).open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {**row, "text": spreadsheet_text(row["text"]), "tags": "|".join(row["tags"])}
                for row in rows
            )
    for name, summary in report["sets"].items():
        for model, score in summary["overall"].items():
            print(f"{name:10} {model:11} n={score['n']:3} accuracy={score['accuracy']:.3f} "
                  f"macro-F1={score['macro_f1']:.3f}", flush=True)

"""Uncertainty for the benchmark: bootstrap intervals and paired significance tests.

Reads artifacts/evaluation/predictions.csv, so it needs no Spark, Java or model downloads.
With only 300 UCI comments and 30 challenge examples, a score gap is often smaller than the
noise in the test set. These numbers say which gaps are real.
"""
import csv
import json
import math
import random
from pathlib import Path

from .text import LABELS

MODELS = ("lexicon", "spark", "spark_silver", "transformer", "transformer_ft", "transformer_ft_silver",
          "transformer_ft_large")
SETS = ("uci", "challenge", "silver")


def _scores(confusion):
    total = sum(map(sum, confusion))
    f1s = []
    for index in range(len(LABELS)):
        tp = confusion[index][index]
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        f1s.append(2 * tp / (support + predicted) if support + predicted else 0.0)
    return sum(confusion[i][i] for i in range(len(LABELS))) / total, sum(f1s) / len(f1s)


def bootstrap(gold, predicted, resamples=2000, seed=42, level=0.95):
    """Percentile intervals for accuracy and macro-F1 from resampling the test rows."""
    size = len(gold)
    pairs = [(LABELS.index(g), LABELS.index(p)) for g, p in zip(gold, predicted)]
    point = [[0] * 3 for _ in range(3)]
    for g, p in pairs:
        point[g][p] += 1
    rng = random.Random(seed)
    accuracies, f1s = [], []
    for _ in range(resamples):
        confusion = [[0] * 3 for _ in range(3)]
        for g, p in rng.choices(pairs, k=size):
            confusion[g][p] += 1
        accuracy, f1 = _scores(confusion)
        accuracies.append(accuracy)
        f1s.append(f1)
    tail = (1 - level) / 2

    def interval(values, estimate):
        values.sort()
        return {"value": estimate, "low": values[int(tail * resamples)], "high": values[int((1 - tail) * resamples) - 1]}

    accuracy, f1 = _scores(point)
    return {"accuracy": interval(accuracies, accuracy), "macro_f1": interval(f1s, f1)}


def mcnemar(gold, first, second):
    """Exact two-sided McNemar test on the rows where exactly one model is right."""
    first_only = sum(a == g and b != g for g, a, b in zip(gold, first, second))
    second_only = sum(b == g and a != g for g, a, b in zip(gold, first, second))
    n = first_only + second_only
    if n == 0:
        return {"first_only": 0, "second_only": 0, "p": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(first_only, second_only) + 1)) / 2 ** n
    return {"first_only": first_only, "second_only": second_only, "p": min(1.0, 2 * tail)}


def compute(predictions, resamples=2000):
    with Path(predictions).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    result = {"resamples": resamples, "level": 0.95, "seed": 42, "sets": {}}
    for name in SETS:
        subset = [row for row in rows if row["set"] == name]
        models = [m for m in MODELS if subset and all(row.get(m) in LABELS for row in subset)]
        if not models:
            continue
        gold = [row["label"] for row in subset]
        guesses = {m: [row[m] for row in subset] for m in models}
        result["sets"][name] = {
            "n": len(subset),
            "models": {m: bootstrap(gold, guesses[m], resamples) for m in models},
            "pairs": [{"first": a, "second": b, **mcnemar(gold, guesses[a], guesses[b])}
                      for i, a in enumerate(models) for b in models[i + 1:]],
        }
    return result


def write(args):
    out = Path(args.evaluation)
    result = compute(out / "predictions.csv", args.resamples)
    (out / "stats.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, block in result["sets"].items():
        print(f"{name} (n={block['n']})")
        for model, scores in block["models"].items():
            acc, f1 = scores["accuracy"], scores["macro_f1"]
            print(f"  {model:13} accuracy {acc['value']:.3f} [{acc['low']:.3f}, {acc['high']:.3f}]  "
                  f"macro-F1 {f1['value']:.3f} [{f1['low']:.3f}, {f1['high']:.3f}]")
        for pair in block["pairs"]:
            flag = "different" if pair["p"] < 0.05 else "not distinguishable"
            print(f"  {pair['first']} vs {pair['second']}: only first right {pair['first_only']}, "
                  f"only second right {pair['second_only']}, p={pair['p']:.3g} ({flag})")

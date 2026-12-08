"""Fine-tune the multilingual XLM-R sentiment model on Roman Urdu text (runs on a Kaggle GPU).

Input: the CSV splits written by `python -m sentiment export-training-data`, attached as a Kaggle dataset.
Two runs share the same UCI dev set (5% of the UCI training rows), which picks the best epoch:
  gold         fine-tuned on UCI training rows only
  gold_silver  fine-tuned on UCI plus the silver corpus
The test sets are never used for training or for choosing an epoch. Outputs go to /kaggle/working:
  results.json, predictions_<run>.csv, and <run>/ with config.json, tokenizer.json, model_quantized.onnx
"""
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

CHECKPOINT = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
SEED = 42
BATCH = 32
MAX_LEN = 128
LEARNING_RATE = 2e-5
RUNS = {"gold": {"epochs": 4, "silver": False}, "gold_silver": {"epochs": 2, "silver": True}}
LABELS = ("negative", "neutral", "positive")
OUT = Path("/kaggle/working")
DATA = next(Path("/kaggle/input").rglob("manifest.json")).parent


def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def clean(text):
    """Same input conventions as the zero-shot evaluation (model card: mentions and links)."""
    return " ".join("@user" if word.startswith("@") else "http" if word.startswith("http") else word
                    for word in text.split())


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scores(gold, predicted):
    confusion = {a: {b: 0 for b in LABELS} for a in LABELS}
    for g, p in zip(gold, predicted):
        confusion[g][p] += 1
    f1s = []
    for label in LABELS:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        guessed = sum(confusion[other][label] for other in LABELS)
        f1s.append(2 * tp / (support + guessed) if support + guessed else 0.0)
    return {"n": len(gold), "accuracy": sum(confusion[l][l] for l in LABELS) / len(gold),
            "macro_f1": sum(f1s) / 3, "confusion": confusion}


def predict(model, tokenizer, rows, device, batch=128):
    model.eval()
    out = []
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            enc = tokenizer([clean(rows[i]["text"]) for i in idx], padding=True, truncation=True,
                            max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits
            out.extend(zip(idx, logits.argmax(-1).tolist()))
    guesses = [None] * len(rows)
    for i, g in out:
        guesses[i] = g
    return guesses


def train(name, spec, train_rows, dev_rows, tokenizer, device, id2label):
    seed_everything()
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT).to(device)
    label2id = {label: index for index, label in id2label.items()}
    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    plain = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}],
                                  lr=LEARNING_RATE)
    steps_per_epoch = math.ceil(len(train_rows) / BATCH)
    total = steps_per_epoch * spec["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(SEED)
    history, best, best_state = [], -1.0, None
    started = time.time()
    for epoch in range(1, spec["epochs"] + 1):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        running = 0.0
        for step in range(steps_per_epoch):
            batch = [train_rows[i] for i in order[step * BATCH:(step + 1) * BATCH]]
            enc = tokenizer([clean(r["text"]) for r in batch], padding=True, truncation=True,
                            max_length=MAX_LEN, return_tensors="pt").to(device)
            labels = torch.tensor([label2id[r["label"]] for r in batch], device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**enc, labels=labels).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if (step + 1) % 200 == 0:
                print(f"[{name}] epoch {epoch} step {step + 1}/{steps_per_epoch} "
                      f"loss {running / (step + 1):.4f} elapsed {time.time() - started:.0f}s", flush=True)
        guesses = predict(model, tokenizer, dev_rows, device)
        dev = scores([r["label"] for r in dev_rows], [id2label[g] for g in guesses])
        history.append({"epoch": epoch, "train_loss": running / steps_per_epoch,
                        "dev_accuracy": dev["accuracy"], "dev_macro_f1": dev["macro_f1"]})
        print(f"[{name}] epoch {epoch}: dev accuracy {dev['accuracy']:.4f} macro-F1 {dev['macro_f1']:.4f}", flush=True)
        if dev["macro_f1"] > best:
            best = dev["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history[-1]["selected"] = True
    model.load_state_dict(best_state)
    return model, history, time.time() - started


def export_onnx(model, tokenizer, directory):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    directory.mkdir(parents=True, exist_ok=True)
    model = model.float().cpu().eval()
    sample = tokenizer(["Delivery bohot fast thi", "Picture quality achi nahi hai"], padding=True,
                       return_tensors="pt")
    full = directory / "model.onnx"
    torch.onnx.export(
        model, (sample["input_ids"], sample["attention_mask"]), str(full),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(str(full), str(directory / "model_quantized.onnx"), weight_type=QuantType.QInt8)
    full.unlink()
    for leftover in directory.glob("*.data"):
        leftover.unlink()
    tokenizer.save_pretrained(directory)
    model.config.save_pretrained(directory)


def onnx_predictions(directory, tokenizer, rows, id2label):
    import onnxruntime as ort

    session = ort.InferenceSession(str(directory / "model_quantized.onnx"), providers=["CPUExecutionProvider"])
    out = []
    for start in range(0, len(rows), 32):
        enc = tokenizer([clean(r["text"]) for r in rows[start:start + 32]], padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="np")
        logits, = session.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64),
                                           "attention_mask": enc["attention_mask"].astype(np.int64)})
        out.extend(id2label[i] for i in logits.argmax(1))
    return out


def main():
    assert torch.cuda.is_available(), "This script needs a GPU runtime"
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    config_labels = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT).config.id2label
    id2label = {int(i): label.lower() for i, label in config_labels.items()}
    assert set(id2label.values()) == set(LABELS), id2label
    gold, silver = read("train_gold"), read("train_silver")
    tests = {"uci": read("test_uci"), "challenge": read("test_challenge"), "silver": read("test_silver")}
    rng = random.Random(SEED)
    shuffled = gold[:]
    rng.shuffle(shuffled)
    cut = len(shuffled) // 20
    dev_rows, gold_train = shuffled[:cut], shuffled[cut:]
    print(f"gold train {len(gold_train):,}  dev {len(dev_rows):,}  silver {len(silver):,}", flush=True)
    results = {"checkpoint": CHECKPOINT, "seed": SEED, "batch_size": BATCH, "max_length": MAX_LEN,
               "learning_rate": LEARNING_RATE, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "dev_rows": len(dev_rows), "runs": {}}
    for name, spec in RUNS.items():
        rows = gold_train + (silver if spec["silver"] else [])
        model, history, seconds = train(name, spec, rows, dev_rows, tokenizer, device, id2label)
        record = {"train_rows": len(rows), "epochs": spec["epochs"], "history": history,
                  "train_seconds": round(seconds), "test": {}}
        torch_predictions = {}
        for set_name, test_rows in tests.items():
            guesses = [id2label[g] for g in predict(model, tokenizer, test_rows, device)]
            torch_predictions[set_name] = guesses
            record["test"][set_name] = scores([r["label"] for r in test_rows], guesses)
            print(f"[{name}] {set_name}: accuracy {record['test'][set_name]['accuracy']:.4f} "
                  f"macro-F1 {record['test'][set_name]['macro_f1']:.4f}", flush=True)
        export_onnx(model, tokenizer, OUT / name)
        size = (OUT / name / "model_quantized.onnx").stat().st_size
        # Score the quantized ONNX file that would be served, on the same items.
        record["onnx_bytes"] = size
        record["onnx_test"] = {}
        with (OUT / f"predictions_{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "set", "label", "torch", "onnx"])
            for set_name, test_rows in tests.items():
                served = onnx_predictions(OUT / name, tokenizer, test_rows, id2label)
                record["onnx_test"][set_name] = scores([r["label"] for r in test_rows], served)
                record["onnx_test"][set_name]["same_as_torch"] = sum(
                    a == b for a, b in zip(served, torch_predictions[set_name]))
                print(f"[{name}] ONNX {set_name}: accuracy {record['onnx_test'][set_name]['accuracy']:.4f} "
                      f"same as torch {record['onnx_test'][set_name]['same_as_torch']}/{len(test_rows)}", flush=True)
                for row, t, o in zip(test_rows, torch_predictions[set_name], served):
                    writer.writerow([row["id"], set_name, row["label"], t, o])
        results["runs"][name] = record
        del model
        torch.cuda.empty_cache()
        (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()

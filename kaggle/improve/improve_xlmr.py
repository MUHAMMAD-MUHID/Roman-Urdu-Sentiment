"""Second GPU experiment: do a staged schedule or a larger model beat the first fine-tuned XLM-R?

Same CSV splits and the same UCI dev set as `kaggle/finetune_xlmr.py` (5% of the UCI training rows, same seed),
so the numbers are comparable. The dev set is the only thing used to choose an epoch or a winner. The test sets
are scored once per run and never used for training or selection.

Why staged: the first mixed run is 82% silver text, and the silver corpus labels neutral differently from UCI.
Training on silver first and then on UCI alone lets the model learn from the large corpus and still finish on the
labelling style of the UCI test set.

Runs (declared before training, edit RUNS to change them):
  base_staged   cardiffnlp/twitter-xlm-roberta-base-sentiment, silver 1 epoch then UCI 3 epochs
  large_staged  xlm-roberta-large, same schedule, smaller batch and learning rate

Outputs in /kaggle/working: results.json, probs.npz (class probabilities for dev and every test set, in
negative/neutral/positive order), predictions_<run>.csv, and <run>/ with the quantized ONNX model when the
export works (a half-precision state dict is saved instead when it does not).
"""
import csv
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42
MAX_LEN = 128
LABELS = ("negative", "neutral", "positive")
DEFAULT_ID2LABEL = dict(enumerate(LABELS))
RUNS = {
    "base_staged": {"checkpoint": "cardiffnlp/twitter-xlm-roberta-base-sentiment", "batch": 32,
                    "stages": [("silver", 1, 2e-5), ("gold", 3, 1e-5)]},
    "large_staged": {"checkpoint": "xlm-roberta-large", "batch": 16,
                     "stages": [("silver", 1, 1e-5), ("gold", 3, 1e-5)]},
}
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


def label_map(checkpoint):
    """The checkpoint's own label order when it has one (the sentiment model), else negative/neutral/positive."""
    names = AutoConfig.from_pretrained(checkpoint).id2label
    mapped = {int(i): str(name).lower() for i, name in names.items()}
    return mapped if set(mapped.values()) == set(LABELS) else dict(DEFAULT_ID2LABEL)


def probabilities(model, tokenizer, rows, device, id2label, batch=64):
    """Softmax probabilities, columns in LABELS order."""
    model.eval()
    column = [next(i for i, name in id2label.items() if name == label) for label in LABELS]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    result = np.zeros((len(rows), 3), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            enc = tokenizer([clean(rows[i]["text"]) for i in idx], padding=True, truncation=True,
                            max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.float()
            result[idx] = torch.softmax(logits, dim=-1)[:, column].cpu().numpy()
    return result


def labels_of(probs):
    return [LABELS[i] for i in probs.argmax(1)]


def train(name, spec, sets, dev_rows, tokenizer, device, id2label):
    seed_everything()
    checkpoint = spec["checkpoint"]
    if checkpoint.startswith("cardiffnlp/"):
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, num_labels=3, id2label=id2label, label2id={v: k for k, v in id2label.items()})
    model.to(device)
    label2id = {label: index for index, label in id2label.items()}
    batch_size = spec["batch"]
    rng = random.Random(SEED)
    history, best, best_state = [], -1.0, None
    started = time.time()
    for stage, (source, epochs, lr) in enumerate(spec["stages"]):
        rows, last = sets[source], stage == len(spec["stages"]) - 1
        decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
        plain = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                       {"params": plain, "weight_decay": 0.0}], lr=lr)
        steps_per_epoch = math.ceil(len(rows) / batch_size)
        total = steps_per_epoch * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
        scaler = torch.amp.GradScaler("cuda")
        for epoch in range(1, epochs + 1):
            model.train()
            order = list(range(len(rows)))
            rng.shuffle(order)
            running = 0.0
            for step in range(steps_per_epoch):
                batch = [rows[i] for i in order[step * batch_size:(step + 1) * batch_size]]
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
                if (step + 1) % 400 == 0:
                    print(f"[{name}] {source} epoch {epoch} step {step + 1}/{steps_per_epoch} "
                          f"loss {running / (step + 1):.4f} elapsed {time.time() - started:.0f}s", flush=True)
            dev = scores([r["label"] for r in dev_rows],
                         labels_of(probabilities(model, tokenizer, dev_rows, device, id2label)))
            entry = {"stage": source, "epoch": epoch, "train_loss": running / steps_per_epoch,
                     "dev_accuracy": dev["accuracy"], "dev_macro_f1": dev["macro_f1"]}
            history.append(entry)
            print(f"[{name}] {source} epoch {epoch}: dev accuracy {dev['accuracy']:.4f} "
                  f"macro-F1 {dev['macro_f1']:.4f}", flush=True)
            if last and dev["macro_f1"] > best:
                best = dev["macro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                for earlier in history:
                    earlier.pop("selected", None)
                entry["selected"] = True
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
    # The INT8 result is far below 2 GB, so it is written as one file. Only the float export may need
    # external data (the large model), and those leftovers are removed below.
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
    gold, silver = read("train_gold"), read("train_silver")
    tests = {"uci": read("test_uci"), "challenge": read("test_challenge"), "silver": read("test_silver")}
    rng = random.Random(SEED)
    shuffled = gold[:]
    rng.shuffle(shuffled)
    cut = len(shuffled) // 20
    dev_rows, gold_train = shuffled[:cut], shuffled[cut:]
    sets = {"gold": gold_train, "silver": silver}
    print(f"gold train {len(gold_train):,}  dev {len(dev_rows):,}  silver {len(silver):,}", flush=True)
    results = {"seed": SEED, "max_length": MAX_LEN, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "dev_rows": len(dev_rows), "specs": RUNS, "runs": {}}
    all_probs = {}
    for name, spec in RUNS.items():
        tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"])
        id2label = label_map(spec["checkpoint"])
        model, history, seconds = train(name, spec, sets, dev_rows, tokenizer, device, id2label)
        record = {"checkpoint": spec["checkpoint"], "batch_size": spec["batch"], "stages": spec["stages"],
                  "history": history, "train_seconds": round(seconds), "test": {}}
        probs = {"dev": probabilities(model, tokenizer, dev_rows, device, id2label)}
        record["dev"] = scores([r["label"] for r in dev_rows], labels_of(probs["dev"]))
        for set_name, test_rows in tests.items():
            probs[set_name] = probabilities(model, tokenizer, test_rows, device, id2label)
            record["test"][set_name] = scores([r["label"] for r in test_rows], labels_of(probs[set_name]))
            print(f"[{name}] {set_name}: accuracy {record['test'][set_name]['accuracy']:.4f} "
                  f"macro-F1 {record['test'][set_name]['macro_f1']:.4f}", flush=True)
        all_probs[name] = probs
        np.savez_compressed(OUT / "probs.npz", **{f"{run}__{key}": value
                                                 for run, group in all_probs.items() for key, value in group.items()})
        served = {}
        try:
            export_onnx(model, tokenizer, OUT / name)
            record["onnx_bytes"] = (OUT / name / "model_quantized.onnx").stat().st_size
            record["onnx_test"] = {}
            for set_name, test_rows in tests.items():
                served[set_name] = onnx_predictions(OUT / name, tokenizer, test_rows, id2label)
                record["onnx_test"][set_name] = scores([r["label"] for r in test_rows], served[set_name])
                print(f"[{name}] ONNX {set_name}: accuracy {record['onnx_test'][set_name]['accuracy']:.4f}",
                      flush=True)
        except Exception as error:  # keep the trained weights when only the export fails
            record["onnx_error"] = repr(error)[:300]
            print(f"[{name}] ONNX export failed: {error!r}", flush=True)
            (OUT / name).mkdir(parents=True, exist_ok=True)
            torch.save({k: v.half() for k, v in model.state_dict().items()}, OUT / name / "state_dict_fp16.pt")
            model.config.save_pretrained(OUT / name)
            tokenizer.save_pretrained(OUT / name)
        with (OUT / f"predictions_{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "set", "label", "torch", "onnx"])
            for set_name, test_rows in tests.items():
                guesses = labels_of(probs[set_name])
                other = served.get(set_name) or [""] * len(test_rows)
                for row, t, o in zip(test_rows, guesses, other):
                    writer.writerow([row["id"], set_name, row["label"], t, o])
        results["runs"][name] = record
        del model
        torch.cuda.empty_cache()
        (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if len(all_probs) > 1:
        mean = {key: np.mean([group[key] for group in all_probs.values()], axis=0)
                for key in next(iter(all_probs.values()))}
        ensemble = {"members": list(all_probs), "dev": scores([r["label"] for r in dev_rows], labels_of(mean["dev"])),
                    "test": {s: scores([r["label"] for r in rows], labels_of(mean[s])) for s, rows in tests.items()}}
        results["ensemble"] = ensemble
        for set_name in tests:
            print(f"[ensemble] {set_name}: accuracy {ensemble['test'][set_name]['accuracy']:.4f} "
                  f"macro-F1 {ensemble['test'][set_name]['macro_f1']:.4f}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()

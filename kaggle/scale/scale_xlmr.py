"""Third GPU round: more data (Daraz English and code-mixed reviews), more epochs, and two large models.

Same CSV splits and the same UCI dev set as the earlier rounds (5% of the UCI training rows, seed 42), plus a Daraz
dev set (5% of the Daraz training rows). The two dev sets are the ONLY things used to choose an epoch or a winner:
the score is the mean of the two dev macro-F1 values. The four test sets (UCI, challenge, silver, Daraz) are scored
once per run and never used for training or selection.

Schedule (declared before training, edit RUNS to change it):
  stage 1  silver + all Daraz training rows, 1 epoch   (learn from the large corpora)
  stage 2  UCI gold + a class-balanced slice of Daraz, 4 epochs   (finish on the UCI labeling style)
Daraz is 59% positive, so stage 2 uses a balanced slice to keep it from pulling UCI predictions toward positive.

Runs:
  xlmr_large   xlm-roberta-large
  muril_large  google/muril-large-cased (pretrained on Indian languages, including transliterated text)
A run that fails (for example a download error) is recorded and the others still run.

Outputs in /kaggle/working: results.json, probs.npz, predictions_<run>.csv and <run>/ with the quantized ONNX model
(a half-precision state dict is saved instead when the export fails).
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
DARAZ_PER_CLASS_IN_STAGE_2 = 2300
RUNS = {
    "xlmr_large": {"checkpoint": "xlm-roberta-large", "batch": 16,
                   "stages": [(("silver", "daraz"), 1, 1e-5), (("gold", "daraz_balanced"), 4, 1e-5)]},
    "muril_large": {"checkpoint": "google/muril-large-cased", "batch": 16,
                    "stages": [(("silver", "daraz"), 1, 2e-5), (("gold", "daraz_balanced"), 4, 1e-5)]},
}
OUT = Path("/kaggle/working")
DATA = next(Path("/kaggle/input").rglob("manifest.json")).parent
KEEP = {"model_quantized.onnx"}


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


def dev_score(model, tokenizer, devs, device, id2label):
    """Mean macro-F1 over the dev sets, plus each one."""
    parts = {name: scores([r["label"] for r in rows], labels_of(probabilities(model, tokenizer, rows, device, id2label)))
             for name, rows in devs.items()}
    return sum(p["macro_f1"] for p in parts.values()) / len(parts), parts


def train(name, spec, sets, devs, tokenizer, device, id2label):
    seed_everything()
    checkpoint = spec["checkpoint"]
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=3, id2label=id2label, label2id={v: k for k, v in id2label.items()}).to(device)
    label2id = {label: index for index, label in id2label.items()}
    batch_size = spec["batch"]
    rng = random.Random(SEED)
    history, best, best_state = [], -1.0, None
    started = time.time()
    for stage, (sources, epochs, lr) in enumerate(spec["stages"]):
        rows = [row for source in sources for row in sets[source]]
        last = stage == len(spec["stages"]) - 1
        decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
        plain = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                       {"params": plain, "weight_decay": 0.0}], lr=lr)
        steps_per_epoch = math.ceil(len(rows) / batch_size)
        total = steps_per_epoch * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
        scaler = torch.amp.GradScaler("cuda")
        print(f"[{name}] stage {stage + 1}: {'+'.join(sources)}, {len(rows):,} rows, {epochs} epoch(s), lr {lr}", flush=True)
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
                if (step + 1) % 500 == 0:
                    print(f"[{name}] stage {stage + 1} epoch {epoch} step {step + 1}/{steps_per_epoch} "
                          f"loss {running / (step + 1):.4f} elapsed {time.time() - started:.0f}s", flush=True)
            mean, parts = dev_score(model, tokenizer, devs, device, id2label)
            entry = {"stage": stage + 1, "epoch": epoch, "train_loss": running / steps_per_epoch,
                     "dev_mean_macro_f1": mean, **{f"dev_{k}_accuracy": v["accuracy"] for k, v in parts.items()},
                     **{f"dev_{k}_macro_f1": v["macro_f1"] for k, v in parts.items()}}
            history.append(entry)
            print(f"[{name}] stage {stage + 1} epoch {epoch}: dev mean macro-F1 {mean:.4f} "
                  + " ".join(f"{k} acc {v['accuracy']:.4f} F1 {v['macro_f1']:.4f}" for k, v in parts.items()), flush=True)
            if last and mean > best:
                best = mean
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
    quantize_dynamic(str(full), str(directory / "model_quantized.onnx"), weight_type=QuantType.QInt8)
    for leftover in directory.iterdir():  # the float export of a large model leaves hundreds of tensor files
        if leftover.name not in KEEP:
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


def balanced_slice(rows, per_class, seed=SEED):
    rng = random.Random(seed)
    picked = []
    for label in LABELS:
        group = [r for r in rows if r["label"] == label]
        rng.shuffle(group)
        picked += group[:per_class]
    return picked


def main():
    assert torch.cuda.is_available(), "This script needs a GPU runtime"
    device = torch.device("cuda")
    gold, silver, daraz = read("train_gold"), read("train_silver"), read("train_daraz")
    tests = {"uci": read("test_uci"), "challenge": read("test_challenge"), "silver": read("test_silver"),
             "daraz": read("test_daraz")}
    shuffled = gold[:]
    random.Random(SEED).shuffle(shuffled)
    cut = len(shuffled) // 20
    uci_dev, gold_train = shuffled[:cut], shuffled[cut:]
    shuffled = daraz[:]
    random.Random(SEED).shuffle(shuffled)
    cut = len(shuffled) // 20
    daraz_dev, daraz_train = shuffled[:cut], shuffled[cut:]
    devs = {"uci": uci_dev, "daraz": daraz_dev}
    sets = {"gold": gold_train, "silver": silver, "daraz": daraz_train,
            "daraz_balanced": balanced_slice(daraz_train, DARAZ_PER_CLASS_IN_STAGE_2)}
    print({name: len(rows) for name, rows in {**sets, "uci_dev": uci_dev, "daraz_dev": daraz_dev}.items()}, flush=True)
    results = {"seed": SEED, "max_length": MAX_LEN, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
               "dev_rows": {k: len(v) for k, v in devs.items()}, "set_rows": {k: len(v) for k, v in sets.items()},
               "specs": RUNS, "runs": {}, "failed": {}}
    all_probs = {}
    for name, spec in RUNS.items():
        try:
            tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"])
            id2label = label_map(spec["checkpoint"])
            model, history, seconds = train(name, spec, sets, devs, tokenizer, device, id2label)
        except Exception as error:  # a failed download or an out-of-memory run must not lose the others
            results["failed"][name] = repr(error)[:400]
            print(f"[{name}] FAILED: {error!r}", flush=True)
            torch.cuda.empty_cache()
            (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        record = {"checkpoint": spec["checkpoint"], "batch_size": spec["batch"], "stages": spec["stages"],
                  "history": history, "train_seconds": round(seconds), "test": {}}
        probs = {f"dev_{k}": probabilities(model, tokenizer, rows, device, id2label) for k, rows in devs.items()}
        record["dev"] = {k: scores([r["label"] for r in devs[k]], labels_of(probs[f"dev_{k}"])) for k in devs}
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
                print(f"[{name}] ONNX {set_name}: accuracy {record['onnx_test'][set_name]['accuracy']:.4f}", flush=True)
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
        dev_parts = {k: scores([r["label"] for r in devs[k]], labels_of(mean[f"dev_{k}"])) for k in devs}
        results["ensemble"] = {
            "members": list(all_probs), "dev": dev_parts,
            "dev_mean_macro_f1": sum(p["macro_f1"] for p in dev_parts.values()) / len(dev_parts),
            "test": {s: scores([r["label"] for r in rows], labels_of(mean[s])) for s, rows in tests.items()}}
        for set_name in tests:
            print(f"[ensemble] {set_name}: accuracy {results['ensemble']['test'][set_name]['accuracy']:.4f} "
                  f"macro-F1 {results['ensemble']['test'][set_name]['macro_f1']:.4f}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()

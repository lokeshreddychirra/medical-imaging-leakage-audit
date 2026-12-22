"""Run the selected Hugging Face image classifiers on fixed evaluation sets.

For each model: download to data/hf_cache (removed again after the run), load with
transformers (trust_remote_code=False; models that need remote code are not run),
predict every image of its task's evaluation sets (original image files from
code/export_eval_originals.py), map model labels and dataset labels to one task label
space, and save per-image predictions plus a summary row.

Output: results/hf_eval/preds/<model>.csv, results/hf_eval/summary.csv (appended per model),
        results/hf_eval/run_log.jsonl
Run: python -I -X utf8 code/hf_eval.py [model_id ...]   (no ids = all selected models)
"""
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "hf_cache"
os.environ["HF_HOME"] = str(CACHE)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

OUT = ROOT / "results" / "hf_eval"
(OUT / "preds").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(3)

EVAL_SETS = {
    "brain_tumour_mri": ["brain_nickparvar_kaggle"],
    "alzheimer_mri": ["alzheimer_kaggle_hf"],
    "pneumonia_cxr": ["kermany_pneumonia", "covid_radiography"],
    "skin_lesion": ["ham10000"],
    "malaria_cells": ["malaria_nlm"],
}
NEEDS_REMOTE_CODE = {"ianpan/pneumonia-cxr"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


# ---- dataset label -> task label ----
def ds_label(task, dataset, label, model_id):
    n = norm(label)
    if task == "brain_tumour_mri":
        return label  # glioma, meningioma, notumor, pituitary
    if task == "alzheimer_mri":
        return n  # milddemented, moderatedemented, nondemented, verymilddemented
    if task == "pneumonia_cxr":
        if dataset == "covid_radiography":
            return {"normal": "NORMAL", "lungopacity": "PNEUMONIA"}[n]
        return "PNEUMONIA" if label.startswith("PNEUMONIA") else "NORMAL"
    if task == "malaria_cells":
        return label  # Parasitized, Uninfected
    if task == "skin_lesion":
        if model_id == "UnipaPolitoUnimore/vit-large-patch32-384-melanoma":
            return {"mel": "mel", "nv": "nv", "bkl": "bkl"}.get(label)  # 3-class model: other classes excluded
        if model_id == "oscar2525mv/melanoma-isic2019-multiclass":
            return {"mel": "melanoma", "bcc": "carcinoma", "akiec": "carcinoma"}.get(label, "benign")
        return label  # akiec bcc bkl df mel nv vasc
    raise ValueError(task)


# ---- model label -> task label ----
def model_label(task, model_id, lab):
    n = norm(lab)
    if task == "brain_tumour_mri":
        for k, v in (("glioma", "glioma"), ("mening", "meningioma"), ("pituitary", "pituitary"), ("notumor", "notumor")):
            if k in n:
                return v
    if task == "alzheimer_mri":
        return n
    if task == "pneumonia_cxr":
        return {"normal": "NORMAL", "pneumonia": "PNEUMONIA", "0": "NORMAL", "1": "PNEUMONIA"}[n]
    if task == "malaria_cells":
        return {"parasitized": "Parasitized", "uninfected": "Uninfected", "paludisme": "Parasitized", "sain": "Uninfected"}[n]
    if task == "skin_lesion":
        if model_id == "oscar2525mv/melanoma-isic2019-multiclass":
            return {"benin": "benign", "melanome": "melanoma", "carcinome": "carcinoma"}[n]
        table = {"akiec": "akiec", "ak": "akiec", "actinickeratoses": "akiec", "actinickeratosis": "akiec",
                 "scc": "akiec", "squamouscellcarcinoma": "akiec",
                 "bcc": "bcc", "basalcellcarcinoma": "bcc",
                 "bkl": "bkl", "benignkeratosislikelesions": "bkl", "benignkeratosis": "bkl", "seborrheickeratosis": "bkl",
                 "df": "df", "dermatofibroma": "df",
                 "mel": "mel", "melanoma": "mel",
                 "nv": "nv", "melanocyticnevi": "nv", "melanocyticnevus": "nv", "nevus": "nv",
                 "vasc": "vasc", "vascularlesions": "vasc", "vascularlesion": "vasc"}
        return table[n]
    raise ValueError((task, model_id, lab))


def load(model_id):
    from transformers import AutoImageProcessor, AutoModelForImageClassification, ViTImageProcessor
    model = AutoModelForImageClassification.from_pretrained(model_id, trust_remote_code=False)
    model.eval()
    try:
        proc = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=False)
        fallback = False
    except Exception:
        size = getattr(model.config, "image_size", 224) or 224
        proc = ViTImageProcessor(size={"height": size, "width": size}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
        fallback = True
    return model, proc, fallback


def predict(model, proc, files, bs=16):
    labs, conf = [], []
    for s in range(0, len(files), bs):
        ims = [Image.open(ROOT / f).convert("RGB") for f in files[s:s + bs]]
        with torch.inference_mode():
            x = proc(images=ims, return_tensors="pt")
            logits = model(**x).logits
        p = logits.softmax(-1)
        c, i = p.max(-1)
        labs += [model.config.id2label[int(k)] for k in i]
        conf += c.tolist()
    return labs, conf


def summarize(df):
    rows = []
    rng = np.random.default_rng(0)
    for es, g in df.groupby("eval_set"):
        g = g[g.true.notna()]
        ok = (g.pred == g.true).values.astype(float)
        cls = sorted(g.true.unique())
        rec = {c: ok[(g.true == c).values].mean() for c in cls}
        boots = []
        for _ in range(1000):
            i = rng.integers(0, len(ok), len(ok))
            boots.append(ok[i].mean())
        rows.append({"eval_set": es, "n": len(g), "acc": ok.mean(), "acc_lo": np.percentile(boots, 2.5),
                     "acc_hi": np.percentile(boots, 97.5), "bacc": float(np.mean(list(rec.values()))),
                     "recall": json.dumps({k: round(v, 4) for k, v in rec.items()})})
    return rows


def run(task, model_id):
    t0 = time.time()
    log = {"model": model_id, "task": task}
    if model_id in NEEDS_REMOTE_CODE:
        log["status"] = "not_run_needs_remote_code"
        return log, []
    sets = pd.concat([pd.read_csv(OUT / f"eval_set_{d}.csv", dtype=str) for d in EVAL_SETS[task]])
    try:
        model, proc, fb = load(model_id)
    except Exception as e:  # noqa: BLE001
        log.update(status="load_failed", error=repr(e)[:300])
        return log, []
    log["processor_fallback"] = fb
    labs, conf = predict(model, proc, sets.file.tolist())
    df = sets.assign(model=model_id, pred_raw=labs, conf=conf)
    df["pred"] = [model_label(task, model_id, l) for l in labs]
    df["true"] = [ds_label(task, d, l, model_id) for d, l in zip(df.dataset, df.label)]
    df.to_csv(OUT / "preds" / (model_id.replace("/", "__") + ".csv"), index=False)
    rows = [{"task": task, "model": model_id, **r} for r in summarize(df)]
    log.update(status="ok", seconds=round(time.time() - t0, 1))
    del model
    return log, rows


def main(ids):
    census = json.loads((ROOT / "results" / "hf_census" / "census.json").read_text())
    todo = [(t, m) for t, ms in census["selected"].items() for m in ms if not ids or m in ids]
    for task, mid in todo:
        log, rows = run(task, mid)
        with open(OUT / "run_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log) + "\n")
        if rows:
            p = OUT / "summary.csv"
            pd.DataFrame(rows).to_csv(p, mode="a", header=not p.exists(), index=False)
            for r in rows:
                print(f"{mid[:50]:50s} {r['eval_set']:22s} n={r['n']:5d} acc={r['acc']:.4f} bacc={r['bacc']:.4f}", flush=True)
        else:
            print(mid, log.get("status"), log.get("error", ""), flush=True)
        hub = CACHE / "hub"
        if hub.exists():  # free disk: remove the model just used (this script's own cache)
            for d in hub.glob("models--" + mid.replace("/", "--")):
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])

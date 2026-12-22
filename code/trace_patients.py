"""Trace Kaggle brain tumour images to figshare patients by picture content, not only by identical perceptual hash.

For every Kaggle image the 20 figshare images with the closest DINOv2 embeddings are compared with it pixel by pixel
(64-pixel grey copies, all eight rotations and mirror images, normalised cross-correlation). The best match gives the
patient if its correlation reaches the cut-off. Images without tumour are not in figshare and serve as the false-match control.
Output: results/near_dups/patient_trace.csv (item_id, split, label, patient by hash, best match, correlation)
Used by code/clean_splits.py (tumour images, correlation 0.95 or more). Run first: python -I -X utf8 code/trace_patients.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROC, OUT = ROOT / "data" / "processed", ROOT / "results" / "near_dups"
KAG, FIG, S, K = "brain_nickparvar_kaggle", "brain_figshare_cheng", 64, 20


def pics(ds, ids):
    def one(i):
        return np.asarray(Image.open(PROC / ds / "img" / f"{i}.jpg").convert("L").resize((S, S), Image.BILINEAR), np.float32)
    with ThreadPoolExecutor(6) as ex:
        return np.stack(list(ex.map(one, ids)))


def norm(x):
    x = x.reshape(len(x), -1)
    x = x - x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def emb(ds):
    e = np.load(PROC / ds / "emb_dinov2s.npy").astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


k = pd.read_csv(PROC / KAG / "manifest.csv", dtype=str, keep_default_na=False)
f = pd.read_csv(PROC / FIG / "manifest.csv", dtype=str, keep_default_na=False)
ek, ef = emb(KAG), emb(FIG)
assert len(ek) == len(k) and len(ef) == len(f)
top = np.argpartition(-(ek @ ef.T), K, axis=1)[:, :K]
pk, pf = pics(KAG, k.item_id), pics(FIG, f.item_id)
base = norm(pk)
best, arg, how = np.full(len(k), -1.0), np.zeros(len(k), int), np.zeros(len(k), int)
for t in range(8):
    q = np.rot90(pf, t % 4, axes=(1, 2))
    q = norm(np.ascontiguousarray(q[:, :, ::-1] if t >= 4 else q))
    c = np.einsum("nd,nkd->nk", base, q[top])
    j = c.argmax(1)
    v = c[np.arange(len(k)), j]
    up = v > best
    best[up], arg[up], how[up] = v[up], top[np.arange(len(k)), j][up], t
by_hash = f.drop_duplicates("phash").set_index("phash").group_id
o = k[["item_id", "split", "label"]].copy()
o["patient_by_hash"] = k.phash.map(by_hash).fillna("")
o["figshare_item"], o["figshare_label"], o["patient"] = f.item_id.values[arg], f.label.values[arg], f.group_id.values[arg]
o["correlation"], o["transform"] = best.round(4), how
o.to_csv(OUT / "patient_trace.csv", index=False)

print("best correlation, quantiles by label")
print(o.groupby("label").correlation.quantile([.01, .1, .25, .5, .75, .9, .99, 1]).unstack().round(3).to_string())
h = o[o.patient_by_hash != ""]
print("same picture by hash:", len(h), "| correlation 1st percentile", h.correlation.quantile(.01).round(3), "| patient agrees", (h.patient == h.patient_by_hash).mean().round(4))
for cut in (.9, .93, .95, .97, .98, .99):
    z = o[o.correlation >= cut]
    tum = z[z.label != "notumor"]
    print(cut, "tumour images matched", len(tum), "| no-tumour matched", len(z) - len(tum), "| label agrees", round((tum.label == tum.figshare_label).mean(), 4), "| patients", tum.patient.nunique(), "| official test", (tum.split == "test").sum())

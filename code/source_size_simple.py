"""Kaggle brain tumour set: how the simple classifiers and the trained network do on the odd-sized gliomas.

(1) Official split: linear and 1-nearest-neighbour accuracy on unlinked test images with and without the odd-sized gliomas.
(2) Random and leak-free splits (seed 0), where odd-sized gliomas are in training too: accuracy on the odd-sized gliomas.
95% intervals: 1,000 bootstrap resamples of clean groups, seed 0.
Output: results/finetune/source_size_simple.csv
Run: python -I -X utf8 code/source_size_simple.py
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FT, P = ROOT / "results" / "finetune", ROOT / "data" / "processed" / "brain_nickparvar_kaggle"
m = pd.read_csv(P / "manifest.csv", dtype=str, keep_default_na=False)
m["size512"] = (m.width == "512") & (m.height == "512")
fz = pd.read_csv(FT / "frozen_preds.csv", dtype={"item_id": str})
rows = []


def add(run, model, part, x):
    a = x.groupby("group").ok.agg(["sum", "size"]).values
    i = np.random.default_rng(0).integers(0, len(a), (1000, len(a)))
    b = a[i, 0].sum(1) / a[i, 1].sum(1) * 100
    bal = x.groupby("label").ok.mean().mean() * 100
    rows.append((run, model, part, len(x), x.group.nunique(), x.ok.mean() * 100, *np.percentile(b, [2.5, 97.5]), bal))


for run in ("official", "random_s0", "clean_s0"):
    f = fz[fz.run == run].merge(m[["item_id", "size512", "split"]], on="item_id", validate="1:1")
    net = pd.read_csv(FT / f"{run}_preds.csv", dtype={"item_id": str}).set_index("item_id").pred
    f["pred_network"] = net.reindex(f.item_id).values
    assert f.pred_network.notna().all() and len(net) == len(f)
    f["linked"], f["odd"] = f.leaked == 1, (f.label == "glioma") & ~f.size512
    ntrain = m[~m.item_id.isin(f.item_id)] if run != "official" else m[m.split != "test"]
    print(run, "odd-sized gliomas in training:", int(((ntrain.label == "glioma") & ~ntrain.size512).sum()), "of", len(ntrain))
    for model in ("network", "linear", "1nn"):
        f["ok"] = f[f"pred_{model}"] == f.label
        for part, k in (("all", f.ok | True), ("without odd-sized gliomas", ~f.odd), ("odd-sized gliomas", f.odd),
                        ("not linked", ~f.linked), ("not linked, without odd-sized gliomas", ~f.linked & ~f.odd),
                        ("not linked, odd-sized gliomas", ~f.linked & f.odd)):
            if k.sum():
                add(run, model, part, f[k])
t = pd.DataFrame(rows, columns=["run", "model", "part", "n", "groups", "acc", "lo", "hi", "bal"])
t.to_csv(FT / "source_size_simple.csv", index=False, float_format="%.4f")
print(t.round(1).to_string(index=False))

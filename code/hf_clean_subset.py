"""Score each Hugging Face model separately on leaked and clean test images.

A test image is 'leaked' when its clean group (code/clean_splits.py) also holds a
training image of the same dataset: an exact, perceptual, mirror or embedding
copy, or the same patient. Only official held-out test sets are scored this way
(official_test, isic2018_test); the other eval sets come from training data.
COVID rsna_adult_external is split into adult-only and Kermany-child images (pHash match).
Output: results/hf_eval/clean_subset.csv
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "hf_eval"
HELD_OUT = {"official_test": {"train", "val"}, "isic2018_test": {"ham_train"}}
B = 10000


def boot_ci(correct, groups, rng):
    """Cluster bootstrap (resample groups) 95% CI for accuracy."""
    g, inv = np.unique(groups, return_inverse=True)
    if len(g) < 2:
        return np.nan, np.nan
    hits = np.bincount(inv, weights=correct, minlength=len(g))
    size = np.bincount(inv, minlength=len(g)).astype(float)
    w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    acc = (w @ hits) / (w @ size)
    return np.percentile(acc, 2.5), np.percentile(acc, 97.5)


def seed(x, es, part):
    """Own random stream for every model, evaluation set and subset, so a change in one cannot move the others."""
    return np.random.default_rng([20261221, zlib.crc32(f"{x.model.iloc[0]}|{es}|{part}".encode())])


def bal_acc(t, p):
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))


rows, leak_cache = [], {}
for f in sorted((OUT / "preds").glob("*.csv")):
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    for (ds, es), x in d.groupby(["dataset", "eval_set"]):
        if es == "rsna_adult_external":  # Normal half was picked from wrong metadata: split by pHash match
            km = pd.read_csv(PROC / ds / "kermany_match.csv", dtype={"item_id": str})
            x = x[x.true != ""].merge(km[["item_id", "min_ham"]], on="item_id")
            x["ok"] = (x.pred == x.true).astype(float)
            x["grp"] = x.item_id
            for part, y in [("all", x), ("adult_only", x[x.min_ham > 2]), ("kermany_child", x[x.min_ham <= 2])]:
                lo, hi = boot_ci(y.ok.to_numpy(), y.grp.to_numpy(), seed(x, es, part))
                rows.append(dict(model=x.model.iloc[0], dataset=ds, eval_set=es, subset=part, n=len(y),
                                 acc=y.ok.mean(), ci_lo=lo, ci_hi=hi,
                                 bal_acc=bal_acc(y.true.to_numpy(), y.pred.to_numpy())))
            continue
        if es not in HELD_OUT:
            continue
        if ds not in leak_cache:
            m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)[["item_id", "split"]]
            g = pd.read_csv(PROC / ds / "groups.csv", dtype=str, keep_default_na=False)
            m = m.merge(g, on="item_id")
            train_groups = set(m.loc[m.split.isin(HELD_OUT[es]), "group_clean"])
            leak_cache[ds] = (dict(zip(m.item_id, m.group_clean)), train_groups)
        gmap, train_groups = leak_cache[ds]
        x = x[x.true != ""].copy()  # classes the model does not have stay out, as in hf_eval.py
        x["grp"] = x.item_id.map(gmap)
        x["leaked"] = x.grp.isin(train_groups)
        x["ok"] = (x.pred == x.true).astype(float)
        for part, y in [("all", x), ("leaked", x[x.leaked]), ("clean", x[~x.leaked])]:
            if len(y) == 0:
                continue
            lo, hi = boot_ci(y.ok.to_numpy(), y.grp.to_numpy(), seed(x, es, part))
            rows.append(dict(model=x.model.iloc[0], dataset=ds, eval_set=es, subset=part, n=len(y),
                             acc=y.ok.mean(), ci_lo=lo, ci_hi=hi,
                             bal_acc=bal_acc(y.true.to_numpy(), y.pred.to_numpy())))
r = pd.DataFrame(rows)
r.to_csv(OUT / "clean_subset.csv", index=False)
w = r.pivot_table(index=["dataset", "model"], columns="subset", values="acc").round(3)
print(w.to_string())

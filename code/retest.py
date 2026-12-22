"""Leaky vs clean split retest on frozen DINOv2-S features.

Protocols per dataset (5 seeds each):
  random   : stratified image-level 80/20 split (what most papers do)
  clean    : stratified group-level 80/20 split, groups from code/clean_splits.py
  official : the dataset's own train/test split, if it has one (one run, seed-free split)
Models: logistic regression (linear probe) and 1-nearest-neighbour (cosine).
Metrics: accuracy and balanced accuracy (plus point AUROC for the linear probe), with a 1,000-sample bootstrap 95% CI over
test images (clean: over test groups).
Output: results/retest/<ds>.csv (one row per protocol x model x seed) and printed summary.
Run: python -I -X utf8 code/retest.py <ds> ...
"""
import os
import sys

# One BLAS thread: summation order, and so every reported number, does not depend on the machine's thread count.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results" / "retest"
RES.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
NBOOT = 1000
TRAIN_SPLITS = {"train", "ham_train"}
TEST_SPLITS = {"test", "isic2018_test"}


def label_of(ds, m):
    y = m.label.values
    if ds == "kermany_pneumonia":  # binary task as in most papers
        y = np.where(m.label.str.startswith("PNEUMONIA"), "PNEUMONIA", "NORMAL")
    return np.asarray(y).astype(str)


def fit_predict(Xtr, ytr, Xte, model):
    if model == "linear":
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(sc.transform(Xtr), ytr)
        Z = sc.transform(Xte)
        return clf.predict(Z), clf.predict_proba(Z), clf.classes_
    # 1-NN cosine (features are L2-normalised)
    out = np.empty(len(Xte), dtype=ytr.dtype)
    for s in range(0, len(Xte), 2048):
        out[s:s + 2048] = ytr[np.argmax(Xte[s:s + 2048] @ Xtr.T, axis=1)]
    return out, None, None


def auroc(yte, proba, classes):
    """Point AUROC for the linear probe (binary: positive = classes[1]; else macro one-vs-rest)."""
    if proba is None:
        return np.nan
    try:
        if len(classes) == 2:
            return roc_auc_score((yte == classes[1]).astype(int), proba[:, 1])
        return roc_auc_score(yte, proba, multi_class="ovr", average="macro", labels=classes)
    except ValueError:  # a class missing from this test set
        return np.nan


def boot_ci(correct, yte, pred, groups, rng):
    if groups is None:
        groups = np.arange(len(correct))
    # cluster bootstrap, vectorised: per-group counts, then weight matrix W (draws x groups)
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    cls, yi = np.unique(yte, return_inverse=True)
    n_g = np.bincount(inv, minlength=G).astype(np.float32)
    c_g = np.bincount(inv, weights=correct, minlength=G).astype(np.float32)
    nc = np.stack([np.bincount(inv, weights=(yi == k), minlength=G) for k in range(len(cls))], 1).astype(np.float32)
    cc = np.stack([np.bincount(inv, weights=(yi == k) * correct, minlength=G) for k in range(len(cls))], 1).astype(np.float32)
    W = np.zeros((NBOOT, G), np.float32)
    np.add.at(W, (np.repeat(np.arange(NBOOT), G), rng.integers(0, G, NBOOT * G)), 1)
    accs = (W @ c_g) / (W @ n_g)
    with np.errstate(invalid="ignore", divide="ignore"):
        baccs = np.nanmean((W @ cc) / (W @ nc), axis=1)
    return np.percentile(accs, [2.5, 97.5]), np.percentile(baccs, [2.5, 97.5])


def evaluate(ds, X, y, tr, te, protocol, model, seed, groups, rng):
    pred, proba, classes = fit_predict(X[tr], y[tr], X[te], model)
    correct = (pred == y[te]).astype(float)
    ci_a, ci_b = boot_ci(correct, y[te], pred, None if groups is None else groups[te], rng)
    return {"dataset": ds, "protocol": protocol, "model": model, "seed": seed,
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "acc": correct.mean(), "acc_lo": ci_a[0], "acc_hi": ci_a[1],
            "bacc": balanced_accuracy_score(y[te], pred), "bacc_lo": ci_b[0], "bacc_hi": ci_b[1],
            "auroc": auroc(y[te], proba, classes)}


def run(ds):
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
    g = pd.read_csv(PROC / ds / "groups.csv", dtype={"item_id": str})
    assert (g.item_id.values == m.item_id.values).all()
    groups = g.group_clean.values
    X = np.load(PROC / ds / "emb_dinov2s.npy").astype(np.float32)
    y = label_of(ds, m)
    # pool = images used for random/clean splits: the training pool when an independent
    # official test exists (HAM10000 -> ISIC 2018 test), otherwise everything
    pool = np.nonzero(~m.split.isin(["isic2018_test"]).values)[0] if ds == "ham10000" else np.arange(len(m))
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        a, b = next(sss.split(pool, y[pool]))
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        c, d = next(sgk.split(pool, y[pool], groups[pool]))
        # share of test images whose leakage group also has images in train
        leak_r = float(np.isin(groups[pool[b]], groups[pool[a]]).mean())
        leak_c = float(np.isin(groups[pool[d]], groups[pool[c]]).mean())
        for model in ("linear", "1nn"):
            rows.append({**evaluate(ds, X, y, pool[a], pool[b], "random", model, seed, None, rng), "leak_share": leak_r})
            rows.append({**evaluate(ds, X, y, pool[c], pool[d], "clean", model, seed, groups, rng), "leak_share": leak_c})
    trm = np.nonzero(m.split.isin(TRAIN_SPLITS).values)[0]
    tem = np.nonzero(m.split.isin(TEST_SPLITS).values)[0]
    if len(trm) and len(tem):
        rng = np.random.default_rng(0)
        for model in ("linear", "1nn"):
            leak = np.isin(groups[tem], groups[trm])
            rows.append({**evaluate(ds, X, y, trm, tem, "official", model, 0, groups, rng), "leak_share": float(leak.mean())})
            # same official test, but drop test images whose clean group also has train images
            if leak.any() and (~leak).sum() > 50:
                r = evaluate(ds, X, y, trm, tem[~leak], "official_dedup", model, 0, groups, rng)
                r["n_test_removed"] = int(leak.sum())
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{ds}.csv", index=False)
    s = df.groupby(["protocol", "model"])[["acc", "acc_lo", "acc_hi", "bacc", "n_test", "leak_share"]].mean().round(4)
    print(f"== {ds}\n{s.to_string()}")
    return df


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        run(ds)

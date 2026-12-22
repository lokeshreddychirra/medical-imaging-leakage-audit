"""Sensitivity of the clean-split results to how leakage groups are built.

For each dataset, groups are rebuilt under other link rules (code/clean_splits.build) and
the clean-split retest is rerun on them (functions from code/retest.py, same seeds):
  hash_patient  exact, perceptual-hash, mirror and patient links only (no embedding links)
  looser        embedding cut-off one step lower (more links)
  stricter      embedding cut-off one step higher (fewer links); skipped when it would be >= 1
  step = 0.02, or 0.004 for the two chest X-ray sets (calibrated in 0.002-wide bins)
  LC25000 (k-means groups): hash_patient, k_half (125 per class), k_double (500 per class)
  Malaria (main = patient links, no embedding links): emb_0.97 (adds embedding links at 0.97)
  main          the main rule, rerun as a check (must give the main clean accuracies)
Random-split accuracy does not depend on the groups (same seeds, same split), so only its
leak share is recomputed; the official test is likewise only re-scored after dropping
leaked images (official_dedup).
Output: results/sensitivity/<ds>__<variant>.csv and groups/<ds>__<variant>.csv/.json
Run: python -I -X utf8 code/sensitivity.py <ds> [variant ...]
"""
import os
import sys

# One BLAS thread: summation order, and so every reported number, does not depend on the machine's thread count.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_splits as cs  # noqa: E402
import retest as rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "sensitivity"
(OUT / "groups").mkdir(parents=True, exist_ok=True)
CXR = {"kermany_pneumonia", "covid_radiography"}


def variants(ds):
    t = cs.THRESH[ds]
    v = {"main": {}}
    if ds in cs.SOURCE_CLUSTERS:
        k = cs.SOURCE_CLUSTERS[ds]
        v.update(hash_patient=dict(t=1.01, k=0), k_half=dict(k=k // 2), k_double=dict(k=2 * k))
    elif t > 1:  # malaria: main rule has no embedding links
        v["emb_0.97"] = dict(t=0.97)
    else:
        step = 0.004 if ds in CXR else 0.02
        v.update(hash_patient=dict(t=1.01), looser=dict(t=round(t - step, 3)))
        if t + step < 1:
            v["stricter"] = dict(t=round(t + step, 3))
    return v


def retest_groups(ds, groups):
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
    X = np.load(PROC / ds / "emb_dinov2s.npy").astype(np.float32)
    y = rt.label_of(ds, m)
    pool = np.nonzero(~m.split.isin(["isic2018_test"]).values)[0] if ds == "ham10000" else np.arange(len(m))
    rows = []
    for seed in rt.SEEDS:
        rng = np.random.default_rng(seed)
        a, b = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(pool, y[pool]))
        c, d = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(pool, y[pool], groups[pool]))
        leak_r = float(np.isin(groups[pool[b]], groups[pool[a]]).mean())
        leak_c = float(np.isin(groups[pool[d]], groups[pool[c]]).mean())
        for model in ("linear", "1nn"):
            rows.append(dict(dataset=ds, protocol="random", model=model, seed=seed, n_test=len(b), leak_share=leak_r))
            rows.append({**rt.evaluate(ds, X, y, pool[c], pool[d], "clean", model, seed, groups, rng), "leak_share": leak_c})
    trm = np.nonzero(m.split.isin(rt.TRAIN_SPLITS).values)[0]
    tem = np.nonzero(m.split.isin(rt.TEST_SPLITS).values)[0]
    if len(trm) and len(tem):
        rng = np.random.default_rng(0)
        leak = np.isin(groups[tem], groups[trm])
        for model in ("linear", "1nn"):
            rows.append(dict(dataset=ds, protocol="official", model=model, seed=0, n_test=len(tem), leak_share=float(leak.mean())))
            if leak.any() and (~leak).sum() > 50:
                r = rt.evaluate(ds, X, y, trm, tem[~leak], "official_dedup", model, 0, groups, rng)
                r["n_test_removed"] = int(leak.sum())
                rows.append(r)
    return pd.DataFrame(rows)


def main(ds, only=None):
    for name, kw in variants(ds).items():
        if only and name not in only:
            continue
        t0 = time.time()
        gp = OUT / "groups" / f"{ds}__{name}.csv"
        s = cs.build(ds, out_path=gp, **kw)
        (OUT / "groups" / f"{ds}__{name}.json").write_text(json.dumps(s, indent=1))
        groups = pd.read_csv(gp).group_clean.values
        df = retest_groups(ds, groups)
        df["variant"] = name
        df.to_csv(OUT / f"{ds}__{name}.csv", index=False)
        c = df[df.protocol == "clean"].groupby("model").acc.mean().round(4).to_dict()
        lr = df[df.protocol == "random"].leak_share.mean()
        print(f"{ds} {name}: t={s['threshold']} groups={s['groups']} largest={s['largest_group']} "
              f"random_leak={lr:.3f} clean_acc={c} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], set(sys.argv[2:]) or None)

"""Near-duplicate search on DINOv2-S embeddings.

For each dataset: top-10 nearest neighbours (cosine, self excluded) for every image,
saved to data/processed/<ds>/nn_dinov2s.npz, plus a summary row per threshold in
results/near_dups/<ds>.json:
  - share of images whose nearest neighbour has cosine >= t
  - for datasets with an official test split: share of test images whose nearest
    TRAIN image has cosine >= t
  - pairs at >= t whose labels differ
  - number of clusters (connected components over NN edges >= t)
Optional --sheets writes contact sheets of random pairs per cosine bin to
data/processed/_qc/nn_<ds>_<bin>.png for visual calibration.

Run: python -I -X utf8 code/near_dups.py [--sheets] <ds> ...
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results" / "near_dups"
RES.mkdir(parents=True, exist_ok=True)
K = 10
THRESH = [0.90, 0.93, 0.95, 0.97, 0.98, 0.99]
BINS = [(0.85, 0.90), (0.90, 0.93), (0.93, 0.95), (0.95, 0.97), (0.97, 0.99), (0.99, 1.01)]


def load(ds):
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
    e = np.load(PROC / ds / "emb_dinov2s.npy").astype(np.float32)
    assert len(m) == len(e), (ds, len(m), len(e))
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    return m, e


def topk(q, base, k, exclude_self=False, block=2048):
    n = len(q)
    idx = np.empty((n, k), np.int32)
    sim = np.empty((n, k), np.float32)
    for s in range(0, n, block):
        S = q[s:s + block] @ base.T
        if exclude_self:
            r = np.arange(s, min(s + block, n))
            S[r - s, r] = -2
        part = np.argpartition(-S, k, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        o = np.argsort(-ps, 1)
        idx[s:s + block] = np.take_along_axis(part, o, 1)
        sim[s:s + block] = np.take_along_axis(ps, o, 1)
    return idx, sim


def components(n, idx, sim, t):
    par = np.arange(n)

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    ii, jj = np.nonzero(sim >= t)
    for a, b in zip(ii, idx[ii, jj]):
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    return np.array([f(a) for a in range(n)])


def run(ds, sheets=False):
    m, e = load(ds)
    n = len(m)
    idx, sim = topk(e, e, K, exclude_self=True)
    out = {"dataset": ds, "n": n, "thresholds": {}}
    lab = m.label.values
    has_split = set(m.split) >= {"train", "test"} or "ham_train" in set(m.split)
    if has_split:
        trm = m.split.isin(["train", "ham_train"]).values
        tem = m.split.isin(["test", "isic2018_test"]).values
        ti, ts = topk(e[tem], e[trm], 1)
        out["n_test"] = int(tem.sum())
    for t in THRESH:
        r = {"share_nn_ge": round(float((sim[:, 0] >= t).mean()), 4)}
        ii, jj = np.nonzero(sim >= t)
        jb = idx[ii, jj]
        keep = ii < jb
        r["pairs"] = int(keep.sum())
        r["label_conflict_pairs"] = int((lab[ii[keep]] != lab[jb[keep]]).sum())
        gid = m.group_id.values
        known = (gid[ii[keep]] != "") & (gid[jb[keep]] != "")
        if known.any():  # ground-truth check where patient/lesion IDs exist
            r["pairs_with_ids"] = int(known.sum())
            r["same_patient_share"] = round(float((gid[ii[keep]][known] == gid[jb[keep]][known]).mean()), 4)
        comp = components(n, idx, sim, t)
        r["clusters"] = int(len(np.unique(comp)))
        r["images_in_multi_clusters"] = int((pd.Series(comp).map(pd.Series(comp).value_counts()) > 1).sum())
        if has_split:
            r["test_share_nn_train_ge"] = round(float((ts[:, 0] >= t).mean()), 4)
        out["thresholds"][str(t)] = r
    np.savez_compressed(PROC / ds / "nn_dinov2s.npz", idx=idx, sim=sim)
    (RES / f"{ds}.json").write_text(json.dumps(out, indent=1))
    q = np.quantile(sim[:, 0], [0.5, 0.9, 0.99])
    print(ds, n, "NN cos median/p90/p99", np.round(q, 3).tolist(),
          {t: out["thresholds"][str(t)].get("test_share_nn_train_ge", out["thresholds"][str(t)]["share_nn_ge"]) for t in (0.95, 0.97, 0.99)})
    if sheets:
        make_sheets(ds, m, idx, sim)


def make_sheets(ds, m, idx, sim):
    sys.path.insert(0, str(Path(__file__).parent))
    from qc_sheets import sheet
    rng = np.random.default_rng(20261221)
    for lo, hi in BINS:
        cand = np.nonzero((sim[:, 0] >= lo) & (sim[:, 0] < hi))[0]
        if len(cand) == 0:
            continue
        pick = rng.choice(cand, min(12, len(cand)), replace=False)
        pairs = []
        for a in pick:
            b = idx[a, 0]
            pairs.append((ds, m.item_id[a], f"{m.split[a]} {m.label[a]}"[:26],
                          ds, m.item_id[b], f"{m.split[b]} {m.label[b]} {sim[a, 0]:.3f}"[:26]))
        sheet(f"nn_{ds}_{lo:.2f}", pairs, f"{ds}: nearest-neighbour pairs, cosine {lo:.2f}-{min(hi, 1):.2f} (n={len(cand)})")


if __name__ == "__main__":
    args = sys.argv[1:]
    sh = "--sheets" in args
    for ds in [a for a in args if not a.startswith("--")]:
        run(ds, sh)

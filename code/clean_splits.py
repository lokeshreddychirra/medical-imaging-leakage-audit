"""Leakage-aware groups for each dataset.

group_clean = connected components over four kinds of link:
  1. same sha256 (byte-identical file)
  2. same perceptual hash (phash)
  2b. left-right mirrored copy (flipped pHash equal; code/mirror_dups.py)
  3. DINOv2-S nearest-neighbour cosine >= the dataset's threshold (visually calibrated,
     see docs/status.md and data/processed/_qc/nn_*.png)
  4. same patient / lesion ID where the dataset gives one (group_id column), plus
     figshare-Cheng patient IDs recovered for Nickparvar images by picture content (code/trace_patients.py).
Images in one group must stay on one side of any clean split.

Output: data/processed/<ds>/groups.csv (item_id, group_clean, link counts) and
results/clean_splits/summary.json.
Run: python -I -X utf8 code/clean_splits.py <ds> ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results" / "clean_splits"
RES.mkdir(parents=True, exist_ok=True)

# cosine thresholds; provisional until each dataset's sheets have been checked
THRESH = {
    "busi_ultrasound": 0.95,
    "alzheimer_kaggle_hf": 0.975,  # 0.97 chains into one 1,695-image group
    "brain_figshare_cheng": 0.95,
    "brain_nickparvar_kaggle": 0.95,
    "aptos_dr224": 0.99,  # 0.95-0.97 = different eyes; >= 0.99 = same photo
    "kermany_pneumonia": 0.994,  # CXR, same rule as COVID; no top-1 NN pairs in 0.994-0.996, 2 in 0.992-0.994
    "ham10000": 0.97,  # lesion-ID ground truth: NN pairs >= 0.97 same lesion 96%, >= 0.95 only 18%
    "covid_radiography": 0.994,  # CXR: 0.994-0.996 bin 12/12 same image; 0.992-0.994 ~6/12 (Normal pairs differ)
    "lc25000_histology": 0.97,  # used only for the residual check; groups from SOURCE_CLUSTERS
    "malaria_nlm": 1.01,  # no embedding links: 0.97-0.99 pairs are different look-alike cells (sheet 0/12), same patient 12%; groups = patient IDs + exact/hash/mirror,
}


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def f(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def u(self, a, b):
        ra, rb = self.f(a), self.f(b)
        if ra != rb:
            self.p[ra] = rb
            return 1
        return 0


def link_by(uf, keys):
    n = 0
    s = pd.Series(np.arange(len(keys)))
    for _, idx in s.groupby(pd.Series(keys).values):
        idx = idx.values
        for b in idx[1:]:
            n += uf.u(idx[0], b)
    return n


def nickparvar_cheng_pid(m):
    """figshare patient of each Kaggle tumour image: pixel correlation of 0.95 or more with a figshare image, in any of the
    eight orientations. Identical perceptual hashes alone (used at first) find 1,495 of the 4,846 images."""
    t = pd.read_csv(ROOT / "results" / "near_dups" / "patient_trace.csv", dtype={"item_id": str, "patient": str})
    assert (t.item_id.values == m.item_id.values).all()
    return pd.Series(np.where((t.correlation >= 0.95) & (t.label != "notumor"), t.patient, ""), index=m.index)


# documented number of source images per class for augmented sets (LC25000: Borkowski et al. 2019)
SOURCE_CLUSTERS = {"lc25000_histology": 250}


def build(ds, t=None, k=None, out_path=None):
    """t: cosine cut-off; k: source clusters per class (0 = none); out_path: groups file (default data/processed/<ds>/groups.csv)."""
    t = THRESH[ds] if t is None else t
    k = SOURCE_CLUSTERS.get(ds, 0) if k is None else k
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
    n = len(m)
    uf = UF(n)
    links = {}
    links["sha256"] = link_by(uf, m.sha256.values)
    links["phash"] = link_by(uf, m.phash.values)
    mp = PROC / ds / "mirror_phash.csv"
    if mp.exists():  # left-right mirrored copies (code/mirror_dups.py)
        mf = pd.read_csv(mp, dtype=str)
        assert (mf.item_id.values == m.item_id.values).all()
        first = {h: k for k, h in reversed(list(enumerate(mf.ph.values)))}
        links["mirror"] = int(sum(uf.u(a, first[f]) for a, (f, h) in enumerate(zip(mf.phf.values, mf.ph.values)) if f != h and f in first))
    nn = np.load(PROC / ds / "nn_dinov2s.npz")
    if k:
        # Heavily augmented set: embedding links chain across source tiles, so approximate the
        # documented source tiles by k-means within each class (k = sources per class).
        from sklearn.cluster import KMeans
        emb = np.load(PROC / ds / "emb_dinov2s.npy").astype(np.float32)
        links["embedding"] = 0
        for lab in sorted(m.label.unique()):
            ix = np.nonzero(m.label.values == lab)[0]
            km = KMeans(n_clusters=k, n_init=3, random_state=20261221).fit_predict(emb[ix])
            first = {}
            for a, c in zip(ix, km):
                links["embedding"] += int(uf.u(a, first.setdefault(c, a)))
    else:
        ii, jj = np.nonzero(nn["sim"] >= t)
        links["embedding"] = int(sum(uf.u(a, b) for a, b in zip(ii, nn["idx"][ii, jj])))
    pid = m.group_id.copy()
    if ds == "kermany_pneumonia":
        # person numbering may restart between the official train and test folders
        pid = m.split + ":" + pid
    if ds == "brain_nickparvar_kaggle":
        pid = nickparvar_cheng_pid(m)
    has = pid.values != ""
    links["patient"] = link_by_subset(uf, pid.values, has)
    roots = np.array([uf.f(a) for a in range(n)])
    g = pd.Series(roots).rank(method="dense").astype(int).values
    gdf = pd.DataFrame({"item_id": m.item_id, "group_clean": g})
    gdf.to_csv(PROC / ds / "groups.csv" if out_path is None else out_path, index=False)
    sizes = pd.Series(g).value_counts()
    summ = {"dataset": ds, "n": n, "threshold": t, "links": links, "groups": int(len(sizes)),
            "largest_group": int(sizes.iloc[0]), "share_in_multi": round(float((sizes[sizes > 1].sum()) / n), 4)}
    # residual check: top-1 neighbour pairs at cosine >= t that the grouping puts in different groups
    a = np.nonzero(nn["sim"][:, 0] >= t)[0]
    summ["nn_pairs_ge_t_split_across_groups"] = round(float((g[a] != g[nn["idx"][a, 0]]).mean()), 4) if len(a) else None
    if k:
        summ["method"] = f"k-means {k} per class + exact/hash/mirror links"
    return summ


def link_by_subset(uf, keys, mask):
    idx_all = np.nonzero(mask)[0]
    return link_by_idx(uf, keys[idx_all], idx_all)


def link_by_idx(uf, keys, idx_all):
    n = 0
    for _, grp in pd.Series(idx_all).groupby(keys):
        v = grp.values
        for b in v[1:]:
            n += uf.u(v[0], b)
    return n


if __name__ == "__main__":
    sp = RES / "summary.json"
    allsum = json.loads(sp.read_text()) if sp.exists() else {}
    for ds in sys.argv[1:]:
        s = build(ds)
        allsum[ds] = s
        print(json.dumps(s))
    sp.write_text(json.dumps(allsum, indent=1))

"""Group counts when images are linked by embedding neighbours at several cut-offs.

Usage: python -I code/group_sweep.py <dataset> <t1> <t2> ...
Union-find over the saved top-10 neighbour graph (nn_dinov2s.npz), embedding links only.
Prints groups (incl. singletons), largest group, groups spanning >1 label, groups per label.
Used for LC25000 (documented: 1,250 source tiles, 250 per class) and for threshold sensitivity.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ds, ts = sys.argv[1], [float(t) for t in sys.argv[2:]]
m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
z = np.load(PROC / ds / "nn_dinov2s.npz")
idx, sim = z["idx"], z["sim"]
lab = m.label.to_numpy()
for t in ts:
    par = np.arange(len(m))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b in zip(*np.nonzero(sim >= t)):
        ra, rb = find(a), find(idx[a, b])
        if ra != rb:
            par[ra] = rb
    root = np.array([find(a) for a in range(len(m))])
    g = pd.DataFrame({"g": root, "y": lab})
    nl = g.groupby("g").y.nunique()
    per = g.drop_duplicates().groupby("y").size().to_dict()
    print(f"t={t:.3f} groups={g.g.nunique()} largest={g.g.value_counts().iloc[0]} mixed_label_groups={(nl > 1).sum()} per_label={per}")

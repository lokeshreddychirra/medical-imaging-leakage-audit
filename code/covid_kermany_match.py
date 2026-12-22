"""Minimum pHash Hamming distance from each COVID-19 Radiography image to any Kermany image.

Writes data/processed/covid_radiography/kermany_match.csv (item_id, label, min_ham)
and prints the distance histogram per class, to pick a cut with a clear gap.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
c = pd.read_csv(PROC / "covid_radiography" / "manifest.csv", dtype=str, keep_default_na=False)
k = pd.read_csv(PROC / "kermany_pneumonia" / "manifest.csv", dtype=str, keep_default_na=False)
to_u64 = lambda s: np.array([int(h, 16) for h in s], dtype=np.uint64)  # noqa: E731
cu, ku = to_u64(c.phash), to_u64(k.phash)
pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount(x):
    b = x.view(np.uint8).reshape(*x.shape, 8)
    return pop[b].sum(-1)


best = np.full(len(cu), 64, dtype=np.int16)
for s in range(0, len(cu), 1000):
    best[s:s + 1000] = popcount(cu[s:s + 1000, None] ^ ku[None, :]).min(1)
c["min_ham"] = best
c[["item_id", "label", "min_ham"]].to_csv(PROC / "covid_radiography" / "kermany_match.csv", index=False)
bins = [-1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 64]
print(pd.crosstab(c.label, pd.cut(c.min_ham, bins)).to_string())

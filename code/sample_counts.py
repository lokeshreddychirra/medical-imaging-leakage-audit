"""Supplementary Table S4: images used, and training and test images in each split. Run: python -I -X utf8 code/sample_counts.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
for f in sorted((ROOT / "results" / "retest").glob("*.csv")):
    d = pd.read_csv(f)
    n = len(pd.read_csv(ROOT / "data" / "processed" / f.stem / "manifest.csv", usecols=["item_id"], dtype=str))
    out = {"dataset": f.stem, "images": n}
    for p in d.protocol.unique():
        q = d[d.protocol == p]
        out[p] = "; ".join("{} / {}".format(*("–".join(f"{v:,}" for v in sorted({q[c].min(), q[c].max()})) for c in ("n_train", "n_test"))) for _ in (0,))
    rows.append(out)
t = pd.DataFrame(rows).fillna("")
t.to_csv(ROOT / "results" / "tables" / "tableS4_samples.csv", index=False)
print(t.to_string(index=False))
print("total images", t.images.sum())

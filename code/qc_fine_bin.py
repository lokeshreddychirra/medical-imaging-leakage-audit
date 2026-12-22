"""Contact sheet of 12 nearest-neighbour pairs in a narrow cosine bin.

Usage: python -I code/qc_fine_bin.py <dataset> <lo> <hi>
Used to set chest X-ray thresholds, where the 0.99-1.00 bin mixes same and different images.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from qc_sheets import sheet  # noqa: E402

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ds, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
z = np.load(PROC / ds / "nn_dinov2s.npz")
idx, sim = z["idx"], z["sim"]
cand = np.nonzero((sim[:, 0] >= lo) & (sim[:, 0] < hi))[0]
rng = np.random.default_rng(20261221)
pick = rng.choice(cand, min(12, len(cand)), replace=False)
pairs = [(ds, m.item_id[a], f"{m.split[a]} {m.label[a]}"[:26],
          ds, m.item_id[idx[a, 0]], f"{m.split[idx[a, 0]]} {m.label[idx[a, 0]]} {sim[a, 0]:.4f}"[:26]) for a in pick]
sheet(f"nn_{ds}_fine_{lo:.3f}", pairs, f"{ds}: nearest-neighbour pairs, cosine {lo:.3f}-{hi:.3f} (n={len(cand)})")
print(ds, lo, hi, "candidates", len(cand))

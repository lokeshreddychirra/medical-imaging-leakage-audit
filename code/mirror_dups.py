"""Count mirror-image (left-right flipped) copies inside a dataset (perceptual hash on 256-px thumbnails).
An image counts as a mirror copy if its flipped pHash equals the pHash of another image and it is not
symmetric itself (its own flipped pHash differs from its unflipped pHash).
Output: results/near_dups/mirror_<ds>.json and data/processed/<ds>/mirror_phash.csv (item_id, ph, phf)
Run: python -I -X utf8 code/mirror_dups.py <ds> ...
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def hashes(p):
    im = Image.open(p).convert("L")
    return str(imagehash.phash(im)), str(imagehash.phash(ImageOps.mirror(im)))


def run(ds):
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
    paths = [PROC / ds / "img" / f"{i}.jpg" for i in m.item_id]
    with ProcessPoolExecutor(2) as ex:
        h = list(ex.map(hashes, paths, chunksize=256))
    m["ph"], m["phf"] = [a for a, _ in h], [b for _, b in h]
    own = set(m.ph)
    m[["item_id", "ph", "phf"]].to_csv(PROC / ds / "mirror_phash.csv", index=False)
    m["mirror"] = (m.phf != m.ph) & m.phf.isin(own)
    first = m.groupby("ph").first()
    out = {"dataset": ds, "n": len(m), "images_with_mirror_copy": int(m.mirror.sum())}
    if {"train", "test"} <= set(m.split):
        te = m[(m.split == "test") & m.mirror]
        trh = set(m[m.split == "train"].ph)
        out["test_with_mirror_in_train"] = int(te.phf.isin(trh).sum())
        out["n_test"] = int((m.split == "test").sum())
    lab = first.label
    mm = m[m.mirror]
    out["mirror_pairs_label_conflict"] = int((mm.label.values != lab.reindex(mm.phf).values).sum())
    (ROOT / "results" / "near_dups" / f"mirror_{ds}.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        run(ds)

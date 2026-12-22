"""Check a train/test split of medical images for leakage.

Two modes.

  folders   Compare any two image folders. For every test image it reports whether the training folder holds
            an identical file (SHA-256), an image with the same or a near perceptual hash (pHash), a mirrored
            copy, and (with --embed) a near-identical image by DINOv2 embedding similarity.

            python check_leakage.py folders --train path/to/train --test path/to/test [--hamming 0]
                                            [--embed --cosine 0.95] [--out report.csv]

  known     For the ten datasets in this release: map your files to the released clean groups (by SHA-256 of the
            original file, else by pHash) and report the share of your test images whose group also has an
            image in your training set. Groups join exact copies, near copies, mirrored copies and same-patient
            images, so this catches leaks that file hashing alone misses.

            python check_leakage.py known --dataset brain_nickparvar_kaggle --train path/to/train
                                          --test path/to/test [--splits ../splits] [--out report.csv]

Requirements: Python 3.9+, numpy, Pillow, imagehash. The --embed option also needs torch and timm
(model vit_small_patch14_dinov2.lvd142m, downloaded by timm on first use).
Exit code 0 always; read the printed summary or the CSV report.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    import imagehash
except ImportError:  # pragma: no cover
    sys.exit("This script needs the imagehash package: pip install imagehash")

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
EMBED_MODEL = "vit_small_patch14_dinov2.lvd142m"


def images(folder):
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in EXT:
                out.append(Path(root) / f)
    return sorted(out)


def describe(path):
    """SHA-256 of the file bytes, pHash of the greyscale image and pHash of its left-right mirror."""
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(path) as im:
            g = im.convert("L")
            ph = str(imagehash.phash(g))
            phm = str(imagehash.phash(ImageOps.mirror(g)))
    except Exception as e:  # unreadable or not an image
        print(f"  skipped {path}: {e}", file=sys.stderr)
        return None
    return sha, ph, phm


def hash_folder(folder, label):
    paths = images(folder)
    if not paths:
        sys.exit(f"No images found under {folder}")
    rows = []
    for i, p in enumerate(paths, 1):
        d = describe(p)
        if d:
            rows.append((p, *d))
        if i % 2000 == 0:
            print(f"  {label}: {i}/{len(paths)} hashed", file=sys.stderr)
    return rows


def as_uint64(hexes):
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def min_hamming(a, b, chunk=2048):
    """For each 64-bit hash in a, the smallest Hamming distance to any hash in b, and its index."""
    best = np.full(len(a), 65, dtype=np.int64)
    arg = np.zeros(len(a), dtype=np.int64)
    for s in range(0, len(a), chunk):
        x = np.bitwise_xor(a[s:s + chunk, None], b[None, :])
        d = np.bitwise_count(x) if hasattr(np, "bitwise_count") else \
            np.unpackbits(x.view(np.uint8), axis=-1).reshape(x.shape[0], x.shape[1], 64).sum(-1)
        arg[s:s + chunk] = d.argmin(1)
        best[s:s + chunk] = d.min(1)
    return best, arg


def embed(paths):
    try:
        import timm
        import torch
    except ImportError:
        sys.exit("--embed needs torch and timm: pip install torch timm")
    model = timm.create_model(EMBED_MODEL, pretrained=True, num_classes=0, img_size=224).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    cfg["input_size"] = (3, 224, 224)
    cfg["crop_pct"] = 1.0
    tf = timm.data.create_transform(**cfg)
    out = []
    with torch.inference_mode():
        for s in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + 64]])
            out.append(torch.nn.functional.normalize(model(x), dim=1).numpy())
    return np.concatenate(out).astype(np.float32)


def write(out, header, rows):
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Report: {out}")


def pct(k, n):
    return f"{k} of {n} ({100 * k / n:.1f}%)" if n else "0 of 0"


def run_folders(a):
    tr = hash_folder(a.train, "train")
    te = hash_folder(a.test, "test")
    tr_sha = {}
    for p, sha, _, _ in tr:
        tr_sha.setdefault(sha, p)
    trh = as_uint64([r[2] for r in tr])
    d_ph, i_ph = min_hamming(as_uint64([r[2] for r in te]), trh)
    d_mi, i_mi = min_hamming(as_uint64([r[3] for r in te]), trh)
    cos = idx = None
    if a.embed:
        etr, ete = embed([r[0] for r in tr]), embed([r[0] for r in te])
        cos, idx = np.zeros(len(te)), np.zeros(len(te), dtype=int)
        for s in range(0, len(te), 1024):
            sim = ete[s:s + 1024] @ etr.T
            idx[s:s + 1024], cos[s:s + 1024] = sim.argmax(1), sim.max(1)
    rows, n = [], len(te)
    flags = {"exact": 0, "phash": 0, "mirror": 0, "embed": 0, "any": 0}
    for k, (p, sha, ph, phm) in enumerate(te):
        exact = sha in tr_sha
        near = d_ph[k] <= a.hamming
        mirror = d_mi[k] <= a.hamming and ph != phm
        emb = bool(cos is not None and cos[k] >= a.cosine)
        hit = exact or near or mirror or emb
        for key, v in (("exact", exact), ("phash", near), ("mirror", mirror), ("embed", emb), ("any", hit)):
            flags[key] += int(v)
        match = tr_sha.get(sha) if exact else tr[i_ph[k]][0] if near else tr[i_mi[k]][0] if mirror else \
            tr[idx[k]][0] if emb else ""
        rows.append([str(p), int(exact), int(d_ph[k]), int(d_mi[k]),
                     "" if cos is None else round(float(cos[k]), 4), int(hit), str(match)])
    print(f"Test images: {n}; training images: {len(tr)}")
    print(f"  identical file in training:            {pct(flags['exact'], n)}")
    print(f"  pHash within {a.hamming} bits of a training image:  {pct(flags['phash'], n)}")
    print(f"  mirrored copy of a training image:     {pct(flags['mirror'], n)}")
    if a.embed:
        print(f"  embedding cosine >= {a.cosine}:            {pct(flags['embed'], n)}")
    print(f"  any of the above:                      {pct(flags['any'], n)}")
    if not a.embed:
        print("  Hash checks miss resized, cropped or re-encoded near copies; add --embed to look for them.")
    if a.out:
        write(a.out, ["test_image", "identical_file", "phash_hamming_nearest", "mirror_hamming_nearest",
                      "embedding_cosine_nearest", "flagged", "matched_training_image"], rows)


def load_split(splits, ds):
    p = Path(splits) / f"{ds}.csv"
    if not p.exists():
        sys.exit(f"No split file {p}. Datasets: " + ", ".join(sorted(x.stem for x in Path(splits).glob("*.csv"))))
    by_sha, by_ph = {}, {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_sha.setdefault(r["sha256"], r["clean_group"])
            by_ph.setdefault(r["phash"], set()).add(r["clean_group"])
    return by_sha, by_ph


def lookup(rows, by_sha, by_ph):
    out = []
    for p, sha, ph, _ in rows:
        if sha in by_sha:
            out.append((p, {by_sha[sha]}, "sha256"))
        elif ph in by_ph:
            out.append((p, by_ph[ph], "phash"))
        else:
            out.append((p, set(), "not found"))
    return out


def run_known(a):
    by_sha, by_ph = load_split(a.splits, a.dataset)
    tr = lookup(hash_folder(a.train, "train"), by_sha, by_ph)
    te = lookup(hash_folder(a.test, "test"), by_sha, by_ph)
    train_groups = set().union(*(g for _, g, _ in tr)) if tr else set()
    rows, leaked, found = [], 0, 0
    for p, g, how in te:
        hit = bool(g & train_groups)
        leaked += int(hit)
        found += int(bool(g))
        rows.append([str(p), how, ";".join(sorted(g)), int(hit)])
    n = len(te)
    nf_tr = sum(1 for _, g, _ in tr if not g)
    print(f"Dataset: {a.dataset}. Test images: {n}; training images: {len(tr)}")
    print(f"  matched to a released group:  test {pct(found, n)}; training {pct(len(tr) - nf_tr, len(tr))}")
    print(f"  test images whose group also has a training image: {pct(leaked, n)}")
    if found < n or nf_tr:
        print("  Unmatched files were changed after download (resized or re-encoded) or are not part of this dataset;"
              " they are not counted as leaked. Use the folders mode with --embed for them.")
    if a.out:
        write(a.out, ["test_image", "matched_by", "clean_groups", "group_in_training"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("folders", help="compare two image folders")
    f.add_argument("--train", required=True)
    f.add_argument("--test", required=True)
    f.add_argument("--hamming", type=int, default=0, help="pHash bits that may differ (default 0: same hash)")
    f.add_argument("--embed", action="store_true", help="also compare DINOv2 embeddings (needs torch and timm)")
    f.add_argument("--cosine", type=float, default=0.95, help="embedding similarity cut-off (default 0.95)")
    f.add_argument("--out", help="CSV report, one row per test image")
    k = sub.add_parser("known", help="use the released clean groups of one of the ten datasets")
    k.add_argument("--dataset", required=True)
    k.add_argument("--train", required=True)
    k.add_argument("--test", required=True)
    k.add_argument("--splits", default=str(Path(__file__).resolve().parents[1] / "splits"))
    k.add_argument("--out", help="CSV report, one row per test image")
    a = ap.parse_args()
    run_folders(a) if a.mode == "folders" else run_known(a)


if __name__ == "__main__":
    main()

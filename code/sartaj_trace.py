"""Trace the Kaggle brain tumour set (Nickparvar) to the SARTAJ set, one of the sources its page names.

SARTAJ: Kaggle sartajbhuvaji/brain-tumor-classification-mri, version 3, 3,264 JPG, read from the downloaded zip.
Match: identical file (SHA-256), or nearest perceptual hash (pHash of the full-size greyscale image, as in the manifest),
also against the left-right mirror. The same matching against the figshare set (labels known) tests SARTAJ's glioma labels.
Output: data/processed/sartaj_hashes.csv; results/finetune/sartaj_trace.csv (one row per Nickparvar image, nearest SARTAJ image);
        results/finetune/sartaj_summary.json; results/finetune/odd_glioma_label_conflicts.csv (odd-sized gliomas that are
        near-copies, DINOv2 cosine >= 0.95 (the main rule), of a training image with another label; pairs compared by a language model that reads images)
Run: python -I -X utf8 code/sartaj_trace.py
"""
import hashlib, io, json, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "raw" / "kaggle__sartajbhuvaji__brain-tumor-classification-mri" / "brain-tumor-classification-mri.zip"
PROC, OUT = ROOT / "data" / "processed", ROOT / "results" / "finetune"
LOOKALIKE = "Testing_glioma_Te-gl_341"  # its nearest training image is a different scan (pairs compared by a language model that reads images, 22 Dec 2026)


def work(names):
    import imagehash
    from PIL import Image, ImageOps
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for n in names:
            raw = z.read(n)
            im = Image.open(io.BytesIO(raw))
            w, h = im.size
            g = im.convert("L")
            rows.append((n, hashlib.sha256(raw).hexdigest(), str(imagehash.phash(g)), str(imagehash.phash(ImageOps.mirror(g))), w, h))
    return rows


def bits(s):
    return np.unpackbits(np.array([int(x, 16) for x in s], dtype=">u8").view(np.uint8).reshape(-1, 8), axis=1).astype(np.int16)


def nearest(a, b):
    """Index of and Hamming distance to the nearest row of b, for every row of a (64-bit hashes)."""
    a, b = bits(a), bits(b)
    d = a.sum(1)[:, None] + b.sum(1)[None] - 2 * (a.astype(np.float32) @ b.astype(np.float32).T).astype(np.int16)
    return d.argmin(1), d.min(1)


def main():
    f = PROC / "sartaj_hashes.csv"
    if not f.exists():
        with zipfile.ZipFile(ZIP) as z:
            names = sorted(i.filename for i in z.infolist() if not i.is_dir())
        with ProcessPoolExecutor(3) as ex:
            rows = [r for part in ex.map(work, [names[i::12] for i in range(12)]) for r in part]
        pd.DataFrame(rows, columns=["path", "sha256", "phash", "phash_mirror", "width", "height"]).sort_values("path").to_csv(f, index=False)
    s = pd.read_csv(f, dtype=str)
    s["split"], s["label"] = s.path.str.split("/").str[0].str.lower(), s.path.str.split("/").str[1].str.replace("_tumor", "").replace("no", "notumor")
    m = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "manifest.csv", dtype=str, keep_default_na=False)
    g = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "groups.csv", dtype={"item_id": str})
    assert (g.item_id.values == m.item_id.values).all()
    m["linked"] = g.group_clean.isin(g.group_clean[(m.split == "train").values]).astype(int).values
    m["odd_glioma"] = ((m.label == "glioma") & ~((m.width == "512") & (m.height == "512"))).astype(int)
    m["same_file"] = m.sha256.isin(s.sha256).astype(int)
    i, d = nearest(m.phash, s.phash)
    j, dm = nearest(m.phash, s.phash_mirror)
    m["ham"], m["ham_mirror"] = d, dm
    for c in ("path", "split", "label", "width", "height"):
        m[f"sartaj_{c}"] = s[c].values[i]
    m[["item_id", "split", "label", "width", "height", "linked", "odd_glioma", "same_file", "ham", "ham_mirror", "sartaj_path",
       "sartaj_split", "sartaj_label", "sartaj_width", "sartaj_height"]].to_csv(OUT / "sartaj_trace.csv", index=False)
    o = m[m.odd_glioma == 1]
    print("odd-sized gliomas:", len(o), "| splits", o.split.value_counts().to_dict(), "| same file", int(o.same_file.sum()))
    print("  Hamming to nearest SARTAJ image:", o.ham.value_counts().sort_index().to_dict())
    k = o[o.ham <= 2]
    print("  matched (<=2):", len(k), "same size", int(((k.width == k.sartaj_width) & (k.height == k.sartaj_height)).sum()),
          "| SARTAJ folder", (k.sartaj_split + "/" + k.sartaj_label).value_counts().to_dict())
    k = m[m.ham <= 2].assign(other=lambda x: ~((x.width == "512") & (x.height == "512")))
    print("all Nickparvar images matched to SARTAJ (<=2), by split, label, size not 512:")
    print(k.groupby(["split", "label", "other"]).size().to_string())
    print("label agreement of matched images:", round(100 * (k.label == k.sartaj_label).mean(), 1))
    c = pd.read_csv(PROC / "brain_figshare_cheng" / "manifest.csv", dtype=str, keep_default_na=False)
    i, d = nearest(s.phash, c.phash)
    s["fig_ham"], s["fig_label"] = d, c.label.values[i]
    for t in (0, 2):
        x = s[s.fig_ham <= t]
        print(f"SARTAJ images matched to figshare (<= {t}): {len(x)}; label in SARTAJ (rows) against figshare (columns)")
        print(pd.crosstab([x.split, x.label], x.fig_label).to_string())
    t = s[(s.split == "testing") & (s.label == "glioma")]
    r = s[(s.split == "training") & (s.label == "glioma")]
    E = np.load(PROC / "brain_nickparvar_kaggle" / "emb_dinov2s.npy").astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    a, b = np.nonzero(m.odd_glioma.values == 1)[0], np.nonzero(((m.split == "train") & (m.label != "glioma")).values)[0]
    C = E[a] @ E[b].T
    x = pd.DataFrame({"test_glioma": m.item_id.values[a], "training_image": m.item_id.values[b][C.argmax(1)],
                      "training_label": m.label.values[b][C.argmax(1)], "cosine": C.max(1)})
    x = x[x.cosine >= 0.95].sort_values("cosine", ascending=False)
    x["same_scan_by_eye"] = (x.test_glioma != LOOKALIKE).astype(int)
    assert len(x) == 6 and x.same_scan_by_eye.sum() == 5
    x.to_csv(OUT / "odd_glioma_label_conflicts.csv", index=False, float_format="%.4f")
    print(x.to_string(index=False))
    more = {"sartaj_test_gliomas": len(t), "sartaj_test_gliomas_in_kaggle_test": int(t.sha256.isin(m.sha256[m.split == "test"]).sum()),
            "sartaj_test_gliomas_from_figshare_le2": int((t.fig_ham <= 2).sum()), "sartaj_train_gliomas": len(r),
            "sartaj_train_gliomas_from_figshare_le2": int((r.fig_ham <= 2).sum()),
            "odd_in_sartaj_test_glioma_folder": int(o.sha256.isin(t.sha256).sum()), "odd_label_conflict_candidates": len(x), "odd_same_scan_other_label": int(x.same_scan_by_eye.sum()),
            "conflicting_training_images": int(x[x.same_scan_by_eye == 1].training_image.nunique())}
    out = {**more, "sartaj_images": len(s), "odd_gliomas": len(o), "odd_same_file": int(o.same_file.sum()), "odd_ham0": int((o.ham == 0).sum()),
           "odd_ham_le2": int((o.ham <= 2).sum()), "unlinked_odd": int((o.linked == 0).sum()),
           "unlinked_odd_ham_le2": int(((o.linked == 0) & (o.ham <= 2)).sum())}
    (OUT / "sartaj_summary.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()

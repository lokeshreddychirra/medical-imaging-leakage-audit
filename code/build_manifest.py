"""Build one manifest per dataset: id, official split, label, group (patient or lesion) id,
SHA-256 of the original image bytes, perceptual hashes, size, and a 256-px copy.

Images are read straight from the downloaded archives/parquet files (nothing is extracted
to disk with archive paths). Run with:
    python -I -X utf8 code/build_manifest.py <dataset> [<dataset> ...]
Datasets: ham10000 brain_figshare_cheng brain_nickparvar_hf alzheimer_kaggle_hf malaria_nlm kermany_pneumonia
"""
import csv
import hashlib
import io
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SIDE = 256
WORKERS = 6
FIELDS = ["dataset", "item_id", "split", "label", "group_id", "source", "sha256",
          "phash", "dhash", "width", "height", "mode"]


def _hashes(img):
    import imagehash
    g = img.convert("L")
    return str(imagehash.phash(g)), str(imagehash.dhash(g))


def process(task):
    """task = (meta dict, raw bytes or None, array or None). Returns manifest row."""
    meta, raw, arr = task
    if arr is not None:
        a = arr.astype(np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9) * 255.0
        img = Image.fromarray(a.astype(np.uint8))
        sha = hashlib.sha256(arr.tobytes()).hexdigest()
    else:
        img = Image.open(io.BytesIO(raw))
        img.load()
        sha = hashlib.sha256(raw).hexdigest()
    w, h = img.size
    mode = img.mode
    ph, dh = _hashes(img)
    small = img.convert("RGB")
    small.thumbnail((SIDE, SIDE))
    out = PROC / meta["dataset"] / "img" / (meta["item_id"] + ".jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    small.save(out, quality=95)
    return {**meta, "sha256": sha, "phash": ph, "dhash": dh, "width": w, "height": h, "mode": mode}


def safe_id(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


# ---------- dataset readers: yield (meta, raw_bytes, array) ----------

def read_ham10000():
    d = RAW / "ham10000"
    meta = {r["image_id"]: r for r in csv.DictReader(open(d / "HAM10000_metadata.csv", encoding="utf-8"))}
    test = {r["image_id"]: r for r in csv.DictReader(open(d / "ISIC2018_Task3_Test_GroundTruth.csv", encoding="utf-8"))}
    for zname, split, table in [("HAM10000_images_part_1.zip", "ham_train", meta),
                                ("HAM10000_images_part_2.zip", "ham_train", meta),
                                ("ISIC2018_Task3_Test_Images.zip", "isic2018_test", test)]:
        with zipfile.ZipFile(d / zname) as z:
            for n in z.namelist():
                base = n.rsplit("/", 1)[-1]
                if "__MACOSX" in n or not base.lower().endswith(".jpg"):
                    continue
                iid = base[:-4]
                r = table.get(iid, {})
                yield ({"dataset": "ham10000", "item_id": iid, "split": split, "label": r.get("dx", ""),
                        "group_id": r.get("lesion_id", ""), "source": zname}, z.read(n), None)


def read_brain_figshare_cheng():
    import h5py
    d = RAW / "brain_figshare_cheng"
    names = {1: "meningioma", 2: "glioma", 3: "pituitary"}
    for zp in sorted(d.glob("brainTumorDataPublic_*.zip")):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if not n.endswith(".mat"):
                    continue
                with h5py.File(io.BytesIO(z.read(n)), "r") as f:
                    cj = f["cjdata"]
                    label = int(np.array(cj["label"]).ravel()[0])
                    pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).ravel() if int(c) > 0)
                    img = np.array(cj["image"]).T
                yield ({"dataset": "brain_figshare_cheng", "item_id": n[:-4], "split": "all",
                        "label": names.get(label, str(label)), "group_id": pid.strip(), "source": zp.name}, None, img)


def read_brain_nickparvar_hf():
    d = RAW / "brain_nickparvar_hf" / "files"
    for p in sorted(d.rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        rel = p.relative_to(d).parts
        split = "train" if rel[0].lower().startswith("train") else "test" if rel[0].lower().startswith("test") else rel[0]
        yield ({"dataset": "brain_nickparvar_hf", "item_id": safe_id("_".join(rel)), "split": split,
                "label": rel[1] if len(rel) > 2 else "", "group_id": "", "source": "/".join(rel)}, p.read_bytes(), None)


def read_alzheimer_kaggle_hf():
    import pyarrow.parquet as pq
    d = RAW / "alzheimer_kaggle_hf"
    names = {0: "Mild_Demented", 1: "Moderate_Demented", 2: "Non_Demented", 3: "Very_Mild_Demented"}
    for split in ("train", "test"):
        t = pq.read_table(d / f"{split}.parquet").to_pylist()
        for i, r in enumerate(t):
            yield ({"dataset": "alzheimer_kaggle_hf", "item_id": f"{split}_{i:05d}", "split": split,
                    "label": names.get(r["label"], str(r["label"])), "group_id": "",
                    "source": (r["image"] or {}).get("path") or ""}, r["image"]["bytes"], None)


def read_malaria_nlm():
    d = RAW / "malaria_nlm"
    owner = {}
    for f in ("patientid_cellmapping_parasitized.csv", "patientid_cellmapping_uninfected.csv"):
        for line in open(d / f, encoding="utf-8", errors="replace"):
            if "," not in line:
                continue
            pid, rest = line.split(",", 1)
            for fn in re.findall(r"[A-Za-z0-9_.\-]+\.png", rest):
                owner[fn] = pid.strip()
    with zipfile.ZipFile(d / "cell_images.zip") as z:
        for n in z.namelist():
            parts = n.split("/")
            if not n.lower().endswith(".png") or len(parts) < 3:
                continue
            fn = parts[-1]
            yield ({"dataset": "malaria_nlm", "item_id": safe_id(parts[-2] + "_" + fn[:-4]), "split": "all",
                    "label": parts[-2], "group_id": owner.get(fn, ""), "source": n}, z.read(n), None)


def kaggle_zip(slug):
    return next((RAW / ("kaggle__" + slug.replace("/", "__"))).glob("*.zip"))


def read_kermany_pneumonia():
    # Kaggle paultimothymooney/chest-xray-pneumonia. The archive holds the data three times
    # (chest_xray/<split>, chest_xray/chest_xray/<split>, __MACOSX); only chest_xray/<split> is read.
    zp = kaggle_zip("paultimothymooney/chest-xray-pneumonia")
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            parts = n.split("/")
            if len(parts) != 4 or parts[0] != "chest_xray" or parts[1] not in ("train", "test", "val"):
                continue
            if not parts[-1].lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            split, label, fn = parts[1], parts[2], parts[3]
            m = re.match(r"(person\d+)_", fn) or re.match(r"(NORMAL2-IM-\d+)", fn, re.I) or re.match(r"(IM-\d+)", fn)
            sub = ("bacteria" if "bacteria" in fn.lower() else "virus" if "virus" in fn.lower() else "")
            yield ({"dataset": "kermany_pneumonia", "item_id": safe_id(split + "_" + label + "_" + fn.rsplit(".", 1)[0]),
                    "split": split, "label": label + (":" + sub if sub else ""),
                    "group_id": (label + ":" + m.group(1)) if m else "", "source": n}, z.read(n), None)


def _folder_zip(dataset, slug, keep, split_of, label_of):
    with zipfile.ZipFile(kaggle_zip(slug)) as z:
        for n in z.namelist():
            parts = n.split("/")
            if "__MACOSX" in n or not keep(parts):
                continue
            yield ({"dataset": dataset, "item_id": safe_id("_".join(parts[-3:]).rsplit(".", 1)[0]), "split": split_of(parts),
                    "label": label_of(parts), "group_id": "", "source": n}, z.read(n), None)


def read_brain_nickparvar_kaggle():
    return _folder_zip("brain_nickparvar_kaggle", "masoudnickparvar/brain-tumor-mri-dataset",
                       lambda p: len(p) == 3 and p[-1].lower().endswith((".jpg", ".jpeg", ".png")),
                       lambda p: "train" if p[0].lower().startswith("train") else "test", lambda p: p[1])


def read_covid_radiography():
    return _folder_zip("covid_radiography", "tawsifurrahman/covid19-radiography-database",
                       lambda p: len(p) == 4 and p[2] == "images" and p[-1].lower().endswith(".png"),
                       lambda p: "all", lambda p: p[1])


def read_busi_ultrasound():
    return _folder_zip("busi_ultrasound", "aryashah2k/breast-ultrasound-images-dataset",
                       lambda p: len(p) == 3 and p[-1].lower().endswith(".png") and "_mask" not in p[-1].lower(),
                       lambda p: "all", lambda p: p[1])


def read_lc25000_histology():
    return _folder_zip("lc25000_histology", "andrewmvd/lung-and-colon-cancer-histopathological-images",
                       lambda p: len(p) == 4 and p[-1].lower().endswith((".jpeg", ".jpg")),
                       lambda p: "all", lambda p: p[2])


def read_aptos_dr224():
    # Gaussian-filtered 224-px copy of APTOS 2019 training images; the .pkl file is never opened.
    return _folder_zip("aptos_dr224", "sovitrath/diabetic-retinopathy-224x224-gaussian-filtered",
                       lambda p: len(p) == 4 and p[-1].lower().endswith(".png"),
                       lambda p: "all", lambda p: p[2])


READERS = {k[5:]: v for k, v in globals().items() if k.startswith("read_")}


def build(name):
    rows = []
    with ProcessPoolExecutor(WORKERS) as ex:
        batch = []
        for task in READERS[name]():
            batch.append(task)
            if len(batch) >= 256:
                rows += list(ex.map(process, batch))
                batch = []
        if batch:
            rows += list(ex.map(process, batch))
    out = PROC / name / "manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    groups = sum(1 for r in rows if r["group_id"])
    print(f"{name}: {len(rows)} images, {groups} with group id, splits "
          f"{sorted({r['split'] for r in rows})}", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        build(name)

"""Download the P12 datasets into data/raw/<dataset>/ and log size and SHA-256.

Approved by Lokesh Reddy Chirra on 2026-12-21. Sources are public; licences are
recorded in docs/plan.md. Run with: python -I -X utf8 code/download_data.py
"""
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOG = ROOT / "results" / "download_log.json"
UA = {"User-Agent": "research-download/1.0"}
DV = "https://dataverse.harvard.edu/api/access/datafile/"
NLM = "https://data.lhncbc.nlm.nih.gov/public/Malaria/"

FILES = {
    "ham10000": [
        (DV + "3172585", "HAM10000_images_part_1.zip"),
        (DV + "3172584", "HAM10000_images_part_2.zip"),
        (DV + "4338392?format=original", "HAM10000_metadata.csv"),
        (DV + "3855824", "ISIC2018_Task3_Test_Images.zip"),
        (DV + "6924466?format=original", "ISIC2018_Task3_Test_GroundTruth.csv"),
    ],
    "brain_figshare_cheng": [
        ("https://ndownloader.figshare.com/files/3381290", "brainTumorDataPublic_1-766.zip"),
        ("https://ndownloader.figshare.com/files/3381296", "brainTumorDataPublic_767-1532.zip"),
        ("https://ndownloader.figshare.com/files/3381293", "brainTumorDataPublic_1533-2298.zip"),
        ("https://ndownloader.figshare.com/files/3381302", "brainTumorDataPublic_2299-3064.zip"),
        ("https://ndownloader.figshare.com/files/7005344", "cvind.mat"),
        ("https://ndownloader.figshare.com/files/51340418", "README_2024.txt"),
    ],
    "alzheimer_kaggle_hf": [
        ("https://huggingface.co/datasets/Falah/Alzheimer_MRI/resolve/main/data/train-00000-of-00001-c08a401c53fe5312.parquet", "train.parquet"),
        ("https://huggingface.co/datasets/Falah/Alzheimer_MRI/resolve/main/data/test-00000-of-00001-44110b9df98c5585.parquet", "test.parquet"),
        ("https://huggingface.co/datasets/Falah/Alzheimer_MRI/resolve/main/README.md", "README.md"),
    ],
    "malaria_nlm": [
        (NLM + "cell_images.zip", "cell_images.zip"),
        (NLM + "patientid_cellmapping_parasitized.csv", "patientid_cellmapping_parasitized.csv"),
        (NLM + "patientid_cellmapping_uninfected.csv", "patientid_cellmapping_uninfected.csv"),
    ],
}


def hf_parquet_files(repo):
    """List the auto-converted parquet files for a Hugging Face dataset."""
    url = f"https://huggingface.co/api/datasets/{repo}/parquet"
    data = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
    out = []
    for config, splits in data.items():
        for split, urls in splits.items():
            for i, u in enumerate(urls):
                out.append((u, f"{config}_{split}_{i:03d}.parquet"))
    return out


def fetch(dataset, url, name, tries=4):
    dest_dir = RAW / dataset
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 0:
        status = "already present"
    else:
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, tries + 1):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp.replace(dest)
                status = "downloaded"
                break
            except Exception as e:  # network errors: retry with backoff
                status = f"failed: {str(e)[:120]}"
                time.sleep(5 * attempt)
        if not dest.exists():
            return {"dataset": dataset, "file": name, "url": url, "status": status}
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"dataset": dataset, "file": name, "url": url, "status": status,
            "bytes": dest.stat().st_size, "sha256": h.hexdigest()}


def main():
    jobs = [(d, u, n) for d, files in FILES.items() for u, n in files]
    try:
        jobs += [("brain_nickparvar_hf", u, n) for u, n in
                 hf_parquet_files("BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-dataset")]
    except Exception as e:
        print("brain_nickparvar_hf parquet listing failed:", e, file=sys.stderr)
    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(lambda j: fetch(*j), jobs))
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps({"run": time.strftime("%Y-%m-%d %H:%M"), "files": results}, indent=1))
    for r in results:
        print(r["dataset"], r["file"], r["status"], round(r.get("bytes", 0) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()

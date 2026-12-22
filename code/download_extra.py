"""Second download pass (2026-12-21).

1. Brain tumour MRI (Nickparvar) original image files from the Hugging Face copy,
   keeping the official Training/ and Testing/ folders (the auto-parquet copy has no image bytes).
2. Kermany pneumonia chest X-ray from Mendeley Data (retry; HTTP 502 earlier).
Run with: python -I -X utf8 code/download_extra.py
"""
import json
import time
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "research-download/1.0"}
log = {"run": time.strftime("%Y-%m-%d %H:%M")}

dest = RAW / "brain_nickparvar_hf" / "files"
dest.mkdir(parents=True, exist_ok=True)
try:
    snapshot_download(repo_id="BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset", repo_type="dataset",
                      local_dir=str(dest), max_workers=8)
    n = sum(1 for p in dest.rglob("*.jpg"))
    log["brain_nickparvar_hf"] = {"status": "ok", "jpg_files": n}
except Exception as e:
    log["brain_nickparvar_hf"] = {"status": f"failed: {str(e)[:200]}"}


def get_json(url):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())


kdir = RAW / "kermany_pneumonia"
kdir.mkdir(parents=True, exist_ok=True)
for attempt in range(1, 5):
    try:
        files = get_json("https://data.mendeley.com/public-api/datasets/rscbjbr9sj/files?folder_id=root&version=2")
        log["kermany_listing_v2"] = [(f.get("filename"), f.get("size")) for f in files]
        cxr = [f for f in files if "chest" in (f.get("filename") or "").lower()]
        if not cxr:
            log["kermany_pneumonia"] = {"status": "no chest X-ray file in version 2 listing"}
            break
        f = cxr[0]
        url = f["content_details"]["download_url"]
        out = kdir / f["filename"]
        if not out.exists():
            tmp = out.with_suffix(out.suffix + ".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(out)
        log["kermany_pneumonia"] = {"status": "ok", "file": f["filename"], "bytes": out.stat().st_size}
        break
    except Exception as e:
        log["kermany_pneumonia"] = {"status": f"failed attempt {attempt}: {str(e)[:150]}"}
        time.sleep(20 * attempt)

(ROOT / "results" / "download_extra_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1)[:1500])

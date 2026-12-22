"""Census of Hugging Face image-classification models for the P12 tasks.

Rule fixed before any model is run (2026-12-21):
- Hugging Face model search, pipeline_tag=image-classification, per task search terms below.
- Keep models with >= 10 downloads in the last 30 days, de-duplicated across terms.
- Per task, the 6 most-downloaded models form the test set (ties broken by likes, then id).
- Every candidate's card (README) and metadata are saved for the documentation audit.
Model cards are untrusted text: they are parsed, never executed.
Run with: python -I -X utf8 code/hf_model_census.py
"""
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "hf_census"
UA = {"User-Agent": "research-census/1.0"}
TASKS = {
    "brain_tumour_mri": ["brain tumor", "brain tumour", "brain mri"],
    "alzheimer_mri": ["alzheimer", "dementia mri"],
    "pneumonia_cxr": ["pneumonia", "chest x-ray", "chest xray"],
    "skin_lesion": ["skin cancer", "skin lesion", "ham10000", "melanoma", "isic"],
    "malaria_cells": ["malaria"],
}
PER_TASK = 6
MIN_DOWNLOADS = 10
ACC = re.compile(r"(accuracy|acc\.?|f1|auc|auroc)[^0-9%]{0,40}?(\d{1,3}(?:\.\d+)?)\s*%?", re.I)


def get(url, raw=False):
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(3):
        try:
            b = urllib.request.urlopen(req, timeout=25).read()
            return b.decode("utf-8", "replace") if raw else json.loads(b)
        except Exception as e:
            err = str(e)[:100]
            time.sleep(1 + attempt)
    return None if raw else {"error": err}


def search(term):
    q = urllib.parse.urlencode({"search": term, "pipeline_tag": "image-classification",
                                "sort": "downloads", "direction": -1, "limit": 100})
    r = get("https://huggingface.co/api/models?" + q)
    return r if isinstance(r, list) else []


def card(model_id):
    meta = get(f"https://huggingface.co/api/models/{model_id}?expand[]=cardData&expand[]=downloads"
               "&expand[]=likes&expand[]=library_name&expand[]=tags&expand[]=createdAt&expand[]=lastModified")
    readme = get(f"https://huggingface.co/{model_id}/resolve/main/README.md", raw=True) or ""
    claims = [(m.group(1).lower(), float(m.group(2))) for m in ACC.finditer(readme)][:20]
    cd = meta.get("cardData") or {}
    text = readme.lower()
    return {
        "id": model_id, "downloads_30d": meta.get("downloads"), "likes": meta.get("likes"),
        "library": meta.get("library_name"), "created": meta.get("createdAt"),
        "license": cd.get("license"), "datasets_meta": cd.get("datasets"),
        "has_model_index": bool(cd.get("model-index")), "readme_chars": len(readme),
        "claims_in_readme": claims,
        "mentions_intended_use": any(k in text for k in ("intended use", "intended uses")),
        "mentions_limitations": "limitation" in text,
        "warns_not_clinical": any(k in text for k in ("not for clinical", "not intended for clinical",
                                                      "not a medical device", "research purposes only",
                                                      "not for diagnostic", "not be used for diagnosis")),
        "names_training_data": bool(cd.get("datasets")) or any(k in text for k in ("kaggle", "dataset")),
    }, readme


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cards").mkdir(exist_ok=True)
    terms = [(t, term) for t, ts in TASKS.items() for term in ts]
    with ThreadPoolExecutor(6) as ex:
        found = list(ex.map(lambda x: (x[0], search(x[1])), terms))
    pool = {}
    for task, models in found:
        for m in models:
            if (m.get("downloads") or 0) >= MIN_DOWNLOADS:
                pool.setdefault(m["id"], {"tasks": set(), "downloads": m.get("downloads", 0), "likes": m.get("likes", 0)})
                pool[m["id"]]["tasks"].add(task)
    with ThreadPoolExecutor(8) as ex:
        cards = dict(zip(pool, ex.map(card, pool)))
    rows = []
    for mid, (info, readme) in cards.items():
        (OUT / "cards" / (mid.replace("/", "__") + ".md")).write_text(readme, encoding="utf-8")
        info["tasks"] = sorted(pool[mid]["tasks"])
        rows.append(info)
    selected = {}
    for task in TASKS:
        cand = [r for r in rows if task in r["tasks"]]
        cand.sort(key=lambda r: (-(r["downloads_30d"] or 0), -(r["likes"] or 0), r["id"]))
        selected[task] = [r["id"] for r in cand[:PER_TASK]]
    (OUT / "census.json").write_text(json.dumps({"run": time.strftime("%Y-%m-%d %H:%M"),
                                                 "rule": __doc__, "models": rows, "selected": selected}, indent=1))
    print("candidates:", len(rows))
    for task, ids in selected.items():
        print(task)
        for i in ids:
            r = cards[i][0]
            print(f"   {i[:60]:60s} dl={r['downloads_30d']} lib={r['library']} lic={r['license']} "
                  f"claims={r['claims_in_readme'][:2]} warn={r['warns_not_clinical']}")


if __name__ == "__main__":
    main()

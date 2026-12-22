"""Structured extraction from PubMed abstracts with DeepSeek (non-thinking, temperature 0).

For each paper (dataset D, abstract) the model returns: whether the study uses D, the main
held-out TEST accuracy reported for D (not training/validation, not another dataset), the
split level stated, and whether an external test set is reported. A random 100
are written out for checking (code/make_check_sheet.py).
Abstracts are public PubMed text. Cost is logged to shared/deepseek_usage.csv; hard cap US$3.
Run with: python -I -X utf8 code/llm_extract.py
"""
import csv
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parents[1]
LIT = ROOT / "results" / "literature"
LOG = PROJ / "shared" / "deepseek_usage.csv"
MODEL, URL = "deepseek-v4-pro", "https://api.deepseek.com/chat/completions"
PRICE_IN, PRICE_OUT = 1.32, 3.96  # US$ per million tokens (upper bound, read 2026-12-20)
CAP_USD, BATCH = 3.0, 8
NAMES = {
    "ham10000": "HAM10000 (skin lesion dermoscopy)", "kermany_pneumonia": "Kermany pediatric chest X-ray pneumonia dataset (Kaggle 'Chest X-Ray Images (Pneumonia)')",
    "brain_tumour_mri": "public brain tumour MRI classification datasets (Kaggle Nickparvar / figshare Cheng / Br35H / SARTAJ)",
    "alzheimer_mri": "Kaggle Alzheimer's MRI 4-class dataset", "malaria_cells": "NIH/NLM malaria cell images dataset",
    "covid_radiography": "COVID-19 Radiography Database (Kaggle)", "busi_ultrasound": "BUSI breast ultrasound dataset",
    "lc25000_histology": "LC25000 lung and colon histopathology dataset", "aptos_retinopathy": "APTOS 2019 diabetic retinopathy dataset",
}
PROMPT = """You extract facts from medical AI abstracts. For each item, read ONLY the abstract and return one JSON object.
Fields:
- "pmid": copy it.
- "uses_dataset": "yes" if the study trains or tests on the named dataset, "no" if not, "unclear".
- "test_accuracy_pct": the main accuracy (as a percent, 0-100) that the abstract reports on a held-out TEST set of the
  named dataset for the authors' proposed method. Not training or validation accuracy. Not another dataset. Not AUC,
  F1, sensitivity or Dice. If several test accuracies are given for the named dataset (e.g. binary and multiclass), use
  the highest. If no such number is stated, null.
- "split_level": "patient-or-lesion" if the abstract says the split was by patient, subject or lesion; "image" if it says
  images were split randomly at image level; otherwise "not stated".
- "external_test": "yes" if a separate external/independent dataset was used for testing, else "no".
- "evidence": the shortest exact quote (max 25 words) supporting test_accuracy_pct, or "".
Return a JSON array with one object per item, in the same order, and nothing else.
"""


def key():
    k = os.environ.get("DEEPSEEK_API_KEY")
    if not k:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "DEEPSEEK_API_KEY")[0]
    return k


def call(items, k):
    text = PROMPT + "\nItems:\n" + json.dumps(items, ensure_ascii=False)
    body = {"model": MODEL, "max_tokens": 3000, "temperature": 0, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": text}]}
    req = urllib.request.Request(URL, json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + k})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    u = d["usage"]
    cost = (u["prompt_tokens"] * PRICE_IN + u["completion_tokens"] * PRICE_OUT) / 1e6
    with open(LOG, "a", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerow([dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), d.get("model"),
                                 "p12_llm_extract", "", u["prompt_tokens"], u["completion_tokens"], f"{cost:.4f}"])
    out = d["choices"][0]["message"]["content"].strip()
    if out.startswith("```"):
        out = out.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(out), cost


def main():
    c = pd.read_csv(LIT / "census.csv", dtype=str)
    c = c[c.review_flag == "0"].drop_duplicates(["dataset", "pmid"])
    dest = LIT / "llm_extraction.jsonl"
    done = set()
    if dest.exists():
        done = {(r["dataset"], r["pmid"]) for r in map(json.loads, dest.read_text(encoding="utf-8").splitlines())}
    todo = [r for r in c.to_dict("records") if (r["dataset"], r["pmid"]) not in done and str(r.get("abstract", "")).strip()
            not in ("", "nan")]
    if len(sys.argv) > 1:  # optional limit for a smoke test
        todo = todo[:int(sys.argv[1])]
    k, spent = key(), 0.0
    for i in range(0, len(todo), BATCH):
        if spent > CAP_USD:
            print("cost cap reached", spent)
            break
        chunk = todo[i:i + BATCH]
        items = [{"pmid": r["pmid"], "dataset": NAMES[r["dataset"]], "title": r["title"], "abstract": r["abstract"]} for r in chunk]
        for attempt in range(3):
            try:
                res, cost = call(items, k)
                spent += cost
                byid = {str(x.get("pmid")): x for x in res}
                with open(dest, "a", encoding="utf-8") as fh:
                    for r in chunk:
                        x = byid.get(r["pmid"], {})
                        fh.write(json.dumps({"dataset": r["dataset"], "pmid": r["pmid"], **{k2: x.get(k2) for k2 in
                                 ("uses_dataset", "test_accuracy_pct", "split_level", "external_test", "evidence")}}) + "\n")
                break
            except (urllib.error.URLError, json.JSONDecodeError, KeyError, ValueError) as e:
                print("retry", i, str(e)[:100])
                time.sleep(5 * (attempt + 1))
        if i % (BATCH * 10) == 0:
            print(f"{i + len(chunk)}/{len(todo)} spent<=US${spent:.3f}", flush=True)
    print(f"done; spent<=US${spent:.3f}")


if __name__ == "__main__":
    main()

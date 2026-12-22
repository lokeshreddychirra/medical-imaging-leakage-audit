"""Rule-based flags over all extracted literature records, to find likely extraction errors for reading.

Usage: python code/audit_flags.py   -> results/literature/audit_flags.csv
"""
import json
import re
from pathlib import Path

import pandas as pd

LIT = Path(__file__).resolve().parents[1] / "results" / "literature"
NAMED = {
    "ham10000": r"ham[\s-]?10[,\s]?000|ham10k|human against machine|isic[\s-]?2018",
    "kermany_pneumonia": r"kermany|kaggle|guangzhou|5,?8[56]\d|chest x-?ray images \(pneumonia\)|pediatric|paediatric",
    "brain_tumour_mri": r"figshare|kaggle|br35h|sartaj|nickparvar|cheng|7,?02[23]|3,?064|3,?264",
    "alzheimer_mri": r"kaggle|6,?400", "malaria_cells": r"nih|nlm|27,?558|national (institutes?|library)|malaria",
    "covid_radiography": r"radiography (database|dataset)|kaggle|21,?165",
    "busi_ultrasound": r"\bbusi\b|breast ultrasound image|780|al-?dhabyani|baheya", "lc25000_histology": r"lc[\s-]?25[,\s]?000|25,?000",
    "aptos_retinopathy": r"aptos|asia pacific|3,?662",
}
OTHER = (r"oasis|adni|brats|tcia|rembrandt|isic[\s-]?20(16|17|19|20|24)|isic archive|ph2|bcn20000|padufes|derm7pt|dermnet|eyepacs|"
         r"messidor|idrid|\bddr\b|odir|rfmid|drive\b|breakhis|bach\b|nct-crc|crc-val|kather|iq-oth|mias|ddsm|inbreast|udiat|dataset b|"
         r"oasbud|bus-?bra|thyroid|covidx|covid-?ct|chexpert|mimic|nih chest|chestx-?ray14|rsna|shenzhen|montgomery|kvasir|cvc|ixi|"
         r"in-house|private|own dataset|collected|hospital|clinical dataset|medmnist|cifar")


def sents(t):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z(])", t)


c = pd.read_csv(LIT / "census.csv", dtype={"pmid": str}).query("review_flag == 0")
x = pd.DataFrame([json.loads(l) for l in (LIT / "llm_extraction.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
x["pmid"] = x.pmid.astype(str)
d = x.merge(c[["dataset", "pmid", "year", "journal", "title", "abstract"]], on=["dataset", "pmid"])
assert len(d) == len(x) == 910
rows = []
for r in d.itertuples():
    t = f"{r.title}. {r.abstract}"
    low = t.lower()
    f, a = [], r.test_accuracy_pct
    named = re.search(NAMED[r.dataset], low)
    if not named:
        f.append("named-set-absent")
    if a == a and a is not None:
        s = f"{a:g}"
        pat = re.compile(rf"(?<![\d.]){re.escape(s)}0*(?!\.?\d)")
        frac = re.compile(rf"(?<![\d.])0?\.{str(round(a*100)).rjust(4,'0').rstrip('0')}0*(?!\d)")
        hit = [q for q in sents(t) if pat.search(q) or frac.search(q)]
        ctx = " ".join(hit).lower()
        if not hit:
            f.append("number-not-found")
        if hit and "accura" not in ctx:
            f.append("no-accuracy-word")
        if re.search(r"segment|pixel", ctx) or re.search(r"segment", r.title.lower()):
            f.append("segmentation")
        if re.search(r"validation acc|validat\w+ (set|data)|training acc|train\w* acc", ctx):
            f.append("validation-or-training")
        if re.search(OTHER, ctx):
            f.append("other-set-in-sentence")
        elif re.search(OTHER, low):
            f.append("other-set-in-abstract")
        if re.search(r"combin\w+ (of )?(\w+ ){0,3}(data|sets?)|merg\w+|pooled|integrat\w+ (\w+ ){0,3}datasets|(three|four|five|six|several|multiple|two) (\w+ ){0,3}(datasets|databases)", low):
            f.append("several-sets")
        nums = [float(n) for n in re.findall(r"(\d{2,3}(?:\.\d+)?)\s?%", " ".join(q for q in sents(t) if "accura" in q.lower())) if float(n) <= 100]
        if nums and max(nums) > a + 0.05:
            f.append(f"higher-acc-in-abstract:{max(nums):g}")
        if re.search(r"cross-?validation|fold", ctx):
            f.append("cv")
    elif re.search(r"accura\w*[^.%]{0,80}\d{2}(\.\d+)?\s?%|\d{2}(\.\d+)?\s?%[^.]{0,40}accura|accura\w*[^.%]{0,60}0?\.\d{2,4}", low):
        f.append("blank-but-accuracy-stated")
    ext = re.search(r"cross-?dataset|external(ly)?\b|independent (test|dataset|cohort|validation)|unseen dataset|generali[sz]\w+ (on|to|across) (\w+ ){0,3}(dataset|data)", low)
    if r.external_test == "no" and ext:
        f.append("external-missed?")
    if r.split_level != "patient-or-lesion" and re.search(r"(patient|subject|lesion|slide)[\s-]?(level|wise|independent|disjoint|grouped|stratified|aware)|group(ed)?[\s-]?(k-?fold|split)|leakage|leak-free|by patient", low):
        f.append("split-missed?")
    rows.append({"dataset": r.dataset, "pmid": r.pmid, "acc": a, "uses": r.uses_dataset, "split": r.split_level,
                 "ext": r.external_test, "flags": ";".join(f), "title": r.title})
o = pd.DataFrame(rows)
o.to_csv(LIT / "audit_flags.csv", index=False)
k = o["flags"].str.split(";").explode().str.replace(r":.*", "", regex=True)
print(k[k != ""].value_counts().to_string())
print("rows with any flag", (o["flags"] != "").sum(), "| with accuracy", o.acc.notna().sum(), "| accuracy rows unflagged", ((o["flags"] == "") & o.acc.notna()).sum())

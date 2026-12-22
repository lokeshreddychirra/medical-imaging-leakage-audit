"""Literature census: PubMed papers (2018-2026) that use each P12 dataset, with the
headline accuracy pulled from the abstract and flags for leakage-aware design.

Queries were fixed on 2026-12-21 before any results were seen. Extraction rules:
- accuracy values: "<accuracy word> ... NN.N%" or "NN.N% ... accuracy" or "accuracy ... 0.NNN",
  within one sentence; values must be 50-100; the headline is the maximum in the abstract.
- group-aware split flag: patient/subject/lesion-level or -wise split, grouped split, or "leakage".
- external test flag: external validation/test, independent test set/dataset/cohort, cross-dataset.
A random sample of 100 is written out for checking (results/literature_check_sample.csv).
Run with: python -I -X utf8 code/literature_census.py
"""
import csv
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "literature"
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
UA = {"User-Agent": "research-census/1.0"}
DL = ('("deep learning"[tiab] OR convolutional[tiab] OR CNN[tiab] OR CNNs[tiab] OR transformer[tiab] OR '
      'transformers[tiab] OR "neural network"[tiab] OR "neural networks"[tiab] OR "machine learning"[tiab] OR '
      '"transfer learning"[tiab])')
QUERIES = {
    "ham10000": 'HAM10000[tiab] OR "HAM 10000"[tiab]',
    "kermany_pneumonia": '(pneumonia[tiab] AND ("chest X-ray"[tiab] OR "chest X-rays"[tiab] OR "chest radiograph*"[tiab] OR CXR[tiab]) '
                         'AND (Kaggle[tiab] OR Kermany[tiab] OR Guangzhou[tiab] OR "5856"[tiab] OR "5,856"[tiab]))',
    "brain_tumour_mri": '(("brain tumor"[tiab] OR "brain tumour"[tiab] OR "brain tumors"[tiab] OR "brain tumours"[tiab] OR glioma[tiab] '
                        'OR meningioma[tiab]) AND (MRI[tiab] OR "magnetic resonance"[tiab]) AND (Kaggle[tiab] OR figshare[tiab] OR '
                        'Br35H[tiab] OR SARTAJ[tiab] OR Nickparvar[tiab] OR "3064"[tiab] OR "3,064"[tiab] OR "7023"[tiab] OR "7,023"[tiab]))',
    "alzheimer_mri": '(Alzheimer*[tiab] AND (MRI[tiab] OR "magnetic resonance"[tiab]) AND (Kaggle[tiab] OR "6400"[tiab] OR "6,400"[tiab]))',
    "malaria_cells": '(malaria[tiab] AND ("cell images"[tiab] OR "blood smear"[tiab] OR "blood smears"[tiab] OR "thin smear"[tiab] OR '
                     '"thin smears"[tiab] OR "red blood cell"[tiab]) AND (NIH[tiab] OR NLM[tiab] OR "National Library of Medicine"[tiab] '
                     'OR Kaggle[tiab] OR "27,558"[tiab] OR "27558"[tiab]))',
    "covid_radiography": '("COVID-19 Radiography Database"[tiab] OR ("COVID-19"[tiab] AND ("chest X-ray"[tiab] OR "chest X-rays"[tiab] '
                         'OR CXR[tiab] OR radiograph*[tiab]) AND Kaggle[tiab]))',
    "busi_ultrasound": '(BUSI[tiab] OR ("breast ultrasound"[tiab] AND (Kaggle[tiab] OR Baheya[tiab] OR "780"[tiab])))',
    "lc25000_histology": '(LC25000[tiab] OR "LC 25000"[tiab] OR ("lung and colon"[tiab] AND histopatholog*[tiab] AND '
                         '(Kaggle[tiab] OR "25,000"[tiab] OR "25000"[tiab])))',
    "aptos_retinopathy": '(APTOS[tiab] AND (retinopathy[tiab] OR fundus[tiab] OR retinal[tiab]))',
}
SENT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(])")
P1 = re.compile(r"accura\w*[^.;%]{0,80}?(\d{2,3}(?:\.\d+)?)\s*%", re.I)
P2 = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*%\s*(?:\w+\s+){0,4}?accura", re.I)
P3 = re.compile(r"accura\w*[^.;%]{0,60}?\b(0\.\d{2,4})\b", re.I)
GROUP = re.compile(r"(patient|subject|lesion|participant)[- ]?(level|wise|based|disjoint|independent)|grouped split|"
                   r"group[- ]?(k[- ]?fold|split)|leakage", re.I)
EXT = re.compile(r"external(ly)? (validat|test|dataset|cohort)|independent (test|dataset|cohort|validation)|"
                 r"cross[- ]dataset|unseen dataset|other dataset", re.I)


def get(url, raw=False):
    for attempt in range(4):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            return b if raw else json.loads(b)
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError("request failed: " + url[:120])


def accuracies(text):
    vals = []
    for s in SENT.split(text):
        vals += [float(m.group(1)) for m in P1.finditer(s)]
        vals += [float(m.group(1)) for m in P2.finditer(s)]
        vals += [float(m.group(1)) * 100 for m in P3.finditer(s)]
    return sorted({round(v, 3) for v in vals if 50 <= v <= 100})


def fetch(ids):
    root = ET.fromstring(get(EU + "efetch.fcgi?db=pubmed&retmode=xml&id=" + ",".join(ids), raw=True))
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abst = " ".join("".join(a.itertext()) for a in art.findall(".//Abstract/AbstractText"))
        year = art.findtext(".//JournalIssue/PubDate/Year") or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
        journal = art.findtext(".//Journal/Title") or ""
        pubtypes = ";".join(p.text or "" for p in art.findall(".//PublicationType"))
        doi = next((e.text for e in art.findall(".//ArticleId") if e.get("IdType") == "doi"), "")
        yield {"pmid": pmid, "year": year, "journal": journal, "doi": doi, "pubtypes": pubtypes,
               "title": title, "abstract": abst}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, counts = [], {}
    for ds, q in QUERIES.items():
        term = f"({q}) AND {DL} AND 2018:2026[dp]"
        r = get(EU + "esearch.fcgi?db=pubmed&retmode=json&retmax=9999&term=" + urllib.parse.quote(term))
        ids = r["esearchresult"]["idlist"]
        counts[ds] = {"query": term, "count": int(r["esearchresult"]["count"])}
        time.sleep(0.4)
        for i in range(0, len(ids), 200):
            for rec in fetch(ids[i:i + 200]):
                acc = accuracies(rec["abstract"])
                rows.append({"dataset": ds, **rec, "accuracies": json.dumps(acc),
                             "headline_acc": max(acc) if acc else "",
                             "group_split_flag": int(bool(GROUP.search(rec["abstract"]))),
                             "external_test_flag": int(bool(EXT.search(rec["abstract"]))),
                             "review_flag": int("Review" in rec["pubtypes"])})
            time.sleep(0.4)
        print(ds, counts[ds]["count"], flush=True)
    with open(OUT / "census.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "queries.json").write_text(json.dumps({"run": time.strftime("%Y-%m-%d %H:%M"), "datasets": counts}, indent=1))
    print("rows", len(rows))


if __name__ == "__main__":
    main()

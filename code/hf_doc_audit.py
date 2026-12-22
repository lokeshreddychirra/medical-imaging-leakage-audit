"""Documentation audit of every candidate Hugging Face model card (results/hf_census/cards, 298 cards).

Stricter than the flags in census.json: a section heading followed only by the Trainer's
"More information needed" placeholder does not count. Cards are untrusted text: parsed with
yaml.safe_load and regular expressions, never executed.

Items per card
  template            auto-generated Trainer card or "More information needed" placeholder present
  licence             licence given in the card metadata
  training_data       metadata names a dataset other than 'imagefolder', or the text names a known source
  intended_use        an intended-use section with real content
  limits_or_warning   a limitations section with real content, or an explicit not-for-clinical-use warning
  clinical_warning    explicit warning against clinical or diagnostic use
  accuracy_claim      an accuracy value in the model-index or the text; headline = model-index value, else highest in text
  mentions_test_set   the card mentions a test or held-out set
doc_score = licence + training_data + intended_use + limits_or_warning (0-4)
Agreement with the hand-read training-data column (claims_hand.csv) is printed for the 26 tested models.
Output: results/hf_census/doc_audit.csv and doc_audit_summary.json
"""
import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CEN = ROOT / "results" / "hf_census"
SOURCES = re.compile(r"kaggle|figshare|ham\s?10000|\bisic\b|kermany|mendeley|medmnist|brats|\boasis\b|\badni\b|\bnih\b|"
                     r"huggingface\.co/datasets|zenodo|physionet|\brsna\b|chexpert|mimic|\bnlm\b|lc25000|\bbusi\b|aptos|messidor|"
                     r"eyepacs|dermnet|pad-ufes|guangzhou|tanzania|dataverse", re.I)
WARN = re.compile(r"not\s+(be\s+)?(intended|meant|suitable|approved|designed|a substitute)?\s*(to be used\s+)?for\s+(clinical|medical|diagnos)|"
                  r"not\s+(a\s+)?(medical|diagnostic)\s+device|research\s+(use|purposes?)\s+only|educational\s+(use|purposes?)\s+only|"
                  r"consult\s+(a|your)\s+(doctor|physician|medical|healthcare|qualified)|should\s+not\s+be\s+used\s+(for|as|in)\s+(clinical|medical|diagnos)|"
                  r"not\s+(be\s+)?used\s+(for|as|in)\s+(clinical|medical|diagnos)", re.I)
PLACEHOLDER = "more information needed"


def split_card(text):
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end > 0:
            try:
                meta = yaml.safe_load(text[3:end]) or {}
            except yaml.YAMLError:
                meta = {}
            return (meta if isinstance(meta, dict) else {}), text[end + 4:]
    return {}, text


def section(body, pattern):
    """Text under the first heading matching pattern, up to the next heading of any level."""
    m = re.search(rf"^#+[^\n]*{pattern}[^\n]*$", body, re.I | re.M)
    if not m:
        return None
    rest = body[m.end():]
    nxt = re.search(r"^#+\s", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def real(txt):
    if txt is None:
        return False
    t = re.sub(r"<!--.*?-->", "", txt, flags=re.S).strip().lower()
    return len(t) > 30 and PLACEHOLDER not in t


def accuracies(meta, body):
    """(model-index accuracy values, accuracy values found in the text)."""
    vals = []
    for mi in meta.get("model-index") or []:
        for r in (mi or {}).get("results") or []:
            for mt in (r or {}).get("metrics") or []:
                if isinstance(mt, dict) and "acc" in str(mt.get("type", "")).lower() and isinstance(mt.get("value"), (int, float)):
                    vals.append(float(mt["value"]))
    txt = []
    for v in re.findall(r"accuracy\W{0,6}(?:of|is|was|=|:)?\W{0,4}(\d{1,3}(?:\.\d+)?)\s*(%?)", body, re.I):
        x = float(v[0])
        x = x / 100 if (v[1] or x > 1) else x
        if 0.3 <= x <= 1:
            txt.append(x)
    return vals, txt


census = json.loads((CEN / "census.json").read_text(encoding="utf-8"))
selected = {m for v in census["selected"].values() for m in v}
rows = []
for m in census["models"]:
    f = CEN / "cards" / (m["id"].replace("/", "__") + ".md")
    text = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
    meta, body = split_card(text)
    ds = meta.get("datasets") or []
    ds = [ds] if isinstance(ds, str) else [str(d) for d in ds]
    mi_acc, txt_acc = accuracies(meta, body)
    acc = mi_acc + txt_acc
    # headline claim: the model-index value (Trainer cards also list per-epoch values in a table); else the highest in the text
    headline = mi_acc[0] if mi_acc else (max(txt_acc) if txt_acc else None)
    lim = section(body, "limitation")
    r = dict(model=m["id"], tasks=m["tasks"] if isinstance(m["tasks"], str) else ";".join(m["tasks"]),
             selected=m["id"] in selected, downloads_30d=m.get("downloads_30d"), card_found=bool(text), card_chars=len(text),
             template=("generated automatically according to the information the trainer" in text.lower()) or PLACEHOLDER in text.lower(),
             licence=bool(meta.get("license")) and str(meta.get("license")).lower() not in ("unknown", "none"),
             training_data=any(d.lower() not in ("imagefolder", "none", "") for d in ds) or bool(SOURCES.search(body)),
             intended_use=real(section(body, r"intended\s+use")),
             clinical_warning=bool(WARN.search(body)),
             accuracy_claim=bool(acc), headline_accuracy=headline,
             mentions_test_set=bool(re.search(r"test(ing)?\s+(set|split|data)|held[- ]out|hold[- ]out", body, re.I)))
    r["limits_or_warning"] = real(lim) or r["clinical_warning"]
    r["doc_score"] = int(r["licence"]) + int(r["training_data"]) + int(r["intended_use"]) + int(r["limits_or_warning"])
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(CEN / "doc_audit.csv", index=False)

items = ["template", "licence", "training_data", "intended_use", "limits_or_warning", "clinical_warning", "accuracy_claim", "mentions_test_set"]


def summary(x):
    s = {"n": len(x), **{k: round(100 * x[k].mean(), 1) for k in items}}
    a = x.headline_accuracy.dropna()
    s.update(acc_ge_99=round(100 * (a >= 0.99).sum() / len(x), 1), acc_eq_100=round(100 * (a >= 0.9999).sum() / len(x), 1),
             median_claim=round(100 * a.median(), 1) if len(a) else None,
             doc_score_dist={int(k): int(v) for k, v in x.doc_score.value_counts().sort_index().items()},
             all_four=int((x.doc_score == 4).sum()))
    return s


out = {"all_candidates": summary(d), "tested_26": summary(d[d.selected])}
hand = pd.read_csv(CEN / "claims_hand.csv")
h = hand.merge(d[["model", "training_data"]], on="model", how="left")
h["hand_named"] = ~h.training_data_named.fillna("no").str.lower().str.startswith("no")
out["agreement_training_data_vs_hand"] = dict(n=int(h.training_data.notna().sum()),
                                               agree=int((h.hand_named == h.training_data.astype(bool)).sum()),
                                               auto_yes_hand_no=h.loc[h.training_data.astype(bool) & ~h.hand_named, "model"].tolist(),
                                               auto_no_hand_yes=h.loc[~h.training_data.astype(bool) & h.hand_named, "model"].tolist())
(CEN / "doc_audit_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

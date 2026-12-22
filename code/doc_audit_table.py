"""Supplementary Table S2: model-card documentation of candidate Hugging Face models, by task.

Input:  results/hf_census/doc_audit.csv (code/hf_doc_audit.py; one row per candidate model)
Output: results/tables/tableS2_hf_documentation.csv and .md

Percentages are over all candidates, including the models with no card (a missing card documents nothing).
A model listed under two tasks counts in both task columns and once in the totals.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"

ITEMS = [("card_found", "Has a model card"),
         ("template", "Auto-generated card or placeholder text"),
         ("licence", "Licence stated"),
         ("training_data", "Training data named"),
         ("intended_use", "Intended use described"),
         ("limits_or_warning", "Limitation or warning stated"),
         ("clinical_warning", "Warning against clinical use"),
         ("accuracy_claim", "Accuracy stated"),
         ("mentions_test_set", "Mentions a test set"),
         ("acc_ge_99", "Stated accuracy >= 99%"),
         ("all_four", "All four basic items*")]
TASKS = [("brain_tumour_mri", "Brain tumour MRI"), ("alzheimer_mri", "Alzheimer MRI"),
         ("pneumonia_cxr", "Pneumonia CXR"), ("skin_lesion", "Skin lesion"), ("malaria_cells", "Malaria cells")]


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out) + "\n"


def col(sub):
    n = len(sub)
    vals = {"n": str(n)}
    for k, _ in ITEMS:
        vals[k] = f"{100 * sub[k].mean():.1f}" if n else "-"
    return vals


a = pd.read_csv(ROOT / "results" / "hf_census" / "doc_audit.csv")
for k in ["card_found", "template", "licence", "training_data", "intended_use", "limits_or_warning",
          "clinical_warning", "accuracy_claim", "mentions_test_set", "selected"]:
    a[k] = a[k].astype(str).str.lower().eq("true")
a["acc_ge_99"] = pd.to_numeric(a.headline_accuracy, errors="coerce").ge(0.99)  # stored as a fraction
a["all_four"] = a.doc_score.eq(4)

cols = {}
for t, name in TASKS:
    cols[name] = col(a[a.tasks.str.split(";").apply(lambda xs: t in xs)])
cols["All candidates"] = col(a)
cols["The 26 tested"] = col(a[a.selected])

rows = [["Models (n)"] + [cols[c]["n"] for c in cols]]
rows += [[label] + [cols[c][k] for c in cols] for k, label in ITEMS]
t = pd.DataFrame(rows, columns=["Item (% of models)"] + list(cols))
t.to_csv(TAB / "tableS2_hf_documentation.csv", index=False)
note = ("\n*Licence, training data, intended use, and a limitation or warning. "
        "Percentages are over all candidate models, including those with no card. "
        "Items were scored automatically from the card text and metadata (code/hf_doc_audit.py).\n")
(TAB / "tableS2_hf_documentation.md").write_text(md(t) + note, encoding="utf-8")
print(t.to_string(index=False))

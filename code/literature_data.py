"""Load the abstract extraction with the corrections applied. Used by literature_trends.py, make_figures.py and number_check.py.

results/literature/llm_extraction.jsonl    language-model output, never edited
results/literature/corrections_2026-12-22.csv    one row per corrected value (field, old, new, reason, round)
    field: uses_dataset, test_accuracy_pct, split_level, external_test (an empty new value removes the value);
           exclude = retracted or withdrawn paper; pooled = accuracy is on several datasets together, or the
           abstract does not name the dataset (kept, and left out in a sensitivity analysis)
"""
import json
from pathlib import Path

import pandas as pd

LIT = Path(__file__).resolve().parents[1] / "results" / "literature"
FIELDS = ["uses_dataset", "test_accuracy_pct", "split_level", "external_test"]


def load(corrected=True):
    """One row per dataset and paper that uses the dataset, with acc, pooled and the PubMed columns."""
    c = pd.read_csv(LIT / "census.csv", dtype={"pmid": str, "doi": str})
    e = pd.DataFrame([json.loads(x) for x in (LIT / "llm_extraction.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()])
    e["pmid"] = e.pmid.astype(str)
    assert not e.duplicated(["dataset", "pmid"]).any()
    e["pooled"], e["exclude"] = "", ""
    if corrected:
        k = pd.read_csv(LIT / "corrections_2026-12-22.csv", dtype=str, keep_default_na=False)
        e = e.set_index(["dataset", "pmid"]).astype(object)
        for r in k.itertuples():
            if r.field in FIELDS:
                now = e.at[(r.dataset, r.pmid), r.field]
                assert ("" if now is None or now != now else str(now)) == r.old, r
            e.at[(r.dataset, r.pmid), r.field] = r.new if r.new != "" else None
        e = e.reset_index()
    d = e.merge(c[["dataset", "pmid", "year", "journal", "doi"]], on=["dataset", "pmid"], how="left")
    assert d.year.notna().all()
    d = d[(d.uses_dataset == "yes") & (d.exclude != "yes")].copy()
    d["acc"] = pd.to_numeric(d.test_accuracy_pct, errors="coerce")
    d.loc[~((d.acc > 30) & (d.acc <= 100)), "acc"] = float("nan")
    return d


def per_paper(d):
    """One row per paper: its highest accuracy; patient split or external test if stated under any of its datasets."""
    g = d.sort_values("acc", ascending=False, na_position="last").drop_duplicates("pmid").set_index("pmid")
    g["patient_split"] = (d.split_level == "patient-or-lesion").groupby(d.pmid).any()
    g["external"] = (d.external_test == "yes").groupby(d.pmid).any()
    return g.reset_index()

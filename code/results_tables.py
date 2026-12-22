"""Build the paper's summary tables straight from result files (no hand-typed numbers).

table1_dataset_audit: per dataset, duplicate links, clean groups, label conflicts inside
  groups, and how many test images have a copy/patient in train (official and random splits).
table2_retest: random vs clean (and official) accuracy per dataset and model; values are the
  mean over 5 seeds, CI = mean of the per-seed cluster-bootstrap bounds, plus seed SD.
Output: results/tables/*.csv and *.md
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
OUT = RES / "tables"
OUT.mkdir(exist_ok=True)
def md(df):
    """Plain markdown table (no extra package)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


summ = json.loads((RES / "clean_splits" / "summary.json").read_text())

t1 = []
for ds, s in summ.items():
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)[["item_id", "split", "label", "sha256", "phash"]]
    g = pd.read_csv(PROC / ds / "groups.csv", dtype=str, keep_default_na=False)
    m = m.merge(g, on="item_id")
    nlab = m.groupby("group_clean").label.nunique()
    mixed = nlab[nlab > 1].index
    mir = RES / "near_dups" / f"mirror_{ds}.json"
    mir = json.loads(mir.read_text()) if mir.exists() else {}
    rt = RES / "retest" / f"{ds}.csv"
    rt = pd.read_csv(rt) if rt.exists() else pd.DataFrame(columns=["protocol", "leak_share"])
    t1.append(dict(dataset=ds, images=s["n"], threshold=s["threshold"], **{f"links_{k}": v for k, v in s["links"].items()},
                   mirror_images=mir.get("images_with_mirror_copy"), groups=s["groups"], largest_group=s["largest_group"],
                   pct_images_in_multi_groups=round(100 * s["share_in_multi"], 1),
                   identical_files_conflicting_labels=int((m.groupby("sha256").label.nunique() > 1).sum()),
                   same_phash_conflicting_labels=int((m.groupby("phash").label.nunique() > 1).sum()),
                   groups_spanning_labels=len(mixed),  # chained groups; Kermany = bacteria+virus under one patient number
                   pct_official_test_leaked=round(100 * rt.loc[rt.protocol == "official", "leak_share"].mean(), 1)
                   if (rt.protocol == "official").any() else None,
                   pct_random_test_leaked=round(100 * rt.loc[rt.protocol == "random", "leak_share"].mean(), 1)
                   if (rt.protocol == "random").any() else None))
t1 = pd.DataFrame(t1)

rows = []
for f in sorted((RES / "retest").glob("*.csv")):
    r = pd.read_csv(f)
    for (ds, proto, model), x in r.groupby(["dataset", "protocol", "model"]):
        rows.append(dict(dataset=ds, model=model, protocol=proto, n_test=int(x.n_test.mean()), acc=100 * x.acc.mean(),
                         acc_lo=100 * x.acc_lo.mean(), acc_hi=100 * x.acc_hi.mean(), acc_seed_sd=100 * x.acc.std(ddof=1) if len(x) > 1 else 0,
                         bacc=100 * x.bacc.mean(),
                         auroc=x.auroc.mean() if "auroc" in x else float("nan")))  # linear probe only
t2 = pd.DataFrame(rows).round(1)
t2["auroc"] = pd.DataFrame(rows).auroc.round(3)
w = t2.pivot_table(index=["dataset", "model"], columns="protocol", values="acc")
w["drop_random_to_clean"] = (w["random"] - w["clean"]).round(1)
for name, df in (("table1_dataset_audit", t1), ("table2_retest_long", t2), ("table2_retest_wide", w.reset_index())):
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.md").write_text(md(df), encoding="utf8")
print(t1[["dataset", "images", "threshold", "groups", "pct_images_in_multi_groups", "identical_files_conflicting_labels",
          "pct_official_test_leaked", "pct_random_test_leaked"]].to_string(index=False))
print(w.round(1).to_string())

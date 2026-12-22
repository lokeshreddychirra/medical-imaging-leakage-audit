"""Reported accuracy by dataset, publication year and publisher, from the corrected extraction (code/literature_data.py).

Publisher is read from the DOI prefix (fixed map below; others = "other").
Trend test: Cochran-Armitage test for a linear trend in the share of papers reporting >= 99%.
Output: results/literature/by_dataset.csv, trends_by_year.csv, by_publisher.csv, trends_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from literature_data import LIT, load, per_paper  # noqa: E402


PREFIX = {"10.1016": "Elsevier", "10.1109": "IEEE", "10.3390": "MDPI", "10.1038": "Springer Nature", "10.1007": "Springer Nature",
          "10.1186": "Springer Nature (BMC)", "10.1371": "PLOS", "10.1155": "Hindawi/Wiley", "10.1002": "Wiley", "10.1111": "Wiley",
          "10.3389": "Frontiers", "10.7717": "PeerJ", "10.1080": "Taylor & Francis", "10.1088": "IOP", "10.32604": "Tech Science Press",
          "10.1117": "SPIE", "10.1097": "Wolters Kluwer", "10.1093": "Oxford UP", "10.2196": "JMIR", "10.1148": "RSNA",
          "10.1177": "SAGE", "10.3233": "IOS Press", "10.1142": "World Scientific", "10.1515": "De Gruyter"}


def cochran_armitage(x, n, t):
    x, n, t = map(np.asarray, (x, n, t))
    p = x.sum() / n.sum()
    tb = (n * t).sum() / n.sum()
    stat = (x * (t - tb)).sum()
    var = p * (1 - p) * (n * (t - tb) ** 2).sum()
    z = stat / np.sqrt(var)
    return float(z), float(2 * norm.sf(abs(z)))


d = load()
all_ = per_paper(d)
a = all_[all_.acc.notna()].copy()
a["ge99"] = a.acc >= 99
a["publisher"] = a.doi.fillna("").str.extract(r"^(10\.\d+)")[0].map(PREFIX).fillna("other")

# a paper that used two datasets counts once per dataset here
bd = d[d.acc.notna()].assign(ge99=lambda x: x.acc >= 99).groupby("dataset").agg(n=("acc", "size"), median=("acc", "median"), pct_ge99=("ge99", "mean")).reset_index()
bd["pct_ge99"] = (100 * bd.pct_ge99).round(1)
bd.sort_values("pct_ge99").to_csv(LIT / "by_dataset.csv", index=False)

y = a.groupby("year").agg(n=("acc", "size"), median=("acc", "median"), pct_ge99=("ge99", "mean")).reset_index()
y["pct_ge99"] = (100 * y.pct_ge99).round(1)
y.to_csv(LIT / "trends_by_year.csv", index=False)
# trend test over the search window only (3 papers carry a 2027 journal-issue year)
yy = a[a.year.between(2018, 2026)].groupby("year").ge99.agg(["sum", "size"]).reset_index()
z, p = cochran_armitage(yy["sum"], yy["size"], yy.year)

pb = a.groupby("publisher").agg(n=("acc", "size"), median=("acc", "median"), pct_ge99=("ge99", "mean")).reset_index()
pb["pct_ge99"] = (100 * pb.pct_ge99).round(1)
pb = pb.sort_values("n", ascending=False)
pb.to_csv(LIT / "by_publisher.csv", index=False)



def summary(all_, a):
    return {"papers_using_a_dataset": int(len(all_)), "papers_with_accuracy": int(len(a)), "median_acc": round(float(a.acc.median()), 1),
            "n_ge99": int((a.acc >= 99).sum()), "pct_ge99": round(100 * float((a.acc >= 99).mean()), 1),
            "n_patient_split": int(all_.patient_split.sum()), "pct_patient_split": round(100 * float(all_.patient_split.mean()), 1),
            "n_external": int(all_.external.sum()), "pct_external": round(100 * float(all_.external.mean()), 1),
            "patient_split_with_acc": [int((a.acc[a.patient_split] >= 99).sum()), int(a.patient_split.sum())],
            "external_with_acc": [int((a.acc[a.external] >= 99).sum()), int(a.external.sum())]}


s = summary(all_, a)
s["years"] = [int(a.year.min()), int(a.year.max())]
s["trend_ge99_cochran_armitage"] = {"years": "2018-2026", "n": int(yy["size"].sum()), "z": round(z, 2), "p": round(p, 4)}
# sensitivity: without accuracies that are pooled over datasets or on an unnamed dataset; and the uncorrected model output
q = per_paper(d.assign(acc=d.acc.where(d.pooled != "yes")))
s["without_pooled"] = summary(q, q[q.acc.notna()])
r = per_paper(load(corrected=False))
s["model_output_uncorrected"] = summary(r, r[r.acc.notna()])
(LIT / "trends_summary.json").write_text(json.dumps(s, indent=1))
print(bd.sort_values('pct_ge99').to_string(index=False))
print(y.to_string(index=False))
print(pb.head(12).to_string(index=False))
print(json.dumps(s, indent=1))

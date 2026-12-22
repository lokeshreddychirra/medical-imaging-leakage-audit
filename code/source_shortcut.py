"""COVID-19 Radiography DB: how easily can the image SOURCE be read from the image?

Sources: pHash match to Kermany (the metadata file lists are wrong). Viral Pneumonia
is all from the Kermany paediatric set; Normal mixes RSNA adults and Kermany children.
1. Linear probe on DINOv2-S embeddings: Kermany-child vs RSNA-adult within Normal
   (5-fold StratifiedGroupKFold on clean groups) -> AUC.
2. Source-only rule: call every Kermany-child image 'Viral Pneumonia' and every
   other image 'Normal' -> accuracy on Normal vs Viral Pneumonia.
Output: results/near_dups/covid_source_shortcut.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "covid_radiography"
# Source labels: the database's metadata sheets list which FILES came from Kermany wrongly
# (code/check_covid_sources.py), so a child image is one whose pHash is within Hamming 2
# of a Kermany image (code/covid_kermany_match.py; COVID and Lung_Opacity have none <= 2).
m = pd.read_csv(PROC / "manifest.csv", dtype=str, keep_default_na=False)
g = pd.read_csv(PROC / "groups.csv", dtype=str, keep_default_na=False)
km = pd.read_csv(PROC / "kermany_match.csv", dtype={"item_id": str})
m = m.merge(g, on="item_id", how="left").merge(km[["item_id", "min_ham"]], on="item_id", how="left")
m["src"] = np.where(m.min_ham <= 2, "kermany_child", "other")
out = {"source_by_class": m.groupby(["label", "src"]).size().unstack(fill_value=0).to_dict("index")}

emb = np.load(PROC / "emb_dinov2s.npy").astype(np.float32)
nm = m[m.label == "Normal"]
X, y, grp = emb[nm.index], (nm.src == "kermany_child").to_numpy().astype(int), nm.group_clean.to_numpy()
p = np.zeros(len(y))
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=20261221).split(X, y, grp):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000)).fit(X[tr], y[tr])
    p[te] = clf.predict_proba(X[te])[:, 1]
out["probe_normal_child_vs_adult"] = {"n": int(len(y)), "n_child": int(y.sum()), "auc": float(roc_auc_score(y, p)),
                                      "acc_at_0.5": float(((p > 0.5) == y).mean())}
nv = m[m.label.isin(["Normal", "Viral Pneumonia"])]
rule = np.where(nv.src == "kermany_child", "Viral Pneumonia", "Normal")
out["source_only_rule_normal_vs_viral"] = {"n": int(len(nv)), "acc": float((rule == nv.label).mean()),
                                           "majority_baseline": float((nv.label == "Normal").mean())}
(ROOT / "results" / "near_dups" / "covid_source_shortcut.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

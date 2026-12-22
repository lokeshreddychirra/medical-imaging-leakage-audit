"""What the patient links add in the Kaggle brain tumour set.

(1) Official test images linked to training by picture alone (identical file or hash, mirrored, DINOv2 near-copy) and
    after adding the figshare patients traced by picture content (code/trace_patients.py).
(2) The first leak-free split of the end-to-end check used patients traced by identical hash only (1,495 images). How many
    of its test images shared a traced patient with training, and what the network trained on it scored.
Output: results/near_dups/patient_links_effect.json
Run: python -I -X utf8 code/patient_links_effect.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS = "brain_nickparvar_kaggle"
P = ROOT / "data" / "processed" / DS
OUT = ROOT / "results" / "near_dups"
_s = importlib.util.spec_from_file_location("clean_splits", ROOT / "code" / "clean_splits.py")
cs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cs)

m = pd.read_csv(P / "manifest.csv", dtype=str, keep_default_na=False)
pid = cs.nickparvar_cheng_pid(m)
tr, te = (m.split == "train").values, (m.split == "test").values
trace = pd.read_csv(OUT / "patient_trace.csv", dtype={"item_id": str, "patient": str})
fig = pd.read_csv(ROOT / "data" / "processed" / "brain_figshare_cheng" / "manifest.csv", dtype=str, keep_default_na=False)
by_hash = m.phash.isin(fig.phash)
has = (pid != "").values
r = {"traced_images": int(has.sum()), "traced_patients": int(pid[has].nunique()), "figshare_patients": int(fig.group_id.nunique()),
     "traced_by_identical_hash": int(by_hash.sum()), "tumour_images": int((m.label != "notumor").sum()),
     "no_tumour_images": int((m.label == "notumor").sum()),
     "no_tumour_images_matched": int(((trace.correlation >= 0.95) & (trace.label == "notumor")).sum()),
     "no_tumour_highest_correlation": float(trace.correlation[trace.label == "notumor"].max()),
     "label_agreement_pct": round(100 * float((trace.label == trace.figshare_label)[has].mean()), 1),
     "traced_rotated_or_mirrored": int((has & (trace["transform"] != 0)).sum()),
     "official_test_traced": int((has & te).sum()),
     "official_test_traced_patient_in_train": int((has & te & pid.isin(pid[has & tr])).sum())}


def linked(col):
    return np.isin(col[te], col[tr])


g_all = pd.read_csv(P / "groups.csv", dtype={"item_id": str}).group_clean.values
r["official_test"] = int(te.sum())
r["official_test_linked"] = int(linked(g_all).sum())
cs.nickparvar_cheng_pid = lambda m: pd.Series("", index=m.index)   # the same rule without any patient link
tmp = ROOT / "data" / "processed" / DS / "groups_picture_only.csv"
cs.build(DS, out_path=tmp)
r["official_test_linked_by_picture"] = int(linked(pd.read_csv(tmp).group_clean.values).sum())

d = pd.read_csv(ROOT / "results" / "finetune" / "earlier_groups" / "clean_s0_preds.csv", dtype={"item_id": str}).set_index("item_id")
inp = m.item_id.isin(d.index).values
same = pid.isin(pid[has & ~inp]).values & has & inp
ok = (d.pred == d.label).reindex(m.item_id).values
r["first_leak_free_split"] = {"test_images": int(inp.sum()), "with_patient_in_training": int(same.sum()),
                              "network_acc": round(100 * float(ok[inp].astype(float).mean()), 2)}
(OUT / "patient_links_effect.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print(json.dumps(r, indent=1))

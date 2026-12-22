"""Are the official test images without a linked training image harder in themselves (Kaggle brain tumour set)?

Every image is predicted out of fold with leak-free (group-level) 5-fold cross-validation on frozen features, so
neither subset of the official test images has a linked image in the training folds. Any accuracy gap that remains
between the "linked" and "not linked" official test images is difficulty or class mix, not leakage.
Also splits the fine-tuned network's leak-free test (seed 0) the same way.
Output: results/finetune/difficulty_control.csv
Run: python -I -X utf8 code/difficulty_control.py
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("retest", ROOT / "code" / "retest.py")
retest = importlib.util.module_from_spec(_s)
_s.loader.exec_module(retest)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DS, OUT = "brain_nickparvar_kaggle", ROOT / "results" / "finetune"
P = ROOT / "data" / "processed" / DS
m = pd.read_csv(P / "manifest.csv", dtype=str, keep_default_na=False)
g = pd.read_csv(P / "groups.csv", dtype={"item_id": str}).group_clean.values
X, y = np.load(P / "emb_dinov2s.npy").astype(np.float32), retest.label_of(DS, m)
tr, te = (m.split == "train").values, (m.split == "test").values
linked = te & np.isin(g, g[tr])
clean = te & ~linked
assert (linked.sum(), clean.sum()) == (1457, 143)
print(pd.crosstab(np.where(linked[te], "linked", "not linked"), y[te]))
rows = []


def add(model, setting, ok, pred, mask, name):
    rows.append({"model": model, "setting": setting, "official_test_images": name, "n": int(mask.sum()),
                 "acc": 100 * ok[mask].mean(), "bacc": 100 * retest.balanced_accuracy_score(y[mask], pred[mask]),
                 **{f"recall_{c}": 100 * ok[mask & (y == c)].mean() for c in np.unique(y)}})


for mod in ("linear", "1nn"):
    p = retest.fit_predict(X[tr], y[tr], X, mod)[0]
    for name, k in (("linked", linked), ("not linked", clean)):
        add(mod, "official split (linked images seen)", p == y, p, k, name)
    oof = np.empty(len(y), dtype=y.dtype)
    for a, b in retest.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X, y, g):
        assert not np.isin(g[b], g[a]).any()
        oof[b] = retest.fit_predict(X[a], y[a], X[b], mod)[0]
    for name, k in (("linked", linked), ("not linked", clean)):
        add(mod, "leak-free 5-fold (nothing linked seen)", oof == y, oof, k, name)
f = pd.read_csv(OUT / "clean_s0_preds.csv", dtype={"item_id": str}).set_index("item_id").reindex(m.item_id)
has, pred = f.pred.notna().values, f.pred.fillna("").values.astype(str)
for name, k in (("linked", linked & has), ("not linked", clean & has)):
    add("finetuned", "leak-free split, fold 0 only", pred == y, pred, k, name)
d = pd.DataFrame(rows)
d.to_csv(OUT / "difficulty_control.csv", index=False, float_format="%.4f")
print(d.round(1).to_string(index=False))

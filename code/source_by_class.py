"""Official Kaggle brain tumour test images by class and traced source: accuracy of the four working Hugging Face models and our network.

Source by perceptual hash (distance 2 or less): "figshare" if a figshare image matches; otherwise "SARTAJ" if a SARTAJ image
matches (SARTAJ also contains figshare images, so figshare is tested first); otherwise "other".
Output: results/finetune/source_by_class.csv; prints counts in the training split too.
Run: python -I -X utf8 code/source_by_class.py   (after code/sartaj_trace.py)
"""
import importlib.util
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sartaj_trace", ROOT / "code" / "sartaj_trace.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
FT, PROC = st.OUT, st.PROC
MODELS = ["gechim__cvt-21-brain-tumor-classifier", "gechim__cvt-13-brain-tumor-classifier",
          "prithivMLmods__BrainTumor-Classification-Mini", "saketsarin__vit-base-patch16-224-in21k_brain_tumor_classifier"]

m = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "manifest.csv", dtype=str, keep_default_na=False)
t = pd.read_csv(FT / "sartaj_trace.csv", dtype={"item_id": str})
c = pd.read_csv(PROC / "brain_figshare_cheng" / "manifest.csv", dtype=str, keep_default_na=False)
assert (t.item_id.values == m.item_id.values).all()
m["linked"] = t.linked.values
m["traced"] = "other"
m.loc[(t.ham <= 2).values, "traced"] = "SARTAJ"
m.loc[st.nearest(m.phash, c.phash)[1] <= 2, "traced"] = "figshare"
print(m.groupby(["split", "label", "traced"]).size().unstack(fill_value=0).to_string())
net = pd.read_csv(FT / "official_preds.csv", dtype={"item_id": str})
preds = {"our network": net.set_index("item_id").pred}
have = {p.stem for p in (ROOT / "results" / "hf_eval" / "preds").glob("*.csv")}
for k in MODELS:
    f = k if k in have else next(h for h in sorted(have) if h.startswith(k[:40]))
    x = pd.read_csv(ROOT / "results" / "hf_eval" / "preds" / f"{f}.csv", dtype={"item_id": str})
    preds[f] = x[x.eval_set == "official_test"].set_index("item_id").pred
te, rows = m[m.split == "test"], []
for name, p in preds.items():
    ok = (p.reindex(te.item_id).values == te.label.values)
    assert p.reindex(te.item_id).notna().all()
    for keys, i in te.assign(ok=ok).groupby(["label", "traced"]):
        rows.append((name, *keys, len(i), 100 * i.ok.mean()))
    for s, i in te.assign(ok=ok).groupby("traced"):
        rows.append((name, "all", s, len(i), 100 * i.ok.mean()))
r = pd.DataFrame(rows, columns=["model", "label", "traced", "n", "acc"])
r.to_csv(FT / "source_by_class.csv", index=False, float_format="%.4f")
print(r.pivot_table(index=["label", "traced", "n"], columns="model", values="acc").round(1).rename(columns=lambda c: c[:14]).to_string())

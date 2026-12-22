"""Kaggle brain tumour set: is the gap on official test gliomas a change of image source rather than leakage?

Image size (512 x 512 or not) is used as a sign of source. Reports, for the official split: how many images of each
class have another size in training and test, and the accuracy of the working Hugging Face brain models on test images
by class, link status and size, with what they predict for the odd-sized gliomas.
Output: results/finetune/source_size_counts.csv, source_size_accuracy.csv, source_size_summary.csv,
source_size_by_rule.csv,
figures/fig6_brain_source.png/.pdf
Run: python -I -X utf8 code/source_size_check.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P, OUT = ROOT / "data" / "processed" / "brain_nickparvar_kaggle", ROOT / "results" / "finetune"
MODELS = ["gechim__cvt-21-brain-tumor-classifier", "gechim__cvt-13-brain-tumor-classifier",
          "prithivMLmods__BrainTumor-Classification-Mini", "saketsarin__vit-base-patch16-224-in21k_brain_tumor_diagnosis"]
m = pd.read_csv(P / "manifest.csv", dtype=str, keep_default_na=False)
m["group"] = pd.read_csv(P / "groups.csv", dtype={"item_id": str}).group_clean.values
m["linked"] = m.group.isin(set(m.group[m.split == "train"]))
m["size512"] = (m.width == "512") & (m.height == "512")
c = m.groupby(["label", "split"]).size512.agg(n="size", other_size=lambda s: int((~s).sum())).reset_index()
c.to_csv(OUT / "source_size_counts.csv", index=False)
print(c.to_string(index=False))
rows, odd = [], []
for f in MODELS:
    x = pd.read_csv(ROOT / "results" / "hf_eval" / "preds" / f"{f}.csv", dtype={"item_id": str})
    x = x[x.eval_set == "official_test"].merge(m[["item_id", "label", "linked", "size512"]], on="item_id", suffixes=("", "_m"))
    assert len(x) == 1600 and (x.true == x.label_m).all()
    x["ok"] = 100.0 * (x.pred == x.true)
    rows.append(x.groupby(["true", "linked", "size512"]).ok.agg(n="size", acc="mean").reset_index().assign(model=f))
    k = x.linked | ~((x.true == "glioma") & ~x.size512)
    rows.append(pd.DataFrame([{"true": "all, without odd-sized unlinked gliomas", "linked": False, "size512": "", "model": f,
                               "n": int((k & ~x.linked).sum()), "acc": x.ok[k & ~x.linked].mean()}]))
    odd.append(x[(x.true == "glioma") & ~x.size512].pred.value_counts().rename(f[:22]))
d = pd.concat(rows)
d.to_csv(OUT / "source_size_accuracy.csv", index=False, float_format="%.4f")
print(d.pivot_table(index=["true", "linked", "size512"], columns="model", values="acc").round(1).set_axis(["cvt13", "cvt21", "prithiv", "saket"], axis=1)
      .assign(n=d.groupby(["true", "linked", "size512"]).n.first()).to_string())
print("predictions for the 76 odd-sized test gliomas\n", pd.concat(odd, axis=1).fillna(0).astype(int).to_string())

# Fig. 6: the same five networks on three groups of official test images
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

f = pd.read_csv(OUT / "official_preds.csv", dtype={"item_id": str}).merge(m[["item_id", "linked", "size512"]], on="item_id")
f["ok"] = 100.0 * (f.pred == f.label)
sets = {"Our network, trained end to end": f.rename(columns={"label": "true"})}
for k in MODELS:
    x = pd.read_csv(ROOT / "results" / "hf_eval" / "preds" / f"{k}.csv", dtype={"item_id": str})
    x = x[x.eval_set == "official_test"].merge(m[["item_id", "group", "linked", "size512"]], on="item_id")
    x["ok"] = 100.0 * (x.pred == x.true)
    n = k.replace("__", "/")
    sets[n if len(n) <= 44 else n[:43] + "\u2026"] = x
rng, out = np.random.default_rng(0), []


def ci(x):
    a = x.groupby("group").ok.agg(["sum", "size"]).values
    i = rng.integers(0, len(a), (1000, len(a)))
    return np.percentile(a[i, 0].sum(1) / a[i, 1].sum(1), [2.5, 97.5])


for n, x in sets.items():
    oddg = (x.true == "glioma") & ~x.size512
    for part, k in (("whole official test", x.ok >= 0), ("linked to a training image", x.linked),
                    ("not linked, without the odd-sized gliomas", ~x.linked & ~oddg), ("not linked, odd-sized gliomas", ~x.linked & oddg)):
        lo, hi = ci(x[k])
        out.append({"model": n, "images": part, "n": int(k.sum()), "acc": x.ok[k].mean(), "lo": lo, "hi": hi})
t = pd.DataFrame(out)
t.to_csv(OUT / "source_size_summary.csv", index=False, float_format="%.4f")
print(t.round(1).to_string(index=False))
ink2, grid, mm = "#666666", "#e6e6e6", 1 / 25.4
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": ink2, "axes.labelcolor": "#191919", "xtick.color": ink2, "ytick.color": "#191919",
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(180 * mm, 66 * mm))
style = [("linked to a training image", "linked to a training image", "#f47230", "o", 0.17), ("not linked, without the odd-sized gliomas", "not linked, all others", "#257de0", "s", 0),
         ("not linked, odd-sized gliomas", "not linked, odd-sized gliomas", "#00b894", "^", 0)]
order = [n for n in sets if "/" in n] + ["Our network, trained end to end"]
for i, n in enumerate(order):
    for part, lab, col, mk, off in style:
        r = t[(t.model == n) & (t.images == part)].iloc[0]
        ax.errorbar(r.acc, -i + off, xerr=[[r.acc - r.lo], [r.hi - r.acc]], fmt=mk, color=col, ms=5, lw=1.2, zorder=3,
                    label=f"{lab} (n = {r.n:,})" if i == 0 else None)
        if mk == "^":
            ax.text(r.hi + 1.5, -i, f"{r.acc:.0f}%", va="center", fontsize=7, color="#191919")
ax.set_yticks([-i for i in range(len(order))], order)
ax.set_xlim(0, 101)
ax.set_xlabel("Accuracy on the official test images of the Kaggle brain tumour set (%), 95% CI")
ax.grid(axis="x", color=grid, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout(rect=(0, 0, 1, 0.93))
h, lab = ax.get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.6)
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"fig6_brain_source.{e}", dpi=300, bbox_inches="tight")
print("wrote fig6_brain_source")

# the same split under the other grouping rules (groups written by code/sensitivity.py)
rows = []
for rule, gp in (("main", P / "groups.csv"), *((v, ROOT / "results" / "sensitivity" / "groups" / f"brain_nickparvar_kaggle__{v}.csv")
                                                for v in ("hash_patient", "stricter", "looser"))):
    g = dict(zip(*pd.read_csv(gp, dtype={"item_id": str})[["item_id", "group_clean"]].values.T))
    tr = {g[i] for i in m.item_id[m.split == "train"]}
    for n, x in sets.items():
        link = x.item_id.map(lambda i: g[i] in tr)
        oddg = (x.true == "glioma") & ~x.size512
        rows.append({"rule": rule, "model": n, "n_unlinked": int((~link).sum()), "n_odd_unlinked": int((~link & oddg).sum()),
                     "acc_linked": x.ok[link].mean(), "acc_unlinked": x.ok[~link].mean(), "acc_unlinked_without_odd": x.ok[~link & ~oddg].mean()})
r = pd.DataFrame(rows)
r.to_csv(OUT / "source_size_by_rule.csv", index=False, float_format="%.4f")
print(r.round(1).to_string(index=False))

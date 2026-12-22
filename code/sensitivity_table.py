"""Supplementary Table S1 and Fig. S1: do the leak and retest results depend on the grouping rule?

Main rule: results/retest/<ds>.csv and results/clean_splits/summary.json.
Variants: results/sensitivity/<ds>__<variant>.csv and groups/<ds>__<variant>.json (code/sensitivity.py).
Random-split accuracy is the same under every rule (same seeds and split), so drops are
random accuracy (main file) minus clean accuracy (each rule).
Also re-scores the Hugging Face brain tumour and Alzheimer models on leaked and clean official
test images under each rule (models scoring >= 95% on leaked images under the main rule).
Output: results/tables/tableS1_sensitivity.csv/.md, results/sensitivity/hf_by_variant.csv,
figures/figS1_sensitivity.png/.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
SENS = RES / "sensitivity"
ROLE = {"hash_patient": "no_embedding_links", "stricter": "stricter", "k_double": "stricter", "main": "main",
        "looser": "looser", "k_half": "looser", "emb_0.97": "looser"}
ROLES = ["no_embedding_links", "stricter", "main", "looser"]
LABEL = {"no_embedding_links": "exact, hash, mirror and patient links only", "stricter": "stricter rule",
         "main": "main rule", "looser": "looser rule"}
RAMP = dict(zip(ROLES, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))  # validated ordinal blue ramp, light -> dark
NAMES = {"ham10000": "HAM10000 (skin)", "brain_figshare_cheng": "Figshare brain MRI", "brain_nickparvar_kaggle": "Brain tumour MRI (Kaggle)",
         "alzheimer_kaggle_hf": "Alzheimer MRI (Kaggle)", "malaria_nlm": "NIH malaria cells", "kermany_pneumonia": "Paediatric CXR pneumonia",
         "covid_radiography": "COVID-19 Radiography DB", "busi_ultrasound": "BUSI breast ultrasound", "lc25000_histology": "LC25000 histology",
         "aptos_dr224": "APTOS retina"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CHAIN = 20  # a rule whose largest group holds > 20% of images leaves no usable stratified split
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def summarise(ds, variant, r, g, rand_acc):
    c = r[r.protocol == "clean"].groupby("model").acc.mean() * 100
    od = r[r.protocol == "official_dedup"].groupby("model").acc.mean() * 100
    off = r[r.protocol == "official"]
    rule = f"k={g['method'].split()[1]}" if "method" in g else ("none" if g["threshold"] > 1 else f"cos>={g['threshold']}")
    return dict(dataset=ds, variant=variant, role=ROLE[variant], rule=rule, groups=g["groups"], largest_group=g["largest_group"], largest_group_pct=round(100 * g["largest_group"] / g["n"], 1),
                pct_in_multi=round(100 * g["share_in_multi"], 1),
                random_leak_pct=round(100 * r[r.protocol == "random"].leak_share.mean(), 1),
                official_leak_pct=round(100 * off.leak_share.mean(), 1) if len(off) else np.nan,
                acc_1nn_clean=round(c.get("1nn", np.nan), 1), drop_1nn=round(round(rand_acc["1nn"], 1) - round(c.get("1nn", np.nan), 1), 1),
                acc_linear_clean=round(c.get("linear", np.nan), 1), drop_linear=round(round(rand_acc["linear"], 1) - round(c.get("linear", np.nan), 1), 1),
                official_dedup_1nn=round(od.get("1nn", np.nan), 1), official_dedup_linear=round(od.get("linear", np.nan), 1))


main_summ = json.loads((RES / "clean_splits" / "summary.json").read_text())
rows = []
for ds in sorted(main_summ):
    r0 = pd.read_csv(RES / "retest" / f"{ds}.csv")
    rand_acc = (r0[r0.protocol == "random"].groupby("model").acc.mean() * 100).to_dict()
    rows.append(summarise(ds, "main", r0, main_summ[ds], rand_acc))
    for f in sorted(SENS.glob(f"{ds}__*.csv")):
        v = f.stem.split("__")[1]
        if v == "main":
            continue
        g = json.loads((SENS / "groups" / f"{ds}__{v}.json").read_text())
        rows.append(summarise(ds, v, pd.read_csv(f), g, rand_acc))
t = pd.DataFrame(rows)
t["o"] = t.role.map(ROLES.index)
t = t.sort_values(["dataset", "o"]).drop(columns="o")
t.to_csv(RES / "tables" / "tableS1_sensitivity.csv", index=False)
(RES / "tables" / "tableS1_sensitivity.md").write_text(md(t), encoding="utf8")
print(t.drop(columns=["official_dedup_1nn", "official_dedup_linear"]).to_string(index=False))

# Hugging Face models: leaked vs clean official test images under each rule
hf = []
for ds in ("brain_nickparvar_kaggle", "alzheimer_kaggle_hf"):
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)[["item_id", "split"]]
    gfiles = {"main": PROC / ds / "groups.csv", **{f.stem.split("__")[1]: f for f in (SENS / "groups").glob(f"{ds}__*.csv")}}
    preds = []
    for f in (RES / "hf_eval" / "preds").glob("*.csv"):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        preds.append(d[(d.dataset == ds) & (d.eval_set == "official_test") & (d.true != "")])
    preds = pd.concat(preds)
    for v, gf in gfiles.items():
        g = pd.read_csv(gf, dtype={"item_id": str})
        mm = m.merge(g, on="item_id")
        train_groups = set(mm.loc[mm.split.isin(["train", "val"]), "group_clean"])
        gmap = dict(zip(mm.item_id, mm.group_clean))
        x = preds.assign(leaked=preds.item_id.map(gmap).isin(train_groups), ok=(preds.pred == preds.true))
        for (model, lk), y in x.groupby(["model", "leaked"]):
            hf.append(dict(dataset=ds, variant=v, role=ROLE[v], model=model, subset="leaked" if lk else "clean", n=len(y), acc=100 * y.ok.mean()))
hf = pd.DataFrame(hf)
hf.to_csv(SENS / "hf_by_variant.csv", index=False)
strong = hf[(hf.role == "main") & (hf.subset == "leaked") & (hf.acc >= 95)][["dataset", "model"]]
s = hf.merge(strong, on=["dataset", "model"]).groupby(["dataset", "role", "subset"]).agg(n=("n", "first"), lo=("acc", "min"), hi=("acc", "max"))
print(s.round(1).to_string())

# Fig. S1
order = t[t.role == "main"].set_index("dataset").drop_1nn.sort_values().index
fig, axs = plt.subplots(1, 3, figsize=(180 / 25.4, (24 + 7 * len(order)) / 25.4), sharey=True)
panels = [("random_leak_pct", "a  Test images leaked,\nrandom split (%)"), ("drop_1nn", "b  1-NN accuracy drop,\nrandom to clean split (points)"),
          ("drop_linear", "c  Linear-probe drop,\nrandom to clean split (points)")]
y = np.arange(len(order))
for ax, (col, title) in zip(axs, panels):
    w = t.pivot_table(index="dataset", columns="role", values=col).reindex(order)
    chained = t.pivot_table(index="dataset", columns="role", values="largest_group_pct").reindex(order) > CHAIN
    wu = w.mask(chained)  # range bar over usable rules only
    ax.hlines(y, wu.min(axis=1), wu.max(axis=1), color=GRID, lw=2, zorder=1)
    for role in ROLES:
        if role in w:
            ok = ~chained[role]
            ax.plot(w[role][ok], y[ok.values], "o", color=RAMP[role], ms=5 if role == "main" else 4, mec="white", mew=0.6, ls="none",
                    zorder=3, label=LABEL[role])
            if (~ok).any():
                ax.plot(w[role][~ok], y[(~ok).values], "o", mfc="white", mec=RAMP[role], mew=1, ms=4, ls="none", zorder=3,
                        label=f"{LABEL[role]}: one group holds > {CHAIN}% of images (no usable split)")
    ax.set_title(title, loc="left", fontsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axs[0].set_xlim(0, 102)
axs[0].set_yticks(y, [NAMES.get(k, k) for k in order], fontsize=7)
hl = {}
for ax in axs:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        hl.setdefault(lab, h)
fig.legend(list(hl.values()), list(hl.keys()), loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.55, 1.09))
fig.tight_layout()
fig.savefig(FIG / "figS1_sensitivity.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "figS1_sensitivity.pdf", bbox_inches="tight")
print("wrote figS1_sensitivity")

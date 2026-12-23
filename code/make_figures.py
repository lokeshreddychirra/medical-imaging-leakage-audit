"""Paper figures for P12 (static PNG + PDF in figures/). Works on whatever results exist.

Fig 1  study design (fig_design)
Fig 2  literature: reported test accuracy (fig1; corrected extraction, code/literature_data.py)
Fig 3  leak share: test images whose leakage group also has training images, random split (fig2)
Fig 5  random vs clean split accuracy per dataset, 1-NN and linear classifier (fig3)
Fig 6  Hugging Face models: claimed vs measured accuracy (fig4)
Fig 4 (example image pairs) is drawn by code/example_pairs.py and Fig 7 by code/source_size_check.py.
Run: python -I -X utf8 code/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from literature_data import load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
MM = 1 / 25.4
W = 180 * MM
# validated default palette, light mode, slots in fixed order
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.dpi": 300})
NAMES = {"ham10000": "HAM10000 (skin)", "brain_figshare_cheng": "Figshare brain MRI", "brain_nickparvar_kaggle": "Brain tumour MRI (Kaggle)",
         "alzheimer_kaggle_hf": "Alzheimer MRI (Kaggle)", "malaria_nlm": "NIH malaria cells", "kermany_pneumonia": "Paediatric CXR pneumonia",
         "covid_radiography": "COVID-19 Radiography DB", "busi_ultrasound": "BUSI breast ultrasound", "lc25000_histology": "LC25000 histology",
         "aptos_dr224": "APTOS retina"}
LIT = {"ham10000": "ham10000", "kermany": "kermany_pneumonia", "brain": "brain_nickparvar_kaggle", "alzheimer": "alzheimer_kaggle_hf",
       "malaria": "malaria_nlm", "covid": "covid_radiography", "busi": "busi_ultrasound", "lc25000": "lc25000_histology", "aptos": "aptos_dr224",
       "alzheimer_mri": "alzheimer_kaggle_hf", "brain_tumour_mri": "brain_nickparvar_kaggle", "malaria_cells": "malaria_nlm", "aptos_retinopathy": "aptos_dr224"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig1():
    d = load()
    d = d[d.acc.notna()]
    # a: one value per paper (its highest reported accuracy, as in code/literature_trends.py);
    # b: one value per paper and dataset, so a paper that used two datasets counts in both bars
    acc = d.acc.groupby(d.pmid).max()
    fig, axs = plt.subplots(2, 2, figsize=(W, 120 * MM), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    bins = np.arange(70, 100.5, 1.0)
    ax[0].hist(acc.clip(lower=70), bins=bins, color=S1, edgecolor="white", linewidth=0.6)
    for v in (95, 99):
        ax[0].axvline(v, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax[0].set_xlabel("Reported test accuracy (%)  [values below 70 shown at 70]")
    ax[0].set_ylabel("Papers")
    ax[0].set_title(f"a  {len(acc)} papers, median {acc.median():.1f}%; {100 * (acc >= 99).mean():.0f}% report ≥ 99%", loc="left", fontsize=7.5)
    ax[0].grid(axis="y", color=GRID, lw=0.6)
    ax[0].set_axisbelow(True)
    g = d.groupby("dataset").acc.agg(n="size", hi=lambda s: (s >= 99).mean() * 100).sort_values("hi")
    # the brain tumour papers are grouped over four public sets (Kaggle, figshare, Br35H, SARTAJ)
    names = {k: NAMES.get(LIT.get(k, k), k) for k in g.index} | {"brain_tumour_mri": "Brain tumour MRI, 4 sets"}
    y = np.arange(len(g))
    ax[1].barh(y, g.hi, color=S1, height=0.6)
    ax[1].set_yticks(y, [f"{names.get(k, k)} (n={n})" for k, n in zip(g.index, g.n)])
    for yi, v in zip(y, g.hi):
        ax[1].text(v + 1, yi, f"{v:.0f}%", va="center", color=INK, fontsize=7)
    ax[1].set_xlim(0, 100)
    ax[1].set_xlabel("Papers reporting ≥ 99% test accuracy (%)")
    ax[1].set_title("b  by dataset (a paper counts once per dataset it used)", loc="left", fontsize=7.5)
    # c, d: one row per paper (code/literature_trends.py)
    lit = ROOT / "results" / "literature"
    yr = pd.read_csv(lit / "trends_by_year.csv")
    yr = yr[(yr.year >= 2020) & (yr.year <= 2026)]
    c = axs[1][0]
    c.bar(yr.year, yr.pct_ge99, color=S1, width=0.6)
    for x_, v, n in zip(yr.year, yr.pct_ge99, yr.n):
        c.text(x_, v + 1, f"{v:.0f}%\nn={n}", ha="center", va="bottom", color=INK, fontsize=6.5)
    c.set_ylim(0, 50)
    c.set_xticks(yr.year)
    c.set_ylabel("Papers reporting ≥ 99% (%)")
    c.set_title("c  by publication year (2020-2026)", loc="left", fontsize=7.5)
    c.grid(axis="y", color=GRID, lw=0.6)
    c.set_axisbelow(True)
    pb = pd.read_csv(lit / "by_publisher.csv")
    pb = pb[(pb.n >= 14) & (pb.publisher != "other")].sort_values("pct_ge99")
    dd = axs[1][1]
    yy = np.arange(len(pb))
    dd.barh(yy, pb.pct_ge99, color=S1, height=0.6)
    dd.set_yticks(yy, [f"{p} (n={n})" for p, n in zip(pb.publisher, pb.n)])
    for yi, v in zip(yy, pb.pct_ge99):
        dd.text(v + 1, yi, f"{v:.0f}%", va="center", color=INK, fontsize=7)
    dd.set_xlim(0, 100)
    dd.set_xlabel("Papers reporting ≥ 99% test accuracy (%)")
    dd.set_title("d  by publisher (14 or more papers)", loc="left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig2_literature_accuracy")


def retest_table():
    fs = sorted((ROOT / "results" / "retest").glob("*.csv"))
    if not fs:
        return None
    return pd.concat([pd.read_csv(f) for f in fs])


def fig2(r):
    if r is None or "leak_share" not in r:
        return
    s = r[r.protocol == "random"].groupby("dataset").leak_share.mean().dropna().sort_values() * 100
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(W * 0.6, (18 + 7 * len(s)) * MM))
    y = np.arange(len(s))
    ax.barh(y, s.values, color=S2, height=0.6)
    ax.set_yticks(y, [NAMES.get(k, k) for k in s.index])
    for yi, v in zip(y, s.values):
        ax.text(v + 1, yi, f"{v:.1f}%", va="center", color=INK, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test images with a copy, near-copy or same-patient image in training (%)\nrandom 80/20 image-level split, mean of 5 seeds")
    save(fig, "fig3_leak_share")


def fig3(r):
    if r is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(W, (22 + 7 * r.dataset.nunique()) * MM), sharey=True)
    order = (r[(r.protocol == "random") & (r.model == "1nn")].groupby("dataset").acc.mean()
             - r[(r.protocol == "clean") & (r.model == "1nn")].groupby("dataset").acc.mean()).sort_values().index
    y = np.arange(len(order))
    for ax, model, title in zip(axs, ("1nn", "linear"), ("a  1-nearest neighbour (memorising model)", "b  linear classifier")):
        for proto, col, mk, off in (("random", S2, "o", 0.12), ("clean", S1, "s", -0.12)):
            g = r[(r.protocol == proto) & (r.model == model)].groupby("dataset")[["acc", "acc_lo", "acc_hi"]].mean().reindex(order) * 100
            ax.errorbar(g.acc, y + off, xerr=[g.acc - g.acc_lo, g.acc_hi - g.acc], fmt=mk, color=col, ms=4, lw=1,
                        capsize=0, label={"random": "random image-level split", "clean": "leak-free split"}[proto])
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel("Test accuracy (%), mean of 5 seeds, 95% CI")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_yticks(y, [NAMES.get(k, k) for k in order])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout()
    save(fig, "fig5_random_vs_clean")


def fig4():
    """Per model: claimed accuracy vs accuracy measured on leaked, clean and external images.
    Reads results/tables/table3_hf_models_long.csv (code/hf_table.py). Malaria models are in Table 3 only."""
    p = ROOT / "results" / "tables" / "table3_hf_models_long.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    panels = [("brain_tumour_mri", "a  Brain tumour MRI (Kaggle, Nickparvar): official test"),
              ("alzheimer_mri", "b  Alzheimer MRI (Kaggle): official test (no subject IDs in the dataset)"),
              ("pneumonia_cxr", "c  Pneumonia chest X-ray: Kermany official test (children) and adult RSNA X-rays"),
              ("skin_lesion", "d  Skin lesions, models trained on HAM10000 or ISIC 2019: ISIC 2018 challenge test")]
    roles = [("leaked", S2, "o", "official test images with a copy or same-patient image in training"),
             ("clean", S1, "s", "official test images with no copy or same-patient image in training"),
             ("external", S3, "^", "external images (adult RSNA chest X-rays from the NIH set)")]
    sizes = [d[d.task == t].model.nunique() for t, _ in panels]
    fig, axs = plt.subplots(len(panels), 1, figsize=(W, (34 + 5.2 * sum(sizes) + 9 * len(panels)) * MM), sharex=True,
                            gridspec_kw={"height_ratios": sizes})
    handles = {}
    for ax, (task, title) in zip(axs, panels):
        x = d[d.task == task]
        order = x[x.role == "clean"].sort_values("acc").model.tolist()  # highest clean accuracy on top
        y = {m: i for i, m in enumerate(order)}
        for m in order:
            xm = x[x.model == m]
            vals = xm[xm.role.isin(["leaked", "clean", "external"])].acc.tolist() + xm.claimed_accuracy.dropna().iloc[:1].tolist()
            ax.hlines(y[m], min(vals), max(vals), color=GRID, lw=2, zorder=1)
        for role, col, mk, lab in roles:
            g = x[x.role == role]
            if g.empty:
                continue
            h = ax.errorbar(g.acc, g.model.map(y), xerr=[g.acc - g.ci_lo, g.ci_hi - g.acc], fmt=mk, color=col, ms=4, lw=1,
                            capsize=0, zorder=3)
            handles.setdefault(lab, h)
        cl = x.drop_duplicates("model").dropna(subset=["claimed_accuracy"])
        h, = ax.plot(cl.claimed_accuracy, cl.model.map(y), "D", mfc="white", mec=INK, mew=1, ms=4.5, ls="none", zorder=4)
        handles.setdefault("accuracy claimed on the model card", h)
        ax.set_yticks(range(len(order)), [m if len(m) <= 48 else m[:47] + "\u2026" for m in order], fontsize=6.5)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axs[-1].set_xlim(0, 101)
    axs[-1].set_xlabel("Accuracy (%), 95% cluster-bootstrap CI")
    keys = ["accuracy claimed on the model card"] + [r[3] for r in roles]
    fig.legend([handles[k] for k in keys if k in handles], [k for k in keys if k in handles], loc="upper center", ncol=2,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig6_hf_claimed_vs_measured")


def fig_design():
    """Study overview (Figure 1): the four parts and what each produces."""
    import textwrap
    from matplotlib.patches import FancyBboxPatch
    H = 84
    fig = plt.figure(figsize=(W, H * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 180)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, title, body, ref="", edge=INK2, face="white", wrap=29):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=face, ec=edge, lw=0.8))
        ax.text(x + 2.5, y + h - 3, title, ha="left", va="top", fontsize=7.5, fontweight="bold", color=INK)
        ty = y + h - (7.5 if h < 20 else 9)
        for item in body:
            t = textwrap.fill(item, wrap)
            ax.text(x + 2.5, ty, t, ha="left", va="top", fontsize=6.6, color=INK, linespacing=1.3)
            ty -= 3.05 * (t.count("\n") + 1) + 2.4
        if ref:
            ax.text(x + 2.5, y + 2.5, ref, ha="left", va="bottom", fontsize=6.6, color=INK2)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, mutation_scale=7))

    bw, gap, y, h = 41.5, 3.5, 19, 47
    xs = [1 + i * (bw + gap) for i in range(4)]
    right = xs[3] + bw
    box(xs[1], 70.5, right - xs[1], 13, "Ten public datasets, seven modalities, 112,211 images",
        ["MRI, chest X-ray, dermoscopy, fundus photography, ultrasound, histology, microscopy"],
        edge=S1, face="#eef5fd", wrap=120)
    parts = [("1  What papers report", ["834 PubMed papers that use the datasets",
                                         "test accuracy, split level and external testing read from abstracts by a language model",
                                         "errors corrected against the abstracts"], "Fig. 2"),
             ("2  Leak audit", ["links: identical files, identical or mirrored perceptual hashes, DINOv2 near-copies, same patient",
                                "linked images form clean groups"], "Table 1, Figs. 3 and 4"),
             ("3  Retest", ["random image-level split vs clean group-level split vs official split",
                            "1-NN and linear classifier on frozen features, five seeds",
                            "end-to-end trained network on the two brain MRI sets"], "Table 2, Fig. 5, Table S3"),
             ("4  Public models", ["298 Hugging Face candidates: model card audit",
                                   "26 most downloaded run on official test images, split into leaked and clean by the groups from part 2, and on external images"],
              "Table 3, Figs. 6 and 7")]
    for x, (t, b, r) in zip(xs, parts):
        box(x, y, bw, h, t, b, r)
    for x in xs[1:]:
        arrow(x + bw / 2, 70.5, x + bw / 2, y + h)
    arrow(xs[1], 77, xs[0] + bw / 2, y + h)
    ax.text(xs[0] + bw / 2 - 2, 75, "papers using\nthe datasets", ha="center", va="bottom", fontsize=6.6, color=INK2)
    arrow(xs[1] + bw, y + h / 2, xs[2], y + h / 2)
    box(xs[1], 0.5, right - xs[1], 13, "Release", ["clean group-level splits for all ten datasets, cross-dataset image lists, "
                                               "leakage checker, analysis code"], edge=S3, face="#e9f8f4", wrap=120)
    for x in xs[1:3]:
        arrow(x + bw / 2, y, x + bw / 2, 13.5)
    save(fig, "fig1_study_design")

if __name__ == "__main__":
    fig_design()
    fig1()
    r = retest_table()
    fig2(r)
    fig3(r)
    fig4()

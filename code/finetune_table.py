"""Table S3: the end-to-end fine-tuned network next to the frozen-feature classifiers, on the same splits
(Kaggle brain tumour set: random, leak-free, official; figshare brain set: random, leak-free).

Frozen predictions are recomputed with the functions of code/retest.py and must reproduce results/retest exactly.
Output: results/finetune/frozen_preds.csv, results/tables/tableS3_finetune.csv, tableS3_gaps.json,
figures/figS2_finetune.png/.pdf
Run: python -I -X utf8 code/finetune_table.py [--frozen-only]
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("retest", ROOT / "code" / "retest.py")
retest = importlib.util.module_from_spec(_s)
_s.loader.exec_module(retest)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KAGGLE, FIGSHARE = "brain_nickparvar_kaggle", "brain_figshare_cheng"
OUT, TAB, FIG = ROOT / "results" / "finetune", ROOT / "results" / "tables", ROOT / "figures"
RUNS = ["random_s0", "clean_s0", "official", "figshare_random_s0", "figshare_clean_s0"]
MODELS = {"finetuned": "pred", "linear": "pred_linear", "1nn": "pred_1nn"}


def split_idx(run, m, y, groups):
    if run == "official":
        return np.nonzero((m.split == "train").values)[0], np.nonzero((m.split == "test").values)[0]
    pool = np.arange(len(m))
    if run.endswith("random_s0"):
        return next(retest.StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(pool, y))
    return next(retest.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(pool, y, groups))


def frozen():
    rows = []
    for run in RUNS:
        ds = FIGSHARE if run.startswith("figshare") else KAGGLE
        P = ROOT / "data" / "processed" / ds
        m = pd.read_csv(P / "manifest.csv", dtype=str, keep_default_na=False)
        g = pd.read_csv(P / "groups.csv", dtype={"item_id": str}).group_clean.values
        X, y = np.load(P / "emb_dinov2s.npy").astype(np.float32), retest.label_of(ds, m)
        ref = pd.read_csv(ROOT / "results" / "retest" / f"{ds}.csv")
        tr, te = split_idx(run, m, y, g)
        d = pd.DataFrame({"run": run, "item_id": m.item_id.values[te], "label": y[te], "group": g[te],
                          "leaked": np.isin(g[te], g[tr]).astype(int)})
        for mod in ("linear", "1nn"):
            d[f"pred_{mod}"] = retest.fit_predict(X[tr], y[tr], X[te], mod)[0]
            r = ref[(ref.protocol == run.removeprefix("figshare_").split("_")[0]) & (ref.model == mod) & (ref.seed == 0)].iloc[0]
            got = (d[f"pred_{mod}"] == d.label).mean()
            assert abs(got - r.acc) < 1e-12 and len(te) == r.n_test, (run, mod, got, r.acc)
            print(run, mod, round(got * 100, 2), "= results/retest", flush=True)
        rows.append(d)
    pd.concat(rows).to_csv(OUT / "frozen_preds.csv", index=False)


def boots(ok, groups, seed):
    """1,000 cluster-bootstrap accuracies."""
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    n, c = np.bincount(inv, minlength=G), np.bincount(inv, weights=ok, minlength=G)
    W = np.random.default_rng(seed).multinomial(G, np.full(G, 1 / G), size=retest.NBOOT)
    return (W @ c) / (W @ n)


def main():
    fz = pd.read_csv(OUT / "frozen_preds.csv", dtype={"item_id": str})
    rows, B = [], {}
    for run in RUNS:
        f = pd.read_csv(OUT / f"{run}_preds.csv", dtype={"item_id": str})
        d = f.merge(fz[fz.run == run], on="item_id", suffixes=("", "_f"), validate="1:1")
        assert len(d) == len(f) and (d.label == d.label_f).all() and (d.leaked == d.leaked_f).all() and (d.group == d.group_f).all()
        js = json.loads((OUT / f"{run}.json").read_text(encoding="utf-8"))
        assert abs((d.pred == d.label).mean() - js["all"]["acc"]) < 1e-12
        for part, k in (("all", d.leaked >= 0), ("leaked", d.leaked == 1), ("not leaked", d.leaked == 0)):
            if not k.any() or (part != "all" and k.all()):
                continue
            s = d[k]
            for mod, col in MODELS.items():
                ok = (s[col] == s.label).values.astype(float)
                g = np.arange(len(s)) if "random" in run and part == "all" else s.group.values
                b = B[(run, part, mod)] = boots(ok, g, 0 if part != "not leaked" else 1)
                rows.append({"run": run, "test_images": part, "n": len(s), "model": mod, "acc": 100 * ok.mean(),
                             "lo": 100 * np.percentile(b, 2.5), "hi": 100 * np.percentile(b, 97.5),
                             "bacc": 100 * retest.balanced_accuracy_score(s.label, s[col])})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "tableS3_finetune.csv", index=False, float_format="%.4f")
    A = t.set_index(["run", "test_images", "model"])
    gaps = {}
    for mod in MODELS:
        for name, x, z in (("random_minus_clean", ("random_s0", "all"), ("clean_s0", "all")),
                           ("figshare_random_minus_clean", ("figshare_random_s0", "all"), ("figshare_clean_s0", "all")),
                           ("official_leaked_minus_not", ("official", "leaked"), ("official", "not leaked")),
                           ("random_leaked_minus_not", ("random_s0", "leaked"), ("random_s0", "not leaked"))):
            # the two test sets share no images or groups within a comparison's resampling unit; clean uses its own seed
            d = B[(*x, mod)] - np.random.default_rng(7).permutation(B[(*z, mod)])
            gaps[f"{mod}:{name}"] = {"acc": A.loc[(*x, mod), "acc"] - A.loc[(*z, mod), "acc"],
                                     "lo": 100 * np.percentile(d, 2.5), "hi": 100 * np.percentile(d, 97.5),
                                     "bacc": A.loc[(*x, mod), "bacc"] - A.loc[(*z, mod), "bacc"]}
    (TAB / "tableS3_gaps.json").write_text(json.dumps(gaps, indent=1), encoding="utf-8")
    print(t.round(1).to_string(index=False))
    print(pd.DataFrame(gaps).T.round(1).to_string())


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2, grid, mm = "#666666", "#e6e6e6", 1 / 25.4
    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": ink2, "axes.labelcolor": "#191919", "xtick.color": ink2,
                         "ytick.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    t = pd.read_csv(TAB / "tableS3_finetune.csv").set_index(["run", "test_images", "model"])
    names = {"1nn": "1-nearest neighbour\n(frozen features)", "linear": "Linear classifier\n(frozen features)", "finetuned": "Network trained\nend to end"}
    panels = [("a  Kaggle brain tumour set",
               [("random_s0", "all", "#f47230", "o", "random split"), ("clean_s0", "all", "#257de0", "s", "leak-free split")]),
              ("b  Figshare brain tumour set",
               [("figshare_random_s0", "all", "#f47230", "o", "random split"), ("figshare_clean_s0", "all", "#257de0", "s", "leak-free split")]),
              ("c  Kaggle set, official test images",
               [("official", "leaked", "#f47230", "o", "linked"), ("official", "not leaked", "#257de0", "s", "not linked")])]
    fig, axs = plt.subplots(1, 3, figsize=(180 * mm, 60 * mm), sharey=True, sharex=True)
    for ax, (title, series) in zip(axs, panels):
        for i, mod in enumerate(names):
            x = [t.loc[(q[0], q[1], mod), "acc"] for q in series]
            ax.plot(x, [-i, -i], color=grid, lw=3, zorder=1, solid_capstyle="butt")
            ax.text(np.mean(x), -i + 0.2, f"{x[0] - x[1]:.1f}".replace("-", "\u2212") + " points", ha="center", va="bottom", fontsize=7, color="#191919")
            for q, v in zip(series, x):
                a = t.loc[(q[0], q[1], mod)]
                ax.errorbar(v, -i, xerr=[[v - a.lo], [a.hi - v]], fmt=q[3], color=q[2], ms=5, lw=1.2, zorder=3,
                            label=q[4] if i == 0 else None)
        ax.set_title(title, loc="left", fontsize=7.5, pad=18)
        ax.set_xlabel("Accuracy (%), 95% CI")
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncol=2, frameon=False, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
    axs[0].set_yticks([-i for i in range(len(names))], list(names.values()))
    axs[0].set_ylim(-len(names) + 0.5, 0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figS2_finetune.{ext}", dpi=300, bbox_inches="tight")
    print("wrote figS2_finetune")


if __name__ == "__main__":
    if "--frozen-only" in sys.argv or not (OUT / "frozen_preds.csv").exists():
        frozen()
    if "--frozen-only" not in sys.argv:
        main()
        figure()

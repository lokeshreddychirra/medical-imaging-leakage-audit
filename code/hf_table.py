"""Table 3: Hugging Face models, accuracy claimed on the model card vs accuracy measured here.

Reads results/hf_census/claims_hand.csv, results/hf_eval/summary.csv and
results/hf_eval/clean_subset.csv (no hand-typed numbers). One long table (one row per
model x measurement) and one wide table (one row per model).

Roles of the measurements
  leaked    official test images whose clean group also holds a training image
  clean     official test images without one (Kermany: the whole official test, none leaked;
            HAM10000: the ISIC 2018 challenge test, 3 of 1,511 images leaked and left out)
  external  images from another source: adult RSNA chest X-rays inside the COVID-19
            Radiography Database (Kermany children removed by pHash); for the Tanzania
            malaria model, NIH thin-smear cells
  seen      a sample of the dataset's own training images (HAM10000 train; NIH malaria for a
            model whose training data are not stated)
Output: results/tables/table3_hf_models_long.csv, table3_hf_models.csv and .md
"""
from pathlib import Path

import pandas as pd


def md(df):
    """Plain markdown table (no extra package); same as results_tables.md."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "tables"

claims = pd.read_csv(RES / "hf_census" / "claims_hand.csv")
summ = pd.read_csv(RES / "hf_eval" / "summary.csv")
cs = pd.read_csv(RES / "hf_eval" / "clean_subset.csv")
task_of = dict(zip(summ.model, summ.task))

rows = []


def add(model, role, set_name, n, acc, lo, hi, bacc):
    rows.append(dict(task=task_of[model], model=model, role=role, eval_set=set_name, n=int(n),
                     acc=100 * acc, ci_lo=100 * lo, ci_hi=100 * hi, bal_acc=100 * bacc))


for r in cs.itertuples():
    if r.eval_set == "official_test" and r.dataset in ("brain_nickparvar_kaggle", "alzheimer_kaggle_hf"):
        if r.subset in ("leaked", "clean"):
            add(r.model, r.subset, f"{r.dataset} official test, {r.subset}", r.n, r.acc, r.ci_lo, r.ci_hi, r.bal_acc)
    elif r.eval_set == "official_test" and r.dataset == "kermany_pneumonia" and r.subset == "all":
        add(r.model, "clean", "kermany official test (no leaked images)", r.n, r.acc, r.ci_lo, r.ci_hi, r.bal_acc)
    elif r.eval_set == "isic2018_test" and r.subset in ("clean", "leaked"):
        if r.subset == "clean":
            add(r.model, "clean", "ISIC 2018 challenge test, clean", r.n, r.acc, r.ci_lo, r.ci_hi, r.bal_acc)
    elif r.eval_set == "rsna_adult_external" and r.subset in ("adult_only", "kermany_child"):
        role = "external" if r.subset == "adult_only" else "kermany_child_in_external"
        add(r.model, role, f"COVID-19 Radiography DB, {r.subset}", r.n, r.acc, r.ci_lo, r.ci_hi, r.bal_acc)
for r in summ.itertuples():
    if r.eval_set == "ham_train_sample":
        add(r.model, "seen", "HAM10000 training sample", r.n, r.acc, r.acc_lo, r.acc_hi, r.bacc)
    elif r.eval_set == "nlm_sample":
        role = "external" if "tanzania" in r.model else "seen"
        add(r.model, role, "NIH malaria cells sample", r.n, r.acc, r.acc_lo, r.acc_hi, r.bacc)

long = pd.DataFrame(rows).merge(claims[["model", "claimed_accuracy", "claim_where", "eval_set_as_stated", "training_data_named"]],
                                on="model", how="left")
long["claimed_accuracy"] = 100 * long.claimed_accuracy
long = long.round(1)

wide = long.pivot_table(index=["task", "model"], columns="role", values=["acc", "n"], aggfunc="first")
wide.columns = [f"{v}_{role}" for v, role in wide.columns]
wide = wide.reset_index().merge(claims[["model", "claimed_accuracy", "claim_where", "eval_set_as_stated"]], on="model", how="left")
wide["claimed_accuracy"] = (100 * wide.claimed_accuracy).round(1)
ref = wide["acc_external"].where(wide.task.isin(["pneumonia_cxr", "malaria_cells"]), wide["acc_clean"])
wide["claim_minus_measured"] = (wide.claimed_accuracy - ref).round(1)
order = ["brain_tumour_mri", "alzheimer_mri", "pneumonia_cxr", "skin_lesion", "malaria_cells"]
wide["t"] = wide.task.map(order.index)
wide = wide.sort_values(["t", "acc_clean"], ascending=[True, False]).drop(columns="t")
cols = ["task", "model", "claimed_accuracy", "claim_where", "eval_set_as_stated", "acc_leaked", "n_leaked", "acc_clean", "n_clean",
        "acc_external", "n_external", "acc_seen", "n_seen", "acc_kermany_child_in_external", "n_kermany_child_in_external",
        "claim_minus_measured"]
wide = wide[[c for c in cols if c in wide]]

long.to_csv(OUT / "table3_hf_models_long.csv", index=False)
wide.to_csv(OUT / "table3_hf_models.csv", index=False)
(OUT / "table3_hf_models.md").write_text(md(wide), encoding="utf8")
print(wide.drop(columns=["claim_where", "eval_set_as_stated"]).to_string(index=False))

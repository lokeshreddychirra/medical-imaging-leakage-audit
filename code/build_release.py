"""Build the local release package: clean split files, leak lists and dataset licences (no images).

Output (release/):
  splits/<dataset>.csv     one row per image: item_id, source path in the original download, sha256 of the
                           original file bytes, pHash, label, official split, clean group, clean fold (0-4),
                           and for official test images whether their clean group also holds a training image
  lists/kermany_in_covid_radiography.csv   COVID-19 Radiography images that are Kermany paediatric images
                                           (pHash Hamming distance <= 2)
  lists/cheng_patients_in_nickparvar.csv   Kaggle brain tumour MRI images traced to a figshare (Cheng) patient
  literature/              extracted values per paper (no abstracts), every correction with its reason, the check sample
  models/                  measured and claimed accuracy of the Hugging Face models, and the documentation audit
  summary.csv              per dataset: images, clean groups, official test leak share, sources and licences
  code/                    copy of code/*.py
  SHA256SUMS.txt           checksums of every file in release/
README.md, the licence and citation files, requirements.txt and checker/check_leakage.py are written by hand.

The clean folds reproduce the paper's split for seed 0: StratifiedGroupKFold(5, shuffle=True, random_state=0)
over the same pool and labels as code/retest.py, so fold 0 is the clean test set used there for seed 0.
Run: python -I -X utf8 code/build_release.py
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_splits as cs  # noqa: E402
import literature_data as ld  # noqa: E402
import retest as rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REL = ROOT / "release"

# Source and licence as stated by each source page at download (2026-12-21); images are not redistributed.
SOURCES = {
    "brain_nickparvar_kaggle": ("Kaggle masoudnickparvar/brain-tumor-mri-dataset", "CC BY 4.0"),
    "brain_figshare_cheng": ("figshare, Cheng et al. brain tumour dataset", "CC BY 4.0"),
    "alzheimer_kaggle_hf": ("Hugging Face Falah/Alzheimer_MRI (copy of the Kaggle 4-class Alzheimer MRI slices)", "Apache-2.0 (per dataset card)"),
    "kermany_pneumonia": ("Kaggle paultimothymooney/chest-xray-pneumonia (Kermany et al. 2018)", "Kaggle lists 'other'; original Mendeley Data release CC BY 4.0"),
    "covid_radiography": ("Kaggle tawsifurrahman/covid19-radiography-database", "Kaggle lists 'copyright-authors'"),
    "ham10000": ("Harvard Dataverse HAM10000 and ISIC 2018 Task 3 test", "CC BY-NC 4.0"),
    "aptos_dr224": ("Kaggle sovitrath/diabetic-retinopathy-224x224-gaussian-filtered (from APTOS 2019)", "Kaggle lists CC0-1.0; APTOS 2019 competition rules apply to the source images"),
    "busi_ultrasound": ("Kaggle aryashah2k/breast-ultrasound-images-dataset (Al-Dhabyani et al. 2020)", "Kaggle lists CC0-1.0"),
    "lc25000_histology": ("Kaggle andrewmvd/lung-and-colon-cancer-histopathological-images (Borkowski et al. 2019)", "Kaggle lists CC BY-SA 4.0"),
    "malaria_nlm": ("NIH National Library of Medicine, malaria cell images (data.lhncbc.nlm.nih.gov)", "Public NLM data"),
}
DATASETS = list(SOURCES)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_file(ds):
    m = pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)
    g = pd.read_csv(PROC / ds / "groups.csv", dtype={"item_id": str})
    assert (g.item_id.values == m.item_id.values).all()
    groups = g.group_clean.values
    y = rt.label_of(ds, m)
    pool = np.nonzero(~m.split.isin(["isic2018_test"]).values)[0] if ds == "ham10000" else np.arange(len(m))
    fold = np.full(len(m), -1)
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for f, (_, te) in enumerate(sgk.split(pool, y[pool], groups[pool])):
        fold[pool[te]] = f
    trm = m.split.isin(rt.TRAIN_SPLITS).values
    tem = m.split.isin(rt.TEST_SPLITS).values
    leaked = np.where(tem, np.isin(groups, groups[trm]).astype(int), -1) if trm.any() and tem.any() else np.full(len(m), -1)
    out = pd.DataFrame({"item_id": m.item_id, "source_path": m.source, "sha256": m.sha256, "phash": m.phash,
                        "label": m.label, "official_split": m.split, "clean_group": groups,
                        "clean_fold": fold, "official_test_leaked": leaked})
    for c in ("clean_fold", "official_test_leaked"):
        out[c] = out[c].astype("Int64").mask(out[c] < 0)
    out.to_csv(REL / "splits" / f"{ds}.csv", index=False)
    sizes = pd.Series(groups).value_counts()
    n_test = int(tem.sum())
    return {"dataset": ds, "images": len(m), "clean_groups": int(len(sizes)), "largest_group": int(sizes.iloc[0]),
            "images_in_multi_image_groups_pct": round(100 * float(sizes[sizes > 1].sum()) / len(m), 1),
            "official_test_images": n_test if trm.any() else 0,
            "official_test_leaked_pct": round(100 * float((leaked == 1).sum()) / n_test, 1) if trm.any() and n_test else None,
            "clean_test_fold0_images": int((fold == 0).sum()),
            "source": SOURCES[ds][0], "licence": SOURCES[ds][1]}


def lists():
    km = pd.read_csv(PROC / "covid_radiography" / "kermany_match.csv", dtype={"item_id": str})
    cm = pd.read_csv(PROC / "covid_radiography" / "manifest.csv", dtype=str, keep_default_na=False)[["item_id", "source", "sha256"]]
    k = km[km.min_ham <= 2].merge(cm, on="item_id")
    k = k.rename(columns={"source": "source_path", "min_ham": "phash_hamming_to_nearest_kermany"})
    k[["item_id", "source_path", "sha256", "label", "phash_hamming_to_nearest_kermany"]].to_csv(
        REL / "lists" / "kermany_in_covid_radiography.csv", index=False)
    m = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "manifest.csv", dtype=str, keep_default_na=False)
    pid = cs.nickparvar_cheng_pid(m)
    c = m.assign(cheng_patient_id=pid.values)[pid.values != ""]
    c = c.rename(columns={"source": "source_path", "split": "official_split"})
    t = pd.read_csv(ROOT / "results" / "near_dups" / "patient_trace.csv", dtype=str, keep_default_na=False).set_index("item_id")
    c["figshare_image"], c["pixel_correlation"] = t.figshare_item.reindex(c.item_id).values, t.correlation.reindex(c.item_id).values
    c[["item_id", "source_path", "sha256", "label", "official_split", "cheng_patient_id", "figshare_image", "pixel_correlation"]].to_csv(
        REL / "lists" / "cheng_patients_in_nickparvar.csv", index=False)
    odd = m[(m.split == "test") & (m.label == "glioma") & ~((m.width == "512") & (m.height == "512"))]
    g = pd.read_csv(PROC / "brain_nickparvar_kaggle" / "groups.csv", dtype={"item_id": str}).set_index("item_id").group_clean
    odd = odd.assign(official_test_leaked=g.reindex(odd.item_id).isin(g.reindex(m[m.split == "train"].item_id)).astype(int).values)
    assert len(odd) == 76 and odd.official_test_leaked.sum() == 6
    s = pd.read_csv(PROC / "sartaj_hashes.csv", dtype=str)
    s = s[s.path.str.startswith("Testing/glioma_tumor/")].drop_duplicates("sha256").set_index("sha256").path
    odd["sartaj_path"] = s.reindex(odd.sha256).values
    x = pd.read_csv(ROOT / "results" / "finetune" / "odd_glioma_label_conflicts.csv").query("same_scan_by_eye == 1").set_index("test_glioma").training_image
    odd["same_scan_as_training_meningioma"] = x.reindex(odd.item_id).values
    assert odd.sartaj_path.notna().all() and odd.same_scan_as_training_meningioma.notna().sum() == 5
    odd.rename(columns={"source": "source_path"})[["item_id", "source_path", "sha256", "width", "height", "official_test_leaked",
                                                       "sartaj_path", "same_scan_as_training_meningioma"]].to_csv(
        REL / "lists" / "odd_sized_test_gliomas_in_nickparvar.csv", index=False)
    return len(k), len(c), int(c.cheng_patient_id.nunique())


def literature_and_models():
    lit, tab = ROOT / "results" / "literature", ROOT / "results" / "tables"
    d = ld.load()
    d = d.assign(accuracy_pooled_or_dataset_not_named=(d.pooled == "yes").astype(int)).sort_values(["dataset", "pmid"])
    d[["dataset", "pmid", "doi", "year", "journal", "acc", "split_level", "external_test", "accuracy_pooled_or_dataset_not_named"]].rename(
        columns={"acc": "test_accuracy_pct"}).to_csv(REL / "literature" / "papers.csv", index=False)
    shutil.copy2(lit / "corrections_2026-12-22.csv", REL / "literature" / "corrections.csv")
    shutil.copy2(lit / "ai_check_sample_2026-12-22.csv", REL / "literature" / "check_sample.csv")
    shutil.copy2(tab / "table3_hf_models.csv", REL / "models" / "claimed_and_measured.csv")
    shutil.copy2(ROOT / "results" / "hf_eval" / "clean_subset.csv", REL / "models" / "accuracy_by_subset.csv")
    shutil.copy2(tab / "tableS2_hf_documentation.csv", REL / "models" / "documentation_audit.csv")
    return len(d), d.pmid.nunique()


def main():
    for d in ("splits", "lists", "literature", "models"):
        (REL / d).mkdir(parents=True, exist_ok=True)
    rows = [split_file(ds) for ds in DATASETS]
    s = pd.DataFrame(rows)
    s.to_csv(REL / "summary.csv", index=False)
    nk, nc, npid = lists()
    nr, np_ = literature_and_models()
    print(s.drop(columns=["source", "licence"]).to_string(index=False))
    print(f"Kermany images in COVID-19 Radiography: {nk}; Nickparvar images traced to {npid} Cheng patients: {nc}; literature: {nr} records, {np_} papers")
    # the scripts behind every number in the paper
    (REL / "code").mkdir(exist_ok=True)
    for p in sorted((ROOT / "code").glob("*.py")):
        shutil.copy2(p, REL / "code" / p.name)
    files = sorted(p for p in REL.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt" and ".git" not in p.relative_to(REL).parts)
    (REL / "SHA256SUMS.txt").write_text("".join(f"{sha256_file(p)}  {p.relative_to(REL).as_posix()}\n" for p in files),
                                        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

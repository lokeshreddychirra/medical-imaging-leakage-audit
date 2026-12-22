"""Write the original image bytes for the Hugging Face evaluation sets (local only).

Sets (fixed seed 20261221 for samples):
  brain_nickparvar_kaggle : official test (1,600)
  alzheimer_kaggle_hf     : official test (1,280)
  kermany_pneumonia       : official test (624)
  covid_radiography       : adult external set for pneumonia models, RSNA-sourced only:
                            750 'Normal' + 750 'Lung_Opacity' (per the database's own metadata)
  ham10000                : ISIC 2018 test (1,511) + 1,500 HAM10000 training images (stratified)
  malaria_nlm             : 3,000 cells (stratified by label)
Output: data/processed/<ds>/orig_eval/<item_id>.<ext> and results/hf_eval/eval_set_<ds>.csv
Run: python -I -X utf8 code/export_eval_originals.py <ds> ...
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import build_manifest as bm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "hf_eval"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261221


def man(ds):
    return pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)


def strat(df, n, by="label"):
    frac = min(1.0, n / len(df))
    return df.groupby(by).sample(frac=frac, random_state=SEED)


def rsna_ids():
    z = zipfile.ZipFile(bm.kaggle_zip("tawsifurrahman/covid19-radiography-database"))
    ids = {}
    for cls in ("Normal", "Lung_Opacity"):
        x = pd.read_excel(io.BytesIO(z.read(f"COVID-19_Radiography_Dataset/{cls}.metadata.xlsx")))
        ids[cls] = set(x.loc[x.URL.astype(str).str.contains("rsna-pneumonia"), "FILE NAME"].astype(str).str.upper())
    return ids


def pick(ds):
    m = man(ds)
    if ds in ("brain_nickparvar_kaggle", "alzheimer_kaggle_hf", "kermany_pneumonia"):
        s = m[m.split == "test"].assign(eval_set="official_test")
    elif ds == "ham10000":
        a = m[m.split == "isic2018_test"].assign(eval_set="isic2018_test")
        b = strat(m[m.split == "ham_train"], 1500).assign(eval_set="ham_train_sample")
        s = pd.concat([a, b])
    elif ds == "malaria_nlm":
        s = strat(m, 3000).assign(eval_set="nlm_sample")
    elif ds == "covid_radiography":
        ids = rsna_ids()
        m = m.assign(fname=m.item_id.str.split("_images_").str[-1].str.upper())
        keep = [strat(m[(m.label == c) & m.fname.isin(ids[c])], 750) for c in ("Normal", "Lung_Opacity")]
        s = pd.concat(keep).drop(columns="fname").assign(eval_set="rsna_adult_external")
    else:
        raise SystemExit(f"no eval set for {ds}")
    return s


def export(ds):
    s = pick(ds)
    want = set(s.item_id)
    d = PROC / ds / "orig_eval"
    d.mkdir(exist_ok=True)
    reader = getattr(bm, "read_" + ds)
    files = {}
    for meta, raw, _ in reader():
        if meta["item_id"] in want:
            ext = Path(meta["source"]).suffix.lower() or ".jpg"
            f = d / (meta["item_id"] + ext)
            f.write_bytes(raw)
            files[meta["item_id"]] = str(f.relative_to(ROOT)).replace("\\", "/")
    s = s.assign(file=s.item_id.map(files))
    missing = s.file.isna().sum()
    print(ds, s.eval_set.value_counts().to_dict(), "missing", int(missing))
    return s[["dataset", "item_id", "split", "label", "eval_set", "file"]]


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        export(ds).to_csv(OUT / f"eval_set_{ds}.csv", index=False)

"""Cross-check COVID-19 Radiography DB sources: metadata URL vs pHash match to Kermany.

Also checks whether the 'rsna_adult_external' HF eval set (picked by metadata)
contains Kermany child images.
"""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd  # noqa: E402

import build_manifest as bm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
c = pd.read_csv(PROC / "covid_radiography" / "manifest.csv", dtype=str, keep_default_na=False)
k = pd.read_csv(PROC / "kermany_pneumonia" / "manifest.csv", dtype=str, keep_default_na=False)
c["kid_phash"] = c.phash.isin(set(k.phash))
z = zipfile.ZipFile(bm.kaggle_zip("tawsifurrahman/covid19-radiography-database"))
x = pd.read_excel(io.BytesIO(z.read("COVID-19_Radiography_Dataset/Normal.metadata.xlsx")))
print("Normal metadata columns:", list(x.columns), "rows", len(x))
print("URL values:", x.URL.astype(str).value_counts().head(4).to_dict())
print("FILE NAME sample:", x["FILE NAME"].astype(str).head(3).tolist(), x["FILE NAME"].astype(str).tail(2).tolist())
print("item_id sample:", c[c.label == "Normal"].item_id.head(3).tolist())
rs = set(x.loc[x.URL.astype(str).str.contains("rsna"), "FILE NAME"].astype(str).str.upper())
n = c[c.label == "Normal"].copy()
n["fname"] = n.item_id.str.split("_images_").str[-1].str.upper()
n["meta_rsna"] = n.fname.isin(rs)
print("Normal: metadata-RSNA x pHash-Kermany\n", pd.crosstab(n.meta_rsna, n.kid_phash))
print("kid_phash by label:", c.groupby("label").kid_phash.sum().to_dict())
e = pd.read_csv(ROOT / "results" / "hf_eval" / "eval_set_covid_radiography.csv", dtype=str, keep_default_na=False)
e = e.merge(c[["item_id", "kid_phash"]], on="item_id")
print("rsna_adult_external eval set: Kermany pHash matches by label", e.groupby("label").kid_phash.sum().to_dict(), "n", len(e))

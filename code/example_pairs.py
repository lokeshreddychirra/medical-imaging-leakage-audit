"""Figure 4: linked test/training image pairs from the Kaggle brain tumour MRI set, whole images, three planes.

Rows a to c: for each plane, the first pair of that kind among the official test images with a tumour, taken in a random
order (seed 0); the plane was read by eye. Row d: three of the five scans filed as glioma in the test split and as
meningioma in the training split. The script checks every pair against the released links before drawing.
Images: Nickparvar 2026, CC BY 4.0. Writes figures/fig4_linked_pairs.png/.pdf
Run: python -I -X utf8 code/example_pairs.py
"""
import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed" / "brain_nickparvar_kaggle"
RAW = ROOT / "data" / "raw" / "kaggle__masoudnickparvar__brain-tumor-mri-dataset"
CUT = 0.95  # embedding cut-off of this dataset (Table 1)
INK, INK2 = "#191919", "#666666"
ROWS = [("near", "a  Near-copy or adjacent slice", ["Te-me_94 Tr-me_946", "Te-pi_206 Tr-pi_1155", "Te-me_165 Tr-me_1112"]),
        ("mirror", "b  Mirrored copy", ["Te-pi_274 Tr-pi_1119", "Te-me_154 Tr-me_395", "Te-me_53 Tr-me_107"]),
        ("patient", "c  Same patient, another slice", ["Te-gl_83 Tr-gl_1300", "Te-me_154 Tr-me_1130", "Te-me_53 Tr-me_215"]),
        ("label", "d  Same scan, two labels (all axial)", ["Te-gl_68 Tr-me_458", "Te-gl_160 Tr-me_1122", "Te-gl_140 Tr-me_962"])]
CLASS = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "notumor"}

m = pd.read_csv(P / "manifest.csv", dtype=str, keep_default_na=False)
m["group"] = pd.read_csv(P / "groups.csv", dtype={"item_id": str}).group_clean.values
m = m.merge(pd.read_csv(P / "mirror_phash.csv", dtype=str)[["item_id", "ph", "phf"]], on="item_id", how="left").set_index("item_id")
rel = pd.read_csv(ROOT / "release" / "splits" / "brain_nickparvar_kaggle.csv", dtype=str).set_index("item_id")
pat = pd.read_csv(ROOT / "release" / "lists" / "cheng_patients_in_nickparvar.csv", dtype=str).set_index("item_id").cheng_patient_id
E = np.load(P / "emb_dinov2s.npy").astype("f4")
E /= np.linalg.norm(E, axis=1, keepdims=True)
pos = {k: i for i, k in enumerate(m.index)}
Z = zipfile.ZipFile(next(RAW.glob("*.zip")))
names = {"/".join(n.split("/")[-3:]): n for n in Z.namelist()}


def item(short):
    side = "Testing" if short.startswith("Te-") else "Training"
    return f"{side}_{CLASS[short[3:5]]}_{short}"


def picture(i):
    return np.asarray(Image.open(io.BytesIO(Z.read(names[rel.source_path[i]]))).convert("L"))


MM = 1 / 25.4
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "savefig.dpi": 300})
S, GAP, PAIR, TOP, HEAD = 28.0, 1.0, 4.0, 9.0, 8.5   # image side, gap in a pair, gap between pairs, header, row title (mm)
W, H = 6 * S + 3 * GAP + 2 * PAIR, TOP + 4 * (S + HEAD) + 1.5
fig = plt.figure(figsize=(W * MM, H * MM), facecolor="white")
put = lambda x, y, t, **k: fig.text(x / W, 1 - y / H, t, **{"va": "top", "ha": "left", "color": INK, **k})
for r, (kind, title, pairs) in enumerate(ROWS):
    y = TOP + r * (S + HEAD)
    put(0.3, y + 1.2, title, fontweight="bold", fontsize=8)
    for c, pr in enumerate(pairs):
        te, tr = map(item, pr.split())
        cos = float(E[pos[te]] @ E[pos[tr]])
        a, b = m.loc[te], m.loc[tr]
        assert a.split == "test" and b.split == "train" and a.group == b.group, pr
        if kind == "near":
            assert cos >= CUT and a.sha256 != b.sha256
        elif kind == "mirror":
            assert a.phf == b.ph and a.ph != b.ph
        elif kind == "patient":
            assert pat[te] == pat[tr] and cos < 0.9
        else:
            assert cos >= CUT and (a.label, b.label) == ("glioma", "meningioma")
        x = c * (2 * S + GAP + PAIR)
        if r == 0:
            put(x + S + GAP / 2, 0.4, ["Axial", "Coronal", "Sagittal"][c] + (" (rows a to c)"), ha="center", fontsize=8, fontweight="bold")
            for k, t in enumerate(("test image", "training image")):
                put(x + k * (S + GAP) + S / 2, 5.0, t, ha="center", fontsize=7, color=INK2)
        for k, i in enumerate((te, tr)):
            ax = fig.add_axes(((x + k * (S + GAP)) / W, 1 - (y + HEAD - 3 + S) / H, S / W, S / H))
            ax.set_facecolor("black")
            ax.imshow(picture(i), cmap="gray", vmin=0, vmax=255, aspect="equal", interpolation="lanczos")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if kind == "label":
                put(x + k * (S + GAP) + S / 2, y + HEAD - 2.4 + S, f"filed as {m.label[i]}", ha="center", fontsize=6.8)
        print(kind, pr, f"cosine {cos:.2f}", "patient", pat.get(te, "-"), pat.get(tr, "-"), a.label, b.label, m.width[te], m.width[tr])
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"fig4_linked_pairs.{e}")
print("wrote fig4_linked_pairs", round(W), "x", round(H), "mm")

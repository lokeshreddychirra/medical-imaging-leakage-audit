"""Contact sheets of matched image pairs for visual checks (local only, not released).

Each sheet shows up to 12 pairs side by side (left = A, right = B) with a short
caption. Pairs are sampled with a fixed seed. Output: data/processed/_qc/<name>.png
Run: python -I -X utf8 code/qc_sheets.py
"""
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "_qc"
OUT.mkdir(exist_ok=True)
SEED = 20261221
T = 160  # thumb size


def man(ds):
    return pd.read_csv(PROC / ds / "manifest.csv", dtype=str, keep_default_na=False)


def thumb(ds, item):
    p = PROC / ds / "img" / f"{item}.jpg"
    im = Image.open(p).convert("L")
    im.thumbnail((T, T))
    c = Image.new("L", (T, T), 0)
    c.paste(im, ((T - im.width) // 2, (T - im.height) // 2))
    return c


def sheet(name, pairs, title):
    """pairs: list of (dsA, itemA, capA, dsB, itemB, capB)."""
    pairs = pairs[:12]
    cols, rows = 3, (len(pairs) + 2) // 3
    W, H = cols * (2 * T + 20), rows * (T + 30) + 24
    s = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(s)
    d.text((6, 4), title, fill=0)
    for k, (da, ia, ca, db, ib, cb) in enumerate(pairs):
        x, y = (k % 3) * (2 * T + 20), 24 + (k // 3) * (T + 30)
        s.paste(thumb(da, ia), (x, y))
        s.paste(thumb(db, ib), (x + T + 4, y))
        d.text((x, y + T + 2), ca[:26], fill=0)
        d.text((x + T + 4, y + T + 2), cb[:26], fill=0)
    s.save(OUT / f"{name}.png")
    return len(pairs)


def twin_pairs(m, a_mask, b_mask, n, rng, key="phash", exact_ok=False):
    a, b = m[a_mask], m[b_mask]
    bmap = b.groupby(key).item_id.first()
    bl = b.groupby(key).label.first()
    hit = a[a[key].isin(bmap.index)]
    if not exact_ok:
        bsha = b.groupby(key).sha256.first()
        hit = hit[hit.sha256.values != bsha.reindex(hit[key]).values]
    rows = hit.sample(min(n, len(hit)), random_state=rng.randint(0, 10**6)) if len(hit) else hit
    return [(r.item_id, r.label, bmap[r[key]], bl[r[key]]) for r in rows.itertuples() if True], len(hit)


def main():
    rng = random.Random(SEED)
    log = []

    # 1 Kermany (train) vs COVID radiography
    K, C = man("kermany_pneumonia"), man("covid_radiography")
    km = K.groupby("phash").first()
    hit = C[C.phash.isin(km.index)].sample(12, random_state=1)
    pairs = [("kermany_pneumonia", km.loc[r.phash, "item_id"], "K " + km.loc[r.phash, "label"],
              "covid_radiography", r.item_id, "C " + r.label) for r in hit.itertuples()]
    log.append(("kermany_vs_covid", sheet("kermany_vs_covid", pairs, "Kermany (left) vs COVID-19 Radiography DB (right), phash equal")))

    # 2 Nickparvar test vs train, phash twins that are not byte-identical
    N = man("brain_nickparvar_kaggle")
    tr = N[N.split == "train"].groupby("phash").first()
    te = N[(N.split == "test") & N.phash.isin(tr.index)]
    te = te[te.sha256.values != tr.reindex(te.phash).sha256.values]
    s = te.sample(min(12, len(te)), random_state=2)
    pairs = [("brain_nickparvar_kaggle", r.item_id, "test " + r.label,
              "brain_nickparvar_kaggle", tr.loc[r.phash, "item_id"], "train " + tr.loc[r.phash, "label"]) for r in s.itertuples()]
    log.append(("nickparvar_test_train", sheet("nickparvar_test_train", pairs, f"Nickparvar test (left) vs train (right), phash equal, not byte-identical (n={len(te)})")))

    # 3 Alzheimer test vs train phash twins
    A = man("alzheimer_kaggle_hf")
    tr = A[A.split == "train"].groupby("phash").first()
    te = A[(A.split == "test") & A.phash.isin(tr.index)]
    s = te.sample(min(12, len(te)), random_state=3)
    pairs = [("alzheimer_kaggle_hf", r.item_id, "test " + r.label,
              "alzheimer_kaggle_hf", tr.loc[r.phash, "item_id"], "train " + tr.loc[r.phash, "label"]) for r in s.itertuples()]
    log.append(("alzheimer_test_train", sheet("alzheimer_test_train", pairs, f"Alzheimer test (left) vs train (right), phash equal (n={len(te)})")))

    # 4 Kermany PNEUMONIA: same parsed person number in test and train
    P = K[K.label.str.startswith("PNEUMONIA")]
    P = P.assign(pid=P.group_id.str.split(":").str[-1])
    trp = P[P.split == "train"].groupby("pid").first()
    tep = P[(P.split == "test") & P.pid.isin(trp.index)].groupby("pid").first().reset_index()
    s = tep.sample(min(12, len(tep)), random_state=4)
    pairs = [("kermany_pneumonia", r.item_id, "test " + r.pid,
              "kermany_pneumonia", trp.loc[r.pid, "item_id"], "train " + r.pid) for r in s.itertuples()]
    log.append(("kermany_person_test_train", sheet("kermany_person_test_train", pairs, "Kermany PNEUMONIA: same 'personN' in test (left) and train (right)")))

    # 5 Cheng vs Nickparvar
    Ch = man("brain_figshare_cheng").groupby("phash").first()
    hit = N[N.phash.isin(Ch.index)].sample(12, random_state=5)
    pairs = [("brain_figshare_cheng", Ch.loc[r.phash, "item_id"], "Cheng " + Ch.loc[r.phash, "label"] + " " + Ch.loc[r.phash, "group_id"],
              "brain_nickparvar_kaggle", r.item_id, "Nick " + r.split + " " + r.label) for r in hit.itertuples()]
    log.append(("cheng_vs_nickparvar", sheet("cheng_vs_nickparvar", pairs, "figshare Cheng (left) vs Nickparvar (right), phash equal")))

    for name, n in log:
        print(f"{name}: {n} pairs -> data/processed/_qc/{name}.png")


if __name__ == "__main__":
    main()

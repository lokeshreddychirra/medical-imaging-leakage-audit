"""End-to-end fine-tuning check on the two brain tumour sets (does the split gap hold for a trained network?).

All weights of DINOv2 ViT-S/14 (public weights via timm, already on disk; downloads are switched off) are trained
on the same splits as code/retest.py: random and clean for a given seed, and the official split. The recipe is
fixed in docs/finetune_plan.md before any test score is seen: no tuning, no early stopping, the last epoch is scored.
State is saved after every epoch, so an interrupted run resumes where it stopped.

Output: results/finetune/<run>.json (metrics), <run>_preds.csv (per-image predictions), log.txt
Run:  python -I -X utf8 code/finetune.py --time [--size 168 --threads 10]
      python -I -X utf8 code/finetune.py random_s0 clean_s0 official
      python -I -X utf8 code/finetune.py figshare_random_s0 figshare_clean_s0 clean_s0_f1 clean_s0_f2 clean_s0_f3 clean_s0_f4
Run names: [figshare_]random_s<seed>, [figshare_]clean_s<seed>[_f<fold>], official.
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KAGGLE, FIGSHARE = "brain_nickparvar_kaggle", "brain_figshare_cheng"
OUT = ROOT / "results" / "finetune"
CKPT = ROOT / "data" / "finetune_ckpt"
MODEL = "vit_small_patch14_dinov2.lvd142m"
BATCH, LR_BACKBONE, LR_HEAD, WD, WARMUP = 16, 5e-5, 1e-3, 0.05, 0.1
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_spec = importlib.util.spec_from_file_location("retest", ROOT / "code" / "retest.py")
retest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(retest)  # split objects, bootstrap and AUROC are the ones used in the paper


def parse(run):
    """'clean_s0_f2' -> ('clean', 0, 2); 'official' -> ('official', 0, 0)"""
    if run == "official":
        return "official", 0, 0
    kind, rest = run.split("_s")
    seed, _, fold = rest.partition("_f")
    return kind, int(seed), int(fold or 0)


def data(run):
    """Dataset, run name without the dataset prefix, manifest, labels, groups, image paths."""
    ds = FIGSHARE if run.startswith("figshare_") else KAGGLE
    proc = ROOT / "data" / "processed" / ds
    m = pd.read_csv(proc / "manifest.csv", dtype=str, keep_default_na=False)
    g = pd.read_csv(proc / "groups.csv", dtype={"item_id": str})
    assert (g.item_id.values == m.item_id.values).all()
    return ds, run.removeprefix("figshare_"), m, retest.label_of(ds, m), g.group_clean.values, [proc / "img" / (i + ".jpg") for i in m.item_id]


def splits(run, m, y, groups):
    """Train and test indices, exactly as in retest.run()."""
    if run == "official":
        return np.nonzero((m.split == "train").values)[0], np.nonzero((m.split == "test").values)[0]
    kind, seed, fold = parse(run)
    pool = np.arange(len(m))
    if kind == "random":
        s = retest.StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        return next(s.split(pool, y))
    s = retest.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(s.split(pool, y, groups))[fold]


def load(paths, size, rng=None):
    """Batch of images; with rng: random resized crop (80-100% of the area) and left-right flip."""
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        if rng is None:
            box = None
        else:
            s = np.sqrt(rng.uniform(0.8, 1.0))
            cw, ch = w * s, h * s
            x0, y0 = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
            box = (x0, y0, x0 + cw, y0 + ch)
        im = im.resize((size, size), Image.BICUBIC, box=box)
        a = np.asarray(im)
        if rng is not None and rng.random() < 0.5:
            a = a[:, ::-1]
        out.append(torch.from_numpy(a.copy()))
    x = torch.stack(out).permute(0, 3, 1, 2).float().div_(255)
    return (x - MEAN) / STD


def build(n_cls, size):
    torch.manual_seed(0)
    model = timm.create_model(MODEL, pretrained=True, num_classes=n_cls, img_size=size)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": LR_BACKBONE, "base": LR_BACKBONE},
                             {"params": head, "lr": LR_HEAD, "base": LR_HEAD}], weight_decay=WD)
    return model, opt


def set_lr(opt, step, total):
    w = max(1, int(WARMUP * total))
    f = (step + 1) / w if step < w else 0.5 * (1 + np.cos(np.pi * (step - w) / max(1, total - w)))
    for g in opt.param_groups:
        g["lr"] = float(g["base"] * f)


def step_once(model, opt, x, t):
    loss = F.cross_entropy(model(x), t)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def scores(y, pred, proba, classes, groups, seed):
    ok = (pred == y).astype(float)
    ci_a, ci_b = retest.boot_ci(ok, y, pred, groups, np.random.default_rng(seed))
    return {"n": int(len(y)), "acc": ok.mean(), "acc_lo": ci_a[0], "acc_hi": ci_a[1],
            "bacc": retest.balanced_accuracy_score(y, pred), "bacc_lo": ci_b[0], "bacc_hi": ci_b[1],
            "auroc": retest.auroc(y, proba, classes)}


def run_one(run, a):
    ds, short, m, y, groups, paths = data(run)
    kind, seed, fold = parse(short)
    done = OUT / f"{run}.json"
    if done.exists():
        log(f"{run}: already done, skipped")
        return
    tr, te = splits(short, m, y, groups)
    classes = np.unique(y)
    t = torch.from_numpy(np.searchsorted(classes, y)).long()
    ref = pd.read_csv(ROOT / "results" / "retest" / f"{ds}.csv")
    ref = ref[(ref.protocol == kind) & (ref.model == "linear") & (ref.seed == seed)].iloc[0]
    if fold == 0:  # same split as the paper's retest
        assert (len(tr), len(te)) == (ref.n_train, ref.n_test)
    assert abs(np.isin(groups[te], groups[tr]).mean() - ref.leak_share) < 1e-9
    if a.smoke:
        r = np.random.default_rng(1)
        tr, te = r.permutation(tr)[:a.smoke], r.permutation(te)[:a.smoke]
    model, opt = build(len(classes), a.size)
    spe = int(np.ceil(len(tr) / BATCH))
    total, start, hist = spe * a.epochs, 0, []
    ck = CKPT / f"{run}.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=True)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        start, hist = s["epoch"], s["hist"]
        log(f"{run}: resumed after epoch {start}")
    log(f"{run}: train {len(tr)}, test {len(te)}, {a.epochs} epochs, {a.size} px, {a.threads} threads")
    for ep in range(start, a.epochs):
        t0, tot, hit = time.time(), 0.0, 0
        rng = np.random.default_rng([seed, ep])
        order = rng.permutation(tr)
        model.train()
        for i in range(spe):
            idx = order[i * BATCH:(i + 1) * BATCH]
            set_lr(opt, ep * spe + i, total)
            loss = step_once(model, opt, load([paths[j] for j in idx], a.size, rng), t[idx])
            tot += loss * len(idx)
            if (i + 1) % 100 == 0:
                log(f"{run}: epoch {ep + 1} step {i + 1}/{spe}, {(i + 1) * BATCH / (time.time() - t0):.1f} img/s")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(tr), "minutes": (time.time() - t0) / 60})
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "hist": hist}, ck)
        log(f"{run}: epoch {ep + 1} done, train loss {tot / len(tr):.4f}, {hist[-1]['minutes']:.1f} min")
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(te), 64):
            out.append(model(load([paths[j] for j in te[i:i + 64]], a.size)).softmax(1))
    proba = torch.cat(out).double().numpy()
    proba /= proba.sum(1, keepdims=True)
    pred = classes[proba.argmax(1)]
    leaked = np.isin(groups[te], groups[tr])
    pd.DataFrame({"item_id": m.item_id.values[te], "label": y[te], "pred": pred, "leaked": leaked.astype(int),
                  "group": groups[te], **{f"p_{c}": proba[:, k].round(6) for k, c in enumerate(classes)}}
                 ).to_csv(OUT / f"{run}_preds.csv", index=False)
    # intervals as in retest.py: images resampled for the random split, groups for clean and official
    g = None if kind == "random" else groups[te]
    res = {"run": run, "dataset": ds, "model": MODEL, "size": a.size, "epochs": a.epochs, "batch": BATCH, "lr_backbone": LR_BACKBONE,
           "lr_head": LR_HEAD, "weight_decay": WD, "threads": a.threads, "torch": torch.__version__,
           "n_train": int(len(tr)), "leak_share": float(leaked.mean()), "history": hist,
           "all": scores(y[te], pred, proba, classes, g, seed)}
    for name, k in (("leaked", leaked), ("not_leaked", ~leaked)):
        if 0 < k.sum() < len(k):
            res[name] = scores(y[te][k], pred[k], proba[k], classes, groups[te][k], seed)
    done.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"{run}: finished and scored")


def rescore(run):
    """Score saved predictions again after the groups changed (random and official splits do not depend on the groups)."""
    ds, short, m, y, groups, _ = data(run)
    kind, seed, _ = parse(short)
    assert kind != "clean", "a leak-free split changes with the groups and must be trained again"
    tr, te = splits(short, m, y, groups)
    d = pd.read_csv(OUT / f"{run}_preds.csv", dtype={"item_id": str})
    assert (d.item_id.values == m.item_id.values[te]).all() and (d.label.values == y[te]).all()
    classes = np.unique(y)
    proba, pred = d[[f"p_{c}" for c in classes]].values, d.pred.values
    proba = proba / proba.sum(1, keepdims=True)
    leaked = np.isin(groups[te], groups[tr])
    d["leaked"], d["group"] = leaked.astype(int), groups[te]
    d.to_csv(OUT / f"{run}_preds.csv", index=False)
    f = OUT / f"{run}.json"
    old = json.loads(f.read_text(encoding="utf-8"))
    res = {k: v for k, v in old.items() if k not in ("leaked", "not_leaked")}
    res["leak_share"], res["all"] = float(leaked.mean()), scores(y[te], pred, proba, classes, None if kind == "random" else groups[te], seed)
    assert res["all"]["acc"] == old["all"]["acc"]
    for name, k in (("leaked", leaked), ("not_leaked", ~leaked)):
        if 0 < k.sum() < len(k):
            res[name] = scores(y[te][k], pred[k], proba[k], classes, groups[te][k], seed)
    f.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"{run}: scored again with the current groups, linked share {leaked.mean():.4f}, accuracy unchanged at {res['all']['acc']:.4f}")


def timing(a):
    """Speed only: a few steps on training images, nothing is scored or saved."""
    _, _, m, y, _, paths = data("official")
    model, opt = build(4, a.size)
    t = torch.from_numpy(np.searchsorted(np.unique(y), y)).long()
    rng = np.random.default_rng(0)
    idx = rng.permutation(np.nonzero((m.split == "train").values)[0])
    model.train()
    for i in range(a.steps + 2):
        if i == 2:
            t0 = time.time()
        j = idx[i * BATCH:(i + 1) * BATCH]
        step_once(model, opt, load([paths[k] for k in j], a.size, rng), t[j])
    print(f"size {a.size} threads {a.threads}: train {a.steps * BATCH / (time.time() - t0):.2f} img/s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--time", action="store_true")
    p.add_argument("--rescore", action="store_true", help="score saved random or official runs again after the groups changed")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--size", type=int, default=168)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--smoke", type=int, default=0, help="trial of the whole pipeline on N training and N test images")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if os.name == "nt":  # below-normal priority, so the computer stays usable
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    if a.smoke:
        OUT, CKPT = ROOT / "data" / "finetune_smoke", ROOT / "data" / "finetune_smoke"
    if a.time:
        timing(a)
    elif a.rescore:
        for r in a.runs:
            rescore(r)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        CKPT.mkdir(parents=True, exist_ok=True)
        for r in a.runs:
            run_one(r, a)

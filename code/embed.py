"""Image embeddings for near-duplicate search (DINOv2 ViT-S/14, public weights via timm).

Reads data/processed/<dataset>/manifest.csv and the 256-px copies; writes
data/processed/<dataset>/emb_dinov2s.npy (float16, L2-normalised, manifest row order).
Run with: python -I -X utf8 code/embed.py <dataset> [<dataset> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL = "vit_small_patch14_dinov2.lvd142m"
torch.set_num_threads(8)


def loader(paths, tf, bs=64):
    for i in range(0, len(paths), bs):
        yield torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])


def main(names):
    model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    cfg["input_size"] = (3, 224, 224)
    cfg["crop_pct"] = 1.0
    tf = timm.data.create_transform(**cfg)
    for name in names:
        m = pd.read_csv(PROC / name / "manifest.csv", dtype=str)
        paths = [PROC / name / "img" / (i + ".jpg") for i in m.item_id]
        out = []
        with torch.inference_mode():
            for x in loader(paths, tf):
                e = model(x)
                out.append(torch.nn.functional.normalize(e, dim=1).numpy().astype(np.float16))
        emb = np.concatenate(out)
        np.save(PROC / name / "emb_dinov2s.npy", emb)
        print(name, emb.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

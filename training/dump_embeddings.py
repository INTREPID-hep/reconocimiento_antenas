"""
Saves the 64-value vectors the DPU would give for the test images, and what the
head predicts in PyTorch. Used to check the FPGA head (convert_head_hls.py)
with REAL data, not made-up data.

    # on the PC, next to distill_embed.py / distill_student.py (venv with torch + torchvision)
    python dump_embeddings.py --ckpt embed_r50/best.pt --data images --split test --out embed_r50/emb_test.npz

The vectors come out already rounded to steps of 1/16 (what the DPU will deliver in int8).
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from distill_embed import EmbedNet
from distill_student import make_transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="embed_r50/best.pt")
    ap.add_argument("--data", default="images")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="embed_r50/emb_test.npz")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar, classes = ck["args"], ck["class_names"]
    model = EmbedNet(ar["student"], len(classes), ar["emb"], ar["hid"], pretrained=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    model.sim_quant = True                      # vector rounded to 1/16, like the DPU

    _, ev = make_transforms(a.size, "light")
    ds = ImageFolder(os.path.join(a.data, a.split), ev)
    assert ds.classes == classes, (ds.classes, classes)
    dl = DataLoader(ds, 64, shuffle=False, num_workers=a.workers)

    zs, ls, ys = [], [], []
    with torch.no_grad():
        for x, y in dl:
            z = model.embedding(x)
            zs.append(z.numpy()); ls.append(model.head(z).numpy()); ys.append(y.numpy())
    z, logits, y = np.concatenate(zs), np.concatenate(ls), np.concatenate(ys)
    np.savez(a.out, emb=z.astype(np.float32), logits=logits.astype(np.float32), y=y, classes=np.array(classes))
    print("%d images from %s -> %s" % (len(y), a.split, a.out))
    print("network accuracy (quantized vector + PyTorch head): %.2f%%" % (100 * float((logits.argmax(1) == y).mean())))


if __name__ == "__main__":
    main()

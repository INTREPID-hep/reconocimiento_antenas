"""
Network split in two to share it between the DPU and a custom FPGA:

    crop --> [ ResNet + Linear(512/2048 -> 64) + ReLU6 ]  --> 64-value vector
                              (DPU, int8)                              |
                                                                       v
                                              [ Linear(64,32) + ReLU + Linear(32,5) ]  --> class
                                                       (FPGA with hls4ml)

EVERYTHING is trained together (with distillation from a teacher, e.g. EfficientNetV2-S), simulating
during training the int8 quantization of the 64-value vector that comes out of the DPU
(steps of 1/16 in [0, 6]), so that the FPGA head is robust to that rounding.

    # on the PC (venv with torch + torchvision), next to distill_student.py
    python distill_embed.py --teacher models/train_efficientnet_v2_s_3/best.pt \\
        --init distill_r50_c/best.pt --student resnet50 --data images --out embed_r50 --epochs 12

--init starts the extractor from the already distilled ResNet50 (saves many epochs).

Output in --out:
    best.pt            full network (to evaluate / compare)
    dpu_part.pth       extractor + 64 layer -> this is what is quantized and compiled with Vitis AI
    head_float.pth     64->32->5 head in float -> this is what is converted with hls4ml
    head_weights.npz   the same weights (W1, b1, W2, b2) in case you prefer to read them by hand
    class_names.json, history.csv
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

from distill_student import build_from_ckpt, evaluate, make_transforms


def make_backbone(name, pretrained):
    try:
        m = getattr(tvm, name)(weights="DEFAULT" if pretrained else None)
    except TypeError:                              # torchvision antiguo
        m = getattr(tvm, name)(pretrained=pretrained)
    nf = m.fc.in_features
    m.fc = nn.Identity()
    return m, nf


class DPUPart(nn.Module):
    """What runs on the DPU: extractor + Linear(nf -> emb) + ReLU6 (without Dropout)."""

    def __init__(self, backbone_name, emb=64, pretrained=False):
        super().__init__()
        self.backbone, nf = make_backbone(backbone_name, pretrained)
        self.embed = nn.Linear(nf, emb)
        nn.init.constant_(self.embed.bias, 1.0)    # start in the active zone of ReLU6 (no dead units)
        self.act = nn.ReLU6()

    def forward(self, x):
        return self.act(self.embed(self.backbone(x)))


class EmbedNet(nn.Module):
    """DPUPart + simulated quantization of the vector + FPGA head."""

    def __init__(self, backbone_name, n_classes, emb=64, hid=32, drop=0.2,
                 quant_step=1.0 / 16, pretrained=False):
        super().__init__()
        self.dpu = DPUPart(backbone_name, emb, pretrained)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(emb, hid), nn.ReLU(), nn.Linear(hid, n_classes))
        self.quant_step = quant_step
        self.sim_quant = True

    def embedding(self, x):
        z = self.dpu.backbone(x)
        z = self.dpu.act(self.dpu.embed(self.drop(z)))
        if self.sim_quant and self.quant_step:     # DPU int8: rounding with step 1/16 (STE)
            z = z + (torch.round(z / self.quant_step) * self.quant_step - z).detach()
        return z

    def forward(self, x):
        return self.head(self.embedding(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", default="resnet50", choices=["resnet50", "resnet18"])
    ap.add_argument("--init", default="", help="best.pt of an already distilled ResNet (extractor warm start)")
    ap.add_argument("--data", default="images")
    ap.add_argument("--out", default="embed_run")
    ap.add_argument("--emb", type=int, default=64, help="size of the vector coming out of the DPU")
    ap.add_argument("--hid", type=int, default=32, help="hidden neurons of the head (FPGA)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4, help="extractor lr; the 64 layer and head use x5")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--aug", default="medium", choices=["light", "medium", "strong"])
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-quant-sim", action="store_true", help="do not simulate the int8 of the vector")
    ap.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights (tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="only for quick tests")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dev)

    teacher, _, classes, size = build_from_ckpt(a.teacher, dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = EmbedNet(a.student, len(classes), a.emb, a.hid,
                     quant_step=0.0 if a.no_quant_sim else 1.0 / 16,
                     pretrained=not a.no_pretrained and not a.init)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        sd = {k: v for k, v in ck["model_state_dict"].items() if not k.startswith("fc.")}
        missing, unexpected = model.dpu.backbone.load_state_dict(sd, strict=False)
        print("Extractor initialized from %s (%d missing, %d unexpected keys)" % (a.init, len(missing), len(unexpected)))
    model = model.to(dev)

    tr_t, ev_t = make_transforms(size, a.aug)
    train_ds = ImageFolder(os.path.join(a.data, "train"), tr_t)
    val_ds = ImageFolder(os.path.join(a.data, "val"), ev_t)
    test_ds = ImageFolder(os.path.join(a.data, "test"), ev_t)
    for d in (train_ds, val_ds, test_ds):
        assert d.classes == classes, "Folder classes %s != teacher %s" % (d.classes, classes)
    cnt = np.bincount(train_ds.targets, minlength=len(classes))
    sampler = WeightedRandomSampler((1.0 / cnt)[train_ds.targets], len(train_ds.targets), replacement=True)
    kw = dict(num_workers=a.workers, pin_memory=dev.type == "cuda")
    tl = DataLoader(train_ds, a.batch, sampler=sampler, drop_last=True, **kw)
    vl = DataLoader(val_ds, 64, shuffle=False, **kw)
    sl = DataLoader(test_ds, 64, shuffle=False, **kw)

    fast = [p for n, p in model.named_parameters() if not n.startswith("dpu.backbone.")]
    slow = [p for n, p in model.named_parameters() if n.startswith("dpu.backbone.")]
    opt = torch.optim.AdamW([{"params": slow, "lr": a.lr}, {"params": fast, "lr": a.lr * 5}],
                            weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 5],
                                                total_steps=a.epochs * len(tl), pct_start=0.15)
    os.makedirs(a.out, exist_ok=True)
    hist = open(os.path.join(a.out, "history.csv"), "w", newline="")
    hw = csv.writer(hist); hw.writerow(["epoch", "train_loss", "val_acc", "test_acc", "seconds"])

    print("TEACHER:  val %.2f%%   test %.2f%%" % (
        100 * evaluate(teacher, vl, dev, classes), 100 * evaluate(teacher, sl, dev, classes)))
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = F.cross_entropy(out, y, label_smoothing=a.label_smoothing)
            with torch.no_grad():
                t_out = teacher(x)
            kd = F.kl_div(F.log_softmax(out / a.kd_temp, 1), F.softmax(t_out / a.kd_temp, 1),
                          reduction="batchmean") * a.kd_temp ** 2
            loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item() * len(y); n += len(y); step += 1
            if a.max_steps and step >= a.max_steps:
                break
        va, te = evaluate(model, vl, dev, classes), evaluate(model, sl, dev, classes)
        hw.writerow([ep, round(tot / max(1, n), 4), round(va, 4), round(te, 4), round(time.time() - t0, 1)]); hist.flush()
        torch.save({"model_state_dict": model.state_dict(), "class_names": classes, "args": vars(a)},
                   os.path.join(a.out, "last.pt"))
        print("epoca %2d  loss %.4f  val %.2f%%  test %.2f%%  (%.0fs)" % (
            ep, tot / max(1, n), 100 * va, 100 * te, time.time() - t0))
        if a.max_steps and step >= a.max_steps:
            break

    # ---- final summary and export ----
    model.eval()
    model.sim_quant = True
    acc_q = evaluate(model, sl, dev, classes)
    model.sim_quant = False
    acc_f = evaluate(model, sl, dev, classes)
    model.sim_quant = not a.no_quant_sim
    zs = []
    with torch.no_grad():
        for x, _ in sl:
            zs.append(model.embedding(x.to(dev)).cpu())
    z = torch.cat(zs)
    print("\nTEST with the vector quantized to 1/16 (what the DPU will give): %.2f%%" % (100 * acc_q))
    print("TEST with the vector in float:                              %.2f%%" % (100 * acc_f))
    print("Vector of %d values: mean %.2f, max %.2f, saturated at 6: %.1f%%, at zero: %.1f%%" % (
        a.emb, z.mean(), z.max(), 100 * (z >= 5.99).float().mean(), 100 * (z <= 0).float().mean()))

    torch.save({"model_state_dict": model.state_dict(), "class_names": classes, "args": vars(a)},
               os.path.join(a.out, "best.pt"))
    torch.save({"arch": a.student, "emb": a.emb, "class_names": classes, "image_size": size,
                "state_dict": model.dpu.state_dict()}, os.path.join(a.out, "dpu_part.pth"))
    hd = {k: v.detach().cpu() for k, v in model.head.state_dict().items()}
    torch.save({"in": a.emb, "hid": a.hid, "out": len(classes), "class_names": classes,
                "emb_step": 1.0 / 16, "emb_max": 6.0, "state_dict": hd},
               os.path.join(a.out, "head_float.pth"))
    np.savez(os.path.join(a.out, "head_weights.npz"),
             W1=hd["0.weight"].numpy(), b1=hd["0.bias"].numpy(),
             W2=hd["2.weight"].numpy(), b2=hd["2.bias"].numpy())
    with open(os.path.join(a.out, "class_names.json"), "w") as f:
        json.dump(classes, f)
    print("\nSaved to %s/: best.pt, dpu_part.pth (-> Docker/Vitis AI), head_float.pth + head_weights.npz (-> hls4ml)" % a.out)


if __name__ == "__main__":
    main()
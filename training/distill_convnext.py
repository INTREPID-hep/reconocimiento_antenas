"""
Option C: distills your ConvNeXt-S (LayerNorm + GELU) into a "DPU-friendly" ConvNeXt-S (BatchNorm + ReLU),
split the same way as the ResNet50:

    crop --> [ ConvNeXt (BN/ReLU) + Linear(768 -> 64) + ReLU6 ]  --> 64-value vector
                                (DPU, int8)                                    |
                                                                               v
                                            [ Linear(64,32) + ReLU + Linear(32,5) ]  --> class
                                                    (FPGA with hls4ml, or CPU)

The student STARTS with the teacher weights (convnext_init.py), so it is not trained from scratch.
During training the int8 of the vector is simulated (steps of 1/16 in [0, 6]).

    # on the cluster/PC (venv with torch + torchvision), in the folder of distill_student.py and distill_embed.py
    python distill_convnext.py --teacher models/train_convnext_small_3/best.pt --data images --out embed_cnx --epochs 15

Output in --out (same format as distill_embed.py, ready for quantize_embed.py and hls4ml):
    best.pt, dpu_part.pth (-> Docker/Vitis AI; saved in the old format, read by torch 1.10),
    head_float.pth + head_weights.npz (-> hls4ml / CPU), class_names.json, history.csv
The epoch with the best VAL accuracy is exported (not the last one).

Bigger head to use more FPGA:  --emb 256 --hid 128   (the head must be converted again with hls4ml).
"""
import argparse
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.datasets import ImageFolder

from convnext_dpu import ConvNeXtDPU, VARIANTS, arch_name, count_params
from convnext_init import feature_similarity, init_embed, init_from_teacher
from distill_embed import EmbedNet
from distill_student import build_from_ckpt, evaluate, make_transforms


class EmbedNetCNX(EmbedNet):
    """EmbedNet (simulated quantization + head) but with the ConvNeXt-DPU as the extractor."""

    def __init__(self, variant, n_classes, emb=64, hid=32, drop=0.2, quant_step=1.0 / 16, act="relu"):
        nn.Module.__init__(self)
        depths, dims = VARIANTS[variant]
        self.dpu = ConvNeXtDPU(depths, dims, emb=emb, act=act)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(emb, hid), nn.ReLU(), nn.Linear(hid, n_classes))
        self.quant_step = quant_step
        self.sim_quant = True


class Tap:
    """Saves the output of several modules on each pass (to compare teacher/student stages)."""

    def __init__(self, modules):
        self.out = [None] * len(modules)
        for i, m in enumerate(modules):
            m.register_forward_hook(self._make(i))

    def _make(self, i):
        def hook(module, inp, out):
            self.out[i] = out
        return hook


def rel_mse(s, t):
    """Mean squared error relative to the teacher variance (independent of the scale)."""
    t = t.float()
    return ((s.float() - t) ** 2).mean() / (t.var() + 1e-6)


def save_legacy(obj, path):
    """Old torch.save format: it can be read by torch 1.10 in the Vitis AI Docker."""
    torch.save(obj, path, _use_new_zipfile_serialization=False)


def export_best(model, out, variant, size, classes, a):
    """Writes everything that is used afterwards. Called every time val improves: if the job is cut, nothing is lost."""
    def atomic_save(obj, path, legacy=False):
        tmp = path + ".tmp"
        if legacy:
            save_legacy(obj, tmp)
        else:
            torch.save(obj, tmp)
        os.replace(tmp, path)

    atomic_save({"model_state_dict": model.state_dict(), "class_names": classes, "args": vars(a)},
                os.path.join(out, "best.pt"))
    dpu_sd = {k: v.detach().cpu() for k, v in model.dpu.state_dict().items()}
    atomic_save({"arch": arch_name(variant), "emb": a.emb, "class_names": classes, "image_size": size,
                 "state_dict": dpu_sd}, os.path.join(out, "dpu_part.pth"), legacy=True)
    hd = {k: v.detach().cpu() for k, v in model.head.state_dict().items()}
    atomic_save({"in": a.emb, "hid": a.hid, "out": len(classes), "class_names": classes,
                 "emb_step": 1.0 / 16, "emb_max": 6.0, "state_dict": hd}, os.path.join(out, "head_float.pth"), legacy=True)
    np.savez(os.path.join(out, "head_weights.npz"),
             W1=hd["0.weight"].numpy(), b1=hd["0.bias"].numpy(),
             W2=hd["2.weight"].numpy(), b2=hd["2.bias"].numpy())
    with open(os.path.join(out, "class_names.json"), "w") as f:
        json.dump(classes, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="best.pt of the torchvision ConvNeXt (tiny/small/base)")
    ap.add_argument("--student", default="auto", choices=["auto", "tiny", "small", "base"])
    ap.add_argument("--data", default="images")
    ap.add_argument("--out", default="embed_cnx")
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hid", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4, help="extractor lr; the emb layer and head use x5")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--aug", default="medium", choices=["light", "medium", "strong"])
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--feat-weight", type=float, default=1.0,
                    help="weight of the per-stage feature loss (0 = logits only)")
    ap.add_argument("--no-quant-sim", action="store_true")
    ap.add_argument("--no-warm-start", action="store_true", help="do NOT copy teacher weights (from scratch)")
    ap.add_argument("--init-batches", type=int, default=4, help="batches used to calibrate the normalizations")
    ap.add_argument("--init-bs", type=int, default=32)
    ap.add_argument("--act", default="relu", choices=["relu", "gelu"], help="gelu only to check the warm start")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="only for quick tests")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt (same arguments)")
    ap.add_argument("--test-every", type=int, default=5, help="evaluate TEST every N epochs (and on the last one); val always")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dev)

    teacher, ck, classes, size = build_from_ckpt(a.teacher, dev)
    tname = ck["model_name"]
    assert tname.startswith("convnext_"), "the teacher must be a torchvision ConvNeXt (it is %s)" % tname
    variant = tname.split("_")[1] if a.student == "auto" else a.student
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = EmbedNetCNX(variant, len(classes), a.emb, a.hid, quant_step=0.0 if a.no_quant_sim else 1.0 / 16,
                        act=a.act).to(dev)
    print("Student ConvNeXt-%s (BN/%s): %.2f M parameters in the extractor" % (
        variant, a.act.upper(), count_params(model.dpu) / 1e6))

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

    os.makedirs(a.out, exist_ok=True)
    last_path = os.path.join(a.out, "last.pt")
    resuming = a.resume and os.path.isfile(last_path)

    # comparison points: output of each teacher stage (features[1,3,5,7]) and of the student
    t_taps = Tap([teacher.features[i] for i in (1, 3, 5, 7)])
    bb = model.dpu.backbone
    s_taps = Tap([bb.stages[i] for i in bb.stage_ends])

    def stage_cos(x):
        with torch.no_grad():
            teacher.eval(); model.eval()
            teacher(x); bb.features(x)
            return [float(F.cosine_similarity(t.flatten(1).float(), s.flatten(1).float(), dim=1).mean())
                    for t, s in zip(t_taps.out, s_taps.out)]

    # ---- start from the teacher ----
    if not a.no_warm_start and not resuming:
        eval_train = ImageFolder(os.path.join(a.data, "train"), ev_t)          # without augmentation
        idx = list(range(len(eval_train)))
        random.Random(a.seed).shuffle(idx)
        n_cal = min(len(idx), a.init_batches * a.init_bs)
        cal_loader = DataLoader(Subset(eval_train, idx[:n_cal]), a.init_bs, shuffle=False, num_workers=0)
        cal = [x.to(dev) for x, _ in cal_loader]
        print("Warm start from the teacher with %d calibration images..." % n_cal)
        t0 = time.time()
        init_from_teacher(model.dpu.backbone, teacher.features, cal)
        init_embed(model.dpu, cal)
        sim = feature_similarity(teacher.features, model.dpu.backbone, cal[0])
        print("  done in %.0fs. Similarity (cosine) of the final teacher/student maps: %.3f" % (time.time() - t0, sim))
        print("  similarity per stage (1..4): %s" % " ".join("%.3f" % c for c in stage_cos(cal[0])))
        model.sim_quant = False
        print("  freshly initialized student (random head only): val %.2f%%" % (100 * evaluate(model, vl, dev, classes)))
        model.sim_quant = not a.no_quant_sim

    fast = [p for n, p in model.named_parameters() if not n.startswith("dpu.backbone.")]
    slow = [p for n, p in model.named_parameters() if n.startswith("dpu.backbone.")]
    opt = torch.optim.AdamW([{"params": slow, "lr": a.lr}, {"params": fast, "lr": a.lr * 5}], weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 5],
                                                total_steps=a.epochs * len(tl), pct_start=0.15)
    use_amp = dev.type == "cuda" and not a.no_amp
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    start_ep, best_va, step = 1, -1.0, 0
    if resuming:
        r = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(r["model_state_dict"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        scaler.load_state_dict(r["scaler"])
        start_ep, best_va, step = r["epoch"] + 1, r["best_va"], r["step"]
        print("Resuming from epoch %d (best val so far: %.2f%%)" % (start_ep, 100 * best_va))
    hist = open(os.path.join(a.out, "history.csv"), "a" if resuming else "w", newline="")
    hw = csv.writer(hist)
    if not resuming:
        hw.writerow(["epoch", "train_loss", "val_acc", "test_acc", "seconds"])
        print("TEACHER:  val %.2f%%   test %.2f%%" % (
            100 * evaluate(teacher, vl, dev, classes), 100 * evaluate(teacher, sl, dev, classes)))

    for ep in range(start_ep, a.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x)
                with torch.no_grad():
                    t_out = teacher(x)
            out, t_out = out.float(), t_out.float()
            loss = F.cross_entropy(out, y, label_smoothing=a.label_smoothing)
            kd = F.kl_div(F.log_softmax(out / a.kd_temp, 1), F.softmax(t_out / a.kd_temp, 1),
                          reduction="batchmean") * a.kd_temp ** 2
            loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd
            if a.feat_weight > 0:
                feat = sum(rel_mse(s_, t_) for s_, t_ in zip(s_taps.out, t_taps.out)) / len(s_taps.out)
                loss = loss + a.feat_weight * feat
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y); step += 1
            if a.max_steps and step >= a.max_steps:
                break
        va = evaluate(model, vl, dev, classes)
        te = evaluate(model, sl, dev, classes) if (ep % a.test_every == 0 or ep == a.epochs) else None
        secs = time.time() - t0
        hw.writerow([ep, round(tot / max(1, n), 4), round(va, 4), "" if te is None else round(te, 4), round(secs, 1)])
        hist.flush()
        mark = ""
        if va > best_va:
            best_va, mark = va, "  *best on val: exported*"
            export_best(model, a.out, variant, size, classes, a)
        tmp = last_path + ".tmp"
        torch.save({"model_state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best_va": best_va, "step": step,
                    "class_names": classes, "args": vars(a)}, tmp)
        os.replace(tmp, last_path)
        print("epoca %2d  loss %.4f  val %.2f%%  test %s  (%.0fs)%s" % (
            ep, tot / max(1, n), 100 * va, "  -  " if te is None else "%.2f%%" % (100 * te), secs, mark), flush=True)
        if a.max_steps and step >= a.max_steps:
            break

    # ---- final summary and export (epoch with the best val) ----
    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev, weights_only=False)["model_state_dict"])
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
    print("\n[best epoch by val: %.2f%%]" % (100 * best_va))
    xb, _ = next(iter(vl))
    print("Similarity per stage (1..4) teacher/student at the end: %s" % " ".join("%.3f" % c for c in stage_cos(xb.to(dev))))
    print("TEST with the vector quantized to 1/16 (what the DPU will give): %.2f%%" % (100 * acc_q))
    print("TEST with the vector in float:                              %.2f%%" % (100 * acc_f))
    print("Vector of %d values: mean %.2f, max %.2f, saturated at 6: %.1f%%, at zero: %.1f%%" % (
        a.emb, z.mean(), z.max(), 100 * (z >= 5.99).float().mean(), 100 * (z <= 0).float().mean()))

    print("\nSaved to %s/: best.pt, dpu_part.pth (-> Docker/Vitis AI), head_float.pth + head_weights.npz" % a.out)


if __name__ == "__main__":
    main()

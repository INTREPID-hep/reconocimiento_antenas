"""
DISTILLATION: trains a student that the DPU DOES support (ResNet50 / ResNet18) so that
it imitates a better teacher (EfficientNetV2-S 0.80 / ConvNeXt-S 0.86 on val), which do not
fit on the DPU. The student is then quantized and compiled like the MobileNet.

    pip install torch torchvision pillow
    python distill_student.py --teacher models/train_efficientnet_v2_s_3/best.pt \
        --student resnet50 --data images --out distill_r50 --epochs 25
    # (on Colab with a GPU it takes a few minutes; on CPU it is very slow)

--student mobilenet_v3_large --ckpt <best.pt> also works, which reuses the
already trained MobileNet as the starting point.

(Based on finetune_mobilenet.py; what follows is its original documentation.)

Fine-tunes the MobileNetV3-large (best.pt) ONLY with the photos in images/, with
strong color/background augmentation and, optionally, distilling a better teacher
(ConvNeXt-Small, 86 % on val). Meant so that the model stops relying on
the color of the clothes/background and focuses on the antenna.

It is NOT run in the Vitis AI Docker (its torch is old): use it on the PC
(preferably with a GPU) or on Colab, and then pass the resulting best.pt through
quantize_mobilenet.py + compile.sh as usual.

    pip install torch torchvision pillow
    python finetune_mobilenet.py --ckpt models/train_mobilenet_v3_large_1/best.pt \
        --data images --out ft_run1                       # without teacher
    python finetune_mobilenet.py --ckpt models/train_mobilenet_v3_large_1/best.pt \
        --data images --out ft_run2 \
        --teacher models/train_convnext_small_3/best.pt   # with distillation (recommended, needs a GPU)

images/ must have train/, val/ and test/ with subfolders A..E. The model is
chosen by val and test is used ONLY at the end (it is the honest figure). With
--train-on-val it also trains on val (then it is chosen by the last
epoch and test remains the only clean measurement).

Output in --out: best.pt (same format as the original, ready to quantize),
class_names.json, history.csv.
"""
import argparse
import collections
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
import torchvision.transforms as T
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_from_ckpt(path, device):
    """Rebuilds a torchvision model from a native best.pt (same as
    services/classifier.py in the app)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    name = ck["model_name"]
    args = ck.get("args", {})
    if not isinstance(args, dict):
        args = vars(args)
    head = args.get("head", "linear")
    drop = float(args.get("dropout", 0.0))
    classes = ck["class_names"]
    m = getattr(tvm, name)(weights=None)
    if name.startswith("resnet"):
        nf = m.fc.in_features
        m.fc = (nn.Sequential(nn.Linear(nf, 256), nn.BatchNorm1d(256), nn.ReLU(),
                              nn.Dropout(drop), nn.Linear(256, len(classes)))
                if head == "mlp" else nn.Sequential(nn.Dropout(drop), nn.Linear(nf, len(classes))))
    else:
        nf = m.classifier[-1].in_features
        if head == "mlp":
            m.classifier[-1] = nn.Sequential(nn.Linear(nf, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                             nn.Dropout(drop), nn.Linear(256, len(classes)))
        else:
            mods = list(m.classifier.children())
            mods[-1] = nn.Linear(nf, len(classes))
            keys = ck["model_state_dict"].keys()
            # EfficientNet/ConvNeXt checkpoints do not carry an extra Dropout before
            # the last layer; MobileNet ones (linear head) do. It is decided from the keys.
            if ("classifier.%d.weight" % (len(mods) - 1)) not in keys:
                mods.insert(len(mods) - 1, nn.Dropout(drop))
            m.classifier = nn.Sequential(*mods)
    m.load_state_dict(ck["model_state_dict"])
    return m.to(device), ck, classes, int(args.get("image_size", 224))


def make_transforms(size, strength):
    s = {"light": 0.5, "medium": 1.0, "strong": 1.6}[strength]
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(max(0.2, 0.75 - 0.25 * s), 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(15)], p=0.5),
        T.RandomApply([T.ColorJitter(0.4 * s, 0.4 * s, 0.5 * s, min(0.25, 0.1 * s))], p=0.9),
        T.RandomGrayscale(p=min(0.5, 0.2 * s)),      # breaks the dependence on the color of the sweatshirt
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.25),
        T.RandomAutocontrast(p=0.2),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25 * min(s, 1.5), scale=(0.02, 0.15), value="random"),
    ])
    # same as preprocess() in the app: short side to 255 and center crop
    ev = T.Compose([T.Resize(255), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, ev


def session_of(path):
    p = os.path.splitext(os.path.basename(path))[0].split("__")
    return p[1] if len(p) >= 3 else "?"


@torch.no_grad()
def evaluate(model, loader, device, classes, paths=None):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    acc = float((p == y).mean())
    if paths is None:
        return acc
    conf = np.zeros((len(classes),) * 2, dtype=int)
    for a, b in zip(y, p):
        conf[a, b] += 1
    print("\nTEST  acc = %.2f%%   (matriz: filas real, columnas predicha)" % (100 * acc))
    print("        " + "".join("%6s" % c for c in classes) + "  accuracy")
    for i, c in enumerate(classes):
        print("  %-5s " % c + "".join("%6d" % v for v in conf[i]) + "  %5.1f%%" % (100 * conf[i, i] / max(1, conf[i].sum())))
    ses = collections.defaultdict(lambda: [0, 0])
    for path, a, b in zip(paths, y, p):
        k = (classes[a], session_of(path))
        ses[k][1] += 1
        ses[k][0] += int(a == b)
    print("\nPer session:")
    for (c, s), (o, n) in sorted(ses.items()):
        print("  %-3s %-28s %4d  %5.1f%%" % (c, s[:28], n, 100.0 * o / n))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="only with --student mobilenet_v3_large: starting point")
    ap.add_argument("--student", default="resnet50", choices=["resnet50", "resnet18", "mobilenet_v3_large"])
    ap.add_argument("--resume", default="", help="last.pt from a previous run: continues from those weights "
                    "(use few epochs and a low --lr, e.g. --epochs 7 --lr 5e-5)")
    ap.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights (tests)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--data", default="images")
    ap.add_argument("--out", default="distill_run")
    ap.add_argument("--teacher", required=True, help="teacher best.pt (EfficientNetV2-S or ConvNeXt-S)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="body lr; the head uses x5")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--aug", default="medium", choices=["light", "medium", "strong"])
    ap.add_argument("--kd-alpha", type=float, default=0.8, help="weight of the distillation loss")
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--train-on-val", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", default="last", choices=["last", "val"],
                    help="which epoch to save as best.pt: the last one (default) or the best val one. "
                         "NOTE: the original model already knows the val sessions, so 'val' usually "
                         "picks epoch 1, the most similar to the original")
    ap.add_argument("--save-every", type=int, default=5, help="saves ep<N>.pt every N epochs (0 = no)")
    ap.add_argument("--max-steps", type=int, default=0, help="only for quick tests")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dev)
    if dev.type == "cpu":
        print("WARNING: without a GPU this is slow (use Colab or reduce --epochs).")

    teacher, _, classes, size = build_from_ckpt(a.teacher, dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print("Teacher loaded:", a.teacher)
    if a.student == "mobilenet_v3_large" and a.ckpt:
        model, ck, s_classes, _ = build_from_ckpt(a.ckpt, dev)
        assert s_classes == classes
    else:
        model = getattr(tvm, a.student)(weights=None if a.no_pretrained else "DEFAULT")
        if a.student.startswith("resnet"):
            model.fc = nn.Sequential(nn.Dropout(a.dropout), nn.Linear(model.fc.in_features, len(classes)))
        else:
            nf = model.classifier[-1].in_features
            mods = list(model.classifier.children())
            mods[-1] = nn.Linear(nf, len(classes))
            mods.insert(len(mods) - 1, nn.Dropout(a.dropout))
            model.classifier = nn.Sequential(*mods)
        model = model.to(dev)
        ck = {"model_name": a.student, "epoch": 0,
              "args": {"model": a.student, "head": "linear", "dropout": a.dropout, "image_size": size}}

    tr_t, ev_t = make_transforms(size, a.aug)
    train_ds = ImageFolder(os.path.join(a.data, "train"), tr_t)
    val_ds = ImageFolder(os.path.join(a.data, "val"), ev_t)
    test_ds = ImageFolder(os.path.join(a.data, "test"), ev_t)
    for d in (train_ds, val_ds, test_ds):
        assert d.classes == classes, "Folder classes %s != checkpoint %s" % (d.classes, classes)
    if a.train_on_val:
        train_ds = ConcatDataset([train_ds, ImageFolder(os.path.join(a.data, "val"), tr_t)])
        targets = [t for d in train_ds.datasets for t in d.targets]
    else:
        targets = train_ds.targets
    cnt = np.bincount(targets, minlength=len(classes))
    print("Training images per class:", dict(zip(classes, cnt.tolist())))
    w = (1.0 / cnt)[targets]                       # class-balanced sampling
    sampler = WeightedRandomSampler(w, num_samples=len(targets), replacement=True)
    kw = dict(num_workers=a.workers, pin_memory=dev.type == "cuda")
    tl = DataLoader(train_ds, a.batch, sampler=sampler, drop_last=True, **kw)
    vl = DataLoader(val_ds, 64, shuffle=False, **kw)
    sl = DataLoader(test_ds, 64, shuffle=False, **kw)

    head = model.fc if hasattr(model, "fc") else model.classifier[-1]
    head_ids = {id(p) for p in head.parameters()}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr},
                             {"params": list(head.parameters()), "lr": a.lr * 5}], weight_decay=a.wd)
    steps_total = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 5], total_steps=steps_total,
                                                pct_start=0.1, anneal_strategy="cos")
    os.makedirs(a.out, exist_ok=True)
    hist = open(os.path.join(a.out, "history.csv"), "w", newline="")
    hw = csv.writer(hist); hw.writerow(["epoch", "train_loss", "val_acc", "seconds"])

    if a.resume:
        rk = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rk["model_state_dict"])
        print("Student resumed from", a.resume)
    print("TEACHER:  val %.2f%%   test %.2f%%" % (
        100 * evaluate(teacher, vl, dev, classes), 100 * evaluate(teacher, sl, dev, classes)))
    print("STUDENT initial:  val %.2f%%   test %.2f%%" % (
        100 * evaluate(model, vl, dev, classes), 100 * evaluate(model, sl, dev, classes)))
    best, best_state, step = -1.0, None, 0

    def pack(state):
        c = dict(ck)                                 # keeps the format of the original
        c["model_state_dict"] = state
        c["class_names"] = classes
        c.pop("optimizer_state_dict", None)
        c["args"] = dict(ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"]))
        c["args"].update({"student": a.student, "ft_aug": a.aug,
                          "ft_teacher": os.path.basename(os.path.dirname(a.teacher)) or a.teacher})
        return c

    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; n = 0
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
        va = evaluate(model, vl, dev, classes)
        te = evaluate(model, sl, dev, classes)       # only to SEE the evolution; not used to choose
        hw.writerow([ep, round(tot / max(1, n), 4), round(va, 4), round(time.time() - t0, 1)]); hist.flush()
        mark = ""
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if a.select == "last" or a.train_on_val or va > best:
            best = va
            best_state = state
            mark = "  *"
        torch.save(pack(state), os.path.join(a.out, "last.pt"))
        if a.save_every and ep % a.save_every == 0:
            torch.save(pack(state), os.path.join(a.out, "ep%d.pt" % ep))
        print("epoca %2d  loss %.4f  val %.2f%%  test %.2f%%  (%.0fs)%s" % (
            ep, tot / max(1, n), 100 * va, 100 * te, time.time() - t0, mark))
        if a.max_steps and step >= a.max_steps:
            break

    model.load_state_dict(best_state)
    paths = [p for p, _ in test_ds.samples]
    evaluate(model, sl, dev, classes, paths)

    torch.save(pack(best_state), os.path.join(a.out, "best.pt"))
    with open(os.path.join(a.out, "class_names.json"), "w") as f:
        json.dump(classes, f)
    print("\nSaved to %s/best.pt  -> next: quantize_mobilenet.py --ckpt %s/best.pt ..." % (a.out, a.out))


if __name__ == "__main__":
    main()
"""
Post-training quantization (PTQ) of the classifier with Vitis AI 2.5
(vai_q_pytorch). It is run ON THE PC, inside the Vitis AI 2.5 Docker
container (conda env `vitis-ai-pytorch`), NOT on the Kria.

It reproduces exactly what services/classifier.py does:
  * rebuilds the torchvision network from best.pt
  * uses the same preprocessing (resize short side to 255 -> center crop ->
    RGB -> /255 -> ImageNet mean/std)

Usage (two passes, in this order):

  # 1) Calibration: goes through ~300 images and computes the scales
  python quantize_mobilenet.py --mode calib \
      --ckpt /workspace/best.pt --calib-dir /workspace/calib_imgs

  # 2) Test + export of the .xmodel (batch 1). If you give --val-dir it compares
  #    float vs quantized accuracy.
  python quantize_mobilenet.py --mode test \
      --ckpt /workspace/best.pt --calib-dir /workspace/calib_imgs \
      --val-dir /workspace/val_imgs

If the quantized accuracy drops a lot, repeat both passes adding
--finetune and a different --output-dir (e.g. quantize_result_ft).

--calib-dir: folder with images (in any subfolder). They must be
             crops like the ones the classifier sees in production
             (hand + object, already cropped with the hand ROI).
--val-dir:   optional; one subfolder per class, with the SAME name as
             in class_names (e.g. val_imgs/A/*.jpg, val_imgs/E/*.jpg).
"""
import argparse
import copy
import glob
import json
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Copied from services/classifier.py
_TORCHVISION_REGISTRY = {
    "mobilenet_v3_small": ("mobilenet_v3_small", "linear_last"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "linear_last"),
    "efficientnet_b0":    ("efficientnet_b0",    "linear_last"),
    "efficientnet_v2_s":  ("efficientnet_v2_s",  "linear_last"),
    "convnext_tiny":      ("convnext_tiny",      "linear_last"),
    "convnext_small":     ("convnext_small",     "linear_last"),
    "resnet18":           ("resnet18",           "linear_attr"),
    "resnet50":           ("resnet50",           "linear_attr"),
}


# ---------------------------------------------------------------------------
# Preprocessing: IDENTICAL to services/classifier.py::preprocess
# ---------------------------------------------------------------------------
def preprocess(image_bgr, image_size=224):
    h, w = image_bgr.shape[:2]
    short_side_target = 255
    if h < w:
        new_h, new_w = short_side_target, int(w * short_side_target / h)
    else:
        new_h, new_w = int(h * short_side_target / w), short_side_target
    img = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    y0 = (new_h - image_size) // 2
    x0 = (new_w - image_size) // 2
    img = img[y0:y0 + image_size, x0:x0 + image_size]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = np.transpose(img, (2, 0, 1))[np.newaxis]
    return np.ascontiguousarray(img)


# ---------------------------------------------------------------------------
# Model reconstruction: same as classifier.py::_build_model_from_checkpoint
# (but compatible with torch 1.10 / torchvision 0.11 of the container)
# ---------------------------------------------------------------------------
def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only
        return torch.load(path, map_location="cpu")


def build_model(ckpt):
    model_name = ckpt["model_name"]
    class_names = ckpt.get("class_names", [])
    args = ckpt.get("args", {})
    if not isinstance(args, dict):
        args = vars(args)
    num_classes = len(class_names)
    head_type = args.get("head", "linear")
    dropout = float(args.get("dropout", 0.0))
    image_size = int(args.get("image_size", 224))

    if model_name not in _TORCHVISION_REGISTRY:
        raise ValueError("Arquitectura desconocida: %s" % model_name)
    factory_name, head_style = _TORCHVISION_REGISTRY[model_name]
    factory_fn = getattr(tv_models, factory_name)
    try:
        model = factory_fn(weights=None)       # torchvision >= 0.13
    except TypeError:
        model = factory_fn(pretrained=False)   # torchvision 0.11 (Vitis AI 2.5)

    if head_style == "linear_last":
        in_features = model.classifier[-1].in_features
        if head_type == "mlp":
            model.classifier[-1] = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )
        else:
            modules = list(model.classifier.children())
            modules[-1] = nn.Linear(in_features, num_classes)
            modules.insert(len(modules) - 1, nn.Dropout(dropout))
            model.classifier = nn.Sequential(*modules)
    else:
        in_features = model.fc.in_features
        if head_type == "mlp":
            model.fc = nn.Sequential(
                nn.Linear(in_features, 256), nn.BatchNorm1d(256), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(256, num_classes))
        else:
            model.fc = nn.Sequential(nn.Dropout(dropout),
                                     nn.Linear(in_features, num_classes))

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {"model_name": model_name, "class_names": class_names,
            "image_size": image_size, "head": head_type}
    return model, meta



# ---------------------------------------------------------------------------
# Patch for a Vitis AI 2.5 bug with nn.Hardswish (MobileNetV3 uses it)
# ---------------------------------------------------------------------------
def patch_vai25_hardswish():
    """pytorch_nndct/nn/modules/hardswish.py of Vitis AI 2.5 has two bugs
    (fixed in 3.0):
      1) __init__ uses FixNeuronWithBackward without importing it -> NameError.
         (That line is not used for anything; 3.0 removed it. Do NOT give it
         a real nn.Module class: it would create a `fix_neuron` submodule and the
         quantizer's ModuleHooker blows up with int('neuron').)
      2) forward calls fake_quantize_per_tensor() without the mandatory
         arguments `method` and `inplace` -> TypeError during calibration.
    It is patched in memory (the container is not touched). It is harmless if the
    bug no longer exists."""
    import pytorch_nndct.nn.modules.hardswish as hs

    if not hasattr(hs, "FixNeuronWithBackward"):
        # Inert marker: self.fix_neuron = None (it is not an nn.Module, so it
        # is not registered as a submodule)
        hs.FixNeuronWithBackward = lambda *args, **kwargs: None

    _orig = hs.fake_quantize_per_tensor

    def _fake_quantize_per_tensor(input, scale_inv, zero_point, quant_min,
                                  quant_max, method=2, inplace=False):
        # method=2 is what version 3.0 uses for this step
        return _orig(input, scale_inv, zero_point, quant_min, quant_max,
                     method, inplace)

    hs.fake_quantize_per_tensor = _fake_quantize_per_tensor

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def list_images(root):
    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(root, "**", "*" + ext), recursive=True)
        files += glob.glob(os.path.join(root, "**", "*" + ext.upper()), recursive=True)
    return sorted(set(files))


def load_tensor(path, image_size):
    img = cv2.imread(path)
    if img is None:
        return None
    return torch.from_numpy(preprocess(img, image_size))


def list_val(val_dir, class_names, max_val):
    items = []
    for ci, cname in enumerate(class_names):
        cdir = os.path.join(val_dir, cname)
        if not os.path.isdir(cdir):
            print("[WARNING] The validation folder for class '%s' does not exist" % cname)
            continue
        for p in list_images(cdir):
            items.append((p, ci))
    rng = random.Random(0)
    rng.shuffle(items)
    return items[:max_val] if max_val > 0 else items


@torch.no_grad()
def accuracy(model, items, image_size, tag, class_names=None):
    n_cls = len(class_names) if class_names else 0
    conf = [[0] * n_cls for _ in range(n_cls)]  # conf[real][predicha]
    correct = total = 0
    for path, label in items:
        x = load_tensor(path, image_size)
        if x is None:
            continue
        pred = int(model(x).argmax(dim=1).item())
        correct += int(pred == label)
        total += 1
        if n_cls and pred < n_cls:
            conf[label][pred] += 1
    acc = correct / max(1, total)
    print("[%s] precision = %.2f%%  (%d/%d)" % (tag, 100 * acc, correct, total))
    if n_cls:
        print("[%s] confusion matrix (rows = true, columns = predicted)" % tag)
        print("        " + "".join("%6s" % c for c in class_names) + "   recall")
        for i, row in enumerate(conf):
            tot = sum(row)
            rec = 100.0 * row[i] / tot if tot else float("nan")
            print("  %-6s" % class_names[i] + "".join("%6d" % v for v in row) + "  %5.1f%%" % rec)
    return acc


def make_batches(paths, image_size, batch_size):
    """List of [B,3,H,W] tensors for the fast finetune (B > 1)."""
    batches, cur = [], []
    for p in paths:
        x = load_tensor(p, image_size)
        if x is None:
            continue
        cur.append(x)
        if len(cur) == batch_size:
            batches.append(torch.cat(cur, dim=0)); cur = []
    if cur:
        batches.append(torch.cat(cur, dim=0))
    return batches


def ft_run_fn(model, batches):
    """Function that the fast finetune calls several times: it only does forward.
    (WITHOUT torch.no_grad: the finetune needs the gradients enabled.)"""
    model.eval()
    for x in batches:
        model(x)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "test"], required=True)
    ap.add_argument("--ckpt", required=True, help="path to best.pt")
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--val-dir", default=None)
    ap.add_argument("--output-dir", default="quantize_result")
    ap.add_argument("--num-calib", type=int, default=300)
    ap.add_argument("--max-val", type=int, default=500,
                    help="max validation images (0 = all)")
    ap.add_argument("--finetune", action="store_true",
                    help="Vitis AI fast finetune (AdaQuant): recovers accuracy. "
                         "Pass it in BOTH passes (calib and test).")
    ap.add_argument("--ft-batch", type=int, default=16,
                    help="batch for the fast finetune (use >1)")
    a = ap.parse_args()

    try:
        from pytorch_nndct.apis import torch_quantizer
    except ImportError:
        sys.exit("pytorch_nndct not found. Run this inside the "
                 "Vitis AI 2.5 container with: conda activate vitis-ai-pytorch")
    patch_vai25_hardswish()

    device = torch.device("cpu")
    ckpt = load_checkpoint(a.ckpt)
    model, meta = build_model(ckpt)
    s = meta["image_size"]
    print("Model: %s | classes=%s | image_size=%d | head=%s"
          % (meta["model_name"], meta["class_names"], s, meta["head"]))
    if "convnext" in meta["model_name"]:
        print("[WARNING] ConvNeXt (LayerNorm/GELU/dw7x7) almost certainly does NOT compile well for the DPU.")
    if meta["head"] == "mlp":
        print("[WARNING] head=mlp includes BatchNorm1d after Linear; it may cause problems in the "
              "compiler. If it fails, report it.")

    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    calib = list_images(a.calib_dir)
    if not calib:
        sys.exit("No images in --calib-dir: %s" % a.calib_dir)
    random.Random(0).shuffle(calib)
    calib = calib[:a.num_calib]
    print("Calibration images: %d" % len(calib))

    # Float reference (before the quantizer touches the model)
    val_items = []
    if a.mode == "test" and a.val_dir:
        val_items = list_val(a.val_dir, meta["class_names"], a.max_val)
        if val_items:
            accuracy(copy.deepcopy(model), val_items, s, "FLOAT", meta["class_names"])

    dummy = torch.randn(1, 3, s, s)
    quantizer = torch_quantizer(a.mode, model, (dummy,),
                                output_dir=a.output_dir, device=device)
    qmodel = quantizer.quant_model

    if a.finetune:
        if a.mode == "calib":
            print("Fast finetune with %d images (batch %d). On CPU it can take a while..."
                  % (len(calib), a.ft_batch))
            quantizer.fast_finetune(ft_run_fn, (qmodel, make_batches(calib, s, a.ft_batch)))
        else:
            quantizer.load_ft_param()

    if a.mode == "calib":
        n = 0
        with torch.no_grad():
            for i, p in enumerate(calib):
                x = load_tensor(p, s)
                if x is None:
                    continue
                qmodel(x)
                n += 1
                if (i + 1) % 50 == 0:
                    print("  calibradas %d/%d" % (i + 1, len(calib)))
        print("Calibration finished with %d images." % n)
        quantizer.export_quant_config()
        print("OK. Now run the --mode test pass.")
        return

    # --- test mode: quantized accuracy + xmodel export (batch 1) ---
    if val_items:
        accuracy(qmodel, val_items, s, "CUANTIZADO", meta["class_names"])
    else:
        print("(without --val-dir: only one forward pass so that it can be exported)")
        with torch.no_grad():
            qmodel(load_tensor(calib[0], s))
    # If forwards with batch 1 were already done above, this exports the xmodel
    quantizer.export_xmodel(output_dir=a.output_dir, deploy_check=False)
    outs = glob.glob(os.path.join(a.output_dir, "*_int.xmodel"))
    print("xmodel exported:", outs if outs else "(NOT generated; check the messages above)")


if __name__ == "__main__":
    main()
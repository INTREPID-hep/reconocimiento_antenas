"""
Quantizes (PTQ + fast_finetune) a ResNet18/50 trained with distill_student.py
for the Kria DPU, with Vitis AI 2.5 (vai_q_pytorch).

Runs INSIDE the Docker container (conda env vitis-ai-pytorch: torch 1.10, py3.7),
in ~/vai_work, next to the calibration and validation folders.

  # 1) calibration (+ fast_finetune)
  python quantize_resnet.py --mode calib --ckpt distill_r50_b/best.pt \
      --calib-dir calib_big --num-calib 1000 --finetune --output-dir quantize_result_r50

  # 2a) accuracy of the quantized model (and of the float one, for comparison)
  python quantize_resnet.py --mode test --ckpt distill_r50_b/best.pt \
      --calib-dir calib_big --val-dir images/test --finetune --output-dir quantize_result_r50
  # 2b) export the .xmodel (another run: Vitis AI requires batch 1 when exporting)
  python quantize_resnet.py --mode test --deploy --ckpt distill_r50_b/best.pt \
      --calib-dir calib_big --finetune --output-dir quantize_result_r50

  # 3) compile (the usual compile.sh)
  ARCH_FILE=/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json EXPECTED_TARGET=DPUCZDX8G_ISA1_B4096 \
      bash compile.sh quantize_result_r50 b4096_r50

calib-dir and val-dir have subfolders A..E (ImageFolder). The preprocessing is the
app one: short side to 255, center crop 224, ImageNet normalization.

If torch.load fails with the .pt (saved with a newer torch), convert it on the PC:
  python -c "import torch; c=torch.load('best.pt',map_location='cpu',weights_only=False); \
  torch.save(c,'best_old.pt',_use_new_zipfile_serialization=False)"
"""
import argparse
import os
import random
import sys

import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(path):
    ck = torch.load(path, map_location="cpu")
    name = ck["model_name"]
    classes = ck["class_names"]
    args = ck.get("args", {})
    if not isinstance(args, dict):
        args = vars(args)
    size = int(args.get("image_size", 224))
    if not name.startswith("resnet"):
        sys.exit("This script is for ResNet (the ckpt is %s). For MobileNet use quantize_mobilenet.py" % name)
    try:
        m = getattr(tvm, name)(weights=None)       # torchvision nuevo
    except TypeError:
        m = getattr(tvm, name)(pretrained=False)   # torchvision 0.11 of the container
    nf = m.fc.in_features
    m.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(nf, len(classes)))
    m.load_state_dict(ck["model_state_dict"])
    m.fc = m.fc[1]                                 # no Dropout: less noise for the compiler
    m.eval()
    return m, classes, size


def make_loader(root, size, batch, num=0, seed=0):
    tf = T.Compose([T.Resize(255), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    ds = ImageFolder(root, tf)
    if num and num < len(ds):
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        ds = Subset(ds, sorted(idx[:num]))
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)


def evaluate(model, loader, loss_fn=None):
    """Accuracy; also serves as the calibration/fast_finetune pass."""
    model.eval()
    ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            ok += int((out.argmax(1) == y).sum())
            n += len(y)
    return 100.0 * ok / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "test"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib-dir", default="calib_big")
    ap.add_argument("--val-dir", default="")
    ap.add_argument("--num-calib", type=int, default=1000)
    ap.add_argument("--max-val", type=int, default=0, help="0 = todas")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--deploy", action="store_true",
                    help="with --mode test: only EXPORTS the xmodel (1 image, batch 1); without this only the accuracy is measured")
    ap.add_argument("--finetune", action="store_true", help="fast_finetune (use the same in calib and test)")
    ap.add_argument("--output-dir", default="quantize_result_r50")
    a = ap.parse_args()

    from pytorch_nndct.apis import torch_quantizer

    model, classes, size = build_model(a.ckpt)
    print("Model: %s | classes=%s | image_size=%d" % (type(model).__name__, classes, size))
    dummy = torch.randn(1, 3, size, size)
    quantizer = torch_quantizer(a.mode, model, (dummy,), output_dir=a.output_dir, device=torch.device("cpu"))
    qm = quantizer.quant_model

    if a.mode == "calib":
        loader = make_loader(a.calib_dir, size, a.batch, a.num_calib)
        print("Calibration images: %d" % len(loader.dataset))
        if a.finetune:
            quantizer.fast_finetune(evaluate, (qm, loader, nn.CrossEntropyLoss()))
        acc = evaluate(qm, loader)             # calibration pass (and accuracy on calib)
        print("Accuracy on the calibration images (model in calib): %.2f%%" % acc)
        quantizer.export_quant_config()
        print("Calibration ready in", a.output_dir)
        return

    # --- test ---
    # Vitis AI requires the run that exports the xmodel to use ONLY batches of 1 image,
    # so there are two different runs: without --deploy it measures the accuracy; with --deploy it exports.
    if a.finetune:
        quantizer.load_ft_param()
    if a.deploy:
        one = make_loader(a.calib_dir, size, 1, 1)
        for x, _ in one:
            qm(x)
        quantizer.export_xmodel(output_dir=a.output_dir, deploy_check=False)
        print("xmodel exported to", a.output_dir)
        return
    if not a.val_dir:
        sys.exit("Missing --val-dir to measure the accuracy (or use --deploy to export)")
    vloader = make_loader(a.val_dir, size, a.batch, a.max_val)
    print("Validation images: %d" % len(vloader.dataset))
    print("Accuracy of the QUANTIZED model on %s: %.2f%%" % (a.val_dir, evaluate(qm, vloader)))
    fm, _, _ = build_model(a.ckpt)               # the float model, for comparison
    print("Accuracy of the FLOAT model     on %s: %.2f%%" % (a.val_dir, evaluate(fm, vloader)))


if __name__ == "__main__":
    main()
"""
Quantizes (PTQ + fast_finetune) the DPU PART of the split network (dpu_part.pth, from
distill_embed.py): ResNet + Linear(->64) + ReLU6. It produces an .xmodel whose output is the 64 values.

Runs INSIDE the Docker container (conda env vitis-ai-pytorch: torch 1.10, py3.7), in ~/vai_work.
First copy to ~/vai_work:  embed_r50/dpu_part.pth  and  embed_r50/head_float.pth

  # 1) calibration (~500 images, batch 4, without --finetune; with --finetune ~200 images)
  python quantize_embed.py --mode calib --part dpu_part.pth --head head_float.pth \
      --calib-dir calib_big --num-calib 500 --batch 4 --output-dir quantize_result_embed

  # 2a) accuracy of the quantized DPU + float head, versus all-float
  python quantize_embed.py --mode test --part dpu_part.pth --head head_float.pth \
      --calib-dir calib_big --val-dir images/test --batch 4 --output-dir quantize_result_embed
  # 2b) export the .xmodel (another run: Vitis AI requires batch 1 when exporting)
  python quantize_embed.py --mode test --deploy --part dpu_part.pth --head head_float.pth \
      --calib-dir calib_big --output-dir quantize_result_embed

  # 3) compile (the usual compile.sh)
  ARCH_FILE=/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json EXPECTED_TARGET=DPUCZDX8G_ISA1_B4096 \
      bash compile.sh quantize_result_embed b4096_embed

What is measured: the DPU output (64 values) goes through the 64->32->5 head in float, as the
FPGA will do (with some fixed-point error, measured by convert_head_hls.py). It is the end-to-end accuracy.

Watch out for the integration: the DPU delivers int8 integers; the real value is  int8 * 2**-fix_point
(for this vector, with a maximum of 6, fix_point=4 comes out, i.e. step 1/16; check it in md5sum/compile
or with xir: output tensor .get_attr('fix_point')).
"""
import argparse
import random
import sys

import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class DPUPart(nn.Module):
    """Same as distill_embed.DPUPart (same weight names)."""

    def __init__(self, arch, emb):
        super().__init__()
        try:
            self.backbone = getattr(tvm, arch)(weights=None)
        except TypeError:
            self.backbone = getattr(tvm, arch)(pretrained=False)
        nf = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embed = nn.Linear(nf, emb)
        self.act = nn.ReLU6()

    def forward(self, x):
        return self.act(self.embed(self.backbone(x)))


def build(part_path, head_path):
    ck = torch.load(part_path, map_location="cpu")
    if ck["arch"].startswith("convnext_dpu_"):             # option C: ConvNeXt with BN/ReLU (convnext_dpu.py)
        from convnext_dpu import build as build_cnx
        m = build_cnx(ck["arch"][len("convnext_dpu_"):], emb=ck["emb"])
    else:
        m = DPUPart(ck["arch"], ck["emb"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    hk = torch.load(head_path, map_location="cpu")
    head = nn.Sequential(nn.Linear(hk["in"], hk["hid"]), nn.ReLU(), nn.Linear(hk["hid"], hk["out"]))
    head.load_state_dict(hk["state_dict"])
    head.eval()
    return m, head, ck["class_names"], int(ck.get("image_size", 224))


def make_loader(root, size, batch, num=0, seed=0):
    tf = T.Compose([T.Resize(255), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    ds = ImageFolder(root, tf)
    if num and num < len(ds):
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        ds = Subset(ds, sorted(idx[:num]))
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)


def evaluate(model, loader, head, snap=False):
    """Accuracy of model (64 values) + float head. Also serves as the calibration pass."""
    model.eval()
    ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            z = model(x)
            if snap:                               # the DPU int8 is already a multiple of 1/16; in float, we imitate it
                z = torch.round(z * 16) / 16
            ok += int((head(z).argmax(1) == y).sum())
            n += len(y)
    return 100.0 * ok / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "test"], required=True)
    ap.add_argument("--part", default="dpu_part.pth")
    ap.add_argument("--head", default="head_float.pth")
    ap.add_argument("--calib-dir", default="calib_big")
    ap.add_argument("--val-dir", default="")
    ap.add_argument("--num-calib", type=int, default=500)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--output-dir", default="quantize_result_embed")
    a = ap.parse_args()

    from pytorch_nndct.apis import torch_quantizer

    model, head, classes, size = build(a.part, a.head)
    print("Extractor %s | classes=%s | image_size=%d | output=%d values" % (type(model).__name__, classes, size, model.embed.out_features))
    quantizer = torch_quantizer(a.mode, model, (torch.randn(1, 3, size, size),),
                                output_dir=a.output_dir, device=torch.device("cpu"))
    qm = quantizer.quant_model

    if a.mode == "calib":
        loader = make_loader(a.calib_dir, size, a.batch, a.num_calib)
        print("Calibration images: %d" % len(loader.dataset))
        if a.finetune:
            quantizer.fast_finetune(evaluate, (qm, loader, head))
        print("Accuracy on the calibration images: %.2f%%" % evaluate(qm, loader, head))
        quantizer.export_quant_config()
        print("Calibration ready in", a.output_dir)
        return

    if a.finetune:
        quantizer.load_ft_param()
    if a.deploy:
        for x, _ in make_loader(a.calib_dir, size, 1, 1):
            qm(x)
        quantizer.export_xmodel(output_dir=a.output_dir, deploy_check=False)
        print("xmodel exported to", a.output_dir)
        return
    if not a.val_dir:
        sys.exit("Missing --val-dir (or use --deploy to export)")
    v = make_loader(a.val_dir, size, a.batch, a.max_val)
    print("Validation images: %d" % len(v.dataset))
    print("QUANTIZED DPU + float head    : %.2f%%" % evaluate(qm, v, head))
    fm, _, _, _ = build(a.part, a.head)
    print("ALL FLOAT (vector at 1/16)     : %.2f%%" % evaluate(fm, v, head, snap=True))


if __name__ == "__main__":
    main()

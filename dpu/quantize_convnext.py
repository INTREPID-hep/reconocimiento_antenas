"""
FEASIBILITY TEST of option C: ConvNeXt (BN + ReLU) with UNTRAINED weights -> quantize -> .xmodel
-> compile for B4096 -> see whether everything lands on the DPU and how long it takes on the Kria.
The accuracy is NOT measured here (the weights are random): only compiling and the latency matter.

Runs INSIDE the Docker container (conda env vitis-ai-pytorch: torch 1.10, py3.7), in ~/vai_work.
First copy to ~/vai_work:  convnext_dpu.py  and  quantize_convnext.py

  # 0) quick check (without quantizing): parameters, layer types, output
  python quantize_convnext.py --selftest --variant small

  # 1) calibration (with your images; without --calib-dir it uses noise)
  python quantize_convnext.py --mode calib --variant small --calib-dir calib_big --num-calib 100 --batch 4 --output-dir quantize_result_cnx_s
  # 2) export the .xmodel (another run: Vitis AI requires batch 1)
  python quantize_convnext.py --mode test --deploy --variant small --calib-dir calib_big --output-dir quantize_result_cnx_s
  # 3) compile (the usual compile.sh)
  ARCH_FILE=/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json EXPECTED_TARGET=DPUCZDX8G_ISA1_B4096 bash compile.sh quantize_result_cnx_s b4096_cnx_s

Variants to narrow down if something fails:  --variant tiny (28 M)  /  --kernel 3 (depthwise 3x3 instead of 7x7).
Saves the random weights in <output-dir>/random_init.pth so that calib and deploy use the SAME weights
(they are created on the first run and reused).
"""
import argparse
import json
import os
import random
import sys

import torch

from convnext_dpu import build, count_params, op_summary

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_model(a):
    os.makedirs(a.output_dir, exist_ok=True)
    w = os.path.join(a.output_dir, "random_init.pth")
    m = build(a.variant, emb=a.emb, k=a.kernel)
    if os.path.isfile(w):
        m.load_state_dict(torch.load(w, map_location="cpu"))
    else:
        torch.manual_seed(0)
        m = build(a.variant, emb=a.emb, k=a.kernel)
        # BN with "real" statistics: one pass in train mode with noise so they are not 0/1
        m.train()
        with torch.no_grad():
            for _ in range(3):
                m(torch.randn(8, 3, a.size, a.size))
        torch.save(m.state_dict(), w, _use_new_zipfile_serialization=False)
    m.eval()
    return m


def batches(a, n, batch):
    """Calibration batches: real images if --calib-dir is given, otherwise noise."""
    if a.calib_dir and os.path.isdir(a.calib_dir):
        import torchvision.transforms as T
        from torch.utils.data import DataLoader, Subset
        from torchvision.datasets import ImageFolder
        tf = T.Compose([T.Resize(255), T.CenterCrop(a.size), T.ToTensor(), T.Normalize(MEAN, STD)])
        ds = ImageFolder(a.calib_dir, tf)
        idx = list(range(len(ds)))
        random.Random(0).shuffle(idx)
        ds = Subset(ds, sorted(idx[:n]))
        print("Real calibration images: %d" % len(ds))
        for x, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
            yield x
    else:
        print("Without --calib-dir: calibration with noise (good for compiling; not for measuring accuracy)")
        g = torch.Generator().manual_seed(1)
        for _ in range(max(1, n // batch)):
            yield torch.randn(batch, 3, a.size, a.size, generator=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "test"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="small", choices=["tiny", "small", "base"])
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--classes", default="A,B,C,D,E")
    ap.add_argument("--calib-dir", default="")
    ap.add_argument("--num-calib", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--output-dir", default="quantize_result_cnx_s")
    a = ap.parse_args()

    if a.selftest:
        m = build(a.variant, emb=a.emb, k=a.kernel).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, a.size, a.size))
        print("variant=%s  kernel=%d  parameters=%.2f M  output=%s  range=[%.2f, %.2f]"
              % (a.variant, a.kernel, count_params(m) / 1e6, tuple(y.shape), float(y.min()), float(y.max())))
        print("layer types:", op_summary(m))
        return
    if not a.mode:
        sys.exit("Missing --mode calib|test (or --selftest)")

    from pytorch_nndct.apis import torch_quantizer

    model = get_model(a)
    print("ConvNeXt-%s (BN/ReLU) | %.2f M parameters | input %dx%d | output %d values"
          % (a.variant, count_params(model) / 1e6, a.size, a.size, a.emb))
    quantizer = torch_quantizer(a.mode, model, (torch.randn(1, 3, a.size, a.size),),
                                output_dir=a.output_dir, device=torch.device("cpu"))
    qm = quantizer.quant_model

    if a.mode == "calib":
        with torch.no_grad():
            for x in batches(a, a.num_calib, a.batch):
                qm(x)
        quantizer.export_quant_config()
        print("Calibration ready in", a.output_dir)
        return

    if a.deploy:
        with torch.no_grad():
            for x in batches(a, 1, 1):
                qm(x)
        quantizer.export_xmodel(output_dir=a.output_dir, deploy_check=False)
        with open(os.path.join(a.output_dir, "meta.json"), "w") as f:
            json.dump({"class_names": a.classes.split(","), "image_size": a.size}, f)
        print("xmodel exported to", a.output_dir)
        return
    sys.exit("This test only exports: use --mode test --deploy")


if __name__ == "__main__":
    main()

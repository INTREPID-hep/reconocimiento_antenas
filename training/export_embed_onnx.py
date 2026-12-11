"""
Exports the extractor part of the split network (dpu_part.pth) to ONNX, to test the split network
live on the Kria CPU while the head runs on the FPGA (the app "split" backend).

    # on the PC or the cluster (with torch + torchvision), next to embed_r50/
    python export_embed_onnx.py --part embed_r50/dpu_part.pth --head embed_r50/head_weights.npz --out models/split_r50

Generates in --out:  embed.onnx (image -> 64 values), class_names.json, head_weights.npz
Copy that folder to ~/antenas/models/split_r50/ on the Kria.
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="embed_r50/dpu_part.pth")
    ap.add_argument("--head", default="embed_r50/head_weights.npz", help="for HEAD_MODE=cpu (CPU reference)")
    ap.add_argument("--out", default="models/split_r50")
    a = ap.parse_args()

    ck = torch.load(a.part, map_location="cpu", weights_only=False)
    m = DPUPart(ck["arch"], ck["emb"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    size = int(ck.get("image_size", 224))
    os.makedirs(a.out, exist_ok=True)
    onnx_path = os.path.join(a.out, "embed.onnx")
    x = torch.randn(1, 3, size, size)
    kw = dict(input_names=["input"], output_names=["embedding"], opset_version=13,
              dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}})
    try:
        torch.onnx.export(m, x, onnx_path, dynamo=False, **kw)
    except TypeError:                                  # old torch without the dynamo argument
        torch.onnx.export(m, x, onnx_path, **kw)

    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    xb = torch.randn(3, 3, size, size)
    ref = m(xb).detach().numpy()
    out = sess.run(None, {"input": xb.numpy()})[0]
    print("ONNX vs PyTorch: max error %.2e over %d values" % (np.abs(out - ref).max(), out.size))
    with open(os.path.join(a.out, "class_names.json"), "w") as f:
        json.dump(ck["class_names"], f)
    if os.path.isfile(a.head):
        shutil.copy(a.head, os.path.join(a.out, "head_weights.npz"))
    print("Saved to %s/: embed.onnx, class_names.json%s" % (a.out, ", head_weights.npz" if os.path.isfile(a.head) else ""))


if __name__ == "__main__":
    main()

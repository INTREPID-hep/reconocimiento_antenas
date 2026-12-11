"""
Exports the EXTRACTOR of the ConvNeXt-S student (the same part that runs on the DPU: 224x224 image -> 64-value vector)
to float32 ONNX, to measure how long it takes on the Kria CPU and compare it with the DPU 35.6 ms.

On the cluster, in dataset_models/ (next to distill_convnext.py), with the environment that has torch (~/ft_env):
    python export_onnx_cnx.py --ckpt embed_cnx/best.pt --out embed_cnx/extractor_cnx.onnx
"""
import argparse

import numpy as np
import torch

from distill_convnext import EmbedNetCNX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="embed_cnx/best.pt")
    ap.add_argument("--variant", default="small", choices=["tiny", "small", "base"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="embed_cnx/extractor_cnx.onnx")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar, classes = ck["args"], ck["class_names"]
    model = EmbedNetCNX(a.variant, len(classes), ar["emb"], ar["hid"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    ext = model.dpu                                   # extractor: (N,3,H,W) -> (N,64) in [0, 6]
    x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        ref = ext(x).numpy()
    torch.onnx.export(ext, x, a.out, opset_version=13, input_names=["x"], output_names=["z"],
                      do_constant_folding=True)
    print("ONNX written to %s  (output %s)" % (a.out, ref.shape))
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
        out = s.run(None, {"x": x.numpy()})[0]
        print("comprobacion onnxruntime vs torch: max|diff| = %.2e" % float(np.abs(out - ref).max()))
    except ImportError:
        print("(onnxruntime not installed here: no check; it is measured later on the Kria)")


if __name__ == "__main__":
    main()

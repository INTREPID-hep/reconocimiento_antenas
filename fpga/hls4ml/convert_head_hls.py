#!/usr/bin/env python3
"""
64 -> 32 -> 5 head (head_float.pth from distill_embed.py) -> HLS project with hls4ml,
for the Kria KV260. It is the standard hls4ml flow for a small MLP,
just shorter: the head has no BatchNorm, so there is no ONNX or fusion.

  Input   : 64-value vector in steps of 1/16 within [0, 6]  -> ap_ufixed<7,3> (exact: 0..96 /16).
            7 bits x 64 = 448 bits = 14 32-bit words: the port fits exactly in 14 AXI GPIO.
  Weights : ap_fixed<16,N>, with N chosen according to the real range of each layer
  Bias / activations : ap_fixed<24,14>      Accumulators : ap_fixed<32,16>
  Strategy Resource, ReuseFactor = n_in of each layer (64 and 32)
  Output  : 5 scores (logits) ap_fixed<24,14> = 120 bits; the argmax is done by the CPU

Requirements:  pip install hls4ml==0.8.1 torch numpy

  # 1) simulation with real data (runs on CPU, ~2 min). First dump_embeddings.py on the PC
  python convert_head_hls.py --head embed_r50/head_float.pth --emb embed_r50/emb_test.npz

  # 2) without data: only generates the project
  python convert_head_hls.py --head embed_r50/head_float.pth

Output: hls_prj_head/  (next step: vitis -s build_hls.py with PROJECT_NAME/TOP = antena_head)
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn as nn

if not hasattr(np, "float_"):       # hls4ml 0.8.1 with numpy 2.x
    np.float_ = np.float64

PROJECT_NAME = "antena_head"
DEFAULT_PART = "xck26-sfvc784-2LV-c"   # Kria KV260
DEFAULT_CLOCK = 5                       # ns -> 200 MHz
INPUT_PRECISION = "ap_ufixed<7,3>"      # 7 bits unsigned, 4 decimals: the DPU vector (int8 from 0 to 96)
ACT_PRECISION = "ap_fixed<24,14>"
ACCUM_PRECISION = "ap_fixed<32,16>"


def load_head(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n_in, hid, n_out = ck["in"], ck["hid"], ck["out"]
    m = nn.Sequential(nn.Linear(n_in, hid), nn.ReLU(), nn.Linear(hid, n_out))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def weight_precision(w, total=16, margin=1.05):
    """ap_fixed<total, N> with just enough N for the largest weight not to saturate."""
    mx = float(np.abs(w).max()) * margin
    n = max(1, math.ceil(math.log2(mx + 1e-9)) + 1)      # +1 for the sign
    return "ap_fixed<%d,%d>" % (total, n), mx


def build_config(model, backend="Vivado"):
    import hls4ml
    cfg = hls4ml.utils.config_from_pytorch_model(model, granularity="name", backend=backend)
    cfg["Model"]["Precision"] = ACT_PRECISION
    cfg["Model"]["Strategy"] = "Resource"
    # hls4ml 0.8.1 does not create 'LayerName' just from the PyTorch model and names the layers in order:
    # '_0' Linear 64->32, '_1' ReLU, '_2' Linear 32->5 (NOT 'fc1'/'relu1': they would be silently ignored)
    cfg.setdefault("LayerName", {})
    cfg["LayerName"]["input_1"] = {"Precision": {"result": INPUT_PRECISION}}
    dense = ["_0", "_2"]
    relu = "_1"
    lin = [model[0], model[2]]
    for name, m in zip(dense, lin):
        wp, mx = weight_precision(m.weight.detach().numpy())
        n_in = m.in_features
        print("  %s: %d->%d  |w|max=%.2f  weights %s  ReuseFactor %d" % (name, n_in, m.out_features, mx, wp, n_in))
        cfg["LayerName"][name] = {
            "Precision": {"weight": wp, "bias": ACT_PRECISION, "accum": ACCUM_PRECISION, "result": ACT_PRECISION},
            "ReuseFactor": n_in,
            "Strategy": "Resource",
        }
    cfg["LayerName"][relu] = {"Precision": {"result": ACT_PRECISION, "table": ACT_PRECISION}, "table_size": 4096}
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="embed_r50/head_float.pth")
    ap.add_argument("--emb", default="", help="emb_test.npz from dump_embeddings.py (to simulate with real data)")
    ap.add_argument("--out", default="hls_prj_head")
    ap.add_argument("--part", default=DEFAULT_PART)
    ap.add_argument("--clock", type=int, default=DEFAULT_CLOCK)
    a = ap.parse_args()

    import hls4ml
    print("hls4ml", hls4ml.__version__)
    model, ck = load_head(a.head)
    n_in = ck["in"]
    cfg = build_config(model)
    print("  Entrada:", INPUT_PRECISION, "  Activaciones:", ACT_PRECISION, "  Part:", a.part, "  Reloj: %d ns" % a.clock)

    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, (None, n_in), hls_config=cfg, output_dir=a.out, project_name=PROJECT_NAME,
        backend="Vivado", part=a.part, clock_period=a.clock)
    hls_model.write()
    print("OK HLS project in %s/" % a.out)

    if a.emb:
        d = np.load(a.emb)
        z, y, ref = d["emb"].astype(np.float64), d["y"], d["logits"]
        print("\nSimulating the hls4ml head with %d real vectors..." % len(y), flush=True)
        hls_model.compile()
        out = hls_model.predict(np.ascontiguousarray(z)).reshape(len(y), -1)
        acc_t, acc_h = (ref.argmax(1) == y).mean(), (out.argmax(1) == y).mean()
        print("  PyTorch accuracy (float) : %.2f%%" % (100 * acc_t))
        print("  hls4ml accuracy (fixed point): %.2f%%" % (100 * acc_h))
        print("  same class                : %.2f%% of the vectors" % (100 * (out.argmax(1) == ref.argmax(1)).mean()))
        print("  mean error |logit|        : %.4f   max %.4f" % (np.abs(out - ref).mean(), np.abs(out - ref).max()))
    print("\nSiguiente: vitis -s build_hls.py (cambiando HLS_PRJ_DIR/PROJECT_NAME/TOP_FUNCTION a %s)" % PROJECT_NAME)


if __name__ == "__main__":
    main()

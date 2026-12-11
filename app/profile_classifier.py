"""
Splits the time of ONE antenna classification (what the app calls batch_classify) into its stages:
preprocessing, quantization, DPU, dequantization, head, softmax+dict. Does not touch the app code.

Runs on the KRIA, with the app STOPPED (it uses the DPU and, with --backend fpga, /dev/mem => sudo).
Firmware with the head loaded: antena-dpu-head.

  cd ~/antenas && source ~/hand_demo_venv/bin/activate
  sudo -E $(which python) profile_classifier.py --backend fpga
  sudo -E $(which python) profile_classifier.py --backend split      # head on the CPU (B)

Options: --model <xmodel> --n 100 --crop 300 (side of the input BGR crop)

Measures each stage separately, repeated n times (median and p90). At the end it checks that the sum
matches the real classify_batch(), which is what the app calls.
"""
import argparse
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["split", "fpga"], default="fpga")
ap.add_argument("--model", default="compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--crop", type=int, default=300, help="side of the input BGR crop (px)")
a = ap.parse_args()
sys.path.insert(0, os.getcwd())

from services.classifier import preprocess  # noqa: E402
from services.dpu_classifier import DPUObjectClassifier  # noqa: E402
import services.dpu_classifier as dc  # noqa: E402

preprocess_q = getattr(dc, "preprocess_q", None)   # existe si aplicaste apply_fast_preprocess_patch.py

if a.backend == "fpga":
    from services.split_dpu_fpga_classifier import SplitDPUFPGAObjectClassifier as Clf  # noqa: E402
else:
    from services.split_dpu_classifier import SplitDPUObjectClassifier as Clf  # noqa: E402

clf = Clf()
clf.load_model(a.model)
rng = np.random.default_rng(0)
crop = rng.integers(0, 256, (a.crop, a.crop, 3), dtype=np.uint8)   # the content does not affect the time
size = clf.image_size
nb = clf._in_dims[0]
T = {k: [] for k in ("pre", "quant", "dpu", "deq", "dpu_fwd", "fwd", "cls", "pre_fast")}


def now():
    return time.perf_counter()


for it in range(a.n + 5):
    rec = it >= 5   # the first 5 are warm-up

    t = now()
    batch = np.concatenate([preprocess(crop, size)], axis=0)
    d_pre = now() - t

    # --- internal stages of DPUObjectClassifier._forward (same lines as the original) ---
    t = now()
    x = np.transpose(batch, (0, 2, 3, 1))
    x_q = np.clip(np.rint(x * clf._in_scale), -128, 127).astype(np.int8)
    chunk = x_q[:nb]
    n_real = chunk.shape[0]
    if n_real < nb:
        chunk = np.concatenate([chunk, np.zeros((nb - n_real,) + chunk.shape[1:], dtype=np.int8)], axis=0)
    inp = np.ascontiguousarray(chunk)
    out = np.empty(clf._out_dims, dtype=np.int8)
    d_quant = now() - t

    t = now()
    job = clf._runner.execute_async([inp], [out])
    clf._runner.wait(job)
    d_dpu = now() - t

    t = now()
    z = out[:n_real].astype(np.float32) * clf._out_scale
    if clf._calib is not None:
        z = z * clf._calib[0] + clf._calib[1]
    d_deq = now() - t

    # --- complete real calls ---
    t = now()
    DPUObjectClassifier._forward(clf, batch)       # only the DPU part
    d_dpu_fwd = now() - t

    t = now()
    clf._forward(batch)                            # DPU + clip/round + head
    d_fwd = now() - t

    t = now()
    clf.classify_batch([crop])                     # what the app calls
    d_cls = now() - t

    d_pre_fast = None
    if preprocess_q is not None and getattr(clf, "_fast_ok", False):
        t = now()
        preprocess_q(crop, size, clf._lut)
        d_pre_fast = now() - t

    if rec:
        if d_pre_fast is not None:
            T["pre_fast"].append(d_pre_fast * 1000.0)
        for k, v in (("pre", d_pre), ("quant", d_quant), ("dpu", d_dpu), ("deq", d_deq),
                     ("dpu_fwd", d_dpu_fwd), ("fwd", d_fwd), ("cls", d_cls)):
            T[k].append(v * 1000.0)


def med(k):
    return float(np.median(T[k]))


def p90(k):
    return float(np.percentile(T[k], 90))


fast = bool(T["pre_fast"])      # the fast preprocessing patch is applied and active
head = med("fwd") - med("dpu_fwd")

print("\nbackend=%s | crop %dx%d -> %dx%d | n=%d | median (p90) in ms" % (
    a.backend, a.crop, a.crop, size, size, a.n))
if fast:
    print("preprocessing path: FAST (uint8 -> int8 with a table)\n")
    resto = med("cls") - med("pre_fast") - med("dpu") - med("deq") - head
    rows = [
        ("preprocessing + quantization (uint8->int8)", med("pre_fast"), p90("pre_fast")),
        ("DPU (execute_async + wait)", med("dpu"), p90("dpu")),
        ("dequantize (+calibration)", med("deq"), p90("deq")),
        ("head (clip/round + %s)" % ("FPGA" if a.backend == "fpga" else "numpy"), head, float("nan")),
        ("rest (softmax, dict, ...)", resto, float("nan")),
    ]
else:
    print("preprocessing path: ORIGINAL (float32)\n")
    resto = med("cls") - med("pre") - med("fwd")
    rows = [
        ("preprocessing (resize + normalize)", med("pre"), p90("pre")),
        ("  quantize to int8 (transpose+rint+clip)", med("quant"), p90("quant")),
        ("  DPU (execute_async + wait)", med("dpu"), p90("dpu")),
        ("  dequantizar (+calibracion)", med("deq"), p90("deq")),
        ("DPU._forward complete", med("dpu_fwd"), p90("dpu_fwd")),
        ("head (clip/round + %s)" % ("FPGA" if a.backend == "fpga" else "numpy"), head, float("nan")),
        ("rest (softmax, dict, ...)", resto, float("nan")),
    ]
for name, m, p in rows:
    print("  %-44s %7.2f   (p90 %s)" % (name, m, "%.2f" % p if p == p else "  -"))
print("  " + "-" * 64)
print("  %-44s %7.2f   (p90 %.2f)   <- classify_batch() real" % ("TOTAL classify 1 crop", med("cls"), p90("cls")))
if fast:
    print("\n  (reference, ORIGINAL path: preprocessing %.2f + quantization %.2f = %.2f ms; now %.2f ms)" % (
        med("pre"), med("quant"), med("pre") + med("quant"), med("pre_fast")))
print("\nIn the app, batch_classify measures ~53.5 ms with the original path (median). Offline the total is lower because here"
      " the CPU is not shared with MediaPipe or the video.")

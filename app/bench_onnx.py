"""Measures how long an .onnx takes on the Kria CPU (without loading MediaPipe or the app).

    ~/hand_demo_venv/bin/pip install onnxruntime        # once
    ~/hand_demo_venv/bin/python bench_onnx.py models/efficientnet_v2_s/best.onnx [folder_with_A..E]

Tries 1, 2, 3 and 4 threads and batches of 1 and 2 crops. If you give a folder with
subfolders A..E (e.g. val_imgs) it also computes the accuracy on up to 100
images. Run it with the app stopped (otherwise MediaPipe competes for the CPU).
"""
import glob
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

from services.classifier import preprocess

path = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else ""
print("onnxruntime", ort.__version__, "| nucleos:", os.cpu_count())
x1 = np.random.rand(1, 3, 224, 224).astype(np.float32)
x2 = np.random.rand(2, 3, 224, 224).astype(np.float32)
for th in (1, 2, 3, 4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = th
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    for x in (x1, x2):
        s.run(None, {name: x})                      # calentar
        t = []
        for _ in range(6):
            t0 = time.perf_counter(); s.run(None, {name: x}); t.append(time.perf_counter() - t0)
        print("threads=%d batch=%d: median %.0f ms  (%.0f ms/crop)" % (
            th, x.shape[0], 1000 * np.median(t), 1000 * np.median(t) / x.shape[0]))

if root:
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    ok = n = 0
    for c in "ABCDE":
        for p in sorted(glob.glob(os.path.join(root, c, "*")))[:20]:
            im = cv2.imread(p)
            if im is None:
                continue
            k = int(s.run(None, {name: preprocess(im, 224)})[0].argmax())
            ok += int("ABCDE"[k] == c); n += 1
    print("Accuracy on %d images from %s: %.1f%%" % (n, root, 100.0 * ok / max(1, n)))

"""
Measures how long the extractor (ConvNeXt-S, float32) takes on the Kria CPU, with 1 to 4 threads. It is the reference against the DPU.
Runs on the KRIA, with the app STOPPED (otherwise MediaPipe competes for the CPU). onnxruntime is already there if you used bench_onnx.py:

  ~/hand_demo_venv/bin/pip install onnxruntime        # only if missing
  cd ~/antenas && ~/hand_demo_venv/bin/python bench_extractor_cpu.py extractor_cnx.onnx
"""
import os
import sys
import time

import numpy as np
import onnxruntime as ort

path = sys.argv[1]
print("onnxruntime", ort.__version__, "| nucleos:", os.cpu_count())
x = np.random.rand(1, 3, 224, 224).astype(np.float32)
for th in (1, 2, 3, 4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = th
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    for _ in range(2):
        s.run(None, {name: x})
    t = []
    for _ in range(10):
        t0 = time.perf_counter(); s.run(None, {name: x}); t.append((time.perf_counter() - t0) * 1000)
    t.sort()
    print("threads=%d: median %.0f ms | min %.0f ms | p90 %.0f ms" % (th, t[len(t) // 2], t[0], t[int(0.9 * (len(t) - 1))]))

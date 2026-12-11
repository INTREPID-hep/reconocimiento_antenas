"""SPLIT network with the extractor on the DPU and the head on the CPU (numpy).

    crop --> [ ConvNeXt-S + Linear(->64) ]  (DPU, b4096_cnx_ft.xmodel, int8)
            --> 64-value vector, clipped to [0, 6] and rounded to 1/16
            --> [ Linear(64,32)+ReLU+Linear(32,5) ]  (CPU, numpy)  --> class

The head does NOT run on the FPGA here: it runs in numpy, in float (the same head as the FPGA one).
Any firmware with a DPU works, including the combined antena-dpu-head.

The Vitis AI quantizer replaces the final ReLU6 with a ReLU, so the vector can exceed 6;
here it is clipped to 6 (as in training).

Model folder:  b4096_cnx_ft.xmodel, meta.json and head_weights.npz (W1, b1, W2, b2).
"""
import json
import os
from typing import Any, Dict

import numpy as np

from services.dpu_classifier import DPUObjectClassifier

STEP = 16.0
EMB_MAX = 6.0


class SplitDPUObjectClassifier(DPUObjectClassifier):
    def __init__(self):
        super().__init__()
        self._head_w = None

    def _load_meta(self, model_path: str) -> Dict[str, Any]:       # called before the warmup
        d = os.path.dirname(os.path.abspath(model_path))
        npz = os.path.join(d, "head_weights.npz")
        if not os.path.isfile(npz):
            raise FileNotFoundError("Missing head_weights.npz next to %s" % model_path)
        w = np.load(npz)
        self._head_w = (w["W1"], w["b1"], w["W2"], w["b2"])
        with open(os.path.join(d, "meta.json")) as f:
            return json.load(f)

    def _check_output_dims(self, subgraphs, dpu_sgs) -> None:
        n_emb = self._head_w[0].shape[1]
        if self._out_dims[-1] != n_emb:
            raise RuntimeError("The DPU outputs %s values and the head expects %d" % (self._out_dims, n_emb))
        print("[SplitDPU] DPU output: %s, scale 2^-%d (step 1/16 = 2^-4)" % (
            self._out_dims, int(round(-np.log2(self._out_scale)))))

    def _forward(self, batch_nchw: np.ndarray) -> np.ndarray:
        z = DPUObjectClassifier._forward(self, batch_nchw)          # (N, 64) float, DPU output
        z = np.rint(np.clip(z, 0.0, EMB_MAX) * STEP) / STEP          # ReLU6 + 1/16 step
        W1, b1, W2, b2 = self._head_w
        h = np.maximum(z @ W1.T + b1, 0.0)
        return (h @ W2.T + b2).astype(np.float32)

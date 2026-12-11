"""Classifier with the SPLIT network: extractor on the CPU (ONNX Runtime) and head on the FPGA.

    crop --> [ ResNet + Linear(->64) + ReLU6 ]  (CPU, embed.onnx)
            --> 64-value vector, rounded to 1/16 steps (as the DPU would give it in int8)
            --> [ Linear(64,32)+ReLU+Linear(32,5) ] (FPGA, via head_server.py)  --> class

While the Kria can only have one programmable-logic design loaded at a time, the extractor cannot
be on the DPU at the same time as the head on the FPGA; that is why here the extractor runs on the CPU.

Environment variables:
    HEAD_MODE   "fpga" (default: asks head_server.py for the logits) | "cpu" (head in numpy, for comparison)
    HEAD_URL    http://127.0.0.1:5055
    ORT_THREADS ONNX Runtime threads for the extractor
Model folder (DEFAULT_MODEL_PATH points to embed.onnx):  embed.onnx, class_names.json, head_weights.npz
"""
import glob
import json
import logging
import os
import threading
import time
import urllib.request
from typing import Any, Dict, List

import numpy as np

from services.classifier import (
    NO_OBJECT_CLASS,
    ObjectClassifier,
    preprocess,
    softmax,
)

logger = logging.getLogger("perf.split_classifier")

STEP = 16.0          # the vector comes in steps of 1/16
MAX_CODE = 96        # 6.0 * 16 (ReLU6)


class SplitObjectClassifier(ObjectClassifier):
    """Same interface as ObjectClassifier; extractor in ONNX Runtime and head on the FPGA (or in numpy)."""

    def __init__(self):
        super().__init__(device="cpu")
        self._sess = None
        self._in_name = None
        self.head_mode = os.environ.get("HEAD_MODE", "fpga").strip().lower()
        self.head_url = os.environ.get("HEAD_URL", "http://127.0.0.1:5055").rstrip("/")
        self._head_np = None
        self.last_timing = {}  # type: Dict[str, float]
        self._lock = threading.RLock()

    # -- carga ---------------------------------------------------------------

    def load_model(self, model_path: str) -> None:
        with self._lock:
            self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        import onnxruntime as ort

        self.model = None
        self._sess = None
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "3"))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        self.image_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 224

        d = os.path.dirname(os.path.abspath(model_path))
        with open(os.path.join(d, "class_names.json")) as f:
            self.class_names = json.load(f)

        if self.head_mode == "cpu":
            w = np.load(os.path.join(d, "head_weights.npz"))
            self._head_np = (w["W1"], w["b1"], w["W2"], w["b2"])
        else:
            self._head_np = None
            info = self._head_get("/health")            # fails early and with a clear message
            print("[SplitClassifier] Head on the FPGA: %s" % info)

        self._sess = sess
        self._in_name = inp.name
        self.model = sess
        self.model_path = model_path
        print("[SplitClassifier] Extractor %s (size=%d, classes=%s, threads=%d) | head: %s" % (
            model_path, self.image_size, self.class_names, so.intra_op_num_threads, self.head_mode))
        self._warmup()

    def _warmup(self, n_runs: int = 2) -> None:
        if not self.is_loaded:
            return
        s = self.image_size
        dummy = np.zeros((1, 3, s, s), dtype=np.float32)
        t0 = time.time()
        for _ in range(n_runs):
            z = self._sess.run(None, {self._in_name: dummy})[0]
            self._head(self._codes(z)[0])
        print("[SplitClassifier] Warmup %d pasadas: %.0f ms" % (n_runs, (time.time() - t0) * 1000))

    # -- head ----------------------------------------------------------------

    def _head_get(self, path):
        try:
            with urllib.request.urlopen(self.head_url + path, timeout=2.0) as r:
                return json.loads(r.read())
        except Exception as exc:
            raise RuntimeError(
                "No head server at %s (%s). Start head_server.py in another terminal, or use "
                "HEAD_MODE=cpu to test without the FPGA." % (self.head_url, exc))

    @staticmethod
    def _codes(z: np.ndarray) -> np.ndarray:
        """Float vector (N,64) -> uint8 codes 0..96 (value*16), what the DPU would deliver in int8."""
        return np.clip(np.rint(np.asarray(z) * STEP), 0, MAX_CODE).astype(np.uint8)

    def _head(self, codes: np.ndarray) -> np.ndarray:
        if self.head_mode == "cpu":
            W1, b1, W2, b2 = self._head_np
            h = np.maximum(W1 @ (codes.astype(np.float64) / STEP) + b1, 0)
            return (W2 @ h + b2).astype(np.float32)
        req = urllib.request.Request(self.head_url + "/logits", data=codes.tobytes(), method="POST")
        with urllib.request.urlopen(req, timeout=2.0) as r:
            return np.asarray(json.loads(r.read())["logits"], dtype=np.float32)

    # -- clasificacion ---------------------------------------------------------

    def classify_batch(self, crops: List[np.ndarray]) -> List[Dict[str, Any]]:
        with self._lock:
            return self._classify_batch(crops)

    def _classify_batch(self, crops: List[np.ndarray]) -> List[Dict[str, Any]]:
        if not crops:
            return []
        if not self.is_loaded:
            return [{"label": NO_OBJECT_CLASS, "confidence": 1.0, "all_probs": {}} for _ in crops]
        t0 = time.perf_counter()
        batch = np.concatenate([preprocess(c, self.image_size) for c in crops], axis=0)
        t1 = time.perf_counter()
        z = self._sess.run(None, {self._in_name: batch})[0]
        t2 = time.perf_counter()
        codes = self._codes(z)
        logits = np.stack([self._head(c) for c in codes])
        t3 = time.perf_counter()
        probs = softmax(logits)
        self.last_timing = {"preprocess_ms": (t1 - t0) * 1000.0,
                            "dpu_ms": (t3 - t1) * 1000.0,          # extractor + head (the UI calls it dpu_ms)
                            "embed_ms": (t2 - t1) * 1000.0, "head_ms": (t3 - t2) * 1000.0, "n": len(crops)}
        out = []
        for p in probs:
            i = int(np.argmax(p))
            out.append({
                "label": self.class_names[i],
                "confidence": float(p[i]),
                "all_probs": {self.class_names[j]: round(float(p[j]), 4) for j in range(len(self.class_names))},
            })
        return out

    def classify_crop(self, crop_bgr: np.ndarray) -> Dict[str, Any]:
        return self.classify_batch([crop_bgr])[0]


def list_split_models() -> List[Dict[str, str]]:
    """Finds embed.onnx in <project>/models/**/ and data/models/**/."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found = []  # type: List[Dict[str, str]]
    for root in ("models", os.path.join("data", "models")):
        for p in sorted(glob.glob(os.path.join(base, root, "**", "embed.onnx"), recursive=True)):
            found.append({"name": "%s/embed.onnx" % os.path.basename(os.path.dirname(p)), "path": p})
    return found

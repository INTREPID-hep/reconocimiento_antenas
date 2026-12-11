"""Object classifier with ONNX Runtime on the Kria CPU.

For models that do NOT fit on the DPU (EfficientNetV2-S, ConvNeXt...: LayerNorm,
SiLU, GELU, SE). Reuses preprocess(), softmax() from services/classifier.py,
classify_hands() and SlidingWindowTracker; only how the network is run changes.

Requirements on the Kria (inside the app venv):
    pip install onnxruntime
torch is not needed.

Environment variables:
    ORT_THREADS   ONNX Runtime threads (default 3; MediaPipe also uses the CPU)
"""
import glob
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List

import numpy as np

from services.classifier import (
    GLOBAL_CLASS_NAMES_PATH,
    NO_OBJECT_CLASS,
    ObjectClassifier,
    preprocess,
    softmax,
)

logger = logging.getLogger("perf.onnx_classifier")


class ONNXObjectClassifier(ObjectClassifier):
    """Same interface as ObjectClassifier, running an .onnx with ONNX Runtime."""

    def __init__(self):
        super().__init__(device="cpu")
        self._sess = None
        self._in_name = None
        self.last_timing = {}  # type: Dict[str, float]
        self._lock = threading.RLock()  # select_model can arrive from the web UI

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
        shape = inp.shape  # p. ej. ['batch', 3, 224, 224]
        self.image_size = int(shape[2]) if isinstance(shape[2], int) else 224

        d = os.path.dirname(os.path.abspath(model_path))
        names_path = os.path.join(d, "class_names.json")
        if not os.path.isfile(names_path):
            names_path = GLOBAL_CLASS_NAMES_PATH
        with open(names_path) as f:
            self.class_names = json.load(f)
        n_out = sess.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self.class_names):
            raise RuntimeError("The model outputs %d values and class_names.json has %d classes"
                               % (n_out, len(self.class_names)))

        self._sess = sess
        self._in_name = inp.name
        self.model = sess  # marca is_loaded == True
        self.model_path = model_path
        print("[ONNXClassifier] Loaded {} (size={}, classes={}, threads={})".format(
            model_path, self.image_size, self.class_names, so.intra_op_num_threads))
        self._warmup()

    def _warmup(self, n_runs: int = 2) -> None:
        if not self.is_loaded:
            return
        s = self.image_size
        dummy = np.zeros((1, 3, s, s), dtype=np.float32)
        t0 = time.time()
        for _ in range(n_runs):
            self._sess.run(None, {self._in_name: dummy})
        print("[ONNXClassifier] Warmup %d pasadas: %.0f ms" % (n_runs, (time.time() - t0) * 1000))

    def classify_batch(self, crops: List[np.ndarray]) -> List[Dict[str, Any]]:
        with self._lock:
            return self._classify_batch(crops)

    def _classify_batch(self, crops: List[np.ndarray]) -> List[Dict[str, Any]]:
        if not crops:
            return []
        if not self.is_loaded:
            return [{"label": NO_OBJECT_CLASS, "confidence": 1.0, "all_probs": {}}
                    for _ in crops]
        t0 = time.perf_counter()
        batch = np.concatenate([preprocess(c, self.image_size) for c in crops], axis=0)
        t1 = time.perf_counter()
        logits = self._sess.run(None, {self._in_name: batch})[0]
        t2 = time.perf_counter()
        probs = softmax(np.asarray(logits, dtype=np.float32))
        self.last_timing = {"preprocess_ms": (t1 - t0) * 1000.0,
                            "dpu_ms": (t2 - t1) * 1000.0, "n": len(crops)}
        out = []
        for p in probs:
            i = int(np.argmax(p))
            out.append({
                "label": self.class_names[i],
                "confidence": float(p[i]),
                "all_probs": {self.class_names[j]: round(float(p[j]), 4)
                              for j in range(len(self.class_names))},
            })
        return out

    def classify_crop(self, crop_bgr: np.ndarray) -> Dict[str, Any]:
        return self.classify_batch([crop_bgr])[0]


def list_onnx_models() -> List[Dict[str, str]]:
    """Finds .onnx files in <project>/models/**/ and data/models/**/."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found = []  # type: List[Dict[str, str]]
    for root in ("models", os.path.join("data", "models")):
        for p in sorted(glob.glob(os.path.join(base, root, "**", "*.onnx"), recursive=True)):
            d = os.path.dirname(p)
            found.append({"name": "{}/{}".format(os.path.basename(d), os.path.basename(p)),
                          "path": p})
    return found

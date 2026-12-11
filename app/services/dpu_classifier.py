"""Object classifier on the Kria DPU (Vitis AI 2.5 / VART).

Reuses everything in services/classifier.py that is not the model:
preprocess(), softmax(), crop_hand()/compute_crop_roi(), classify_hands()
and SlidingWindowTracker. Only how the network is run changes: instead of
PyTorch, the compiled .xmodel is run with `vart`.

classifier.py imports torch lazily, so torch is NOT
needed on the Kria.

Requirements on the Kria:
  * the DPU B4096 app loaded:
        sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
    (the xmodel is compiled for B4096; it hangs on kv260-smartcam / B3136)
  * the `xir` and `vart` modules (shipped with the system Vitis AI 2.5 runtime;
    xdputil uses them from /usr/bin/python3)

Uso:
    from services.dpu_classifier import DPUObjectClassifier
    clf = DPUObjectClassifier()
    clf.load_model("compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel")
    result = clf.classify_hands(frame_bgr, hands)   # same as ObjectClassifier
"""
import glob
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List

import cv2
import numpy as np

from services.classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NO_OBJECT_CLASS,
    ObjectClassifier,
    SlidingWindowTracker,  # noqa: F401  (re-exported for convenience)
    preprocess,
    softmax,
)

logger = logging.getLogger("perf.dpu_classifier")

# Fast preprocessing: FAST_PREPROCESS=0 disables it (original path).
FAST_PREPROCESS = os.environ.get("FAST_PREPROCESS", "1").strip() != "0"


def _build_lut(in_scale):
    """uint8 -> int8 table per RGB channel. Same operations as preprocess() + the quantization of
    DPUObjectClassifier._forward, applied to every possible value 0..255. It is stored as the BITS of the
    int8 inside a uint8 table of shape (1, 256, 3), which is what cv2.LUT accepts."""
    v = np.arange(256, dtype=np.uint8)
    img = np.repeat(v[:, None], 3, axis=1)[None]                       # (1, 256, 3), HWC layout
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    q = np.clip(np.rint(img * in_scale), -128, 127).astype(np.int8)
    return np.ascontiguousarray(q[0].view(np.uint8).reshape(1, 256, 3))


def preprocess_q(image_bgr, image_size, lut):
    """Like preprocess() + quantization, but in uint8 until the table is applied.
    Returns int8 NHWC (1, S, S, 3), ready for the DPU. The geometry (short side -> 255 and
    center crop) must match preprocess() in services/classifier.py."""
    h, w = image_bgr.shape[:2]
    short_side_target = 255
    if h < w:
        new_h, new_w = short_side_target, int(w * short_side_target / h)
    else:
        new_h, new_w = int(h * short_side_target / w), short_side_target
    img = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    y0 = (new_h - image_size) // 2
    x0 = (new_w - image_size) // 2
    img = img[y0: y0 + image_size, x0: x0 + image_size]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.LUT(img, lut).view(np.int8)[np.newaxis]


def _fast_selfcheck(image_size, in_scale, lut):
    """The fast path must give EXACTLY the same int8 values as the original (at several sizes)."""
    rng = np.random.default_rng(1)
    for hw in ((317, 289), (250, 410), (224, 224), (300, 300)):
        c = rng.integers(0, 256, hw + (3,), dtype=np.uint8)
        x = np.transpose(preprocess(c, image_size), (0, 2, 3, 1))
        ref = np.clip(np.rint(x * in_scale), -128, 127).astype(np.int8)
        got = preprocess_q(c, image_size, lut)
        if got.shape != ref.shape or not np.array_equal(got, ref):
            return False
    return True


class DPUObjectClassifier(ObjectClassifier):
    """Same interface as ObjectClassifier, running the model on the DPU."""

    def __init__(self):
        super().__init__(device="dpu")
        self._runner = None
        self._graph = None      # the runner points into graph memory: it must be kept alive
        self._subgraphs = None
        self._in_scale = 1.0
        self._out_scale = 1.0
        self._in_dims = None
        self._out_dims = None
        self.last_timing = {}  # type: Dict[str, float]
        # The web UI can switch models (select_model) while the video thread
        # is classifying: this lock avoids using a half-released runner.
        self._lock = threading.RLock()
        self._calib = None  # (scale, bias) per class; see calibrate_logits.py
        self._lut = None            # fast preprocessing (see preprocess_q)
        self._lut_scale = None
        self._fast_ok = False

    # -- carga ---------------------------------------------------------------

    def load_model(self, model_path: str) -> None:
        with self._lock:
            self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        import vart
        import xir

        # Release the previous model BEFORE loading another: first the runner and
        # then the graph it points to.
        self.model = None
        self._runner = None
        self._subgraphs = None
        self._graph = None

        graph = xir.Graph.deserialize(model_path)
        subgraphs = graph.get_root_subgraph().toposort_child_subgraph()
        dpu_sgs = [
            s for s in subgraphs
            if s.has_attr("device") and s.get_attr("device").upper() == "DPU"
        ]
        if not dpu_sgs:
            raise RuntimeError("The xmodel contains no DPU subgraph: %s" % model_path)
        if len(dpu_sgs) > 1:
            logger.warning("The xmodel has %d DPU subgraphs; using only the first one. "
                           "Check the compilation.", len(dpu_sgs))

        # IMPORTANT: the runner keeps pointers to the subgraph, which belongs to the
        # graph. If `graph` stays a local variable, Python frees it when
        # load_model() returns and the first later inference reads freed
        # memory (segmentation fault inside execute_async). They are stored
        # in self so they live as long as the classifier.
        self._graph = graph
        self._subgraphs = subgraphs
        self._runner = vart.Runner.create_runner(dpu_sgs[0], "run")
        in_t = self._runner.get_input_tensors()[0]
        out_t = self._runner.get_output_tensors()[0]
        self._in_dims = tuple(in_t.dims)    # NHWC, e.g. (1, 224, 224, 3)
        self._out_dims = tuple(out_t.dims)  # e.g. (1, num_classes)
        self._in_scale = float(2 ** in_t.get_attr("fix_point"))
        self._out_scale = 1.0 / float(2 ** out_t.get_attr("fix_point"))

        meta = self._load_meta(model_path)
        self.class_names = meta["class_names"]
        self._calib = self._load_calibration(model_path, self.class_names)
        # The real input size is dictated by the xmodel
        self.image_size = int(self._in_dims[1])
        if meta.get("image_size") and int(meta["image_size"]) != self.image_size:
            logger.warning("image_size in meta.json (%s) != xmodel input (%d)",
                           meta["image_size"], self.image_size)
        self._check_output_dims(subgraphs, dpu_sgs)

        self.model = self._runner  # marks is_loaded == True
        self.model_path = model_path
        print("[DPUClassifier] Loaded {} (in={}, out={}, classes={})".format(
            model_path, self._in_dims, self._out_dims, self.class_names))
        self._warmup()

    def _check_output_dims(self, subgraphs, dpu_sgs) -> None:
        """The DPU output must be one vector per class (the split network overrides this)."""
        if self._out_dims[-1] != len(self.class_names):
            n_cpu = len(subgraphs) - len(dpu_sgs)
            raise RuntimeError(
                "The DPU subgraph output has dims %s, not %d classes (meta.json). "
                "This xmodel has %d CPU subgraph(s) that dpu_classifier.py does NOT "
                "run (it only runs the DPU). See dpu/inspect_xmodel.py to find which "
                "operators fell back to the CPU and must be run too."
                % (self._out_dims, len(self.class_names), n_cpu))

    @staticmethod
    def _load_calibration(model_path: str, class_names: List[str]):
        """Reads calibration.json next to the .xmodel (written by calibrate_logits.py):
        logits' = logits * scale + bias, per class. CALIBRATION=0 disables it."""
        if os.environ.get("CALIBRATION", "1").strip() == "0":
            print("[DPUClassifier] Calibration DISABLED (CALIBRATION=0)")
            return None
        path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "calibration.json")
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            c = json.load(f)
        if c.get("classes") != list(class_names):
            logger.warning("calibration.json ignored: classes %s != %s",
                           c.get("classes"), class_names)
            return None
        scale = np.asarray(c["scale"], dtype=np.float32)
        bias = np.asarray(c["bias"], dtype=np.float32)
        print("[DPUClassifier] Calibration loaded: scale=%s bias=%s"
              % (np.round(scale, 2).tolist(), np.round(bias, 2).tolist()))
        return scale, bias

    @staticmethod
    def _load_meta(model_path: str) -> Dict[str, Any]:
        d = os.path.dirname(os.path.abspath(model_path))
        meta_path = os.path.join(d, "meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                return json.load(f)
        names_path = os.path.join(d, "class_names.json")
        if os.path.isfile(names_path):
            with open(names_path) as f:
                return {"class_names": json.load(f)}
        raise FileNotFoundError("Missing meta.json (or class_names.json) next to %s" % model_path)

    def _warmup(self, n_runs: int = 3) -> None:
        if not self.is_loaded:
            return
        s = self.image_size
        dummy = np.zeros((1, 3, s, s), dtype=np.float32)
        t0 = time.time()
        for _ in range(n_runs):
            self._forward(dummy)
        print("[DPUClassifier] Warmup %d runs: %.0f ms" % (n_runs, (time.time() - t0) * 1000))

    # -- inferencia ----------------------------------------------------------

    def _forward(self, batch_nchw: np.ndarray) -> np.ndarray:
        """float32 NCHW batch (already normalized) -> float32 logits [N, C]."""
        if batch_nchw.dtype == np.int8:  # fast path: already quantized and NHWC
            x_q = batch_nchw
        else:
            x = np.transpose(batch_nchw, (0, 2, 3, 1))  # the DPU expects NHWC
            x_q = np.clip(np.rint(x * self._in_scale), -128, 127).astype(np.int8)

        nb = self._in_dims[0]
        results = []
        for i in range(0, x_q.shape[0], nb):
            chunk = x_q[i:i + nb]
            n_real = chunk.shape[0]
            if n_real < nb:  # pad up to the xmodel batch size
                pad = np.zeros((nb - n_real,) + chunk.shape[1:], dtype=np.int8)
                chunk = np.concatenate([chunk, pad], axis=0)
            inp = np.ascontiguousarray(chunk)
            out = np.empty(self._out_dims, dtype=np.int8)
            job = self._runner.execute_async([inp], [out])
            self._runner.wait(job)
            results.append(out[:n_real].astype(np.float32) * self._out_scale)
        logits = np.concatenate(results, axis=0)
        if self._calib is not None:
            logits = logits * self._calib[0] + self._calib[1]
        return logits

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
        if FAST_PREPROCESS and self._lut_scale != self._in_scale:
            self._lut = _build_lut(self._in_scale)
            self._lut_scale = self._in_scale
            self._fast_ok = _fast_selfcheck(self.image_size, self._in_scale, self._lut)
            print("[DPUClassifier] Fast uint8->int8 preprocessing: %s" % (
                "ACTIVE (identical to the original)" if self._fast_ok
                else "DISABLED (does not match preprocess(); using the original path)"))
        if FAST_PREPROCESS and self._fast_ok:
            batch = np.concatenate([preprocess_q(c, self.image_size, self._lut) for c in crops], axis=0)
        else:
            batch = np.concatenate([preprocess(c, self.image_size) for c in crops], axis=0)
        t1 = time.perf_counter()
        logits = self._forward(batch)
        t2 = time.perf_counter()
        probs = softmax(logits)
        self.last_timing = {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "dpu_ms": (t2 - t1) * 1000.0,
            "n": len(crops),
        }
        logger.debug("[DPUClassifier] batch=%d preprocess=%.1fms dpu=%.1fms",
                     len(crops), self.last_timing["preprocess_ms"], self.last_timing["dpu_ms"])

        results = []
        for p in probs:
            idx = int(np.argmax(p))
            results.append({
                "label": self.class_names[idx],
                "confidence": float(p[idx]),
                "all_probs": {self.class_names[j]: round(float(p[j]), 4)
                              for j in range(len(self.class_names))},
            })
        return results

    def classify_crop(self, crop_bgr: np.ndarray) -> Dict[str, Any]:
        return self.classify_batch([crop_bgr])[0]

def list_dpu_models() -> List[Dict[str, str]]:
    """Finds the compiled .xmodel files in <project>/compiled/**/ (and data/models/**/).

    Same format as classifier.list_available_models(): a list of
    {"name": ..., "path": ...}. Only those with a meta.json next to them
    are listed (DPUObjectClassifier needs it to know the classes).
    """
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found = []  # type: List[Dict[str, str]]
    for root in ("compiled", os.path.join("data", "models")):
        pattern = os.path.join(base, root, "**", "*.xmodel")
        for p in sorted(glob.glob(pattern, recursive=True)):
            d = os.path.dirname(p)
            if not (os.path.isfile(os.path.join(d, "meta.json"))
                    or os.path.isfile(os.path.join(d, "class_names.json"))):
                continue
            found.append({
                "name": "{}/{}".format(os.path.basename(d), os.path.basename(p)),
                "path": p,
            })
    return found

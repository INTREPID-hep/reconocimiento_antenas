"""Object classifier service.

Loads TorchScript or native PyTorch checkpoint models from
``data/models/``, preprocesses hand crops, runs inference and applies a
sliding-window post-processing rule to produce a robust detection across
frames.

Compatible with Jetson Orin (JetPack 6.1, Python 3.10, PyTorch 2.5).
"""

import glob
import json
import logging
import os
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("perf.classifier")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "data", "models")
GLOBAL_CLASS_NAMES_PATH = os.path.join(BASE_DIR, "data", "class_names.json")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NO_OBJECT_CLASS = "E"  # Category meaning "empty hand / no object"

# ROI parameters — must match compute_hand_object_roi() used during training
ROI_SCALE = 2.2               # multiplier applied to the whole crop side
ROI_SHIFT_ALONG_PALM = 0.35   # shift centre toward fingers (fraction of bbox)
ROI_MIN_BOX_FRAC = 0.15       # minimum box side as fraction of image
ROI_RADIAL_MULT = 2.4         # radial-extent → side multiplier

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def preprocess(image_bgr: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Resize short side → 255 px, center-crop ``image_size``, normalise.

    Returns float32 ``[1, 3, H, W]`` in RGB.
    """
    h, w = image_bgr.shape[:2]
    short_side_target = 255  # must match training eval transforms
    if h < w:
        new_h, new_w = short_side_target, int(w * short_side_target / h)
    else:
        new_h, new_w = int(h * short_side_target / w), short_side_target
    img = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    y0 = (new_h - image_size) // 2
    x0 = (new_w - image_size) // 2
    img = img[y0 : y0 + image_size, x0 : x0 + image_size]

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = np.transpose(img, (2, 0, 1))[np.newaxis]
    return np.ascontiguousarray(img)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------


def list_available_models() -> List[Dict[str, str]]:
    """Scan ``data/models/`` for loadable model files.

    Returns a list of dicts with keys ``name`` (human-readable) and ``path``
    (absolute path to the model file).

    Discovers both ``*_torch110.torchscript`` (TorchScript re-exported for
    PyTorch ≤ 1.10) **and** ``best.pt`` (native PyTorch checkpoints).
    """
    models: List[Dict[str, str]] = []

    # 1. TorchScript models (re-exported for PyTorch 1.10 compat)
    ts_pattern = os.path.join(MODELS_DIR, "**", "*_torch110.torchscript")
    for p in sorted(glob.glob(ts_pattern, recursive=True)):
        parent = os.path.basename(os.path.dirname(p))
        fname = os.path.basename(p)
        models.append({"name": "{}/{}".format(parent, fname), "path": p})

    # 2. Native PyTorch checkpoints (best.pt)
    pt_pattern = os.path.join(MODELS_DIR, "**", "best.pt")
    for p in sorted(glob.glob(pt_pattern, recursive=True)):
        parent = os.path.basename(os.path.dirname(p))
        fname = os.path.basename(p)
        models.append({"name": "{}/{}".format(parent, fname), "path": p})

    return models


def _load_class_names(model_path: str) -> List[str]:
    """Load ``class_names.json`` from model dir, falling back to global."""
    model_dir = os.path.dirname(model_path)
    local = os.path.join(model_dir, "class_names.json")
    path = local if os.path.isfile(local) else GLOBAL_CLASS_NAMES_PATH
    with open(path, "r") as f:
        return json.load(f)


def _load_image_size(model_path: str) -> int:
    """Read ``image_size`` from ``training_config.json`` next to the model."""
    cfg_path = os.path.join(os.path.dirname(model_path), "training_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        return int(cfg.get("args", {}).get("image_size", 224))
    return 224


# ---------------------------------------------------------------------------
# Native PyTorch checkpoint loading (.pt)
# ---------------------------------------------------------------------------

# Maps model name (from training_config / checkpoint) to
# (torchvision factory name, head_style).
# head_style: "linear_last" → model.classifier[-1] is the Linear
#             "linear_attr" → model.fc is the Linear
_TORCHVISION_REGISTRY: Dict[str, Tuple[str, str]] = {
    "mobilenet_v3_small": ("mobilenet_v3_small", "linear_last"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "linear_last"),
    "efficientnet_b0":    ("efficientnet_b0",    "linear_last"),
    "efficientnet_v2_s":  ("efficientnet_v2_s",  "linear_last"),
    "convnext_tiny":      ("convnext_tiny",      "linear_last"),
    "convnext_small":     ("convnext_small",     "linear_last"),
    "resnet18":           ("resnet18",           "linear_attr"),
    "resnet50":           ("resnet50",           "linear_attr"),
}


def _build_model_from_checkpoint(
    checkpoint_path: str,
    device: "torch.device",
) -> Tuple["torch.nn.Module", List[str], int]:
    """Reconstruct a torchvision model from a native ``.pt`` checkpoint.

    The checkpoint dict is expected to contain at least:

    * ``model_name``       – architecture key (e.g. ``convnext_small``)
    * ``model_state_dict`` – the ``state_dict()``
    * ``class_names``      – list of class labels
    * ``args``             – training arguments (must include ``head``)

    Returns ``(model, class_names, image_size)``.
    """
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_name = ckpt["model_name"]
    state_dict = ckpt["model_state_dict"]
    class_names = ckpt.get("class_names", [])
    args = ckpt.get("args", {})
    if not isinstance(args, dict):          # handle argparse.Namespace
        args = vars(args)
    num_classes = len(class_names)
    head_type = args.get("head", "linear")
    dropout = float(args.get("dropout", 0.0))
    image_size = int(args.get("image_size", 224))

    if model_name not in _TORCHVISION_REGISTRY:
        raise ValueError(
            "Unknown architecture '{}'. Supported: {}".format(
                model_name, list(_TORCHVISION_REGISTRY.keys())
            )
        )

    factory_name, head_style = _TORCHVISION_REGISTRY[model_name]
    factory_fn = getattr(tv_models, factory_name)
    model = factory_fn(weights=None)

    # ---- Replace the classifier head to match training config ----
    if head_style == "linear_last":
        in_features = model.classifier[-1].in_features
        if head_type == "mlp":
            # MLP replaces the final Linear with a sub-Sequential
            model.classifier[-1] = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )
        else:  # "linear" (default)
            # Training code inserts Dropout *before* the last Linear as a
            # separate module in the flat Sequential (not a sub-Sequential).
            modules = list(model.classifier.children())
            modules[-1] = nn.Linear(in_features, num_classes)
            modules.insert(len(modules) - 1, nn.Dropout(dropout))
            model.classifier = nn.Sequential(*modules)
    elif head_style == "linear_attr":
        in_features = model.fc.in_features
        if head_type == "mlp":
            model.fc = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )
        else:
            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )

    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    return model, class_names, image_size


# ---------------------------------------------------------------------------
# Hand crop extraction
# ---------------------------------------------------------------------------


def compute_crop_roi(
    frame_shape: tuple,
    landmarks: List[Tuple[float, float, float]],
) -> Optional[Tuple[int, int, int, int]]:
    """Compute ``(x1, y1, x2, y2)`` for the hand+object ROI.

    Same algorithm as ``crop_hand()`` but returns pixel coordinates
    instead of the cropped image.  Returns ``None`` when the ROI would
    be degenerate or the landmarks are invalid.
    """
    if not landmarks or len(landmarks) < 21:
        return None

    H, W = frame_shape[:2]

    # 1. Landmarks to pixels, clipped
    pts = np.array(
        [[lm[0] * W, lm[1] * H] for lm in landmarks], dtype=np.float32
    )
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

    # 2. Bounding-box geometry
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    bbox_w = max(1.0, float(x_max - x_min))
    bbox_h = max(1.0, float(y_max - y_min))
    bbox_center = np.array(
        [(x_min + x_max) * 0.5, (y_min + y_max) * 0.5], dtype=np.float32
    )

    # 3. Palm direction (wrist=0, MCPs=5,9,13,17)
    wrist = pts[0]
    mcp_center = pts[[5, 9, 13, 17]].mean(axis=0)
    palm_vec = mcp_center - wrist
    palm_norm = float(np.linalg.norm(palm_vec))
    if palm_norm < 1e-6:
        palm_dir = np.array([0.0, -1.0], dtype=np.float32)
    else:
        palm_dir = palm_vec / palm_norm

    # 4. Radial extent from bbox centre
    radial_extent = float(
        np.max(np.linalg.norm(pts - bbox_center[None, :], axis=1))
    )

    # 5. Crop side
    side = max(bbox_w, bbox_h, radial_extent * ROI_RADIAL_MULT)
    side *= ROI_SCALE
    side = max(side, min(W, H) * ROI_MIN_BOX_FRAC)

    # 6. Shift centre toward fingers
    shifted_center = (
        bbox_center
        + palm_dir * max(bbox_w, bbox_h) * ROI_SHIFT_ALONG_PALM
    )
    half_side = side * 0.5

    x1 = int(round(float(shifted_center[0]) - half_side))
    y1 = int(round(float(shifted_center[1]) - half_side))
    x2 = int(round(float(shifted_center[0]) + half_side))
    y2 = int(round(float(shifted_center[1]) + half_side))

    # Clamp to image borders
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(W, x2)
    y2 = min(H, y2)

    # Fallback if degenerate
    if x2 <= x1 or y2 <= y1:
        fallback_side = max(64.0, min(W, H) * 0.2)
        cx, cy = float(bbox_center[0]), float(bbox_center[1])
        x1 = max(0, int(round(cx - fallback_side / 2)))
        y1 = max(0, int(round(cy - fallback_side / 2)))
        x2 = min(W, int(round(cx + fallback_side / 2)))
        y2 = min(H, int(round(cy + fallback_side / 2)))

    if x2 - x1 < 10 or y2 - y1 < 10:
        return None

    return (x1, y1, x2, y2)


def crop_hand(
    frame_bgr: np.ndarray,
    landmarks: List[Tuple[float, float, float]],
) -> Optional[np.ndarray]:
    """Extract an axis-aligned ROI covering the hand and held object.

    Delegates to ``compute_crop_roi()`` for the coordinate computation
    and returns the cropped image region.
    """
    roi = compute_crop_roi(frame_bgr.shape, landmarks)
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    return frame_bgr[y1:y2, x1:x2].copy()


# ---------------------------------------------------------------------------
# ObjectClassifier — wraps a single TorchScript model
# ---------------------------------------------------------------------------


class ObjectClassifier:
    """Load / swap TorchScript models and classify hand crops."""

    def __init__(self, device: str = "cpu"):
        self.device_name = device
        self.model = None
        self.class_names: List[str] = []
        self.image_size: int = 224
        self.model_path: Optional[str] = None
        self._torch = None  # lazy import

    # -- model management ---------------------------------------------------

    def load_model(self, model_path: str) -> None:
        """Load (or hot-swap) a model.

        Supports TorchScript (``.torchscript``) and native PyTorch
        checkpoint (``.pt``) files.
        """
        import torch

        self._torch = torch
        device = torch.device(
            self.device_name if torch.cuda.is_available() else "cpu"
        )

        if model_path.endswith(".pt"):
            self.model, self.class_names, self.image_size = (
                _build_model_from_checkpoint(model_path, device)
            )
        else:
            self.model = torch.jit.load(model_path, map_location=device)
            self.model.eval()
            self.class_names = _load_class_names(model_path)
            self.image_size = _load_image_size(model_path)

        self.device = device
        self.model_path = model_path
        print(
            "[Classifier] Loaded {} on {} (classes={}, size={})".format(
                model_path, device, self.class_names, self.image_size
            )
        )
        self._warmup()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    # -- warmup -------------------------------------------------------------

    def _warmup(self, n_runs: int = 3) -> None:
        """Run dummy inferences to trigger all lazy initialisations.

        This pays the cost of CUDA context setup, JIT kernel compilation,
        and memory allocation at load time rather than on the first real
        frame, which would otherwise cause a multi-second freeze.
        """
        if not self.is_loaded:
            return
        torch = self._torch
        s = self.image_size
        print("[Classifier] Warming up (%d forward passes, size=%d)…" % (n_runs, s))
        t0 = time.time()
        dummy = torch.zeros((1, 3, s, s), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for _ in range(n_runs):
                self.model(dummy)
        # Synchronise if on CUDA so the warmup is truly complete
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = (time.time() - t0) * 1000.0
        print("[Classifier] Warmup done in %.0f ms" % dt)

    # -- inference ----------------------------------------------------------

    def classify_crop(self, crop_bgr: np.ndarray) -> Dict[str, Any]:
        """Classify a single BGR crop.

        Returns ``{"label": str, "confidence": float, "all_probs": {…}}``.
        """
        if not self.is_loaded:
            return {"label": NO_OBJECT_CLASS, "confidence": 1.0, "all_probs": {}}

        torch = self._torch
        inp = preprocess(crop_bgr, self.image_size)
        with torch.no_grad():
            tensor = torch.from_numpy(inp).to(self.device)
            logits = self.model(tensor).cpu().numpy()

        probs = softmax(logits)[0]
        idx = int(np.argmax(probs))
        label = self.class_names[idx]
        confidence = float(probs[idx])
        all_probs = {
            self.class_names[i]: round(float(probs[i]), 4)
            for i in range(len(self.class_names))
        }
        return {"label": label, "confidence": confidence, "all_probs": all_probs}

    # -- batch inference ----------------------------------------------------

    def classify_batch(
        self,
        crops: List[np.ndarray],
    ) -> List[Dict[str, Any]]:
        """Classify a list of BGR crops in a single forward pass.

        Returns a list of ``{"label", "confidence", "all_probs"}`` dicts,
        one per crop.  If the model is not loaded every crop gets class ``E``.
        """
        if not crops:
            return []

        if not self.is_loaded:
            return [
                {"label": NO_OBJECT_CLASS, "confidence": 1.0, "all_probs": {}}
                for _ in crops
            ]

        torch = self._torch

        # Build a single [N, 3, H, W] tensor
        t_pre = time.perf_counter()
        arrays = [preprocess(c, self.image_size) for c in crops]  # each [1,3,H,W]
        batch_np = np.concatenate(arrays, axis=0)  # [N, 3, H, W]
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        t_fwd = time.perf_counter()
        with torch.no_grad():
            tensor = torch.from_numpy(batch_np).to(self.device)
            logits = self.model(tensor).cpu().numpy()  # [N, C]
        forward_ms = (time.perf_counter() - t_fwd) * 1000.0

        t_post = time.perf_counter()
        probs = softmax(logits)  # [N, C]

        logger.debug(
            "[Classifier] batch=%d  preprocess=%.1fms  forward=%.1fms",
            len(crops), preprocess_ms, forward_ms,
        )

        results = []  # type: List[Dict[str, Any]]
        for i in range(len(crops)):
            p = probs[i]
            idx = int(np.argmax(p))
            label = self.class_names[idx]
            confidence = float(p[idx])
            all_probs = {
                self.class_names[j]: round(float(p[j]), 4)
                for j in range(len(self.class_names))
            }
            results.append(
                {"label": label, "confidence": confidence, "all_probs": all_probs}
            )
        return results

    # -- multi-hand frame-level decision ------------------------------------

    def classify_hands(
        self,
        frame_bgr: np.ndarray,
        hands: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Classify all detected hands in a frame and produce a single winner.

        Rules
        -----
        * Each hand crop is classified independently.
        * If **all** labels are ``E`` → frame winner is ``E``.
        * If **any** label is non-``E`` → the non-``E`` label with highest
          confidence wins (there should be only one object).

        Returns
        -------
        ``{"frame_label": str, "frame_confidence": float,
           "per_hand": [{"label", "confidence", "all_probs"}, …],
           "inference_ms": float}``
        """
        if not hands or not self.is_loaded:
            return {
                "frame_label": NO_OBJECT_CLASS,
                "frame_confidence": 1.0,
                "per_hand": [],
                "inference_ms": 0.0,
            }

        t0 = time.time()
        per_hand: List[Dict[str, Any]] = []

        for hand in hands:
            landmarks = hand.get("landmarks", [])
            crop = crop_hand(frame_bgr, landmarks)
            if crop is None:
                per_hand.append(
                    {"label": NO_OBJECT_CLASS, "confidence": 1.0, "all_probs": {}}
                )
                continue
            result = self.classify_crop(crop)
            per_hand.append(result)

        # Frame-level decision
        non_e = [r for r in per_hand if r["label"] != NO_OBJECT_CLASS]
        if non_e:
            # Pick the non-E with highest confidence
            winner = max(non_e, key=lambda r: r["confidence"])
            frame_label = winner["label"]
            frame_confidence = winner["confidence"]
        else:
            frame_label = NO_OBJECT_CLASS
            frame_confidence = max(
                (r["confidence"] for r in per_hand), default=1.0
            )

        dt = (time.time() - t0) * 1000.0
        return {
            "frame_label": frame_label,
            "frame_confidence": round(frame_confidence, 4),
            "per_hand": per_hand,
            "inference_ms": round(dt, 2),
        }


# ---------------------------------------------------------------------------
# SlidingWindowTracker — temporal consistency
# ---------------------------------------------------------------------------


class SlidingWindowTracker:
    """Maintains a sliding window over frame-level labels and enforces a
    consistency rule before changing the confirmed category.

    Parameters
    ----------
    window_size:
        Number of recent frames to consider (default 10).
    threshold:
        Fraction of frames that must agree (default 0.5 → >50 %).
    """

    def __init__(self, window_size: int = 8, threshold: float = 0.5):
        self.window_size = window_size
        self.threshold = threshold
        self._history: Deque[str] = deque(maxlen=window_size)
        self.confirmed_label: str = NO_OBJECT_CLASS

    def update(self, frame_label: str) -> str:
        """Push a new frame label and return the confirmed category."""
        self._history.append(frame_label)

        # Count occurrences of each label
        counts: Dict[str, int] = {}
        for lbl in self._history:
            counts[lbl] = counts.get(lbl, 0) + 1

        n = len(self._history)
        # Check if any label exceeds threshold
        best_label = None
        best_count = 0
        for lbl, cnt in counts.items():
            if cnt > best_count:
                best_count = cnt
                best_label = lbl

        if best_label is not None and best_count / n > self.threshold:
            self.confirmed_label = best_label
        else:
            # No category is consistent enough
            self.confirmed_label = NO_OBJECT_CLASS

        return self.confirmed_label

    def reset(self) -> None:
        self._history.clear()
        self.confirmed_label = NO_OBJECT_CLASS

    @property
    def history(self) -> List[str]:
        return list(self._history)

"""Unified pipeline: single camera, three processing modes.

Modes:
  - ``raw``       : camera feed only (no processing).
  - ``landmarks`` : camera + MediaPipe hand landmarks + gesture heuristics.
  - ``detection`` : camera + landmarks + batched TorchScript classifier +
                    sliding window.

Detection batch flow:
  1. Each frame goes through MediaPipe to detect hands and extract crops.
  2. Crops are accumulated in a buffer.
  3. When the buffer reaches ``batch_size`` crops, they are classified in a
     single forward pass through the TorchScript model.
  4. The batch result (one label per crop) is fed into a ``SlidingWindowTracker``
     to enforce temporal consistency before confirming a category.

Runs as a single background thread, reads from one ``CameraReader``, and
exposes the latest JPEG frame and JSON status for the web layer.
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from services.camera import CameraReader
from services.classifier import (
    NO_OBJECT_CLASS,
    ObjectClassifier,
    SlidingWindowTracker,
    compute_crop_roi,
    list_available_models,
)
from services.mediapipe_hands import HandTracker
from services.perf_logger import FrameTimer

logger = logging.getLogger("perf.pipeline")

# Valid modes
MODES = ("raw", "landmarks", "detection")


class UnifiedWorker:
    """Single background worker that drives the camera and processes frames
    according to the currently selected *mode*."""

    def __init__(self, settings: Any):
        self.settings = settings

        # -- shared camera --------------------------------------------------
        self.camera = CameraReader(
            camera_index=settings.camera_index,
            width=settings.frame_width,
            height=settings.frame_height,
            source=getattr(settings, "camera_source", ""),
        )

        # -- MediaPipe hand tracker (used by landmarks & detection) ---------
        self.tracker = HandTracker(
            max_num_hands=settings.max_num_hands,
            model_complexity=settings.model_complexity,
            min_detection_confidence=settings.min_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
            draw_landmarks=settings.draw_landmarks,
            discovery_period=getattr(settings, "hand_discovery_period", 0.0),
        )

        # -- Object classifier (used by detection mode) ---------------------
        self.backend = getattr(settings, "classifier_backend", "torch")
        if self.backend == "dpu":
            # Kria: the model (.xmodel) runs on the DPU with VART
            from services.dpu_classifier import DPUObjectClassifier
            self.classifier = DPUObjectClassifier()
        elif self.backend == "onnx":
            # Models that do not fit on the DPU (EfficientNetV2...): ONNX Runtime on the CPU
            from services.onnx_classifier import ONNXObjectClassifier
            self.classifier = ONNXObjectClassifier()
        elif self.backend == "split_dpu":
            # Split network: extractor on the DPU (xmodel) and head on the CPU (numpy)
            from services.split_dpu_classifier import SplitDPUObjectClassifier
            self.classifier = SplitDPUObjectClassifier()
        elif self.backend == "split_dpu_fpga":
            # Split network: extractor on the DPU and head on the FPGA (same bitstream, via registers)
            from services.split_dpu_fpga_classifier import SplitDPUFPGAObjectClassifier
            self.classifier = SplitDPUFPGAObjectClassifier()
        elif self.backend == "split":
            # Split network: extractor on the CPU (ONNX) and head on the FPGA (head_server.py)
            from services.split_classifier import SplitObjectClassifier
            self.classifier = SplitObjectClassifier()
        else:
            self.classifier = ObjectClassifier(device=settings.classifier_device)
        self.window_tracker = SlidingWindowTracker(
            window_size=settings.window_size,
            threshold=settings.window_threshold,
        )

        # -- Batch crop buffer ----------------------------------------------
        self.batch_size = settings.batch_size
        self._all_hands = bool(getattr(settings, "classify_all_hands", False))
        # crops per batch: all the hands of one frame, or BATCH_SIZE crops accumulated over frames
        self._flush_at = 1 if self._all_hands else self.batch_size
        self._buffer_cap = max(1, settings.max_num_hands) if self._all_hands else self.batch_size
        self.empty_min_conf = float(getattr(settings, "empty_min_conf", 0.0))
        self._crop_buffer: List[Any] = []       # list of BGR ndarrays
        self._batch_per_hand: List[Dict] = []   # latest batch results
        self._batch_frame_label = NO_OBJECT_CLASS
        self._batch_frame_confidence = 0.0
        self._batch_inference_ms = 0.0

        # -- classification in a separate thread (slow CPU: do not block the video) --
        self._async = bool(getattr(settings, "async_classify", False))
        self._state_lock = threading.Lock()      # window_tracker + _batch_*
        self._job_cv = threading.Condition()
        self._job: Optional[List[Any]] = None    # last pending batch (the newest wins)
        self._cls_thread: Optional[threading.Thread] = None
        # -- video decoupled from detection ------------------------------------
        # MediaPipe takes ~100-230 ms on the Kria. With DECOUPLE_VIDEO the video is
        # published at camera speed and detection runs in another thread; the
        # landmarks/labels are drawn with the latest available result.
        self._decouple = bool(getattr(settings, "decouple_video", False))
        self._det_thread: Optional[threading.Thread] = None
        self._det_last_id = -1
        self._det_overlay: Optional[Dict[str, Any]] = None
        self._det_seq = 0
        # tracking of the landmarks between detections (LK optical flow)
        self._trk_frames: List[Any] = []     # (frame_id, small gray image) of the latest frames
        self._trk_seq = -1
        self._trk_pts: List[Any] = []        # one (21, 2) array per hand, in pixels of the small gray image
        self._trk_hands: List[Dict[str, Any]] = []   # labels/gestures of each hand
        self._trk_prev = None
        self._det_fps_times: List[float] = []
        self._disp_fps = 0.0
        if self._decouple:
            self.tracker.draw_landmarks = False      # _display_detection draws them

        # "Clean" JPEG and crop JPEG only if someone is watching them
        self._clean_req_ts = 0.0
        self._crop_req_ts = 0.0
        self._main_req_ts = 0.0

        # -- labeled crop capture (to measure and retrain) -------
        self._cap_lock = threading.Lock()
        self._cap = {"label": None, "start": 0.0, "until": 0.0, "session": "", "n": 0}
        self._cap_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "crops_live")

        # -- mode -----------------------------------------------------------
        self._mode: str = "detection"  # default

        # -- pause / loading state ------------------------------------------
        self._paused: bool = False
        self._model_loading: bool = False
        self._draw_crop_box: bool = False
        self._black_jpeg: Optional[bytes] = None  # cached 1×1 black JPEG

        # -- thread control -------------------------------------------------
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()

        # -- outputs --------------------------------------------------------
        self.latest_jpeg: Optional[bytes] = None
        self.latest_crop_jpeg: Optional[bytes] = None
        self.latest_clean_jpeg: Optional[bytes] = None
        self.latest_status: Dict[str, Any] = self._empty_status()

        # -- internal -------------------------------------------------------
        self._last_processed_frame_id = -1
        self._fps_times: List[float] = []

        # -- performance timer (detection mode) -----------------------------
        self._frame_timer = FrameTimer(
            name="DetectionLoop",
            report_every=5.0,
            slow_threshold_ms=80.0,
        )

    # == public interface ===================================================

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError("Invalid mode %r, must be one of %s" % (mode, MODES))
        self._mode = mode
        # reset detection state when switching away from detection
        if mode != "detection":
            self._reset_detection_state(0.0)
            with self.lock:
                self.latest_crop_jpeg = None

    def start(self) -> None:
        if self.running:
            return
        self.camera.start()
        # Load default model from env (non-fatal if it fails)
        if not self.classifier.is_loaded:
            default_path = self.settings.default_model_path
            # Resolve relative paths against project root
            if default_path and not os.path.isabs(default_path):
                base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                default_path = os.path.join(base, default_path)
            if default_path and os.path.isfile(default_path):
                try:
                    self.classifier.load_model(default_path)
                except Exception as exc:
                    print("[UnifiedWorker] WARNING: could not load model %s: %s" % (default_path, exc))
                    print("[UnifiedWorker] Detection mode unavailable until a compatible model is loaded.")
            else:
                # Fallback: try first available model
                models = self.list_models()
                if models:
                    try:
                        self.classifier.load_model(models[0]["path"])
                    except Exception as exc:
                        print("[UnifiedWorker] WARNING: could not load model %s: %s" % (models[0]["path"], exc))
                else:
                    print("[UnifiedWorker] WARNING: no models found and DEFAULT_MODEL_PATH not set.")
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        if self._decouple:
            self._det_thread = threading.Thread(target=self._detect_loop, daemon=True)
            self._det_thread.start()
            print("[UnifiedWorker] Video decoupled from detection (DECOUPLE_VIDEO=1)")
        if self._async:
            self._cls_thread = threading.Thread(target=self._classify_loop, daemon=True)
            self._cls_thread.start()
            print("[UnifiedWorker] Classification in a separate thread (ASYNC_CLASSIFY=1)")

    def stop(self) -> None:
        self.running = False
        with self._job_cv:
            self._job_cv.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self._cls_thread is not None:
            self._cls_thread.join(timeout=2.0)
        if self._det_thread is not None:
            self._det_thread.join(timeout=2.0)
        self.camera.stop()

    def list_models(self) -> List[Dict[str, str]]:
        """Models available for the active backend (xmodel on the DPU, torch otherwise)."""
        if self.backend in ("dpu", "split_dpu", "split_dpu_fpga"):
            from services.dpu_classifier import list_dpu_models
            return list_dpu_models()
        if self.backend == "onnx":
            from services.onnx_classifier import list_onnx_models
            return list_onnx_models()
        if self.backend == "split":
            from services.split_classifier import list_split_models
            return list_split_models()
        return list_available_models()

    def select_model(self, model_path: str) -> None:
        """Hot-swap to a different model (includes warmup)."""
        self._model_loading = True
        try:
            self.classifier.load_model(model_path)
        except Exception as exc:
            print("[UnifiedWorker] ERROR loading model %s: %s" % (model_path, exc))
            raise
        finally:
            self._model_loading = False
        self._reset_detection_state(0.0)

    def _reset_detection_state(self, conf: float) -> None:
        with self._job_cv:
            self._job = None
        with self._state_lock:
            self.window_tracker.reset()
            self._crop_buffer.clear()
            self._batch_per_hand = []
            self._batch_frame_label = NO_OBJECT_CLASS
            self._batch_frame_confidence = conf
            self._batch_inference_ms = 0.0

    # -- pause / resume -----------------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            # Replace streams with a black frame immediately
            black = self._get_black_jpeg()
            with self.lock:
                self.latest_jpeg = black
                self.latest_crop_jpeg = black
                self.latest_clean_jpeg = black

    # -- crop box toggle ----------------------------------------------------

    @property
    def draw_crop_box(self) -> bool:
        return self._draw_crop_box

    def set_draw_crop_box(self, enabled: bool) -> None:
        self._draw_crop_box = enabled

    def _get_black_jpeg(self) -> bytes:
        """Return a small black JPEG (cached)."""
        if self._black_jpeg is None:
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            ok, enc = cv2.imencode(".jpg", black, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
            self._black_jpeg = enc.tobytes() if ok else b""
        return self._black_jpeg

    # -- labeled crop capture --------------------------------------

    def start_capture(self, label: str, delay: float = 3.0, duration: float = 30.0) -> None:
        """Saves the hand crops that go to the classifier, with label
        ``label`` as ground truth, for ``duration`` s starting after ``delay`` s.
        They end up in crops_live/<label>/<label>__<session>__fNNNNNN.jpg (same
        name format as the validation images)."""
        if label not in ("A", "B", "C", "D", "E"):
            raise ValueError("label must be A, B, C, D or E")
        now = time.time()
        with self._cap_lock:
            self._cap.update(
                label=label, start=now + delay, until=now + delay + duration,
                session="live" + time.strftime("%Y%m%d%H%M%S"), n=0)

    def stop_capture(self) -> None:
        with self._cap_lock:
            self._cap["label"] = None

    def capture_status(self) -> Dict[str, Any]:
        now = time.time()
        with self._cap_lock:
            c = dict(self._cap)
        if c["label"] is None:
            state, remaining = "stopped", 0.0
        elif now < c["start"]:
            state, remaining = "waiting", c["start"] - now
        else:
            state, remaining = "recording", max(0.0, c["until"] - now)
        counts = {}
        for lbl in ("A", "B", "C", "D", "E"):
            d = os.path.join(self._cap_dir, lbl)
            counts[lbl] = len(os.listdir(d)) if os.path.isdir(d) else 0
        return {"state": state, "label": c["label"], "remaining": round(remaining, 1),
                "counts": counts}

    def _save_capture(self, crops) -> None:
        c = self._cap
        label = c["label"]
        if label is None or not crops:
            return
        now = time.time()
        if now < c["start"]:
            return
        if now > c["until"]:
            with self._cap_lock:
                c["label"] = None
            return
        d = os.path.join(self._cap_dir, label)
        os.makedirs(d, exist_ok=True)
        for crop in crops:
            c["n"] += 1
            name = "%s__%s__f%06d.jpg" % (label, c["session"], c["n"])
            cv2.imwrite(os.path.join(d, name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    def get_latest_jpeg(self) -> Optional[bytes]:
        self._main_req_ts = time.time()
        with self.lock:
            return self.latest_jpeg

    def get_latest_clean_jpeg(self) -> Optional[bytes]:
        self._clean_req_ts = time.time()
        with self.lock:
            return self.latest_clean_jpeg

    def get_latest_crop_jpeg(self) -> Optional[bytes]:
        self._crop_req_ts = time.time()
        with self.lock:
            return self.latest_crop_jpeg

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            s = dict(self.latest_status)
            s["draw_crop_box"] = self._draw_crop_box
            return s

    # == internals ==========================================================

    def _empty_status(self) -> Dict[str, Any]:
        return {
            "ok": False,
            "mode": "landmarks",
            "paused": self._paused,
            "model_loading": self._model_loading,
            "camera_error": None,
            "tracker_error": None,
            "num_hands": 0,
            "hands": [],
            # detection-specific
            "per_hand": [],
            "frame_label": NO_OBJECT_CLASS,
            "frame_confidence": 0.0,
            "confirmed_label": NO_OBJECT_CLASS,
            "window_history": [],
            "model_name": None,
            "classifier_ms": 0.0,
            "batch_inference_ms": 0.0,
            "crops_buffered": 0,
            "batch_size": self.batch_size,
            # common
            "fps": 0.0,
            "inference_ms": 0.0,
            "frame_id": 0,
            "timestamp": 0.0,
        }

    def _compute_fps(self) -> float:
        now = time.time()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t <= 1.0]
        return float(len(self._fps_times))

    def _encode_jpeg(self, frame) -> Optional[bytes]:
        quality = int(self.settings.jpeg_quality)
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        return encoded.tobytes() if ok else None

    # -- crop debug visualisation -------------------------------------------

    def _build_crop_debug(
        self,
        crop_bgr: np.ndarray,
        label: str = "?",
        confidence: float = 0.0,
    ) -> np.ndarray:
        """Build a debug image: raw crop (left) | preprocessed model input (right).

        Both panels are shown at 224×224.  The right panel applies the same
        resize-short-side-to-255 + center-crop-to-image_size pipeline used by
        ``preprocess()`` but *without* the normalisation step, so the pixel
        values remain viewable.
        """
        image_size = (
            self.classifier.image_size if self.classifier.is_loaded else 224
        )
        disp = 224  # display size per panel

        # -- Left: raw crop resized for display ----------------------------
        raw_disp = cv2.resize(
            crop_bgr, (disp, disp), interpolation=cv2.INTER_LINEAR
        )

        # -- Right: resize + center-crop (mirrors preprocess w/o norm) -----
        h, w = crop_bgr.shape[:2]
        target = 255
        if h < w:
            new_h, new_w = target, int(w * target / h)
        else:
            new_h, new_w = int(h * target / w), target
        resized = cv2.resize(
            crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        y0 = (new_h - image_size) // 2
        x0 = (new_w - image_size) // 2
        model_crop = resized[y0 : y0 + image_size, x0 : x0 + image_size]
        model_disp = cv2.resize(
            model_crop, (disp, disp), interpolation=cv2.INTER_LINEAR
        )

        # -- Compose side-by-side with a thin dark separator ---------------
        gap = 4
        canvas = np.zeros((disp, disp * 2 + gap, 3), dtype=np.uint8)
        canvas[:, :disp] = raw_disp
        canvas[:, disp + gap :] = model_disp

        # -- Text overlays -------------------------------------------------
        color = self._color_for(label)
        txt = "{} {:.0f}%".format(label, confidence * 100)
        cv2.putText(
            canvas, txt, (disp + gap + 5, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, "crop_hand()", (4, disp - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, "model input", (disp + gap + 4, disp - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA,
        )

        return canvas

    # -- overlay helpers (landmarks mode) -----------------------------------

    @staticmethod
    def _overlay_landmarks(frame, status: Dict[str, Any]) -> None:
        lines = [
            "FPS: %.1f" % status.get("fps", 0.0),
            "Hands: %s" % status.get("num_hands", 0),
            "Inference: %.1f ms" % status.get("inference_ms", 0.0),
        ]
        y = 25
        for text in lines:
            cv2.putText(
                frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA,
            )
            y += 24

        if status.get("camera_error"):
            cv2.putText(
                frame, status["camera_error"][:80], (10, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
            )

    # -- overlay helpers (detection mode) -----------------------------------

    _CATEGORY_COLORS = {
        "A": (0, 200, 0),
        "B": (200, 200, 0),
        "C": (200, 100, 0),
        "D": (200, 0, 200),
        "E": (128, 128, 128),
    }

    def _color_for(self, label: str):
        return self._CATEGORY_COLORS.get(label, (255, 255, 255))

    def _overlay_detection(self, frame, status: Dict[str, Any]) -> None:
        h, w = frame.shape[:2]

        lines = [
            "FPS: %.1f" % status.get("fps", 0.0),
            "Hands: %d" % status.get("num_hands", 0),
            "MP: %.1f ms" % status.get("inference_ms", 0.0),
            "Batch: %.1f ms" % status.get("batch_inference_ms", 0.0),
            "Buffer: %d/%d" % (status.get("crops_buffered", 0), status.get("batch_size", self.batch_size)),
        ]
        y = 25
        for text in lines:
            cv2.putText(
                frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA,
            )
            y += 22

        # Per-hand labels
        hands = status.get("hands", [])
        per_hand = status.get("per_hand", [])
        for idx, hand_info in enumerate(hands):
            landmarks = hand_info.get("landmarks", [])
            if not landmarks:
                continue
            xs = [lm[0] for lm in landmarks]
            ys_vals = [lm[1] for lm in landmarks]
            cx = int(((min(xs) + max(xs)) / 2) * w)
            cy = int(min(ys_vals) * h) - 15

            clf_result = per_hand[idx] if idx < len(per_hand) else {}
            lbl = clf_result.get("label", "?")
            conf = clf_result.get("confidence", 0.0)
            color = self._color_for(lbl)
            text = "{} {:.0f}%".format(lbl, conf * 100)
            cv2.putText(
                frame, text, (max(cx - 30, 5), max(cy, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
            )

        # Big confirmed label bottom-centre
        confirmed = status.get("confirmed_label", NO_OBJECT_CLASS)
        color = self._color_for(confirmed)
        disp = confirmed if confirmed != NO_OBJECT_CLASS else "---"
        text_size = cv2.getTextSize(disp, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)[0]
        tx = (w - text_size[0]) // 2
        ty = h - 30
        cv2.putText(
            frame, disp, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4, cv2.LINE_AA,
        )

        if status.get("camera_error"):
            cv2.putText(
                frame, status["camera_error"][:80], (10, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
            )

    # -- overlay helpers (raw mode) -----------------------------------------

    @staticmethod
    def _overlay_raw(frame, status: Dict[str, Any]) -> None:
        lines = [
            "FPS: %.1f" % status.get("fps", 0.0),
        ]
        y = 25
        for text in lines:
            cv2.putText(
                frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA,
            )
            y += 24

        if status.get("camera_error"):
            cv2.putText(
                frame, status["camera_error"][:80], (10, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
            )

    # == processing per mode ================================================

    def _process_raw(self, frame, frame_id, ts) -> None:
        fps = self._compute_fps()
        status: Dict[str, Any] = {
            "ok": True,
            "mode": "raw",
            "paused": self._paused,
            "model_loading": self._model_loading,
            "camera_error": self.camera.last_error,
            "tracker_error": None,
            "num_hands": 0,
            "hands": [],
            "per_hand": [],
            "frame_label": NO_OBJECT_CLASS,
            "frame_confidence": 0.0,
            "confirmed_label": NO_OBJECT_CLASS,
            "window_history": [],
            "model_name": None,
            "classifier_ms": 0.0,
            "batch_inference_ms": 0.0,
            "crops_buffered": 0,
            "batch_size": self.batch_size,
            "fps": round(fps, 2),
            "inference_ms": 0.0,
            "frame_id": frame_id,
            "timestamp": ts,
        }

        output = frame.copy()
        self._overlay_raw(output, status)
        jpg = self._encode_jpeg(output)
        clean_jpg = self._encode_jpeg(frame)

        with self.lock:
            self.latest_status = status
            if jpg is not None:
                self.latest_jpeg = jpg
            if clean_jpg is not None:
                self.latest_clean_jpeg = clean_jpg

    def _process_landmarks(self, frame, frame_id, ts) -> None:
        t0_lm = time.perf_counter()
        annotated, tracker_payload = self.tracker.process(frame)
        mp_ms = (time.perf_counter() - t0_lm) * 1000.0
        if mp_ms > 80:
            logger.warning(
                "[Landmarks] SLOW mediapipe: %.1f ms (frame %d)",
                mp_ms, frame_id,
            )
        fps = self._compute_fps()

        status: Dict[str, Any] = {
            "ok": True,
            "mode": "landmarks",
            "paused": self._paused,
            "model_loading": self._model_loading,
            "camera_error": self.camera.last_error,
            "tracker_error": tracker_payload.get("error"),
            "num_hands": tracker_payload.get("num_hands", 0),
            "hands": tracker_payload.get("hands", []),
            "per_hand": [],
            "frame_label": NO_OBJECT_CLASS,
            "frame_confidence": 0.0,
            "confirmed_label": NO_OBJECT_CLASS,
            "window_history": [],
            "model_name": None,
            "classifier_ms": 0.0,
            "batch_inference_ms": 0.0,
            "crops_buffered": 0,
            "batch_size": self.batch_size,
            "fps": round(fps, 2),
            "inference_ms": tracker_payload.get("inference_ms", 0.0),
            "frame_id": frame_id,
            "timestamp": ts,
        }

        self._overlay_landmarks(annotated, status)
        jpg = self._encode_jpeg(annotated)
        clean_jpg = self._encode_jpeg(frame)

        with self.lock:
            self.latest_status = status
            if jpg is not None:
                self.latest_jpeg = jpg
            if clean_jpg is not None:
                self.latest_clean_jpeg = clean_jpg

    def _process_detection(self, frame, frame_id, ts) -> None:
        ft = self._frame_timer
        ft.start_frame()

        annotated, tracker_payload = self.tracker.process(frame)
        ft.mark("mediapipe")

        hands: List[Dict] = tracker_payload.get("hands", [])

        # -- 1. Extract crops from detected hands --------------------------
        crops_this_frame: List[Any] = []
        rois_this_frame: List[tuple] = []
        for hand_info in hands:
            landmarks = hand_info.get("landmarks", [])
            roi = compute_crop_roi(frame.shape, landmarks)
            if roi is not None:
                x1, y1, x2, y2 = roi
                crops_this_frame.append(frame[y1:y2, x1:x2].copy())
                rois_this_frame.append(roi)
        ft.mark("crop_hand")
        self._save_capture(crops_this_frame)

        # Draw crop bounding boxes on annotated frame if enabled
        if self._draw_crop_box:
            for roi in rois_this_frame:
                rx1, ry1, rx2, ry2 = roi
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)

        # Buffer ALL crops from every hand (up to batch_size).
        # If no hands were detected, push a None so the sliding window
        # keeps advancing even when no hand is visible.
        if not crops_this_frame:
            self._crop_buffer.append(None)
        else:
            for crop in crops_this_frame:
                self._crop_buffer.append(crop)
                if len(self._crop_buffer) >= self._buffer_cap:
                    break  # cap at batch_size (or at MAX_NUM_HANDS with CLASSIFY_ALL_HANDS)

        # -- 2. Batch inference when buffer is full -------------------------
        batch_just_ran = False
        if len(self._crop_buffer) >= self._flush_at:
            valid_crops = [c for c in self._crop_buffer if c is not None]
            if self._async:
                self._submit_job(valid_crops)      # the classification thread picks it up
            else:
                self._classify_and_update(valid_crops)
            self._crop_buffer.clear()
            batch_just_ran = True

        ft.mark("batch_classify" if batch_just_ran else "no_batch")

        with self._state_lock:
            confirmed = self.window_tracker.confirmed_label
            window_history = self.window_tracker.history
            per_hand = self._batch_per_hand
            frame_label = self._batch_frame_label
            frame_conf = self._batch_frame_confidence
            batch_ms = self._batch_inference_ms
        if self._decouple:
            now = time.time()
            self._det_fps_times.append(now)
            self._det_fps_times = [t for t in self._det_fps_times if now - t <= 1.0]
            fps = self._disp_fps
        else:
            fps = self._compute_fps()

        model_name = None
        if self.classifier.model_path:
            parent = self.classifier.model_path
            model_name = "/".join(parent.replace("\\", "/").split("/")[-2:])

        status: Dict[str, Any] = {
            "ok": True,
            "mode": "detection",
            "paused": self._paused,
            "model_loading": self._model_loading,
            "camera_error": self.camera.last_error,
            "tracker_error": tracker_payload.get("error"),
            "num_hands": tracker_payload.get("num_hands", 0),
            "hands": hands,
            "per_hand": per_hand,
            "frame_label": frame_label,
            "frame_confidence": frame_conf,
            "confirmed_label": confirmed,
            "window_history": window_history,
            "model_name": model_name,
            "classifier_ms": 0.0,
            "batch_inference_ms": batch_ms,
            "crops_buffered": len(self._crop_buffer),
            "batch_size": self.batch_size,
            "fps": round(fps, 2),
            "inference_ms": tracker_payload.get("inference_ms", 0.0),
            "frame_id": frame_id,
            "timestamp": ts,
        }

        if self._decouple:
            # drawing and the main JPEG are done by _display_detection at camera speed
            status["detect_fps"] = float(len(self._det_fps_times))
            self._det_seq += 1
            self._det_overlay = {"hands": hands, "rois": rois_this_frame, "ts": time.time(),
                                 "frame_id": frame_id, "seq": self._det_seq}
            jpg = None
            ft.mark("overlay")
            ft.mark("jpeg_main")
        else:
            self._overlay_detection(annotated, status)
            ft.mark("overlay")

            jpg = self._encode_jpeg(annotated)
            ft.mark("jpeg_main")

        clean_jpg = None
        # only if someone is watching the clean feed (with decoupled video it is published by _display_detection)
        if not self._decouple and time.time() - self._clean_req_ts < 5.0:
            if self._draw_crop_box and rois_this_frame:
                clean_frame = frame.copy()
                for roi in rois_this_frame:
                    rx1, ry1, rx2, ry2 = roi
                    cv2.rectangle(clean_frame, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)
                clean_jpg = self._encode_jpeg(clean_frame)
            else:
                clean_jpg = self._encode_jpeg(frame)
        ft.mark("jpeg_clean")

        # -- Build crop debug image for the crop stream --------------------
        crop_jpg = None
        if crops_this_frame and time.time() - self._crop_req_ts < 5.0:   # only if someone is watching it
            crop_jpg = self._encode_jpeg(
                self._build_crop_debug(
                    crops_this_frame[0],
                    frame_label,
                    frame_conf,
                )
            )
        ft.mark("jpeg_crop")

        with self.lock:
            self.latest_status = status
            if jpg is not None:
                self.latest_jpeg = jpg
            if clean_jpg is not None:
                self.latest_clean_jpeg = clean_jpg
            if crop_jpg is not None:
                self.latest_crop_jpeg = crop_jpg
        ft.mark("lock_write")

        ft.end_frame()

    # == classification (synchronous or in a separate thread) ===========================

    def _classify_and_update(self, valid_crops) -> None:
        """Classifies a batch and updates the sliding window and the labels."""
        if valid_crops and self.classifier.is_loaded:
            t0 = time.time()
            batch_results = self.classifier.classify_batch(valid_crops)
            if self.empty_min_conf > 0:
                # E (empty hand) only if the model is sure; otherwise the
                # best class with an object.
                for r in batch_results:
                    if r["label"] == NO_OBJECT_CLASS and r["confidence"] < self.empty_min_conf:
                        others = {k: v for k, v in r.get("all_probs", {}).items()
                                  if k != NO_OBJECT_CLASS}
                        if others:
                            k = max(others, key=others.get)
                            r["label"], r["confidence"] = k, others[k]
            inference_ms = round((time.time() - t0) * 1000.0, 2)

            # Frame-level decision: pick the best non-E label.
            # If every crop is E, the frame label is E.
            non_e = [r for r in batch_results if r["label"] != NO_OBJECT_CLASS]
            if non_e:
                winner = max(non_e, key=lambda r: r["confidence"])
                frame_label = winner["label"]
                frame_confidence = winner["confidence"]
            else:
                frame_label = NO_OBJECT_CLASS
                frame_confidence = max(
                    (r["confidence"] for r in batch_results), default=1.0
                )
            with self._state_lock:
                # ONE label per batch into the sliding window
                self.window_tracker.update(frame_label)
                self._batch_per_hand = batch_results
                self._batch_frame_label = frame_label
                self._batch_frame_confidence = frame_confidence
                self._batch_inference_ms = inference_ms
        else:
            # No valid crops or no model -> E
            with self._state_lock:
                self.window_tracker.update(NO_OBJECT_CLASS)
                self._batch_per_hand = []
                self._batch_frame_label = NO_OBJECT_CLASS
                self._batch_frame_confidence = 1.0
                self._batch_inference_ms = 0.0

    def _submit_job(self, valid_crops) -> None:
        with self._job_cv:
            self._job = valid_crops          # if there was one not yet picked up, the newest wins
            self._job_cv.notify()

    def _classify_loop(self) -> None:
        while self.running:
            with self._job_cv:
                while self._job is None and self.running:
                    self._job_cv.wait(0.5)
                job, self._job = self._job, None
            if job is None:
                continue
            try:
                self._classify_and_update(job)
            except Exception as exc:                      # do not kill the thread
                print("[UnifiedWorker] ERROR classifying: %s" % exc)
                time.sleep(0.2)

    # == decoupled video ===================================================

    @staticmethod
    def _lk_step(prev_g, cur_g, pts):
        """Moves the hand (N,2) from one gray frame to the next.

        LK optical flow with a backward check (points that do not return to
        their place are discarded) and a single rigid motion for the whole hand
        (translation + rotation + scale): the skeleton does not deform even if some point fails.
        """
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        p0 = pts.reshape(-1, 1, 2).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, p0, None, winSize=(21, 21),
                                             maxLevel=3, criteria=crit)
        if p1 is None:
            return pts
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur_g, prev_g, p1, None, winSize=(21, 21),
                                               maxLevel=3, criteria=crit)
        good = (st.reshape(-1) == 1)
        if p0r is not None:
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            good &= (st2.reshape(-1) == 1) & (fb < 2.0)
        n = int(good.sum())
        if n == 0:
            return pts
        a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
        if n >= 4:
            m, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5)
            if m is not None:
                scale = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
                if 0.8 <= scale <= 1.25:
                    return (pts @ m[:, :2].T + m[:, 2]).astype(np.float32)
        return (pts + np.median(b - a, axis=0)).astype(np.float32)

    def _track_hands(self, frame, frame_id):
        """Returns the hands of the latest detection, moved to the current frame."""
        ov = self._det_overlay
        if not getattr(self.settings, "track_hands", True):
            if ov is None or time.time() - ov["ts"] >= 0.7:
                return []
            return [hd for hd in ov["hands"] if len(hd.get("landmarks", [])) >= 21]
        h, w = frame.shape[:2]
        ws, hs = max(1, w // 2), max(1, h // 2)
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (ws, hs))
        self._trk_frames.append((frame_id, g))
        if len(self._trk_frames) > 40:
            del self._trk_frames[:-40]
        if ov is None or time.time() - ov["ts"] >= 0.7:
            self._trk_pts, self._trk_hands, self._trk_prev, self._trk_seq = [], [], None, -1
            return []
        if ov["seq"] != self._trk_seq:
            # new detection: its landmarks belong to frame ov["frame_id"], already old.
            # They are carried to the current frame through the intermediate frames.
            self._trk_seq = ov["seq"]
            self._trk_hands = ov["hands"]
            pts = [np.array([(x * ws, y * hs) for x, y, _ in hd["landmarks"]], dtype=np.float32)
                   for hd in ov["hands"] if len(hd.get("landmarks", [])) >= 21]
            self._trk_hands = [hd for hd in ov["hands"] if len(hd.get("landmarks", [])) >= 21]
            prev = None
            for fid, gg in self._trk_frames:          # last frame seen <= the detection's
                if fid <= ov["frame_id"]:
                    prev = gg
            if prev is not None:
                for fid, gg in self._trk_frames:
                    if fid > ov["frame_id"]:
                        pts = [self._lk_step(prev, gg, p) for p in pts]
                        prev = gg
            self._trk_pts = pts
        elif self._trk_pts and self._trk_prev is not None:
            self._trk_pts = [self._lk_step(self._trk_prev, g, p) for p in self._trk_pts]
        self._trk_prev = g
        out = []
        for hd, p in zip(self._trk_hands, self._trk_pts):
            c = p.mean(axis=0)
            if not (-0.2 * ws <= c[0] <= 1.2 * ws and -0.2 * hs <= c[1] <= 1.2 * hs):
                continue                       # the tracking went out of the image
            d = dict(hd)
            d["landmarks"] = [(float(x) / ws, float(y) / hs, 0.0) for x, y in p]
            out.append(d)
        return out

    def _display_detection(self, frame, frame_id, ts) -> None:
        """Publishes the camera frame with the latest detection, moved to this frame."""
        self._disp_fps = float(self._compute_fps())
        with self.lock:
            status = dict(self.latest_status) if self.latest_status else None
        out = frame.copy()
        hands_now = self._track_hands(frame, frame_id)
        h, w = out.shape[:2]
        if hands_now:
            if self.settings.draw_landmarks:
                conns = getattr(self.tracker, "hand_connections", None)
                for hd in hands_now:
                    pts = [(int(x * w), int(y * h)) for x, y, _ in hd["landmarks"]]
                    if conns:
                        for a, b in conns:
                            cv2.line(out, pts[a], pts[b], (255, 255, 255), 2)
                    for p in pts:
                        cv2.circle(out, p, 3, (0, 0, 255), -1)
            if self._draw_crop_box:
                for hd in hands_now:
                    roi = compute_crop_roi(frame.shape, hd["landmarks"])
                    if roi is not None:
                        cv2.rectangle(out, (roi[0], roi[1]), (roi[2], roi[3]), (0, 255, 0), 2)
        if status is not None and status.get("mode") == "detection":
            status["fps"] = round(self._disp_fps, 2)
            status["hands"] = hands_now             # labels next to the already-moved hand
            self._overlay_detection(out, status)
        now = time.time()
        # The annotated JPEG is only encoded if someone is watching it (demo mode only uses the clean one)
        jpg = self._encode_jpeg(out) if now - self._main_req_ts < 5.0 else None
        # Clean feed (demo mode) at camera rate, like the main one, instead of at detection rate
        clean_jpg = None
        if now - self._clean_req_ts < 5.0:
            if self._draw_crop_box and hands_now:
                clean_frame = frame.copy()
                for hd in hands_now:
                    roi = compute_crop_roi(frame.shape, hd["landmarks"])
                    if roi is not None:
                        cv2.rectangle(clean_frame, (roi[0], roi[1]), (roi[2], roi[3]), (0, 255, 0), 2)
                clean_jpg = self._encode_jpeg(clean_frame)
            else:
                clean_jpg = self._encode_jpeg(frame)
        with self.lock:
            if jpg is not None:
                self.latest_jpeg = jpg
            if clean_jpg is not None:
                self.latest_clean_jpeg = clean_jpg
            if self.latest_status is not None and self.latest_status.get("mode") == "detection":
                self.latest_status["fps"] = round(self._disp_fps, 2)

    def _detect_loop(self) -> None:
        """Detection thread (MediaPipe + crops + classification) when the video is decoupled."""
        while self.running:
            if self._paused or self._mode != "detection":
                time.sleep(0.05)
                continue
            frame, frame_id, ts = self.camera.get_latest_frame()
            if frame is None or frame_id == self._det_last_id:
                time.sleep(0.01)
                continue
            self._det_last_id = frame_id
            try:
                self._process_detection(frame, frame_id, ts)
            except Exception as exc:                      # do not kill the thread
                print("[UnifiedWorker] ERROR in detection: %s" % exc)
                time.sleep(0.2)

    # == main loop ==========================================================

    def _loop(self) -> None:
        _loop_iter_start = time.perf_counter()
        _stale_waits = 0
        while self.running:
            if self._paused:
                time.sleep(0.05)
                _loop_iter_start = time.perf_counter()
                continue

            frame, frame_id, ts = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.03)
                _loop_iter_start = time.perf_counter()
                continue
            if frame_id == self._last_processed_frame_id:
                _stale_waits += 1
                time.sleep(0.005)
                continue

            # How long did we wait between end-of-last-frame and getting a new one?
            wait_ms = (time.perf_counter() - _loop_iter_start) * 1000.0
            if wait_ms > 50 and self._mode == "detection":
                logger.debug(
                    "[Loop] wait for new frame: %.1f ms (stale polls: %d, frame_id=%d)",
                    wait_ms, _stale_waits, frame_id,
                )
            _stale_waits = 0

            self._last_processed_frame_id = frame_id

            mode = self._mode
            if mode == "raw":
                self._process_raw(frame, frame_id, ts)
            elif mode == "detection":
                if self._decouple:
                    self._display_detection(frame, frame_id, ts)
                else:
                    self._process_detection(frame, frame_id, ts)
            else:
                self._process_landmarks(frame, frame_id, ts)

            _loop_iter_start = time.perf_counter()
            time.sleep(0.001)

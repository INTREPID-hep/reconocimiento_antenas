import os

from dotenv import load_dotenv

# Load .env file BEFORE reading any env vars
load_dotenv()


TRUE_VALUES = set(["1", "true", "yes", "on"])


def _get_bool(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in TRUE_VALUES


class Settings(object):
    def __init__(self):
        # -- Web server -----------------------------------------------------
        self.app_host = os.getenv("APP_HOST", "0.0.0.0")
        self.app_port = int(os.getenv("APP_PORT", "8000"))

        # -- Camera ---------------------------------------------------------
        self.camera_index = int(os.getenv("CAMERA_INDEX", "0"))
        self.frame_width = int(os.getenv("FRAME_WIDTH", "640"))
        self.frame_height = int(os.getenv("FRAME_HEIGHT", "480"))
        self.jpeg_quality = int(os.getenv("JPEG_QUALITY", "80"))
        # No camera: path to an image (repeated at ~30 FPS) or to a video (looped)
        # used as if it were the camera. Empty = real camera.
        self.camera_source = os.getenv("CAMERA_SOURCE", "").strip()

        # -- MediaPipe Hands ------------------------------------------------
        self.max_num_hands = int(os.getenv("MAX_NUM_HANDS", "2"))
        self.model_complexity = int(os.getenv("MODEL_COMPLEXITY", "0"))
        # HAND_DISCOVERY_PERIOD > 0 (seconds): MediaPipe "discovery + tracking" mode (see HandTracker); 0 = off.
        # Only useful with MAX_NUM_HANDS > 1.
        self.hand_discovery_period = float(os.getenv("HAND_DISCOVERY_PERIOD", "0"))
        self.min_detection_confidence = float(
            os.getenv("MIN_DETECTION_CONFIDENCE", "0.5")
        )
        self.min_tracking_confidence = float(
            os.getenv("MIN_TRACKING_CONFIDENCE", "0.5")
        )
        self.draw_landmarks = _get_bool("DRAW_LANDMARKS", True)

        # -- Classifier / Detection pipeline --------------------------------
        # CLASSIFIER_BACKEND: "dpu" (Kria, .xmodel with VART), "onnx" (CPU, onnxruntime), "split" (extractor on CPU + head on FPGA via PYNQ), "split_dpu" (extractor on DPU + head on CPU), "split_dpu_fpga" (extractor on DPU + head on FPGA) or "torch" (Jetson/PC)
        self.classifier_backend = os.getenv("CLASSIFIER_BACKEND", "dpu").strip().lower()
        self.default_model_path = os.getenv(
            "DEFAULT_MODEL_PATH",
            "compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel",
        )
        self.classifier_device = os.getenv("CLASSIFIER_DEVICE", "cuda")
        # ASYNC_CLASSIFY: classify in a separate thread so the video does not wait for
        # the model. On by default only for the onnx/split backends (slow CPU); not needed on the DPU.
        self.async_classify = _get_bool("ASYNC_CLASSIFY", self.classifier_backend in ("onnx", "split"))
        # DECOUPLE_VIDEO: publish video at the camera rate and run detection
        # (MediaPipe) in another thread. Useful on the Kria, where MediaPipe takes 100-230 ms.
        self.decouple_video = _get_bool("DECOUPLE_VIDEO", False)
        # TRACK_HANDS: move the landmarks between detections using optical flow (only with DECOUPLE_VIDEO).
        # 0 = draw the last detection as is (it lags behind if you move your hand).
        self.track_hands = _get_bool("TRACK_HANDS", True)

        # -- Batch inference ------------------------------------------------
        self.batch_size = int(os.getenv("BATCH_SIZE", "8"))
        # CLASSIFY_ALL_HANDS=1: classify, in every detection cycle, ALL the hands found in that frame
        # (up to MAX_NUM_HANDS) without waiting to accumulate BATCH_SIZE crops over several frames
        # (BATCH_SIZE is ignored). Keeps the confirmation latency of BATCH_SIZE=1 with several hands.
        self.classify_all_hands = _get_bool("CLASSIFY_ALL_HANDS", False)

        # -- Sliding window -------------------------------------------------
        self.window_size = int(os.getenv("WINDOW_SIZE", "8"))
        self.window_threshold = float(os.getenv("WINDOW_THRESHOLD", "0.5"))

        # -- Empty-hand rule (E) ----------------------------------------
        # A crop classified as E with confidence < EMPTY_MIN_CONF is
        # replaced by the best non-E class. 0 = disabled (original).
        self.empty_min_conf = float(os.getenv("EMPTY_MIN_CONF", "0"))


settings = Settings()

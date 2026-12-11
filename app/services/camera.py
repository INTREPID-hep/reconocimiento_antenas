import logging
import threading
import time

import cv2

logger = logging.getLogger("perf.camera")


class CameraReader(object):
    """Reads the camera in a thread and always keeps the LATEST frame.

    Changes for the Kria with respect to the Jetson version:
      * Requests MJPG (webcams usually default to uncompressed YUYV, which
        over USB 2.0 limits the FPS) and a 1-frame buffer in V4L2.
      * ``source``: path to an image or a video to use as a simulated
        camera when no camera is connected (CAMERA_SOURCE in .env).
    """

    def __init__(self, camera_index=0, width=640, height=480, source=""):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.source = source or ""
        self.cap = None
        self.thread = None
        self.running = False
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.last_error = None
        self.last_read_ts = 0.0

        self._still = None       # still image (simulated camera)
        self._sim_dt = 1.0 / 30  # simulated camera pace

        # Perf tracking for cap.read()
        self._read_slow_threshold_ms = 100.0
        self._read_times = []
        self._last_read_report = time.time()

    # -- apertura -------------------------------------------------------------

    def _open_capture(self):
        if self.source:
            img = cv2.imread(self.source)
            if img is not None:
                self._still = img
                print("[Camera] SIMULATED with still image %s (%dx%d)"
                      % (self.source, img.shape[1], img.shape[0]))
                return None
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                self._sim_dt = 1.0 / fps
                print("[Camera] SIMULATED with video %s (%.0f FPS, looped)"
                      % (self.source, fps))
                return cap
            self.last_error = "CAMERA_SOURCE=%s is neither an image nor a video" % self.source
            return None

        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if cap is not None and cap.isOpened():
            # Order matters: format first, then resolution and FPS.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
            fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            print("[Camera] %dx%d @ %.0f FPS, formato %s" % (
                cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                cap.get(cv2.CAP_PROP_FPS),
                "".join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4))))
        return cap

    def start(self):
        if self.running:
            return
        self.cap = self._open_capture()
        self.running = True
        self.thread = threading.Thread(target=self._loop)
        self.thread.daemon = True
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    # -- lectura --------------------------------------------------------------

    def _read(self):
        """Returns (ok, frame). Simulated camera: at camera pace and looped."""
        if self._still is not None:
            time.sleep(self._sim_dt)
            return True, self._still.copy()
        ok, frame = self.cap.read()
        if self.source:
            if not ok:  # end of video: back to the start
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return False, None
            time.sleep(self._sim_dt)
        else:
            if ok:
                frame = cv2.flip(frame, 1)  # mirror, as on the Jetson
        return ok, frame

    def _loop(self):
        while self.running:
            if self._still is None and (self.cap is None or not self.cap.isOpened()):
                if not self.last_error:
                    self.last_error = "Could not open camera index %s" % self.camera_index
                time.sleep(1.0)
                self.cap = self._open_capture()
                continue

            t_read_start = time.perf_counter()
            ok, frame = self._read()
            read_ms = (time.perf_counter() - t_read_start) * 1000.0

            if not ok or frame is None:
                if not self.source:
                    self.last_error = "Camera read failed"
                time.sleep(0.05)
                continue

            # Log slow reads
            if read_ms > self._read_slow_threshold_ms and not self.source:
                logger.warning(
                    "[Camera] SLOW cap.read(): %.1f ms", read_ms,
                )

            # Collect for periodic report
            self._read_times.append(read_ms)
            now = time.time()
            if now - self._last_read_report >= 5.0 and self._read_times:
                vals = sorted(self._read_times)
                avg = sum(vals) / len(vals)
                mx = vals[-1]
                p95_idx = min(int(len(vals) * 0.95), len(vals) - 1)
                p95 = vals[p95_idx]
                logger.info(
                    "[Camera] cap.read() %d samples: "
                    "avg=%.1f ms  p95=%.1f ms  max=%.1f ms",
                    len(vals), avg, p95, mx,
                )
                self._read_times.clear()
                self._last_read_report = now

            with self.lock:
                self.frame = frame
                self.frame_id += 1
                self.last_read_ts = time.time()
                self.last_error = None

            time.sleep(0.001)

    def get_latest_frame(self):
        with self.lock:
            if self.frame is None:
                return None, self.frame_id, self.last_read_ts
            return self.frame.copy(), self.frame_id, self.last_read_ts

import logging
import os
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"

import inspect
import threading
import time


import cv2

from services.gesture_rules import GestureClassifier

logger = logging.getLogger("perf.mediapipe")


class HandTracker(object):
    def __init__(
        self,
        max_num_hands=6,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        draw_landmarks=True,
        static_image_mode=False,
        discovery_period=0.0,
    ):
        self.available = False
        self.import_error = None
        self.max_num_hands = max_num_hands
        # discovery_period > 0 (seconds): "discovery + tracking" mode. MediaPipe re-runs the palm detector on
        # EVERY frame while it tracks fewer hands than max_num_hands, which makes it ~4x slower. Here every
        # frame goes through an instance sized to the hands already found (max = n), which only tracks and
        # keeps its state; once per period, a background thread runs a separate instance with max_num_hands
        # on a frame, only to find out whether there are more hands than the ones being tracked.
        self.discovery_period = float(discovery_period or 0.0)
        self._instances = {}
        self._last_n = 0
        self._last_discovery = 0.0
        self._keep = []
        self._disc_hands = None          # instance used only by the discovery thread
        self._disc_busy = False
        self._disc_found = None
        self._disc_lock = threading.Lock()
        self.draw_landmarks = draw_landmarks
        self.gesture_classifier = GestureClassifier()

        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover
            self.import_error = repr(exc)
            self.mp = None
            self.hands = None
            self.drawing_utils = None
            self.hand_connections = None
            return

        self.mp = mp
        self.drawing_utils = mp.solutions.drawing_utils
        self.hand_connections = mp.solutions.hands.HAND_CONNECTIONS

        hands_kwargs = dict(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # Some MediaPipe builds for Jetson do not accept model_complexity
        try:
            sig = inspect.signature(mp.solutions.hands.Hands)
            if "model_complexity" in sig.parameters:
                hands_kwargs["model_complexity"] = model_complexity
        except Exception:
            # If inspect does not work because of how the module is packaged,
            # we try first without model_complexity.
            pass

        self._hands_kwargs = hands_kwargs
        self.hands = self._make_hands(max_num_hands)
        self._instances[max_num_hands] = self.hands
        if self.discovery_period > 0 and max_num_hands > 1:
            # create all the instances now (loading a model in the middle of a demo would freeze it)
            for n in range(1, max_num_hands):
                self._instances[n] = self._make_hands(n)
            self._disc_hands = self._make_hands(max_num_hands)

        self.available = True

    def _make_hands(self, n):
        kwargs = dict(self._hands_kwargs)
        kwargs["max_num_hands"] = n
        try:
            return self.mp.solutions.hands.Hands(**kwargs)
        except TypeError:
            # Defensive fallback in case the build does not support some expected signature
            kwargs.pop("model_complexity", None)
            return self.mp.solutions.hands.Hands(**kwargs)

    @staticmethod
    def _bbox(hand_landmarks):
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]
        return min(xs), min(ys), max(xs), max(ys)

    def _dedupe(self, results, iou_thr=0.4):
        """Indices of the hands to keep: when MediaPipe returns two overlapping hands (same hand detected
        twice) only the one with the higher handedness score is kept."""
        hands = results.multi_hand_landmarks or []
        if len(hands) < 2:
            return list(range(len(hands)))
        scores = []
        handed = results.multi_handedness or []
        for i in range(len(hands)):
            try:
                scores.append(float(handed[i].classification[0].score))
            except Exception:
                scores.append(0.0)
        boxes = [self._bbox(h) for h in hands]
        order = sorted(range(len(hands)), key=lambda i: -scores[i])
        keep = []
        for i in order:
            ax1, ay1, ax2, ay2 = boxes[i]
            dup = False
            for j in keep:
                bx1, by1, bx2, by2 = boxes[j]
                iw = min(ax2, bx2) - max(ax1, bx1)
                ih = min(ay2, by2) - max(ay1, by1)
                if iw > 0 and ih > 0:
                    inter = iw * ih
                    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
                    if union > 0 and inter / union > iou_thr:
                        dup = True
                        break
            if not dup:
                keep.append(i)
        return sorted(keep)

    def _discover(self, image_rgb):
        """Background thread: counts the hands in a frame with the full detector (does not affect tracking)."""
        found = None
        try:
            found = len(self._dedupe(self._disc_hands.process(image_rgb)))
        except Exception as exc:  # do not kill the thread
            logger.warning("hand discovery failed: %s", exc)
        with self._disc_lock:
            self._disc_found = found
            self._disc_busy = False

    def _run_hands(self, image_rgb):
        """Runs MediaPipe; in discovery + tracking mode it chooses the instance (see __init__)."""
        if self.discovery_period <= 0 or self.max_num_hands <= 1:
            results = self.hands.process(image_rgb)
            self._keep = self._dedupe(results)
            return results
        n = self._last_n
        if n <= 0 or n >= self.max_num_hands:
            # no hand yet (or already at the maximum): the full instance is the right one
            results = self._instances[self.max_num_hands].process(image_rgb)
        else:
            results = self._instances[n].process(image_rgb)
            now = time.time()
            with self._disc_lock:
                start = (not self._disc_busy) and now - self._last_discovery >= self.discovery_period
                if start:
                    self._disc_busy = True
                    self._last_discovery = now
            if start:
                threading.Thread(target=self._discover, args=(image_rgb,), daemon=True).start()
        self._keep = self._dedupe(results)
        count = len(self._keep)
        with self._disc_lock:
            found, self._disc_found = self._disc_found, None
        # the discovery thread saw more hands than we track: from the next frame on, track that many
        self._last_n = found if (found is not None and found > count) else count
        return results

    def process(self, frame_bgr):
        started = time.time()
        output = frame_bgr.copy()
        payload = {
            "available": self.available,
            "error": self.import_error,
            "hands": [],
            "num_hands": 0,
            "inference_ms": 0.0,
        }

        if not self.available:
            cv2.putText(
                output,
                "MediaPipe not available",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            if self.import_error:
                cv2.putText(
                    output,
                    self.import_error[:80],
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
            return output, payload

        t_cvt = time.perf_counter()
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        cvt_ms = (time.perf_counter() - t_cvt) * 1000.0

        t_mp = time.perf_counter()
        results = self._run_hands(image_rgb)
        mp_ms = (time.perf_counter() - t_mp) * 1000.0

        payload["cvtColor_ms"] = round(cvt_ms, 2)
        payload["mediapipe_process_ms"] = round(mp_ms, 2)

        if results.multi_hand_landmarks:
            height, width = output.shape[:2]
            handedness_list = results.multi_handedness or []

            for idx in self._keep:
                hand_landmarks = results.multi_hand_landmarks[idx]
                if self.draw_landmarks:
                    self.drawing_utils.draw_landmarks(
                        output,
                        hand_landmarks,
                        self.hand_connections,
                    )

                normalized = []
                for lm in hand_landmarks.landmark:
                    normalized.append((lm.x, lm.y, lm.z))

                gesture = self.gesture_classifier.classify(normalized)

                label = "hand"
                if idx < len(handedness_list):
                    try:
                        label = handedness_list[idx].classification[0].label
                    except Exception:
                        label = "hand"

                x_px = int(hand_landmarks.landmark[0].x * width)
                y_px = int(hand_landmarks.landmark[0].y * height)
                text = "%s | %s" % (label, gesture)

                cv2.putText(
                    output,
                    text,
                    (max(x_px, 10), max(y_px - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                payload["hands"].append(
                    {
                        "label": label,
                        "gesture": gesture,
                        "landmarks": normalized,
                    }
                )

        payload["num_hands"] = len(payload["hands"])
        payload["inference_ms"] = round((time.time() - started) * 1000.0, 2)
        return output, payload

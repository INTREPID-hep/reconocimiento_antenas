"""Lightweight per-frame performance logger.

Usage
-----
In a processing loop::

    from services.perf_logger import FrameTimer

    timer = FrameTimer("DetectionLoop", report_every=5.0, slow_threshold_ms=80)

    while running:
        timer.start_frame()

        timer.mark("camera_read")
        frame = camera.get_frame()

        timer.mark("mediapipe")
        result = tracker.process(frame)

        timer.mark("jpeg_encode")
        jpg = cv2.imencode(...)

        timer.end_frame()      # logs slow frames + periodic summary

Each ``mark(name)`` call records the elapsed time since the previous mark
(or since ``start_frame()`` for the first mark).
"""

import logging
import time
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional

logger = logging.getLogger("perf")

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _p95(values: List[float]) -> float:
    """Return the 95th percentile of a sorted list of values."""
    if not values:
        return 0.0
    n = len(values)
    idx = int(n * 0.95)
    idx = min(idx, n - 1)
    return values[idx]


# ---------------------------------------------------------------------------
# FrameTimer
# ---------------------------------------------------------------------------

class FrameTimer:
    """Collects per-stage wall-clock timings and emits periodic reports.

    Parameters
    ----------
    name:
        Human-readable label (e.g. ``"DetectionLoop"``).
    report_every:
        Seconds between periodic summary lines.  Set 0 to disable.
    slow_threshold_ms:
        Frames whose *total* time exceeds this are logged individually.
    history_size:
        Number of recent frames kept in memory for percentile calculation.
    """

    def __init__(
        self,
        name: str = "FrameTimer",
        report_every: float = 5.0,
        slow_threshold_ms: float = 80.0,
        history_size: int = 300,
    ):
        self.name = name
        self.report_every = report_every
        self.slow_threshold_ms = slow_threshold_ms
        self.history_size = history_size

        # per-frame scratch
        self._t0: float = 0.0
        self._last_mark: float = 0.0
        self._marks: Dict[str, float] = {}  # stage → ms
        self._mark_order: List[str] = []

        # history buffers (one deque per stage + one for total)
        self._history: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=history_size)
        )
        self._total_history: Deque[float] = deque(maxlen=history_size)

        # periodic report
        self._last_report: float = time.time()
        self._frames_since_report: int = 0

    # -- per-frame API ------------------------------------------------------

    def start_frame(self) -> None:
        """Call at the very beginning of a frame iteration."""
        self._t0 = time.perf_counter()
        self._last_mark = self._t0
        self._marks.clear()
        self._mark_order.clear()

    def mark(self, stage: str) -> float:
        """Record elapsed ms since the previous mark (or start_frame).

        Returns the elapsed ms for convenience (e.g. to embed in status).
        """
        now = time.perf_counter()
        elapsed_ms = (now - self._last_mark) * 1000.0
        self._marks[stage] = elapsed_ms
        self._mark_order.append(stage)
        self._last_mark = now
        return elapsed_ms

    def end_frame(self) -> float:
        """Finalise the frame, log if slow, emit periodic summary.

        Returns total frame time in ms.
        """
        total_ms = (time.perf_counter() - self._t0) * 1000.0

        # Store history
        for stage, ms in self._marks.items():
            self._history[stage].append(ms)
        self._total_history.append(total_ms)
        self._frames_since_report += 1

        # -- Slow frame log -------------------------------------------------
        if total_ms > self.slow_threshold_ms:
            parts = "  ".join(
                "%s=%.1fms" % (s, self._marks[s]) for s in self._mark_order
            )
            logger.warning(
                "[%s] SLOW frame %.1f ms: %s", self.name, total_ms, parts,
            )

        # -- Periodic summary -----------------------------------------------
        now = time.time()
        if self.report_every > 0 and (now - self._last_report) >= self.report_every:
            self._emit_report()
            self._last_report = now

        return total_ms

    # -- report -------------------------------------------------------------

    def _emit_report(self) -> None:
        n = self._frames_since_report
        if n == 0:
            return

        lines = ["[%s] %d frames in last %.0fs:" % (
            self.name, n, self.report_every,
        )]

        # Per-stage stats (in order of first appearance)
        seen = set()
        ordered_stages = []
        for stage in self._mark_order:
            if stage not in seen:
                ordered_stages.append(stage)
                seen.add(stage)
        # Also include stages from history that may not be in current frame
        for stage in self._history:
            if stage not in seen:
                ordered_stages.append(stage)
                seen.add(stage)

        for stage in ordered_stages:
            vals = sorted(self._history[stage])
            if not vals:
                continue
            avg = sum(vals) / len(vals)
            mx = vals[-1]
            p95 = _p95(vals)
            lines.append(
                "  %-20s  avg=%6.1f ms  p95=%6.1f ms  max=%6.1f ms"
                % (stage, avg, p95, mx)
            )

        # Total
        vals = sorted(self._total_history)
        if vals:
            avg = sum(vals) / len(vals)
            mx = vals[-1]
            p95 = _p95(vals)
            lines.append(
                "  %-20s  avg=%6.1f ms  p95=%6.1f ms  max=%6.1f ms"
                % ("TOTAL", avg, p95, mx)
            )

        logger.info("\n".join(lines))
        self._frames_since_report = 0

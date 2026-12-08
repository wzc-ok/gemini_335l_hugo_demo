from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .landmarker import MediaPipeHandEstimator
from .tracker import HandTracker
from .types import HandWorkerResult


@dataclass(frozen=True)
class _HandRequest:
    frame_id: int
    generation: int
    image_bgr: np.ndarray
    body_pose: np.ndarray
    other_poses: np.ndarray
    timestamp_s: float


class HandWorker:
    """Runs video-mode hand tracking on full RGB frames off the UI thread."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._requests: queue.Queue[_HandRequest] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest: HandWorkerResult | None = None
        self._status = "stopped"
        self._error = ""

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def error(self) -> str:
        with self._lock:
            return self._error

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="hand-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._thread = None
        with self._lock:
            self._status = "stopped"

    def submit(
        self,
        frame_id: int,
        generation: int,
        image_bgr: np.ndarray,
        body_pose: np.ndarray,
        other_poses: np.ndarray,
        timestamp_s: float,
    ) -> None:
        request = _HandRequest(
            frame_id=frame_id,
            generation=generation,
            image_bgr=image_bgr,
            body_pose=body_pose.copy(),
            other_poses=other_poses.copy(),
            timestamp_s=timestamp_s,
        )
        try:
            self._requests.put_nowait(request)
        except queue.Full:
            try:
                self._requests.get_nowait()
            except queue.Empty:
                pass
            self._requests.put_nowait(request)

    def get_latest(self, generation: int) -> HandWorkerResult | None:
        with self._lock:
            if self._latest is None or self._latest.generation != generation:
                return None
            return self._latest

    def clear(self) -> None:
        with self._lock:
            self._latest = None
        while True:
            try:
                self._requests.get_nowait()
            except queue.Empty:
                break

    def _set_status(self, status: str, error: str = "") -> None:
        with self._lock:
            self._status = status
            self._error = error

    @staticmethod
    def _primary_image(image: np.ndarray, body_pose: np.ndarray) -> np.ndarray:
        """Keep image coordinates intact while hiding distant bystanders."""
        valid = body_pose[:, 2] >= 0.25
        if int(valid.sum()) < 2:
            return image
        points = body_pose[valid, :2]
        padding = max(100.0, 0.4 * float(np.linalg.norm(np.ptp(points, axis=0))))
        height, width = image.shape[:2]
        x0 = max(0, int(np.floor(points[:, 0].min() - padding)))
        y0 = max(0, int(np.floor(points[:, 1].min() - padding)))
        x1 = min(width, int(np.ceil(points[:, 0].max() + padding)) + 1)
        y1 = min(height, int(np.ceil(points[:, 1].max() + padding)) + 1)
        masked = np.zeros_like(image)
        masked[y0:y1, x0:x1] = image[y0:y1, x0:x1]
        return masked

    def _run(self) -> None:
        estimator = None
        tracker = HandTracker()
        generation = -1
        try:
            self._set_status("starting")
            estimator = MediaPipeHandEstimator(self.model_path, num_hands=6)
            self._set_status("ready")
            while not self._stop.is_set():
                try:
                    request = self._requests.get(timeout=0.1)
                except queue.Empty:
                    continue

                if request.generation != generation:
                    tracker.reset()
                    generation = request.generation

                inference = estimator.infer(self._primary_image(request.image_bgr, request.body_pose))
                hand_frame = tracker.update(
                    inference.detections,
                    request.body_pose,
                    request.image_bgr.shape,
                    request.timestamp_s,
                    request.other_poses,
                )
                result = HandWorkerResult(
                    frame_id=request.frame_id,
                    generation=request.generation,
                    frame=hand_frame,
                    inference_ms=inference.inference_ms,
                    completed_at_s=time.perf_counter(),
                )
                with self._lock:
                    self._latest = result
                    self._status = "ready"
                    self._error = ""
        except Exception as exc:
            self._set_status("failed", str(exc))
        finally:
            if estimator is not None:
                estimator.close()

"""Latest-frame face orientation worker for the live Hugo preview."""

from __future__ import annotations

import math
import queue
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand.landmarker import _patch_windows_free_symbol


class FaceWorker:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._requests: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._result: tuple[int, dict | None] = (-1, None)
        self._thread = threading.Thread(target=self._run, name="face-worker", daemon=True)
        self.error = ""

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def submit(self, frame_id: int, image_bgr: np.ndarray) -> None:
        item = (frame_id, image_bgr.copy())
        try:
            self._requests.put_nowait(item)
        except queue.Full:
            try:
                self._requests.get_nowait()
            except queue.Empty:
                pass
            self._requests.put_nowait(item)

    def latest(self) -> tuple[int, dict | None]:
        with self._lock:
            return self._result

    def _run(self) -> None:
        landmarker = None
        try:
            _patch_windows_free_symbol()
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_facial_transformation_matrixes=True,
            )
            landmarker = vision.FaceLandmarker.create_from_options(options)
            last_timestamp = -1
            while not self._stop.is_set():
                try:
                    frame_id, image_bgr = self._requests.get(timeout=0.1)
                except queue.Empty:
                    continue
                rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                timestamp = max(last_timestamp + 1, time.monotonic_ns() // 1_000_000)
                last_timestamp = timestamp
                result = landmarker.detect_for_video(image, timestamp)
                face = None
                if result.facial_transformation_matrixes:
                    matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
                    rotation = matrix[:3, :3]
                    face = {
                        "yaw": round(math.degrees(math.atan2(rotation[0, 2], rotation[2, 2])), 2),
                        "pitch": round(math.degrees(math.atan2(-rotation[1, 2], math.hypot(rotation[0, 2], rotation[2, 2]))), 2),
                        "roll": round(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])), 2),
                    }
                with self._lock:
                    self._result = (frame_id, face)
        except Exception as exc:
            self.error = str(exc)
        finally:
            if landmarker is not None:
                landmarker.close()

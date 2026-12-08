from __future__ import annotations

import ctypes
import os
import time
from importlib import resources
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python.core import mediapipe_c_bindings
from mediapipe.tasks.python import vision

from .types import HandDetection, HandInference


def _patch_windows_free_symbol() -> None:
    """Work around a MediaPipe Windows DLL missing the exported free symbol."""
    if os.name != "nt" or mediapipe_c_bindings._shared_lib is not None:
        return
    lib_path = resources.files("mediapipe.tasks.c") / "libmediapipe.dll"
    raw_lib = ctypes.CDLL(str(lib_path))
    try:
        raw_lib.free
    except AttributeError:
        raw_lib.free = ctypes.CDLL("ucrtbase.dll").free
    mediapipe_c_bindings._shared_lib = raw_lib


class MediaPipeHandEstimator:
    """Detects up to two hands and returns 21 image-space landmarks per hand."""

    def __init__(
        self,
        model_path: Path,
        *,
        num_hands: int = 2,
        detection_confidence: float = 0.5,
        presence_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Hand landmark model not found: {model_path}")
        _patch_windows_free_symbol()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def close(self) -> None:
        self._landmarker.close()

    def infer(self, image_bgr: np.ndarray) -> HandInference:
        started = time.perf_counter()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        timestamp_ms = max(self._last_timestamp_ms + 1, time.monotonic_ns() // 1_000_000)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        height, width = image_bgr.shape[:2]
        detections = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = np.asarray(
                [
                    (
                        np.clip(landmark.x * width, 0, width - 1),
                        np.clip(landmark.y * height, 0, height - 1),
                        landmark.z,
                    )
                    for landmark in landmarks
                ],
                dtype=np.float32,
            )
            if index < len(result.hand_world_landmarks):
                world_points = np.asarray(
                    [(point.x, point.y, point.z) for point in result.hand_world_landmarks[index]],
                    dtype=np.float32,
                )
                points = np.concatenate((points, world_points), axis=1)
            category = result.handedness[index][0] if index < len(result.handedness) else None
            detections.append(
                HandDetection(
                    landmarks=points,
                    handedness_score=float(category.score) if category is not None else 0.0,
                    label=category.category_name.lower() if category is not None else "",
                )
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        return HandInference(tuple(detections), elapsed_ms)

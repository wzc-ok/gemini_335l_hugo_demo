"""Time-based playback of pre-painted, full-character RGBA animation frames."""

from __future__ import annotations

import bisect
import json
import time
from pathlib import Path

import cv2
import numpy as np


class FrameAnimationPlayer:
    BACKGROUND = (12, 17, 20)

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("type") != "full_body_frame_animation_prototype":
            raise ValueError("Unsupported frame animation manifest")
        canvas_width, canvas_height = manifest["canvas_size"]
        self.canvas_size = (int(canvas_width), int(canvas_height))
        sequence = manifest["sequence"]
        if not sequence or sequence[0]["pose"] != "idle":
            raise ValueError("Frame animation must start with an idle pose")

        self._poses: dict[str, np.ndarray] = {}
        self._sequence: list[str] = []
        self._ends_ms: list[int] = []
        elapsed = 0
        for entry in sequence:
            pose = str(entry["pose"])
            duration = int(entry["duration_ms"])
            if duration <= 0:
                raise ValueError("Frame duration must be positive")
            if pose not in self._poses:
                image_path = self.manifest_path.parent / entry["file"]
                image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                if image is None or image.ndim != 3 or image.shape[2] != 4:
                    raise ValueError(f"Animation frame must be RGBA: {image_path}")
                if (image.shape[1], image.shape[0]) != self.canvas_size:
                    raise ValueError(f"Animation frame size mismatch: {image_path}")
                self._poses[pose] = image
            elapsed += duration
            self._sequence.append(pose)
            self._ends_ms.append(elapsed)
        for pose, file_name in manifest.get("extra_poses", {}).items():
            if pose in self._poses:
                raise ValueError(f"Duplicate animation pose: {pose}")
            image_path = self.manifest_path.parent / file_name
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                raise ValueError(f"Animation frame must be RGBA: {image_path}")
            if (image.shape[1], image.shape[0]) != self.canvas_size:
                raise ValueError(f"Animation frame size mismatch: {image_path}")
            self._poses[pose] = image
        self.duration_ms = elapsed
        self._started_at: float | None = None
        self._render_cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    def trigger(self, now_s: float | None = None) -> None:
        self._started_at = time.monotonic() if now_s is None else now_s

    def current_pose(self, now_s: float | None = None) -> str:
        if self._started_at is None:
            return "idle"
        now = time.monotonic() if now_s is None else now_s
        elapsed_ms = max(0.0, (now - self._started_at) * 1000.0)
        if elapsed_ms >= self.duration_ms:
            self._started_at = None
            return "idle"
        return self._sequence[bisect.bisect_right(self._ends_ms, elapsed_ms)]

    @classmethod
    def _compose(cls, image: np.ndarray, width: int, height: int) -> np.ndarray:
        source_height, source_width = image.shape[:2]
        background = np.full((source_height, source_width, 3), cls.BACKGROUND, dtype=np.uint8)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        composed = (image[:, :, :3].astype(np.float32) * alpha + background * (1.0 - alpha)).astype(np.uint8)
        scale = min(width * 0.92 / source_width, height * 0.96 / source_height)
        resized_width = max(1, int(round(source_width * scale)))
        resized_height = max(1, int(round(source_height * scale)))
        resized = cv2.resize(composed, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        canvas = np.full((height, width, 3), cls.BACKGROUND, dtype=np.uint8)
        x0 = (width - resized_width) // 2
        y0 = (height - resized_height) // 2
        canvas[y0:y0 + resized_height, x0:x0 + resized_width] = resized
        return canvas

    def render(self, width: int, height: int, now_s: float | None = None) -> np.ndarray:
        key = (width, height)
        if key not in self._render_cache:
            self._render_cache[key] = {
                pose: self._compose(image, width, height)
                for pose, image in self._poses.items()
            }
        return self._render_cache[key][self.current_pose(now_s)].copy()

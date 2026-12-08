from __future__ import annotations

from dataclasses import dataclass

import numpy as np


HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17), (17, 5),
)


@dataclass(frozen=True)
class HandDetection:
    landmarks: np.ndarray
    handedness_score: float
    label: str = ""


@dataclass(frozen=True)
class HandInference:
    detections: tuple[HandDetection, ...]
    inference_ms: float


@dataclass(frozen=True)
class HandPose:
    side: str
    landmarks: np.ndarray
    handedness_score: float
    current: bool
    handedness_label: str = ""


@dataclass(frozen=True)
class HandFrame:
    hands: tuple[HandPose, ...] = ()

    def get(self, side: str) -> HandPose | None:
        return next((hand for hand in self.hands if hand.side == side), None)


@dataclass(frozen=True)
class HandWorkerResult:
    frame_id: int
    generation: int
    frame: HandFrame
    inference_ms: float
    completed_at_s: float

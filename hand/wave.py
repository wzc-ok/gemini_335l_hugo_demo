"""Detect a deliberate raised-palm side-to-side wave from tracked landmarks."""

from __future__ import annotations

from collections import deque

import numpy as np

from skeleton import SkeletonFrame

from .types import HandFrame, HandPose


class WaveDetector:
    """One-shot wave event for the viewer-left (body-right) hand."""

    def __init__(
        self,
        *,
        window_s: float = 1.2,
        cooldown_s: float = 1.6,
        leg_distance: float = 0.13,
    ) -> None:
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.leg_distance = leg_distance
        self._samples: deque[tuple[float, float]] = deque()
        self._last_trigger_s = float("-inf")

    def reset(self) -> None:
        self._samples.clear()
        self._last_trigger_s = float("-inf")

    @staticmethod
    def _open_palm(hand: HandPose) -> bool:
        points = hand.landmarks[:, :2]
        if len(points) < 21:
            return False
        wrist = points[0]
        extended = 0
        for tip, knuckle in ((8, 5), (12, 9), (16, 13), (20, 17)):
            root_distance = float(np.linalg.norm(points[knuckle] - wrist))
            tip_distance = float(np.linalg.norm(points[tip] - wrist))
            if root_distance > 4.0 and tip_distance > root_distance * 1.35:
                extended += 1
        return extended >= 3

    @staticmethod
    def _position(hand: HandPose, skeleton: SkeletonFrame) -> float | None:
        joints = skeleton.joints_2d
        if not (joints[2, 2] > 0 and joints[5, 2] > 0):
            return None
        shoulder = joints[2, :2]
        shoulder_span = float(np.linalg.norm(joints[5, :2] - shoulder))
        if shoulder_span < 30.0:
            return None
        palm = hand.landmarks[9, :2]
        wrist = hand.landmarks[0, :2]
        if not (np.isfinite(palm).all() and np.isfinite(wrist).all()):
            return None
        if wrist[1] > shoulder[1] + 0.35 * shoulder_span:
            return None
        return float((palm[0] - shoulder[0]) / shoulder_span)

    def update(self, hands: HandFrame | None, skeleton: SkeletonFrame | None, timestamp_s: float) -> bool:
        hand = hands.get("right") if hands is not None else None
        if hand is None or not hand.current or skeleton is None or not self._open_palm(hand):
            self._samples.clear()
            return False
        position = self._position(hand, skeleton)
        if position is None:
            self._samples.clear()
            return False
        if self._samples and timestamp_s - self._samples[-1][0] > 0.35:
            self._samples.clear()
        self._samples.append((timestamp_s, position))
        while self._samples and timestamp_s - self._samples[0][0] > self.window_s:
            self._samples.popleft()
        if timestamp_s - self._last_trigger_s < self.cooldown_s:
            return False
        if len(self._samples) < 5:
            return False

        values = [sample[1] for sample in self._samples]
        for middle in range(2, len(values) - 2):
            left, peak, right = values[:middle], values[middle], values[middle + 1:]
            if (
                peak - min(left) >= self.leg_distance
                and peak - min(right) >= self.leg_distance
            ) or (
                max(left) - peak >= self.leg_distance
                and max(right) - peak >= self.leg_distance
            ):
                self._last_trigger_s = timestamp_s
                self._samples.clear()
                return True
        return False

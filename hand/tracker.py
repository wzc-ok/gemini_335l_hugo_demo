from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from skeleton.filters import OneEuroFilter

from .types import HandDetection, HandFrame, HandPose


BODY_WRIST_IDS = {"right": 4, "left": 7}


@dataclass
class _TrackedHand:
    filters: list[OneEuroFilter] = field(
        default_factory=lambda: [OneEuroFilter(min_cutoff=1.8, beta=0.04) for _ in range(21)]
    )
    landmarks: np.ndarray | None = None
    handedness_score: float = 0.0
    handedness_label: str = ""
    missing_frames: int = 0

    def reset(self) -> None:
        for filter_instance in self.filters:
            filter_instance.reset()
        self.landmarks = None
        self.handedness_score = 0.0
        self.handedness_label = ""
        self.missing_frames = 0


class HandTracker:
    def __init__(self, hold_frames: int = 3, max_match_ratio: float = 0.16) -> None:
        self.hold_frames = hold_frames
        self.max_match_ratio = max_match_ratio
        self._states = {side: _TrackedHand() for side in BODY_WRIST_IDS}

    def reset(self) -> None:
        for state in self._states.values():
            state.reset()

    @staticmethod
    def _body_diagonal(body_pose: np.ndarray, image_shape) -> float:
        valid = body_pose[:, 2] > 0
        if valid.sum() < 2:
            return float(np.hypot(image_shape[1], image_shape[0]) * 0.4)
        extent = np.ptp(body_pose[valid, :2], axis=0)
        return max(float(np.hypot(extent[0], extent[1])), 1.0)

    def _associate(
        self,
        detections: tuple[HandDetection, ...],
        body_pose: np.ndarray | None,
        image_shape,
        other_poses: np.ndarray | None = None,
    ) -> dict[str, HandDetection]:
        if body_pose is None or not detections:
            return {}

        threshold = min(60.0, max(
            35.0, self._body_diagonal(body_pose, image_shape) * self.max_match_ratio
        ))
        other_wrists = []
        if other_poses is not None:
            for pose in other_poses:
                for wrist_id in BODY_WRIST_IDS.values():
                    if pose[wrist_id, 2] >= 0.25:
                        other_wrists.append(pose[wrist_id, :2])
        candidates = []
        for side, wrist_id in BODY_WRIST_IDS.items():
            if body_pose[wrist_id, 2] <= 0:
                continue
            body_wrist = body_pose[wrist_id, :2]
            for detection_id, detection in enumerate(detections):
                distance = float(np.linalg.norm(detection.landmarks[0, :2] - body_wrist))
                competing_distance = min(
                    (float(np.linalg.norm(detection.landmarks[0, :2] - wrist))
                     for wrist in other_wrists),
                    default=float("inf"),
                )
                if distance <= threshold and competing_distance > distance + 12.0:
                    candidates.append((distance, side, detection_id))

        assignments = {}
        used_detections = set()
        for _, side, detection_id in sorted(candidates):
            if side in assignments or detection_id in used_detections:
                continue
            assignments[side] = detections[detection_id]
            used_detections.add(detection_id)
        return assignments

    def update(
        self,
        detections: tuple[HandDetection, ...],
        body_pose: np.ndarray | None,
        image_shape,
        timestamp_s: float,
        other_poses: np.ndarray | None = None,
    ) -> HandFrame:
        assignments = self._associate(detections, body_pose, image_shape, other_poses)
        output = []

        for side in ("left", "right"):
            state = self._states[side]
            detection = assignments.get(side)
            if detection is not None:
                filtered = detection.landmarks.copy()
                for point_id in range(len(filtered)):
                    filtered[point_id, :2] = state.filters[point_id](
                        detection.landmarks[point_id, :2], timestamp_s
                    )
                state.landmarks = filtered
                state.handedness_score = detection.handedness_score
                state.handedness_label = detection.label
                state.missing_frames = 0
                output.append(HandPose(side, filtered.copy(), detection.handedness_score, True, detection.label))
                continue

            state.missing_frames += 1
            if state.landmarks is not None and state.missing_frames <= self.hold_frames:
                output.append(HandPose(side, state.landmarks.copy(), state.handedness_score, False, state.handedness_label))
            elif state.missing_frames > self.hold_frames:
                state.reset()

        return HandFrame(tuple(output))

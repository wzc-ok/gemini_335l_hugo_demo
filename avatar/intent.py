"""Stable audience presence and arm gestures for Hugo's authored animation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from hand import HandFrame
from skeleton import SkeletonFrame
from .thumbs_up import ThumbsUpDetector
from .ok_gesture import OkGestureDetector
from .peace_gesture import PeaceGestureDetector


@dataclass(frozen=True)
class AvatarIntent:
    present: bool = False
    right_raised: bool = False
    right_waving: bool = False
    left_raised: bool = False
    left_waving: bool = False
    both_raised: bool = False
    right_presenting: bool = False
    left_presenting: bool = False
    right_thumbs_up: bool = False
    left_thumbs_up: bool = False
    right_ok: bool = False
    left_ok: bool = False
    right_peace: bool = False
    left_peace: bool = False


class AvatarIntentDetector:
    """Recognize presence, arm gestures, and a confirmed hand thumbs-up."""

    def __init__(self) -> None:
        self._flags = {
            "present": False, "right": False, "left": False,
            "present_right": False, "present_left": False,
        }
        self._candidates: dict[str, bool | None] = {name: None for name in self._flags}
        self._candidate_since = {name: 0.0 for name in self._flags}
        self._last_arm_valid = {"right": float("-inf"), "left": float("-inf")}
        self._positions = {side: deque() for side in ("right", "left")}
        self._wave_until_s = {side: float("-inf") for side in ("right", "left")}
        self._gesture_zone = {side: False for side in ("right", "left")}
        self._thumb_detector = ThumbsUpDetector()
        self._ok_detector = OkGestureDetector()
        self._peace_detector = PeaceGestureDetector()
        self._debug: dict = {"body_valid": False, "present_pending": False}

    def reset(self) -> None:
        self.__init__()

    @property
    def raised(self) -> bool:
        return self._flags["right"] or self._flags["left"]

    @property
    def diagnostics(self) -> dict:
        """Current recognition evidence for the local preview; no frame data is stored."""
        return self._debug

    def _debounce(self, name: str, raw: bool, now_s: float, enter_s: float, leave_s: float) -> None:
        if raw == self._flags[name]:
            self._candidates[name] = None
        elif self._candidates[name] != raw:
            self._candidates[name] = raw
            self._candidate_since[name] = now_s
        elif now_s - self._candidate_since[name] >= (enter_s if raw else leave_s):
            self._flags[name] = raw
            self._candidates[name] = None

    @staticmethod
    def _valid(joints: np.ndarray | None, *indices: int) -> bool:
        return joints is not None and all(
            joints[index, 2] >= 0.35 and np.isfinite(joints[index, :2]).all()
            for index in indices
        )

    def update(self, skeleton: SkeletonFrame | None, now_s: float,
               hands: HandFrame | None = None, hand_source_frame_id: int | None = None) -> AvatarIntent:
        joints = skeleton.joints_2d if skeleton is not None else None
        shoulders_valid = self._valid(joints, 2, 5)
        span = float(np.linalg.norm(joints[2, :2] - joints[5, :2])) if shoulders_valid else 0.0
        shoulders_valid = shoulders_valid and span >= 30.0
        # Shoulder-like lines in the background can look like a person.
        # Require at least one wrist or hip in addition to both shoulders.
        wrist_or_hip_visible = any(
            self._valid(joints, index) for index in (4, 7, 8, 11)
        )
        body_valid = shoulders_valid and wrist_or_hip_visible
        self._debounce("present", body_valid, now_s, 0.35, 0.7)

        arm_debug = {}
        for side, shoulder_id, elbow_id, wrist_id, other_shoulder_id in (
            ("right", 2, 3, 4, 5), ("left", 5, 6, 7, 2),
        ):
            wrist_confidence = float(joints[wrist_id, 2]) if joints is not None else 0.0
            if not math.isfinite(wrist_confidence):
                wrist_confidence = 0.0
            wrist_valid = body_valid and self._valid(joints, wrist_id)
            raw_raised = False
            if wrist_valid:
                self._last_arm_valid[side] = now_s
                shoulder, wrist = joints[shoulder_id, :2], joints[wrist_id, :2]
                threshold = 0.35 if self._flags[side] else 0.12
                raw_raised = bool(wrist[1] <= shoulder[1] + threshold * span)
                self._debounce(side, raw_raised, now_s, 0.12, 0.18)
            elif now_s - self._last_arm_valid[side] > 0.3:
                self._debounce(side, False, now_s, 0.12, 0.18)
            raw_presenting = False
            if wrist_valid and self._valid(joints, elbow_id):
                shoulder = joints[shoulder_id, :2]
                elbow = joints[elbow_id, :2]
                wrist = joints[wrist_id, :2]
                shoulder_gap_x = float(shoulder[0] - joints[other_shoulder_id, 0])
                if abs(shoulder_gap_x) >= 0.55 * span:
                    outward = 1.0 if shoulder_gap_x > 0 else -1.0
                    wrist_out = float((wrist[0] - shoulder[0]) * outward / span)
                    elbow_out = float((elbow[0] - shoulder[0]) * outward / span)
                    upper = elbow - shoulder
                    lower = wrist - elbow
                    lengths = float(np.linalg.norm(upper) * np.linalg.norm(lower))
                    straightness = float(np.dot(upper, lower) / lengths) if lengths > 1e-6 else -1.0
                    raw_presenting = (
                        wrist_out >= 0.55
                        and 0.20 <= elbow_out <= wrist_out - 0.10
                        and abs(float(wrist[1] - shoulder[1])) <= 0.18 * span
                        and abs(float(elbow[1] - shoulder[1])) <= 0.22 * span
                        and straightness >= 0.70
                    )
            present_name = f"present_{side}"
            self._debounce(present_name, raw_presenting, now_s, 0.30, 0.18)
            arm_debug[side] = {
                "wrist_valid": bool(wrist_valid),
                "wrist_confidence": round(max(0.0, min(wrist_confidence, 1.0)), 2),
                "raw_raised": raw_raised,
                "raised_pending": self._candidates[side] is True,
                "raised_stable": self._flags[side],
                "raw_presenting": bool(raw_presenting),
                "presenting_pending": self._candidates[present_name] is True,
                "presenting_stable": self._flags[present_name],
            }

        right_raised = self._flags["right"]
        left_raised = self._flags["left"]
        both_raised = self._flags["present"] and right_raised and left_raised
        for side, shoulder_id, wrist_id in (("right", 2, 4), ("left", 5, 7)):
            positions = self._positions[side]
            if not self._flags[side] or both_raised or not body_valid or not self._valid(joints, wrist_id):
                positions.clear()
                if not self._flags[side] or both_raised:
                    self._wave_until_s[side] = float("-inf")
                continue
            shoulder, wrist = joints[shoulder_id, :2], joints[wrist_id, :2]
            position = float((wrist[0] - shoulder[0]) / span)
            if not math.isfinite(position):
                continue
            if positions and now_s - positions[-1][0] > 0.35:
                positions.clear()
            positions.append((now_s, position))
            while positions and now_s - positions[0][0] > 0.9:
                positions.popleft()
            values = [value for _, value in positions]
            if len(values) >= 5 and positions[-1][0] - positions[0][0] >= 0.28:
                for middle in range(2, len(values) - 2):
                    if (positions[middle][0] - positions[0][0] < 0.08
                            or positions[-1][0] - positions[middle][0] < 0.08):
                        continue
                    peak = values[middle]
                    if (
                        peak - min(values[:middle]) >= 0.18
                        and peak - min(values[middle + 1:]) >= 0.18
                    ) or (
                        max(values[:middle]) - peak >= 0.18
                        and max(values[middle + 1:]) - peak >= 0.18
                    ):
                        self._wave_until_s[side] = now_s + 0.75
                        positions.clear()
                        break

        thumb_stable = self._thumb_detector.update(hands, hand_source_frame_id, now_s, body_valid)
        ok_stable = self._ok_detector.update(hands, hand_source_frame_id, now_s, body_valid)
        peace_stable = self._peace_detector.update(hands, hand_source_frame_id, now_s, body_valid)
        thumb_ready = {}
        ok_ready = {}
        peace_ready = {}
        for side, shoulder_id, wrist_id, hip_id in (("right", 2, 4, 8), ("left", 5, 7, 11)):
            wrist_valid = body_valid and self._valid(joints, wrist_id)
            hip_valid = self._valid(joints, hip_id) if wrist_valid else False
            # Let a confirmed hand shape work down to the hip. If the hip is
            # outside the camera view, estimate a conservative torso boundary.
            if wrist_valid:
                shoulder_y = float(joints[shoulder_id, 1])
                hip_y = float(joints[hip_id, 1]) if hip_valid else shoulder_y
                use_hip = hip_valid and hip_y >= shoulder_y + 0.35 * span
                limit_y = (hip_y + 0.08 * span) if use_hip else (shoulder_y + 1.25 * span)
                exit_margin = 0.10 * span if self._gesture_zone[side] else 0.0
                height_allowed = bool(joints[wrist_id, 1] <= limit_y + exit_margin)
            else:
                use_hip = False
                height_allowed = False
            self._gesture_zone[side] = bool(
                height_allowed and (thumb_stable[side] or ok_stable[side] or peace_stable[side])
            )
            thumb_ready[side] = bool(
                self._flags["present"] and height_allowed
                and thumb_stable[side]
            )
            ok_ready[side] = bool(
                self._flags["present"] and height_allowed
                and ok_stable[side]
            )
            peace_ready[side] = bool(
                self._flags["present"] and height_allowed
                and peace_stable[side]
            )
            arm_debug[side].update(self._thumb_detector.diagnostics[side])
            arm_debug[side].update(self._ok_detector.diagnostics[side])
            arm_debug[side].update(self._peace_detector.diagnostics[side])
            hand = hands.get(side) if hands is not None else None
            arm_debug[side]["peace_checks"] = (
                PeaceGestureDetector.evidence(hand.landmarks)
                if hand is not None and hand.current else None
            )
            arm_debug[side]["gesture_height_allowed"] = height_allowed
            arm_debug[side]["gesture_height_source"] = "hip" if use_hip else "shoulder_estimate"

        intent = AvatarIntent(
            present=self._flags["present"],
            right_raised=right_raised,
            right_waving=right_raised and not both_raised and now_s < self._wave_until_s["right"],
            left_raised=left_raised,
            left_waving=left_raised and not both_raised and now_s < self._wave_until_s["left"],
            both_raised=both_raised,
            right_presenting=self._flags["present"] and right_raised and not both_raised and self._flags["present_right"],
            left_presenting=self._flags["present"] and left_raised and not both_raised and self._flags["present_left"],
            right_thumbs_up=thumb_ready["right"],
            left_thumbs_up=thumb_ready["left"],
            right_ok=ok_ready["right"],
            left_ok=ok_ready["left"],
            right_peace=peace_ready["right"],
            left_peace=peace_ready["left"],
        )
        for side in ("right", "left"):
            arm_debug[side]["wave_samples"] = len(self._positions[side])
        self._debug = {
            "body_valid": bool(body_valid),
            "shoulders_valid": bool(shoulders_valid),
            "wrist_or_hip_visible": bool(wrist_or_hip_visible),
            "present_pending": self._candidates["present"] is True,
            "right": arm_debug["right"],
            "left": arm_debug["left"],
        }
        return intent

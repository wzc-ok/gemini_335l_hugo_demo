"""Fresh hand-landmark evidence for a deliberate thumbs-up gesture."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hand import HandFrame


@dataclass
class _SideState:
    raw: bool = False
    stable: bool = False
    current: bool = False
    samples: int = 0
    candidate_since: float | None = None
    release_since: float | None = None
    last_evidence_s: float = float("-inf")


class ThumbsUpDetector:
    """Require several distinct current hand results before declaring a gesture."""

    def __init__(self) -> None:
        self._last_source_frame_id: int | None = None
        self._sides = {side: _SideState() for side in ("right", "left")}

    @staticmethod
    def matches(landmarks: np.ndarray) -> bool:
        points = np.asarray(landmarks)
        if points.ndim != 2 or points.shape[0] < 21 or points.shape[1] < 2 or not np.isfinite(points[:21, :2]).all():
            return False
        xy = points[:21, :2].astype(np.float64)
        palm = max(float(np.linalg.norm(xy[0] - xy[9])),
                   float(np.linalg.norm(xy[5] - xy[17])))
        if palm < 8.0:
            return False

        thumb_base, thumb_joint, thumb_tip = xy[2], xy[3], xy[4]
        thumb_vector = thumb_tip - thumb_base
        upper, lower = thumb_joint - thumb_base, thumb_tip - thumb_joint
        length_product = float(np.linalg.norm(upper) * np.linalg.norm(lower))
        thumb_straight = float(np.dot(upper, lower) / length_product) if length_product > 1e-6 else -1.0
        thumb_up = (
            thumb_vector[1] <= -0.45 * palm
            and abs(thumb_vector[0]) <= -0.8 * thumb_vector[1]
            and np.linalg.norm(thumb_vector) >= 0.55 * palm
            and thumb_straight >= 0.3
        )
        if not thumb_up:
            return False

        folded = []
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            first = float(np.linalg.norm(xy[pip] - xy[mcp]))
            full = float(np.linalg.norm(xy[tip] - xy[mcp]))
            folded.append(first >= 0.10 * palm and full <= 1.55 * first)
        return folded[0] and folded[1] and sum(folded) >= 3

    @staticmethod
    def _observe(state: _SideState, raw: bool, now_s: float) -> None:
        if raw:
            if not state.raw or state.candidate_since is None:
                state.candidate_since = now_s
                state.samples = 0
            state.samples += 1
            state.raw = True
            state.release_since = None
            if state.samples >= 3 and now_s - state.candidate_since >= 0.22:
                state.stable = True
            return
        state.raw = False
        state.samples = 0
        state.candidate_since = None
        if state.stable:
            if state.release_since is None:
                state.release_since = now_s
            elif now_s - state.release_since >= 0.18:
                state.stable = False

    def update(
        self,
        hands: HandFrame | None,
        source_frame_id: int | None,
        now_s: float,
        body_valid: bool,
    ) -> dict[str, bool]:
        fresh = source_frame_id is not None and source_frame_id != self._last_source_frame_id
        if fresh:
            self._last_source_frame_id = source_frame_id
            for side, state in self._sides.items():
                hand = hands.get(side) if hands is not None and body_valid else None
                state.current = bool(hand is not None and hand.current)
                state.last_evidence_s = now_s
                raw = bool(state.current and self.matches(hand.landmarks))
                self._observe(state, raw, now_s)
        else:
            for state in self._sides.values():
                if not body_valid or now_s - state.last_evidence_s > 0.25:
                    state.current = False
                    self._observe(state, False, now_s)
        return {side: state.stable for side, state in self._sides.items()}

    @property
    def diagnostics(self) -> dict[str, dict]:
        return {
            side: {
                "hand_current": state.current,
                "thumbs_raw": state.raw,
                "thumbs_pending": state.raw and not state.stable,
                "thumbs_stable": state.stable,
                "thumbs_samples": state.samples,
            }
            for side, state in self._sides.items()
        }

"""Recognize a held thumb-and-index OK ring from current hand landmarks."""

from __future__ import annotations

import numpy as np

from .thumbs_up import ThumbsUpDetector


class OkGestureDetector(ThumbsUpDetector):
    """Use the same fresh-result debounce as thumbs-up for a distinct hand shape."""

    @staticmethod
    def matches(landmarks: np.ndarray) -> bool:
        points = np.asarray(landmarks)
        if (points.ndim != 2 or points.shape[0] < 21 or points.shape[1] < 2
                or not np.isfinite(points[:21, :2]).all()):
            return False
        xy = points[:21, :2].astype(np.float64)
        palm = max(float(np.linalg.norm(xy[0] - xy[9])),
                   float(np.linalg.norm(xy[5] - xy[17])))
        if palm < 8.0:
            return False

        # The thumb and index tips meet away from the index knuckle, forming a ring.
        tip_gap = float(np.linalg.norm(xy[4] - xy[8]))
        ring = (tip_gap <= 0.30 * palm
                and np.linalg.norm(xy[4] - xy[5]) >= 0.32 * palm
                and np.linalg.norm(xy[8] - xy[6]) >= 0.20 * palm)
        if not ring:
            return False

        # The other three fingers must be visibly extended, unlike a fist or thumbs-up.
        for mcp, pip, tip in ((9, 10, 12), (13, 14, 16), (17, 18, 20)):
            first = float(np.linalg.norm(xy[pip] - xy[mcp]))
            full = float(np.linalg.norm(xy[tip] - xy[mcp]))
            if (first < 0.10 * palm or full < 1.65 * first
                    or np.linalg.norm(xy[tip] - xy[0]) <= np.linalg.norm(xy[pip] - xy[0])):
                return False
        return True

    @property
    def diagnostics(self) -> dict[str, dict]:
        return {
            side: {key.replace("thumbs_", "ok_"): value for key, value in values.items()}
            for side, values in super().diagnostics.items()
        }

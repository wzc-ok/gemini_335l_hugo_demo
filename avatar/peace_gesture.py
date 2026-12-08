"""Recognize a held two-finger peace sign from current hand landmarks."""

from __future__ import annotations

import numpy as np

from .thumbs_up import ThumbsUpDetector


class PeaceGestureDetector(ThumbsUpDetector):
    """Use the same fresh-frame debounce as OK and thumbs-up."""

    # Small hands in the 640x400 preview can place curled fingertips farther
    # from their knuckles than the idealized reference pose.
    FOLDED_RATIO_LIMIT = 1.85
    WORLD_FOLDED_RATIO_LIMIT = 2.7
    WORLD_BEND_STRAIGHTNESS_LIMIT = 0.35

    @staticmethod
    def evidence(landmarks: np.ndarray) -> dict:
        """Expose only geometric checks, never the camera hand coordinates."""
        points = np.asarray(landmarks)
        if (points.ndim != 2 or points.shape[0] < 21 or points.shape[1] < 2
                or not np.isfinite(points[:21, :2]).all()):
            return {"valid": False}
        xy = points[:21, :2].astype(np.float64)
        palm = max(float(np.linalg.norm(xy[0] - xy[9])),
                   float(np.linalg.norm(xy[5] - xy[17])))
        if palm < 8.0:
            return {"valid": False, "palm_px": round(palm, 1)}

        # Index and middle fingers extend away from the palm; both remaining
        # fingers curl in. The thumb may rest across or beside the curled pair.
        evidence = {"valid": True, "palm_px": round(palm, 1)}
        for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12)):
            first = float(np.linalg.norm(xy[pip] - xy[mcp]))
            full = float(np.linalg.norm(xy[tip] - xy[mcp]))
            upper = xy[dip] - xy[pip]
            lower = xy[tip] - xy[dip]
            length_product = float(np.linalg.norm(upper) * np.linalg.norm(lower))
            straightness = float(np.dot(upper, lower) / length_product) if length_product > 1e-6 else -1.0
            name = "index" if mcp == 5 else "middle"
            evidence[f"{name}_ratio"] = round(full / first, 2) if first > 1e-6 else 0.0
            evidence[f"{name}_extended"] = bool(
                first >= 0.10 * palm and full >= 1.65 * first
                and np.linalg.norm(xy[tip] - xy[0]) > np.linalg.norm(xy[pip] - xy[0]) + 0.20 * palm
                and straightness >= 0.20
            )
        for mcp, pip, tip in ((13, 14, 16), (17, 18, 20)):
            first = float(np.linalg.norm(xy[pip] - xy[mcp]))
            full = float(np.linalg.norm(xy[tip] - xy[mcp]))
            name = "ring" if mcp == 13 else "pinky"
            evidence[f"{name}_ratio"] = round(full / first, 2) if first > 1e-6 else 0.0
            image_folded = bool(
                first >= 0.10 * palm and full <= PeaceGestureDetector.FOLDED_RATIO_LIMIT * first
            )
            world_folded = False
            if points.shape[1] >= 6 and np.isfinite(points[[mcp, pip, tip], 3:6]).all():
                world = points[:, 3:6].astype(np.float64)
                world_first = float(np.linalg.norm(world[pip] - world[mcp]))
                world_full = float(np.linalg.norm(world[tip] - world[mcp]))
                evidence[f"{name}_world_ratio"] = round(world_full / world_first, 2) if world_first > 1e-6 else 0.0
                bend_a = world[pip] - world[mcp]
                bend_b = world[tip] - world[pip]
                bend_length = float(np.linalg.norm(bend_a) * np.linalg.norm(bend_b))
                straightness = float(np.dot(bend_a, bend_b) / bend_length) if bend_length > 1e-6 else 1.0
                evidence[f"{name}_world_straightness"] = round(straightness, 2)
                world_folded = bool(
                    world_first > 1e-6
                    and world_full <= PeaceGestureDetector.WORLD_FOLDED_RATIO_LIMIT * world_first
                    and straightness <= PeaceGestureDetector.WORLD_BEND_STRAIGHTNESS_LIMIT
                )
            evidence[f"{name}_folded"] = image_folded or world_folded

        tip_gap = float(np.linalg.norm(xy[8] - xy[12]))
        base_gap = float(np.linalg.norm(xy[5] - xy[9]))
        evidence["spread_ratio"] = round(tip_gap / palm, 2)
        evidence["v_spread"] = bool(tip_gap >= 0.38 * palm and tip_gap >= base_gap + 0.15 * palm)
        return evidence

    @staticmethod
    def matches(landmarks: np.ndarray) -> bool:
        evidence = PeaceGestureDetector.evidence(landmarks)
        return bool(evidence.get("valid") and all(evidence[name] for name in (
            "index_extended", "middle_extended", "ring_folded", "pinky_folded", "v_spread",
        )))

    @property
    def diagnostics(self) -> dict[str, dict]:
        return {
            side: {key.replace("thumbs_", "peace_"): value for key, value in values.items()}
            for side, values in super().diagnostics.items()
        }

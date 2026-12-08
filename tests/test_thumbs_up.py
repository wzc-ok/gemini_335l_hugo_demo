from __future__ import annotations

import unittest

import numpy as np

from avatar.thumbs_up import ThumbsUpDetector
from hand import HandFrame, HandPose


def thumb_points() -> np.ndarray:
    points = np.zeros((21, 3), np.float32)
    xy = {
        0: (100, 150), 1: (78, 136), 2: (67, 122), 3: (65, 94), 4: (64, 66),
        5: (85, 110), 6: (80, 94), 7: (86, 104), 8: (91, 110),
        9: (100, 105), 10: (100, 88), 11: (105, 101), 12: (105, 110),
        13: (115, 110), 14: (120, 95), 15: (115, 105), 16: (110, 112),
        17: (125, 120), 18: (135, 110), 19: (125, 120), 20: (120, 122),
    }
    for index, coord in xy.items():
        points[index, :2] = coord
    return points


def hand_frame(side: str, points: np.ndarray, current: bool = True) -> HandFrame:
    return HandFrame((HandPose(side, points, 0.95, current, side),))


class ThumbsUpTests(unittest.TestCase):
    def test_thumb_shape_excludes_open_hand_fist_and_pointing(self) -> None:
        points = thumb_points()
        self.assertTrue(ThumbsUpDetector.matches(points))
        open_hand = points.copy()
        open_hand[8, :2] = (82, 62)
        open_hand[12, :2] = (100, 52)
        self.assertFalse(ThumbsUpDetector.matches(open_hand))
        fist = points.copy()
        fist[4, :2] = (72, 119)
        self.assertFalse(ThumbsUpDetector.matches(fist))
        pointing = points.copy()
        pointing[8, :2] = (82, 58)
        self.assertFalse(ThumbsUpDetector.matches(pointing))
        self.assertFalse(ThumbsUpDetector.matches(np.zeros((21, 3), np.float32)))

    def test_requires_distinct_current_results_and_expires(self) -> None:
        detector = ThumbsUpDetector()
        right = hand_frame("right", thumb_points())
        self.assertFalse(detector.update(right, 1, 0.0, True)["right"])
        for now in (0.03, 0.06, 0.09):
            self.assertFalse(detector.update(right, 1, now, True)["right"])
        self.assertFalse(detector.update(right, 2, 0.12, True)["right"])
        self.assertTrue(detector.update(right, 3, 0.25, True)["right"])
        self.assertFalse(detector.update(None, 3, 0.7, True)["left"])
        self.assertFalse(detector.update(None, 3, 0.9, True)["right"])
        self.assertFalse(detector.update(hand_frame("left", thumb_points(), False), 4, 1.0, True)["left"])

    def test_left_and_right_are_independent(self) -> None:
        detector = ThumbsUpDetector()
        left = hand_frame("left", thumb_points())
        for source_id, now in ((1, 0.0), (2, 0.12), (3, 0.25)):
            states = detector.update(left, source_id, now, True)
        self.assertTrue(states["left"])
        self.assertFalse(states["right"])


if __name__ == "__main__":
    unittest.main()

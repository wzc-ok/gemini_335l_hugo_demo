from __future__ import annotations

import unittest

import numpy as np

from avatar.ok_gesture import OkGestureDetector
from avatar.thumbs_up import ThumbsUpDetector
from hand import HandFrame, HandPose
from test_thumbs_up import thumb_points


def ok_points() -> np.ndarray:
    points = thumb_points()
    points[4, :2] = (72, 84)
    points[8, :2] = (73, 84)
    points[10, :2] = (100, 85)
    points[12, :2] = (100, 45)
    points[14, :2] = (120, 90)
    points[16, :2] = (125, 50)
    points[18, :2] = (137, 100)
    points[20, :2] = (150, 65)
    return points


class OkGestureTests(unittest.TestCase):
    def test_shape_is_distinct_from_thumbs_open_hand_and_fist(self) -> None:
        points = ok_points()
        self.assertTrue(OkGestureDetector.matches(points))
        self.assertFalse(ThumbsUpDetector.matches(points))
        self.assertFalse(OkGestureDetector.matches(thumb_points()))
        open_hand = points.copy()
        open_hand[8, :2] = (75, 40)
        self.assertFalse(OkGestureDetector.matches(open_hand))
        fist = points.copy()
        fist[12, :2] = (105, 110)
        self.assertFalse(OkGestureDetector.matches(fist))
        self.assertFalse(OkGestureDetector.matches(np.zeros((21, 3), np.float32)))

    def test_uses_distinct_current_frames_and_left_right_are_separate(self) -> None:
        detector = OkGestureDetector()
        hands = HandFrame((HandPose("left", ok_points(), 0.95, True, "left"),))
        self.assertFalse(detector.update(hands, 1, 0.0, True)["left"])
        self.assertFalse(detector.update(hands, 1, 0.1, True)["left"])
        self.assertFalse(detector.update(hands, 2, 0.12, True)["left"])
        states = detector.update(hands, 3, 0.25, True)
        self.assertTrue(states["left"])
        self.assertFalse(states["right"])
        self.assertTrue(detector.diagnostics["left"]["ok_stable"])
        detector.update(None, 3, 0.7, True)
        self.assertFalse(detector.update(None, 3, 0.9, True)["left"])


if __name__ == "__main__":
    unittest.main()

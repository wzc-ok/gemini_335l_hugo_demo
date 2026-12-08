from __future__ import annotations

import unittest

import numpy as np

from avatar.ok_gesture import OkGestureDetector
from avatar.peace_gesture import PeaceGestureDetector
from avatar.thumbs_up import ThumbsUpDetector
from hand import HandFrame, HandPose
from test_ok_gesture import ok_points
from test_thumbs_up import thumb_points


def peace_points() -> np.ndarray:
    points = thumb_points()
    for index, xy in {
        2: (75, 125), 3: (90, 120), 4: (105, 117),
        6: (75, 90), 7: (65, 68), 8: (55, 50),
        10: (105, 83), 11: (112, 61), 12: (118, 43),
    }.items():
        points[index, :2] = xy
    return points


class PeaceGestureTests(unittest.TestCase):
    def test_v_shape_is_distinct_from_other_hand_shapes(self) -> None:
        points = peace_points()
        self.assertTrue(PeaceGestureDetector.matches(points))
        self.assertFalse(OkGestureDetector.matches(points))
        self.assertFalse(ThumbsUpDetector.matches(points))
        self.assertFalse(PeaceGestureDetector.matches(ok_points()))
        self.assertFalse(PeaceGestureDetector.matches(thumb_points()))
        open_hand = points.copy()
        open_hand[16, :2] = (130, 45)
        self.assertFalse(PeaceGestureDetector.matches(open_hand))
        one_finger = points.copy()
        one_finger[12, :2] = (105, 110)
        self.assertFalse(PeaceGestureDetector.matches(one_finger))
        joined_fingers = points.copy()
        joined_fingers[12, :2] = (58, 47)
        self.assertFalse(PeaceGestureDetector.matches(joined_fingers))
        partly_curled = points.copy()
        partly_curled[16, :2] = (115, 82)
        partly_curled[20, :2] = (125, 95)
        self.assertTrue(PeaceGestureDetector.matches(partly_curled))
        self.assertFalse(PeaceGestureDetector.matches(np.zeros((21, 3), np.float32)))

    def test_palm_facing_camera_uses_world_landmarks_for_curled_fingers(self) -> None:
        points = peace_points()
        front = np.concatenate((points, points[:, :3] * 0.001), axis=1)
        for mcp, pip in ((13, 14), (17, 18)):
            front[pip, :2] = front[mcp, :2] + (front[pip, :2] - front[mcp, :2]) * 0.1
        checks = PeaceGestureDetector.evidence(front)
        self.assertGreater(checks["ring_ratio"], PeaceGestureDetector.FOLDED_RATIO_LIMIT)
        self.assertGreater(checks["pinky_ratio"], PeaceGestureDetector.FOLDED_RATIO_LIMIT)
        self.assertTrue(PeaceGestureDetector.matches(front))

        front[17, 3:6] = (0.0, 0.0, 0.0)
        front[18, 3:6] = (0.0, 0.01, 0.0)
        front[20, 3:6] = (0.023, 0.011, 0.0)
        self.assertGreater(PeaceGestureDetector.evidence(front)["pinky_world_ratio"], 2.2)
        self.assertTrue(PeaceGestureDetector.matches(front))

        open_hand = points.copy()
        open_hand[16, :2] = (130, 45)
        open_hand[20, :2] = (145, 50)
        open_front = np.concatenate((open_hand, open_hand[:, :3] * 0.001), axis=1)
        self.assertFalse(PeaceGestureDetector.matches(open_front))

        # A nearly straight finger can have a similar 3D distance ratio;
        # the bend check prevents it from counting as curled.
        for mcp, pip, tip in ((13, 14, 16), (17, 18, 20)):
            open_front[mcp, 3:6] = (0.0, 0.0, 0.0)
            open_front[pip, 3:6] = (0.0, 0.01, 0.0)
            open_front[tip, 3:6] = (0.0, 0.021, 0.0)
            open_front[pip, :2] = open_front[mcp, :2]
        self.assertFalse(PeaceGestureDetector.evidence(open_front)["pinky_folded"])
        self.assertFalse(PeaceGestureDetector.matches(open_front))

    def test_fresh_results_confirm_and_expire_independently(self) -> None:
        detector = PeaceGestureDetector()
        right = HandFrame((HandPose("right", peace_points(), 0.95, True, "right"),))
        self.assertFalse(detector.update(right, 1, 0.0, True)["right"])
        self.assertFalse(detector.update(right, 1, 0.12, True)["right"])
        self.assertFalse(detector.update(right, 2, 0.12, True)["right"])
        self.assertTrue(detector.update(right, 3, 0.25, True)["right"])
        self.assertFalse(detector.update(right, 3, 0.25, True)["left"])
        self.assertTrue(detector.diagnostics["right"]["peace_stable"])
        detector.update(None, 3, 0.7, True)
        self.assertFalse(detector.update(None, 3, 0.9, True)["right"])


if __name__ == "__main__":
    unittest.main()

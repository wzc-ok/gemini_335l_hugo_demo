from __future__ import annotations

import unittest

import numpy as np

from hand import HandFrame, HandPose, WaveDetector
from skeleton import SkeletonFrame


def body() -> SkeletonFrame:
    joints = np.zeros((18, 3), dtype=np.float32)
    joints[2] = (250.0, 220.0, 0.9)
    joints[5] = (450.0, 220.0, 0.9)
    return SkeletonFrame(joints, np.full((18, 4), np.nan, np.float32), np.zeros(18, dtype=bool))


def hand(x: float, *, y: float = 190.0, open_palm: bool = True, side: str = "right", current: bool = True) -> HandFrame:
    points = np.zeros((21, 3), dtype=np.float32)
    points[0, :2] = (x, y)
    for tip, knuckle in ((8, 5), (12, 9), (16, 13), (20, 17)):
        points[knuckle, :2] = (x, y - 40.0)
        points[tip, :2] = (x, y - (95.0 if open_palm else 45.0))
    return HandFrame((HandPose(side, points, 0.9, current),))


class WaveDetectorTests(unittest.TestCase):
    def test_raised_open_palm_out_and_back_triggers_once(self) -> None:
        detector = WaveDetector()
        results = [detector.update(hand(x), body(), 1.0 + index * 0.1) for index, x in enumerate((130, 110, 90, 105, 130))]
        self.assertEqual(results, [False, False, False, False, True])
        cooldown = [detector.update(hand(x), body(), 1.5 + index * 0.1) for index, x in enumerate((130, 110, 90, 105, 130))]
        self.assertFalse(any(cooldown))
        later = [detector.update(hand(x), body(), 3.2 + index * 0.1) for index, x in enumerate((130, 110, 90, 105, 130))]
        self.assertEqual(later, [False, False, False, False, True])

    def test_jitter_lowered_closed_or_wrong_hand_does_not_trigger(self) -> None:
        for make_frame in (
            lambda x: hand(x, y=310.0),
            lambda x: hand(x, open_palm=False),
            lambda x: hand(x, side="left"),
            lambda x: hand(x, current=False),
        ):
            detector = WaveDetector()
            self.assertFalse(any(detector.update(make_frame(x), body(), index * 0.1) for index, x in enumerate((130, 110, 90, 105, 130))))
        detector = WaveDetector()
        self.assertFalse(any(detector.update(hand(x), body(), index * 0.1) for index, x in enumerate((130, 132, 129, 131, 130))))

    def test_stale_hand_breaks_a_partial_wave(self) -> None:
        detector = WaveDetector()
        for index, x in enumerate((130, 110, 90)):
            self.assertFalse(detector.update(hand(x), body(), 1.0 + index * 0.1))
        self.assertFalse(detector.update(hand(90, current=False), body(), 1.3))
        self.assertFalse(detector.update(hand(105), body(), 1.4))
        self.assertFalse(detector.update(hand(130), body(), 1.5))


if __name__ == "__main__":
    unittest.main()

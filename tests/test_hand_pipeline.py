from __future__ import annotations

import unittest

import numpy as np

from hand import HandDetection, HandTracker, HandWorker


def make_hand(wrist_x: float, wrist_y: float, score: float = 0.9) -> HandDetection:
    landmarks = np.zeros((21, 3), dtype=np.float32)
    for point_id in range(21):
        landmarks[point_id] = (wrist_x + point_id, wrist_y + point_id * 0.5, point_id * 0.01)
    return HandDetection(landmarks, score)


class HandTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.body = np.zeros((18, 3), dtype=np.float32)
        self.body[4] = (100.0, 120.0, 0.9)
        self.body[7] = (300.0, 120.0, 0.9)

    def test_hands_are_associated_with_nearest_body_wrists(self) -> None:
        tracker = HandTracker()
        result = tracker.update(
            (make_hand(302.0, 121.0), make_hand(98.0, 119.0)),
            self.body,
            (480, 640, 3),
            1.0,
        )
        self.assertAlmostEqual(float(result.get("left").landmarks[0, 0]), 302.0)
        self.assertAlmostEqual(float(result.get("right").landmarks[0, 0]), 98.0)

    def test_missing_hand_is_held_for_three_frames(self) -> None:
        tracker = HandTracker(hold_frames=3)
        tracker.update((make_hand(100.0, 120.0),), self.body, (480, 640, 3), 1.0)
        for frame in range(1, 4):
            result = tracker.update((), self.body, (480, 640, 3), 1.0 + frame / 30)
            self.assertIsNotNone(result.get("right"))
            self.assertFalse(result.get("right").current)
        result = tracker.update((), self.body, (480, 640, 3), 1.2)
        self.assertIsNone(result.get("right"))

    def test_unrelated_hand_is_not_attached_to_primary_person(self) -> None:
        tracker = HandTracker()
        result = tracker.update(
            (make_hand(600.0, 400.0),),
            self.body,
            (480, 640, 3),
            1.0,
        )
        self.assertEqual(result.hands, ())

    def test_nearby_person_hand_is_rejected_even_near_selected_wrist(self) -> None:
        other = np.zeros((1, 18, 3), dtype=np.float32)
        other[0, 4] = (310.0, 120.0, 0.9)
        result = HandTracker().update(
            (make_hand(307.0, 120.0),),
            self.body,
            (480, 640, 3),
            1.0,
            other,
        )
        self.assertEqual(result.hands, ())

    def test_ambiguous_overlapping_wrists_do_not_draw_a_hand(self) -> None:
        other = np.zeros((1, 18, 3), dtype=np.float32)
        other[0, 4] = (109.0, 120.0, 0.9)
        result = HandTracker().update(
            (make_hand(102.0, 120.0),),
            self.body,
            (480, 640, 3),
            1.0,
            other,
        )
        self.assertEqual(result.hands, ())

    def test_hand_inference_masks_distant_people(self) -> None:
        image = np.full((480, 640, 3), 255, dtype=np.uint8)
        masked = HandWorker._primary_image(image, self.body)
        self.assertEqual(int(masked[120, 100, 0]), 255)
        self.assertEqual(int(masked[120, 500, 0]), 0)


if __name__ == "__main__":
    unittest.main()

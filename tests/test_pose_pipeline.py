from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from pose import OpenVinoPoseEstimator, PrimaryPersonSelector
from pose.openpose_decoder import OpenPoseDecoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PosePipelineTests(unittest.TestCase):
    @staticmethod
    def person(x: float) -> np.ndarray:
        pose = np.zeros((18, 3), dtype=np.float32)
        for joint, dx, dy in ((1, 0, 0), (2, -20, 0), (5, 20, 0),
                              (4, -25, 50), (7, 25, 50),
                              (8, -15, 90), (11, 15, 90)):
            pose[joint] = (x + dx, 180 + dy, 0.9)
        return pose

    def test_empty_decoder_output(self) -> None:
        decoder = OpenPoseDecoder()
        heatmaps = np.zeros((1, 19, 32, 57), dtype=np.float32)
        pafs = np.zeros((1, 38, 32, 57), dtype=np.float32)
        poses, scores = decoder(heatmaps, heatmaps.copy(), pafs)
        self.assertEqual(poses.shape, (0, 18, 3))
        self.assertEqual(scores.shape, (0,))

    def test_selector_prefers_valid_pose(self) -> None:
        selector = PrimaryPersonSelector()
        weak = np.zeros((18, 3), dtype=np.float32)
        strong = np.zeros((18, 3), dtype=np.float32)
        strong[:5, 0] = np.linspace(200, 400, 5)
        strong[:5, 1] = np.linspace(100, 400, 5)
        strong[:5, 2] = 0.9
        selected = selector.select(np.stack((weak, strong)), (480, 640, 3))
        self.assertIsNotNone(selected)
        np.testing.assert_array_equal(selected, strong)

    def test_selector_holds_lock_instead_of_switching_to_distant_person(self) -> None:
        selector = PrimaryPersonSelector()
        first = np.zeros((18, 3), dtype=np.float32)
        first[:5, :2] = (160.0, 200.0)
        first[:5, 2] = 0.9
        self.assertIsNotNone(selector.select(first[None], (480, 640, 3)))

        distant = first.copy()
        distant[:5, 0] = 560.0
        self.assertIsNone(selector.select(distant[None], (480, 640, 3)))

        selector.reset()
        self.assertIsNotNone(selector.select(distant[None], (480, 640, 3)))

    def test_nearby_person_does_not_inherit_the_locked_identity(self) -> None:
        selector = PrimaryPersonSelector(max_missing_frames=3)
        primary = self.person(250)
        nearby = self.person(310)
        self.assertIsNotNone(selector.select(primary[None], (400, 640, 3)))
        generation = selector.generation

        # Sixty pixels is within the former center-only lock radius.
        self.assertIsNone(selector.select(nearby[None], (400, 640, 3)))
        self.assertEqual(selector.generation, generation)
        self.assertIsNotNone(selector.select(self.person(260)[None], (400, 640, 3)))
        self.assertEqual(selector.generation, generation)

        for _ in range(3):
            self.assertIsNone(selector.select(nearby[None], (400, 640, 3)))
        self.assertFalse(selector.locked)
        self.assertGreater(selector.generation, generation)
        self.assertIsNotNone(selector.select(nearby[None], (400, 640, 3)))

    def test_overlapping_candidates_pause_instead_of_guessing_identity(self) -> None:
        selector = PrimaryPersonSelector()
        self.assertIsNotNone(selector.select(self.person(250)[None], (400, 640, 3)))
        generation = selector.generation
        poses = np.stack((self.person(268), self.person(275)))
        self.assertIsNone(selector.select(poses, (400, 640, 3)))
        self.assertEqual(selector.generation, generation)

    def test_nearby_person_at_different_depth_is_not_selected(self) -> None:
        selector = PrimaryPersonSelector()
        near_depth = np.full((400, 640), 1500, dtype=np.float32)
        far_depth = np.full((400, 640), 2300, dtype=np.float32)
        self.assertIsNotNone(selector.select(self.person(250)[None], (400, 640, 3), near_depth))
        self.assertIsNone(selector.select(self.person(270)[None], (400, 640, 3), far_depth))

    def test_model_runs_on_cpu(self) -> None:
        estimator = OpenVinoPoseEstimator(
            PROJECT_ROOT / "models" / "human-pose-estimation-0001.xml",
            device="CPU",
        )
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = estimator.infer(image)
        self.assertEqual(result.poses.shape[1:], (18, 3))
        self.assertGreater(result.inference_ms, 0)


if __name__ == "__main__":
    unittest.main()

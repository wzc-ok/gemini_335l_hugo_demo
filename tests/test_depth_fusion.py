from __future__ import annotations

import unittest

import numpy as np

from camera import CameraIntrinsics
from skeleton import DepthSkeletonFusion


class DepthFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.intrinsics = CameraIntrinsics(500.0, 500.0, 4.0, 4.0, 9, 9)

    def test_center_joint_projects_to_optical_axis(self) -> None:
        fusion = DepthSkeletonFusion(confidence_threshold=0.25, window_size=3)
        pose = np.zeros((18, 3), dtype=np.float32)
        pose[1] = (4.0, 4.0, 0.9)
        depth = np.full((9, 9), 2000.0, dtype=np.float32)
        result = fusion.fuse(pose, depth, self.intrinsics, 1.0)
        np.testing.assert_allclose(result.joints_3d[1, :3], (0.0, 0.0, 2000.0), atol=1e-4)
        self.assertTrue(result.valid_depth[1])

    def test_depth_uses_median_and_rejects_invalid_values(self) -> None:
        fusion = DepthSkeletonFusion(confidence_threshold=0.25, window_size=3)
        pose = np.zeros((18, 3), dtype=np.float32)
        pose[1] = (4.0, 4.0, 0.9)
        depth = np.zeros((9, 9), dtype=np.float32)
        depth[3:6, 3:6] = np.asarray(
            [[0, 1000, 1000], [1000, 9000, 1000], [1000, 1000, 1000]], dtype=np.float32
        )
        result = fusion.fuse(pose, depth, self.intrinsics, 1.0)
        self.assertAlmostEqual(float(result.joints_3d[1, 2]), 1000.0)

    def test_depth_is_held_for_three_missing_frames(self) -> None:
        fusion = DepthSkeletonFusion(confidence_threshold=0.25, window_size=3, hold_frames=3)
        pose = np.zeros((18, 3), dtype=np.float32)
        pose[1] = (4.0, 4.0, 0.9)
        valid_depth = np.full((9, 9), 1500.0, dtype=np.float32)
        missing_depth = np.zeros((9, 9), dtype=np.float32)
        fusion.fuse(pose, valid_depth, self.intrinsics, 1.0)
        for frame in range(1, 4):
            result = fusion.fuse(pose, missing_depth, self.intrinsics, 1.0 + frame / 30)
            self.assertTrue(np.isfinite(result.joints_3d[1, :3]).all())
            self.assertFalse(result.valid_depth[1])
        result = fusion.fuse(pose, missing_depth, self.intrinsics, 1.2)
        self.assertFalse(np.isfinite(result.joints_3d[1, :3]).all())


if __name__ == "__main__":
    unittest.main()

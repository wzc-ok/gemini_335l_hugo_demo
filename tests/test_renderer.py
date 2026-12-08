from __future__ import annotations

import unittest

import numpy as np

from hand import HandFrame, HandPose
from skeleton import SkeletonFrame
from ui import DemoRenderer


class RendererTests(unittest.TestCase):
    def test_browser_tracking_overlay_keeps_body_and_hand_lines(self) -> None:
        color = np.zeros((480, 640, 3), dtype=np.uint8)
        joints_2d = np.zeros((18, 3), dtype=np.float32)
        joints_2d[2] = (160, 190, 0.9)
        joints_2d[3] = (190, 240, 0.9)
        joints_2d[4] = (220, 280, 0.9)
        skeleton = SkeletonFrame(
            joints_2d,
            np.full((18, 4), np.nan, dtype=np.float32),
            np.zeros(18, dtype=bool),
        )
        landmarks = np.zeros((21, 3), dtype=np.float32)
        landmarks[:, 0] = np.linspace(220, 270, 21)
        landmarks[:, 1] = np.linspace(280, 220, 21)
        hands = HandFrame((HandPose("right", landmarks, 0.9, True),))

        overlay = DemoRenderer.tracking_overlay(color, skeleton, hands)
        self.assertEqual(int(color.sum()), 0)
        self.assertGreater(int(overlay[215, 175].sum()), 0)  # Shoulder to elbow.
        self.assertGreater(int(overlay[250, 245].sum()), 0)  # Hand landmarks.

    def test_overlay_skips_hand_far_from_selected_wrist(self) -> None:
        color = np.zeros((480, 640, 3), dtype=np.uint8)
        joints = np.zeros((18, 3), dtype=np.float32)
        joints[4] = (100, 120, 0.9)
        skeleton = SkeletonFrame(
            joints,
            np.full((18, 4), np.nan, dtype=np.float32),
            np.zeros(18, dtype=bool),
        )
        landmarks = np.zeros((21, 3), dtype=np.float32)
        landmarks[:, :2] = (300, 200)
        hands = HandFrame((HandPose("right", landmarks, 0.9, True),))
        overlay = DemoRenderer.tracking_overlay(color, skeleton, hands)
        self.assertEqual(int(overlay[200, 300].sum()), 0)

    def test_renders_body_and_hand_overlay(self) -> None:
        color = np.zeros((480, 640, 3), dtype=np.uint8)
        depth = np.full((480, 640), 1500.0, dtype=np.float32)
        joints_2d = np.zeros((18, 3), dtype=np.float32)
        joints_2d[4] = (200.0, 240.0, 0.9)
        skeleton = SkeletonFrame(
            joints_2d,
            np.full((18, 4), np.nan, dtype=np.float32),
            np.zeros(18, dtype=bool),
        )
        landmarks = np.zeros((21, 3), dtype=np.float32)
        landmarks[:, 0] = np.linspace(200, 280, 21)
        landmarks[:, 1] = np.linspace(240, 180, 21)
        hands = HandFrame((HandPose("right", landmarks, 0.9, True),))

        canvas = DemoRenderer().render(
            color,
            depth,
            skeleton,
            hands,
            fps=30.0,
            preprocess_ms=1.0,
            inference_ms=6.0,
            postprocess_ms=1.0,
            hand_ms=10.0,
            fusion_ms=1.0,
            render_ms=2.0,
            total_ms=22.0,
            total_p95_ms=25.0,
            dropped_frames=0,
            device="GPU",
            connection="USB3.0",
            stream="1280x800@30 RGB-D",
            recording=False,
            status="streaming",
        )
        self.assertEqual(canvas.shape, (532, 1280, 3))
        self.assertGreater(int(canvas.sum()), 0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from avatar import FrameAnimationPlayer


class FrameAnimationTests(unittest.TestCase):
    def test_time_based_playback_returns_to_idle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            idle = np.zeros((4, 4, 4), dtype=np.uint8)
            wave = idle.copy()
            idle[1:3, 1:3] = (0, 120, 240, 255)
            wave[1:3, 1:3] = (240, 120, 0, 255)
            cv2.imwrite(str(root / "idle.png"), idle)
            cv2.imwrite(str(root / "wave.png"), wave)
            manifest = {
                "type": "full_body_frame_animation_prototype",
                "canvas_size": [4, 4],
                "sequence": [
                    {"pose": "idle", "file": "idle.png", "duration_ms": 100},
                    {"pose": "wave", "file": "wave.png", "duration_ms": 100},
                    {"pose": "idle", "file": "idle.png", "duration_ms": 100},
                ],
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            player = FrameAnimationPlayer(path)

            self.assertEqual(player.current_pose(now_s=9.0), "idle")
            player.trigger(now_s=10.0)
            self.assertEqual(player.current_pose(now_s=10.05), "idle")
            self.assertEqual(player.current_pose(now_s=10.11), "wave")
            self.assertEqual(player.current_pose(now_s=10.21), "idle")
            self.assertEqual(player.current_pose(now_s=10.31), "idle")
            self.assertEqual(player.render(40, 30, now_s=10.31).shape, (30, 40, 3))


if __name__ == "__main__":
    unittest.main()

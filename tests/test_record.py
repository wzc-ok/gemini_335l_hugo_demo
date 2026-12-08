from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from app import build_record
from avatar import AvatarIntent
from hand import HandFrame, HandPose
from skeleton import SkeletonFrame


class RecordTests(unittest.TestCase):
    def test_reused_hand_result_keeps_its_source_frame(self) -> None:
        packet = SimpleNamespace(
            frame_id=12,
            timestamp_ms=1234,
            connection_type="USB3.0",
            stream_description="RGB-D",
        )
        landmarks = np.zeros((21, 3), dtype=np.float32)
        hands = HandFrame((HandPose("left", landmarks, 0.91, True, "left"),))

        reused = build_record(packet, None, hands, person_id=3, hand_source_frame_id=10)
        left = reused["hands"]["left"]
        self.assertEqual(reused["person_id"], 3)
        self.assertEqual(left["source_frame_id"], 10)
        self.assertEqual(left["age_frames"], 2)
        self.assertFalse(left["current"])
        self.assertTrue(left["detected_at_source"])
        self.assertEqual(left["handedness_score"], 0.91)
        self.assertEqual(left["handedness_label"], "left")
        self.assertNotIn("confidence", left)

        fresh = build_record(packet, None, hands, hand_source_frame_id=12)
        self.assertTrue(fresh["hands"]["left"]["current"])

    def test_depth_source_distinguishes_measured_and_held(self) -> None:
        packet = SimpleNamespace(
            frame_id=1,
            timestamp_ms=100,
            connection_type="USB3.0",
            stream_description="RGB-D",
        )
        joints_2d = np.zeros((18, 3), dtype=np.float32)
        joints_3d = np.full((18, 4), np.nan, dtype=np.float32)
        valid_depth = np.zeros(18, dtype=bool)
        joints_2d[1] = (5.0, 5.0, 0.9)
        joints_3d[1] = (0.0, 0.0, 1500.0, 0.9)
        valid_depth[1] = True
        joints_2d[2] = (6.0, 5.0, 0.8)
        joints_3d[2] = (10.0, 0.0, 1500.0, 0.5)
        skeleton = SkeletonFrame(joints_2d, joints_3d, valid_depth)

        joints = build_record(packet, skeleton)["joints"]
        self.assertEqual(joints["neck"]["depth_source"], "measured")
        self.assertEqual(joints["right_shoulder"]["depth_source"], "held")
        self.assertEqual(joints["nose"]["depth_source"], "missing")

    def test_avatar_action_is_recorded_with_intent(self) -> None:
        packet = SimpleNamespace(frame_id=4, timestamp_ms=300, connection_type="USB3.0", stream_description="RGB-D")
        record = build_record(
            packet, None,
            avatar_intent=AvatarIntent(present=True, right_raised=True, both_raised=True,
                                       right_presenting=True, right_thumbs_up=True, right_ok=True,
                                       right_peace=True),
            avatar_action="celebrating", avatar_pose="wave_center",
        )
        self.assertTrue(record["avatar_intent"]["both_raised"])
        self.assertTrue(record["avatar_intent"]["right_presenting"])
        self.assertTrue(record["avatar_intent"]["right_thumbs_up"])
        self.assertTrue(record["avatar_intent"]["right_ok"])
        self.assertTrue(record["avatar_intent"]["right_peace"])
        self.assertEqual(record["avatar_action"], "celebrating")
        self.assertEqual(record["avatar_pose"], "wave_center")


if __name__ == "__main__":
    unittest.main()

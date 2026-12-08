from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from avatar import AvatarIntent, AvatarIntentDetector, IntentAnimationPlayer
from hand import HandFrame, HandPose
from test_thumbs_up import thumb_points
from test_ok_gesture import ok_points
from test_peace_gesture import peace_points
from skeleton import SkeletonFrame


MANIFEST = Path(__file__).resolve().parents[1] / "assets/avatar/hugo/animation_poc/wave_screen_left/manifest.json"


def body(wrist_x: float, wrist_y: float, left_wrist_y: float = 310.0) -> SkeletonFrame:
    joints = np.zeros((18, 3), dtype=np.float32)
    joints[2] = (250.0, 220.0, 0.9)
    joints[5] = (450.0, 220.0, 0.9)
    joints[4] = (wrist_x, wrist_y, 0.9)
    joints[7] = (450.0, left_wrist_y, 0.9)
    return SkeletonFrame(joints, np.full((18, 4), np.nan, np.float32), np.zeros(18, dtype=bool))


def presentation_body(side: str, *, bent: bool = False) -> SkeletonFrame:
    frame = body(250, 310)
    if side == "right":
        frame.joints_2d[3] = (260 if bent else 185, 275 if bent else 223, 0.9)
        frame.joints_2d[4] = (110, 225, 0.9)
    else:
        frame.joints_2d[6] = (440 if bent else 515, 275 if bent else 223, 0.9)
        frame.joints_2d[7] = (590, 225, 0.9)
    return frame


class IntentAnimationTests(unittest.TestCase):
    def test_left_hand_positions_match_mirrored_right_hand(self) -> None:
        frames = MANIFEST.parent / "frames"

        def hand_component(image: np.ndarray, side: str) -> np.ndarray:
            rgb = image[:450, :, :3].astype(np.int16)
            orange = (
                (rgb[:, :, 2] > 155) & (rgb[:, :, 1] > 55)
                & (rgb[:, :, 1] < 190) & (rgb[:, :, 0] < 85)
                & (image[:450, :, 3] > 200)
            ).astype(np.uint8)
            if side == "right":
                orange[:, 150:] = 0
            else:
                orange[:, :330] = 0
            count, labels, areas, _ = cv2.connectedComponentsWithStats(orange, 8)
            self.assertGreater(count, 1)
            label = max(range(1, count), key=lambda index: areas[index, 4])
            return labels == label

        for pose in ("raise_early", "raise_low", "raise_low_mid", "raise_mid",
                     "raise_mid_high", "wave_center", "wave_in", "wave_out"):
            with self.subTest(pose=pose):
                right = cv2.imread(str(frames / f"{pose}.png"), cv2.IMREAD_UNCHANGED)
                left = cv2.imread(str(frames / f"{pose}_left.png"), cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(
                    hand_component(right, "right"), np.fliplr(hand_component(left, "left")),
                )

    def test_playback_frames_have_clean_alpha_and_no_canvas_clipping(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        files = {entry["file"] for entry in manifest["sequence"]}
        files.update(manifest["extra_poses"].values())
        pose_names = {Path(name).stem for name in files}
        expected = {Path(name).name for name in files}
        expected.update({"blink.png", "face_turn_screen_left.png", "face_turn_screen_right.png"})
        expected.update(f"{name}_blink.png" for name in pose_names if name != "idle")
        self.assertEqual(expected, {path.name for path in (MANIFEST.parent / "frames").glob("*.png")})
        files = {f"frames/{name}" for name in expected}
        for name in files:
            with self.subTest(name=name):
                image = cv2.imread(str(MANIFEST.parent / name), cv2.IMREAD_UNCHANGED)
                self.assertEqual(image.shape, (720, 480, 4))
                alpha = image[:, :, 3]
                self.assertTrue((alpha > 0).any())
                self.assertFalse((alpha[0] > 0).any() or (alpha[-1] > 0).any()
                                 or (alpha[:, 0] > 0).any() or (alpha[:, -1] > 0).any())
                self.assertFalse(image[alpha == 0, :3].any())

    def test_left_frames_keep_body_badge_and_tail_fixed(self) -> None:
        frames = MANIFEST.parent / "frames"
        idle = cv2.imread(str(frames / "idle.png"), cv2.IMREAD_UNCHANGED)
        self.assertFalse((frames / "idle_left.png").exists())
        distinct_frames = set()
        for pose in ("raise_early", "raise_low", "raise_low_mid", "raise_mid",
                     "raise_mid_high", "wave_center", "wave_in", "wave_out"):
            with self.subTest(pose=pose):
                left = cv2.imread(str(frames / f"{pose}_left.png"), cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(left)
                np.testing.assert_array_equal(left[510:], idle[510:])
                np.testing.assert_array_equal(left[:, :250], idle[:, :250])
                np.testing.assert_array_equal(left[408:485, 220:282], idle[408:485, 220:282])
                distinct_frames.add(left.tobytes())
                _, _, components, _ = cv2.connectedComponentsWithStats(
                    (left[:, :, 3] >= 64).astype(np.uint8), 8,
                )
                self.assertEqual(sum(area > 500 for area in components[1:, 4]), 1)
        self.assertEqual(len(distinct_frames), 8)

    def test_extra_action_frames_keep_approved_body_fixed(self) -> None:
        frames = MANIFEST.parent / "frames"
        idle = cv2.imread(str(frames / "idle.png"), cv2.IMREAD_UNCHANGED)
        left_raised = cv2.imread(str(frames / "wave_center_left.png"), cv2.IMREAD_UNCHANGED)
        for name, base, fixed_half in (
            ("present_right", idle, slice(245, None)),
            ("present_left", idle, slice(None, 235)),
            ("celebrate_low_left", left_raised, slice(245, None)),
            ("celebrate_mid_left", left_raised, slice(245, None)),
            ("thumbs_up_right", cv2.imread(str(frames / "raise_low.png"), cv2.IMREAD_UNCHANGED), slice(245, None)),
            ("thumbs_up_left", cv2.imread(str(frames / "raise_low_left.png"), cv2.IMREAD_UNCHANGED), slice(None, 235)),
            ("ok_right", cv2.imread(str(frames / "raise_low.png"), cv2.IMREAD_UNCHANGED), slice(245, None)),
            ("ok_left", cv2.imread(str(frames / "raise_low_left.png"), cv2.IMREAD_UNCHANGED), slice(None, 235)),
        ):
            with self.subTest(name=name):
                frame = cv2.imread(str(frames / f"{name}.png"), cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(frame[:200], base[:200])
                np.testing.assert_array_equal(frame[510:], base[510:])
                np.testing.assert_array_equal(frame[:, fixed_half], base[:, fixed_half])
                np.testing.assert_array_equal(frame[408:485, 220:282], base[408:485, 220:282])
                self.assertGreater(np.count_nonzero(np.any(frame != base, axis=2)), 1500)

    def test_raised_arm_holds_and_reverses_on_lowering(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        self.assertEqual(player.current_pose(0.0), "idle")
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.0)
        self.assertEqual(player.current_pose(0.49), "wave_center")
        self.assertEqual(player.current_pose(1.5), "wave_center")
        player.set_intent(AvatarIntent(present=True), 1.5)
        self.assertEqual(player.current_pose(1.59), "raise_mid_high")
        self.assertEqual(player.current_pose(2.1), "idle")
        self.assertEqual(player.render(640, 400, 2.1).shape, (400, 640, 3))

    def test_wave_loops_then_exits_at_center(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.0)
        player.current_pose(0.5)
        player.set_intent(AvatarIntent(present=True, right_raised=True, right_waving=True), 0.5)
        self.assertEqual(player.current_pose(0.75), "wave_in")
        self.assertEqual(player.current_pose(1.0), "wave_out")
        player.set_intent(AvatarIntent(present=True, right_raised=True), 1.0)
        self.assertEqual(player.current_pose(1.13), "wave_center")
        self.assertEqual(player.current_pose(1.5), "wave_center")

    def test_intent_change_keeps_animation_clock_running(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.0)
        self.assertEqual(player.current_pose(0.41), "raise_mid_high")
        player.set_intent(AvatarIntent(present=True, right_raised=True, right_waving=True), 0.41)
        self.assertEqual(player.current_pose(0.485), "wave_center")

    def test_raised_wave_requires_stable_arm_and_direction_change(self) -> None:
        detector = AvatarIntentDetector()
        self.assertEqual(detector.update(body(250, 310), 0.0), AvatarIntent())
        self.assertFalse(detector.update(body(250, 190), 0.1).right_raised)
        self.assertTrue(detector.update(body(250, 190), 0.24).right_raised)
        self.assertTrue(detector.diagnostics["right"]["wrist_valid"])
        self.assertEqual(detector.diagnostics["right"]["wrist_confidence"], 0.9)
        self.assertTrue(detector.diagnostics["right"]["raised_stable"])
        outputs = [detector.update(body(x, 190), 0.3 + index * 0.1)
                   for index, x in enumerate((250, 210, 165, 210, 250))]
        self.assertTrue(outputs[-1].right_waving)
        self.assertTrue(detector.update(body(250, 310), 1.0).right_raised)
        self.assertFalse(detector.update(body(250, 310), 1.2).right_raised)

    def test_fast_wrist_jitter_does_not_start_wave(self) -> None:
        detector = AvatarIntentDetector()
        for index in range(5):
            detector.update(body(250, 190), index * 0.1)
        self.assertTrue(detector.diagnostics["right"]["raised_stable"])
        burst = [detector.update(body(x, 190), 2.0 + index * 0.03)
                 for index, x in enumerate((250, 210, 165, 210, 250))]
        self.assertFalse(any(state.right_waving for state in burst))
        deliberate = [detector.update(body(x, 190), 2.5 + index * 0.1)
                      for index, x in enumerate((250, 210, 165, 210, 250))]
        self.assertTrue(deliberate[-1].right_waving)

    def test_side_presentation_requires_extended_arm_and_hold(self) -> None:
        for side in ("right", "left"):
            with self.subTest(side=side):
                detector = AvatarIntentDetector()
                states = [detector.update(presentation_body(side), t)
                          for t in (0.0, 0.1, 0.2, 0.35, 0.45)]
                self.assertFalse(states[2].right_presenting or states[2].left_presenting)
                self.assertTrue(getattr(states[-1], f"{side}_presenting"))
                self.assertFalse(getattr(states[-1], f"{'left' if side == 'right' else 'right'}_presenting"))
                self.assertFalse(states[-1].both_raised)
                self.assertTrue(detector.diagnostics[side]["presenting_stable"])

                bent_detector = AvatarIntentDetector()
                for t in (0.0, 0.2, 0.5, 0.8):
                    bent = bent_detector.update(presentation_body(side, bent=True), t)
                self.assertFalse(getattr(bent, f"{side}_presenting"))

    def test_passing_through_horizontal_does_not_present(self) -> None:
        detector = AvatarIntentDetector()
        detector.update(body(250, 310), 0.0)
        detector.update(body(250, 310), 0.4)
        for t in (0.5, 0.6, 0.7):
            state = detector.update(presentation_body("right"), t)
            self.assertFalse(state.right_presenting)
        self.assertFalse(detector.update(body(250, 310), 0.8).right_presenting)

    def test_detected_presentation_reaches_matching_authored_pose(self) -> None:
        for side in ("right", "left"):
            with self.subTest(side=side):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index in range(17):
                    now = index * 0.05
                    intent = detector.update(presentation_body(side), now)
                    player.set_intent(intent, now)
                    pose = player.current_pose(now)
                self.assertTrue(getattr(intent, f"{side}_presenting"))
                self.assertEqual(pose, f"present_{side}")

    def test_left_wave_selects_left_hand_artwork(self) -> None:
        detector = AvatarIntentDetector()
        for index in range(5):
            state = detector.update(body(250, 310, 190), index * 0.1)
        self.assertTrue(state.left_raised)
        self.assertFalse(state.right_raised)
        outputs = []
        for index, x in enumerate((450, 410, 365, 410, 450)):
            frame = body(250, 310, 190)
            frame.joints_2d[7, 0] = x
            outputs.append(detector.update(frame, 0.5 + index * 0.1))
        self.assertTrue(outputs[-1].left_waving)
        self.assertFalse(outputs[-1].right_waving)
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(outputs[-1], 0.0)
        self.assertEqual(player.current_pose(0.5), "wave_center_left")
        self.assertEqual(player.current_pose(0.75), "wave_in_left")

    def test_switching_sides_lowers_first(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.0)
        self.assertEqual(player.current_pose(0.5), "wave_center")
        player.set_intent(AvatarIntent(present=True, left_raised=True), 0.5)
        self.assertEqual(player.current_pose(0.6), "raise_mid_high")
        self.assertEqual(player.current_pose(1.1), "idle")
        self.assertEqual(player.current_pose(1.2), "raise_low_left")

    def test_presentation_reuses_raise_frames_and_reverses(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True, right_presenting=True), 0.0)
        self.assertEqual(player.current_pose(0.09), "raise_early")
        self.assertEqual(player.current_pose(0.17), "raise_low")
        self.assertEqual(player.current_pose(0.25), "present_right")
        self.assertEqual(player.action, "presenting")
        self.assertEqual(player.current_pose(0.8), "present_right")
        player.set_intent(AvatarIntent(present=True), 0.8)
        self.assertEqual(player.current_pose(0.89), "raise_low")
        self.assertEqual(player.current_pose(1.1), "idle")

    def test_thumbs_up_reaches_matching_art_and_reverses(self) -> None:
        for side in ("right", "left"):
            with self.subTest(side=side):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
                    frame = body(250, 300, 300)
                    hands = HandFrame((HandPose(side, thumb_points(), 0.95, True, side),))
                    intent = detector.update(frame, now, hands, index + 1)
                    player.set_intent(intent, now)
                    pose = player.current_pose(now)
                self.assertTrue(getattr(intent, f"{side}_thumbs_up"))
                self.assertFalse(getattr(intent, f"{'left' if side == 'right' else 'right'}_thumbs_up"))
                self.assertEqual(pose, f"thumbs_up_{side}")
                self.assertEqual(player.action, "thumbs_up")
                player.set_intent(AvatarIntent(present=True), 0.7)
                self.assertEqual(player.current_pose(0.79), "raise_low" + ("_left" if side == "left" else ""))

    def test_wave_and_celebration_override_thumbs_up(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_thumbs_up=True), 0.0)
        self.assertEqual(player.current_pose(0.3), "thumbs_up_right")
        player.set_intent(AvatarIntent(present=True, right_raised=True,
                                       right_waving=True, right_thumbs_up=True), 0.3)
        self.assertIn(player.current_pose(0.8), ("wave_center", "wave_in", "wave_out"))
        player.set_intent(AvatarIntent(present=True, right_raised=True, left_raised=True,
                                       both_raised=True, right_thumbs_up=True), 0.8)
        self.assertEqual(player.current_pose(0.9), "celebrate_low")

    def test_ok_gesture_reaches_matching_pose(self) -> None:
        for side in ("right", "left"):
            with self.subTest(side=side):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
                    hands = HandFrame((HandPose(side, ok_points(), 0.95, True, side),))
                    intent = detector.update(body(250, 300, 300), now, hands, index + 1)
                    player.set_intent(intent, now)
                    pose = player.current_pose(now)
                self.assertTrue(getattr(intent, f"{side}_ok"))
                self.assertFalse(getattr(intent, f"{side}_thumbs_up"))
                self.assertEqual(pose, f"ok_{side}")
                self.assertEqual(player.action, "ok")

    def test_low_peace_sign_reaches_matching_single_hand_pose(self) -> None:
        for side in ("right", "left"):
            with self.subTest(side=side):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
                    hands = HandFrame((HandPose(side, peace_points(), 0.95, True, side),))
                    frame = body(250, 420, 310) if side == "right" else body(250, 310, 420)
                    intent = detector.update(frame, now, hands, index + 1)
                    player.set_intent(intent, now)
                self.assertTrue(getattr(intent, f"{side}_peace"))
                self.assertFalse(getattr(intent, f"{side}_ok"))
                self.assertFalse(getattr(intent, f"{side}_thumbs_up"))
                self.assertEqual(player.current_pose(0.65), f"peace_{side}")
                self.assertEqual(player.action, "peace")

    def test_peace_dual_and_mixed_hand_poses(self) -> None:
        combinations = (
            ("peace", "peace", "peace_both"),
            ("peace", "ok", "peace_right_ok_left"),
            ("ok", "peace", "ok_right_peace_left"),
            ("peace", "thumbs_up", "peace_right_thumbs_up_left"),
            ("thumbs_up", "peace", "thumbs_up_right_peace_left"),
        )
        points_for = {"peace": peace_points, "ok": ok_points, "thumbs_up": thumb_points}
        for right_shape, left_shape, expected_pose in combinations:
            with self.subTest(pose=expected_pose):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
                    hands = HandFrame(tuple(
                        HandPose(side, points_for[shape](), 0.95, True, side)
                        for side, shape in (("right", right_shape), ("left", left_shape))
                    ))
                    intent = detector.update(body(250, 190, 190), now, hands, index + 1)
                    player.set_intent(intent, now)
                self.assertTrue(intent.both_raised)
                self.assertTrue(getattr(intent, f"right_{right_shape}"))
                self.assertTrue(getattr(intent, f"left_{left_shape}"))
                self.assertEqual(player.current_pose(0.65), expected_pose)
                self.assertEqual(player.action, "dual_hand")

    def test_two_confirmed_hand_shapes_override_both_raised(self) -> None:
        combinations = (
            ("ok", "ok", "ok_both"),
            ("thumbs_up", "thumbs_up", "thumbs_up_both"),
            ("ok", "thumbs_up", "ok_right_thumbs_up_left"),
            ("thumbs_up", "ok", "thumbs_up_right_ok_left"),
        )
        for right_shape, left_shape, expected_pose in combinations:
            with self.subTest(pose=expected_pose):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
                    hands = HandFrame(tuple(
                        HandPose(side, ok_points() if shape == "ok" else thumb_points(),
                                 0.95, True, side)
                        for side, shape in (("right", right_shape), ("left", left_shape))
                    ))
                    intent = detector.update(body(250, 190, 190), now, hands, index + 1)
                    player.set_intent(intent, now)
                    pose = player.current_pose(now)
                self.assertTrue(intent.both_raised)
                self.assertTrue(getattr(intent, f"right_{right_shape}"))
                self.assertTrue(getattr(intent, f"left_{left_shape}"))
                self.assertEqual(pose, expected_pose)
                self.assertEqual(player.action, "dual_hand")

    def test_one_hand_shape_with_both_arms_up_still_celebrates(self) -> None:
        detector = AvatarIntentDetector()
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
            hands = HandFrame((HandPose("right", ok_points(), 0.95, True, "right"),))
            intent = detector.update(body(250, 190, 190), now, hands, index + 1)
            player.set_intent(intent, now)
        self.assertTrue(intent.both_raised)
        self.assertTrue(intent.right_ok)
        self.assertFalse(intent.left_ok or intent.left_thumbs_up)
        self.assertEqual(player.current_pose(0.65), "celebrate_hold")

    def test_low_hand_shapes_trigger_without_raising_the_arm(self) -> None:
        for shape, points in (("ok", ok_points()), ("thumbs_up", thumb_points())):
            with self.subTest(shape=shape):
                detector = AvatarIntentDetector()
                player = IntentAnimationPlayer(MANIFEST)
                player.current_pose(0.0)
                for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
                    hands = HandFrame((HandPose("right", points, 0.95, True, "right"),))
                    intent = detector.update(body(250, 420), now, hands, index + 1)
                    player.set_intent(intent, now)
                self.assertFalse(intent.right_raised)
                self.assertTrue(getattr(intent, f"right_{shape}"))
                self.assertTrue(detector.diagnostics["right"]["gesture_height_allowed"])
                self.assertEqual(player.current_pose(0.65), f"{shape}_right")

    def test_hip_boundary_hysteresis_and_invalid_wrist(self) -> None:
        detector = AvatarIntentDetector()
        hands = HandFrame((HandPose("right", ok_points(), 0.95, True, "right"),))

        def frame_at(wrist_y: float, hip_visible: bool = True) -> SkeletonFrame:
            frame = body(250, wrist_y)
            if hip_visible:
                frame.joints_2d[8] = (270, 520, 0.9)
            return frame

        for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
            intent = detector.update(frame_at(500, False), now, hands, index + 1)
        self.assertFalse(intent.right_ok)
        self.assertFalse(detector.diagnostics["right"]["gesture_height_allowed"])

        self.assertTrue(detector.update(frame_at(500), 0.75, hands, 7).right_ok)
        self.assertEqual(detector.diagnostics["right"]["gesture_height_source"], "hip")
        self.assertTrue(detector.update(frame_at(545), 0.85, hands, 8).right_ok)
        self.assertFalse(detector.update(frame_at(565), 0.95, hands, 9).right_ok)
        self.assertFalse(detector.update(frame_at(545), 1.05, hands, 10).right_ok)
        self.assertTrue(detector.update(frame_at(530), 1.15, hands, 11).right_ok)

        missing_wrist = frame_at(500)
        missing_wrist.joints_2d[4, 2] = 0.1
        self.assertFalse(detector.update(missing_wrist, 1.25, hands, 12).right_ok)

    def test_low_dual_hand_shapes_use_combination_art(self) -> None:
        detector = AvatarIntentDetector()
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        for index, now in enumerate((0.0, 0.12, 0.25, 0.4, 0.52, 0.65)):
            hands = HandFrame((
                HandPose("right", ok_points(), 0.95, True, "right"),
                HandPose("left", thumb_points(), 0.95, True, "left"),
            ))
            intent = detector.update(body(250, 420, 420), now, hands, index + 1)
            player.set_intent(intent, now)
        self.assertFalse(intent.both_raised)
        self.assertTrue(intent.right_ok and intent.left_thumbs_up)
        self.assertEqual(player.current_pose(0.65), "ok_right_thumbs_up_left")

    def test_presentation_side_switch_passes_through_idle(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True, right_presenting=True), 0.0)
        self.assertEqual(player.current_pose(0.3), "present_right")
        player.set_intent(AvatarIntent(present=True, left_raised=True, left_presenting=True), 0.3)
        poses = [player.current_pose(t) for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
        self.assertIn("idle", poses)
        self.assertEqual(poses[-1], "present_left")

    def test_wave_and_celebration_override_presentation(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.0)
        player.current_pose(0.5)
        player.set_intent(AvatarIntent(present=True, right_raised=True,
                                       right_waving=True, right_presenting=True), 0.5)
        self.assertEqual(player.current_pose(0.75), "wave_in")
        self.assertEqual(player.action, "waving")
        player.set_intent(AvatarIntent(present=True, right_raised=True, left_raised=True,
                                       both_raised=True, right_presenting=True), 0.75)
        self.assertEqual(player.current_pose(0.85), "celebrate_low")

    def test_left_raise_interrupts_greeting_through_idle(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True), 0.0)
        self.assertEqual(player.current_pose(0.5), "wave_center")
        player.set_intent(AvatarIntent(present=True, left_raised=True), 0.5)
        self.assertEqual(player.current_pose(0.6), "raise_mid_high")
        self.assertEqual(player.current_pose(1.1), "idle")
        self.assertEqual(player.current_pose(1.2), "raise_low_left")

    def test_departure_during_wave_lowers_and_new_arrival_greets(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.0)
        player.current_pose(0.5)
        player.set_intent(AvatarIntent(present=True, right_raised=True, right_waving=True), 0.5)
        self.assertEqual(player.current_pose(0.75), "wave_in")
        player.set_intent(AvatarIntent(), 0.75)
        self.assertEqual(player.current_pose(0.9), "raise_mid_high")
        self.assertEqual(player.current_pose(1.6), "idle")
        player.set_intent(AvatarIntent(present=True), 1.7)
        self.assertEqual(player.current_pose(2.2), "wave_center")
        self.assertEqual(player.action, "greeting")

    def test_both_raised_overrides_wave_and_returns_to_one_arm(self) -> None:
        detector = AvatarIntentDetector()
        for index in range(5):
            state = detector.update(body(250, 190, 190), index * 0.1)
        self.assertTrue(state.present)
        self.assertTrue(state.both_raised)
        self.assertFalse(state.right_waving)
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(state, 0.0)
        self.assertEqual(player.current_pose(0.1), "celebrate_low")
        self.assertEqual(player.current_pose(0.2), "celebrate_mid")
        self.assertEqual(player.current_pose(0.5), "celebrate_hold")
        self.assertEqual(player.action, "celebrating")
        self.assertEqual(player.render(640, 400, 0.7).shape, (400, 640, 3))
        player.set_intent(AvatarIntent(present=True, right_raised=True), 0.8)
        self.assertEqual(player.current_pose(0.9), "celebrate_mid")
        self.assertEqual(player.current_pose(1.0), "celebrate_low")
        self.assertEqual(player.current_pose(1.1), "wave_center")

    def test_celebration_uses_left_origin_transition(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.set_intent(AvatarIntent(present=True, left_raised=True), 0.0)
        self.assertEqual(player.current_pose(0.5), "wave_center_left")
        player.set_intent(AvatarIntent(present=True, right_raised=True, left_raised=True, both_raised=True), 0.5)
        self.assertEqual(player.current_pose(0.6), "celebrate_low_left")
        self.assertEqual(player.current_pose(0.7), "celebrate_mid_left")
        self.assertEqual(player.current_pose(0.9), "celebrate_hold")
        player.set_intent(AvatarIntent(present=True, left_raised=True), 1.0)
        self.assertEqual(player.current_pose(1.1), "celebrate_mid_left")
        self.assertEqual(player.current_pose(1.2), "celebrate_low_left")

    def test_presence_greeting_and_departure(self) -> None:
        detector = AvatarIntentDetector()
        self.assertFalse(detector.update(body(250, 310), 0.0).present)
        state = detector.update(body(250, 310), 0.4)
        self.assertTrue(state.present)
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.4)
        player.set_intent(state, 0.4)
        self.assertEqual(player.action, "idle")
        self.assertEqual(player.current_pose(0.9), "wave_center")
        self.assertEqual(player.action, "greeting")
        self.assertEqual(player.current_pose(2.7), "idle")
        detector.update(None, 2.8)
        self.assertFalse(detector.update(None, 3.6).present)

    def test_background_shoulders_without_wrist_or_hip_do_not_trigger_presence(self) -> None:
        detector = AvatarIntentDetector()
        partial = body(250, 310)
        partial.joints_2d[4, 2] = 0
        partial.joints_2d[7, 2] = 0
        for time_s in (0.0, 0.2, 0.5, 1.0):
            self.assertFalse(detector.update(partial, time_s).present)
        self.assertTrue(detector.diagnostics["shoulders_valid"])
        self.assertFalse(detector.diagnostics["wrist_or_hip_visible"])

    def test_manual_preview_includes_celebration_and_recovers(self) -> None:
        player = IntentAnimationPlayer(MANIFEST)
        player.current_pose(0.0)
        player.preview(0.0)
        player.current_pose(2.0)
        self.assertEqual(player.action, "celebrating")
        self.assertEqual(player.current_pose(2.0), "celebrate_hold")
        player.render(640, 400, 2.0)
        self.assertEqual(player.current_pose(3.8), "idle")


if __name__ == "__main__":
    unittest.main()

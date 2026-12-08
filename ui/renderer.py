from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from avatar import AvatarIntent, AvatarRenderer, FrameAnimationPlayer, IntentAnimationPlayer
from hand import HAND_EDGES, HandFrame
from skeleton import SKELETON_EDGES, SkeletonFrame


class DemoRenderer:
    PANEL_WIDTH = 640
    PANEL_HEIGHT = 400
    STATUS_HEIGHT = 132
    INTERACTION_ZONE = (0.10, 0.05, 0.90, 0.98)

    def __init__(
        self,
        avatar_config: str | Path | None = None,
        animation_config: str | Path | None = None,
        intent_animation_config: str | Path | None = None,
    ) -> None:
        self.avatar: AvatarRenderer | None = None
        self.animation: FrameAnimationPlayer | None = None
        self.intent_animation: IntentAnimationPlayer | None = None
        self.avatar_error = ""
        if intent_animation_config is not None:
            try:
                self.intent_animation = IntentAnimationPlayer(intent_animation_config)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.avatar_error = str(exc)
        if animation_config is not None:
            try:
                self.animation = FrameAnimationPlayer(animation_config)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.avatar_error = str(exc)
        if avatar_config is not None and self.animation is None and self.intent_animation is None:
            try:
                self.avatar = AvatarRenderer(avatar_config)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.avatar_error = str(exc)

    def trigger_wave_preview(self) -> None:
        if self.intent_animation is not None:
            self.intent_animation.preview()
        elif self.animation is not None:
            self.animation.trigger()

    def update_avatar_intent(self, intent: AvatarIntent, now_s: float | None = None) -> None:
        if self.intent_animation is not None:
            self.intent_animation.set_intent(intent, now_s)

    def avatar_pose(self, now_s: float | None = None) -> str | None:
        if self.intent_animation is not None:
            return self.intent_animation.current_pose(now_s)
        return None

    def avatar_action(self) -> str | None:
        if self.intent_animation is not None:
            return self.intent_animation.action
        return None

    def reset_avatar_intent(self) -> None:
        if self.intent_animation is not None:
            self.intent_animation.reset()

    @staticmethod
    def _derived_torso(points: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
        derived = {}
        if valid[2] and valid[5]:
            derived["shoulder_center"] = (points[2] + points[5]) * 0.5
        elif valid[1]:
            derived["shoulder_center"] = points[1].copy()
        if valid[8] and valid[11]:
            derived["pelvis"] = (points[8] + points[11]) * 0.5
        if "shoulder_center" in derived and "pelvis" in derived:
            derived["chest"] = derived["shoulder_center"] * 0.55 + derived["pelvis"] * 0.45
        return derived

    @staticmethod
    def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
        source_height, source_width = image.shape[:2]
        scale = min(width / source_width, height / source_height)
        resized_width = int(round(source_width * scale))
        resized_height = int(round(source_height * scale))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        x = (width - resized_width) // 2
        y = (height - resized_height) // 2
        canvas[y:y + resized_height, x:x + resized_width] = resized
        return canvas

    @staticmethod
    def _draw_skeleton(image: np.ndarray, skeleton: SkeletonFrame | None) -> None:
        if skeleton is None:
            return
        joints = skeleton.joints_2d
        for start, end in SKELETON_EDGES:
            if joints[start, 2] <= 0 or joints[end, 2] <= 0:
                continue
            a = tuple(np.round(joints[start, :2]).astype(int))
            b = tuple(np.round(joints[end, :2]).astype(int))
            cv2.line(image, a, b, (30, 210, 255), 3, cv2.LINE_AA)
        for joint_id, (u, v, confidence) in enumerate(joints):
            if confidence <= 0:
                continue
            color = (40, 225, 90) if skeleton.valid_depth[joint_id] else (80, 160, 255)
            cv2.circle(image, (int(round(u)), int(round(v))), 5, color, -1, cv2.LINE_AA)

        valid = joints[:, 2] > 0
        torso = DemoRenderer._derived_torso(joints[:, :2], valid)
        if "chest" in torso and "pelvis" in torso:
            start = torso.get("shoulder_center", joints[1, :2])
            spine = (start, torso["chest"], torso["pelvis"])
            for a, b in zip(spine, spine[1:]):
                cv2.line(
                    image,
                    tuple(np.round(a).astype(int)),
                    tuple(np.round(b).astype(int)),
                    (30, 210, 255),
                    3,
                    cv2.LINE_AA,
                )
            for point in torso.values():
                cv2.circle(image, tuple(np.round(point).astype(int)), 4, (40, 225, 90), -1, cv2.LINE_AA)

    @staticmethod
    def _draw_hands(
        image: np.ndarray,
        skeleton: SkeletonFrame | None,
        hands: HandFrame | None,
    ) -> None:
        if hands is None or skeleton is None:
            return
        body_wrist_ids = {"right": 4, "left": 7}
        base_colors = {"left": (255, 190, 70), "right": (70, 220, 255)}
        joints = skeleton.joints_2d
        valid = joints[:, 2] > 0
        extent = np.ptp(joints[valid, :2], axis=0) if int(valid.sum()) >= 2 else np.zeros(2)
        max_wrist_distance = min(60.0, max(35.0, 0.16 * float(np.linalg.norm(extent))))

        for hand in hands.hands:
            if not hand.current:
                continue
            body_wrist = skeleton.joints_2d[body_wrist_ids[hand.side]]
            if body_wrist[2] <= 0:
                continue
            wrist_distance = float(np.linalg.norm(hand.landmarks[0, :2] - body_wrist[:2]))
            if wrist_distance > max_wrist_distance:
                continue
            color = base_colors[hand.side]
            points = hand.landmarks[:, :2]
            for start, end in HAND_EDGES:
                a = tuple(np.round(points[start]).astype(int))
                b = tuple(np.round(points[end]).astype(int))
                cv2.line(image, a, b, color, 2, cv2.LINE_AA)
            for u, v in points:
                cv2.circle(image, (int(round(u)), int(round(v))), 3, color, -1, cv2.LINE_AA)

            a = tuple(np.round(body_wrist[:2]).astype(int))
            b = tuple(np.round(points[0]).astype(int))
            cv2.line(image, a, b, color, 2, cv2.LINE_AA)

    @classmethod
    def tracking_overlay(
        cls,
        color_bgr: np.ndarray,
        skeleton: SkeletonFrame | None,
        hands: HandFrame | None,
    ) -> np.ndarray:
        """Draw the same body and hand feedback in OpenCV and browser previews."""
        color = color_bgr.copy()
        cls._draw_skeleton(color, skeleton)
        cls._draw_hands(color, skeleton, hands)
        return color

    @classmethod
    def _draw_interaction_zone(cls, image: np.ndarray, locked: bool) -> None:
        height, width = image.shape[:2]
        x0, y0, x1, y1 = cls.INTERACTION_ZONE
        color = (70, 220, 120) if locked else (100, 170, 230)
        cv2.rectangle(
            image,
            (int(width * x0), int(height * y0)),
            (int(width * x1), int(height * y1)),
            color,
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _depth_preview(depth_mm: np.ndarray, width: int, height: int) -> np.ndarray:
        if depth_mm.shape[:2] != (height, width):
            depth_mm = cv2.resize(depth_mm, (width, height), interpolation=cv2.INTER_NEAREST)
        valid = (depth_mm >= 200) & (depth_mm <= 6000)
        normalized = np.zeros_like(depth_mm, dtype=np.uint8)
        normalized[valid] = np.clip((depth_mm[valid] - 200) / 5800 * 255, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(255 - normalized, cv2.COLORMAP_TURBO)
        colored[~valid] = 0
        return colored

    @staticmethod
    def _draw_3d_view(
        canvas: np.ndarray,
        skeleton: SkeletonFrame,
        *,
        x0: int,
        x1: int,
    ) -> None:
        xyz = skeleton.joints_3d[:, :3]
        valid = np.isfinite(xyz).all(axis=1)
        if valid.sum() < 2:
            return

        height = canvas.shape[0]
        y_values = xyz[valid, 1]
        y_min = float(y_values.min())
        y_max = float(y_values.max())
        vertical_span = max(y_max - y_min, 900.0)
        scale = height * 0.70 / vertical_span
        center_x = (x0 + x1) * 0.5
        center_y_value = (y_min + y_max) * 0.5
        center_y = height * 0.52

        horizontal = xyz[:, 0]
        horizontal_center = float(np.median(xyz[valid, 0]))
        z_values = xyz[valid, 2]
        z_near = float(z_values.min())
        z_span = max(float(z_values.max()) - z_near, 250.0)

        def depth_color(depth: float) -> tuple[int, int, int]:
            near = 1.0 - float(np.clip((depth - z_near) / z_span, 0.0, 1.0))
            return (
                int(55 - near * 25),
                int(135 + near * 85),
                int(165 + near * 90),
            )

        projected = np.full((len(xyz), 2), np.nan, dtype=np.float32)
        projected[valid, 0] = center_x + (horizontal[valid] - horizontal_center) * scale
        projected[valid, 1] = center_y + (xyz[valid, 1] - center_y_value) * scale

        torso = DemoRenderer._derived_torso(xyz, valid)

        def project_point(point: np.ndarray) -> tuple[int, int]:
            return (
                int(round(center_x + (point[0] - horizontal_center) * scale)),
                int(round(center_y + (point[1] - center_y_value) * scale)),
            )

        floor_y = int(round(center_y + (y_max - center_y_value) * scale))
        cv2.line(canvas, (x0 + 18, floor_y), (x1 - 18, floor_y), (55, 65, 70), 1, cv2.LINE_AA)
        cv2.line(canvas, (int(center_x), 50), (int(center_x), floor_y), (38, 48, 52), 1, cv2.LINE_AA)

        for start, end in SKELETON_EDGES:
            if not valid[start] or not valid[end]:
                continue
            a = tuple(np.round(projected[start]).astype(int))
            b = tuple(np.round(projected[end]).astype(int))
            color = depth_color(float((xyz[start, 2] + xyz[end, 2]) * 0.5))
            cv2.line(canvas, a, b, color, 4, cv2.LINE_AA)
        for joint_id in np.flatnonzero(valid):
            point = tuple(np.round(projected[joint_id]).astype(int))
            color = depth_color(float(xyz[joint_id, 2]))
            radius = 6 if skeleton.valid_depth[joint_id] else 4
            cv2.circle(canvas, point, radius, color, -1, cv2.LINE_AA)

        if "chest" in torso and "pelvis" in torso:
            spine = (torso["shoulder_center"], torso["chest"], torso["pelvis"])
            for a, b in zip(spine, spine[1:]):
                depth = float((a[2] + b[2]) * 0.5)
                cv2.line(canvas, project_point(a), project_point(b), depth_color(depth), 4, cv2.LINE_AA)
            for point in torso.values():
                cv2.circle(canvas, project_point(point), 5, depth_color(float(point[2])), -1, cv2.LINE_AA)

    @classmethod
    def _skeleton_3d_preview(
        cls,
        skeleton: SkeletonFrame | None,
        width: int,
        height: int,
    ) -> np.ndarray:
        canvas = np.full((height, width, 3), (12, 17, 20), dtype=np.uint8)
        cv2.putText(canvas, "3D BODY", (22, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (145, 160, 166), 1, cv2.LINE_AA)
        if skeleton is not None:
            cls._draw_3d_view(canvas, skeleton, x0=0, x1=width)
        return canvas

    def render_status(self, status: str, detail: str = "") -> np.ndarray:
        canvas = np.full(
            (self.PANEL_HEIGHT + self.STATUS_HEIGHT, self.PANEL_WIDTH * 2, 3),
            (10, 15, 18),
            dtype=np.uint8,
        )
        label = status.replace("_", " ").upper()
        if status in ("connecting", "reconnecting"):
            label = "CAMERA RECONNECTING" if status == "reconnecting" else "CAMERA CONNECTING"
        elif status == "waiting_for_frame":
            label = "WAITING FOR CAMERA FRAME"
        cv2.putText(
            canvas,
            "GEMINI 335L 3D SKELETON",
            (48, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (190, 205, 210),
            2,
            cv2.LINE_AA,
        )
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        x = (canvas.shape[1] - text_size[0]) // 2
        y = canvas.shape[0] // 2
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 180, 255), 2, cv2.LINE_AA)
        if detail:
            compact = detail.replace("\r", " ").replace("\n", " ")[:150]
            cv2.putText(
                canvas,
                compact,
                (48, canvas.shape[0] - 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (135, 150, 156),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def render(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        skeleton: SkeletonFrame | None,
        hands: HandFrame | None,
        *,
        fps: float,
        preprocess_ms: float,
        inference_ms: float,
        postprocess_ms: float,
        hand_ms: float,
        fusion_ms: float,
        render_ms: float,
        total_ms: float,
        total_p95_ms: float,
        dropped_frames: int,
        device: str,
        connection: str,
        stream: str,
        recording: bool,
        status: str,
        person_locked: bool = False,
        person_distance_m: float | None = None,
        hand_status: str = "disabled",
        hand_age_frames: int = -1,
        diagnostic: bool = False,
    ) -> np.ndarray:
        color = self.tracking_overlay(color_bgr, skeleton, hands)
        if diagnostic:
            self._draw_interaction_zone(color, person_locked)
        left = self._fit(color, self.PANEL_WIDTH, self.PANEL_HEIGHT)
        if diagnostic:
            right = self._depth_preview(depth_mm, self.PANEL_WIDTH, self.PANEL_HEIGHT)
        elif self.intent_animation is not None:
            right = self.intent_animation.render(self.PANEL_WIDTH, self.PANEL_HEIGHT)
        elif self.animation is not None:
            right = self.animation.render(self.PANEL_WIDTH, self.PANEL_HEIGHT)
        elif self.avatar is not None:
            source_height, source_width = color_bgr.shape[:2]
            right = self.avatar.render(
                skeleton,
                self.PANEL_WIDTH,
                self.PANEL_HEIGHT,
                (source_width, source_height),
            )
        else:
            right = self._skeleton_3d_preview(skeleton, self.PANEL_WIDTH, self.PANEL_HEIGHT)
        canvas = np.zeros((self.PANEL_HEIGHT + self.STATUS_HEIGHT, self.PANEL_WIDTH * 2, 3), dtype=np.uint8)
        canvas[:self.PANEL_HEIGHT, :self.PANEL_WIDTH] = left
        canvas[:self.PANEL_HEIGHT, self.PANEL_WIDTH:] = right

        valid_count = int(skeleton.valid_depth.sum()) if skeleton is not None else 0
        y0 = self.PANEL_HEIGHT + 24
        status_color = (75, 220, 120) if status == "streaming" else (80, 180, 255)
        person_status = "LOCKED" if person_locked else "WAITING FOR PERSON"
        distance = f"   Distance {person_distance_m:.2f} m" if person_distance_m is not None else ""
        hand_age = f" age {hand_age_frames}f" if hand_age_frames >= 0 else ""
        if diagnostic:
            cv2.putText(canvas, "RGB + body / hand skeleton", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(canvas, "Aligned depth", (self.PANEL_WIDTH + 16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(
                canvas,
                f"FPS {fps:5.1f}   Total {total_ms:5.1f} ms   P95 {total_p95_ms:5.1f} ms   Skipped {dropped_frames}",
                (16, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 230, 235), 1, cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Prep {preprocess_ms:4.1f}   Body {inference_ms:4.1f}   Decode {postprocess_ms:4.1f}   Hands {hand_ms:4.1f}   Fusion {fusion_ms:4.1f}   Render {render_ms:4.1f} ms",
                (16, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 218, 225), 1, cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"OpenVINO {device}   {connection}   {stream}   3D joints {valid_count:02d}/18",
                (16, y0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 230, 235), 1, cv2.LINE_AA,
            )
            status_text = f"{status.upper()}   {person_status}{distance}   Hands {hand_status}{hand_age}"
            status_y = y0 + 78
        else:
            hand_count = sum(1 for hand in hands.hands if hand.current) if hands is not None else 0
            status_text = f"{person_status}{distance}   BODY {valid_count:02d}/18   HANDS {hand_count}/2"
            status_y = self.PANEL_HEIGHT + 70
        cv2.putText(canvas, status_text, (24, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.68 if not diagnostic else 0.52, status_color, 1, cv2.LINE_AA)
        if recording:
            cv2.circle(canvas, (self.PANEL_WIDTH * 2 - 108, y0 + 70), 7, (40, 40, 240), -1)
            cv2.putText(canvas, "REC", (self.PANEL_WIDTH * 2 - 92, y0 + 77), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 240), 1)
        return canvas


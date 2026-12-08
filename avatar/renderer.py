from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from skeleton import SkeletonFrame


class AvatarRenderer:
    BACKGROUND = (12, 17, 20)

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)
        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if config.get("version") != 1:
            raise ValueError(f"Unsupported avatar rig version: {config.get('version')}")
        self.canvas_size = np.asarray(config["canvas_size"], dtype=np.float32)
        self.anchors = {name: np.asarray(point, dtype=np.float32) for name, point in config["anchors"].items()}
        self.parts = []
        self.rest_angles: dict[str, float] = {}
        for name, data in sorted(config["parts"].items(), key=lambda item: item[1]["z"]):
            image_path = self.config_path.parent / data["file"]
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                raise ValueError(f"Avatar layer must be RGBA: {image_path}")
            rest_pivot = np.asarray(data["rest_pivot"], dtype=np.float32)
            rest_tip = np.asarray(data["rest_tip"], dtype=np.float32)
            rest_angle = self._angle(rest_pivot, rest_tip)
            self.rest_angles[name] = rest_angle
            self.parts.append({
                "name": name, "image": image, "pivot": np.asarray(data["pivot"], dtype=np.float32),
                "rest_pivot": rest_pivot, "rest_angle": rest_angle,
            })
        self._angles: dict[str, float] = {}
        self._missing_seconds: dict[str, float] = {}
        self._root_x: float | None = None
        self._last_update = time.monotonic()

    @staticmethod
    def _angle(start: np.ndarray, end: np.ndarray) -> float:
        delta = end - start
        return math.degrees(math.atan2(float(delta[1]), float(delta[0])))

    @staticmethod
    def _valid(joints: np.ndarray, *indices: int) -> bool:
        return all(joints[index, 2] > 0 for index in indices)

    def _target_angles(self, skeleton: SkeletonFrame | None) -> dict[str, float | None]:
        targets: dict[str, float | None] = {part["name"]: None for part in self.parts}
        if skeleton is None:
            return targets
        joints = skeleton.joints_2d
        if self._valid(joints, 2, 5, 8, 11):
            shoulders = (joints[2, :2] + joints[5, :2]) * 0.5
            pelvis = (joints[8, :2] + joints[11, :2]) * 0.5
            torso_angle = self._angle(pelvis, shoulders)
            targets["torso"] = torso_angle
            targets["head"] = torso_angle
            targets["right_shoulder_socket"] = torso_angle
            targets["left_shoulder_socket"] = torso_angle
        limb_joints = {
            "right_upper_arm": (2, 3), "right_forearm": (3, 4),
            "left_upper_arm": (5, 6), "left_forearm": (6, 7),
            "right_leg": (8, 10), "left_leg": (11, 13),
        }
        for name, (root, endpoint) in limb_joints.items():
            if self._valid(joints, root, endpoint):
                targets[name] = self._angle(joints[root, :2], joints[endpoint, :2])
        return targets

    def _pose(self, skeleton: SkeletonFrame | None, source_size: tuple[int, int]) -> tuple[dict[str, float], float]:
        now = time.monotonic()
        delta_seconds = float(np.clip(now - self._last_update, 1.0 / 240.0, 0.1))
        self._last_update = now
        targets = self._target_angles(skeleton)
        smoothed = {}
        angle_limits = {
            "torso": 18.0, "head": 18.0,
            "right_shoulder_socket": 18.0, "left_shoulder_socket": 18.0,
            "right_upper_arm": 95.0, "left_upper_arm": 95.0,
            "right_forearm": 135.0, "left_forearm": 135.0,
            "right_leg": 55.0, "left_leg": 55.0,
        }
        time_constants = {
            "torso": 0.14, "head": 0.16,
            "right_shoulder_socket": 0.14, "left_shoulder_socket": 0.14,
            "right_upper_arm": 0.10, "left_upper_arm": 0.10,
            "right_forearm": 0.08, "left_forearm": 0.08,
            "right_leg": 0.13, "left_leg": 0.13,
        }
        speed_limits = {
            "torso": 120.0, "head": 100.0,
            "right_shoulder_socket": 120.0, "left_shoulder_socket": 120.0,
            "right_upper_arm": 360.0, "left_upper_arm": 360.0,
            "right_forearm": 480.0, "left_forearm": 480.0,
            "right_leg": 240.0, "left_leg": 240.0,
        }
        for name, target in targets.items():
            rest = self.rest_angles[name]
            previous = self._angles.get(name, rest)
            if target is None:
                missing = self._missing_seconds.get(name, 0.0) + delta_seconds
                self._missing_seconds[name] = missing
                target = previous if missing < 0.45 else rest
            else:
                self._missing_seconds[name] = 0.0
            limit = angle_limits.get(name, 180.0)
            rest_delta = np.clip((target - rest + 180.0) % 360.0 - 180.0, -limit, limit)
            target = rest + float(rest_delta)
            target_delta = (target - previous + 180.0) % 360.0 - 180.0
            if abs(target_delta) < 1.2:
                target_delta = 0.0
            alpha = 1.0 - math.exp(-delta_seconds / time_constants.get(name, 0.12))
            step = target_delta * alpha
            max_step = speed_limits.get(name, 300.0) * delta_seconds
            value = previous + float(np.clip(step, -max_step, max_step))
            smoothed[name] = value
        self._angles = smoothed

        target_root_x = 0.5
        if skeleton is not None and self._valid(skeleton.joints_2d, 8, 11):
            pelvis_x = float((skeleton.joints_2d[8, 0] + skeleton.joints_2d[11, 0]) * 0.5)
            target_root_x = float(np.clip(pelvis_x / max(source_size[0], 1), 0.25, 0.75))
        root_alpha = 1.0 - math.exp(-delta_seconds / 0.18)
        self._root_x = target_root_x if self._root_x is None else self._root_x + (target_root_x - self._root_x) * root_alpha
        return smoothed, self._root_x

    @staticmethod
    def _rotate_offset(offset: np.ndarray, angle_degrees: float) -> np.ndarray:
        radians = math.radians(angle_degrees)
        cosine, sine = math.cos(radians), math.sin(radians)
        return np.asarray([offset[0] * cosine - offset[1] * sine, offset[0] * sine + offset[1] * cosine], dtype=np.float32)

    @staticmethod
    def _alpha_over(canvas: np.ndarray, overlay: np.ndarray) -> None:
        alpha = overlay[:, :, 3:4].astype(np.float32) / 255.0
        canvas[:] = (overlay[:, :, :3].astype(np.float32) * alpha + canvas.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    @classmethod
    def _warp_part(cls, canvas: np.ndarray, image: np.ndarray, matrix: np.ndarray) -> None:
        source_height, source_width = image.shape[:2]
        corners = np.asarray(
            [[0, 0, 1], [source_width, 0, 1], [source_width, source_height, 1], [0, source_height, 1]],
            dtype=np.float32,
        )
        transformed = corners @ matrix.T
        x0, y0 = np.floor(transformed.min(axis=0)).astype(int)
        x1, y1 = np.ceil(transformed.max(axis=0)).astype(int)
        if x1 <= 0 or y1 <= 0 or x0 >= canvas.shape[1] or y0 >= canvas.shape[0]:
            return

        local_matrix = matrix.copy()
        local_matrix[0, 2] -= x0
        local_matrix[1, 2] -= y0
        warped = cv2.warpAffine(
            image,
            local_matrix,
            (max(1, x1 - x0), max(1, y1 - y0)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        destination_x0, destination_y0 = max(0, x0), max(0, y0)
        destination_x1, destination_y1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
        source_x0, source_y0 = destination_x0 - x0, destination_y0 - y0
        source_x1 = source_x0 + destination_x1 - destination_x0
        source_y1 = source_y0 + destination_y1 - destination_y0
        cls._alpha_over(
            canvas[destination_y0:destination_y1, destination_x0:destination_x1],
            warped[source_y0:source_y1, source_x0:source_x1],
        )

    def render(self, skeleton: SkeletonFrame | None, width: int, height: int, source_size: tuple[int, int]) -> np.ndarray:
        canvas = np.full((height, width, 3), self.BACKGROUND, dtype=np.uint8)
        angles, root_x_normalized = self._pose(skeleton, source_size)
        scale = min(width * 0.92 / self.canvas_size[0], height * 0.99 / self.canvas_size[1])
        floor_y = height * 0.96
        pelvis = self.anchors["pelvis"]
        root = np.asarray([
            width * (0.5 + (root_x_normalized - 0.5) * 0.36),
            floor_y - (self.canvas_size[1] - pelvis[1]) * scale,
        ], dtype=np.float32)
        torso_rest = self.rest_angles["torso"]
        torso_delta = angles["torso"] - torso_rest

        cv2.ellipse(canvas, (int(round(root[0])), int(round(floor_y - 2))), (70, 8), 0, 0, 360, (20, 25, 27), -1, cv2.LINE_AA)
        cv2.line(canvas, (24, int(floor_y)), (width - 24, int(floor_y)), (40, 49, 53), 1, cv2.LINE_AA)
        anchor_for_part = {
            "torso": "pelvis", "head": "neck",
            "right_shoulder_socket": "right_shoulder", "left_shoulder_socket": "left_shoulder",
            "right_upper_arm": "right_shoulder", "left_upper_arm": "left_shoulder",
            "right_forearm": "right_elbow", "left_forearm": "left_elbow",
            "right_leg": "right_hip", "left_leg": "left_hip",
        }
        world_anchors = {
            name: root + self._rotate_offset((anchor - pelvis) * scale, torso_delta)
            for name, anchor in self.anchors.items()
        }
        for side in ("right", "left"):
            shoulder = world_anchors[f"{side}_shoulder"]
            rest_vector = (self.anchors[f"{side}_elbow"] - self.anchors[f"{side}_shoulder"]) * scale
            upper_delta = angles[f"{side}_upper_arm"] - self.rest_angles[f"{side}_upper_arm"]
            world_anchors[f"{side}_elbow"] = shoulder + self._rotate_offset(rest_vector, upper_delta)
        for part in self.parts:
            name = part["name"]
            desired_pivot = world_anchors[anchor_for_part[name]]
            rotation = -((angles[name] - part["rest_angle"] + 180.0) % 360.0 - 180.0)
            matrix = cv2.getRotationMatrix2D(tuple(part["pivot"]), rotation, scale)
            matrix[0, 2] += desired_pivot[0] - part["pivot"][0]
            matrix[1, 2] += desired_pivot[1] - part["pivot"][1]
            self._warp_part(canvas, part["image"], matrix)
        return canvas

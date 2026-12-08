from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from camera import CameraIntrinsics
from .filters import OneEuroFilter


JOINT_NAMES = (
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist", "right_hip", "right_knee",
    "right_ankle", "left_hip", "left_knee", "left_ankle", "right_eye",
    "left_eye", "right_ear", "left_ear",
)

SKELETON_EDGES = (
    (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
)

BONE_CONSTRAINT_EDGES = (
    (2, 3), (3, 4), (5, 6), (6, 7),
    (8, 9), (9, 10), (11, 12), (12, 13),
)


@dataclass(frozen=True)
class SkeletonFrame:
    joints_2d: np.ndarray
    joints_3d: np.ndarray
    valid_depth: np.ndarray
    constrained: np.ndarray | None = None


class DepthSkeletonFusion:
    def __init__(
        self,
        confidence_threshold: float = 0.25,
        window_size: int = 7,
        min_depth_mm: float = 200.0,
        max_depth_mm: float = 6000.0,
        hold_frames: int = 3,
        max_depth_speed_mm_s: float = 2500.0,
        base_depth_jump_mm: float = 100.0,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.radius = window_size // 2
        self.min_depth_mm = min_depth_mm
        self.max_depth_mm = max_depth_mm
        self.hold_frames = hold_frames
        self.max_depth_speed_mm_s = max_depth_speed_mm_s
        self.base_depth_jump_mm = base_depth_jump_mm
        self.filters_2d = [OneEuroFilter(min_cutoff=1.5, beta=0.03) for _ in JOINT_NAMES]
        self.filters_3d = [OneEuroFilter(min_cutoff=1.2, beta=0.015) for _ in JOINT_NAMES]
        self.last_xyz = np.full((len(JOINT_NAMES), 3), np.nan, dtype=np.float32)
        self.last_valid_time = np.full(len(JOINT_NAMES), np.nan, dtype=np.float64)
        self.missing_depth = np.full(len(JOINT_NAMES), hold_frames + 1, dtype=np.int32)
        self.pending_depth = np.full(len(JOINT_NAMES), np.nan, dtype=np.float32)
        self.pending_count = np.zeros(len(JOINT_NAMES), dtype=np.int32)
        self.bone_history = [deque(maxlen=30) for _ in BONE_CONSTRAINT_EDGES]

    def reset(self) -> None:
        for filter_instance in self.filters_2d + self.filters_3d:
            filter_instance.reset()
        self.last_xyz.fill(np.nan)
        self.last_valid_time.fill(np.nan)
        self.missing_depth.fill(self.hold_frames + 1)
        self.pending_depth.fill(np.nan)
        self.pending_count.fill(0)
        for history in self.bone_history:
            history.clear()

    def _sample_depth(
        self,
        depth_mm: np.ndarray,
        u: float,
        v: float,
        previous_depth: float | None = None,
    ) -> float | None:
        x = int(round(u))
        y = int(round(v))
        height, width = depth_mm.shape
        x0 = max(0, x - self.radius)
        x1 = min(width, x + self.radius + 1)
        y0 = max(0, y - self.radius)
        y1 = min(height, y + self.radius + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        region = depth_mm[y0:y1, x0:x1]
        valid = region[(region >= self.min_depth_mm) & (region <= self.max_depth_mm)]
        if valid.size < 3:
            return None

        anchor = previous_depth
        if anchor is None or not np.isfinite(anchor):
            cy0 = max(0, y - 1)
            cy1 = min(height, y + 2)
            cx0 = max(0, x - 1)
            cx1 = min(width, x + 2)
            core = depth_mm[cy0:cy1, cx0:cx1]
            core_valid = core[(core >= self.min_depth_mm) & (core <= self.max_depth_mm)]
            if core_valid.size:
                anchor = float(np.median(core_valid))
            else:
                anchor = float(np.median(valid))

        tolerance = max(90.0, float(anchor) * 0.045)
        clustered = valid[np.abs(valid - anchor) <= tolerance]
        if clustered.size >= 3:
            return float(np.median(clustered))
        return float(np.median(valid))

    def _depth_is_stable(self, joint_id: int, depth: float, timestamp_s: float) -> bool:
        previous = float(self.last_xyz[joint_id, 2])
        previous_time = float(self.last_valid_time[joint_id])
        if (
            not np.isfinite(previous)
            or not np.isfinite(previous_time)
            or self.missing_depth[joint_id] > self.hold_frames
        ):
            self.pending_depth[joint_id] = np.nan
            self.pending_count[joint_id] = 0
            return True

        dt = max(timestamp_s - previous_time, 1.0 / 120.0)
        allowed_jump = self.base_depth_jump_mm + self.max_depth_speed_mm_s * dt
        if abs(depth - previous) <= allowed_jump:
            self.pending_depth[joint_id] = np.nan
            self.pending_count[joint_id] = 0
            return True

        pending = float(self.pending_depth[joint_id])
        pending_tolerance = max(90.0, depth * 0.045)
        if np.isfinite(pending) and abs(depth - pending) <= pending_tolerance:
            self.pending_count[joint_id] += 1
        else:
            self.pending_depth[joint_id] = depth
            self.pending_count[joint_id] = 1

        if self.pending_count[joint_id] >= 2:
            self.pending_depth[joint_id] = np.nan
            self.pending_count[joint_id] = 0
            return True
        return False

    def _apply_bone_constraints(
        self,
        joints_3d: np.ndarray,
        valid_depth: np.ndarray,
    ) -> np.ndarray:
        constrained = np.zeros(len(JOINT_NAMES), dtype=bool)
        for edge_id, (parent_id, child_id) in enumerate(BONE_CONSTRAINT_EDGES):
            parent = joints_3d[parent_id, :3]
            child = joints_3d[child_id, :3]
            if not np.isfinite(parent).all() or not np.isfinite(child).all():
                continue
            vector = child - parent
            length = float(np.linalg.norm(vector))
            if length < 40.0 or length > 1200.0:
                continue

            history = self.bone_history[edge_id]
            if len(history) < 8:
                if valid_depth[parent_id] and valid_depth[child_id]:
                    history.append(length)
                continue

            reference = float(np.median(history))
            lower = reference * 0.70
            upper = reference * 1.30
            if lower <= length <= upper:
                if valid_depth[parent_id] and valid_depth[child_id]:
                    history.append(length)
                continue

            target_length = float(np.clip(length, lower, upper))
            target = parent + vector / length * target_length
            joints_3d[child_id, :3] = child * 0.5 + target * 0.5
            constrained[child_id] = True
        return constrained

    @staticmethod
    def _project(u: float, v: float, depth_mm: float, intrinsics: CameraIntrinsics) -> np.ndarray:
        x = (u - intrinsics.cx) * depth_mm / intrinsics.fx
        y = (v - intrinsics.cy) * depth_mm / intrinsics.fy
        return np.asarray((x, y, depth_mm), dtype=np.float32)

    def fuse(
        self,
        pose: np.ndarray,
        depth_mm: np.ndarray,
        intrinsics: CameraIntrinsics,
        timestamp_s: float,
    ) -> SkeletonFrame:
        joints_2d = np.zeros((len(JOINT_NAMES), 3), dtype=np.float32)
        joints_3d = np.full((len(JOINT_NAMES), 4), np.nan, dtype=np.float32)
        valid_depth = np.zeros(len(JOINT_NAMES), dtype=bool)

        for joint_id in range(len(JOINT_NAMES)):
            u, v, confidence = map(float, pose[joint_id])
            if confidence < self.confidence_threshold:
                self.missing_depth[joint_id] += 1
                continue

            filtered_uv = self.filters_2d[joint_id](np.asarray((u, v)), timestamp_s)
            joints_2d[joint_id] = (filtered_uv[0], filtered_uv[1], confidence)
            previous_depth = None
            if self.missing_depth[joint_id] <= self.hold_frames:
                previous_depth = float(self.last_xyz[joint_id, 2])
            depth = self._sample_depth(depth_mm, u, v, previous_depth)
            if depth is not None and self._depth_is_stable(joint_id, depth, timestamp_s):
                xyz = self._project(u, v, depth, intrinsics)
                xyz = self.filters_3d[joint_id](xyz, timestamp_s)
                self.last_xyz[joint_id] = xyz
                self.last_valid_time[joint_id] = timestamp_s
                self.missing_depth[joint_id] = 0
                valid_depth[joint_id] = True
                joints_3d[joint_id] = (*xyz, confidence)
            else:
                self.missing_depth[joint_id] += 1
                if self.missing_depth[joint_id] <= self.hold_frames and np.isfinite(self.last_xyz[joint_id]).all():
                    decay = 1.0 - self.missing_depth[joint_id] / (self.hold_frames + 1)
                    joints_3d[joint_id] = (*self.last_xyz[joint_id], confidence * decay)

        constrained = self._apply_bone_constraints(joints_3d, valid_depth)
        finite = np.isfinite(joints_3d[:, :3]).all(axis=1)
        self.last_xyz[finite] = joints_3d[finite, :3]
        return SkeletonFrame(joints_2d, joints_3d, valid_depth, constrained)


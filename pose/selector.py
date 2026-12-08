from __future__ import annotations

import numpy as np


class PrimaryPersonSelector:
    TORSO_IDS = np.asarray((1, 2, 5, 8, 11), dtype=np.int32)

    def __init__(
        self,
        confidence_threshold: float = 0.25,
        lock_distance_ratio: float = 0.055,
        max_missing_frames: int = 15,
        interaction_zone: tuple[float, float, float, float] = (0.10, 0.05, 0.90, 0.98),
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.lock_distance_ratio = lock_distance_ratio
        self.max_missing_frames = max_missing_frames
        self.interaction_zone = interaction_zone
        self._previous_center = None
        self._previous_pose = None
        self._previous_depth_mm = None
        self._missing_frames = 0
        self._generation = 0

    @property
    def locked(self) -> bool:
        return self._previous_center is not None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def missing_frames(self) -> int:
        return self._missing_frames

    def reset(self) -> None:
        if self._previous_center is not None or self._missing_frames:
            self._generation += 1
        self._previous_center = None
        self._previous_pose = None
        self._previous_depth_mm = None
        self._missing_frames = 0

    @staticmethod
    def _pose_center(pose: np.ndarray, valid: np.ndarray) -> np.ndarray:
        torso_ids = PrimaryPersonSelector.TORSO_IDS
        torso_valid = valid[torso_ids]
        if torso_valid.any():
            return pose[torso_ids[torso_valid], :2].mean(axis=0)
        return pose[valid, :2].mean(axis=0)

    def _inside_interaction_zone(self, center: np.ndarray, width: int, height: int) -> bool:
        x0, y0, x1, y1 = self.interaction_zone
        return bool(x0 * width <= center[0] <= x1 * width and y0 * height <= center[1] <= y1 * height)

    def _mark_missing(self) -> None:
        if self._previous_center is None:
            return
        self._missing_frames += 1
        if self._missing_frames >= self.max_missing_frames:
            self.reset()

    @classmethod
    def _torso_depth(cls, pose: np.ndarray, depth_mm: np.ndarray | None) -> float | None:
        if depth_mm is None:
            return None
        height, width = depth_mm.shape[:2]
        samples = []
        for joint_id in cls.TORSO_IDS:
            if pose[joint_id, 2] < 0.25:
                continue
            x, y = np.round(pose[joint_id, :2]).astype(int)
            if not (0 <= x < width and 0 <= y < height):
                continue
            region = depth_mm[max(0, y - 2):min(height, y + 3),
                              max(0, x - 2):min(width, x + 3)]
            valid = region[np.isfinite(region) & (region >= 300) & (region <= 5000)]
            if valid.size >= 3:
                samples.append(float(np.median(valid)))
        return float(np.median(samples)) if len(samples) >= 2 else None

    def _match_distance(self, pose: np.ndarray, depth_mm: np.ndarray | None) -> float | None:
        """Match the locked torso, rather than an unrelated nearby center."""
        previous = self._previous_pose
        if previous is None:
            return None
        ids = self.TORSO_IDS
        shared = (
            (previous[ids, 2] >= self.confidence_threshold)
            & (pose[ids, 2] >= self.confidence_threshold)
        )
        if int(shared.sum()) < 2:
            return None
        depth = self._torso_depth(pose, depth_mm)
        if depth is not None and self._previous_depth_mm is not None:
            limit = max(250.0, 0.15 * self._previous_depth_mm)
            if abs(depth - self._previous_depth_mm) > limit:
                return None
        displacements = np.linalg.norm(
            pose[ids[shared], :2] - previous[ids[shared], :2], axis=1
        )
        return float(np.median(displacements))

    def select(
        self,
        poses: np.ndarray,
        image_shape,
        depth_mm: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if len(poses) == 0:
            self._mark_missing()
            return None
        height, width = image_shape[:2]
        image_diagonal = np.hypot(width, height)
        candidates = []

        for pose in poses:
            valid = pose[:, 2] >= self.confidence_threshold
            if valid.sum() < 3:
                continue
            points = pose[valid, :2]
            center = self._pose_center(pose, valid)
            bounds = np.ptp(points, axis=0)
            area_score = float(bounds[0] * bounds[1] / max(width * height, 1))
            confidence_score = float(pose[valid, 2].mean())
            center_score = 1.0 - float(np.linalg.norm(center - [width / 2, height / 2]) / image_diagonal)
            distance = None
            if self._previous_center is not None:
                distance = float(np.linalg.norm(center - self._previous_center))
            score = area_score * 2.0 + confidence_score + center_score * 0.35
            candidates.append((pose, center, score, distance))

        if not candidates:
            self._mark_missing()
            return None

        if self._previous_center is not None:
            lock_distance = max(32.0, image_diagonal * self.lock_distance_ratio)
            locked = []
            for candidate in candidates:
                distance = self._match_distance(candidate[0], depth_mm)
                if distance is not None and distance <= lock_distance:
                    locked.append((distance, candidate))
            if not locked:
                self._mark_missing()
                return None
            locked.sort(key=lambda item: item[0])
            if len(locked) > 1 and locked[1][0] - locked[0][0] < 12.0:
                self._mark_missing()
                return None
            best_pose, best_center, _, _ = locked[0][1]
        else:
            candidates = [
                candidate
                for candidate in candidates
                if self._inside_interaction_zone(candidate[1], width, height)
            ]
            if not candidates:
                return None
            best_pose, best_center, _, _ = max(candidates, key=lambda candidate: candidate[2])
            self._generation += 1

        self._previous_center = best_center
        self._previous_pose = best_pose.copy()
        self._previous_depth_mm = self._torso_depth(best_pose, depth_mm)
        self._missing_frames = 0
        return best_pose


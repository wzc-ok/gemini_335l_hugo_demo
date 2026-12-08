"""OpenPose output decoder adapted from Intel Open Model Zoo.

Copyright (C) 2020-2024 Intel Corporation
SPDX-License-Identifier: Apache-2.0

The original implementation is in Open Model Zoo under
``demos/common/python/model_zoo/model_api/models/open_pose.py``. This version
returns all 18 OpenPose joints instead of converting to COCO's 17-joint order.
"""

from __future__ import annotations

import numpy as np


class OpenPoseDecoder:
    BODY_PARTS_KPT_IDS = (
        (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
        (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
        (2, 16), (5, 17),
    )
    BODY_PARTS_PAF_IDS = (12, 20, 14, 16, 22, 24, 0, 2, 4, 6, 8, 10, 28, 30, 34, 32, 36, 18, 26)

    def __init__(
        self,
        num_joints: int = 18,
        max_points: int = 100,
        score_threshold: float = 0.1,
        min_paf_alignment_score: float = 0.05,
        delta: float = 0.5,
    ) -> None:
        self.num_joints = num_joints
        self.max_points = max_points
        self.score_threshold = score_threshold
        self.min_paf_alignment_score = min_paf_alignment_score
        self.delta = delta
        self.points_per_limb = 10
        self.grid = np.arange(self.points_per_limb, dtype=np.float32).reshape(1, -1, 1)

    def __call__(self, heatmaps: np.ndarray, nms_heatmaps: np.ndarray, pafs: np.ndarray):
        _, _, height, width = heatmaps.shape
        keypoints = self.extract_points(heatmaps, nms_heatmaps)
        pafs = np.transpose(pafs, (0, 2, 3, 1))

        if self.delta > 0:
            for points in keypoints:
                points[:, :2] += self.delta
                np.clip(points[:, 0], 0, width - 1, out=points[:, 0])
                np.clip(points[:, 1], 0, height - 1, out=points[:, 1])

        pose_entries, all_keypoints = self.group_keypoints(keypoints, pafs, self.num_joints + 2)
        poses = []
        scores = []
        for entry in pose_entries:
            pose = np.zeros((self.num_joints, 3), dtype=np.float32)
            for joint_id, keypoint_id in enumerate(entry[:-2]):
                if keypoint_id >= 0:
                    pose[joint_id] = all_keypoints[int(keypoint_id), :3]
            poses.append(pose)
            scores.append(float(entry[-2] / max(entry[-1], 1)))

        if not poses:
            return np.empty((0, self.num_joints, 3), dtype=np.float32), np.empty(0, dtype=np.float32)
        return np.asarray(poses, dtype=np.float32), np.asarray(scores, dtype=np.float32)

    def extract_points(self, heatmaps: np.ndarray, nms_heatmaps: np.ndarray):
        _, channels, height, width = heatmaps.shape
        if channels < self.num_joints:
            raise ValueError("OpenPose heatmap output has too few joint channels")
        xs, ys, scores = self.top_k(nms_heatmaps)
        masks = scores > self.score_threshold
        all_keypoints = []
        keypoint_id = 0
        for joint in range(self.num_joints):
            mask = masks[0, joint]
            x = xs[0, joint][mask].ravel()
            y = ys[0, joint][mask].ravel()
            score = scores[0, joint][mask].ravel()
            count = len(x)
            if count == 0:
                all_keypoints.append(np.empty((0, 4), dtype=np.float32))
                continue
            x, y = self.refine(heatmaps[0, joint], x, y)
            np.clip(x, 0, width - 1, out=x)
            np.clip(y, 0, height - 1, out=y)
            points = np.empty((count, 4), dtype=np.float32)
            points[:, 0] = x
            points[:, 1] = y
            points[:, 2] = score
            points[:, 3] = np.arange(keypoint_id, keypoint_id + count)
            keypoint_id += count
            all_keypoints.append(points)
        return all_keypoints

    def top_k(self, heatmaps: np.ndarray):
        batch, channels, _, width = heatmaps.shape
        flattened = heatmaps.reshape(batch, channels, -1)
        count = min(self.max_points, flattened.shape[2])
        indices = flattened.argpartition(-count, axis=2)[:, :, -count:]
        scores = np.take_along_axis(flattened, indices, axis=2)
        order = np.argsort(-scores, axis=2)
        indices = np.take_along_axis(indices, order, axis=2)
        scores = np.take_along_axis(scores, order, axis=2)
        y, x = np.divmod(indices, width)
        return x, y, scores

    @staticmethod
    def refine(heatmap: np.ndarray, x: np.ndarray, y: np.ndarray):
        height, width = heatmap.shape[-2:]
        valid = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
        xx = x[valid]
        yy = y[valid]
        dx = np.sign(heatmap[yy, xx + 1] - heatmap[yy, xx - 1]).astype(np.float32) * 0.25
        dy = np.sign(heatmap[yy + 1, xx] - heatmap[yy - 1, xx]).astype(np.float32) * 0.25
        x = x.astype(np.float32)
        y = y.astype(np.float32)
        x[valid] += dx
        y[valid] += dy
        return x, y

    @staticmethod
    def is_disjoint(pose_a: np.ndarray, pose_b: np.ndarray) -> bool:
        pose_a = pose_a[:-2]
        pose_b = pose_b[:-2]
        return bool(np.all((pose_a == pose_b) | (pose_a < 0) | (pose_b < 0)))

    def update_poses(self, joint_a, joint_b, all_keypoints, connections, entries, entry_size):
        for connection in connections:
            pose_a_index = -1
            pose_b_index = -1
            for index, pose in enumerate(entries):
                if pose[joint_a] == connection[0]:
                    pose_a_index = index
                if pose[joint_b] == connection[1]:
                    pose_b_index = index
            if pose_a_index < 0 and pose_b_index < 0:
                entry = np.full(entry_size, -1, dtype=np.float32)
                entry[joint_a] = connection[0]
                entry[joint_b] = connection[1]
                entry[-1] = 2
                entry[-2] = np.sum(all_keypoints[connection[0:2], 2]) + connection[2]
                entries.append(entry)
            elif pose_a_index >= 0 and pose_b_index >= 0 and pose_a_index != pose_b_index:
                pose_a = entries[pose_a_index]
                pose_b = entries[pose_b_index]
                if self.is_disjoint(pose_a, pose_b):
                    pose_a += pose_b
                    pose_a[:-2] += 1
                    pose_a[-2] += connection[2]
                    del entries[pose_b_index]
            elif pose_a_index >= 0 and pose_b_index >= 0:
                entries[pose_a_index][-2] += connection[2]
            elif pose_a_index >= 0:
                pose = entries[pose_a_index]
                if pose[joint_b] < 0:
                    pose[-2] += all_keypoints[connection[1], 2]
                pose[joint_b] = connection[1]
                pose[-2] += connection[2]
                pose[-1] += 1
            elif pose_b_index >= 0:
                pose = entries[pose_b_index]
                if pose[joint_a] < 0:
                    pose[-2] += all_keypoints[connection[0], 2]
                pose[joint_a] = connection[0]
                pose[-2] += connection[2]
                pose[-1] += 1
        return entries

    @staticmethod
    def connections_nms(a_indices, b_indices, affinity_scores):
        order = affinity_scores.argsort()[::-1]
        affinity_scores = affinity_scores[order]
        a_indices = a_indices[order]
        b_indices = b_indices[order]
        selected = []
        used_a = set()
        used_b = set()
        for position, (index_a, index_b) in enumerate(zip(a_indices, b_indices)):
            if index_a not in used_a and index_b not in used_b:
                selected.append(position)
                used_a.add(index_a)
                used_b.add(index_b)
        selected = np.asarray(selected, dtype=np.int32)
        return a_indices[selected], b_indices[selected], affinity_scores[selected]

    def group_keypoints(self, keypoints_by_type, pafs: np.ndarray, entry_size: int):
        non_empty = [points for points in keypoints_by_type if len(points)]
        if not non_empty:
            return np.empty((0, entry_size), dtype=np.float32), np.empty((0, 4), dtype=np.float32)
        all_keypoints = np.concatenate(keypoints_by_type, axis=0)
        entries = []

        for limb_id, paf_channel in enumerate(self.BODY_PARTS_PAF_IDS):
            joint_a, joint_b = self.BODY_PARTS_KPT_IDS[limb_id]
            points_a = keypoints_by_type[joint_a]
            points_b = keypoints_by_type[joint_b]
            count_a = len(points_a)
            count_b = len(points_b)
            if count_a == 0 or count_b == 0:
                continue

            a = np.broadcast_to(points_a[None, :, :2], (count_b, count_a, 2))
            vectors = (points_b[:, None, :2] - a).reshape(-1, 1, 2)
            steps = vectors / (self.points_per_limb - 1)
            sample_points = steps * self.grid + a.reshape(-1, 1, 2)
            sample_points = sample_points.round().astype(np.int32)
            x = sample_points[..., 0].ravel()
            y = sample_points[..., 1].ravel()

            field = pafs[0, :, :, paf_channel:paf_channel + 2][y, x]
            field = field.reshape(-1, self.points_per_limb, 2)
            norms = np.linalg.norm(vectors, ord=2, axis=-1, keepdims=True)
            unit_vectors = vectors / (norms + 1e-6)
            affinity = (field * unit_vectors).sum(-1).reshape(-1, self.points_per_limb)
            valid = affinity > self.min_paf_alignment_score
            valid_count = valid.sum(1)
            affinity = (affinity * valid).sum(1) / (valid_count + 1e-6)
            candidates = np.where((affinity > 0) & (valid_count / self.points_per_limb > 0.8))[0]
            if len(candidates) == 0:
                continue

            b_indices, a_indices = np.divmod(candidates, count_a)
            a_indices, b_indices, scores = self.connections_nms(a_indices, b_indices, affinity[candidates])
            connections = list(
                zip(
                    points_a[a_indices, 3].astype(np.int32),
                    points_b[b_indices, 3].astype(np.int32),
                    scores,
                )
            )
            entries = self.update_poses(
                joint_a, joint_b, all_keypoints, connections, entries, entry_size
            )

        entries = np.asarray(entries, dtype=np.float32).reshape(-1, entry_size)
        return entries[entries[:, -1] >= 3], all_keypoints


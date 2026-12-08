from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import openvino as ov

from .openpose_decoder import OpenPoseDecoder


@dataclass(frozen=True)
class PoseInference:
    poses: np.ndarray
    person_scores: np.ndarray
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class OpenVinoPoseEstimator:
    def __init__(self, model_path: Path, device: str = "GPU", confidence: float = 0.1) -> None:
        self.core = ov.Core()
        available = self.core.available_devices
        self.requested_device = device
        self.device = device if device in available else "CPU"
        self.fallback_reason = "" if self.device == device else f"{device} is not available"
        self.model = self.core.read_model(model_path)
        cache_dir = model_path.parent.parent / ".cache" / "openvino"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._compile_config = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(cache_dir)}
        try:
            self._compile(self.device)
        except Exception as exc:
            if self.device == "CPU":
                raise
            self.fallback_reason = f"{self.device} compilation failed: {exc}"
            self._compile("CPU")

        self.decoder = OpenPoseDecoder(score_threshold=confidence)

    def _compile(self, device: str) -> None:
        self.device = device
        self.compiled = self.core.compile_model(self.model, device, self._compile_config)
        self.input = self.compiled.input(0)
        self.input_height = int(self.input.shape[2])
        self.input_width = int(self.input.shape[3])
        self.heatmap_output = next(output for output in self.compiled.outputs if int(output.shape[1]) == 19)
        self.paf_output = next(output for output in self.compiled.outputs if int(output.shape[1]) == 38)

    def _preprocess(self, image: np.ndarray):
        height, width = image.shape[:2]
        scale = min(self.input_width / width, self.input_height / height)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_width - resized_width) // 2
        pad_y = (self.input_height - resized_height) // 2
        canvas = np.zeros((self.input_height, self.input_width, 3), dtype=np.float32)
        canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
        tensor = np.transpose(canvas, (2, 0, 1))[None]
        return tensor, scale, pad_x, pad_y

    @staticmethod
    def _heatmap_nms(heatmaps: np.ndarray) -> np.ndarray:
        spatial = np.transpose(heatmaps[0], (1, 2, 0))
        pooled = cv2.dilate(spatial, np.ones((3, 3), dtype=np.uint8))
        if pooled.ndim == 2:
            pooled = pooled[:, :, None]
        pooled = np.transpose(pooled, (2, 0, 1))[None]
        return heatmaps * (heatmaps == pooled)

    def infer(self, image: np.ndarray) -> PoseInference:
        preprocess_started = perf_counter()
        tensor, scale, pad_x, pad_y = self._preprocess(image)
        preprocess_ms = (perf_counter() - preprocess_started) * 1000
        started = perf_counter()
        try:
            outputs = self.compiled([tensor])
        except Exception as exc:
            if self.device == "CPU":
                raise
            failed_device = self.device
            self.fallback_reason = f"{failed_device} inference failed: {exc}"
            self._compile("CPU")
            outputs = self.compiled([tensor])
        inference_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        heatmaps = outputs[self.heatmap_output]
        pafs = outputs[self.paf_output]
        poses, scores = self.decoder(heatmaps, self._heatmap_nms(heatmaps), pafs)
        if len(poses):
            output_scale_x = self.input_width / heatmaps.shape[3]
            output_scale_y = self.input_height / heatmaps.shape[2]
            poses[:, :, 0] = (poses[:, :, 0] * output_scale_x - pad_x) / scale
            poses[:, :, 1] = (poses[:, :, 1] * output_scale_y - pad_y) / scale
            poses[:, :, 0] = np.clip(poses[:, :, 0], 0, image.shape[1] - 1)
            poses[:, :, 1] = np.clip(poses[:, :, 1], 0, image.shape[0] - 1)
        postprocess_ms = (perf_counter() - started) * 1000
        return PoseInference(poses, scores, preprocess_ms, inference_ms, postprocess_ms)


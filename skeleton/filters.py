from __future__ import annotations

import math

import numpy as np


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.02, derivative_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self._last_time = None
        self._last_raw = None
        self._last_filtered = None
        self._last_derivative = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._last_time = None
        self._last_raw = None
        self._last_filtered = None
        self._last_derivative = None

    def __call__(self, value: np.ndarray, timestamp_s: float) -> np.ndarray:
        value = np.asarray(value, dtype=np.float32)
        if self._last_time is None or timestamp_s <= self._last_time:
            self._last_time = timestamp_s
            self._last_raw = value.copy()
            self._last_filtered = value.copy()
            self._last_derivative = np.zeros_like(value)
            return value.copy()

        dt = max(timestamp_s - self._last_time, 1e-3)
        derivative = (value - self._last_raw) / dt
        derivative_alpha = self._alpha(self.derivative_cutoff, dt)
        filtered_derivative = derivative_alpha * derivative + (1.0 - derivative_alpha) * self._last_derivative
        cutoff = self.min_cutoff + self.beta * np.abs(filtered_derivative)
        alpha = self._alpha(cutoff, dt)
        filtered = alpha * value + (1.0 - alpha) * self._last_filtered

        self._last_time = timestamp_s
        self._last_raw = value.copy()
        self._last_filtered = filtered.copy()
        self._last_derivative = filtered_derivative.copy()
        return filtered


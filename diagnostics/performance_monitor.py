from __future__ import annotations

from collections import deque
from time import perf_counter


class PerformanceMonitor:
    def __init__(self, window: int = 60) -> None:
        self._frame_times = deque(maxlen=window)
        self._stages = {}
        self._stage_samples = {}
        self._last_frame_id = None
        self._dropped_frames = 0

    def update(self, frame_id: int | None = None, **stage_ms: float) -> None:
        now = perf_counter()
        self._frame_times.append(now)
        if frame_id is not None:
            if self._last_frame_id is not None and frame_id > self._last_frame_id + 1:
                self._dropped_frames += frame_id - self._last_frame_id - 1
            self._last_frame_id = frame_id
        for name, value in stage_ms.items():
            previous = self._stages.get(name, value)
            self._stages[name] = previous * 0.85 + value * 0.15
            self._stage_samples.setdefault(name, deque(maxlen=self._frame_times.maxlen)).append(float(value))

    @property
    def fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / elapsed if elapsed > 0 else 0.0

    def stage(self, name: str) -> float:
        return float(self._stages.get(name, 0.0))

    def percentile(self, name: str, percentile: float = 95.0) -> float:
        values = sorted(self._stage_samples.get(name, ()))
        if not values:
            return 0.0
        index = int(round((len(values) - 1) * percentile / 100.0))
        return values[min(max(index, 0), len(values) - 1)]

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames


from __future__ import annotations

import unittest

from diagnostics import PerformanceMonitor


class PerformanceMonitorTests(unittest.TestCase):
    def test_tracks_skipped_frames_and_percentiles(self) -> None:
        monitor = PerformanceMonitor(window=10)
        monitor.update(frame_id=1, total=10.0)
        monitor.update(frame_id=3, total=30.0)
        monitor.update(frame_id=4, total=20.0)
        self.assertEqual(monitor.dropped_frames, 1)
        self.assertEqual(monitor.percentile("total", 95), 30.0)
        self.assertGreater(monitor.stage("total"), 10.0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import queue
import threading
from datetime import datetime
from pathlib import Path


class JsonlRecorder:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._queue = queue.Queue(maxsize=120)
        self._thread = None
        self._stop = threading.Event()
        self._path = None
        self._dropped_records = 0

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def path(self):
        return self._path

    @property
    def dropped_records(self) -> int:
        return self._dropped_records

    def start(self) -> Path:
        if self.active:
            return self._path
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.output_dir / f"skeleton_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="jsonl-recorder", daemon=True)
        self._thread.start()
        return self._path

    def submit(self, record: dict) -> None:
        if not self.active:
            return
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._dropped_records += 1
            except queue.Empty:
                pass
            self._queue.put_nowait(record)

    def stop(self) -> None:
        if not self.active:
            return
        self._stop.set()
        self._thread.join(timeout=3.0)
        self._thread = None

    def _run(self) -> None:
        with self._path.open("a", encoding="utf-8") as output:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    record = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


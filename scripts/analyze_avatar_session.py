"""Summarize a recorded Hugo intent/action session for camera calibration."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def intent_name(row: dict) -> str:
    intent = row.get("avatar_intent") or {}
    if intent.get("both_raised"):
        return "both_raised"
    if intent.get("right_waving"):
        return "right_waving"
    if intent.get("left_waving"):
        return "left_waving"
    if intent.get("right_raised"):
        return "right_raised"
    if intent.get("left_raised"):
        return "left_raised"
    return "present" if intent.get("present") else "absent"


def segments(rows: list[dict], key: str) -> list[tuple[str, int, int]]:
    result: list[tuple[str, int, int]] = []
    for index, row in enumerate(rows):
        value = intent_name(row) if key == "intent" else str(row.get("avatar_action") or "idle")
        if result and result[-1][0] == value:
            label, start, _ = result[-1]
            result[-1] = (label, start, index)
        else:
            result.append((value, index, index))
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=Path)
    args = parser.parse_args()
    path = args.recording
    if path is None:
        candidates = sorted((ROOT / "recordings").glob("*.jsonl"), key=lambda item: item.stat().st_mtime)
        if not candidates:
            parser.error("No JSONL recording found")
        path = candidates[-1]

    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        parser.error(f"Recording has no frames: {path}")

    deltas = [b["timestamp_ms"] - a["timestamp_ms"] for a, b in zip(rows, rows[1:])]
    normal_deltas = [delta for delta in deltas if 10 <= delta <= 100]
    step_ms = statistics.median(normal_deltas) if normal_deltas else 1000 / 30
    person_frames = sum(bool((row.get("avatar_intent") or {}).get("present")) for row in rows)
    print(f"录制: {path}")
    print(f"帧数: {len(rows)}  约 {len(rows) * step_ms / 1000:.1f} 秒  人物有效帧: {person_frames}")
    print(f"时间戳异常间隔: {len(deltas) - len(normal_deltas)}")

    for key, title in (("intent", "识别意图"), ("action", "Hugo 动作")):
        print(f"\n{title}:")
        for value, start, end in segments(rows, key):
            duration = (end - start + 1) * step_ms / 1000
            if duration < 0.1:
                continue
            print(f"  {start * step_ms / 1000:6.1f}-{(end + 1) * step_ms / 1000:6.1f}s  "
                  f"{value:16s}  帧 {rows[start]['frame_id']}-{rows[end]['frame_id']}")


if __name__ == "__main__":
    main()

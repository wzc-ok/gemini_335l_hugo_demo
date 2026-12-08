"""Probe Orbbec color/depth output without starting the full demo."""

from __future__ import annotations

import argparse
import time

from pyorbbecsdk import (
    Config,
    Context,
    OBFormat,
    OBFrameAggregateOutputMode,
    OBSensorType,
    Pipeline,
)


def find_profile(pipeline: Pipeline, sensor, width: int, height: int, fps: int, fmt):
    profiles = pipeline.get_stream_profile_list(sensor)
    for index in range(len(profiles)):
        profile = profiles[index].as_video_stream_profile()
        if (profile.get_width(), profile.get_height(), profile.get_fps(), profile.get_format()) == (width, height, fps, fmt):
            return profile
    raise RuntimeError(f"Missing {sensor} {width}x{height}@{fps} {fmt}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("color", "depth", "pair", "pair-sync"), required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()

    context = Context()
    devices = context.query_devices()
    if devices.get_count() != 1:
        raise RuntimeError(f"Expected one camera, found {devices.get_count()}")
    device = devices.get_device_by_index(0)
    info = device.get_device_info()
    print(f"{info.get_name()} {info.get_serial_number()} {info.get_connection_type()}", flush=True)
    pipeline = Pipeline(device)
    config = Config()
    if args.mode in ("color", "pair", "pair-sync"):
        config.enable_stream(find_profile(pipeline, OBSensorType.COLOR_SENSOR, args.width, args.height, args.fps, OBFormat.MJPG))
    if args.mode in ("depth", "pair", "pair-sync"):
        config.enable_stream(find_profile(pipeline, OBSensorType.DEPTH_SENSOR, args.width, args.height, args.fps, OBFormat.Y16))
    if args.mode == "pair":
        pipeline.disable_frame_sync()
        config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.ANY_SITUATION)
    elif args.mode == "pair-sync":
        pipeline.enable_frame_sync()
        config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)

    started = False
    color_count = depth_count = both_count = empty_count = 0
    try:
        pipeline.start(config)
        started = True
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            frames = pipeline.wait_for_frames(1000)
            if not frames:
                empty_count += 1
                continue
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            color_count += bool(color)
            depth_count += bool(depth)
            both_count += bool(color and depth)
        print(f"color={color_count} depth={depth_count} both={both_count} empty={empty_count}", flush=True)
        if args.mode == "color" and color_count == 0:
            return 2
        if args.mode == "depth" and depth_count == 0:
            return 2
        if args.mode in ("pair", "pair-sync") and both_count == 0:
            return 2
        return 0
    finally:
        if started:
            try:
                pipeline.stop()
            except Exception as exc:
                print(f"stop warning: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

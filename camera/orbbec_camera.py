from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from pyorbbecsdk import (
    AlignFilter,
    Config,
    Context,
    OBFormat,
    OBFrameAggregateOutputMode,
    OBSensorType,
    OBStreamType,
    Pipeline,
)


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass(frozen=True)
class CapturePacket:
    frame_id: int
    timestamp_ms: int
    color_bgr: np.ndarray
    depth_mm: np.ndarray
    intrinsics: CameraIntrinsics
    connection_type: str
    stream_description: str
    received_at_s: float = 0.0


def _color_frame_to_bgr(frame) -> Optional[np.ndarray]:
    width = frame.get_width()
    height = frame.get_height()
    frame_format = frame.get_format()
    data = np.asanyarray(frame.get_data())

    if frame_format == OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame_format == OBFormat.RGB:
        image = data.reshape(height, width, 3)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if frame_format == OBFormat.BGR:
        return data.reshape(height, width, 3).copy()
    if frame_format == OBFormat.RGBA:
        image = data.reshape(height, width, 4)
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if frame_format == OBFormat.BGRA:
        image = data.reshape(height, width, 4)
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if frame_format == OBFormat.YUYV:
        image = data.reshape(height, width, 2)
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)
    return None


class OrbbecCapture:
    """Continuously captures an aligned RGB-D pair and exposes only the newest frame."""

    def __init__(self, reconnect_delay_s: float = 1.0) -> None:
        self._reconnect_delay_s = reconnect_delay_s
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: Optional[CapturePacket] = None
        self._status = "stopped"
        self._error = ""
        self._pipeline = None
        self._context = None
        self._frame_id = 0

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def error(self) -> str:
        with self._lock:
            return self._error

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="orbbec-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        self._close_pipeline()
        self._set_status("stopped")

    def get_latest(self, after_frame_id: int = -1) -> Optional[CapturePacket]:
        with self._lock:
            if self._latest is None or self._latest.frame_id <= after_frame_id:
                return None
            return self._latest

    def _set_status(self, status: str, error: str = "") -> None:
        with self._lock:
            self._status = status
            self._error = error

    @staticmethod
    def _find_profile(profile_list, width: int, height: int, fps: int, formats) -> Optional[object]:
        for preferred_format in formats:
            for index in range(len(profile_list)):
                profile = profile_list[index].as_video_stream_profile()
                if (
                    profile.get_width() == width
                    and profile.get_height() == height
                    and profile.get_fps() == fps
                    and profile.get_format() == preferred_format
                ):
                    return profile
        return None

    def _profile_candidates(self, connection_type: str):
        if connection_type.upper().startswith("USB3"):
            return [(1280, 800, 30), (1280, 720, 30), (640, 480, 30), (640, 400, 30)]
        return [(640, 480, 30), (640, 400, 30), (424, 240, 30), (640, 480, 15)]

    def _open_pipeline(self):
        self._set_status("connecting")
        self._context = Context()
        devices = self._context.query_devices()
        if devices.get_count() == 0:
            raise RuntimeError("Gemini 335L not found")

        device = devices.get_device_by_index(0)
        info = device.get_device_info()
        connection_type = info.get_connection_type()
        last_error = None

        for width, height, fps in self._profile_candidates(connection_type):
            pipeline = Pipeline(device)
            color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            color_profile = self._find_profile(
                color_profiles,
                width,
                height,
                fps,
                (OBFormat.MJPG, OBFormat.RGB, OBFormat.BGR),
            )
            depth_profile = self._find_profile(depth_profiles, width, height, fps, (OBFormat.Y16,))
            if color_profile is None or depth_profile is None:
                continue

            config = Config()
            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            try:
                pipeline.enable_frame_sync()
                pipeline.start(config)
                description = f"{width}x{height}@{fps} RGB-D"
                return pipeline, AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM), connection_type, description
            except Exception as exc:  # SDK errors vary by transport and firmware.
                last_error = exc
                try:
                    pipeline.stop()
                except Exception:
                    pass

        if last_error:
            raise RuntimeError(f"No RGB-D stream combination could start: {last_error}")
        raise RuntimeError("No matching RGB-D stream profile found")

    def _close_pipeline(self) -> None:
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    def _run(self) -> None:
        last_frame_time = time.monotonic()
        while not self._stop_event.is_set():
            try:
                if self._pipeline is None:
                    self._pipeline, align_filter, connection_type, stream_description = self._open_pipeline()
                    last_frame_time = time.monotonic()

                frames = self._pipeline.wait_for_frames(1000)
                if not frames:
                    if time.monotonic() - last_frame_time >= 3.0:
                        raise RuntimeError("No RGB-D frames received for 3 seconds")
                    continue
                frames = align_filter.process(frames)
                if not frames:
                    if time.monotonic() - last_frame_time >= 3.0:
                        raise RuntimeError("Depth alignment produced no frames for 3 seconds")
                    continue

                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    if time.monotonic() - last_frame_time >= 3.0:
                        missing = "color" if not color_frame else "depth"
                        raise RuntimeError(f"No {missing} frames received for 3 seconds ({connection_type})")
                    continue

                last_frame_time = time.monotonic()

                color_bgr = _color_frame_to_bgr(color_frame)
                if color_bgr is None:
                    raise RuntimeError(f"Unsupported color format: {color_frame.get_format()}")

                depth_mm = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                    depth_frame.get_height(), depth_frame.get_width()
                )
                depth_mm = depth_mm.astype(np.float32) * depth_frame.get_depth_scale()

                profile = color_frame.get_stream_profile().as_video_stream_profile()
                intrinsic = profile.get_intrinsic()
                intrinsics = CameraIntrinsics(
                    fx=float(intrinsic.fx),
                    fy=float(intrinsic.fy),
                    cx=float(intrinsic.cx),
                    cy=float(intrinsic.cy),
                    width=int(intrinsic.width),
                    height=int(intrinsic.height),
                )
                self._frame_id += 1
                packet = CapturePacket(
                    frame_id=self._frame_id,
                    timestamp_ms=int(color_frame.get_timestamp()),
                    color_bgr=color_bgr,
                    depth_mm=depth_mm,
                    intrinsics=intrinsics,
                    connection_type=connection_type,
                    stream_description=stream_description,
                    received_at_s=time.monotonic(),
                )
                with self._lock:
                    self._latest = packet
                    self._status = "streaming"
                    self._error = ""
            except Exception as exc:
                self._set_status("reconnecting", str(exc))
                self._close_pipeline()
                with self._lock:
                    self._latest = None
                last_frame_time = time.monotonic()
                self._stop_event.wait(self._reconnect_delay_s)


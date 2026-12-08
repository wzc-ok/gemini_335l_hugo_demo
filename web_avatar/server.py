"""Local, read-only bridge from the RGB-D pipeline to the live Hugo preview."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from avatar import AvatarIntent
from skeleton import JOINT_NAMES, SkeletonFrame


ROOT = Path(__file__).resolve().parent
POSE_FRAMES = ROOT.parent / "assets" / "avatar" / "hugo" / "animation_poc" / "wave_screen_left" / "frames"


class LiveAvatarServer:
    def __init__(self, port: int = 8765) -> None:
        self._lock = threading.Lock()
        self._state: bytes = b'{"frame_id":-1,"joints":{},"face":null,"avatar_pose":"idle","avatar_action":"idle","avatar_intent":null,"avatar_debug":null,"timing_ms":null,"camera_status":"stopped","camera_error":""}'
        self._camera_status = "stopped"
        self._camera_error = ""
        self._jpeg: bytes | None = None
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="hugo-web", daemon=True)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}/"

    def _handler(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/":
                    payload, mime = (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8"
                elif path in ("/display", "/display/"):
                    payload, mime = (ROOT / "display.html").read_bytes(), "text/html; charset=utf-8"
                elif path == "/app.js":
                    payload, mime = (ROOT / "app.js").read_bytes(), "text/javascript; charset=utf-8"
                elif path == "/face_turn.js":
                    payload, mime = (ROOT / "face_turn.js").read_bytes(), "text/javascript; charset=utf-8"
                elif path == "/display.js":
                    payload, mime = (ROOT / "display.js").read_bytes(), "text/javascript; charset=utf-8"
                elif re.fullmatch(r"/poses/[a-z0-9_]+\.png", path):
                    payload, mime = (POSE_FRAMES / Path(path).name).read_bytes(), "image/png"
                elif path == "/state":
                    with bridge._lock:
                        payload = bridge._state
                    mime = "application/json; charset=utf-8"
                elif path == "/frame.jpg":
                    with bridge._lock:
                        payload = bridge._jpeg
                    if payload is None:
                        self.send_error(404, "No camera frame yet")
                        return
                    mime = "image/jpeg"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format, *args):
                return

        return Handler

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)

    def publish_camera_status(self, status: str, error: str = "") -> None:
        with self._lock:
            self._camera_status = status
            self._camera_error = error
            state = json.loads(self._state)
            state["camera_status"] = status
            state["camera_error"] = error
            if status != "streaming":
                state.update(frame_id=-1, joints={}, face=None, avatar_pose="idle", avatar_action="idle",
                             avatar_intent=None, avatar_debug=None, timing_ms=None)
                self._jpeg = None
            self._state = json.dumps(state, separators=(",", ":")).encode()

    def publish(
        self,
        frame_id: int,
        image_bgr: np.ndarray,
        skeleton: SkeletonFrame | None,
        face: dict | None,
        avatar_pose: str | None = None,
        avatar_action: str | None = None,
        avatar_intent: AvatarIntent | None = None,
        avatar_debug: dict | None = None,
        received_at_s: float | None = None,
    ) -> None:
        height, width = image_bgr.shape[:2]
        joints = {}
        if skeleton is not None:
            for index, name in enumerate(JOINT_NAMES):
                x, y, confidence = skeleton.joints_2d[index]
                if confidence > 0 and np.isfinite((x, y)).all():
                    joints[name] = [round(float(x / width), 4), round(float(y / height), 4), round(float(confidence), 3)]
        jpeg = None
        preview = cv2.resize(image_bgr, (640, 400), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            jpeg = encoded.tobytes()
        timing_ms = None if received_at_s is None else {
            "capture_to_publish": round(max(0.0, time.monotonic() - received_at_s) * 1000, 1),
        }
        with self._lock:
            self._state = json.dumps({
                "frame_id": frame_id,
                "joints": joints,
                "face": face,
                "avatar_pose": avatar_pose or "idle",
                "avatar_action": avatar_action or "idle",
                "avatar_intent": asdict(avatar_intent) if avatar_intent is not None else None,
                "avatar_debug": avatar_debug,
                "timing_ms": timing_ms,
                "camera_status": self._camera_status,
                "camera_error": self._camera_error,
            }, separators=(",", ":")).encode()
            if jpeg is not None:
                self._jpeg = jpeg

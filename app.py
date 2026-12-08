from __future__ import annotations

import argparse
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np

from avatar import AvatarIntent, AvatarIntentDetector
from camera import OrbbecCapture
from diagnostics import PerformanceMonitor
from hand import HandFrame, HandWorker, WaveDetector
from output import JsonlRecorder
from pose import OpenVinoPoseEstimator, PrimaryPersonSelector
from skeleton import JOINT_NAMES, DepthSkeletonFusion, SkeletonFrame
from ui import DemoRenderer
from web_avatar import LiveAvatarServer


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "human-pose-estimation-0001.xml"
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
FACE_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
AVATAR_RIG_PATH = PROJECT_ROOT / "assets" / "avatar" / "hugo" / "rig.json"
AVATAR_ANIMATION_PATH = PROJECT_ROOT / "assets" / "avatar" / "hugo" / "animation_poc" / "wave_screen_left" / "manifest.json"


def build_record(
    packet,
    skeleton: SkeletonFrame | None,
    hands: HandFrame | None = None,
    *,
    person_id: int | None = None,
    hand_source_frame_id: int | None = None,
    avatar_intent: AvatarIntent | None = None,
    avatar_action: str | None = None,
    avatar_pose: str | None = None,
) -> dict:
    joints = {}
    for joint_id, name in enumerate(JOINT_NAMES):
        if skeleton is None or skeleton.joints_2d[joint_id, 2] <= 0:
            joints[name] = {"valid": False, "depth_source": "missing"}
            continue
        u, v, confidence = skeleton.joints_2d[joint_id]
        xyz = skeleton.joints_3d[joint_id, :3]
        has_xyz = bool(np.isfinite(xyz).all())
        joints[name] = {
            "u": round(float(u), 2),
            "v": round(float(v), 2),
            "x_mm": round(float(xyz[0]), 2) if has_xyz else None,
            "y_mm": round(float(xyz[1]), 2) if has_xyz else None,
            "z_mm": round(float(xyz[2]), 2) if has_xyz else None,
            "confidence": round(float(confidence), 4),
            "valid": has_xyz,
            "depth_current": bool(skeleton.valid_depth[joint_id]),
            "depth_source": (
                "measured" if skeleton.valid_depth[joint_id]
                else "held" if has_xyz else "missing"
            ),
            "constrained": bool(
                skeleton.constrained is not None and skeleton.constrained[joint_id]
            ),
        }
    hand_records = {}
    hand_age_frames = (
        max(0, packet.frame_id - hand_source_frame_id)
        if hand_source_frame_id is not None else None
    )
    for side in ("left", "right"):
        hand = hands.get(side) if hands is not None else None
        hand_records[side] = {
            "valid": hand is not None,
            "current": bool(hand.current and hand_age_frames == 0) if hand is not None else False,
            "detected_at_source": bool(hand.current) if hand is not None else False,
            "source_frame_id": hand_source_frame_id if hand is not None else None,
            "age_frames": hand_age_frames if hand is not None else None,
            "handedness_label": hand.handedness_label if hand is not None else "",
            "handedness_score": round(float(hand.handedness_score), 4) if hand is not None else 0.0,
            "landmarks": [
                {
                    "u": round(float(point[0]), 2),
                    "v": round(float(point[1]), 2),
                    "z_relative": round(float(point[2]), 6),
                }
                for point in hand.landmarks
            ] if hand is not None else [],
        }

    return {
        "timestamp_ms": packet.timestamp_ms,
        "frame_id": packet.frame_id,
        "person_id": person_id,
        "connection": packet.connection_type,
        "stream": packet.stream_description,
        "joints": joints,
        "hands": hand_records,
        "avatar_intent": None if avatar_intent is None else {
            "present": avatar_intent.present,
            "right_raised": avatar_intent.right_raised,
            "right_waving": avatar_intent.right_waving,
            "left_raised": avatar_intent.left_raised,
            "left_waving": avatar_intent.left_waving,
            "both_raised": avatar_intent.both_raised,
            "right_presenting": avatar_intent.right_presenting,
            "left_presenting": avatar_intent.left_presenting,
            "right_thumbs_up": avatar_intent.right_thumbs_up,
            "left_thumbs_up": avatar_intent.left_thumbs_up,
            "right_ok": avatar_intent.right_ok,
            "left_ok": avatar_intent.left_ok,
            "right_peace": avatar_intent.right_peace,
            "left_peace": avatar_intent.left_peace,
        },
        "avatar_action": avatar_action,
        "avatar_pose": avatar_pose,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini 335L real-time 3D skeleton demo")
    parser.add_argument("--device", default="GPU", choices=("GPU", "NPU", "CPU"), help="OpenVINO device")
    parser.add_argument("--record", action="store_true", help="Start JSONL recording immediately")
    parser.add_argument("--headless", action="store_true", help="Run without an OpenCV window")
    parser.add_argument("--fullscreen", action="store_true", help="Start the display in fullscreen mode")
    parser.add_argument("--no-hands", action="store_true", help="Disable hand landmark inference")
    parser.add_argument(
        "--face-tracking", dest="face_tracking", action="store_true", default=True,
        help="Track face orientation in the live Hugo browser (enabled by default)",
    )
    parser.add_argument(
        "--no-face-tracking", dest="face_tracking", action="store_false",
        help="Disable face orientation and Hugo's subtle head turn",
    )
    parser.add_argument("--no-avatar", action="store_true", help="Use the 3D skeleton preview instead of Hugo")
    parser.add_argument("--live-avatar-web", action="store_true", help="Show intent-driven Hugo artwork in a local browser")
    parser.add_argument("--avatar", type=Path, default=AVATAR_RIG_PATH, help="Path to a Hugo rig.json (with --avatar-rig)")
    parser.add_argument("--avatar-rig", action="store_true", help="Use the earlier rigid-layer Hugo prototype")
    parser.add_argument(
        "--avatar-animation", type=Path, nargs="?", const=AVATAR_ANIMATION_PATH,
        help="Use the earlier one-shot full-body wave prototype",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many processed frames")
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=0,
        help="Fail if no new camera frame arrives for this many seconds (0 disables timeout)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    show_cv = not args.headless and not args.live_avatar_web
    estimator = OpenVinoPoseEstimator(MODEL_PATH, device=args.device)
    if estimator.fallback_reason:
        print(f"OpenVINO fallback: {estimator.fallback_reason}; using {estimator.device}", flush=True)
        estimator.fallback_reason = ""
    selector = PrimaryPersonSelector()
    fusion = DepthSkeletonFusion()
    hand_worker = None
    if not args.no_hands:
        hand_worker = HandWorker(HAND_MODEL_PATH)
        hand_worker.start()
    use_intent = not args.no_avatar and (
        args.live_avatar_web or (not args.avatar_rig and args.avatar_animation is None)
    )
    renderer = DemoRenderer(
        None if args.no_avatar else args.avatar,
        animation_config=None if args.no_avatar or use_intent else args.avatar_animation,
        intent_animation_config=AVATAR_ANIMATION_PATH if use_intent else None,
    )
    wave_detector = WaveDetector() if renderer.animation is not None else None
    intent_detector = AvatarIntentDetector() if renderer.intent_animation is not None else None
    if renderer.avatar_error:
        print(f"Avatar fallback: {renderer.avatar_error}; using 3D skeleton preview", flush=True)
    monitor = PerformanceMonitor()
    recorder = JsonlRecorder(PROJECT_ROOT / "recordings")
    capture = OrbbecCapture()
    live_server = LiveAvatarServer() if args.live_avatar_web else None
    face_worker = None
    if args.live_avatar_web and args.face_tracking:
        from web_avatar.face import FaceWorker
        face_worker = FaceWorker(FACE_MODEL_PATH)
    if face_worker is not None:
        face_worker.start()
    if live_server is not None:
        live_server.start()
        print(f"Live Hugo: {live_server.url}", flush=True)
        if not args.headless:
            webbrowser.open(live_server.url)
    if args.record:
        recorder.start()
    capture.start()

    window_name = "Gemini 335L 3D Skeleton"
    if show_cv:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        if args.fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    last_frame_id = -1
    processed_frames = 0
    hand_frame = HandFrame()
    last_skeleton = None
    skeleton_hold_age = 0
    skeleton_hold_frames = 5
    hand_infer_interval = 2
    max_hand_age_frames = 6
    last_hand_infer_frame = -hand_infer_interval
    last_hand_result_frame = -1
    last_selector_generation = selector.generation
    last_frame_time = time.monotonic()
    previous_capture_status = ""
    previous_hand_status = "disabled" if hand_worker is None else ""
    diagnostic_mode = False
    fullscreen = args.fullscreen

    try:
        while args.max_frames <= 0 or processed_frames < args.max_frames:
            if hand_worker is not None and hand_worker.status != previous_hand_status:
                previous_hand_status = hand_worker.status
                detail = f": {hand_worker.error}" if hand_worker.error else ""
                print(f"Hand worker status: {previous_hand_status}{detail}", flush=True)
            if capture.status != previous_capture_status:
                was_streaming = previous_capture_status == "streaming"
                previous_capture_status = capture.status
                detail = f": {capture.error}" if capture.error else ""
                print(f"Camera status: {previous_capture_status}{detail}", flush=True)
                if live_server is not None:
                    live_server.publish_camera_status(capture.status, capture.error)
                if was_streaming and capture.status != "streaming":
                    selector.reset()
                    fusion.reset()
                    last_skeleton = None
                    skeleton_hold_age = 0
                    hand_frame = HandFrame()
                    last_hand_result_frame = -1
                    if wave_detector is not None:
                        wave_detector.reset()
                    if intent_detector is not None:
                        intent_detector.reset()
                        renderer.reset_avatar_intent()
                    if hand_worker is not None:
                        hand_worker.clear()
            packet = capture.get_latest(last_frame_id)
            if packet is None:
                if args.wait_timeout > 0 and time.monotonic() - last_frame_time >= args.wait_timeout:
                    print(f"No camera frame received for {args.wait_timeout:.1f} seconds: {capture.error}")
                    return 2
                if show_cv:
                    no_frame_seconds = time.monotonic() - last_frame_time
                    if capture.status != "streaming" or no_frame_seconds >= 0.5:
                        display_status = (
                            capture.status
                            if capture.status != "streaming"
                            else "waiting_for_frame"
                        )
                        status_canvas = renderer.render_status(
                            display_status,
                            capture.error if diagnostic_mode else "",
                        )
                        cv2.imshow(window_name, status_canvas)
                    key = cv2.waitKey(10) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if key in (ord("d"), ord("D")):
                        diagnostic_mode = not diagnostic_mode
                    if key in (ord("f"), ord("F")):
                        fullscreen = not fullscreen
                        mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)
                else:
                    time.sleep(0.01)
                continue

            last_frame_id = packet.frame_id
            last_frame_time = time.monotonic()
            frame_started = time.perf_counter()
            inference = estimator.infer(packet.color_bgr)
            if estimator.fallback_reason:
                print(f"OpenVINO fallback: {estimator.fallback_reason}; using {estimator.device}", flush=True)
                estimator.fallback_reason = ""
            pose = selector.select(inference.poses, packet.color_bgr.shape, packet.depth_mm)
            if selector.generation != last_selector_generation:
                fusion.reset()
                last_skeleton = None
                skeleton_hold_age = 0
                hand_frame = HandFrame()
                last_hand_result_frame = -1
                if wave_detector is not None:
                    wave_detector.reset()
                if intent_detector is not None:
                    intent_detector.reset()
                    renderer.reset_avatar_intent()
                if hand_worker is not None:
                    hand_worker.clear()
                last_selector_generation = selector.generation
            skeleton = None
            fusion_started = time.perf_counter()
            if pose is not None:
                skeleton = fusion.fuse(pose, packet.depth_mm, packet.intrinsics, time.perf_counter())
            fusion_ms = (time.perf_counter() - fusion_started) * 1000

            if skeleton is not None:
                last_skeleton = skeleton
                skeleton_hold_age = 0
                display_skeleton = skeleton
            elif selector.locked and last_skeleton is not None and skeleton_hold_age < skeleton_hold_frames:
                skeleton_hold_age += 1
                display_skeleton = last_skeleton
            else:
                last_skeleton = None
                skeleton_hold_age = 0
                display_skeleton = None

            hand_ms = 0.0
            hand_age_frames = -1
            if hand_worker is not None and skeleton is not None:
                if processed_frames - last_hand_infer_frame >= hand_infer_interval:
                    other_poses = np.asarray(
                        [candidate for candidate in inference.poses
                         if not np.array_equal(candidate, pose)],
                        dtype=np.float32,
                    )
                    hand_worker.submit(
                        packet.frame_id,
                        selector.generation,
                        packet.color_bgr,
                        skeleton.joints_2d,
                        other_poses,
                        time.perf_counter(),
                    )
                    last_hand_infer_frame = processed_frames

                hand_result = hand_worker.get_latest(selector.generation)
                if hand_result is not None and hand_result.frame_id >= last_hand_result_frame:
                    fresh_hand_result = hand_result.frame_id > last_hand_result_frame
                    hand_frame = hand_result.frame
                    hand_ms = hand_result.inference_ms
                    last_hand_result_frame = hand_result.frame_id
                    if fresh_hand_result and wave_detector is not None and wave_detector.update(
                        hand_result.frame,
                        skeleton,
                        hand_result.completed_at_s,
                    ):
                        print("Hugo wave detected: viewer-left hand", flush=True)
                        renderer.trigger_wave_preview()
                if last_hand_result_frame >= 0:
                    hand_age_frames = max(0, packet.frame_id - last_hand_result_frame)
                    if hand_age_frames > max_hand_age_frames:
                        hand_frame = HandFrame()
            elif not selector.locked:
                hand_frame = HandFrame()
                last_hand_infer_frame = processed_frames
            elif last_hand_result_frame >= 0:
                hand_age_frames = max(0, packet.frame_id - last_hand_result_frame)
                if hand_age_frames > max_hand_age_frames:
                    hand_frame = HandFrame()

            if skeleton is None:
                hand_frame = HandFrame()

            intent = None
            if intent_detector is not None:
                intent_now = time.monotonic()
                intent = intent_detector.update(
                    skeleton, intent_now, hand_frame,
                    last_hand_result_frame if last_hand_result_frame >= 0 else None,
                )
                renderer.update_avatar_intent(intent, intent_now)

            if live_server is not None:
                face_pose = None
                if face_worker is not None:
                    if processed_frames % 2 == 0:
                        face_worker.submit(packet.frame_id, packet.color_bgr)
                    face_frame_id, face_pose = face_worker.latest()
                    if packet.frame_id - face_frame_id > 8:
                        face_pose = None
                preview = DemoRenderer.tracking_overlay(packet.color_bgr, display_skeleton, hand_frame)
                live_server.publish(
                    packet.frame_id, preview, display_skeleton, face_pose,
                    avatar_pose=renderer.avatar_pose(),
                    avatar_action=renderer.avatar_action(),
                    avatar_intent=intent,
                    avatar_debug=intent_detector.diagnostics if intent_detector is not None else None,
                    received_at_s=packet.received_at_s,
                )

            distance_m = None
            if display_skeleton is not None:
                preferred_ids = (1, 8, 11)
                depths = [
                    display_skeleton.joints_3d[joint_id, 2]
                    for joint_id in preferred_ids
                    if np.isfinite(display_skeleton.joints_3d[joint_id, 2])
                ]
                if depths:
                    distance_m = float(np.median(depths)) / 1000.0

            if recorder.active:
                recorder.submit(build_record(
                    packet,
                    skeleton,
                    hand_frame,
                    person_id=selector.generation if selector.locked else None,
                    hand_source_frame_id=last_hand_result_frame if last_hand_result_frame >= 0 else None,
                    avatar_intent=intent,
                    avatar_action=renderer.avatar_action(),
                    avatar_pose=renderer.avatar_pose(),
                ))

            render_ms = 0.0
            if show_cv:
                render_started = time.perf_counter()
                canvas = renderer.render(
                    packet.color_bgr,
                    packet.depth_mm,
                    display_skeleton,
                    hand_frame,
                    fps=monitor.fps,
                    preprocess_ms=inference.preprocess_ms,
                    inference_ms=monitor.stage("inference"),
                    postprocess_ms=monitor.stage("postprocess"),
                    hand_ms=monitor.stage("hand"),
                    fusion_ms=monitor.stage("fusion"),
                    render_ms=monitor.stage("render"),
                    total_ms=monitor.stage("total"),
                    total_p95_ms=monitor.percentile("total"),
                    dropped_frames=monitor.dropped_frames,
                    device=estimator.device,
                    connection=packet.connection_type,
                    stream=packet.stream_description,
                    recording=recorder.active,
                    status=capture.status,
                    person_locked=selector.locked,
                    person_distance_m=distance_m,
                    hand_status=hand_worker.status if hand_worker is not None else "disabled",
                    hand_age_frames=hand_age_frames,
                    diagnostic=diagnostic_mode,
                )
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                render_ms = (time.perf_counter() - render_started) * 1000
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("r"), ord("R")):
                    recorder.stop() if recorder.active else recorder.start()
                if key in (ord("w"), ord("W")):
                    renderer.trigger_wave_preview()
                if key in (ord("d"), ord("D")):
                    diagnostic_mode = not diagnostic_mode
                if key in (ord("f"), ord("F")):
                    fullscreen = not fullscreen
                    mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)

            total_ms = (time.perf_counter() - frame_started) * 1000
            monitor.update(
                frame_id=packet.frame_id,
                preprocess=inference.preprocess_ms,
                inference=inference.inference_ms,
                postprocess=inference.postprocess_ms,
                hand=hand_ms,
                fusion=fusion_ms,
                render=render_ms,
                total=total_ms,
            )
            processed_frames += 1

        print(
            f"Processed {processed_frames} frames; FPS={monitor.fps:.2f}; "
            f"preprocess={monitor.stage('preprocess'):.2f} ms; "
            f"inference={monitor.stage('inference'):.2f} ms; "
            f"decode={monitor.stage('postprocess'):.2f} ms; "
            f"hands={monitor.stage('hand'):.2f} ms; "
            f"fusion={monitor.stage('fusion'):.2f} ms; "
            f"render={monitor.stage('render'):.2f} ms; "
            f"total_p95={monitor.percentile('total'):.2f} ms; "
            f"skipped={monitor.dropped_frames}; "
            f"record_dropped={recorder.dropped_records}"
        )
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        recorder.stop()
        capture.stop()
        if hand_worker is not None:
            hand_worker.stop()
        if face_worker is not None:
            face_worker.stop()
        if live_server is not None:
            live_server.stop()
        if show_cv:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())


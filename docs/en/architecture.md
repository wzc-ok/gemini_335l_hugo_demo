# Architecture and data flow

**English** | [简体中文](../zh-CN/architecture.md) · [Project home](../../README.md)

## Processing pipeline

```mermaid
flowchart TD
    Camera[Gemini 335L synchronized RGB-D] --> Capture[Capture thread and depth-to-color alignment]
    Capture --> Body[OpenVINO body pose estimation]
    Body --> Select[Primary person selection]
    Select --> Fusion[Depth sampling and temporal filtering]
    Capture --> Hands[MediaPipe hand worker]
    Select --> Hands
    Fusion --> Intent[Body and hand gesture intent]
    Hands --> Intent
    Intent --> Animation[Hugo pose animation]
    Capture --> Face[MediaPipe face worker in browser mode]
    Fusion --> Display[Desktop or local browser view]
    Animation --> Display
    Face --> Display
    Intent --> Recording[Optional JSONL recording]
    Fusion --> Recording
    Hands --> Recording
```

The capture thread exposes the newest aligned frame pair. Body inference and primary-person selection run in the application loop. Hand inference runs in a background worker with a one-item input queue; browser face orientation uses a separate worker. The display combines the resulting body and hand overlay with the character animation.

## Tracking and coordinates

| Output | Meaning |
| --- | --- |
| Body `u`, `v` | Color-image pixel coordinates |
| Body `x_mm`, `y_mm`, `z_mm` | Position estimated from aligned depth and camera intrinsics, in millimeters |
| Hand `u`, `v` | Color-image pixel coordinates |
| Hand `z_relative` | MediaPipe relative landmark depth; not camera-measured millimeters |
| `person_id` | Local tracking generation; not an identified person |
| Hand `source_frame_id`, `age_frames` | Source frame and age of an asynchronous hand result |

For the body, X increases rightward in the camera image, Y increases downward, and Z is depth along the camera's optical axis. Projection uses `X = (u - cx) × Z / fx` and `Y = (v - cy) × Z / fy`.

Body depth is sampled from a local neighborhood, filtered over time, and may be held briefly when a new depth sample is unavailable. JSONL distinguishes measured, held, and missing depth, and marks bone-length corrections separately. These are real-time pose estimates rather than calibrated motion-capture measurements.

Hand-shape recognition uses image-space geometry; the peace-sign detector can also use MediaPipe's predicted world landmarks for finger-bend evidence. Those predicted coordinates are not fused with the camera's depth image.

## Character animation

The standard renderer maps recognized intent to complete authored character poses. An animation state machine handles raising, holding, waving, side presentation, hand shapes, celebration, and returning to idle. It does not directly rotate every character joint to match a person's joint angles.

Runtime artwork is stored at `assets/avatar/hugo/animation_poc/wave_screen_left/`. The JSON manifest references body poses; the browser additionally uses blink variants and face-turn overlays from `frames/`. The optional layered renderer reads `assets/avatar/hugo/rig.json` and the referenced files in `layers/`.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `app.py` | Command-line entry point and processing loop |
| `camera/` | RGB-D capture and alignment |
| `pose/` | OpenVINO inference, pose decoding, and primary-person selection |
| `skeleton/` | Depth fusion and temporal filters |
| `hand/` | Hand inference, association, tracking, and worker |
| `avatar/` | Gesture recognition and character rendering |
| `ui/` | OpenCV views and tracking overlays |
| `web_avatar/` | Local HTTP server, browser views, and face orientation |
| `output/` | JSONL recorder implementation |
| `diagnostics/` | Processing-time and frame-count statistics |
| `models/` | Bundled model files and source information |
| `assets/` | Runtime character artwork |
| `scripts/` | Environment, camera, and recording tools |
| `tests/` | Synthetic-input and CPU model tests |
| `recordings/` | Local JSONL output, excluded from Git |

## Local browser endpoints

| Endpoint | Content |
| --- | --- |
| `/` | Control page |
| `/display` | Text-free display page |
| `/state` | Latest body and character state as JSON |
| `/frame.jpg` | Latest camera preview with tracking overlay |
| `/poses/<name>.png` | A runtime character frame |

The browser polls the state and image endpoints independently. The Python process performs camera acquisition and inference; the browser displays the results. During normal operation the supplied application processes camera input locally. Optional recording stores coordinates and state, not camera images.

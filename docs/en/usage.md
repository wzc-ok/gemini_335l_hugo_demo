# Usage, gestures, and recording

**English** | [简体中文](../zh-CN/usage.md) · [Project home](../../README.md)

Run all commands from the project directory after completing [installation](installation.md).

## Display modes

Desktop:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU
```

Desktop fullscreen:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --fullscreen
```

Local browser:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --live-avatar-web
```

Open `http://127.0.0.1:8765/display` for the text-free two-panel display, or `http://127.0.0.1:8765/` for status and animation controls. Use the browser's own fullscreen mode for the display page. The server listens on the local computer only.

If PowerShell allows scripts, `run_demo.ps1` forwards arguments to the virtual-environment Python:

```powershell
.\run_demo.ps1 --device CPU --live-avatar-web
```

## Gestures

Frame your upper body with both shoulders and hands visible. Sides refer to the tracked person's own left and right.

| Movement | Hugo response |
| --- | --- |
| Enter the interaction area and pause | Greeting |
| Raise either arm and hold | Matching arm rises and stays raised |
| Move the raised wrist from side to side | Repeating wave |
| Extend one arm outward near shoulder height and hold | Side presentation pose |
| Give a thumbs-up | Matching thumbs-up pose |
| Touch thumb and index fingertips, with the other three fingers extended | OK pose |
| Extend and separate index and middle fingers, curling ring and little fingers | Peace-sign pose |
| Raise both arms without two confirmed hand shapes | Celebration |
| Lower your arms or leave the interaction area | Return toward idle |

Try hand shapes around chest height. Confirming a shape requires several fresh hand detections and a brief hold. The application supports both hands showing the same shape, and mixed pairs of thumbs-up, OK, and peace signs.

Browser mode also uses face orientation for subtle left/right head turns. Disable it with `--no-face-tracking`. Automatic blinking is a character animation, not a measurement of the person's blink.

## Controls and options

Desktop keys: `W` previews animation, `D` toggles diagnostics, `F` toggles fullscreen, `R` toggles recording, and `Q` or `Esc` exits. Stop browser or headless mode with `Ctrl+C` in the terminal. Closing a browser tab does not stop the Python application.

The browser control page includes manual animation buttons. Common labels are `预览动作` (preview animation), `点赞` (thumbs-up), `剪刀手` (peace sign), `左手` (left hand), and `右手` (right hand).

| Option | Purpose |
| --- | --- |
| `--device CPU`, `GPU`, or `NPU` | Select body inference device; default is `GPU` |
| `--live-avatar-web` | Serve the browser display instead of the desktop window |
| `--fullscreen` | Start the desktop window in fullscreen |
| `--headless` | Run without the desktop window; also suppress automatic browser opening |
| `--no-hands` | Disable hand landmarks and hand-shape recognition |
| `--no-face-tracking` | Disable browser face orientation |
| `--no-avatar` | Use the desktop 3D body-joint view |
| `--record` | Begin JSONL recording at startup |
| `--max-frames N` | Stop after processing N frames; zero means unlimited |
| `--wait-timeout SECONDS` | Exit if camera frames stop arriving for this duration; zero disables the timeout |

The optional `--avatar-rig` and `--avatar-animation` modes remain available for layered and one-shot character rendering. The standard launch uses the interruptible gesture-driven animation. Use `app.py --help` for the complete argument list.

## Recording

Recording is off by default. To enable it:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --record
```

JSONL files are written to `recordings/`. Each line contains a frame ID and timestamp, the selected-person generation, body joints, hand landmarks, and the available character intent/action/pose. It does not save RGB video or depth images. Coordinate fields are described in [Architecture](architecture.md).

Summarize the latest recording:

```powershell
.\.venv\Scripts\python.exe scripts\analyze_avatar_session.py
```

The analyzer also accepts an explicit JSONL path as its positional argument. Its output labels are in Chinese. Recording files are excluded from Git by default.

## Bounded headless run

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --headless --no-hands --max-frames 100 --wait-timeout 20
```

This still requires the camera. The terminal summary reports processed FPS, stage timings, skipped capture frames, and dropped recording entries. Timing results depend on the selected hardware and scene.

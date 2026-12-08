# Gemini 335L × Hugo

**RGB-D body tracking, hand gestures, and an interactive character demo.**

**English** | [简体中文](README.zh-CN.md)

Use an Orbbec Gemini 335L depth camera to turn body movements and hand gestures into Hugo's animated responses. The Python application combines OpenVINO body pose estimation, aligned depth data, and MediaPipe hand tracking, with a desktop view and a local browser display.

<table>
  <tr>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/idle.png" width="160" alt="Hugo standing at rest"><br>Idle</td>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/wave_out.png" width="160" alt="Hugo raising a paw to wave"><br>Wave</td>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/thumbs_up_right.png" width="160" alt="Hugo giving a thumbs-up"><br>Thumbs-up</td>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/celebrate_hold.png" width="160" alt="Hugo celebrating with both paws raised"><br>Celebrate</td>
  </tr>
</table>

*Character poses included with the demo.*

## Features

- **Body tracking:** 18 body keypoints, with millimeter-scale 3D position estimates from aligned depth and camera intrinsics.
- **Hand tracking:** 21 landmarks per hand, associated with the selected person's wrists.
- **Gesture interaction:** raise either arm, wave, point an extended arm sideways, give a thumbs-up, make an OK sign, or show a peace sign. Supported hand shapes also have two-hand combinations.
- **Character animation:** authored poses respond to recognized actions, including a greeting and a two-arm celebration. Browser mode also supports subtle head turns and blinking.
- **Two display options:** an OpenCV desktop window and a local browser view with a text-free display page.
- **Optional recording:** save body, hand, and animation state as JSONL for analysis.

Hugo uses gesture-triggered pose animation. Body 3D estimates and hand image coordinates are separate outputs; see [Architecture](docs/en/architecture.md) for their coordinate systems.

## Requirements

| Component | Setup |
| --- | --- |
| Camera | Orbbec Gemini 335L with a suitable USB data cable |
| Operating system | Windows 11, 64-bit |
| Python | Python 3.12, 64-bit |
| Body inference | CPU, or a supported Intel GPU/NPU with the appropriate drivers |
| Browser | A recent desktop browser for the web display |

The documented reference machine uses an Intel Core Ultra 5 125H, Intel Arc integrated graphics, and 24 GB RAM. Other operating systems are not part of the documented setup. OpenVINO's [GPU backend targets supported Intel GPUs](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html).

## Quick start

Download the repository using **Code → Download ZIP** and extract it, or clone it:

```powershell
git clone https://github.com/wzc-ok/gemini_335l_hugo_demo.git
cd gemini_335l_hugo_demo
```

Open PowerShell in the project directory. With Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

The required models and character frames are included. No separate artwork build step is needed.

Connect the camera, close other applications using it, and start the desktop demo on CPU:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU
```

For a supported Intel GPU, select `--device GPU`. If no device option is supplied, the application's default is `GPU`.

### Browser display

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --live-avatar-web
```

The application opens the local control page. Use these addresses on the same computer:

| Address | View |
| --- | --- |
| `http://127.0.0.1:8765/display` | Text-free display: camera and skeleton on the left, Hugo on the right |
| `http://127.0.0.1:8765/` | Control page with recognition status and manual animation buttons |

The control page's labels are currently in Chinese; the display page has no interface text. The browser page is served by the running Python application and is not a standalone GitHub Pages app.

## Try the interaction

Stand where the camera can see your shoulders and both hands. Raise one hand, hold it briefly, then move it from side to side. Try a thumbs-up, OK sign, or peace sign around chest height. Raise both arms to trigger the celebration.

Keep your hands visible and make deliberate movements. Gesture sides refer to the tracked person's left and right. See the [usage guide](docs/en/usage.md) for the full gesture list, two-hand combinations, recording, and command-line options.

### Desktop keys

| Key | Action |
| --- | --- |
| `W` | Preview the character animation |
| `D` | Toggle diagnostic view |
| `F` | Toggle fullscreen |
| `R` | Start or stop JSONL recording |
| `Q` / `Esc` | Exit |

Use `Ctrl+C` in PowerShell to stop browser or headless mode.

## Documentation

- [Installation and camera setup](docs/en/installation.md)
- [Usage, gestures, and recording](docs/en/usage.md)
- [Architecture and data flow](docs/en/architecture.md)
- [Model sources and checksums](models/README.md)
- [Third-party notices and reuse](THIRD_PARTY_NOTICES.md)

## Tests

Run the existing test suite from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite uses synthetic inputs and includes CPU body-model inference; it does not require a connected camera. Camera interaction is checked separately with the actual device.

## Credits and reuse

Built with [Orbbec SDK](https://github.com/orbbec/OrbbecSDK_v2), [OpenVINO](https://github.com/openvinotoolkit/openvino), [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [OpenCV](https://github.com/opencv/opencv), and [NumPy](https://github.com/numpy/numpy).

Third-party components retain their own licenses. Project-specific code and Hugo artwork do not currently have a declared reuse license; contact the repository owner for permission. See [Third-party notices](THIRD_PARTY_NOTICES.md) for component-specific information.

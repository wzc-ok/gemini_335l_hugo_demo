# Installation and camera setup

**English** | [简体中文](../zh-CN/installation.md) · [Project home](../../README.md)

## Prepare Windows and Python

Use Windows 11 64-bit and [Python 3.12 64-bit](https://www.python.org/downloads/windows/). Install the Windows Python launcher if using the `py` commands below. Open PowerShell in the extracted or cloned project directory.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

Calling the virtual environment's executable directly avoids the need to activate a PowerShell script. If `py` is unavailable, use the full path to your Python 3.12 executable for the virtual-environment creation command.

`requirements.txt` lists the direct runtime dependencies. `requirements.lock.txt` pins the full dependency set used by this setup. Package installation requires internet access.

## Models and artwork

The repository includes:

- `models/human-pose-estimation-0001.xml` and `.bin` for body pose inference.
- `models/hand_landmarker.task` for hand landmarks.
- `models/face_landmarker.task` for browser head orientation.
- Character frames, the animation manifest, and the layered character configuration under `assets/avatar/hugo/`.

Keep the directory structure intact. See [Model sources](../../models/README.md) for provenance and SHA-256 checksums. Runtime inference uses these local files.

## Connect the camera

Connect one Gemini 335L with a USB data cable. Prefer a direct USB 3 connection for the reference setup. Close Orbbec Viewer and any other application using the camera before starting the demo.

The capture module selects a supported synchronized color/depth profile and aligns depth to the color image. Stream resolution depends on the camera's reported connection and available profiles.

To check synchronized RGB-D output without starting the character application:

```powershell
.\.venv\Scripts\python.exe scripts\diagnose_orbbec_stream.py --mode pair-sync --width 640 --height 480 --fps 30 --seconds 5
```

A positive `both` count indicates that paired color/depth frames were received. The diagnostic tool expects exactly one connected camera and prints its device name, serial number, connection type, and frame counts.

## Select an inference device

Start with CPU:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU
```

For a supported Intel GPU with its drivers installed:

```powershell
.\.venv\Scripts\python.exe app.py --device GPU
```

`--device NPU` is also available for supported OpenVINO NPU hardware. The device selection controls **body pose inference**; the MediaPipe workers are configured separately by the application. See OpenVINO's [system requirements](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html).

The optional environment diagnostic prints dependency versions, available OpenVINO devices, model latency, and camera count. It automatically selects GPU when OpenVINO reports one; otherwise it uses CPU:

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

## Orbbec Viewer and Windows metadata

The Python camera package is installed with the dependencies. Orbbec Viewer and the standalone SDK distribution are separate downloads from [Orbbec SDK v2](https://github.com/orbbec/OrbbecSDK_v2).

If Windows frame-metadata registration is required for your SDK setup, follow the SDK's Windows instructions. The included wrapper expects the official SDK script at:

```text
.runtime/OrbbecSDK/shared/obsensor_metadata_win10.ps1
```

After placing the SDK files there, run the wrapper from an administrator PowerShell window:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\register_orbbec_metadata.ps1
```

The standalone SDK and `.runtime/` directory are not bundled in this repository.

## Common setup checks

| Symptom | Check |
| --- | --- |
| `py -3.12` is unavailable | Install Python 3.12 with the launcher, or use the interpreter's full path |
| A Python module is missing | Install dependencies using the same `.venv` executable used to run the demo |
| Camera is not found or keeps reconnecting | Check the USB cable and connection, close other camera apps, and run the stream diagnostic |
| Browser page cannot be reached | Keep the Python process running and open the address on the same computer |
| Animation frames cannot be loaded | Restore the complete `assets/avatar/hugo/` runtime directory from the repository |

Continue with the [usage guide](usage.md).

# Model sources and checksums

**English** | [简体中文](README.zh-CN.md) · [Project home](../README.md)

All four model files are included. Keep the body-model XML and BIN together in this directory; the application loads the files by these names.

| File | Purpose | Upstream artifact |
| --- | --- | --- |
| `human-pose-estimation-0001.xml` | OpenVINO body model graph | [Download / 下载](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/human-pose-estimation-0001/FP16/human-pose-estimation-0001.xml) |
| `human-pose-estimation-0001.bin` | FP16 body model weights | [Download / 下载](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/human-pose-estimation-0001/FP16/human-pose-estimation-0001.bin) |
| `hand_landmarker.task` | MediaPipe hand landmarks, FP16 v1 | [Download / 下载](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) |
| `face_landmarker.task` | MediaPipe face landmarks, FP16 v1 | [Download / 下载](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |

## Checksums

SHA-256 values identify the files as bundled in this repository. The XML may have different line endings from the upstream download. Use the XML and BIN from the same distribution when restoring the body model.

| File | SHA-256 |
| --- | --- |
| `human-pose-estimation-0001.xml` | `ac167015d9779a8c1c02952f0fad551fc5baa8813fc2908630bd2b7d01de9afb` |
| `human-pose-estimation-0001.bin` | `fd4604233dd9ca09fba51c098b662e5fe6b03bf5dac174b686c3d6d5977cf8d5` |
| `hand_landmarker.task` | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `face_landmarker.task` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |

From the project root:

```powershell
Get-FileHash models\*.task, models\*.xml, models\*.bin -Algorithm SHA256
```

Machine-readable values are provided in [SHA256SUMS](SHA256SUMS).

## Sources and licenses

- [Open Model Zoo: human-pose-estimation-0001](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/human-pose-estimation-0001)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)

See [Third-party notices](../THIRD_PARTY_NOTICES.md), [Open Model Zoo license](LICENSE.open_model_zoo.txt), and [MediaPipe model license](LICENSE.mediapipe.txt).

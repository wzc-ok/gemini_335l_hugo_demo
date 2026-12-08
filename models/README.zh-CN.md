# 模型来源与校验值

[English](README.md) | **简体中文** · [项目首页](../README.zh-CN.md)

仓库包含下列四个模型文件。身体模型 XML 与 BIN 需共同保留在本目录，程序通过这些文件名加载模型。

| 文件 | 用途 | 上游文件 |
| --- | --- | --- |
| `human-pose-estimation-0001.xml` | 身体模型结构 | [Download / 下载](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/human-pose-estimation-0001/FP16/human-pose-estimation-0001.xml) |
| `human-pose-estimation-0001.bin` | 身体模型权重 | [Download / 下载](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/human-pose-estimation-0001/FP16/human-pose-estimation-0001.bin) |
| `hand_landmarker.task` | 手部模型 | [Download / 下载](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) |
| `face_landmarker.task` | 面部模型 | [Download / 下载](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |

## 校验值

SHA-256 对应本仓库提供的文件。XML 的换行格式可能与上游下载文件不同；恢复身体模型时，请使用同一发行版本的 XML 与 BIN。

| 文件 | SHA-256 |
| --- | --- |
| `human-pose-estimation-0001.xml` | `ac167015d9779a8c1c02952f0fad551fc5baa8813fc2908630bd2b7d01de9afb` |
| `human-pose-estimation-0001.bin` | `fd4604233dd9ca09fba51c098b662e5fe6b03bf5dac174b686c3d6d5977cf8d5` |
| `hand_landmarker.task` | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `face_landmarker.task` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |

在项目根目录执行：

```powershell
Get-FileHash models\*.task, models\*.xml, models\*.bin -Algorithm SHA256
```

机器可读的校验清单见 [SHA256SUMS](SHA256SUMS)。

## 来源与许可

- [Open Model Zoo: human-pose-estimation-0001](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/human-pose-estimation-0001)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)

许可说明见[第三方声明](../THIRD_PARTY_NOTICES.zh-CN.md)、[Open Model Zoo 许可证](LICENSE.open_model_zoo.txt)和 [MediaPipe 模型许可证](LICENSE.mediapipe.txt)。

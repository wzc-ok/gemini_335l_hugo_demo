# 第三方声明与使用许可

[English](THIRD_PARTY_NOTICES.md) | **简体中文** · [项目首页](README.zh-CN.md)

## 项目代码与素材

本仓库目前未对项目自有代码或 Hugo 素材声明再使用许可证。如需使用这些内容，请联系仓库所有者。下列第三方许可证分别适用于对应组件，不代表对整个仓库或角色素材的授权。

## Open Model Zoo

`pose/openpose_decoder.py` 改编自 Intel Open Model Zoo。文件头保留 Intel 版权声明与 Apache-2.0 标识，并说明其返回 18 个 OpenPose 关节的修改。

身体模型 `models/human-pose-estimation-0001.xml` 与 `.bin` 来自 Open Model Zoo。[模型定义](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/human-pose-estimation-0001/model.yml)列出了上游模型来源。Apache License 2.0 全文保存在 [models/LICENSE.open_model_zoo.txt](models/LICENSE.open_model_zoo.txt)。

## MediaPipe 模型

`models/hand_landmarker.task` 与 `models/face_landmarker.task` 为 Google `mediapipe-models` 存储桶分发的版本 1 FP16 模型包。仓库内文件的 SHA-256 校验值见[模型来源](models/README.zh-CN.md)。

官方任务文档链接的[手部模型卡](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full)与[面部模型卡](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)标明 Apache-2.0 许可。对应许可证副本保存在 [models/LICENSE.mediapipe.txt](models/LICENSE.mediapipe.txt)。

任务文档：[Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) · [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)。

## 安装依赖

Python 依赖通过 requirements 文件单独安装，各自保留版权声明与许可条款。主要上游项目包括：

- [Orbbec Python SDK](https://github.com/orbbec/pyorbbecsdk) 与 [Orbbec SDK v2](https://github.com/orbbec/OrbbecSDK_v2)
- [OpenVINO](https://github.com/openvinotoolkit/openvino)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [OpenCV](https://github.com/opencv/opencv)
- [NumPy](https://github.com/numpy/numpy)

具体版本及其传递依赖的许可条款，请查看相应安装包内的许可证文件。

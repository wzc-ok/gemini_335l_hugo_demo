# Third-party notices and reuse

**English** | [简体中文](THIRD_PARTY_NOTICES.zh-CN.md) · [Project home](README.md)

## Project code and artwork

This repository does not currently declare a reuse license for its project-specific code or Hugo artwork. Contact the repository owner for permission to reuse those materials. Third-party licenses below apply to their respective components and do not license the entire repository or character artwork.

## Open Model Zoo

`pose/openpose_decoder.py` is adapted from Intel Open Model Zoo. Its source header retains the Intel copyright notice and Apache-2.0 identifier, and describes its change to return 18 OpenPose joints.

The body model, `models/human-pose-estimation-0001.xml` and `.bin`, is from Open Model Zoo. The [model definition](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/human-pose-estimation-0001/model.yml) provides the upstream model sources. The Apache License 2.0 text is included in [models/LICENSE.open_model_zoo.txt](models/LICENSE.open_model_zoo.txt).

## MediaPipe models

`models/hand_landmarker.task` and `models/face_landmarker.task` are the version 1 FP16 bundles distributed through Google's `mediapipe-models` storage bucket. Their bundled-file SHA-256 checksums are listed in [Model sources](models/README.md).

The [Hand Landmarker model card](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) and [Face Landmarker model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker), linked by the official task documentation, identify Apache-2.0 licensing. A copy of that license is included in [models/LICENSE.mediapipe.txt](models/LICENSE.mediapipe.txt).

Task documentation: [Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) · [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).

## Installed dependencies

Python dependencies are installed separately using the requirements files. They retain their own copyright notices and license terms. Upstream projects include:

- [Orbbec Python SDK](https://github.com/orbbec/pyorbbecsdk) and [Orbbec SDK v2](https://github.com/orbbec/OrbbecSDK_v2)
- [OpenVINO](https://github.com/openvinotoolkit/openvino)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [OpenCV](https://github.com/opencv/opencv)
- [NumPy](https://github.com/numpy/numpy)

Refer to each installed distribution's license files for the terms covering that version and its transitive dependencies.

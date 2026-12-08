# Gemini 335L × Hugo

**融合 RGB-D 人体追踪、手势识别与角色动画的互动演示。**

[English](README.md) | **简体中文**

通过 Orbbec Gemini 335L 深度相机，让身体动作和手势触发 Hugo 的动画响应。Python 程序结合 OpenVINO 人体姿态估计、对齐深度数据和 MediaPipe 手部追踪，提供桌面窗口与本地浏览器展示。

<table>
  <tr>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/idle.png" width="160" alt="Hugo 待机姿势"><br>待机</td>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/wave_out.png" width="160" alt="Hugo 举手挥动"><br>挥手</td>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/thumbs_up_right.png" width="160" alt="Hugo 点赞姿势"><br>点赞</td>
    <td align="center"><img src="assets/avatar/hugo/animation_poc/wave_screen_left/frames/celebrate_hold.png" width="160" alt="Hugo 双手举起庆祝"><br>庆祝</td>
  </tr>
</table>

*演示程序内置的角色姿势素材。*

## 功能

- **人体追踪：**检测 18 个身体关键点，结合对齐深度和相机内参估计毫米尺度的 3D 位置。
- **手部追踪：**每只手 21 个关键点，与选中人物的手腕关联。
- **手势互动：**支持单臂举起、挥手、单臂侧向展示、点赞、OK、剪刀手，以及这些手型的双手组合。
- **角色动画：**根据识别动作切换预制姿势，包括欢迎与双臂庆祝；浏览器模式还支持轻转头和眨眼。
- **两种展示方式：**OpenCV 桌面窗口，以及包含无文字展示页的本地浏览器界面。
- **可选录制：**将身体、手部和动画状态保存为 JSONL，供后续分析。

Hugo 采用手势触发的姿势动画。身体 3D 估计和手部图像坐标是不同的数据输出，坐标定义见[技术架构](docs/zh-CN/architecture.md)。

## 环境要求

| 项目 | 配置 |
| --- | --- |
| 相机 | Orbbec Gemini 335L 与合适的 USB 数据线 |
| 操作系统 | Windows 11，64 位 |
| Python | Python 3.12，64 位 |
| 身体推理 | CPU，或安装了对应驱动的受支持 Intel GPU/NPU |
| 浏览器 | 用于网页展示的较新桌面浏览器 |

文档参考机器为 Intel Core Ultra 5 125H、Intel Arc 集成显卡和 24 GB 内存。其他操作系统不属于本文档的验证配置。OpenVINO 的 [GPU 后端面向受支持的 Intel 显卡](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html)。

## 快速开始

通过仓库页面的 **Code → Download ZIP** 下载并解压，或使用 Git 克隆：

```powershell
git clone https://github.com/wzc-ok/gemini_335l_hugo_demo.git
cd gemini_335l_hugo_demo
```

安装 Python 3.12 后，在项目目录打开 PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

仓库已包含所需模型和角色帧图片，无需额外制作动画素材。

连接相机，关闭其他占用相机的应用，然后使用 CPU 启动桌面演示：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU
```

使用受支持的 Intel GPU 时，可指定 `--device GPU`。不指定设备参数时，程序默认使用 `GPU`。

### 浏览器展示

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --live-avatar-web
```

程序会打开本地控制页。在同一台电脑上可访问：

| 地址 | 界面 |
| --- | --- |
| `http://127.0.0.1:8765/display` | 无文字展示页：左侧相机影像与骨架，右侧 Hugo |
| `http://127.0.0.1:8765/` | 控制页，包含识别状态和手动动画按钮 |

控制页当前使用中文标签，展示页没有界面文字。网页由运行中的 Python 程序提供，不能作为独立的 GitHub Pages 应用运行。

## 体验互动

站在相机能够看到双肩和双手的位置。举起一只手，保持片刻，再左右挥动。可在胸前尝试点赞、OK 和剪刀手；双臂举起可触发庆祝。

保持双手可见，动作清晰、有一定持续时间。手势左右方向以被追踪人物自身为准。完整手势列表、双手组合、录制方式和命令行参数见[使用指南](docs/zh-CN/usage.md)。

### 桌面快捷键

| 按键 | 操作 |
| --- | --- |
| `W` | 预览角色动画 |
| `D` | 切换诊断视图 |
| `F` | 切换全屏 |
| `R` | 开始或停止 JSONL 录制 |
| `Q` / `Esc` | 退出 |

浏览器或无窗口模式可在 PowerShell 中按 `Ctrl+C` 停止。

## 文档

- [安装与相机配置](docs/zh-CN/installation.md)
- [使用、手势与录制](docs/zh-CN/usage.md)
- [架构与数据流程](docs/zh-CN/architecture.md)
- [模型来源与校验值](models/README.zh-CN.md)
- [第三方声明与使用许可](THIRD_PARTY_NOTICES.zh-CN.md)

## 测试

在项目目录运行现有测试：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试使用合成输入，并包含 CPU 身体模型推理，不需要连接相机。相机互动效果需要使用实际设备单独验证。

## 致谢与使用许可

项目使用 [Orbbec SDK](https://github.com/orbbec/OrbbecSDK_v2)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo)、[MediaPipe](https://github.com/google-ai-edge/mediapipe)、[OpenCV](https://github.com/opencv/opencv) 和 [NumPy](https://github.com/numpy/numpy)。

第三方组件遵循各自的许可证。项目自有代码与 Hugo 素材目前未声明再使用许可证，如需使用许可，请联系仓库所有者。各组件说明见[第三方声明](THIRD_PARTY_NOTICES.zh-CN.md)。

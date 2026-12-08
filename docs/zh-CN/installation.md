# 安装与相机配置

[English](../en/installation.md) | **简体中文** · [项目首页](../../README.zh-CN.md)

## 准备 Windows 与 Python

使用 Windows 11 64 位与 [Python 3.12 64 位](https://www.python.org/downloads/windows/)。使用下方 `py` 命令时，需要安装 Windows Python 启动器。在解压或克隆后的项目目录打开 PowerShell。

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

直接调用虚拟环境中的 Python，无需执行 PowerShell 激活脚本。如果没有 `py` 命令，可使用 Python 3.12 可执行文件的完整路径创建虚拟环境。

`requirements.txt` 列出直接运行依赖，`requirements.lock.txt` 固定本配置使用的完整依赖版本。安装依赖时需要联网。

## 模型与角色素材

仓库包含：

- 身体推理模型：`models/human-pose-estimation-0001.xml` 与 `.bin`。
- 手部关键点模型：`models/hand_landmarker.task`。
- 浏览器头部朝向模型：`models/face_landmarker.task`。
- `assets/avatar/hugo/` 中的角色帧、动画清单与分层角色配置。

请保持目录结构完整。来源与 SHA-256 校验值见[模型说明](../../models/README.zh-CN.md)。运行时推理使用这些本地文件。

## 连接相机

用 USB 数据线连接一台 Gemini 335L。参考配置优先使用电脑直连的 USB 3 接口。启动前关闭 Orbbec Viewer 和其他占用相机的应用。

采集模块会选择受支持的同步彩色/深度配置，并将深度对齐到彩色图。实际分辨率取决于相机报告的连接类型及可用配置。

不启动角色程序，只检查同步 RGB-D 输出：

```powershell
.\.venv\Scripts\python.exe scripts\diagnose_orbbec_stream.py --mode pair-sync --width 640 --height 480 --fps 30 --seconds 5
```

`both` 大于零说明已收到成对彩色/深度帧。此诊断工具要求恰好连接一台相机，并打印设备名称、序列号、连接类型和帧数。

## 选择推理设备

先使用 CPU：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU
```

受支持的 Intel GPU 安装相应驱动后可使用：

```powershell
.\.venv\Scripts\python.exe app.py --device GPU
```

受支持的 OpenVINO NPU 硬件也可使用 `--device NPU`。此参数控制**身体姿态推理**，MediaPipe 工作线程由程序单独配置。硬件与驱动要求见 [OpenVINO 系统要求](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html)。

可选的环境检查工具会输出依赖版本、OpenVINO 设备、模型延迟和相机数量。OpenVINO 报告存在 GPU 时，该工具自动选择 GPU，否则选择 CPU：

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

## Orbbec Viewer 与 Windows metadata

Python 相机包随依赖安装。Orbbec Viewer 与独立 SDK 发行包需从 [Orbbec SDK v2](https://github.com/orbbec/OrbbecSDK_v2) 单独获取。

如果 SDK 配置需要注册 Windows 帧 metadata，请遵循 SDK 的 Windows 说明。仓库中的包装脚本要求官方 SDK 脚本位于：

```text
.runtime/OrbbecSDK/shared/obsensor_metadata_win10.ps1
```

将 SDK 文件放到相应位置后，在管理员 PowerShell 中运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\register_orbbec_metadata.ps1
```

仓库不包含独立 SDK 与 `.runtime/` 目录。

## 常见安装检查

| 现象 | 检查方法 |
| --- | --- |
| 无法使用 `py -3.12` | 安装 Python 3.12 与启动器，或使用解释器完整路径 |
| 缺少 Python 模块 | 使用运行程序的同一个 `.venv` 解释器安装依赖 |
| 找不到相机或持续重连 | 检查数据线和连接，关闭其他相机应用，并运行流诊断 |
| 无法打开网页 | 保持 Python 程序运行，在同一台电脑打开地址 |
| 无法读取动画帧 | 从仓库恢复完整的 `assets/avatar/hugo/` 运行目录 |

下一步参阅[使用指南](usage.md)。

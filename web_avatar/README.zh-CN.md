# 本地浏览器展示

[English](README.md) | **简体中文** · [项目首页](../README.zh-CN.md)

浏览器界面由 Python 程序提供：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --live-avatar-web
```

在项目根目录运行命令。打开 `http://127.0.0.1:8765/display` 查看无文字的相机与角色展示；打开 `http://127.0.0.1:8765/` 查看识别状态与手动动画控制。控制标签为中文。

Python 进程负责相机采集、推理和手势意图识别，浏览器 JavaScript 显示相机叠加图与角色帧。素材从 `assets/avatar/hugo/animation_poc/wave_screen_left/frames/` 提供，不需要单独的 `web_avatar/poses/` 目录。

服务器绑定到 `127.0.0.1`，需在同一台电脑上访问。在终端按 `Ctrl+C` 停止程序。

详细说明见[安装](../docs/zh-CN/installation.md)、[使用](../docs/zh-CN/usage.md)与[架构](../docs/zh-CN/architecture.md)。

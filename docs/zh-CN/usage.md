# 使用、手势与录制

[English](../en/usage.md) | **简体中文** · [项目首页](../../README.zh-CN.md)

完成[安装](installation.md)后，在项目目录运行下列命令。

## 展示模式

桌面模式：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU
```

桌面全屏：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --fullscreen
```

本地浏览器：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --live-avatar-web
```

`http://127.0.0.1:8765/display` 是无文字双栏展示页，`http://127.0.0.1:8765/` 提供状态信息和动画控制。展示页使用浏览器自身的全屏功能。服务器仅监听本机。

如果 PowerShell 允许执行脚本，`run_demo.ps1` 会将参数传给虚拟环境中的 Python：

```powershell
.\run_demo.ps1 --device CPU --live-avatar-web
```

## 手势

让相机覆盖上半身，并保持双肩和双手可见。左右方向以被追踪人物自身为准。

| 动作 | Hugo 响应 |
| --- | --- |
| 进入互动区域并停留 | 欢迎动作 |
| 举起一侧手臂并保持 | 对应手臂抬起并保持 |
| 举手后左右摆动手腕 | 循环挥手 |
| 单臂向外伸直，保持在肩高附近 | 侧向展示姿势 |
| 点赞 | 对应侧点赞姿势 |
| 拇指与食指指尖相触，另外三指伸展 | OK 姿势 |
| 食指与中指伸直分开，无名指与小指收起 | 剪刀手姿势 |
| 双臂举起，且没有同时确认两个手型 | 庆祝动作 |
| 放下手臂或离开互动区域 | 逐步回到待机 |

建议在胸前尝试手型。识别确认需要连续多次新的手部检测结果，并保持片刻。支持双手同时做同一种手型，以及点赞、OK、剪刀手之间的左右混合组合。

浏览器模式还利用面部朝向驱动轻微左右转头，可用 `--no-face-tracking` 关闭。自动眨眼属于角色动画，不是对真人眨眼的测量。

## 控制与参数

桌面快捷键：`W` 预览动画，`D` 切换诊断，`F` 切换全屏，`R` 切换录制，`Q` 或 `Esc` 退出。浏览器或无窗口模式在终端按 `Ctrl+C` 停止。关闭浏览器标签页不会停止 Python 程序。

浏览器控制页提供手动动画按钮，包括“预览动作”“点赞”“剪刀手”及左右手选择。

| 参数 | 用途 |
| --- | --- |
| `--device CPU`、`GPU` 或 `NPU` | 选择身体推理设备，默认 `GPU` |
| `--live-avatar-web` | 提供浏览器展示，不打开桌面窗口 |
| `--fullscreen` | 桌面窗口启动时全屏 |
| `--headless` | 不打开桌面窗口，也不自动打开浏览器 |
| `--no-hands` | 关闭手部关键点与手型识别 |
| `--no-face-tracking` | 关闭浏览器面部朝向追踪 |
| `--no-avatar` | 使用桌面 3D 身体关节视图 |
| `--record` | 启动时开始录制 JSONL |
| `--max-frames N` | 处理 N 帧后停止，零表示不限 |
| `--wait-timeout SECONDS` | 超过指定时长未收到相机帧则退出，零表示关闭超时 |

可选的 `--avatar-rig` 与 `--avatar-animation` 分别提供分层角色与一次性角色动画模式。标准启动使用可被动作打断的手势动画。完整参数列表可通过 `app.py --help` 查看。

## 录制

默认关闭录制，启用方式：

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --record
```

JSONL 文件写入 `recordings/`。每行包含帧编号与时间戳、选中人物代次、身体关节、手部关键点，以及可用的角色意图、动作和姿势。不保存 RGB 视频或深度图像。坐标字段见[技术架构](architecture.md)。

分析最新一次录制：

```powershell
.\.venv\Scripts\python.exe scripts\analyze_avatar_session.py
```

分析工具也接受指定 JSONL 路径作为位置参数，输出标签为中文。录制文件默认不进入 Git。

## 限定帧数的无窗口运行

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --headless --no-hands --max-frames 100 --wait-timeout 20
```

此模式仍需要相机。终端摘要输出处理帧率、阶段耗时、跳过的采集帧和丢弃的录制条目，结果取决于硬件配置与场景。

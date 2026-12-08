# 架构与数据流程

[English](../en/architecture.md) | **简体中文** · [项目首页](../../README.zh-CN.md)

## 处理流程

```mermaid
flowchart TD
    Camera[Gemini 335L 同步 RGB-D] --> Capture[采集线程与深度到彩色对齐]
    Capture --> Body[OpenVINO 身体姿态估计]
    Body --> Select[主人物选择]
    Select --> Fusion[深度采样与时序滤波]
    Capture --> Hands[MediaPipe 手部工作线程]
    Select --> Hands
    Fusion --> Intent[身体与手部动作意图]
    Hands --> Intent
    Intent --> Animation[Hugo 姿势动画]
    Capture --> Face[浏览器模式的 MediaPipe 面部线程]
    Fusion --> Display[桌面或本地浏览器展示]
    Animation --> Display
    Face --> Display
    Intent --> Recording[可选 JSONL 录制]
    Fusion --> Recording
    Hands --> Recording
```

采集线程提供最新一对对齐后的图像。身体推理与主人物选择在应用主循环执行；手部推理在输入队列容量为 1 的后台线程执行，浏览器面部朝向使用另一工作线程。展示端将身体和手部线条叠加到影像上，并呈现角色动画。

## 追踪与坐标

| 输出 | 含义 |
| --- | --- |
| 身体 `u`、`v` | 彩色图像像素坐标 |
| 身体 `x_mm`、`y_mm`、`z_mm` | 根据对齐深度与相机内参估计的位置，单位毫米 |
| 手部 `u`、`v` | 彩色图像像素坐标 |
| 手部 `z_relative` | MediaPipe 相对关键点深度，不是相机测得的毫米距离 |
| `person_id` | 本地追踪代次，不代表身份识别 |
| 手部 `source_frame_id`、`age_frames` | 异步手部结果的来源帧及帧龄 |

身体坐标中，X 沿相机图像向右增大，Y 向下增大，Z 表示相机光轴方向的深度。投影公式为 `X = (u - cx) × Z / fx` 与 `Y = (v - cy) × Z / fy`。

身体深度通过局部邻域采样和时序滤波获得，新深度不可用时可以短暂保持。JSONL 区分测量、保持和缺失的深度，并单独标记骨长约束修正。这些输出属于实时姿态估计，不是经过标定的动作捕捉测量。

手型识别使用图像空间几何；剪刀手识别还可利用 MediaPipe 预测的世界坐标判断手指弯曲。这些预测坐标没有与相机深度图融合。

## 角色动画

标准渲染器将动作意图映射到完整角色姿势。动画状态机处理抬手、保持、挥手、侧向展示、手型、庆祝与回到待机，不会将真人每个关节角度直接施加到角色上。

运行素材位于 `assets/avatar/hugo/animation_poc/wave_screen_left/`。JSON 清单引用身体姿势；浏览器还使用 `frames/` 中的眨眼变体与转头叠加图。可选分层渲染器读取 `assets/avatar/hugo/rig.json` 及其引用的 `layers/` 图片。

## 目录结构

| 路径 | 职责 |
| --- | --- |
| `app.py` | 命令行入口与主循环 |
| `camera/` | RGB-D 采集与对齐 |
| `pose/` | OpenVINO 推理、姿态解码与主人物选择 |
| `skeleton/` | 深度融合与时序滤波 |
| `hand/` | 手部推理、关联、追踪与工作线程 |
| `avatar/` | 手势识别与角色渲染 |
| `ui/` | OpenCV 视图与追踪叠加层 |
| `web_avatar/` | 本地 HTTP 服务、浏览器视图与面部朝向 |
| `output/` | JSONL 录制器实现 |
| `diagnostics/` | 耗时与帧数统计 |
| `models/` | 模型文件及来源说明 |
| `assets/` | 运行时角色素材 |
| `scripts/` | 环境、相机与录制工具 |
| `tests/` | 合成输入与 CPU 模型测试 |
| `recordings/` | 本地 JSONL 输出，不进入 Git |

## 本地浏览器接口

| 接口 | 内容 |
| --- | --- |
| `/` | 控制页 |
| `/display` | 无文字展示页 |
| `/state` | 最新身体与角色状态 JSON |
| `/frame.jpg` | 带追踪叠加层的最新相机预览 |
| `/poses/<name>.png` | 运行时角色帧 |

浏览器分别轮询状态和图像接口。Python 进程负责采集与推理，浏览器负责显示结果。程序正常运行时在本地处理相机输入，可选录制保存坐标与状态，不保存相机图像。

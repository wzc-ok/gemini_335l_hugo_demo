# Local browser display

**English** | [简体中文](README.zh-CN.md) · [Project home](../README.md)

The browser view is served by the Python application:

```powershell
.\.venv\Scripts\python.exe app.py --device CPU --live-avatar-web
```

Run the command from the project root. Open `http://127.0.0.1:8765/display` for the text-free camera-and-character display, or `http://127.0.0.1:8765/` for recognition status and manual animation controls. Control labels are in Chinese.

The Python process handles camera acquisition, inference, and gesture intent. Browser JavaScript displays the camera overlay and authored character frames. Assets are served from `assets/avatar/hugo/animation_poc/wave_screen_left/frames/`; no separate `web_avatar/poses/` directory is required.

The server binds to `127.0.0.1`, so use a browser on the same computer. Stop the application with `Ctrl+C` in the terminal.

See [Installation](../docs/en/installation.md), [Usage](../docs/en/usage.md), and [Architecture](../docs/en/architecture.md).

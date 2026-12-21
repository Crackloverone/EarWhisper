"""EarWhisper 桌面 GUI 客户端入口。

启动流程：
1. 解析模型 / 前端 / 数据目录，复用现有后端配置；
2. 若 127.0.0.1 上已有 EarWhisper 服务则直接接入，否则在后台线程启动 uvicorn；
3. 用 pywebview 打开独立桌面窗口，先显示启动画面，就绪后进入提词台 `#/studio`；
4. 窗口关闭时优雅停止由本客户端启动的后端（复用已有服务时不会关闭它）。
"""
from __future__ import annotations

import argparse
import ctypes
import html
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from desktop.runtime import (  # noqa: E402
    DEFAULT_PORT,
    GUI_TITLE,
    choose_port,
    configure_environment,
    default_app_dir,
    desktop_window_size,
    enable_dpi_awareness,
    find_existing_backend,
    load_dotenv_file,
    resolve_layout,
    wait_for_backend,
)

_LOG_STREAM: Any = None
LOGGER = logging.getLogger("earwhisper.desktop")


def _default_port() -> int:
    raw = os.getenv("EAR_GUI_PORT") or os.getenv("EAR_PORT") or str(DEFAULT_PORT)
    try:
        port = int(raw)
    except ValueError:
        return DEFAULT_PORT
    return port if 0 < port < 65536 else DEFAULT_PORT


def _ensure_dirs(layout: dict[str, Any]) -> None:
    for key in ("data_dir", "log_dir", "browser_profile"):
        Path(layout[key]).mkdir(parents=True, exist_ok=True)


def _redirect_windowed_streams(log_dir: Path) -> None:
    """PyInstaller --windowed 下 stdout/stderr 为 None；重定向到桌面日志避免 uvicorn 日志报错。"""
    global _LOG_STREAM
    if sys.stdout is not None and sys.stderr is not None:
        return
    stream = open(log_dir / "desktop.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    _LOG_STREAM = stream


def _setup_logger(log_dir: Path) -> None:
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    if LOGGER.handlers:
        return
    handler = logging.FileHandler(log_dir / "desktop.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    LOGGER.addHandler(handler)


def _splash_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>耳语提词</title>
<style>
  :root {
    --paper: #f5f0e6;
    --paper-deep: #e9e0cf;
    --ink: #1f1b16;
    --muted: #7d7466;
    --accent: #d55d36;
    --accent-deep: #b74724;
    --line: rgba(31, 27, 22, 0.10);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: "Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif;
    color: var(--ink);
    background:
      radial-gradient(1100px 620px at 50% -8%, #fffaf0 0%, rgba(255, 250, 240, 0) 68%),
      radial-gradient(760px 500px at 88% 105%, rgba(213, 93, 54, 0.10) 0%, rgba(213, 93, 54, 0) 70%),
      var(--paper);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    user-select: none;
  }
  .stage {
    width: min(560px, 82vw);
    text-align: center;
    transform: translateY(-2vh);
  }
  .mark {
    width: 78px;
    height: 78px;
    margin: 0 auto 22px;
    border-radius: 22px;
    background: linear-gradient(150deg, #e2734b 0%, var(--accent-deep) 100%);
    box-shadow: 0 18px 40px rgba(183, 71, 36, 0.28), inset 0 1px 0 rgba(255,255,255,0.28);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 4px;
  }
  .mark span {
    display: block;
    width: 4px;
    border-radius: 4px;
    background: #fff8ee;
    animation: pulse 1.15s ease-in-out infinite;
  }
  .mark span:nth-child(1) { height: 16px; animation-delay: 0s; }
  .mark span:nth-child(2) { height: 28px; animation-delay: 0.12s; }
  .mark span:nth-child(3) { height: 40px; animation-delay: 0.24s; }
  .mark span:nth-child(4) { height: 24px; animation-delay: 0.36s; }
  .mark span:nth-child(5) { height: 14px; animation-delay: 0.48s; }
  @keyframes pulse {
    0%, 100% { transform: scaleY(0.55); opacity: 0.65; }
    50% { transform: scaleY(1); opacity: 1; }
  }
  .eyebrow {
    font-size: 11px;
    letter-spacing: 0.32em;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 10px;
  }
  h1 {
    margin: 0;
    font-family: "Songti SC", "SimSun", "STSong", serif;
    font-size: 40px;
    font-weight: 700;
    letter-spacing: 0.08em;
  }
  .subtitle {
    margin: 10px 0 34px;
    color: var(--muted);
    font-size: 14px;
    letter-spacing: 0.08em;
  }
  .status-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 9px;
    font-size: 13px;
    color: var(--ink);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 0 0 rgba(213, 93, 54, 0.45);
    animation: ring 1.6s ease-out infinite;
  }
  @keyframes ring {
    0% { box-shadow: 0 0 0 0 rgba(213, 93, 54, 0.45); }
    100% { box-shadow: 0 0 0 10px rgba(213, 93, 54, 0); }
  }
  .track {
    margin: 16px auto 12px;
    width: 100%;
    height: 4px;
    border-radius: 4px;
    background: rgba(31, 27, 22, 0.08);
    overflow: hidden;
  }
  .bar {
    width: 12%;
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #e2734b, var(--accent-deep));
    transition: width 0.45s ease;
  }
  .detail {
    min-height: 20px;
    font-size: 12px;
    line-height: 1.7;
    color: var(--muted);
  }
  .footer {
    position: fixed;
    bottom: 26px;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 11px;
    letter-spacing: 0.14em;
    color: rgba(125, 116, 102, 0.78);
  }
</style>
</head>
<body>
  <div class="stage">
    <div class="mark" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span></div>
    <div class="eyebrow">EarWhisper Desktop</div>
    <h1>耳语提词</h1>
    <div class="subtitle">本地离线实时耳返提词</div>
    <div class="status-row"><span class="dot"></span><span id="status">正在启动本地服务…</span></div>
    <div class="track"><div class="bar" id="bar"></div></div>
    <div class="detail" id="detail">正在准备语音引擎与界面资源，请稍候</div>
  </div>
  <div class="footer">本地运行 · 音频与稿本不离开这台电脑</div>
  <script>
    window.__setSplash = function (status, detail, progress) {
      var statusEl = document.getElementById('status');
      var detailEl = document.getElementById('detail');
      var barEl = document.getElementById('bar');
      if (statusEl && status) statusEl.textContent = status;
      if (detailEl && detail) detailEl.textContent = detail;
      if (barEl && typeof progress === 'number') {
        barEl.style.width = Math.max(8, Math.min(100, progress)) + '%';
      }
    };
  </script>
</body>
</html>"""


def _error_html(message: str, layout: dict[str, Any], log_file: Path, port: int) -> str:
    safe_message = html.escape(message)
    safe_trace = html.escape(traceback.format_exc())
    log_path = html.escape(str(log_file))
    data_dir = html.escape(str(layout["data_dir"]))
    models_dir = html.escape(str(layout["models_dir"]))
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>耳语提词 · 启动失败</title>
<style>
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: #f5f0e6; color: #1f1b16;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
  }}
  .card {{
    width: min(720px, 86vw); background: #fffdf8; border: 1px solid rgba(31,27,22,0.12);
    border-radius: 18px; padding: 34px 36px; box-shadow: 0 20px 60px rgba(40,30,10,0.10);
  }}
  h1 {{ margin: 0 0 8px; font-size: 24px; }}
  p {{ color: #6f6557; line-height: 1.75; font-size: 14px; margin: 8px 0; }}
  .reason {{ color: #b74724; font-weight: 600; }}
  dl {{ margin: 18px 0 0; font-size: 13px; line-height: 1.9; }}
  dt {{ color: #7d7466; }}
  dd {{ margin: 0 0 8px; font-family: Consolas, "Cascadia Mono", monospace; word-break: break-all; }}
  pre {{
    margin-top: 18px; max-height: 180px; overflow: auto; padding: 12px 14px;
    background: #f3ede2; border-radius: 10px; font-size: 11px; line-height: 1.6;
    white-space: pre-wrap; color: #5d5549;
  }}
</style>
</head>
<body>
  <div class="card">
    <h1>桌面客户端启动遇到问题</h1>
    <p class="reason">{safe_message}</p>
    <p>请确认本地模型目录完整、依赖已安装，或改用 Web 版 <code>start.bat</code> 启动排查。关闭本窗口后可根据日志定位原因。</p>
    <dl>
      <dt>本地端口</dt><dd>127.0.0.1:{port}</dd>
      <dt>模型目录</dt><dd>{models_dir}</dd>
      <dt>数据目录</dt><dd>{data_dir}</dd>
      <dt>日志文件</dt><dd>{log_path}</dd>
    </dl>
    <pre>{safe_trace}</pre>
  </div>
</body>
</html>"""


class DesktopBridge:
    """提供给前端/调试使用的桌面窗口接口（window.pywebview.api）。"""

    def __init__(self, layout: dict[str, Any], port: int):
        self._layout = layout
        self._port = port

    def get_info(self) -> dict[str, Any]:
        return {
            "app": "EarWhisper",
            "edition": "desktop",
            "port": self._port,
            "url": f"http://127.0.0.1:{self._port}/#/studio",
            "data_dir": str(self._layout["data_dir"]),
            "models_dir": str(self._layout["models_dir"]),
            "log_dir": str(self._layout["log_dir"]),
        }

    def open_data_dir(self) -> bool:
        return _open_directory(Path(self._layout["data_dir"]))

    def open_logs_dir(self) -> bool:
        return _open_directory(Path(self._layout["log_dir"]))


def _open_directory(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
            return True
        import subprocess

        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        return True
    except Exception:
        LOGGER.exception("无法打开目录：%s", path)
        return False


def _set_splash(window: Any, status: str, detail: str, progress: int) -> None:
    try:
        script = (
            "window.__setSplash && window.__setSplash("
            f"{json.dumps(status, ensure_ascii=False)}, "
            f"{json.dumps(detail, ensure_ascii=False)}, {int(progress)})"
        )
        window.evaluate_js(script)
    except Exception:
        # 启动画面可能尚未加载完成，静态首屏文案已足够；忽略即可。
        pass


def _start_backend_thread(port: int, log_level: str, state: dict[str, Any]) -> threading.Thread:
    """延迟导入 uvicorn 与 backend.app，确保环境变量已指向桌面版解析的目录。"""
    import uvicorn

    from backend.app import app

    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        log_level=log_level,
        access_log=False,
        lifespan="on",
        timeout_graceful_shutdown=3,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="earwhisper-backend", daemon=True)
    thread.start()
    state["server"] = server
    state["thread"] = thread
    return thread


def _stop_backend(state: dict[str, Any], logger: logging.Logger) -> None:
    server = state.get("server")
    thread = state.get("thread")
    if server is None:
        return
    logger.info("正在停止桌面客户端启动的后端服务…")
    try:
        server.should_exit = True
    except Exception:
        pass
    if thread is not None and thread.is_alive():
        thread.join(timeout=6.0)
    logger.info("后端服务已停止。")


def _show_native_error(title: str, message: str) -> None:
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
            return
        except Exception:
            pass
    try:
        print(f"{title}: {message}", file=sys.stderr)
    except Exception:
        pass


def _print_layout(layout: dict[str, Any]) -> None:
    printable = {key: (str(value) if isinstance(value, Path) else value) for key, value in layout.items()}
    print(json.dumps(printable, ensure_ascii=False, indent=2))


def _headless_check(layout: dict[str, Any], preferred_port: int, state: dict[str, Any]) -> int:
    existing = find_existing_backend([preferred_port, DEFAULT_PORT])
    if existing is not None:
        port, payload = existing
        reused = True
    else:
        port = choose_port(preferred_port) if not _port_free(preferred_port) else preferred_port
        reused = False
        thread = _start_backend_thread(port, "warning", state)
        payload = wait_for_backend(port, thread=thread, timeout=120.0)
    print(
        json.dumps(
            {
                "ok": True,
                "mode": "reused" if reused else "started",
                "port": port,
                "version": payload.get("version"),
                "url": f"http://127.0.0.1:{port}/",
                "studio_url": f"http://127.0.0.1:{port}/#/studio",
                "frontend_dist": str(layout["frontend_dist"]),
                "models_dir": str(layout["models_dir"]),
                "data_dir": str(layout["data_dir"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    _stop_backend(state, LOGGER)
    return 0


def _port_free(port: int) -> bool:
    from desktop.runtime import port_available

    return port_available(port)


def _find_icon(layout: dict[str, Any]) -> Path | None:
    candidates = [
        Path(layout["app_dir"]) / "desktop" / "icon.ico",
        Path(layout["app_dir"]) / "icon.ico",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "desktop" / "icon.ico")
    for path in candidates:
        if path.is_file():
            return path
    return None


def run_desktop(port_override: int = 0, debug: bool = False) -> int:
    enable_dpi_awareness()
    app_dir = default_app_dir()
    load_dotenv_file(app_dir / ".env")
    layout = resolve_layout(app_dir=app_dir)
    configure_environment(layout)
    _ensure_dirs(layout)
    _redirect_windowed_streams(Path(layout["log_dir"]))
    _setup_logger(Path(layout["log_dir"]))
    log_file = Path(layout["log_dir"]) / "desktop.log"

    preferred_port = port_override or _default_port()
    LOGGER.info(
        "桌面客户端启动：app_dir=%s frontend=%s models=%s data=%s preferred_port=%s",
        layout["app_dir"],
        layout["frontend_dist"],
        layout["models_dir"],
        layout["data_dir"],
        preferred_port,
    )

    # 若已运行 Web 版 / 另一个 GUI 的 EarWhisper 后端，则直接复用，避免重复加载约 1GB 模型。
    existing = find_existing_backend([preferred_port, DEFAULT_PORT, 8010])
    reused = existing is not None
    if existing is not None:
        port, health = existing
        LOGGER.info("检测到已运行的 EarWhisper 服务，端口 %s，版本 %s", port, health.get("version"))
    else:
        port = preferred_port
        if not _port_free(port):
            port = choose_port(preferred_port)
            LOGGER.info("端口 %s 不可用，改用 %s", preferred_port, port)
        health = {}

    try:
        import webview
    except Exception as exc:
        LOGGER.exception("pywebview 导入失败")
        _show_native_error(
            "耳语提词桌面版",
            "缺少桌面窗口依赖 pywebview。\n\n请先执行：\n"
            "pip install -r requirements-gui.txt\n\n"
            f"详细错误：{exc}",
        )
        return 1

    state: dict[str, Any] = {"server": None, "thread": None}

    def boot(window: Any) -> None:
        try:
            time.sleep(0.35)
            if reused:
                version = health.get("version") or ""
                _set_splash(
                    window,
                    "已接入运行中的耳语提词服务",
                    f"本地端口 {port} · 版本 {version}，正在进入提词台",
                    82,
                )
            else:
                _set_splash(
                    window,
                    "正在启动本地语音引擎…",
                    "首次加载模型通常需要数秒，请稍候",
                    32,
                )
                thread = _start_backend_thread(port, "info" if debug else "warning", state)
                wait_for_backend(port, thread=thread, timeout=120.0)
                _set_splash(window, "本地服务已就绪", "正在加载界面与稿本列表", 88)
            time.sleep(0.35)
            _set_splash(window, "正在进入提词台", "耳语提词已准备就绪", 100)
            time.sleep(0.2)
            window.load_url(f"http://127.0.0.1:{port}/#/studio")
            LOGGER.info("桌面窗口已加载：http://127.0.0.1:%s/#/studio", port)
        except Exception as exc:
            LOGGER.exception("桌面客户端启动失败")
            try:
                window.load_html(_error_html(str(exc), layout, log_file, port))
            except Exception:
                LOGGER.exception("无法加载错误页面")

    try:
        width, height, pos_x, pos_y = desktop_window_size()
        window = webview.create_window(
            GUI_TITLE,
            html=_splash_html(),
            js_api=DesktopBridge(layout, port),
            width=width,
            height=height,
            x=pos_x,
            y=pos_y,
            min_size=(980, 640),
            background_color="#F5F0E6",
            text_select=True,
            zoomable=False,
        )
        icon_path = _find_icon(layout)
        webview.start(
            func=boot,
            args=(window,),
            gui=None,
            debug=debug,
            private_mode=False,
            storage_path=str(layout["browser_profile"]),
            icon=str(icon_path) if icon_path is not None else None,
        )
    except Exception:
        LOGGER.exception("pywebview 窗口运行失败")
        _show_native_error(
            "耳语提词桌面版",
            "桌面窗口创建失败，请确认系统已安装 WebView2 运行时。\n\n"
            f"日志：{log_file}\n\n也可继续使用 Web 版 start.bat 启动。",
        )
        return 1
    finally:
        _stop_backend(state, LOGGER)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="耳语提词 EarWhisper 桌面客户端")
    parser.add_argument("--port", type=int, default=0, help="指定本地端口（默认读取 EAR_GUI_PORT / EAR_PORT，回退 8000）")
    parser.add_argument("--debug", action="store_true", help="打开 WebView 调试模式并输出更详细日志")
    parser.add_argument("--check", action="store_true", help="仅打印路径解析结果后退出")
    parser.add_argument("--headless-check", action="store_true", help="不创建窗口，启动/接入后端并验证健康接口后退出")
    args = parser.parse_args(argv)

    app_dir = default_app_dir()
    load_dotenv_file(app_dir / ".env")
    layout = resolve_layout(app_dir=app_dir)
    configure_environment(layout)

    if args.check:
        _print_layout(layout)
        return 0

    _ensure_dirs(layout)
    _redirect_windowed_streams(Path(layout["log_dir"]))
    _setup_logger(Path(layout["log_dir"]))

    if args.headless_check:
        state: dict[str, Any] = {"server": None, "thread": None}
        try:
            return _headless_check(layout, args.port or _default_port(), state)
        finally:
            _stop_backend(state, LOGGER)

    return run_desktop(port_override=args.port, debug=args.debug)


if __name__ == "__main__":
    raise SystemExit(main())
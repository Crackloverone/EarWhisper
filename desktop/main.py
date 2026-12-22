"""EarWhisper 原生桌面客户端入口（PyQt5 纯原生控件，不嵌入 WebView）。

启动流程：
1. 解析模型 / 数据目录并复用现有后端配置；
2. 若 127.0.0.1 上已有 EarWhisper 服务则直接接入，否则在后台线程启动 uvicorn；
3. 显示原生启动画面，就绪后进入原生 PyQt5 提词台；
4. 窗口关闭时优雅停止由本客户端启动的后端（复用已有服务时不会关闭它）。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from desktop.runtime import (  # noqa: E402
    DEFAULT_PORT,
    HOST,
    choose_port,
    configure_environment,
    default_app_dir,
    enable_dpi_awareness,
    find_existing_backend,
    load_dotenv_file,
    port_available,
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
        try:
            Path(layout[key]).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass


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


def _start_backend_thread(port: int, log_level: str, state: dict[str, Any]) -> threading.Thread:
    """延迟导入 uvicorn 与 backend.app，确保环境变量已指向桌面版解析的目录。"""
    import uvicorn

    from backend.app import app

    config = uvicorn.Config(
        app=app,
        host=HOST,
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
        port = choose_port(preferred_port) if not port_available(preferred_port) else preferred_port
        reused = False
        thread = _start_backend_thread(port, "warning", state)
        payload = wait_for_backend(port, thread=thread, timeout=120.0)
    print(
        json.dumps(
            {
                "ok": True,
                "edition": "native-qt",
                "mode": "reused" if reused else "started",
                "port": port,
                "version": payload.get("version"),
                "url": f"http://127.0.0.1:{port}/",
                "data_dir": str(layout["data_dir"]),
                "models_dir": str(layout["models_dir"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    _stop_backend(state, LOGGER)
    return 0


def _find_icon(layout: dict[str, Any]) -> Optional[Path]:
    candidates = [
        Path(layout["app_dir"]) / "desktop" / "icon.ico",
        Path(__file__).resolve().parent / "icon.ico",
        Path(__file__).resolve().parent / "icon.png",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "desktop" / "icon.ico")
    for path in candidates:
        if path.is_file():
            return path
    return None


# ---------------------------------------------------------------------- Qt 启动画面与启动线程
def _build_qt_components():
    from PyQt5.QtCore import QPoint, QRectF, Qt, QThread, pyqtSignal
    from PyQt5.QtGui import QColor, QFont, QPainter, QPen
    from PyQt5.QtWidgets import QApplication, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

    from desktop.theme import QSS, apply_theme

    class WaveMark(QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFixedSize(68, 68)

        def paintEvent(self, event):  # noqa: N802
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#d76038"))
            p.drawRoundedRect(QRectF(0, 0, 68, 68), 20, 20)
            p.setBrush(QColor("#fff8ee"))
            heights = [16, 30, 42, 26, 14]
            bar_w = 4.2
            gap = 4.2
            total = len(heights) * bar_w + (len(heights) - 1) * gap
            x = (68 - total) / 2.0
            cy = 34.0
            for h in heights:
                p.drawRoundedRect(QRectF(x, cy - h / 2.0, bar_w, h), 2.2, 2.2)
                x += bar_w + gap
            p.end()

    class SplashWindow(QWidget):
        def __init__(self):
            super().__init__(None)
            self.setWindowFlags(Qt.FramelessWindowHint | Qt.SplashScreen)
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self.setFixedSize(520, 372)
            screen = QApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                self.move(geo.center().x() - 260, geo.center().y() - 186)
            root = QVBoxLayout(self)
            root.setContentsMargins(42, 34, 42, 26)
            root.setSpacing(8)
            mark = WaveMark()
            root.addWidget(mark, 0, Qt.AlignHCenter)
            root.addSpacing(6)
            title = QLabel("X EarWhisper")
            title.setAlignment(Qt.AlignCenter)
            title.setStyleSheet("font-size: 27px; font-weight: 700; color: #1f1b16; letter-spacing: 2px;")
            root.addWidget(title)
            sub = QLabel("EarWhisper 原生桌面端 · 本地离线实时耳返")
            sub.setAlignment(Qt.AlignCenter)
            sub.setStyleSheet("font-size: 12px; color: #7b7164;")
            root.addWidget(sub)
            root.addSpacing(16)
            self.status_label = QLabel("正在准备本地语音引擎…")
            self.status_label.setAlignment(Qt.AlignCenter)
            self.status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #b64923;")
            root.addWidget(self.status_label)
            self.progress = QProgressBar()
            self.progress.setRange(0, 100)
            self.progress.setValue(10)
            self.progress.setTextVisible(False)
            self.progress.setFixedHeight(5)
            self.progress.setMinimumWidth(360)
            root.addWidget(self.progress)
            self.detail_label = QLabel("首次加载语音模型通常需要数秒，请稍候")
            self.detail_label.setAlignment(Qt.AlignCenter)
            self.detail_label.setWordWrap(True)
            self.detail_label.setStyleSheet("font-size: 11px; color: #7b7164;")
            root.addWidget(self.detail_label)
            self.close_btn = QPushButton("退出")
            self.close_btn.setVisible(False)
            self.close_btn.clicked.connect(QApplication.quit)
            root.addWidget(self.close_btn, 0, Qt.AlignHCenter)
            root.addStretch(1)
            footer = QLabel("纯原生 Qt 界面 · 音频与稿本不离开这台电脑")
            footer.setAlignment(Qt.AlignCenter)
            footer.setStyleSheet("font-size: 10px; color: #a39889;")
            root.addWidget(footer)

        def paintEvent(self, event):  # noqa: N802
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            rect = QRectF(1.5, 1.5, self.width() - 3, self.height() - 3)
            p.setBrush(QColor("#fffdf8"))
            p.setPen(QPen(QColor("#e6dccd"), 1.4))
            p.drawRoundedRect(rect, 22, 22)
            p.end()

        def set_progress(self, status: str, detail: str, pct: int) -> None:
            self.status_label.setText(status)
            self.detail_label.setText(detail)
            self.progress.setValue(max(5, min(100, int(pct))))

        def show_error(self, message: str, log_file: Path) -> None:
            self.status_label.setStyleSheet("font-size: 13px; font-weight: 700; color: #b8483a;")
            self.status_label.setText("桌面客户端启动遇到问题")
            self.detail_label.setText(f"{message}\n日志：{log_file}\n可改用 Web 版 start.bat 启动排查。")
            self.progress.setValue(100)
            self.close_btn.setVisible(True)

    class BackendBoot(QThread):
        progress = pyqtSignal(str, str, int)
        ready = pyqtSignal(int, dict)
        failed = pyqtSignal(str)

        def __init__(self, preferred_port: int, debug: bool, state: dict[str, Any], parent=None):
            super().__init__(parent)
            self.preferred_port = int(preferred_port)
            self.debug = bool(debug)
            self.state = state

        def run(self):  # noqa: D401
            try:
                existing = find_existing_backend([self.preferred_port, DEFAULT_PORT, 8010])
                if existing is not None:
                    port, health = existing
                    expected = ""
                    try:
                        from backend.config import settings as _settings
                        expected = str(getattr(_settings, "version", "") or "")
                    except Exception:
                        expected = ""
                    running = str(health.get("version") or "")
                    if expected and running and running != expected:
                        # 端口上是旧版本进程（例如升级前手动启动的后端）：不要接入，另起新版本服务
                        LOGGER.warning(
                            "忽略端口 %s 上的旧版后端（运行中 %s，当前 %s），将启动新版本服务",
                            port, running, expected,
                        )
                        existing = None
                    if existing is not None:
                        LOGGER.info("检测到已运行的 EarWhisper 服务，端口 %s，版本 %s", port, health.get("version"))
                        self.progress.emit(
                            "已接入运行中的耳语提词服务",
                            f"本地端口 {port} · 版本 {health.get('version') or ''}，正在进入原生提词台",
                            82,
                        )
                        self.ready.emit(port, health)
                        return
                port = self.preferred_port
                if not port_available(port):
                    port = choose_port(port)
                    LOGGER.info("端口 %s 不可用，改用 %s", self.preferred_port, port)
                self.progress.emit("正在启动本地语音引擎…", "首次加载模型通常需要数秒，请稍候", 30)
                thread = _start_backend_thread(port, "info" if self.debug else "warning", self.state)
                health = wait_for_backend(port, thread=thread, timeout=120.0)
                self.progress.emit("本地服务已就绪", "正在加载稿本与原生界面", 88)
                self.ready.emit(port, health)
            except Exception as exc:
                LOGGER.exception("桌面客户端启动失败")
                self.failed.emit(str(exc))

    return apply_theme, SplashWindow, BackendBoot


def _run_smoke(window, shot_path: Path) -> None:
    """自动化冒烟：加载稿本 → 开启演示模式 → 等会话开始 → 喂一句 → 等耳语并截图。"""
    from PyQt5.QtCore import QTimer

    state = {"tries": 0, "start_tries": 0, "fed": False, "shot": False}
    # 冒烟会临时切演示模式/阈值，结束后必须恢复用户原有设置文件，避免污染真实使用配置
    settings_path = getattr(window, "settings_path", None)
    original_settings: Optional[str] = None
    if settings_path is not None and settings_path.is_file():
        try:
            original_settings = settings_path.read_text(encoding="utf-8")
        except Exception:
            original_settings = None

    def _wait_script():
        state["tries"] += 1
        if window.script is not None and window.connected:
            try:
                window._apply_ui_patch({"demo_mode": True})
                window._apply_config_patch({"threshold": 1.0})
                window.start_session()
                QTimer.singleShot(350, _wait_started)
            except Exception:
                LOGGER.exception("smoke 启动演示失败")
                _shoot()
            return
        if state["tries"] < 40:
            QTimer.singleShot(300, _wait_script)
        else:
            LOGGER.error("smoke: 稿本或连接未就绪")
            _shoot()

    def _wait_started():
        state["start_tries"] += 1
        if window.session.get("started"):
            _feed()
            QTimer.singleShot(3800, _shoot)
            return
        if state["start_tries"] < 25:
            QTimer.singleShot(250, _wait_started)
        else:
            LOGGER.error("smoke: 会话未开始")
            _shoot()

    def _feed():
        try:
            if window.cues:
                norm = str(window.cues[0].get("norm") or window.cues[0].get("text") or "")
                window._send_sim(norm[: min(9, len(norm))])
                state["fed"] = True
        except Exception:
            LOGGER.exception("smoke 注入失败")

    def _shoot():
        if state["shot"]:
            return
        state["shot"] = True
        try:
            shot_path.parent.mkdir(parents=True, exist_ok=True)
            ok = window.grab().save(str(shot_path))
            LOGGER.info(
                "smoke 截图保存：%s（%s） fed=%s align=%s whisper=%s",
                shot_path, ok, state["fed"], window.session.get("align"), bool(window.session.get("last_whisper")),
            )
        except Exception:
            LOGGER.exception("smoke 截图失败")
        finally:
            window.close()
            if settings_path is not None:
                try:
                    if original_settings is not None:
                        settings_path.write_text(original_settings, encoding="utf-8")
                    elif settings_path.exists():
                        settings_path.unlink()
                except Exception:
                    LOGGER.exception("smoke 恢复设置失败")
            from PyQt5.QtWidgets import QApplication

            QApplication.quit()

    QTimer.singleShot(700, _wait_script)


def run_desktop(port_override: int = 0, debug: bool = False, smoke_shot: str = "") -> int:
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
        "原生桌面客户端启动：app_dir=%s models=%s data=%s preferred_port=%s",
        layout["app_dir"], layout["models_dir"], layout["data_dir"], preferred_port,
    )

    try:
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication, QMessageBox
    except Exception as exc:
        LOGGER.exception("PyQt5 导入失败")
        _show_native_error(
            "耳语提词原生桌面版",
            "缺少原生窗口依赖 PyQt5。\n\n请先执行：\n"
            "pip install -r requirements-gui.txt\n\n"
            f"详细错误：{exc}",
        )
        return 1

    try:
        apply_theme, SplashWindow, BackendBoot = _build_qt_components()
    except Exception as exc:
        LOGGER.exception("Qt 组件初始化失败")
        _show_native_error("耳语提词原生桌面版", f"界面组件初始化失败：{exc}")
        return 1

    app = QApplication(sys.argv[:1])
    app.setApplicationName("EarWhisper")
    apply_theme(app)
    icon_path = _find_icon(layout)
    if icon_path is not None:
        from PyQt5.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon_path)))

    splash = SplashWindow()
    splash.show()
    app.processEvents()

    state: dict[str, Any] = {"server": None, "thread": None, "reused": False}
    holder: dict[str, Any] = {"window": None}

    def _on_progress(status: str, detail: str, pct: int) -> None:
        splash.set_progress(status, detail, pct)

    def _on_failed(message: str) -> None:
        splash.show_error(message, log_file)

    def _on_ready(port: int, health: dict[str, Any]) -> None:
        try:
            from desktop.window import MainWindow

            splash.set_progress("本地服务已就绪", "正在加载稿本与原生界面", 96)
            window = MainWindow(port, layout, health=health)
            holder["window"] = window
            window.show()
            splash.close()
            LOGGER.info("原生桌面窗口已就绪：端口 %s，版本 %s", port, health.get("version"))
            if smoke_shot:
                _run_smoke(window, Path(smoke_shot))
        except Exception as exc:
            LOGGER.exception("创建原生主窗口失败")
            splash.show()
            splash.show_error(f"创建主窗口失败：{exc}", log_file)
            if smoke_shot:
                app.quit()

    boot = BackendBoot(preferred_port, debug, state)
    boot.progress.connect(_on_progress)
    boot.ready.connect(_on_ready)
    boot.failed.connect(_on_failed)
    boot.start()

    # 保存引用避免被 GC
    holder["boot"] = boot
    holder["splash"] = splash
    holder["state"] = state

    try:
        code = app.exec_()
    except Exception:
        LOGGER.exception("Qt 事件循环异常")
        code = 1
    finally:
        try:
            boot.wait(1500)
        except Exception:
            pass
        _stop_backend(state, LOGGER)
    return int(code)


def main(argv: Optional[list[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--offline-worker" in raw_argv:
        # 冻结后的打包版没有磁盘上的 offline_worker.py：复用当前 exe 作为离线转写子进程入口
        worker_args = [a for a in raw_argv if a != "--offline-worker"]
        old_argv = sys.argv
        sys.argv = [(old_argv[0] if old_argv else "EarWhisper-GUI"), *worker_args]
        try:
            from backend.offline_worker import main as offline_worker_main
            return int(offline_worker_main())
        finally:
            sys.argv = old_argv
    parser = argparse.ArgumentParser(description="耳语提词 EarWhisper 原生桌面客户端")
    parser.add_argument("--port", type=int, default=0, help="指定本地端口（默认读取 EAR_GUI_PORT / EAR_PORT，回退 8000）")
    parser.add_argument("--debug", action="store_true", help="输出更详细的本地服务日志")
    parser.add_argument("--check", action="store_true", help="仅打印路径解析结果后退出")
    parser.add_argument("--headless-check", action="store_true", help="不创建窗口，启动/接入后端并验证健康接口后退出")
    parser.add_argument("--smoke-shot", type=str, default="", help="冒烟测试：启动原生窗口并截图到指定路径后退出")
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

    return run_desktop(port_override=args.port, debug=args.debug, smoke_shot=args.smoke_shot)


if __name__ == "__main__":
    raise SystemExit(main())
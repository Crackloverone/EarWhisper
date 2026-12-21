"""EarWhisper 桌面客户端：路径发现、端口探测与后端复用工具。

本模块不导入 pywebview / FastAPI 等重量级依赖，便于单元测试与排障。
"""
from __future__ import annotations

import ctypes
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

APP_NAME = "EarWhisper"
GUI_TITLE = "X EarWhisper · 桌面版"
DEFAULT_PORT = 8000
HOST = "127.0.0.1"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def enable_dpi_awareness() -> None:
    """在创建窗口前声明 DPI 感知，避免高缩放屏幕下窗口被系统放大后超出屏幕。"""
    if os.name != "nt":
        return
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2（Windows 8.1+）
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def screen_work_area() -> tuple[int, int, int, int]:
    """返回当前显示器工作区 (left, top, width, height)，单位为物理像素。"""
    fallback = (0, 0, 1440, 900)
    if os.name != "nt":
        return fallback

    class _Rect(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    rect = _Rect()
    try:
        ok = ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
        if ok and rect.right > rect.left and rect.bottom > rect.top:
            return int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top)
    except Exception:
        pass
    return fallback


def system_dpi_scale() -> float:
    """当前系统 DPI 缩放（96 DPI = 1.0，150% = 1.5）。"""
    if os.name != "nt":
        return 1.0
    try:
        dpi = int(ctypes.windll.user32.GetDpiForSystem())
        if dpi > 0:
            return max(1.0, dpi / 96.0)
    except Exception:
        pass
    try:
        hdc = ctypes.windll.user32.GetDC(0)
        dpi = int(ctypes.windll.gdi32.GetDeviceCaps(hdc, 88))  # LOGPIXELSX
        ctypes.windll.user32.ReleaseDC(0, hdc)
        if dpi > 0:
            return max(1.0, dpi / 96.0)
    except Exception:
        pass
    return 1.0


def desktop_window_size() -> tuple[int, int, int, int]:
    """按屏幕工作区计算合适的初始窗口尺寸与居中坐标（返回 pywebview 需要的逻辑像素）。

    pywebview 6.x 在 Windows 上会把 width / height / x / y 当作逻辑像素并乘以屏幕缩放，
    因此这里先将物理工作区除以 DPI 缩放，避免高缩放屏幕上窗口被二次放大而超出屏幕。
    """
    left, top, work_w, work_h = screen_work_area()
    scale = system_dpi_scale()
    logical_left = left / scale
    logical_top = top / scale
    logical_w = work_w / scale
    logical_h = work_h / scale

    width = min(1480, max(1100, int(logical_w) - 100))
    height = min(920, max(640, int(logical_h) - 90))
    width = min(width, max(980, int(logical_w)))
    height = min(height, max(640, int(logical_h)))
    x = int(logical_left + max(0, (logical_w - width) // 2))
    y = int(logical_top + max(0, (logical_h - height) // 2))
    return width, height, x, y


def default_app_dir() -> Path:
    """开发模式指向仓库根目录；PyInstaller 冻结后指向 exe 所在目录。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _unique_existing(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    result: list[Path] = []
    for raw in paths:
        try:
            path = Path(raw).expanduser().resolve()
        except OSError:
            continue
        if path in seen or not path.exists():
            continue
        seen.add(path)
        result.append(path)
    return result


def resource_roots(app_dir: Path, frozen: bool) -> list[Path]:
    """资源搜索顺序：exe/仓库根 → 打包内部目录 → 当前目录 → 父级目录。"""
    candidates: list[Path] = [app_dir]
    if frozen:
        candidates.append(app_dir / "_internal")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass))
    else:
        candidates.append(Path.cwd())
    candidates.extend(list(app_dir.parents)[:4])
    return _unique_existing(candidates)


def _resolve_env_path(env: Mapping[str, str], key: str, app_dir: Path) -> Path | None:
    raw = (env.get(key) or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = app_dir / path
    return path.resolve()


def _find_frontend_dist(roots: list[Path], env: Mapping[str, str], app_dir: Path) -> Path | None:
    override = _resolve_env_path(env, "EAR_FRONTEND_DIST", app_dir)
    if override is not None and (override / "index.html").is_file():
        return override
    for root in roots:
        dist = root / "frontend" / "dist"
        if (dist / "index.html").is_file():
            return dist
    return override


def _find_models_dir(roots: list[Path], env: Mapping[str, str], app_dir: Path) -> Path | None:
    override = _resolve_env_path(env, "EAR_MODELS_DIR", app_dir)
    if override is not None and override.is_dir():
        return override
    for root in roots:
        models = root / "models"
        if models.is_dir():
            return models
    return override


def resolve_layout(
    app_dir: Path | str | None = None,
    *,
    frozen: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """解析前端产物、模型、数据与日志目录，并保持 Web 版与 GUI 版默认路径一致。"""
    env = os.environ if env is None else env
    frozen = is_frozen() if frozen is None else bool(frozen)
    app_dir_path = Path(app_dir).resolve() if app_dir is not None else default_app_dir()
    roots = resource_roots(app_dir_path, frozen)

    frontend_dist = _find_frontend_dist(roots, env, app_dir_path)
    models_dir = _find_models_dir(roots, env, app_dir_path)

    override_data = _resolve_env_path(env, "EAR_DATA_DIR", app_dir_path)
    if override_data is not None:
        data_dir = override_data
    elif not frozen:
        data_dir = (app_dir_path / "data").resolve()
    else:
        repo_roots = [app_dir_path, *list(app_dir_path.parents)[:3]]
        runs_inside_repo = any((root / "backend").is_dir() for root in repo_roots)
        if runs_inside_repo:
            repo_root = next(root for root in repo_roots if (root / "backend").is_dir())
            data_dir = (repo_root / "data").resolve()
        else:
            local_app_data = env.get("LOCALAPPDATA") or env.get("APPDATA")
            base = Path(local_app_data) if local_app_data else Path.home() / ".earwhisper"
            data_dir = (base / APP_NAME / "data").resolve()

    if frontend_dist is None:
        frontend_dist = app_dir_path / "frontend" / "dist"
    if models_dir is None:
        models_dir = app_dir_path / "models"

    log_dir = data_dir / "logs"
    browser_profile = data_dir / "gui_profile"
    return {
        "app_name": APP_NAME,
        "app_dir": app_dir_path,
        "root_dir": app_dir_path,
        "data_dir": data_dir,
        "log_dir": log_dir,
        "browser_profile": browser_profile,
        "models_dir": models_dir,
        "frontend_dist": frontend_dist,
        "env_file": app_dir_path / ".env",
        "frozen": frozen,
    }


def load_dotenv_file(path: Path) -> None:
    """在导入 backend.config 之前加载 exe/仓库根目录下的 .env（不覆盖已有环境变量）。"""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def configure_environment(layout: Mapping[str, Any], env: dict[str, str] | None = None) -> None:
    """把桌面客户端解析出的路径写入环境变量，供现有 backend.config 使用。"""
    target = os.environ if env is None else env
    target.setdefault("EAR_MODELS_DIR", str(layout["models_dir"]))
    target.setdefault("EAR_DATA_DIR", str(layout["data_dir"]))
    target.setdefault("EAR_FRONTEND_DIST", str(layout["frontend_dist"]))
    target.setdefault("EAR_HOST", HOST)
    target.setdefault("EAR_DESKTOP", "1")


def health_url(port: int, host: str = HOST) -> str:
    return f"http://{host}:{port}/api/health"


def probe_health(port: int, timeout: float = 1.2, host: str = HOST) -> dict[str, Any] | None:
    """探测端口上是否运行着 EarWhisper 后端；其它项目占用同一端口时返回 None。"""
    try:
        with urlopen(health_url(port, host), timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, HTTPError, OSError, ValueError, TimeoutError):
        return None
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return None
    models = payload.get("models")
    if not isinstance(models, dict) or "asr" not in models or "tts" not in models:
        return None
    return payload


def port_available(port: int, host: str = HOST) -> bool:
    """判断端口是否可绑定（同时探测已有监听，避免 Windows 端口复用误判）。"""
    if port <= 0 or port > 65535:
        return False
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(0.18)
    try:
        if probe.connect_ex((host, port)) == 0:
            return False
    finally:
        probe.close()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        server.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        server.close()


def choose_port(preferred: int = DEFAULT_PORT, host: str = HOST, tries: int = 24) -> int:
    """优先使用 preferred；被占用时顺延到下一个可用端口，最后交给系统分配。"""
    for port in range(preferred, preferred + max(1, tries)):
        if port_available(port, host):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def find_existing_backend(ports: Iterable[int], timeout: float = 0.9) -> tuple[int, dict[str, Any]] | None:
    """按顺序探测已运行的 EarWhisper 服务（例如已打开 Web 版或另一个界面）。"""
    seen: set[int] = set()
    for port in ports:
        if port in seen or port <= 0:
            continue
        seen.add(port)
        payload = probe_health(int(port), timeout=timeout)
        if payload is not None:
            return int(port), payload
    return None


def wait_for_backend(port: int, thread: Any = None, timeout: float = 120.0) -> dict[str, Any]:
    """等待本地后端通过 /api/health 就绪；后台线程提前退出时立即失败。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if thread is not None and not thread.is_alive():
            raise RuntimeError("本地服务线程提前退出，请查看日志确认模型或依赖是否完整。")
        payload = probe_health(port, timeout=1.0)
        if payload is not None:
            return payload
        time.sleep(0.35)
    raise TimeoutError(f"等待本地服务就绪超时（{int(timeout)} 秒）。")
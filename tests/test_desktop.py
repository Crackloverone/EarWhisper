"""桌面 GUI 客户端运行时逻辑测试（不创建真实窗口）。"""
from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from unittest import mock
from urllib.error import URLError

import pytest

from desktop import runtime


def _fake_response(payload: dict) -> mock.MagicMock:
    data = json.dumps(payload).encode("utf-8")
    response = mock.MagicMock()
    response.read.return_value = data
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


def _valid_health() -> dict:
    return {
        "ok": True,
        "version": "1.4.2",
        "models": {"asr": {"ready": True}, "tts": {"available": True}},
    }


def test_resolve_layout_source_repo(tmp_path: Path):
    root = tmp_path / "repo"
    (root / "backend").mkdir(parents=True)
    (root / "models").mkdir()
    dist = root / "frontend" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")

    layout = runtime.resolve_layout(root, frozen=False, env={})

    assert layout["root_dir"] == root.resolve()
    assert layout["models_dir"] == (root / "models").resolve()
    assert layout["frontend_dist"] == dist.resolve()
    assert layout["data_dir"] == (root / "data").resolve()
    assert layout["log_dir"] == (root / "data" / "logs").resolve()
    assert layout["browser_profile"] == (root / "data" / "gui_profile").resolve()


def test_resolve_layout_env_override_relative(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    custom_models = root / "my_models"
    custom_models.mkdir()
    custom_data = tmp_path / "custom-data"
    custom_dist = root / "custom-dist"
    custom_dist.mkdir()
    (custom_dist / "index.html").write_text("ok", encoding="utf-8")

    layout = runtime.resolve_layout(
        root,
        frozen=False,
        env={
            "EAR_MODELS_DIR": "my_models",
            "EAR_DATA_DIR": str(custom_data),
            "EAR_FRONTEND_DIST": "custom-dist",
        },
    )

    assert layout["models_dir"] == custom_models.resolve()
    assert layout["frontend_dist"] == custom_dist.resolve()
    assert layout["data_dir"] == custom_data.resolve()


def test_resolve_layout_frozen_exe_inside_repo_finds_parent_resources(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "backend").mkdir(parents=True)
    (repo / "models").mkdir()
    (repo / "data").mkdir()
    exe_dir = repo / "gui_dist" / "EarWhisper-GUI"
    exe_dir.mkdir(parents=True)
    bundled_dist = exe_dir / "_internal" / "frontend" / "dist"
    bundled_dist.mkdir(parents=True)
    (bundled_dist / "index.html").write_text("bundled", encoding="utf-8")

    layout = runtime.resolve_layout(
        exe_dir,
        frozen=True,
        env={"LOCALAPPDATA": str(tmp_path / "local")},
    )

    assert layout["frozen"] is True
    assert layout["models_dir"] == (repo / "models").resolve()
    assert layout["frontend_dist"] == bundled_dist.resolve()
    assert layout["data_dir"] == (repo / "data").resolve()


def test_resolve_layout_frozen_standalone_uses_localappdata(tmp_path: Path):
    portable = tmp_path / "portable"
    (portable / "models").mkdir(parents=True)
    (portable / "frontend" / "dist").mkdir(parents=True)
    (portable / "frontend" / "dist" / "index.html").write_text("ok", encoding="utf-8")

    layout = runtime.resolve_layout(
        portable,
        frozen=True,
        env={"LOCALAPPDATA": str(tmp_path / "local")},
    )

    assert layout["models_dir"] == (portable / "models").resolve()
    assert layout["frontend_dist"] == (portable / "frontend" / "dist").resolve()
    assert layout["data_dir"] == (tmp_path / "local" / "EarWhisper" / "data").resolve()


def test_configure_environment_does_not_override_existing(monkeypatch):
    layout = {
        "models_dir": Path("/x/models"),
        "data_dir": Path("/x/data"),
        "frontend_dist": Path("/x/frontend/dist"),
    }
    env = {"EAR_DATA_DIR": "/custom/data"}
    runtime.configure_environment(layout, env=env)

    assert env["EAR_MODELS_DIR"] == str(Path("/x/models"))
    assert env["EAR_DATA_DIR"] == "/custom/data"
    assert env["EAR_FRONTEND_DIST"] == str(Path("/x/frontend/dist"))
    assert env["EAR_HOST"] == "127.0.0.1"
    assert env["EAR_DESKTOP"] == "1"


def test_load_dotenv_file(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nexport EAR_GUI_PORT=8123\nEAR_GUI_TITLE='demo'\nEAR_GUI_PORT_IGNORED=1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("EAR_GUI_PORT", raising=False)
    monkeypatch.delenv("EAR_GUI_TITLE", raising=False)

    runtime.load_dotenv_file(env_file)

    import os

    assert os.environ["EAR_GUI_PORT"] == "8123"
    assert os.environ["EAR_GUI_TITLE"] == "demo"
    monkeypatch.delenv("EAR_GUI_PORT", raising=False)
    monkeypatch.delenv("EAR_GUI_TITLE", raising=False)


def test_probe_health_accepts_earwhisper_payload():
    with mock.patch("desktop.runtime.urlopen", return_value=_fake_response(_valid_health())):
        payload = runtime.probe_health(8000, timeout=0.2)
    assert payload is not None and payload["version"] == "1.4.2"


def test_probe_health_rejects_other_service_payload():
    # 其它项目占用同一端口并返回 /api/health，但不是 EarWhisper 的结构
    foreign = {"ok": True, "service": "grok-fitness"}
    with mock.patch("desktop.runtime.urlopen", return_value=_fake_response(foreign)):
        assert runtime.probe_health(8000, timeout=0.2) is None
    with mock.patch("desktop.runtime.urlopen", side_effect=URLError("refused")):
        assert runtime.probe_health(8000, timeout=0.2) is None


def test_find_existing_backend_scans_ports():
    def fake_probe(port, timeout=0.9):
        return _valid_health() if int(port) == 8010 else None

    with mock.patch("desktop.runtime.probe_health", side_effect=fake_probe):
        found = runtime.find_existing_backend([8000, 8010, 8010])
    assert found is not None and found[0] == 8010


def test_wait_for_backend_returns_when_ready():
    calls = {"n": 0}

    def fake_probe(port, timeout=1.0):
        calls["n"] += 1
        return _valid_health() if calls["n"] >= 2 else None

    with mock.patch("desktop.runtime.probe_health", side_effect=fake_probe), mock.patch("desktop.runtime.time.sleep"):
        payload = runtime.wait_for_backend(8000, thread=None, timeout=5)
    assert payload["ok"] is True
    assert calls["n"] == 2


def test_wait_for_backend_raises_if_thread_exits():
    class DeadThread:
        def is_alive(self):
            return False

    with pytest.raises(RuntimeError):
        runtime.wait_for_backend(8000, thread=DeadThread(), timeout=5)


def test_choose_port_skips_occupied_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        assert runtime.port_available(busy_port) is False
        chosen = runtime.choose_port(busy_port, tries=8)
        assert chosen != busy_port
        assert 0 < chosen < 65536


def test_desktop_window_size_is_sensible():
    width, height, x, y = runtime.desktop_window_size()
    assert width >= 980 and height >= 640
    assert x >= 0 and y >= 0
"""原生 PyQt5 桌面客户端测试：音频重采样、HTTP 封装、主题、无 WebView 与窗口构造。"""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from desktop import audio, media_keys, session_client, theme  # noqa: E402
from desktop.window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(["earwhisper-test"])
    yield app


def test_resample_to_16k_and_pcm16():
    # 48kHz 0.04s 正弦波 -> 16kHz 640 样本
    t = np.arange(1920, dtype=np.float32) / 48000.0
    tone = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    out = audio._resample_to_16k(tone, 48000)
    assert out.dtype == np.float32
    assert 635 <= out.size <= 645
    fitted = audio._fit_chunk(out)
    assert fitted.size == audio.CHUNK_SAMPLES
    pcm = audio._to_pcm16(fitted)
    assert len(pcm) == audio.CHUNK_BYTES
    # 相同采样率直接返回
    same = audio._resample_to_16k(tone, 16000)
    assert same.size == tone.size


def test_resample_preserves_silence():
    silent = np.zeros(1024, dtype=np.float32)
    out = audio._resample_to_16k(silent, 44100)
    assert out.size > 300
    assert float(np.max(np.abs(out))) < 1e-4


def test_api_client_requests_and_close():
    calls = []

    class FakeResp:
        status_code = 200
        ok = True
        headers = {"content-type": "application/json"}
        content = b'{"ok": true}'
        text = ""

        def json(self):
            return {"ok": True, "scripts": [{"id": "a", "title": "测试稿"}], "script": {"id": "a"}}

    def fake_request(self, method, url, **kwargs):
        calls.append((method, url, kwargs))
        return FakeResp()

    with mock.patch.object(session_client.requests.Session, "request", fake_request):
        client = session_client.ApiClient(8011)
        scripts = client.list_scripts()
        assert scripts == [{"id": "a", "title": "测试稿"}]
        script = client.get_script("a b")
        assert script["id"] == "a"
        assert client.delete_script("a") is True
        assert calls[0][0] == "GET" and calls[0][1].endswith("/api/scripts")
        assert calls[1][1].endswith("/api/scripts/a%20b")
        assert calls[2][0] == "DELETE"
        client.close()


def test_session_client_requires_script_before_send(qapp):
    ws = session_client.SessionClient(8011)
    assert ws.script_id == ""
    assert ws.send_json({"type": "ping"}) is False
    assert ws.send_audio(b"\x00\x01") is False
    ws.stop()


def test_native_modules_have_no_webview():
    root = Path(__file__).resolve().parent.parent / "desktop"
    forbidden = ("pywebview", "QWebEngineView", "QtWebEngine", "webview.create_window")
    for name in ("main.py", "window.py", "dialogs.py", "theme.py", "audio.py", "session_client.py", "media_keys.py"):
        text = (root / name).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{name} 不应包含 {token}"


def test_theme_qss_generation(qapp):
    qss = theme.QSS
    assert theme.ACCENT == "#d76038"
    assert "QMainWindow" in qss and "QFrame#Card" in qss and "QFrame#CueItem" in qss
    theme.apply_theme(qapp)
    assert qapp.styleSheet() == qss


def test_main_window_constructs_native_widgets(qapp, tmp_path: Path):
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    try:
        assert window.windowTitle()
        assert window.ws is not None and window.api is not None
        assert window.minimumWidth() >= 1100
        # 标题栏、提示词列表、右侧卡片均为原生控件
        assert window.cue_items == []
        assert window.whisper_text is not None
        assert window.heard_text is not None
    finally:
        window.close()


def test_media_key_mapping():
    assert media_keys.action_for_vk(0xB3) == "toggle"
    assert media_keys.action_for_vk(0xB2) == "pause"
    assert media_keys.action_for_vk(0xB0) == "play"
    assert media_keys.action_for_vk(0xB1) == "pause"
    assert media_keys.action_for_vk(0x20) is None
    assert media_keys.action_for_appcommand(14) == "toggle"
    assert media_keys.action_for_appcommand(11) is None


def test_media_key_listener_start_stop(qapp):
    listener = media_keys.MediaKeyListener()
    started = listener.start()
    if media_keys.IS_WINDOWS:
        assert started is True
        assert listener.hook_installed is True
    listener.set_enabled(True)
    assert listener.enabled is True
    assert listener.exclusive_mode is True
    listener.set_enabled(False)
    assert listener.exclusive_mode is False
    listener.stop()
    assert listener.hook_installed is False


def test_window_countdown_voice_sequence_discards_stale(qapp, tmp_path: Path):
    """倒计时每拍只播放最新数字：上一拍晚到的音频必须丢弃，且当前拍优先请求 TTS。"""
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    calls = []

    class _Api:
        def tts_say(self, text, voice="xiaoya", speed=0, priority=0):
            calls.append((text, priority))
            return {"ok": True, "audio_url": f"/api/audio/{text}.wav"}

        def fetch_audio(self, url):
            return str(url)

    class _Player:
        def __init__(self):
            self.playing = False
            self.current_id = ""
            self.played = []
            self.stops = 0

        def stop(self):
            self.stops += 1
            self.playing = False
            self.current_id = ""

        def play_wav_bytes(self, data, item_id):
            self.played.append(data)
            self.playing = True
            self.current_id = item_id
            return True

    pending = []
    actions = []
    window.connected = True
    window.api = _Api()
    window.player = _Player()
    window.config["scene_mode"] = "speech"
    window.config["voice"] = "xiaoya"
    window._run = lambda fn, on_ok, on_err=None: pending.append((fn, on_ok))
    try:
        window._begin_countdown(2, lambda: actions.append("start"))
        assert window._countdown_left == 2 and window._countdown_timer.isActive()
        assert len(pending) == 1
        # 第 2 秒（"二"）
        second_fn, second_ok = pending[-1]
        second_data = second_fn()
        assert calls[-1] == ("二", -2)
        # 推进到第 1 秒（"一"），触发新请求并停掉上一拍
        window._on_countdown_tick()
        assert window._countdown_left == 1 and len(pending) == 2
        first_fn, first_ok = pending[-1]
        first_data = first_fn()
        assert calls[-1] == ("一", -2)
        # 新的"一"先到并播放，随后旧的"二"才回来：旧音频必须被 seq 丢弃
        first_ok(first_data)
        assert window.player.played == ["/api/audio/一.wav"]
        second_ok(second_data)
        assert window.player.played == ["/api/audio/一.wav"]
        # 倒计时归零：播放"开始"并执行启动动作
        window._on_countdown_tick()
        assert window._countdown_left == 0 and actions == ["start"]
        start_fn, start_ok = pending[-1]
        start_data = start_fn()
        assert calls[-1] == ("开始", -2)
        start_ok(start_data)
        assert window.player.played[-1] == "/api/audio/开始.wav"
        # 预热队列使用低优先级，且不晚于倒计时启动后触发
        pending.clear()
        window._on_countdown_warm_timeout()
        assert pending == []  # 已结束不再预热
    finally:
        window._cancel_countdown(silent=True)
        window.close()


def test_window_media_key_pauses_and_resumes(qapp, tmp_path: Path):
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    calls = []
    window.pause_session = lambda: (calls.append("pause"), window.session.update({"paused": True}))[0]
    window.resume_session = lambda: (calls.append("resume"), window.session.update({"paused": False}))[0]
    try:
        window._apply_ui_patch({"start_countdown": 99})
        assert window.ui_prefs["start_countdown"] == 10
        window._apply_ui_patch({"start_countdown": -3})
        assert window.ui_prefs["start_countdown"] == 0
        # 未开始时不响应媒体键
        window._on_media_key("toggle")
        assert calls == []
        window.connected = True
        window.session.update({"started": True, "finished": False, "paused": False})
        window._last_media_key_at = 0.0
        window._on_media_key("toggle")
        assert calls == ["pause"]
        assert window.session["paused"] is True
        window._last_media_key_at = 0.0
        window._on_media_key("toggle")
        assert calls == ["pause", "resume"]
        assert window.session["paused"] is False
        # 会话结束后不响应
        window.session["finished"] = True
        window._last_media_key_at = 0.0
        window._on_media_key("pause")
        assert calls == ["pause", "resume"]
    finally:
        window.close()


def test_window_shortcuts_include_defense_toggle(qapp, tmp_path: Path):
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    try:
        sequences = {s.key().toString() for s in window._shortcuts}
        assert "D" in sequences
        assert "B" in sequences
        window.config["scene_mode"] = "speech"
        window.switch_defense_scene()
        assert window.config["scene_mode"] == "defense"
        window.switch_defense_scene()
        assert window.config["scene_mode"] == "speech"
    finally:
        window.close()


def test_defense_recording_keeps_mic_on_finish_and_media_key(qapp, tmp_path: Path):
    """答辩汇报结束进入提问/点评时不能关麦；耳机键也不能中断答辩录音。"""
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    window.mic = mock.MagicMock()
    window.player = mock.MagicMock()
    window.ws = mock.MagicMock()
    window.ws.send_json.return_value = True
    window._maybe_show_summary = lambda *a, **k: None
    window.connected = True
    window.config["scene_mode"] = "defense"
    window._defense_attached = True
    window._defense_phase = "presentation"
    window.session.update({"started": True, "finished": False, "paused": False})
    pause_calls = []
    window.pause_session = lambda: pause_calls.append("pause")
    try:
        # 脚本结束的 align / session_state 不得停止答辩录音麦克风
        window._apply_align({"finished": True})
        assert window.session["finished"] is True
        window.mic.stop.assert_not_called()
        window._apply_state({"started": True, "finished": True, "scene_mode": "defense"})
        window.mic.stop.assert_not_called()
        # 答辩汇报阶段 Ctrl+Enter 与空格一致：进入答辩环节，而不是 stop
        window.session["finished"] = False
        window.finish_session()
        payload = window.ws.send_json.call_args[0][0]
        assert payload["type"] == "defense_session"
        assert payload["action"] == "phase" and payload["phase"] == "qa"
        window.mic.stop.assert_not_called()
        # 答辩录音期间耳机键不得暂停录音
        window._last_media_key_at = 0.0
        window._on_media_key("toggle")
        assert pause_calls == []
        # 非答辩场景结束时仍应正常关麦
        window._defense_attached = False
        window._apply_align({"finished": True})
        assert window.mic.stop.called
    finally:
        window.close()

def test_audio_prefers_physical_mic_over_virtual_default_and_falls_back(qapp, monkeypatch):
    """系统默认指向虚拟声卡时自动选物理麦克风；已保存的设备索引失效时自动回退。"""
    from types import SimpleNamespace
    from desktop import audio as audio_mod

    raw = [
        {"name": "Microsoft 声音映射器 - Input", "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "麦克风 (GVAUDIO)", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "麦克风 (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "扬声器 (Realtek(R) Audio)", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 44100.0},
    ]

    class _FakeStream:
        def __init__(self, device):
            self.device = device
            self.active = True

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

        def close(self):
            self.active = False

    class _FakeSD:
        default = SimpleNamespace(device=(1, 3))

        def __init__(self):
            self.opened = []

        def query_devices(self, device=None, kind=None):
            if device is None and kind is None:
                return raw
            if device is not None:
                idx = int(device)
                if idx < 0 or idx >= len(raw):
                    raise ValueError("Invalid device")
                return raw[idx]
            if kind == "input":
                return raw[1]
            return raw[3]

        def InputStream(self, device=None, **kwargs):
            idx = 1 if device is None else int(device)
            if idx < 0 or idx >= len(raw) or int(raw[idx].get("max_input_channels") or 0) <= 0:
                raise ValueError("Invalid input device")
            self.opened.append(idx)
            return _FakeStream(idx)

    fake = _FakeSD()
    monkeypatch.setattr(audio_mod, "sd", fake)
    info = audio_mod.list_audio_devices()
    assert [e["index"] for e in info["inputs"]] == [1, 2]
    assert info["default_input"] == 2  # 跳过虚拟 GVAUDIO，选择真实麦克风

    mic = audio_mod.MicCapture()
    assert mic.start(None) is True
    assert mic.device_index == 2 and "Realtek" in mic.device_name
    assert fake.opened[-1] == 2
    mic.stop()

    # 旧版本保存的虚拟声卡（GVAUDIO）也自动让位给物理麦克风，并标记发生了回退
    assert mic.start(1) is True
    assert mic.device_index == 2 and mic.used_fallback is True
    mic.stop()

    # 明确选择物理麦克风时按所选打开
    assert mic.start(2) is True
    assert mic.device_index == 2 and "Realtek" in mic.device_name and mic.used_fallback is False
    mic.stop()

    # 保存的索引失效（设备换了）时不再直接报错，自动回退到首选物理麦克风
    assert mic.start(999) is True
    assert mic.device_index == 2 and mic.used_fallback is True
    mic.stop()

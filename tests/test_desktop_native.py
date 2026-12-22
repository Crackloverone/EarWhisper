"""原生 PyQt5 桌面客户端测试：音频重采样、HTTP 封装、主题、无 WebView 与窗口构造。"""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QLabel  # noqa: E402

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
    # 运行时界面缩放：放大阅读内容字号（提词舞台/耳返/稿件列表等），顶栏与按钮保持固定尺寸
    scaled = theme.build_qss(1.1)
    assert theme.build_qss(1.0) == qss
    assert "font-size: 31px" in scaled  # StageCurText 28px * 1.1 ≈ 31px
    assert "font-size: 21px" in scaled  # WhisperText 19px * 1.1 ≈ 21px
    assert "border-bottom: 1px solid" in scaled
    theme.apply_theme(qapp, 1.1)
    assert qapp.styleSheet() == scaled
    probe = QLabel("x")
    probe.setObjectName("StageCurText")
    probe.show()
    qapp.processEvents()
    assert probe.font().pixelSize() == 31  # QSS 必须真实生效（整数 px 才能被 Qt 解析）
    probe.close()
    theme.apply_theme(qapp)


def test_desktop_echo_suppressor_blocks_bleed_without_swallowing_user(qapp):
    """无回声（耳机）原样透传；扬声器回声被自适应抵消，同时保留讲者语音。"""
    from desktop.echo_guard import DesktopEchoSuppressor, _pcm_to_float

    sr, chunk = 16000, 640

    def speech_like(rng, n):
        x = rng.standard_normal(n).astype(np.float32)
        x = np.convolve(x, np.ones(8, dtype=np.float32) / 8, mode="same") * 0.35
        t = np.arange(n) / sr
        return (x * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t)) ** 2)).astype(np.float32)

    def rms(x):
        return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)

    def run(ref, mic):
        sup = DesktopEchoSuppressor()
        started, now = 100.0, 100.04
        outs, ins = [], []
        for i in range(0, len(mic) - chunk + 1, chunk):
            mc = mic[i:i + chunk]
            pcm = (np.clip(mc, -1, 1) * 32767).astype("<i2").tobytes()
            out = sup.process(pcm, now, (ref, started, True, "item"))
            outs.append(_pcm_to_float(out))
            ins.append(mc)
            now += 0.04
        return sup, np.concatenate(ins), np.concatenate(outs)

    rng = np.random.default_rng(7)
    ref = speech_like(rng, 2 * sr)
    user = speech_like(rng, 2 * sr) * 0.6

    # 1) 耳机/无回声场景：原样透传，不误锁、不吞讲者
    sup, inp, out = run(ref, user)
    assert sup._delay_samples is None
    assert np.allclose(out, inp, atol=1e-3)

    # 2) 扬声器漏音：检测到回声后显著衰减；讲者同时说话仍保留语音
    delay = int(0.11 * sr)
    echo = np.concatenate([np.zeros(delay, dtype=np.float32), ref[: len(ref) - delay]]) * 0.75
    echo = echo.astype(np.float32)
    sup2, inp2, out2 = run(ref, echo)
    assert sup2._delay_samples == delay
    late = slice(len(inp2) // 2, len(inp2))
    reduction = 20.0 * np.log10(rms(inp2[late]) / rms(out2[late]))
    assert reduction > 8.0

    mixed = (echo + user).astype(np.float32)
    sup3, inp3, out3 = run(ref, mixed)
    assert rms(out3) < rms(inp3)
    assert rms(out3) > rms(user) * 0.5


def test_desktop_ui_zoom_controls(qapp, tmp_path: Path):
    """主界面提供 A-/A+/重置缩放、快捷键与持久化，缩放实时作用于阅读字号且不破坏固定布局。"""
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    try:
        assert window._ui_scale == 1.0
        assert window.zoom_label_btn.text() == "100%"
        base_qss = qapp.styleSheet()
        window.zoom_in()
        assert window._ui_scale == pytest.approx(1.1)
        assert window.zoom_label_btn.text() == "110%"
        assert window.ui_prefs["ui_scale"] == pytest.approx(1.1)
        assert window.header_bar.maximumHeight() == 64  # 顶栏布局不随阅读字号缩放
        assert window._font_px(28) == 31 and window._font_px(19) == 21
        assert qapp.styleSheet() != base_qss
        assert "font-size: 31px" in qapp.styleSheet()  # StageCurText 28px * 1.1 ≈ 31px
        window.zoom_out()
        window.zoom_out()
        assert window._ui_scale == pytest.approx(0.9)
        window.reset_zoom()
        assert window._ui_scale == pytest.approx(1.0)
        assert qapp.styleSheet() == base_qss
        window.set_ui_scale(5.0)
        assert window._ui_scale == pytest.approx(2.0)
        assert "font-size: 56px" in qapp.styleSheet()  # StageCurText 28px * 2.0
        window.zoom_in()
        assert window._ui_scale == pytest.approx(2.0)
        window.set_ui_scale(0.1)
        assert window._ui_scale == pytest.approx(0.8)
        window.zoom_out()
        assert window._ui_scale == pytest.approx(0.8)
        keys = {sc.key().toString() for sc in window._shortcuts}
        assert "Ctrl+=" in keys and "Ctrl+-" in keys and "Ctrl+0" in keys
        # 缩放比例落盘，重启后能恢复
        window.set_ui_scale(1.2)
        saved = window.settings_path.read_text(encoding="utf-8")
        assert '"ui_scale": 1.2' in saved
    finally:
        window.set_ui_scale(1.0, save=False)
        window.close()
        theme.apply_theme(qapp)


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


def test_scene_switch_auto_ends_active_speech_and_defense(qapp, tmp_path: Path):
    """在任意场景进行中切换到另一场景时，自动结束原场景并干净切入新场景。"""
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    window.mic = mock.MagicMock()
    window.player = mock.MagicMock()
    window.ws = mock.MagicMock()
    window.ws.send_json.return_value = True
    window.connected = True
    try:
        # 1) 演讲进行中切到背诵 -> 自动发送 stop(reset=True) 并停麦
        window.config["scene_mode"] = "speech"
        window.session.update({"started": True, "finished": False, "paused": False})
        window.switch_scene()
        assert window.config["scene_mode"] == "recite"
        assert window.session["started"] is False
        assert window.session["finished"] is False
        sent = [c[0][0] for c in window.ws.send_json.call_args_list]
        assert any(m.get("type") == "stop" and m.get("reset") is True for m in sent)
        assert window.mic.stop.called

        # 2) 答辩录制进行中切到演讲 -> 自动发送 defense_session(end, reset=True) 并停麦
        window.ws.send_json.reset_mock()
        window.mic.stop.reset_mock()
        window.config["scene_mode"] = "defense"
        window._defense_attached = True
        window._defense_phase = "presentation"
        window.session.update({"started": True, "finished": False, "paused": False})
        window.switch_defense_scene()
        assert window.config["scene_mode"] == "speech"
        assert window._defense_attached is False
        assert window.session["started"] is False
        sent2 = [c[0][0] for c in window.ws.send_json.call_args_list]
        assert any(
            m.get("type") == "defense_session" and m.get("action") == "end" and m.get("reset") is True
            for m in sent2
        )
        assert window.mic.stop.called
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


def test_audio_output_avoids_virtual_default_and_appcommand_actions(qapp, monkeypatch):
    """默认输出指向 GVAUDIO 虚拟声卡时自动跳过并选物理输出；WM_APPCOMMAND 覆盖 PLAY/PAUSE/STOP。"""
    from types import SimpleNamespace
    from desktop import audio as audio_mod
    from desktop.media_keys import (
        APPCOMMAND_MEDIA_PAUSE,
        APPCOMMAND_MEDIA_PLAY,
        APPCOMMAND_MEDIA_PLAY_PAUSE,
        APPCOMMAND_MEDIA_STOP,
        action_for_appcommand,
    )

    assert action_for_appcommand(APPCOMMAND_MEDIA_PLAY_PAUSE) == "toggle"
    assert action_for_appcommand(APPCOMMAND_MEDIA_PLAY) == "play"
    assert action_for_appcommand(APPCOMMAND_MEDIA_PAUSE) == "pause"
    assert action_for_appcommand(APPCOMMAND_MEDIA_STOP) == "pause"

    raw = [
        {"name": "Microsoft 声音映射器 - Output", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "扬声器 (GVAUDIO)", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "耳机 (Realtek(R) Audio)", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
    ]

    class _FakeSD:
        default = SimpleNamespace(device=(0, 1))

        def query_devices(self, device=None, kind=None):
            return raw if device is None else raw[int(device)]

    monkeypatch.setattr(audio_mod, "sd", _FakeSD())
    info = audio_mod.list_audio_devices()
    assert [e["index"] for e in info["outputs"]] == [1, 2]
    assert info["default_output"] == 2  # 自动避开 GVAUDIO 虚拟声卡
    assert audio_mod._output_candidates(None)[0] == 2

    player = audio_mod.SoundPlayer()
    player.set_options(device=2)
    assert player.device == 2
    player.set_options(device=None)
    assert player.device is None

    # 播放器向回声抑制模块暴露当前音频的 16k 参考波形与播放时间
    assert player.playback_reference() is None
    ref = np.zeros(1600, dtype=np.float32)
    player._ref_mono = ref
    player._ref_started_at = 12.5
    player._ref_playing = True
    player._ref_item_id = "w1"
    got = player.playback_reference()
    assert got is not None
    assert got[0] is ref and got[1] == pytest.approx(12.5) and got[2] is True and got[3] == "w1"
    player.stop()
    assert player.playback_reference()[2] is False


def test_desktop_echo_guard_and_realtime_settings(qapp, tmp_path: Path):
    """播报期间不再整段静音麦克风：无回声时原音透传，随讲停止/录音不丢失；设置实时生效。"""
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    window.mic = mock.MagicMock()
    window.mic.running = False
    window.ws = mock.MagicMock()
    window.ws.send_json.return_value = True
    window.connected = True
    window.session.update({"started": True, "finished": False, "paused": False})
    pcm = b"\x20\x10" * 320
    try:
        # 1) 播报期间与 300ms 尾音期内，真实麦克风 PCM 必须继续送往识别后端（不得整段静音）
        window.player._playing = True
        window._on_mic_chunk(pcm)
        sent = window.ws.send_audio.call_args[0][0]
        assert sent == pcm

        window.player._playing = False
        window._on_player_finished("w1")
        window.ws.send_audio.reset_mock()
        window._on_mic_chunk(pcm)
        assert window.ws.send_audio.call_args[0][0] == pcm

        # 播报期间麦克风电平表也保持真实反馈，不再被强制压成 0
        window.player._playing = True
        window._on_mic_level(0.72)
        assert window._mic_level == pytest.approx(0.72)

        # 尾音保护期过后恢复真实收音
        window.player._playing = False
        window._echo_guard_until = 0.0
        window.ws.send_audio.reset_mock()
        window._on_mic_chunk(pcm)
        assert window.ws.send_audio.call_args[0][0] == pcm

        # 2) 设置中修改 recite_veil 即使之前手动点过「显示稿件」也要实时生效
        window.config["scene_mode"] = "recite"
        window._veil_visible = False
        window._veil_custom = True
        window.ui_prefs["recite_veil"] = False
        window._apply_ui_patch({"recite_veil": True})
        assert window._veil_custom is False
        assert window._veil_visible is True
        assert window.stage_stack.currentIndex() == 1
        assert window.veil_toggle_btn.text() == "显示稿件"

        # 3) 修改 output_device 不应无故重启麦克风，且立即更新 player.device
        window.mic.running = True
        window.mic.stop.reset_mock()
        window._apply_ui_patch({"output_device": 3})
        assert window.player.device == 3
        window.mic.stop.assert_not_called()

        # 4) 修改 threshold / hint_mode / speaker_enabled 立即同步到 WS 与界面
        window.ws.send_json.reset_mock()
        window._apply_config_patch({"threshold": 2.4, "hint_mode": "fixed", "hint_chars": 12, "speaker_enabled": False, "recite_reminder_mode": "active"})
        assert window.config["threshold"] == 2.4
        assert window.config["hint_mode"] == "fixed"
        assert window.config["hint_chars"] == 12
        assert window.config["speaker_enabled"] is False
        assert window.config["recite_reminder_mode"] == "active"
        cfg_sent = window.ws.send_json.call_args[0][0]
        assert cfg_sent["type"] == "config"
        assert cfg_sent["config"]["threshold"] == 2.4
        assert cfg_sent["config"]["hint_mode"] == "fixed"
        assert cfg_sent["config"]["speaker_enabled"] is False
        assert cfg_sent["config"]["recite_reminder_mode"] == "active"
    finally:
        window.close()


def test_desktop_empty_default_and_independent_scene_scripts(qapp, tmp_path: Path):
    """进入桌面端默认无稿件；演讲 / 背诵 / 答辩三个场景各自保存独立稿件，切换互不覆盖。"""
    window = MainWindow(port=9, layout={"data_dir": str(tmp_path)}, health={})
    window.ws = mock.MagicMock()
    window.ws.send_json.return_value = True
    s_speech = {"id": "sc-speech", "title": "英文演讲稿", "scene": "演讲", "source": "sample", "language": "en", "total_chars": 10, "cues": [{"index": 0, "paragraph": 0, "text": "Hello world.", "norm": "helloworld", "char_start": 0, "char_end": 10}]}
    s_recite = {"id": "sc-recite", "title": "马原背诵稿", "scene": "背诵", "source": "custom", "language": "zh", "total_chars": 8, "cues": [{"index": 0, "paragraph": 0, "text": "实践是检验真理。", "norm": "实践是检验真理", "char_start": 0, "char_end": 7}]}
    s_defense = {"id": "sc-defense", "title": "答辩汇报稿", "scene": "答辩", "source": "sample", "language": "zh", "total_chars": 8, "cues": [{"index": 0, "paragraph": 0, "text": "各位老师好。", "norm": "各位老师好", "char_start": 0, "char_end": 5}]}
    try:
        # 1) 默认无稿件
        assert window.script is None
        window._clear_loaded_script(save_to_scene=False, disconnect_ws=False)
        assert window.script is None
        assert window.script_combo.currentData() == ""

        # 2) 演讲模式选入 s_speech
        window.config["scene_mode"] = "speech"
        window._apply_loaded_script(s_speech)
        assert window.script["id"] == "sc-speech"

        # 3) 切到背诵模式：默认还是空的，再选入 s_recite
        window._apply_config_patch({"scene_mode": "recite"})
        assert window.script is None
        window._apply_loaded_script(s_recite)
        assert window.script["id"] == "sc-recite"

        # 4) 切到答辩模式：默认还是空的，再选入 s_defense
        window._apply_config_patch({"scene_mode": "defense"})
        assert window.script is None
        window._apply_loaded_script(s_defense)
        assert window.script["id"] == "sc-defense"

        # 5) 三个场景来回切换，各自独立恢复对应稿件
        window._apply_config_patch({"scene_mode": "speech"})
        assert window.script["id"] == "sc-speech"
        window._apply_config_patch({"scene_mode": "recite"})
        assert window.script["id"] == "sc-recite"
        window._apply_config_patch({"scene_mode": "defense"})
        assert window.script["id"] == "sc-defense"
    finally:
        window.close()

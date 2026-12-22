"""HTTP API 与 WebSocket 协议测试（不启动真实模型，用轻量替身）。"""
import time

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.app import app
from backend.storage import ScriptStore
from conftest import DummyEngine, DummyLLM, DummyTTS


@pytest.fixture()
def client(tmp_path):
    app.state.store = ScriptStore(tmp_path / "scripts.json")
    app.state.engine = DummyEngine()
    app.state.tts = DummyTTS()
    app.state.llm = DummyLLM(delay=0.01)
    app.state.started_at = time.time()
    return TestClient(app)


def test_samples_and_index(client):
    r = client.get("/api/samples")
    assert r.status_code == 200
    ids = [s["id"] for s in r.json()["samples"]]
    assert "sample-defense" in ids and "sample-wedding" in ids
    assert "sample-recitation" in ids

    home = client.get("/")
    assert home.status_code == 200
    assert "<div id=\"root\"" in home.text or "<div id='root'" in home.text

    missing = client.get("/api/does-not-exist")
    assert missing.status_code == 404


def test_health_shape(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["defaults"]["threshold"] >= 1.0
    assert "asr" in data["models"] and "tts" in data["models"] and "llm" in data["models"]
    assert data["commands"][0]["label"] == "跳过"
    assert data["defaults"]["scene_mode"] in ("speech", "recite")
    features = data["models"]["features"]
    assert features["recite_mode"] is True
    assert features["voice_assistant"] is True
    assert features["wake_word"] == "小爱同学"


def test_script_crud_and_sample_protection(client):
    r = client.post("/api/scripts", json={"title": "我的答辩", "scene": "答辩", "text": "各位老师好，我是今天的汇报人。今天我将介绍一套全新的系统。"})
    assert r.status_code == 200
    script = r.json()["script"]
    sid = script["id"]
    assert script["source"] == "custom"
    assert len(script["cues"]) >= 2
    assert script["cues"][0]["text"] == "各位老师好，我是今天的汇报人。"

    got = client.get(f"/api/scripts/{sid}")
    assert got.status_code == 200
    assert got.json()["script"]["id"] == sid

    listed = client.get("/api/scripts").json()["scripts"]
    assert any(s["id"] == sid for s in listed)

    upd = client.put(f"/api/scripts/{sid}", json={"title": "改过的标题", "text": "第一句改了。第二句也改了。"})
    assert upd.status_code == 200
    updated = upd.json()["script"]
    assert updated["title"] == "改过的标题"
    assert [c["text"] for c in updated["cues"]] == ["第一句改了。", "第二句也改了。"]
    assert updated["created_at"] == script["created_at"]

    assert client.delete(f"/api/scripts/{sid}").status_code == 200
    assert client.get(f"/api/scripts/{sid}").status_code == 404
    assert client.delete(f"/api/scripts/{sid}").status_code == 404


def test_script_validation(client):
    assert client.post("/api/scripts", json={"title": "空", "text": "   "}).status_code == 400
    assert client.post("/api/scripts", json={"title": "纯标点", "text": "，。！？……"}).status_code == 400
    assert client.get("/api/scripts/not-exist").status_code == 404
    assert client.put("/api/scripts/not-exist", json={"text": "内容"}).status_code == 404


def test_script_creation_preserves_manual_cue_segments(client):
    response = client.post("/api/scripts", json={
        "title": "手动分段",
        "text": "各位老师好，欢迎参加今天的汇报。我们先介绍项目背景。",
        "cue_segments": ["各位老师好，", "欢迎参加今天的汇报。我们先介绍", "项目背景。"],
    })
    assert response.status_code == 200
    assert [cue["text"] for cue in response.json()["script"]["cues"]] == [
        "各位老师好，", "欢迎参加今天的汇报。我们先介绍", "项目背景。"
    ]

    mismatch = client.post("/api/scripts", json={
        "text": "正文内容足够长，应该正常识别。",
        "cue_segments": ["这里换成了别的内容。"],
    })
    assert mismatch.status_code == 400


def test_builtin_sample_accessible_but_readonly(client):
    r = client.get("/api/scripts/sample-defense")
    assert r.status_code == 200
    assert len(r.json()["script"]["cues"]) == 7

    put = client.put("/api/scripts/sample-defense", json={"title": "不该能改"})
    assert put.status_code == 404
    assert client.delete("/api/scripts/sample-defense").status_code == 404


def test_ws_ping_start_and_sim_whisper(client):
    with client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        init = ws.receive_json()
        assert init["type"] == "session_state"
        assert init["started"] is False
        assert len(init["cues"]) == 7

        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"

        ws.send_json({"type": "start", "config": {"threshold": 1.2, "llm_mode": "script", "repeat_limit": 1}})
        started = None
        deadline = time.time() + 2
        while time.time() < deadline:
            m = ws.receive_json()
            if m.get("type") == "session_state" and m.get("started") is True:
                started = m
                break
        assert started is not None
        assert started["config"]["threshold"] == 1.2

        ws.send_json({"type": "sim", "text": "各位老师好我是今天的答辩人", "final": True, "settle": True})
        whisper = None
        state_after = None
        deadline = time.time() + 4.5
        while time.time() < deadline:
            m = ws.receive_json()
            if m.get("type") == "whisper":
                whisper = m
                break
            if m.get("type") == "session_state":
                state_after = m
        assert whisper is not None
        assert whisper["text"] == "今天我答辩的题目是《基于深度学习的智能耳返提词系统》。"
        assert whisper["event"]["kind"] == "whisper"
        assert whisper["stats"]["whisper_count"] == 1
        assert 1.2 <= whisper["stall_seconds"] <= 2.5
        assert whisper["decision_ms"] < 1500

        # 跳稿消息带 event + stats；旧耳语在随后的会话状态里被清空
        ws.send_json({"type": "sim", "text": "现有的屏幕提词器需要一直盯着屏幕眼神会飘", "final": True, "settle": True})
        jump_align = None
        latest_state = None
        deadline = time.time() + 2
        while time.time() < deadline:
            m = ws.receive_json()
            if m.get("type") == "align" and m.get("jump") == "skip":
                jump_align = m
            elif m.get("type") == "session_state":
                latest_state = m
            if jump_align and latest_state and latest_state.get("align", {}).get("cue_index", 0) >= 3:
                break
        assert jump_align is not None
        assert jump_align["cue_index"] == 3
        assert jump_align["event"]["kind"] == "skip"
        assert jump_align["stats"]["jump_count"] == 1
        assert latest_state is not None
        assert latest_state["last_whisper"] is None

        ws.send_json({"type": "hold", "on": True})
        deadline = time.time() + 1.5
        held = None
        while time.time() < deadline:
            m = ws.receive_json()
            if m.get("type") == "session_state" and m.get("holding") is True:
                held = m
                break
        assert held is not None

        ws.send_json({"type": "stop"})
        deadline = time.time() + 2
        finished = None
        while time.time() < deadline:
            m = ws.receive_json()
            if m.get("type") == "session_state" and m.get("finished") is True:
                finished = m
                break
        assert finished is not None


def test_ws_unknown_message_returns_error(client):
    with client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        init = ws.receive_json()
        assert init["type"] == "session_state"
        ws.send_json({"type": "no-such-command"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "未知" in err["message"]


def test_ws_defense_end_phrase_auto_enters_qa(client, tmp_path):
    from backend.defense import DefenseSessionManager

    old_mgr = getattr(app.state, "defense_mgr", None)
    old_recorders = dict(getattr(app.state, "recorders", {}) or {})
    old_offline = getattr(app.state, "offline", None)

    class _Offline:
        def capability(self):
            return {"available": False}

    app.state.defense_mgr = DefenseSessionManager(tmp_path / "defense")
    app.state.offline = _Offline()
    app.state.recorders = {}
    try:
        with client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
            assert ws.receive_json()["type"] == "session_state"
            ws.send_json({
                "type": "defense_session", "action": "start",
                "title": "自动进入答辩测试", "recording_enabled": False, "consent_ok": True,
            })
            started = None
            auto = None
            deadline = time.time() + 4
            while time.time() < deadline and auto is None:
                m = ws.receive_json()
                if m.get("type") == "defense_state" and m.get("phase") == "presentation":
                    started = m
                    # 答辩汇报阶段实时修改耳语触发秒数应立即生效，且不允许借 config 改掉 scene_mode
                    ws.send_json({"type": "config", "config": {"threshold": 1.3, "scene_mode": "speech"}})
                    cfg_applied = False
                    cfg_deadline = time.time() + 2
                    while time.time() < cfg_deadline:
                        cm = ws.receive_json()
                        if cm.get("type") == "session_state" and cm.get("config", {}).get("threshold") == 1.3:
                            assert cm.get("scene_mode") == "defense"
                            cfg_applied = True
                            break
                    assert cfg_applied is True
                    ws.send_json({"type": "sim", "text": "各位老师，我的演讲到此结束，谢谢！", "final": True})
                elif m.get("type") == "defense_state" and m.get("phase") == "qa":
                    auto = m
            assert started is not None
            assert auto is not None and auto.get("auto") is True and auto.get("reason") == "end_phrase"
            assert "我的演讲到此结束" in str(auto.get("message") or "")
            ws.send_json({"type": "defense_session", "action": "end"})
            ended = None
            deadline = time.time() + 3
            while time.time() < deadline:
                m = ws.receive_json()
                if m.get("type") == "defense_state" and m.get("ended") is True:
                    ended = m
                    break
            assert ended is not None
    finally:
        app.state.defense_mgr = old_mgr
        app.state.offline = old_offline
        app.state.recorders = old_recorders


def test_ws_defense_end_phrase_detected_from_asr_partial_during_whisper(client, tmp_path):
    """提词播报期间只收到流式 partial（未静音收句）也应触发结束语并进入答辩问答。"""
    from backend.defense import DefenseSessionManager

    old_mgr = getattr(app.state, "defense_mgr", None)
    old_recorders = dict(getattr(app.state, "recorders", {}) or {})
    old_offline = getattr(app.state, "offline", None)

    class _Offline:
        def capability(self):
            return {"available": False}

    app.state.defense_mgr = DefenseSessionManager(tmp_path / "defense_partial")
    app.state.offline = _Offline()
    app.state.recorders = {}
    try:
        with client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
            assert ws.receive_json()["type"] == "session_state"
            ws.send_json({
                "type": "defense_session", "action": "start",
                "title": "播报中结束语测试", "recording_enabled": False, "consent_ok": True,
            })
            started = False
            whisper_seen = False
            auto = None
            deadline = time.time() + 6
            while time.time() < deadline and auto is None:
                m = ws.receive_json()
                if m.get("type") == "defense_state" and m.get("phase") == "presentation":
                    started = True
                elif m.get("type") == "whisper":
                    whisper_seen = True
                    # 模拟提词播报尚在进行时，用户说出结束语且 ASR 只产出 partial
                    ws.send_json({"type": "sim", "text": "我的演讲到此结束", "final": False})
                elif m.get("type") == "defense_state" and m.get("phase") == "qa":
                    auto = m
            assert started is True
            assert whisper_seen is True, "应已进入提词播报状态"
            assert auto is not None and auto.get("auto") is True and auto.get("reason") == "end_phrase"
            assert "我的演讲到此结束" in str(auto.get("message") or "")
            ws.send_json({"type": "defense_session", "action": "end"})
            deadline = time.time() + 3
            while time.time() < deadline:
                if ws.receive_json().get("ended") is True:
                    break
    finally:
        app.state.defense_mgr = old_mgr
        app.state.offline = old_offline
        app.state.recorders = old_recorders


def test_tts_say_endpoint_for_countdown(client):
    seen_priorities = []

    class _TTS(DummyTTS):
        async def ensure_async(self, text, voice="xiaoyu", speed=0, timeout=8.0, priority=0, lane="main"):
            seen_priorities.append(priority)
            return "/tmp/fake.wav"

        def url_for(self, text, voice="xiaoyu", speed=0):
            return "/api/audio/fake.wav"

    app.state.tts = _TTS()
    # 中文倒计时数字直接走内置标准普通话 WAV（零延迟、免单字失真）
    r_cd = client.get("/api/tts/say", params={"text": "三", "voice": "xiaoya", "priority": -2})
    assert r_cd.status_code == 200
    d_cd = r_cd.json()
    assert d_cd["ok"] is True and d_cd["audio_url"] == "/api/countdown/zh/3.wav" and d_cd["text"] == "三"
    assert client.get(d_cd["audio_url"]).status_code == 200
    # 其余短句与英文倒计时走本地 TTS 优先级队列
    r = client.get("/api/tts/say", params={"text": "3", "voice": "en_lessac", "priority": -2})
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True and data["audio_url"] == "/api/audio/fake.wav" and data["text"] == "3"
    assert seen_priorities == [-2]
    assert client.get("/api/tts/say", params={"text": "  "}).status_code == 400


def test_tts_cache_and_speaker_profile_endpoints(client, tmp_path):
    from backend.tts import TTSService

    tts = TTSService(audio_dir=tmp_path / "audio", max_cache_files=10, max_cache_mb=10, load_engines=False)
    (tmp_path / "audio" / "a1.wav").write_bytes(b"RIFF" + b"\x00" * 120)
    app.state.tts = tts

    r = client.get("/api/tts/cache")
    assert r.status_code == 200
    assert r.json()["cache"]["files"] == 1

    clr = client.delete("/api/tts/cache")
    assert clr.status_code == 200
    assert clr.json()["removed_files"] == 1
    assert clr.json()["cache"]["files"] == 0

    sp = client.get("/api/speaker/profile")
    assert sp.status_code == 200
    assert "profile" in sp.json()
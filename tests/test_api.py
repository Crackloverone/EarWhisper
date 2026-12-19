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


def test_semantic_lab_scores_current_and_next_sentence(client):
    class FakeSemantic:
        def score_texts(self, query, candidates):
            assert query == "突然卡壳"
            assert candidates == ["突然大脑一片空白。", "接下来介绍系统设计。"]
            return [0.73, 0.51]

        def status(self):
            return {"model": "fake-bge"}

    class FakeNli:
        def score_pair(self, premise, hypothesis):
            assert premise == "突然大脑一片空白。"
            assert hypothesis == "突然卡壳"
            return {
                "label": "entailment",
                "probabilities": {"contradiction": 0.02, "neutral": 0.18, "entailment": 0.80},
                "latency_ms": 14,
                "model": "fake-nli",
                "direction": "前提蕴含假设",
            }

    app.state.semantic = FakeSemantic()
    app.state.nli = FakeNli()
    response = client.post("/api/semantic-lab/score", json={
        "current_sentence": "突然大脑一片空白。",
        "spoken_text": "突然卡壳",
        "next_sentences": ["接下来介绍系统设计。"],
    })
    assert response.status_code == 200
    data = response.json()
    assert [row["score"] for row in data["scores"]] == [0.73, 0.51]
    assert [row["role"] for row in data["scores"]] == ["current", "next"]
    assert data["model"] == "fake-bge"
    assert data["nli"]["probabilities"]["entailment"] == 0.8
    assert data["nli"]["label"] == "entailment"


def test_semantic_lab_rejects_oversized_input(client):
    response = client.post("/api/semantic-lab/score", json={
        "current_sentence": "a" * 501,
        "spoken_text": "suddenly blank",
    })
    assert response.status_code == 422


def test_semantic_lab_llm_judgment(client):
    class FakeLLM:
        async def judge_cue_completion(self, current, spoken, provider, timeout_ms):
            assert current == "祝你们长长久久，一生幸福。"
            assert spoken == "祝你福如东海，寿比南山。"
            assert provider == "ollama"
            assert timeout_ms == 7000
            return {"completed": True, "reason": "两句表达相同祝福", "provider": "ollama", "model": "fake", "latency_ms": 12}

    app.state.llm = FakeLLM()
    response = client.post("/api/semantic-lab/judge", json={
        "current_sentence": "祝你们长长久久，一生幸福。",
        "spoken_text": "祝你福如东海，寿比南山。",
        "provider": "ollama",
        "timeout_ms": 7000,
    })
    assert response.status_code == 200
    assert response.json()["completed"] is True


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
    assert len(r.json()["script"]["cues"]) == 10

    put = client.put("/api/scripts/sample-defense", json={"title": "不该能改"})
    assert put.status_code == 404
    assert client.delete("/api/scripts/sample-defense").status_code == 404


def test_ws_ping_start_and_sim_whisper(client):
    with client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        init = ws.receive_json()
        assert init["type"] == "session_state"
        assert init["started"] is False
        assert len(init["cues"]) == 10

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
            if jump_align and latest_state and latest_state.get("align", {}).get("cue_index", 0) >= 4:
                break
        assert jump_align is not None
        assert jump_align["cue_index"] == 4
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

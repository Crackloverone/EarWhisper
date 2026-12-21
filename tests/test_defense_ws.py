"""Defense Session 全链路 WS 集成测试（Round 4 Phase 5/6/7/8）。"""
import json
import struct
import time

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.app import app
from backend.defense import DefenseSessionManager
from backend.storage import ScriptStore
from conftest import DummyEngine, DummyLLM, DummyTTS


@pytest.fixture()
def defense_client(tmp_path):
    app.state.store = ScriptStore(tmp_path / "scripts.json")
    app.state.engine = DummyEngine()
    app.state.tts = DummyTTS()
    app.state.llm = DummyLLM(delay=0.01)
    app.state.semantic = None
    app.state.speaker = None
    app.state.started_at = time.time()
    app.state.defense_mgr = DefenseSessionManager(tmp_path)
    app.state.recorders = {}
    yield TestClient(app)
    for r in app.state.recorders.values():
        try:
            r.abort()
        except Exception:
            pass
    app.state.defense_mgr.close()


def _recv_until(ws, ptype, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            msg = ws.receive_json()
        except Exception:
            return None
        if msg.get("type") == ptype:
            return msg
    return None


def _ws_frame(ws, seq):
    """按帧协议发送：4 字节大端序号 + PCM16（320 样本）。"""
    ws.send_bytes((seq & 0xFFFFFFFF).to_bytes(4, "big")
                  + struct.pack("<" + "h" * 320, *([100] * 320)))


def test_defense_full_flow_with_recording(defense_client, tmp_path):
    seq = [0]
    with defense_client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        ws.send_json({"type": "start"})
        ws.send_json({"type": "defense_session", "action": "start",
                      "recording_enabled": True, "consent_ok": True, "title": "集成测试答辩"})
        ds = _recv_until(ws, "defense_state")
        assert ds is not None and ds.get("recording_enabled") is True
        sid = ds["session_id"]

        # 模拟 1 秒音频（20ms 帧 × 50）——录音旁路应完整接收
        for _ in range(50):
            _ws_frame(ws, seq[0]); seq[0] += 1
            time.sleep(0.005)

        # 阶段切换：陈述 → 问答 → 点评（录音不中断）
        ws.send_json({"type": "phase", "phase": "qa"})
        assert (_recv_until(ws, "phase") or {}).get("phase") == "qa"
        ws.send_json({"type": "phase", "phase": "feedback"})
        assert (_recv_until(ws, "phase") or {}).get("phase") == "feedback"
        ws.send_json({"type": "phase", "phase": "presentation"})
        _recv_until(ws, "phase")

        # 结束答辩
        ws.send_json({"type": "defense_session", "action": "end"})
        end = _recv_until(ws, "defense_state", timeout=5.0)
        assert end is not None and end.get("ended") is True
        assert end["recording_status"]["status"] == "completed"
        assert end["duration_ms"] >= 950

    # 持久化校验
    s = app.state.defense_mgr.get_session(sid)
    assert s is not None
    assert s["session_status"] == "completed"
    assert s["recording_status"] == "completed"
    assert s["script_id"] == "sample-defense"
    assert s["offline_status"] == "not_requested"
    phases = [p["phase"] for p in app.state.defense_mgr.list_phases(sid)]
    assert phases == ["presentation", "qa", "feedback", "presentation", "finished"]
    wav = tmp_path / "defense" / sid / "recording.wav"
    assert wav.exists()
    manifest = json.loads((tmp_path / "defense" / sid / "manifest.json").read_text("utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["total_samples"] == 16000
    assert manifest["gaps"] == []

    # REST 接口
    r = defense_client.get("/api/defense/sessions")
    assert any(x["session_id"] == sid for x in r.json()["sessions"])
    r = defense_client.get(f"/api/defense/sessions/{sid}/events")
    # 本测试流程无耳语/播放事件：事件表至少含 attach/defense_end
    types = [e["event_type"] for e in r.json()["events"]]
    assert "session_attach" in types and "defense_end" in types
    r = defense_client.get(f"/api/defense/sessions/{sid}/audio")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")


def test_defense_without_consent_no_recording(defense_client):
    with defense_client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        ws.send_json({"type": "start"})
        ws.send_json({"type": "defense_session", "action": "start",
                      "recording_enabled": True, "consent_ok": False})   # 未授权
        ds = _recv_until(ws, "defense_state")
        assert ds is not None and ds.get("recording_enabled") is False
        ws.send_json({"type": "defense_session", "action": "end"})
        end = _recv_until(ws, "defense_state", timeout=5.0)
        assert end is not None and end.get("ended") is True
        assert end["recording_status"]["status"] == "disabled"


def test_reconnect_reuses_recorder(defense_client, tmp_path):
    sid = None
    seq = [0]
    with defense_client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        ws.send_json({"type": "start"})
        ws.send_json({"type": "defense_session", "action": "start",
                      "recording_enabled": True, "consent_ok": True})
        ds = _recv_until(ws, "defense_state")
        sid = ds["session_id"]
        for _ in range(10):
            _ws_frame(ws, seq[0]); seq[0] += 1
            time.sleep(0.005)
    # 连接断开（with 退出）——录音器保留
    rec = app.state.recorders.get(sid)
    assert rec is not None
    manifest_dir = tmp_path / "defense" / sid
    assert manifest_dir.exists()
    # 重连同一会话：复用录音器、时间轴续接
    with defense_client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        ws.send_json({"type": "defense_session", "action": "start",
                      "recording_enabled": True, "consent_ok": True, "session_id": sid})
        ds2 = _recv_until(ws, "defense_state")
        assert ds2 is not None and ds2.get("reconnected") is True
        for _ in range(10):
            _ws_frame(ws, seq[0]); seq[0] += 1
            time.sleep(0.005)
        ws.send_json({"type": "defense_session", "action": "end"})
        end = _recv_until(ws, "defense_state", timeout=5.0)
        assert end is not None and end.get("ended") is True
    manifest = json.loads((tmp_path / "defense" / sid / "manifest.json").read_text("utf-8"))
    assert manifest["total_samples"] == 20 * 320
    markers = [m["reason"] for m in manifest.get("markers", [])]
    assert "ws_disconnected" in markers and "ws_reconnected" in markers

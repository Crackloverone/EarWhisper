# -*- coding: utf-8 -*-
"""Round 7.1 任务D：暂停提词不中断答辩录音、PCM 样本守恒、尾帧/落盘/握手与 SHA256 兼容。"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import time
import wave

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.defense import DefenseSessionManager
from backend.offline_core import OfflineError, validate_recording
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


def _ws_frame(ws, seq, sample=100):
    ws.send_bytes((seq & 0xFFFFFFFF).to_bytes(4, "big")
                  + struct.pack("<" + "h" * 320, *([sample] * 320)))


def test_pause_resume_multiple_times_keeps_one_continuous_recording(defense_client, tmp_path):
    seq = 0
    total_frames = 0
    with defense_client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        ws.send_json({"type": "start"})
        ws.send_json({"type": "defense_session", "action": "start",
                      "recording_enabled": True, "consent_ok": True, "title": "暂停录音连续性测试"})
        ds = _recv_until(ws, "defense_state")
        assert ds and ds.get("recording_enabled") is True
        sid = ds["session_id"]

        def send_frames(n):
            nonlocal seq, total_frames
            for _ in range(n):
                _ws_frame(ws, seq, sample=seq % 1000)
                seq += 1
                total_frames += 1

        send_frames(25)                                   # 暂停前 0.5s
        ws.send_json({"type": "pause"})                   # 暂停提词（录音应继续）
        send_frames(25)                                   # 暂停期间 0.5s 仍上送
        ws.send_json({"type": "resume"})
        send_frames(25)
        ws.send_json({"type": "pause"})                   # 第二次暂停
        send_frames(25)
        ws.send_json({"type": "resume"})
        send_frames(25)
        # 模拟 AudioCapture.flush()：末尾不足 20ms 的帧（200 样本）也在 end 前上送
        tail = struct.pack("<" + "h" * 200, *([321] * 200))
        ws.send_bytes((seq & 0xFFFFFFFF).to_bytes(4, "big") + tail)
        tail_samples = 200
        ws.send_json({"type": "defense_session", "action": "end"})
        end = _recv_until(ws, "defense_state", timeout=5.0)
        assert end is not None and end.get("ended") is True
        assert end["recording_status"]["status"] == "completed"
        assert end["duration_ms"] != 0

    s = app.state.defense_mgr.get_session(sid)
    assert s["session_status"] == "completed" and s["recording_status"] == "completed"
    manifest = json.loads((tmp_path / "defense" / sid / "manifest.json").read_text("utf-8"))
    expected_samples = total_frames * 320 + tail_samples
    assert manifest["total_samples"] == expected_samples
    assert manifest["status"] == "completed"
    assert manifest["gaps"] == []
    assert manifest.get("dropped_frames", 0) == 0
    assert manifest.get("write_errors", 0) == 0
    assert len(manifest.get("units") or []) >= 1
    # 分片仍由 recorder 写 16 位摘要；validate_recording 兼容并给出 WAV 摘要
    assert len(manifest["units"][0]["sha256"]) == 16
    info = validate_recording(tmp_path / "defense" / sid)
    assert info["wav_samples"] == expected_samples
    assert info["wav_duration_ms"] == round(expected_samples * 1000 / 16000)
    assert info["timeline_samples"] == expected_samples
    assert info["global_flags"] == []
    # 读取实际 WAV 校验：16kHz/单声道/16bit，PCM 样本数与 manifest 守恒
    wav_path = tmp_path / "defense" / sid / "recording.wav"
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        assert wf.getnframes() == expected_samples
        data = wf.readframes(wf.getnframes())
    pcm = b"".join((tmp_path / "defense" / sid / u["path"]).read_bytes() for u in manifest["units"])
    assert len(pcm) == expected_samples * 2
    assert pcm == data
    assert info["audio_digest"] == hashlib.sha256(wav_path.read_bytes()).hexdigest()
    # 尾帧样本（特殊值 321）确实进入最终 WAV，没有被 stop 丢弃
    assert struct.unpack_from("<h", data, len(data) - 2)[0] == 321


def test_offline_core_accepts_16_and_64_sha_and_rejects_mismatch(defense_client, tmp_path):
    seq = 0
    with defense_client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        ws.send_json({"type": "start"})
        ws.send_json({"type": "defense_session", "action": "start",
                      "recording_enabled": True, "consent_ok": True})
        ds = _recv_until(ws, "defense_state")
        sid = ds["session_id"]
        for _ in range(10):
            _ws_frame(ws, seq); seq += 1
        ws.send_json({"type": "defense_session", "action": "end"})
        assert _recv_until(ws, "defense_state", timeout=5.0) is not None
    src = tmp_path / "defense" / sid
    manifest = json.loads((src / "manifest.json").read_text("utf-8"))
    unit = manifest["units"][0]
    pcm_path = src / unit["path"]
    full = hashlib.sha256(pcm_path.read_bytes()).hexdigest()
    # 1) 16 位截断摘要（当前 recorder 写入口径）通过
    assert len(unit["sha256"]) == 16
    manifest["units"][0]["sha256"] = full[:16]
    (src / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert validate_recording(src)["wav_samples"] == 10 * 320
    # 2) 旧版完整 64 位摘要通过
    manifest["units"][0]["sha256"] = full
    (src / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert validate_recording(src)["wav_samples"] == 10 * 320
    # 3) 篡改完整摘要必须拒绝（不能把错误摘要当 16 位前缀放过）
    manifest["units"][0]["sha256"] = "0" * 64
    (src / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(OfflineError) as ei:
        validate_recording(src)
    assert ei.value.code == "audio_corrupt" and ei.value.http_status == 422


def test_console_recording_continuity_frontend_guards_present():
    """静态回归：确认 Console 暂停路径在 defense.active && recording 时保留采集，end 前 flush 尾帧。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "frontend" / "src"
    console = (root / "components" / "Console.jsx").read_text(encoding="utf-8")
    audio = (root / "lib" / "audio.js").read_text(encoding="utf-8")
    assert "if (!(defense.active && defense.recording))" in console
    assert "if (!(defenseRef.current.active && defenseRef.current.recording)) stopCapture()" in console
    assert "cap.flush()" in console
    assert "flush()" in audio and "不足 20ms 的尾部缓存" in audio
    # 不允许暂停 useEffect 无条件 stopCapture
    old_block = """if (session.paused) {
      stopCapture()"""
    assert old_block not in console
    # Round 7.2：提词稿读完/结束提词也不能在答辩录音进行中停采集或停发送音频帧
    assert "if (finishedRef.current && !(defenseRef.current.active && defenseRef.current.recording)) return" in console
    assert "// 提词稿读完不应打断进行中的答辩全程录音" in console
    assert "// 仅为结束提词；答辩录音仍在进行时保持同一麦克风采集流" in console
    assert "fmtClockDuration((info.duration_ms || 0) / 1000)" in console
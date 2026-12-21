"""Defense Session 持久化测试（Round 4 Phase 5 / 统一时间轴）。"""
from backend.defense import DefenseSessionManager


def test_session_crud_and_events(tmp_path):
    mgr = DefenseSessionManager(tmp_path)
    sid = "ds_test1"
    mgr.create_session(sid, "测试答辩", script_id="sample-defense", recording_enabled=True)
    s = mgr.get_session(sid)
    assert s["session_status"] == "created"
    assert s["recording_status"] == "recording"
    assert s["offline_status"] == "not_requested"

    mgr.record_event(sid, "whisper", 16000, {"cue": 1}, monotonic_ms=123.4)
    mgr.record_event(sid, "align_skip", 24000, {"cue": 4})
    mgr.record_phase(sid, "qa", 32000)
    mgr.record_transcript_segment(sid, 0, 16000, "各位老师好")

    events = mgr.list_events(sid)
    assert len(events) == 2
    assert events[0]["audio_offset_ms"] == 16000
    assert events[1]["event_type"] == "align_skip"
    assert mgr.list_phases(sid)[0]["phase"] == "qa"
    assert mgr.list_segments(sid)[0]["raw_text"] == "各位老师好"
    assert mgr.list_segments(sid)[0]["speaker_id"] is None

    mgr.update_session(sid, session_status="completed", duration_ms=32000)
    assert mgr.get_session(sid)["duration_ms"] == 32000
    assert mgr.list_sessions()[0]["session_id"] == sid

    assert mgr.delete_session(sid) is True
    assert mgr.get_session(sid) is None
    mgr.close()


def test_delete_with_audio(tmp_path):
    mgr = DefenseSessionManager(tmp_path)
    sid = "ds_test2"
    mgr.create_session(sid, "带录音会话", recording_enabled=True)
    audio_dir = tmp_path / "defense" / sid
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "000000.pcm").write_bytes(b"x" * 100)
    assert mgr.delete_session(sid, delete_audio=True) is True
    assert not audio_dir.exists()
    mgr.close()


def test_delete_keeps_audio_by_default(tmp_path):
    mgr = DefenseSessionManager(tmp_path)
    sid = "ds_test3"
    mgr.create_session(sid, "保留录音会话", recording_enabled=True)
    audio_dir = tmp_path / "defense" / sid
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "000000.pcm").write_bytes(b"x" * 100)
    assert mgr.delete_session(sid, delete_audio=False) is True
    assert audio_dir.exists()                 # 默认不删除录音（隐私安全）
    mgr.close()

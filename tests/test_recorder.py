"""全程录音器测试（Round 4 Phase 6）：完整性与异常恢复。"""
import json
import struct
import wave

from backend.recorder import SAMPLE_RATE, SessionRecorder


def make_pcm(frames=320, value=1000):
    return struct.pack("<" + "h" * frames, *([value] * frames))


def test_record_and_finalize_wav(tmp_path):
    rec = SessionRecorder("t1", tmp_path, enabled=True)
    rec.start()
    for _ in range(50):                       # 50 × 20ms = 1 秒
        rec.feed(make_pcm())
    st = rec.finalize()
    assert st["status"] == "completed"
    assert st["duration_ms"] == 1000
    wav = rec.wav_path()
    assert wav.exists()
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 16000


def test_disabled_recorder_writes_nothing(tmp_path):
    rec = SessionRecorder("t2", tmp_path, enabled=False)
    rec.start()
    rec.feed(make_pcm())
    st = rec.finalize()
    assert st["status"] == "disabled", "禁用录音的会话结束状态应为 disabled（不误报已完成）"
    assert st["total_samples"] == 0


def test_abort_preserves_written_data(tmp_path):
    rec = SessionRecorder("t3", tmp_path, enabled=True)
    rec.start()
    rec.feed(make_pcm())
    rec.abort()
    manifest = json.loads((tmp_path / "defense" / "t3" / "manifest.json").read_text("utf-8"))
    assert manifest["status"] == "interrupted"
    assert manifest["total_samples"] == 320
    assert manifest["received_samples"] == 320
    assert manifest["gaps"] == []


def test_disconnect_markers_in_manifest(tmp_path):
    rec = SessionRecorder("t4", tmp_path, enabled=True)
    rec.start()
    rec.feed(make_pcm())
    rec.mark_disconnect()
    rec.mark_reconnect()
    rec.finalize()
    manifest = json.loads((tmp_path / "defense" / "t4" / "manifest.json").read_text("utf-8"))
    assert [m["reason"] for m in manifest["markers"]] == ["ws_disconnected", "ws_reconnected"]


def test_gap_recorded_when_feed_after_close_ignored(tmp_path):
    rec = SessionRecorder("t5", tmp_path, enabled=True)
    rec.start()
    rec.feed(make_pcm())
    rec.finalize()
    rec.feed(make_pcm())                      # 结束后再喂：忽略，不报错
    assert rec.status_dict()["total_samples"] == 320


def test_manifest_has_checksum_and_units(tmp_path):
    rec = SessionRecorder("t6", tmp_path, enabled=True)
    rec.start()
    rec.feed(make_pcm(3200, 500))
    rec.finalize()
    manifest = json.loads((tmp_path / "defense" / "t6" / "manifest.json").read_text("utf-8"))
    assert len(manifest["units"]) == 1
    u = manifest["units"][0]
    assert u["sample_start"] == 0
    assert u["sample_count"] == 3200
    assert len(u["sha256"]) == 16
    assert (tmp_path / "defense" / "t6" / u["path"]).exists()

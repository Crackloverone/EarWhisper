"""脱稿自测复盘 REST API 与播放窗口维护测试（临时 training.db 隔离，不写真实 data/training.db）。"""
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.training_store import TrainingStore
from conftest import DummyLLM, DummyTTS, DummyEngine, sample_script


@pytest.fixture()
def api_client(tmp_path):
    old_tdb = getattr(app.state, "training_db", None)
    old_store = getattr(app.state, "store", None)
    tdb = TrainingStore(tmp_path / "api_training.db")
    app.state.training_db = tdb
    yield TestClient(app), tdb
    tdb.close()
    app.state.training_db = old_tdb
    if old_store is not None:
        app.state.store = old_store


def test_training_rest_endpoints_with_isolated_db(api_client):
    client, tdb = api_client
    tdb.start_session("api-s1", "sp1", "演示稿", "self_test", "script", 1700000000.0, cue_count=2, slot_total=4)
    st_id = tdb.record_stall("api-s1", 0, 10, 1.6, "filler", filler_ratio=0.7)
    tdb.attach_whisper(st_id, "w-api-1", 0, "自主可控 / 边缘推理", "self-test", "ladder_keywords", "keywords", 2, "api-s1")
    tdb.close_stall(st_id, True, 2200, 5000)
    tdb.finalize_session({
        "id": "api-s1", "ended_at": 1700000100.0, "duration_s": 100.0, "reached_cue": 2, "progress_ratio": 1.0,
        "whisper_count": 1, "stall_count": 1, "self_recoveries": 0, "hint_resumed": 1, "resume_count": 1,
        "slot_total": 4, "slot_hit": 3, "barge_in_count": 0, "qa_count": 1,
        "stall_seconds_total": 5.0, "mean_resume_s": 2.2, "avg_ladder_level": 2.0, "score": 88.0, "summary": {},
    })
    tdb.add_qa_item("api-s1", "sp1", 0, "系统的核心优势是什么？", duration_s=2.0)

    r = client.get("/api/training/progress", params={"script_id": "sp1"})
    assert r.status_code == 200
    data = r.json()
    assert len(data["sessions"]) == 1
    assert data["sessions"][0]["score"] == 88.0

    assert client.get("/api/training/sessions").json()["sessions"][0]["id"] == "api-s1"
    assert client.get("/api/training/sessions/api-s1").status_code == 200
    assert client.get("/api/training/sessions/nonexistent").status_code == 404
    assert client.get("/api/training/mastery/sp1").status_code == 200
    assert len(client.get("/api/training/qa", params={"script_id": "sp1"}).json()["items"]) == 1
    assert "stats" in client.get("/api/training/policy").json()

    # 术语纠错反哺入库
    bad = client.post("/api/training/terms/feedback", json={"wrong": "阿皮接口", "right": "API接口"})
    assert bad.status_code == 200
    assert ("阿皮接口", "API接口") in tdb.term_corrections()
    invalid = client.post("/api/training/terms/feedback", json={"wrong": "API", "right": "API"})
    assert invalid.status_code == 400

    # 手动写一条 benchmark 记录后能查到
    bid = tdb.record_benchmark("unit_test", "virtual_sim", {"recall": 1.0}, notes="测试仿真记录")
    assert bid > 0
    assert client.get("/api/training/benchmarks").json()["items"][0]["benchmark"] == "unit_test"


def test_record_playback_extends_barge_in_window(tmp_path):
    import asyncio
    from backend.session import CoachSession

    s = CoachSession(sample_script(), None, DummyEngine(), DummyTTS(), DummyLLM(delay=0), {"self_test": True})
    try:
        clock = [2000.0]
        s._now = lambda: clock[0]  # type: ignore[method-assign]
        s.last_whisper = {"id": "w1", "text": "系统架构设计要点"}
        s._tts_playing_until = 0.0

        async def go():
            await s.record_playback("w1", 25.0, duration_ms=3000)
        asyncio.run(go())
        assert s._tts_playing_until >= 2002.5
    finally:
        s.close()

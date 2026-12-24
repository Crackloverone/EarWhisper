"""自测复盘三场景（演讲 / 答辩 / 背诵）全量自动记录、切场景收尾、评分回写与老库合并测试。"""
import json
import sqlite3
import time

from backend.session import CoachSession
from backend.training_store import TrainingStore
from conftest import DummyEngine, DummyLLM, DummyTTS, sample_script


class _Clock:
    def __init__(self, t=5000.0):
        self.t = float(t)

    def __call__(self):
        return self.t


def _make_session(tmp_path, scene_mode="speech", self_test=False, store=None):
    store = store or TrainingStore(tmp_path / "training.db")
    cfg = {
        "threshold": 1.2,
        "scene_mode": scene_mode,
        "self_test": self_test,
        "llm_mode": "script",
        "tts_enabled": False,
        "repeat_limit": 2,
        "voiceprint_gate": False,
    }
    s = CoachSession(sample_script(), None, DummyEngine(), DummyTTS(), DummyLLM(delay=0.0), cfg)
    s.training_db = store
    clock = _Clock()
    s._now = clock
    s._psutil_proc = None
    return s, clock, store


def test_speech_without_self_test_switch_is_recorded_with_score_and_time(tmp_path):
    import asyncio

    async def scenario():
        s, clock, store = _make_session(tmp_path, scene_mode="speech", self_test=False)
        try:
            await s.start()
            clock.t += 6.0
            s.last_progress_at = clock.t - 5.0
            await s.sim_text("嗯", final=False)
            for _ in range(15):
                await s._tick()
                clock.t += 0.5
                await asyncio.sleep(0)
            clock.t += 24.0
            # 继续讲出后面的内容（触发对齐推进与接回统计）
            await s.sim_text(sample_script().cues[1].text[:18], final=True)
            for _ in range(10):
                await asyncio.sleep(0)
            await s.stop(reset=False)
            detail = store.get_session_detail(s.id)
            row = detail["session"]
            assert row is not None, "普通演讲（未开自测开关）也必须写入 training_sessions"
            assert row["mode"] == "speech"
            assert row["summary"]["scene_mode"] == "speech"
            assert row["ended_at"] is not None and row["ended_at"] > 1_700_000_000
            assert row["started_at"] > 1_700_000_000
            assert row["duration_s"] >= 25.0
            assert row["score"] > 0, "普通演讲不再硬写 0 分，应给出过程参考分"
        finally:
            s.close()
            store.close()

    asyncio.run(scenario())


def test_recite_session_recorded_and_overall_score_not_overwritten(tmp_path):
    import asyncio

    async def scenario():
        s, clock, store = _make_session(tmp_path, scene_mode="recite")
        try:
            await s.start()
            clock.t += 30.0
            await s.sim_text(sample_script().cues[0].text[:12], final=True)
            for _ in range(8):
                await asyncio.sleep(0)
            clock.t += 15.0
            await s.stop(reset=False)
            row = store.get_session_detail(s.id)["session"]
            assert row is not None and row["mode"] == "recite"
            assert row["summary"]["scene_mode"] == "recite"
            assert row["summary"]["score_kind"] == "recite_process"

            # 模拟整篇大模型评分完成回写
            report = {
                "session_id": s.id, "script_id": s.script.id, "script_title": s.script.title,
                "score": 88.5, "grade": "基本熟练", "provider": "ollama:qwen2.5:3b",
                "dimensions": {"coverage": 90}, "created_at": int(time.time() * 1000), "duration_seconds": 45,
            }
            store.attach_recite_score(s.id, report)
            # 断连或重复收尾不应覆盖已锁定的整篇综合分
            s.close()
            row2 = store.get_session_detail(s.id)["session"]
            assert row2["score"] == 88.5
            assert row2["summary"]["score_kind"] == "recite_overall"
            assert row2["summary"]["recite_grade"] == "基本熟练"
        finally:
            store.close()

    asyncio.run(scenario())


def test_switch_scene_stop_reset_does_not_drop_session_and_keeps_original_scene(tmp_path):
    import asyncio

    async def scenario():
        s, clock, store = _make_session(tmp_path, scene_mode="speech", self_test=True)
        try:
            await s.start()
            clock.t += 18.0
            await s.sim_text("我们先来看", final=True)
            for _ in range(5):
                await asyncio.sleep(0)
            # 模拟前端切场景：先把 config.scene_mode 改掉，再发 stop(reset=True)
            s.config["scene_mode"] = "defense"
            await s.stop(reset=True)
            row = store.get_session_detail(s.id)["session"]
            assert row is not None, "切场景 stop(reset=True) 之前清空了 started_at，修复后也必须保留场次"
            assert row["ended_at"] is not None
            assert row["summary"]["scene_mode"] == "speech", "结算应使用开讲时的场景而不是刚切换的新场景"
            assert row["duration_s"] >= 17.0
        finally:
            s.close()
            store.close()

    asyncio.run(scenario())


def test_defense_scene_recorded_and_old_defense_db_merged_readonly(tmp_path):
    import asyncio

    # 在临时目录建一个与老答辩库同构的测试库
    def_dir = tmp_path / "defense"
    def_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(def_dir / "sessions.db")
    conn.execute(
        "CREATE TABLE defense_sessions (session_id TEXT PRIMARY KEY, title TEXT, created_at REAL, "
        "started_at REAL, ended_at REAL, duration_ms INTEGER, session_status TEXT, offline_status TEXT, script_id TEXT)"
    )
    st_unix = time.time() - 3600
    conn.execute(
        "INSERT INTO defense_sessions VALUES (?,?,?,?,?,?,?,?,?)",
        ("ds_abcdef123456", "我的汇报 · 答辩", st_unix, st_unix, st_unix + 180, 180000, "completed", "done", "sc_def"),
    )
    conn.commit()
    conn.close()

    async def scenario():
        s, clock, store = _make_session(tmp_path, scene_mode="defense")
        try:
            await s.start()
            clock.t += 40.0
            await s.stop(reset=False)
            row = store.get_session_detail(s.id)["session"]
            assert row is not None and row["mode"] == "defense"
            assert row["summary"]["scene_mode"] == "defense"

            ov = store.progress_overview(limit=40)
            ids = {x["id"]: x for x in ov["sessions"]}
            assert s.id in ids, "defense 提词过程场次应在复盘聚合里"
            assert ids[s.id]["mode"] == "defense"
            assert "ds_abcdef123456" in ids, "老答辩库已完成的整场答辩也应合并展示在答辩标签下"
            d_rec = ids["ds_abcdef123456"]
            assert d_rec["mode"] == "defense"
            assert d_rec["duration_s"] == 180.0
            assert d_rec["summary"]["score_kind"] == "none"
            assert d_rec["summary"]["offline_status"] == "done"
        finally:
            s.close()
            store.close()

    asyncio.run(scenario())

    # 验证老答辩库未被写入修改
    conn = sqlite3.connect(def_dir / "sessions.db")
    cnt = conn.execute("SELECT COUNT(*) FROM defense_sessions").fetchone()[0]
    conn.close()
    assert cnt == 1


def test_historical_monotonic_timestamps_and_orphan_recite_score_recovered(tmp_path):
    store = TrainingStore(tmp_path / "training.db")
    try:
        # 模拟旧版本写入的 monotonic 脏时间戳
        store.start_session("old1", "sc1", "旧稿", "speech", "script", 294086.703, 10, 20)
        store.finalize_session({"id": "old1", "ended_at": 294130.5, "duration_s": 43.8, "score": 70})
        row = store.list_sessions(limit=10)[0]
        assert row["started_at"] > 1_700_000_000
        assert abs((row["ended_at"] - row["started_at"]) - 43.8) < 0.1

        # 模拟用户历史 recite_scores.json 中已有评分但未入库的场次，自动补录找回
        scores = [{
            "report_id": "r1", "session_id": "fb4c2b675196", "status": "done", "score": 15,
            "grade": "需要重背", "created_at": int(time.time() * 1000), "duration_seconds": 49.0,
            "script_id": "sample-ideal-speech", "script_title": "演讲 · 理想与信念",
            "provider": "qwen2.5:3b", "objective": {"completion_ratio": 0.12, "total_whispers": 4, "attempted_count": 3},
        }]
        (tmp_path / "recite_scores.json").write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
        ov = store.progress_overview(limit=40)
        found = [x for x in ov["sessions"] if x["id"] == "fb4c2b675196"]
        assert len(found) == 1, "历史已评分但漏建的背诵场次应自动找回"
        assert found[0]["mode"] == "recite"
        assert found[0]["score"] == 15
        assert found[0]["script_title"] == "演讲 · 理想与信念"
        assert found[0]["started_at"] > 1_700_000_000
    finally:
        store.close()

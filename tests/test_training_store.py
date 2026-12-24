"""training.db 独立数据底座：场次、卡壳明细、熟练度、问答、benchmark、策略统计与只读老库兼容。"""
import sqlite3

from backend.training_store import TrainingStore, read_accepted_defense_corrections


def test_store_schema_and_session_lifecycle(tmp_path):
    db_file = tmp_path / "training.db"
    store = TrainingStore(db_file)
    try:
        names = {r[0] for r in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for table in (
            "training_sessions", "stall_events", "mastery_items", "qa_items",
            "benchmark_runs", "hint_policy_stats", "term_feedback",
        ):
            assert table in names

        store.start_session("s1", "script-a", "测试稿", "self_test", "brain", 1000.0, cue_count=3, slot_total=9)
        st_id = store.record_stall("s1", 0, 12, 5.0, "filler", filler_ratio=0.8)
        assert st_id is not None
        store.attach_whisper(st_id, "w1", 0, "自主可控 / 边缘推理", "self-test", "ladder_keywords", "keywords", 2, "s1")
        store.close_stall(st_id, True, resumed_after_ms=2400, stall_duration_ms=5600)
        store.add_qa_item("s1", "script-a", 0, "为什么要选这个技术路线？", duration_s=3.2, linked_keywords=["自主可控"])
        store.update_mastery_for_session(
            "script-a", {0: "自主可控 · 边缘推理", 1: "高并发"}, {0: 1, 1: 0}, {0: 2, 1: 2},
            {0: 2, 1: 0}, {0: 2, 1: 0}, {0: 0, 1: 0},
        )
        store.finalize_session({
            "id": "s1", "ended_at": 1100.0, "duration_s": 100.0, "reached_cue": 2, "progress_ratio": 0.9,
            "whisper_count": 3, "stall_count": 4, "self_recoveries": 1, "hint_resumed": 2, "resume_count": 2,
            "slot_total": 9, "slot_hit": 6, "barge_in_count": 1, "qa_count": 1,
            "stall_seconds_total": 12.5, "mean_resume_s": 2.4, "avg_ladder_level": 2.3, "score": 76.5,
            "summary": {"note": "ok"},
        })

        detail = store.get_session_detail("s1")
        assert detail["session"]["score"] == 76.5
        assert detail["session"]["summary"] == {"note": "ok"}
        assert len(detail["stalls"]) == 1
        assert detail["stalls"][0]["hint_strategy"] == "ladder_keywords"
        assert detail["stalls"][0]["resumed"] == 1
        assert len(detail["qa_items"]) == 1

        ov = store.progress_overview(script_id="script-a")
        assert len(ov["sessions"]) == 1
        assert ov["weakest_cues"]  # 有熟练度记录
        assert any(q["question_text"].startswith("为什么") for q in ov["qa_items"])
    finally:
        store.close()


def test_store_policy_bandit_window_and_benchmark(tmp_path):
    store = TrainingStore(tmp_path / "t.db")
    try:
        for ok in (True, True, False, True):
            store.record_strategy_outcome("self_test", "ladder_bridge", ok, window=3)
        tbl = store.policy_table("self_test")
        assert tbl["ladder_bridge"]["trials"] == 4
        assert tbl["ladder_bridge"]["successes"] == 3
        assert tbl["ladder_bridge"]["recent"][-3:] in ([True, False, True], [1, 0, 1])

        bid = store.record_benchmark("self_test_eval", "virtual_sim", {"recall": 0.95}, {"threshold": 1.5}, notes="仿真")
        assert bid > 0
        runs = store.list_benchmarks()
        assert runs[0]["kind"] == "virtual_sim"
        assert runs[0]["metrics"]["recall"] == 0.95

        store.add_term_feedback("阿皮", "API")
        store.add_term_feedback("阿皮", "API")
        assert ("阿皮", "API") in store.term_corrections()
    finally:
        store.close()


def test_read_defense_corrections_readonly_never_modifies_old_db(tmp_path):
    old_db = tmp_path / "sessions.db"
    conn = sqlite3.connect(str(old_db))
    conn.executescript(
        """
        CREATE TABLE correction_suggestions (
            suggestion_id TEXT PRIMARY KEY, review_status TEXT, original_span TEXT,
            proposed_span TEXT, review_edit_id INTEGER
        );
        INSERT INTO correction_suggestions VALUES ('g1', 'accepted', '原错误词', '正确术语', NULL);
        INSERT INTO correction_suggestions VALUES ('g2', 'suggested', '待确认', '候选', NULL);
        """
    )
    conn.commit()
    conn.close()
    before_mtime = old_db.stat().st_mtime_ns

    pairs = read_accepted_defense_corrections(old_db)
    assert ("原错误词", "正确术语") in pairs
    assert all(w != "待确认" for w, _ in pairs)

    # 表结构保持原样、无新增表、无 WAL 残留写文件，数据行未变
    conn2 = sqlite3.connect(str(old_db))
    tables = [r[0] for r in conn2.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    assert tables == ["correction_suggestions"]
    assert conn2.execute("SELECT COUNT(*) FROM correction_suggestions").fetchone()[0] == 2
    conn2.close()
    assert old_db.stat().st_mtime_ns == before_mtime

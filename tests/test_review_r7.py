# -*- coding: utf-8 -*-
"""Round 7：受保护候选降噪、结构化问答、意见提取、证据验证、版本管理与复盘工作台 API。"""
from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.app import app
from backend.correction import classify_risk, correction_env_config, generate_candidates
from backend.defense import DefenseSessionManager
from backend.offline import OfflineError, OfflineManager
from backend.review import make_review_items, role_attribution_errors, validate_review_items
from backend.storage import ScriptStore
from conftest import DummyEngine, DummyLLM, DummyTTS


def insert_run(om, session_id, run_id, version_no=1):
    now = 1000.0 + version_no
    with om._lock():
        conn = om._conn()
        conn.execute(
            "INSERT INTO offline_runs (run_id, job_id, session_id, version_no, audio_digest, audio_path,"
            " model_revision, config_json, config_digest, speaker_status, summary_json, created_at, completed_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, "job_" + run_id, session_id, version_no, "digest", "recording.wav", "r7-test",
             "{}", "cfg", "completed", json.dumps({"audio": {"timeline_duration_ms": 20000, "wav_duration_ms": 20000}}), now, now))
        conn.commit()


def insert_segment(om, session_id, run_id, segment_id, index, text, *,
                   speaker_cluster="spk_0", role="student", role_source="manual",
                   quality_flags=None, start_ms=None, end_ms=None):
    st = index * 2000 if start_ms is None else start_ms
    en = st + 1800 if end_ms is None else end_ms
    with om._lock():
        conn = om._conn()
        conn.execute(
            "INSERT INTO offline_segments (segment_id, run_id, session_id, seg_index, source_track,"
            " start_sample, end_sample, wav_start_sample, wav_end_sample, start_ms, end_ms, time_source,"
            " asr_text, raw_text, speaker_cluster, role, role_source, quality_flags, model_revision, speaker_score)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (segment_id, run_id, session_id, index, "offline", st * 16, en * 16, st * 16, en * 16,
             st, en, "model_token_timestamp", text, text, speaker_cluster, role, role_source,
             json.dumps(quality_flags or []), "r7-test", 0.9))
        conn.commit()


@pytest.fixture
def env(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    mgr = DefenseSessionManager(data_dir)
    mgr.create_session("ds_r7", "Round7 答辩复盘测试", recording_enabled=True)
    om = OfflineManager(mgr, fake=True, auto_start=False)
    insert_run(om, "ds_r7", "run_r7", 1)
    insert_segment(om, "ds_r7", "run_r7", "seg_s1", 0, "我的课题是复杂噪声环境下的语音增强。", speaker_cluster="spk_s", role="student")
    insert_segment(om, "ds_r7", "run_r7", "seg_t1", 1, "为什么选择语音增强？", speaker_cluster="spk_t", role="teacher")
    insert_segment(om, "ds_r7", "run_r7", "seg_s2", 2, "因为真实场景噪声会影响识别效果。", speaker_cluster="spk_s", role="student")
    insert_segment(om, "ds_r7", "run_r7", "seg_t2", 3, "建议补充消融实验和误差分析。", speaker_cluster="spk_t", role="teacher")
    insert_segment(om, "ds_r7", "run_r7", "seg_s3", 4, "我会补充消融实验。", speaker_cluster="spk_s", role="student")
    yield data_dir, mgr, om
    try:
        om.stop(timeout=1.0)
    except Exception:
        pass
    try:
        mgr.close()
    except Exception:
        pass


@pytest.fixture
def client(env):
    data_dir, mgr, om = env
    app.state.store = ScriptStore(data_dir / "scripts.json")
    app.state.engine = DummyEngine()
    app.state.tts = DummyTTS()
    app.state.llm = DummyLLM(delay=0.01)
    app.state.started_at = 1.0
    app.state.defense_mgr = mgr
    app.state.offline = om
    return TestClient(app)


# ---------------------------------------------------------------- R7-0 受保护候选降噪
def test_r7_risk_classification_and_fact_change_confirmation(env):
    data_dir, mgr, om = env
    # 纯函数：保护态候选高风险、默认折叠、禁止自动应用
    meta = classify_risk(["protected_number_or_unit_change"])
    assert meta["risk_level"] == "high" and meta["default_collapsed"] is True
    assert meta["requires_fact_change_confirmation"] is True and meta["auto_apply_allowed"] is False
    assert "可能改变" in meta["fact_change_warning"]
    meta_med = classify_risk(["english_fuzzy_match"])
    assert meta_med["risk_level"] == "medium" and meta_med["default_collapsed"] is False
    assert classify_risk([])["risk_level"] == "low"

    # 高风险候选仍保留、默认折叠；接受前必须显式确认事实变更
    om.import_terms({"authorized": True, "source_type": "term_list", "name": "R7术语", "text": "三组实验",
                     "terms": [{"term": "三组实验", "aliases": ["3组实验"]}]})
    insert_segment(om, "ds_r7", "run_r7", "seg_num", 5, "我们前后做了3组实验并记录了误差。",
                   speaker_cluster="spk_s", role="student")
    gen = om.generate_suggestions("run_r7")
    high = [s for s in gen["suggestions"] if s["original_span"] == "3组实验" and s["proposed_span"] == "三组实验"]
    assert len(high) == 1
    s = high[0]
    assert s["risk_level"] == "high" and s["default_collapsed"] is True and s["auto_apply_allowed"] is False
    assert s["requires_fact_change_confirmation"] is True and s["fact_change_warning"]
    # 仍保留在列表/数据中（没有删除）
    listed = om.list_suggestions("run_r7")["suggestions"]
    assert any(x["suggestion_id"] == s["suggestion_id"] and x["default_collapsed"] for x in listed)
    with pytest.raises(OfflineError) as ei:
        om.accept_suggestion(s["suggestion_id"])
    assert ei.value.code == "fact_change_confirmation_required" and ei.value.http_status == 409
    acc = om.accept_suggestion(s["suggestion_id"], confirm_fact_change=True)
    assert acc["suggestion"]["review_status"] == "accepted"
    seg = next(x for x in om.get_run("run_r7")["segments"] if x["segment_id"] == "seg_num")
    assert "3组实验" in seg["raw_text"] and "三组实验" in seg["text"]


# ---------------------------------------------------------------- R7A/R7B 纯函数
def test_review_role_gate_question_mark_and_anonymous():
    segs = [
        {"segment_id": "s1", "seg_index": 0, "text": "你的创新点是什么？", "raw_text": "你的创新点是什么？",
         "role": "unknown", "role_source": "none", "speaker_cluster": "u", "speaker_label": "说话人 C",
         "start_ms": 0, "end_ms": 2000, "wav_start_ms": 0, "wav_end_ms": 2000, "quality_flags": []},
        {"segment_id": "s2", "seg_index": 1, "text": "你的课题是什么？", "raw_text": "你的课题是什么？",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t", "speaker_label": "说话人 B",
         "start_ms": 2100, "end_ms": 4000, "wav_start_ms": 2100, "wav_end_ms": 4000, "quality_flags": []},
        {"segment_id": "s3", "seg_index": 2, "text": "我的课题是语音增强。", "raw_text": "我的课题是语音增强。",
         "role": "student", "role_source": "manual", "speaker_cluster": "s", "speaker_label": "说话人 A",
         "start_ms": 4100, "end_ms": 6000, "wav_start_ms": 4100, "wav_end_ms": 6000, "quality_flags": []},
    ]
    r = make_review_items(segs)
    items = r["items"]
    qs = [i for i in items if i["item_type"] == "teacher_question"]
    assert len(qs) == 1 and qs[0]["quote_text"] == "你的课题是什么？" and qs[0]["role"] == "teacher"
    pend = [i for i in items if i["item_type"] == "pending_confirmation" and i["metadata"].get("subtype") == "unconfirmed_role"]
    assert len(pend) == 1 and "老师" not in pend[0]["speaker_label"]
    assert pend[0]["role"] == "unknown" and pend[0]["is_teacher_quote"] is False
    assert "question_mark_not_teacher_evidence" in pend[0]["risk_flags"]
    v = validate_review_items(items, segs, 6000, 6000)
    assert v["valid"] is True and role_attribution_errors(items) == []
    # 强制把未确认角色标成老师会被验证器拒绝
    bad = dict(qs[0])
    bad["role"] = "unknown"
    bad["role_verification_status"] = "unconfirmed"
    bv = validate_review_items([bad], segs, 6000, 6000)
    assert bv["valid"] is False and any("teacher_quote_role_not_manually_confirmed" in e["errors"] for e in bv["errors"])


def test_review_multiple_questions_multi_answers_followup_unanswered():
    segs = [
        {"segment_id": "t1", "seg_index": 0, "text": "你的训练集怎么划分？", "raw_text": "你的训练集怎么划分？",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t", "speaker_label": "说话人 T",
         "start_ms": 0, "end_ms": 1500, "wav_start_ms": 0, "wav_end_ms": 1500, "quality_flags": []},
        {"segment_id": "t2", "seg_index": 1, "text": "评价指标有哪些？", "raw_text": "评价指标有哪些？",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t", "speaker_label": "说话人 T",
         "start_ms": 1600, "end_ms": 3000, "wav_start_ms": 1600, "wav_end_ms": 3000, "quality_flags": []},
        {"segment_id": "s1", "seg_index": 2, "text": "按说话人无关划分。", "raw_text": "按说话人无关划分。",
         "role": "student", "role_source": "manual", "speaker_cluster": "s", "speaker_label": "说话人 S",
         "start_ms": 3100, "end_ms": 5000, "wav_start_ms": 3100, "wav_end_ms": 5000, "quality_flags": []},
        {"segment_id": "s2", "seg_index": 3, "text": "指标是信噪比。", "raw_text": "指标是信噪比。",
         "role": "student", "role_source": "manual", "speaker_cluster": "s", "speaker_label": "说话人 S",
         "start_ms": 5100, "end_ms": 6500, "wav_start_ms": 5100, "wav_end_ms": 6500, "quality_flags": []},
        {"segment_id": "t3", "seg_index": 4, "text": "那你怎么验证？", "raw_text": "那你怎么验证？",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t", "speaker_label": "说话人 T",
         "start_ms": 6600, "end_ms": 8000, "wav_start_ms": 6600, "wav_end_ms": 8000, "quality_flags": []},
    ]
    items = make_review_items(segs)["items"]
    qs = [i for i in items if i["item_type"] == "teacher_question"]
    assert len(qs) == 3
    assert qs[0]["answer_segment_ids"] == ["s1", "s2"] and qs[1]["answer_segment_ids"] == ["s1", "s2"]
    assert qs[2]["answer_segment_ids"] == [] and qs[2]["metadata"]["is_follow_up"] is True
    answers = [i for i in items if i["item_type"] == "student_answer"]
    assert len(answers) == 1 and answers[0]["evidence_segment_ids"] == ["s1", "s2"]
    assert answers[0]["metadata"]["linked_question_local_ids"] == [qs[0]["local_id"], qs[1]["local_id"]]
    pend = [i for i in items if i["item_type"] == "pending_confirmation"]
    assert any(i["metadata"].get("subtype") == "unanswered_question" for i in pend)
    assert validate_review_items(items, segs, 8000, 8000)["valid"] is True


def test_review_opinion_ai_separation_negative_numbers_no_fabrication():
    segs = [
        {"segment_id": "t1", "seg_index": 0, "text": "我不建议把准确率写成百分之九十八，必须保留至少三次重复实验。",
         "raw_text": "我不建议把准确率写成百分之九十八，必须保留至少三次重复实验。",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t", "speaker_label": "说话人 T",
         "start_ms": 0, "end_ms": 3000, "wav_start_ms": 0, "wav_end_ms": 3000, "quality_flags": []},
        {"segment_id": "s1", "seg_index": 1, "text": "我会保留至少三次重复实验。", "raw_text": "我会保留至少三次重复实验。",
         "role": "student", "role_source": "manual", "speaker_cluster": "s", "speaker_label": "说话人 S",
         "start_ms": 3100, "end_ms": 5000, "wav_start_ms": 3100, "wav_end_ms": 5000, "quality_flags": []},
    ]
    items = make_review_items(segs)["items"]
    ops = [i for i in items if i["item_type"] == "teacher_opinion"]
    assert len(ops) == 1 and ops[0]["metadata"]["polarity"] == "negative"
    assert "百分之九十八" in ops[0]["quote_text"] and "至少三次" in ops[0]["quote_text"]
    assert ops[0]["is_teacher_quote"] is True and ops[0]["task_category"] == "teacher_explicit_requirement"
    ais = [i for i in items if i["item_type"] == "ai_suggestion"]
    assert len(ais) == 1 and ais[0]["is_teacher_quote"] is False and ais[0]["ai_generated"] is True
    assert "AI 推导建议" in ais[0]["quote_text"] and ais[0]["role"] == "ai"
    assert ais[0]["evidence_segment_ids"] == ["t1"]
    assert validate_review_items(items, segs, 5000, 5000)["valid"] is True
    assert role_attribution_errors(items) == []
    # 无明确意见时不编造老师意见，也不生成无证据 AI 建议
    segs2 = [
        {"segment_id": "t2", "seg_index": 0, "text": "你的模型在什么设备上运行？", "raw_text": "你的模型在什么设备上运行？",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t", "speaker_label": "说话人 T",
         "start_ms": 0, "end_ms": 2000, "wav_start_ms": 0, "wav_end_ms": 2000, "quality_flags": []},
        {"segment_id": "s2", "seg_index": 1, "text": "在本地中央处理器上运行。", "raw_text": "在本地中央处理器上运行。",
         "role": "student", "role_source": "manual", "speaker_cluster": "s", "speaker_label": "说话人 S",
         "start_ms": 2100, "end_ms": 4000, "wav_start_ms": 2100, "wav_end_ms": 4000, "quality_flags": []},
    ]
    items2 = make_review_items(segs2)["items"]
    assert not any(i["item_type"] == "teacher_opinion" for i in items2)
    assert not any(i["item_type"] == "ai_suggestion" for i in items2)
    pend2 = [i for i in items2 if i["item_type"] == "pending_confirmation"]
    assert any(i["metadata"].get("subtype") == "no_explicit_teacher_opinion" for i in pend2)
    assert all(i["is_teacher_quote"] is False for i in pend2)


def test_review_overlap_and_validator_rejects_bad_refs():
    segs = [
        {"segment_id": "t1", "seg_index": 0, "text": "你如何避免数据泄漏？", "raw_text": "你如何避免数据泄漏？",
         "role": "teacher", "role_source": "manual", "speaker_cluster": "t1", "speaker_label": "说话人 T1",
         "start_ms": 0, "end_ms": 3000, "wav_start_ms": 0, "wav_end_ms": 3000, "quality_flags": ["possible_mixed_speakers"]},
        {"segment_id": "s1", "seg_index": 1, "text": "按说话人隔离训练集和测试集。", "raw_text": "按说话人隔离训练集和测试集。",
         "role": "student", "role_source": "manual", "speaker_cluster": "s", "speaker_label": "说话人 S",
         "start_ms": 1500, "end_ms": 5000, "wav_start_ms": 1500, "wav_end_ms": 5000, "quality_flags": []},
    ]
    items = make_review_items(segs)["items"]
    assert any("speaker_overlap_possible" in i["risk_flags"] for i in items)
    q = next(i for i in items if i["item_type"] == "teacher_question")
    assert q["review_status"] == "pending_confirmation" and q["confidence_or_rank"] <= 0.55
    v = validate_review_items(items, segs, 5000, 5000)
    assert v["valid"] is True
    # 不存在的 segment_id
    bad1 = dict(q, evidence_segment_ids=["missing_seg"], source_audio_ranges=[{"segment_id": "missing_seg", "start_ms": 0, "end_ms": 100, "wav_start_ms": 0, "wav_end_ms": 100}])
    v1 = validate_review_items([bad1], segs, 5000, 5000)
    assert not v1["valid"] and any("segment_not_found" in e for err in v1["errors"] for e in err["errors"])
    # 超出音频范围
    bad2 = dict(q, source_audio_ranges=[{"segment_id": "t1", "start_ms": 0, "end_ms": 99999, "wav_start_ms": 0, "wav_end_ms": 99999}])
    v2 = validate_review_items([bad2], segs, 5000, 5000)
    assert not v2["valid"] and any("out_of_bounds" in e for err in v2["errors"] for e in err["errors"])
    # 伪造时间范围（和分段真实范围不一致）
    bad3 = dict(q, source_audio_ranges=[{"segment_id": "t1", "start_ms": 10, "end_ms": 20, "wav_start_ms": 10, "wav_end_ms": 20}])
    v3 = validate_review_items([bad3], segs, 5000, 5000)
    assert not v3["valid"] and any("mismatch" in e for err in v3["errors"] for e in err["errors"])


# ---------------------------------------------------------------- 持久化/API
def test_review_generate_idempotent_versions_confirm_undo_reassign_persist(env):
    data_dir, mgr, om = env
    r1 = om.generate_review("run_r7")
    assert r1["reused"] is False and r1["review_run"]["version_no"] == 1
    rr1 = r1["review_run"]["review_run_id"]
    assert len(r1["questions"]) == 1 and r1["questions"][0]["answers"]
    assert len(r1["teacher_opinions"]) == 1 and r1["teacher_opinions"][0]["is_teacher_quote"] is True
    assert len(r1["ai_suggestions"]) == 1 and r1["ai_suggestions"][0]["is_teacher_quote"] is False
    assert r1["evidence_validation"]["valid"] is True and r1["role_attribution_errors"] == []

    # 幂等重试：同一输入指纹直接复用，不产生新版本
    r1b = om.generate_review("run_r7")
    assert r1b["reused"] is True and r1b["review_run"]["review_run_id"] == rr1
    # 强制重跑创建 v2，不覆盖旧版本
    r2 = om.generate_review("run_r7", force_rerun=True)
    rr2 = r2["review_run"]["review_run_id"]
    assert r2["reused"] is False and r2["review_run"]["version_no"] == 2 and rr2 != rr1
    assert len(om.list_reviews("run_r7")["reviews"]) == 2

    # 人工确认/修改/幂等/撤销
    q = r2["questions"][0]
    op = r2["teacher_opinions"][0]
    upd = om.update_review_item(q["item_id"], {"review_status": "confirmed"})
    assert upd["already"] is False and upd["item"]["review_status"] == "confirmed"
    assert om.update_review_item(q["item_id"], {"review_status": "confirmed"})["already"] is True
    upd2 = om.update_review_item(op["item_id"], {"review_status": "confirmed", "confirmed_text": "人工确认：补充消融实验"})
    assert upd2["item"]["confirmed_text"] == "人工确认：补充消融实验"
    undo = om.undo_review_item(op["item_id"])
    assert undo["already"] is False and undo["item"]["review_status"] == "pending_confirmation"
    assert undo["item"]["confirmed_text"] == op["confirmed_text"]
    assert om.undo_review_item(op["item_id"])["already"] is True

    # 重跑 v3 后，v1 的人工确认仍保留
    q_v1 = r1["questions"][0]
    om.update_review_item(q_v1["item_id"], {"review_status": "confirmed"})
    r3 = om.generate_review("run_r7", force_rerun=True)
    assert r3["review_run"]["version_no"] == 3
    v1_again = om.get_review("run_r7", rr1)
    assert next(i for i in v1_again["questions"] if i["item_id"] == q_v1["item_id"])["review_status"] == "confirmed"
    assert om.get_review("run_r7")["review_run"]["review_run_id"] == r3["review_run"]["review_run_id"]

    # 修改回答关联问题并撤销
    # 构造第二个问题以测试改配
    insert_segment(om, "ds_r7", "run_r7", "seg_t3", 5, "那你怎么验证效果？", speaker_cluster="spk_t", role="teacher")
    insert_segment(om, "ds_r7", "run_r7", "seg_s4", 6, "我会用合成测试验证。", speaker_cluster="spk_s", role="student")
    r4 = om.generate_review("run_r7")  # 输入变化自动新版本，不污染旧版本
    assert r4["review_run"]["version_no"] == 4 and r4["reused"] is False
    assert len(r4["questions"]) == 2
    ans = next(i for i in r4["answers"] if i["item_type"] == "student_answer" and "合成测试" in i["quote_text"])
    q1 = r4["questions"][0]
    q2 = r4["questions"][1]
    assert ans["question_id"] == q2["item_id"]
    moved = om.update_review_item(ans["item_id"], {"question_id": q1["item_id"]})
    assert moved["item"]["question_id"] == q1["item_id"]
    rr4 = r4["review_run"]["review_run_id"]
    after_move = om.get_review("run_r7", rr4)
    assert ans["evidence_segment_ids"][0] in next(q for q in after_move["questions"] if q["item_id"] == q1["item_id"])["answer_segment_ids"]
    # 撤销改配恢复原问题
    und = om.undo_review_item(ans["item_id"])
    assert und["item"]["question_id"] == q2["item_id"]
    with pytest.raises(OfflineError) as ei:
        om.update_review_item(ans["item_id"], {"question_id": "not_exist"})
    assert ei.value.code == "question_not_found"
    with pytest.raises(OfflineError) as ei2:
        om.update_review_item(ans["item_id"], {"review_status": "bad"})
    assert ei2.value.code == "invalid_review_status"

    # 重启持久化
    om.update_review_item(q1["item_id"], {"review_status": "confirmed"})
    mgr2 = DefenseSessionManager(data_dir)
    om2 = OfflineManager(mgr2, fake=True, auto_start=False)
    got = om2.get_review("run_r7", rr4)
    assert next(i for i in got["questions"] if i["item_id"] == q1["item_id"])["review_status"] == "confirmed"
    assert len(om2.list_reviews("run_r7")["reviews"]) == 4
    try:
        om2.stop(timeout=1.0)
    except Exception:
        pass
    mgr2.close()


def test_review_export_and_invalid_evidence_refusal_and_session_cleanup(env):
    data_dir, mgr, om = env
    r = om.generate_review("run_r7")
    rr = r["review_run"]["review_run_id"]
    name, mime, data = om.export_review(rr, "json")
    payload = json.loads(data.decode("utf-8"))
    assert payload["export_type"] == "earwhisper_round7_defense_review"
    assert payload["teacher_opinions"][0]["is_teacher_quote"] is True
    assert payload["ai_suggestions"][0]["is_teacher_quote"] is False
    assert payload["evidence_validation"]["valid"] is True
    assert "不是老师原话" in payload["disclaimer"]
    _, _, md = om.export_review(rr, "md")
    md_text = md.decode("utf-8")
    assert "老师明确修改要求（原话证据" in md_text
    assert "AI 推导建议" in md_text and "不是老师原话" in md_text
    assert "证据分段索引" in md_text and "seg_t2" in md_text and "WAV" in md_text

    # 直接污染数据库证据引用后，导出验证器拒绝导出
    with om._lock():
        conn = om._conn()
        conn.execute("UPDATE review_items SET evidence_segment_ids='[\"ghost_seg\"]' WHERE item_id=?",
                     (r["questions"][0]["item_id"],))
        conn.commit()
    with pytest.raises(OfflineError) as ei:
        om.export_review(rr, "json")
    assert ei.value.code == "invalid_evidence_in_export" and ei.value.http_status == 422

    # 删除会话清理复盘数据
    assert mgr.delete_session("ds_r7") is True
    with om._lock():
        conn = om._conn()
        for table in ("review_runs", "review_items", "review_actions"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE session_id='ds_r7'").fetchone()[0] == 0


def test_review_api_flow_and_health(client):
    h = client.get("/api/health").json()
    assert h["barge_policy"]["name"] == "r53_b_vad_confirm"
    assert h["review"]["llm_used"] is False and h["review"]["enabled"] is True
    st = client.get("/api/review/status")
    assert st.status_code == 200 and st.json()["llm_used"] is False
    gen = client.post("/api/offline/runs/run_r7/review", json={})
    assert gen.status_code == 200, gen.text
    body = gen.json()
    rr = body["review_run"]["review_run_id"]
    assert body["reused"] is False and body["questions"] and body["teacher_opinions"]
    qid = body["questions"][0]["item_id"]
    # 幂等
    assert client.post("/api/offline/runs/run_r7/review", json={}).json()["reused"] is True
    # 查询/列表
    assert client.get(f"/api/offline/runs/run_r7/review?review_run_id={rr}").status_code == 200
    assert client.get(f"/api/review/runs/{rr}").json()["review_run"]["review_run_id"] == rr
    assert client.get("/api/offline/runs/run_r7/reviews").json()["count"] == 1
    # 确认/撤销
    up = client.patch(f"/api/review/runs/{rr}/items/{qid}", json={"review_status": "confirmed"})
    assert up.status_code == 200 and up.json()["item"]["review_status"] == "confirmed"
    und = client.post(f"/api/review/runs/{rr}/items/{qid}/undo")
    assert und.status_code == 200 and und.json()["item"]["review_status"] == "pending_confirmation"
    # 导出
    ex = client.get(f"/api/review/runs/{rr}/export?format=json")
    assert ex.status_code == 200 and "earwhisper_round7_defense_review" in ex.text
    exm = client.get(f"/api/review/runs/{rr}/export?format=md")
    assert exm.status_code == 200 and "AI 推导建议" in exm.text and "不是老师原话" in exm.text
    assert client.get(f"/api/review/runs/{rr}/export?format=pdf").status_code == 400
    # 错误路径
    assert client.patch(f"/api/review/runs/{rr}/items/{qid}", json={"unknown": 1}).status_code == 400
    assert client.patch(f"/api/review/runs/{rr}/items/{qid}", json={"review_status": "bad"}).status_code == 400
    assert client.post("/api/offline/runs/run_missing/review", json={}).status_code == 404


def test_legacy_sqlite_database_migrates_review_tables_without_data_loss(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    mgr = DefenseSessionManager(data_dir)
    mgr.create_session("ds_legacy", "旧库会话", recording_enabled=True)
    db_path = mgr.db_path
    mgr.close()
    # 模拟 Round 6/更早版本数据库：移除 R7 新增表，仅保留旧会话数据
    conn = sqlite3.connect(str(db_path))
    for t in ("review_actions", "review_items", "review_runs"):
        conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM defense_sessions WHERE session_id='ds_legacy'").fetchone()[0] == 1
    conn.close()
    # 用当前代码重新打开旧库：应自动增量建表且不破坏旧数据
    mgr2 = DefenseSessionManager(data_dir)
    try:
        conn = sqlite3.connect(str(db_path))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        row = conn.execute("SELECT title FROM defense_sessions WHERE session_id='ds_legacy'").fetchone()
        conn.close()
        assert {"review_actions", "review_items", "review_runs"}.issubset(tables)
        assert row and row[0] == "旧库会话"
    finally:
        mgr2.close()
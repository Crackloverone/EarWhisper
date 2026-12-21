# -*- coding: utf-8 -*-
"""Round 6：术语库、拼音/字形候选、本地检索、约束保护、人工确认与 API 回归。"""
from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.app import app
from backend.correction import (
    CALIBRATION_STATUS, correction_env_config, generate_candidates, validate_suggestion,
)
from backend.defense import DefenseSessionManager
from backend.offline import OfflineError, OfflineManager
from backend.storage import ScriptStore
from conftest import DummyEngine, DummyLLM, DummyTTS


def insert_run(om: OfflineManager, session_id: str, run_id: str, version_no: int = 1):
    now = 1000.0 + version_no
    with om._lock():
        conn = om._conn()
        conn.execute(
            "INSERT INTO offline_runs (run_id, job_id, session_id, version_no, audio_digest, audio_path,"
            " model_revision, config_json, config_digest, speaker_status, summary_json, created_at, completed_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, "job_" + run_id, session_id, version_no, "digest", "recording.wav", "r6-test",
             "{}", "cfg", "completed", "{}", now, now))
        conn.commit()


def insert_segment(om: OfflineManager, session_id: str, run_id: str, segment_id: str, index: int,
                   raw_text: str, *, speaker_cluster: str = "spk_0", role: str = "student",
                   quality_flags: list | None = None):
    with om._lock():
        conn = om._conn()
        conn.execute(
            "INSERT INTO offline_segments (segment_id, run_id, session_id, seg_index, source_track,"
            " start_sample, end_sample, wav_start_sample, wav_end_sample, start_ms, end_ms, time_source,"
            " asr_text, raw_text, speaker_cluster, role, role_source, quality_flags, model_revision, speaker_score)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (segment_id, run_id, session_id, index, "offline", index * 16000, (index + 1) * 16000,
             index * 16000, (index + 1) * 16000, index * 1000, (index + 1) * 1000, "model_token_timestamp",
             raw_text, raw_text, speaker_cluster, role, "manual", json.dumps(quality_flags or []), "r6-test", 0.9))
        conn.commit()


@pytest.fixture
def env(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    mgr = DefenseSessionManager(data_dir)
    mgr.create_session("ds_r6", "Round6 测试答辩", recording_enabled=True)
    om = OfflineManager(mgr, fake=True, auto_start=False)
    insert_run(om, "ds_r6", "run_v1", 1)
    insert_run(om, "ds_r6", "run_v2", 2)
    insert_segment(om, "ds_r6", "run_v1", "seg_noise", 0,
                   "我在测试中加入了不同类型和不同信噪笔的噪声，并对比了开源模型的性能。")
    insert_segment(om, "ds_r6", "run_v1", "seg_split", 1,
                   "我采用语音质量感知评估和短时客观可懂度两个指标，并按照说话人无关的方式划分训练、集合测试集。",
                   speaker_cluster="spk_1", role="teacher")
    insert_segment(om, "ds_r6", "run_v1", "seg_ok", 2, "目前只做了十六次合成测试，还没有开展真人实验。")
    insert_segment(om, "ds_r6", "run_v2", "seg_v2", 0, "这里讨论了事实和实时系统，以及PEQS指标。")
    yield data_dir, mgr, om
    try:
        om.stop(timeout=1.0)
    except Exception:
        pass
    try:
        mgr.close()
    except Exception:
        pass


def import_common_terms(om: OfflineManager):
    return om.import_terms({
        "authorized": True, "source_type": "term_list", "name": "答辩术语表",
        "location": "答辩稿§3 / 术语清单", "text": "信噪比\n训练集和测试集\n实时\nParaformer\nPESQ\n调查\n重庆",
        "terms": [
            {"term": "信噪比", "domain": "metric"},
            {"term": "训练集和测试集", "domain": "experiment"},
            {"term": "实时"}, {"term": "Paraformer", "aliases": ["pareformer"]},
            {"term": "PESQ"}, {"term": "调查"}, {"term": "重庆"},
        ],
    })


# ---------------------------------------------------------------- R6A 术语库与候选召回
def test_term_source_requires_explicit_authorization_and_traces(env):
    data_dir, mgr, om = env
    with pytest.raises(OfflineError) as ei:
        om.import_terms({"source_type": "term_list", "text": "信噪比", "authorized": False})
    assert ei.value.code == "source_not_authorized" and ei.value.http_status == 403
    with pytest.raises(OfflineError) as ei2:
        om.import_terms({"authorized": True, "source_type": "chat_history", "text": "信噪比"})
    assert ei2.value.code == "invalid_source_type"

    r = om.import_terms({
        "authorized": True, "source_type": "defense_script", "name": "我的答辩稿",
        "location": "答辩稿第3页", "text": "本课题研究信噪比和训练集和测试集，使用PESQ指标。",
    })
    assert r["authorized"] is True and r["source_id"].startswith("src_")
    listed = om.list_terms()
    assert listed["count"] >= 1
    t = next(x for x in listed["terms"] if x["term"] == "信噪比")
    for field in ("term_id", "term", "normalized_term", "pinyin", "aliases", "domain",
                  "source_id", "source_location", "source_type", "created_at", "updated_at", "enabled"):
        assert field in t
    assert t["source_id"] == r["source_id"] and t["source_location"] == "答辩稿第3页"
    assert t["source_type"] == "defense_script" and t["enabled"] is True
    assert listed["sources"][0]["authorized"] == 1


def test_duplicate_terms_deduplicated_in_candidates_and_manual_term(env):
    data_dir, mgr, om = env
    a = om.import_terms({"authorized": True, "source_type": "manual", "text": "信噪比",
                         "terms": [{"term": "信噪比"}], "location": "manual"})
    b = om.import_terms({"authorized": True, "source_type": "term_list", "text": "信噪比",
                         "terms": [{"term": "信噪比"}], "location": "upload:p3"})
    assert a["source_id"] != b["source_id"]
    assert om.list_terms()["count"] == 2
    res = om.generate_suggestions("run_v1", segment_id="seg_noise")
    noise = [s for s in res["suggestions"] if s["proposed_span"] == "信噪比"]
    assert len(noise) == 1
    assert noise[0]["original_span"] == "信噪笔"
    assert len(noise[0]["evidence_features"]["term_sources"]) == 2
    added = om.add_manual_term({"term": "消融实验", "aliases": ["消融"], "domain": "experiment"})
    assert added["term_count"] == 1 and added["terms"][0]["source_type"] == "manual"
    tid = added["terms"][0]["term_id"]
    assert om.update_term(tid, {"enabled": False})["term"]["enabled"] is False
    assert om.delete_term(tid)["ok"] is True


def test_candidate_contract_and_real_round5_errors(env):
    data_dir, mgr, om = env
    import_common_terms(om)
    res = om.generate_suggestions("run_v1")
    by_seg = {}
    for s in res["suggestions"]:
        by_seg.setdefault(s["segment_id"], []).append(s)
    noise = by_seg["seg_noise"][0]
    assert (noise["original_span"], noise["proposed_span"]) == ("信噪笔", "信噪比")
    for f in ("suggestion_id", "run_id", "segment_id", "original_span", "proposed_span",
              "start_char", "end_char", "candidate_sources", "evidence_features",
              "confidence_score", "confidence_calibration_status", "risk_flags", "review_status"):
        assert f in noise
    assert noise["confidence_calibration_status"] == CALIBRATION_STATUS == "uncalibrated_ranking_only"
    assert noise["score_label"] == "排序分（未校准，不是正确概率）"
    assert noise["requires_manual_confirmation"] is True and noise["auto_apply_allowed"] is False
    assert {"pinyin_exact", "local_retrieval"} <= set(noise["candidate_sources"])
    ret = noise["evidence_features"]["retrieval_evidence"]
    assert ret and all({"source_id", "source_location", "text", "score", "matched_tokens", "match_reason"} <= set(x) for x in ret)
    split = by_seg["seg_split"][0]
    assert (split["original_span"], split["proposed_span"]) == ("训练、集合测试集", "训练集和测试集")
    assert "seg_ok" not in by_seg  # 正确原文无误建议
    # 原始 raw_text 不被自动覆盖
    detail = om.get_run("run_v1")
    seg0 = next(s for s in detail["segments"] if s["segment_id"] == "seg_noise")
    assert "信噪笔" in seg0["raw_text"] and seg0["raw_text"] == seg0["text"]
    assert "信噪比" in seg0["suggested_text"] and seg0["confirmed_text"] == seg0["raw_text"]


def test_no_forced_homophone_correction_english_polyphone_and_incomplete(env):
    data_dir, mgr, om = env
    import_common_terms(om)
    res = om.generate_suggestions("run_v2")
    sugs = res["suggestions"]
    # 事实/实时 两字纯同音不同义：不形成候选；正确出现的调查/重庆不被修改
    assert not any(s["original_span"] == "事实" for s in sugs)
    assert not any(s["original_span"] in ("调查", "重庆") for s in sugs)
    # 英文缩写误拼
    assert any(s["original_span"] == "PEQS" and s["proposed_span"] == "PESQ" for s in sugs)
    # 不在术语库的词：不生成
    cfg = correction_env_config({})
    terms, chunks = om._authorized_terms_and_chunks(mgr._conn)
    absent = generate_candidates("这里出现了未收录的术语哈希锦鲤。", terms, chunks, config=cfg)
    assert absent["candidates"] == []
    # 不完整 ASR 片段不补写
    frag = generate_candidates("下面介绍信噪", terms, chunks, config=cfg)
    assert not any(c["proposed_span"] == "信噪比" for c in frag["candidates"])
    # 别名/acronym
    alias = generate_candidates("我们使用了pareformer模型。", terms, chunks, config=cfg)
    assert any(c["original_span"] == "pareformer" and c["proposed_span"] == "Paraformer" for c in alias["candidates"])


def test_multispeaker_segments_isolated_and_empty_kb(env):
    data_dir, mgr, om = env
    empty = om.generate_suggestions("run_v1")
    assert empty["suggestions"] == [] and empty["diagnostics"]["empty_knowledge_base"] is True
    import_common_terms(om)
    res = om.generate_suggestions("run_v1")
    assert any(s["segment_id"] == "seg_noise" for s in res["suggestions"])
    assert any(s["segment_id"] == "seg_split" for s in res["suggestions"])
    detail = om.get_run("run_v1")
    s0 = next(s for s in detail["segments"] if s["segment_id"] == "seg_noise")
    s1 = next(s for s in detail["segments"] if s["segment_id"] == "seg_split")
    assert s0["speaker_cluster"] == "spk_0" and s0["role"] == "student"
    assert s1["speaker_cluster"] == "spk_1" and s1["role"] == "teacher"
    # 多说话人交替不会跨段替换
    for s in res["suggestions"]:
        seg = s0 if s["segment_id"] == "seg_noise" else s1
        assert seg["raw_text"][s["start_char"]:s["end_char"]] == s["original_span"]


def test_pinyin_unavailable_degrades_explicitly_and_disable_switch(env):
    data_dir, mgr, om = env
    import_common_terms_with_alias = om.import_terms({
        "authorized": True, "source_type": "term_list", "text": "信噪比 Paraformer",
        "terms": [{"term": "信噪比"}, {"term": "Paraformer", "aliases": ["pareformer"]}], "location": "fixture",
    })
    assert import_common_terms_with_alias["term_count"] == 2
    cfg = correction_env_config({"EARWHISPER_CORRECTION_MODE": "pinyin"})
    terms, chunks = om._authorized_terms_and_chunks(mgr._conn)
    degraded = generate_candidates("信噪笔和pareformer", terms, chunks, config=cfg, pinyin_available=False)
    assert degraded["diagnostics"]["pinyin_available"] is False
    assert "pinyin_dependency_unavailable" in degraded["diagnostics"]["degradation_notes"]
    assert degraded["candidates"] == []  # 纯拼音模式下明确无候选，而不是假装成功
    dict_cfg = correction_env_config({"EARWHISPER_CORRECTION_MODE": "dictionary"})
    ok = generate_candidates("信噪笔和pareformer", terms, chunks, config=dict_cfg, pinyin_available=False)
    assert any(c["proposed_span"] == "Paraformer" and "dictionary_alias" in c["candidate_sources"] for c in ok["candidates"])
    # env 关闭与非法值回退
    off = correction_env_config({"EARWHISPER_CORRECTION_ENABLED": "0"})
    assert off["enabled"] is False and "correction_disabled" in off["degradation_notes"]
    bad = correction_env_config({"EARWHISPER_CORRECTION_MODE": "not-a-mode"})
    assert bad["mode"] == "retrieval" and bad["degraded"] is True
    assert "invalid_mode_fallback" in bad["degradation_notes"][0]


def test_ablation_modes_sources_differ():
    terms = [{"term_id": "t1", "term": "信噪比", "normalized_term": "信噪比", "pinyin_json": ["xin", "zao", "bi"],
              "aliases": ["信噪比"], "source_id": "s1", "source_name": "术语表", "source_type": "term_list",
              "source_location": "p1", "enabled": 1}]
    chunks = [{"chunk_id": "c1", "source_id": "s1", "source_name": "术语表", "source_type": "term_list",
               "location": "chars:0-10", "text": "信噪比是衡量噪声的指标。"}]
    text = "这里提到信噪笔的测试。"
    seen = {}
    for mode in ("dictionary", "pinyin", "dict_pinyin", "retrieval"):
        cfg = correction_env_config({"EARWHISPER_CORRECTION_MODE": mode})
        r = generate_candidates(text, terms, chunks, config=cfg)
        seen[mode] = r["candidates"]
    assert seen["dictionary"] == []
    assert seen["pinyin"] and "pinyin_exact" in seen["pinyin"][0]["candidate_sources"]
    assert "local_retrieval" not in seen["pinyin"][0]["candidate_sources"]
    assert "local_retrieval" in seen["retrieval"][0]["candidate_sources"]
    assert seen["retrieval"][0]["confidence_score"] >= seen["dict_pinyin"][0]["confidence_score"]


# ---------------------------------------------------------------- R6B 安全约束
def test_protected_tokens_and_sentence_edits_are_blocked_from_auto_apply():
    text = "这个结论不能改，只做了3组实验，为什么不用信噪比？"
    cases = [
        ("不能", "能"), ("只", "仅"), ("3组", "3个"), ("为什么", "这里"),
    ]
    for orig, prop in cases:
        start = text.index(orig)
        end = start + len(orig)
        ok, flags, extra = validate_suggestion(text, start, end, orig, prop, term={})
        assert ok is True
        assert any(f.startswith("protected_") for f in flags), (orig, prop, flags)
        assert extra["auto_apply_allowed"] is False and extra["requires_manual_confirmation"] is True
    # 新增整句/句号直接拒绝
    ok2, flags2, _ = validate_suggestion("测试文本", 0, 2, "测试", "测试。这是补写的整句", term={})
    assert ok2 is False and "sentence_level_edit_forbidden" in flags2
    # 人名/项目名需要人工确认
    ok3, flags3, extra3 = validate_suggestion("这是宁大项目", 2, 4, "宁大", "宁大", term={})
    assert ok3 is False  # unchanged
    ok4, flags4, _ = validate_suggestion("信噪笔", 0, 3, "信噪笔", "信噪比", term={"domain": "project_name"})
    assert ok4 is True and "protected_entity_requires_review" in flags4


# ---------------------------------------------------------------- R6C 人工确认/版本/持久化/导出/删除
def test_accept_reject_undo_idempotent_conflict_and_version_isolation(env):
    data_dir, mgr, om = env
    import_common_terms(om)
    res = om.generate_suggestions("run_v1", segment_id="seg_noise")
    sug = res["suggestions"][0]
    sid = sug["suggestion_id"]

    # 先拒绝，再接受（允许人工改变决定）；拒绝幂等
    r1 = om.reject_suggestion(sid)
    assert r1["suggestion"]["review_status"] == "rejected" and r1["already"] is False
    r2 = om.reject_suggestion(sid)
    assert r2["already"] is True
    a = om.accept_suggestion(sid)
    assert a["suggestion"]["review_status"] == "accepted" and a["already"] is False
    a2 = om.accept_suggestion(sid)
    assert a2["already"] is True and a2["edit_id"] == a["edit_id"]
    with om._lock():
        edits = om._conn().execute("SELECT * FROM offline_segment_edits WHERE run_id='run_v1' AND segment_id='seg_noise'").fetchall()
    assert len(edits) == 1 and edits[0]["reverted"] == 0
    detail = om.get_run("run_v1")
    seg = next(s for s in detail["segments"] if s["segment_id"] == "seg_noise")
    assert "信噪比" in seg["text"] and "信噪笔" in seg["raw_text"]
    assert seg["confirmed_text"] == seg["text"] and "信噪比" in seg["suggested_text"]
    assert seg["speaker_cluster"] == "spk_0" and seg["role"] == "student"  # 不改说话人/角色
    # 已接受不能直接拒绝
    with pytest.raises(OfflineError) as ei:
        om.reject_suggestion(sid)
    assert ei.value.code == "accepted_requires_undo"
    # 撤销接受恢复原文，二次撤销幂等
    u = om.undo_suggestion(sid)
    assert u["already"] is False and u["suggestion"]["review_status"] == "suggested"
    seg = next(s for s in om.get_run("run_v1")["segments"] if s["segment_id"] == "seg_noise")
    assert seg["text"] == seg["raw_text"]
    assert om.undo_suggestion(sid)["already"] is True

    # 既有手工修改冲突时不静默覆盖
    om.edit_segment("run_v1", "seg_noise", text="人工已经把信噪笔改成其他表述。")
    with pytest.raises(OfflineError) as ei2:
        om.accept_suggestion(sid)
    assert ei2.value.code == "manual_edit_conflict" and ei2.value.http_status == 409
    seg = next(s for s in om.get_run("run_v1")["segments"] if s["segment_id"] == "seg_noise")
    assert seg["text"] == "人工已经把信噪笔改成其他表述。"
    # 撤销人工修改后建议仍可接受
    om.undo_segment("run_v1", "seg_noise")
    assert om.accept_suggestion(sid)["suggestion"]["review_status"] == "accepted"

    # 版本隔离：run_v2 建议不影响 run_v1；重跑新版本不污染旧版本
    res2 = om.generate_suggestions("run_v2")
    assert res2["suggestions"] and all(s["run_id"] == "run_v2" for s in res2["suggestions"])
    v1_ids = {s["suggestion_id"] for s in om.list_suggestions("run_v1")["suggestions"]}
    v2_ids = {s["suggestion_id"] for s in om.list_suggestions("run_v2")["suggestions"]}
    assert v1_ids.isdisjoint(v2_ids)
    assert om.list_suggestions("run_v1")["suggestions"][0]["run_id"] == "run_v1"


def test_restart_persistence_export_and_delete_cleanup(env):
    data_dir, mgr, om = env
    import_common_terms(om)
    res = om.generate_suggestions("run_v1")
    accepted = om.accept_suggestion(next(s for s in res["suggestions"] if s["segment_id"] == "seg_noise")["suggestion_id"])
    assert accepted["edit_id"]

    # 模拟重启：重新打开同一 SQLite
    mgr2 = DefenseSessionManager(data_dir)
    om2 = OfflineManager(mgr2, fake=True, auto_start=False)
    sugs = om2.list_suggestions("run_v1")["suggestions"]
    assert any(s["review_status"] == "accepted" for s in sugs)
    detail = om2.get_run("run_v1")
    seg = next(s for s in detail["segments"] if s["segment_id"] == "seg_noise")
    assert "信噪比" in seg["text"] and "信噪笔" in seg["raw_text"]
    # 导出 JSON/MD 区分三层文本与建议依据
    name, mime, data = om2.export_run("run_v1", "json")
    payload = json.loads(data.decode("utf-8"))
    es = next(s for s in payload["segments"] if s["segment_id"] == "seg_noise")
    for f in ("raw_text", "suggested_text", "confirmed_text", "suggestions"):
        assert f in es
    assert "三层文本严格区分" in payload["note"]
    _, _, md = om2.export_run("run_v1", "md")
    md_text = md.decode("utf-8")
    assert "原始模型文本" in md_text and "系统建议文本" in md_text and "人工确认文本" in md_text
    # 删除会话清理关联建议与动作，不影响全局术语库
    ok = mgr2.delete_session("ds_r6")
    assert ok is True
    with om2._lock():
        conn = om2._conn()
        assert conn.execute("SELECT COUNT(*) FROM correction_suggestions WHERE session_id='ds_r6'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM correction_actions WHERE session_id='ds_r6'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM project_terms").fetchone()[0] >= 1
    try:
        om2.stop(timeout=1.0)
    except Exception:
        pass
    mgr2.close()


# ---------------------------------------------------------------- REST API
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


def test_api_terms_suggestions_and_review_flow(client):
    r = client.post("/api/terms/import", json={
        "authorized": True, "source_type": "term_list", "name": "API术语", "location": "p1",
        "text": "信噪比\nPESQ", "terms": [{"term": "信噪比"}, {"term": "PESQ"}],
    })
    assert r.status_code == 200 and r.json()["term_count"] == 2
    assert client.post("/api/terms/import", json={"authorized": False, "source_type": "term_list", "text": "x"}).status_code == 403
    assert client.get("/api/terms").json()["count"] == 2
    assert client.get("/api/correction/status").status_code == 200

    gen = client.post("/api/offline/runs/run_v1/suggestions", json={"segment_id": "seg_noise"})
    assert gen.status_code == 200
    body = gen.json()
    assert body["auto_apply"] is False and body["suggestions"]
    sid = body["suggestions"][0]["suggestion_id"]
    assert body["suggestions"][0]["confidence_calibration_status"] == "uncalibrated_ranking_only"

    listed = client.get("/api/offline/runs/run_v1/suggestions").json()
    assert any(s["suggestion_id"] == sid for s in listed["suggestions"])
    acc = client.post(f"/api/offline/suggestions/{sid}/accept")
    assert acc.status_code == 200 and acc.json()["suggestion"]["review_status"] == "accepted"
    assert client.post(f"/api/offline/suggestions/{sid}/accept").json()["already"] is True
    und = client.post(f"/api/offline/suggestions/{sid}/undo")
    assert und.status_code == 200 and und.json()["suggestion"]["review_status"] == "suggested"
    rej = client.post(f"/api/offline/suggestions/{sid}/reject")
    assert rej.status_code == 200 and rej.json()["suggestion"]["review_status"] == "rejected"

    detail = client.get("/api/offline/sessions/ds_r6/transcript?run_id=run_v1").json()
    seg = next(s for s in detail["run"]["segments"] if s["segment_id"] == "seg_noise")
    assert seg["raw_text"] and "suggested_text" in seg and "confirmed_text" in seg
    h = client.get("/api/health").json()
    assert h["barge_policy"]["name"] == "r53_b_vad_confirm"
    assert "correction" in h
    assert h["correction"]["mode"] == "retrieval"
    assert h["correction"]["confidence_calibration_status"] == CALIBRATION_STATUS
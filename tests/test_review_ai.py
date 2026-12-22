# -*- coding: utf-8 -*-
"""答辩复盘 AI 推导建议：本地 Qwen 证据约束生成与规则兜底测试。"""
from __future__ import annotations

import asyncio
import json
import time

from backend.defense import DefenseSessionManager
from backend.offline_manager import OfflineManager
from backend.review import AI_DISCLAIMER
from backend.review_ai import (
    build_ai_suggestion_prompt, collect_ai_anchors, parse_ai_suggestion_response,
)


class StubQwen:
    def __init__(self, raw: str = "", error: Exception | None = None):
        self.ollama_ok = True
        self.ollama_model = "qwen2.5:3b"
        self.raw = raw
        self.error = error
        self.calls: list[dict] = []

    async def complete(self, system_prompt, user_prompt, **kwargs):
        self.calls.append({"system": system_prompt, "user": user_prompt, "kwargs": kwargs})
        if self.error:
            raise self.error
        return self.raw, "qwen2.5:3b", "ollama"


def _make_offline(tmp_path, run_id: str, segments: list[tuple[str, str]]):
    """segments: [(role, text), ...]，创建最小可复盘的离线转写 run。"""
    mgr = DefenseSessionManager(tmp_path)
    off = OfflineManager(mgr, fake=True)
    conn = off._conn()
    now = time.time()
    duration_ms = 3000 * len(segments)
    conn.execute(
        "INSERT INTO offline_runs (run_id, job_id, session_id, version_no, audio_digest, audio_path,"
        " model_revision, config_json, config_digest, speaker_status, summary_json, created_at, completed_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, f"job_{run_id}", "ds_test", 1, "digest", "x.wav", "rev", "{}", "cfg", "not_requested",
         json.dumps({"audio": {"timeline_duration_ms": duration_ms, "wav_duration_ms": duration_ms}}), now, now))
    for i, (role, text) in enumerate(segments):
        start_ms = i * 3000
        end_ms = start_ms + 2500
        conn.execute(
            "INSERT INTO offline_segments (segment_id, run_id, session_id, seg_index, source_track,"
            " start_sample, end_sample, wav_start_sample, wav_end_sample, start_ms, end_ms, time_source,"
            " asr_text, raw_text, speaker_cluster, role, role_source, quality_flags, model_revision, speaker_score)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"{run_id}_s{i:03d}", run_id, "ds_test", i, "offline", start_ms * 16, end_ms * 16,
             start_ms * 16, end_ms * 16, start_ms, end_ms, "model_token_timestamp", text, text,
             "spk_student" if role == "student" else "spk_teacher", role, "voiceprint", "[]", "rev", 0.9))
    conn.commit()
    return off


TEACHER_QUESTION = "实际锻炼时很多人轻微晃动膝盖或者蹲到一半停住时你的算法怎么避免这种技术"
STUDENT_ANSWER = "我做了三重防抖机制双阈值滞回第二是进出状态都要连续三帧确认"
TEACHER_OPINION = "建议补充消融实验并给出不同信噪比下的误差分析"


def test_qwen_evidence_constrained_suggestion_for_answered_question(tmp_path):
    off = _make_offline(tmp_path, "run_q", [("teacher", TEACHER_QUESTION), ("student", STUDENT_ANSWER)])
    raw = json.dumps({
        "suggestions": [{
            "text": "可补充说明三重防抖机制的双阈值设置及在轻微晃动与半蹲停住场景下的对照验证。",
            "based_on_local_ids": ["q1", "a1"],
        }]
    }, ensure_ascii=False)
    llm = StubQwen(raw)
    out = asyncio.run(off.generate_review("run_q", llm=llm))

    assert out["reused"] is False
    assert len(out["ai_suggestions"]) == 1
    ai = out["ai_suggestions"][0]
    assert ai["ai_generated"] is True and ai["is_teacher_quote"] is False and ai["role"] == "ai"
    assert ai["quote_text"].startswith(AI_DISCLAIMER)
    assert ai["extraction_method"] == "llm_qwen_evidence_constrained"
    assert ai["metadata"]["generation_mode"] == "qwen_evidence_constrained"
    assert ai["metadata"]["llm_provider"] == "ollama"
    assert ai["metadata"]["llm_model"] == "qwen2.5:3b"
    assert ai["metadata"]["derived_from_item_local_ids"] == ["q1", "a1"]
    assert set(ai["evidence_segment_ids"]) == {"run_q_s000", "run_q_s001"}
    assert out["evidence_validation"]["valid"] is True
    assert out["pending_items"] == []
    assert not any((p.get("metadata") or {}).get("subtype") == "no_explicit_teacher_opinion"
                   for p in out["pending_items"])
    gen = out["review_run"]["summary"]["ai_suggestion_generation"]
    assert gen["llm_used"] is True and gen["engine"] == "qwen_evidence_constrained"
    assert gen["persisted_suggestion_count"] == 1
    assert out["review_run"]["summary"]["llm_used"] is True
    assert out["review_run"]["config"]["llm_used"] is True
    assert llm.calls and llm.calls[0]["kwargs"].get("json_mode") is True
    assert TEACHER_QUESTION in llm.calls[0]["user"] and STUDENT_ANSWER in llm.calls[0]["user"]
    assert "based_on_local_ids" in llm.calls[0]["user"]

    # 导出 Markdown 时，没有老师明确要求/待确认事项就不输出对应空板块，并动态重排章节编号
    _, _, md_bytes = off.export_review(out["review_run"]["review_run_id"], "md")
    md = md_bytes.decode("utf-8")
    assert "## 二、AI 推导建议" in md
    assert "## 三、证据分段索引" in md
    assert "## 二、老师明确修改要求" not in md and "## 三、待人工确认事项" not in md
    assert "未调用 LLM" not in md and "本地 Qwen 证据约束生成" in md

    # 相同输入与相同 Qwen 模型直接复用，不重复调用模型
    out2 = asyncio.run(off.generate_review("run_q", llm=llm))
    assert out2["reused"] is True and len(llm.calls) == 1

    # 拒绝老师问题后，引用它的 Qwen AI 建议自动失效（来源不再可信）
    q_item = out["questions"][0]
    upd = off.update_review_item(q_item["item_id"], {"review_status": "rejected"},
                                 review_run_id=out["review_run"]["review_run_id"])
    assert any(c["after_status"] == "rejected" for c in upd["cascade_ai"])
    after = off.get_review("run_q")
    assert after["ai_suggestions"][0]["review_status"] == "rejected"
    assert after["ai_suggestions"][0]["source_rejected"] is True


def test_qwen_fabricated_anchor_falls_back_to_deterministic_rule(tmp_path):
    off = _make_offline(tmp_path, "run_fb", [("teacher", TEACHER_OPINION), ("student", "好的，我回去补充实验。")])
    raw = json.dumps({
        "suggestions": [{
            "text": "补充一个并不存在的实验数据来证明效果。",
            "based_on_local_ids": ["op1", "fake_segment"],
        }]
    }, ensure_ascii=False)
    llm = StubQwen(raw)
    out = asyncio.run(off.generate_review("run_fb", llm=llm))
    assert out["evidence_validation"]["valid"] is True
    assert len(out["ai_suggestions"]) == 1
    ai = out["ai_suggestions"][0]
    assert ai["extraction_method"] == "deterministic_template_from_evidence"
    assert ai["metadata"]["generation_mode"] == "deterministic_rule_fallback"
    gen = out["review_run"]["summary"]["ai_suggestion_generation"]
    assert gen["llm_used"] is False and gen["fallback_used"] is True
    assert "unknown_based_on_local_ids" in gen["error"]
    assert "证据约束" in gen["fallback_reason"]


def test_no_local_qwen_uses_rule_fallback_without_crashing(tmp_path):
    off = _make_offline(tmp_path, "run_nollm", [("teacher", TEACHER_OPINION)])
    out = asyncio.run(off.generate_review("run_nollm", llm=None))
    assert out["evidence_validation"]["valid"] is True
    assert len(out["ai_suggestions"]) == 1
    ai = out["ai_suggestions"][0]
    assert ai["metadata"]["generation_mode"] == "deterministic_rule_fallback"
    gen = out["review_run"]["summary"]["ai_suggestion_generation"]
    assert gen["llm_used"] is False and gen["fallback_used"] is True
    assert "不可用" in gen["fallback_reason"]
    # 有真实老师明确要求时，导出仍保留该章节并顺延编号
    _, _, md_bytes = off.export_review(out["review_run"]["review_run_id"], "md")
    md = md_bytes.decode("utf-8")
    assert "## 二、老师明确修改要求" in md
    assert "## 三、AI 推导建议" in md
    assert "## 四、证据分段索引" in md
    assert "待人工确认事项" not in md


def test_unanswered_question_pending_kept_but_no_opinion_prompt_removed(tmp_path):
    off = _make_offline(tmp_path, "run_unans", [("teacher", TEACHER_QUESTION)])
    out = asyncio.run(off.generate_review("run_unans", llm=None))
    subtypes = [(p.get("metadata") or {}).get("subtype") for p in out["pending_items"]]
    assert "unanswered_question" in subtypes
    assert "no_explicit_teacher_opinion" not in subtypes
    _, _, md_bytes = off.export_review(out["review_run"]["review_run_id"], "md")
    md = md_bytes.decode("utf-8")
    assert "## 二、AI 推导建议" in md
    assert "## 三、待人工确认事项" in md
    assert "## 四、证据分段索引" in md
    assert "## 二、老师明确修改要求" not in md


def test_qwen_empty_suggestions_is_grounded_no_suggestion(tmp_path):
    # 已问答场景没有规则模板可兜底；Qwen 合法返回空列表时诚实保留“无建议”，不编造
    off = _make_offline(tmp_path, "run_empty", [("teacher", TEACHER_QUESTION), ("student", STUDENT_ANSWER)])
    llm = StubQwen(json.dumps({"suggestions": []}, ensure_ascii=False))
    out = asyncio.run(off.generate_review("run_empty", llm=llm))
    gen = out["review_run"]["summary"]["ai_suggestion_generation"]
    assert gen["llm_used"] is True and gen["engine"] == "qwen_evidence_constrained"
    assert gen["suggestion_count"] == 0
    assert out["ai_suggestions"] == []


def test_presentation_statements_not_included_in_defense_review(tmp_path):
    off = _make_offline(tmp_path, "run_pres", [
        ("student", "老师好我是徐展俊今天向大家汇报我的项目运动姿态实时检测与智能健身助手"),
        ("student", "首先看项目现状它已经不是概念原型而是一条从摄像头到训练记录完全跑通的本地系统全链路"),
        ("student", "我的演讲到此结束"),
        ("teacher", TEACHER_QUESTION),
        ("student", STUDENT_ANSWER),
    ])
    raw = json.dumps({
        "suggestions": [{
            "text": "可补充三重防抖机制在不同抖动幅度下的对照验证说明。",
            "based_on_local_ids": ["q1", "a1"],
        }]
    }, ensure_ascii=False)
    out = asyncio.run(off.generate_review("run_pres", llm=StubQwen(raw)))
    # 汇报开场白与结束语不进入答辩复盘的 answers / AI 锚点
    assert [a["item_type"] for a in out["answers"]] == ["student_answer"]
    assert all("老师好我是" not in (a.get("quote_text") or "") for a in out["answers"])
    assert all("我的演讲到此结束" not in (a.get("quote_text") or "") for a in out["answers"])
    assert out["ai_suggestions"] and out["ai_suggestions"][0]["metadata"]["derived_from_item_local_ids"] == ["q1", "a1"]
    assert "student_statement" not in (out["review_run"]["summary"]["diagnostics"].get("item_type_counts") or {})


def test_parse_ai_suggestion_response_evidence_constraints():
    from backend.review import make_review_items
    items = make_review_items([
        {"segment_id": "s0", "seg_index": 0, "start_ms": 0, "end_ms": 1000, "wav_start_ms": 0, "wav_end_ms": 1000,
         "text": TEACHER_QUESTION, "raw_text": TEACHER_QUESTION, "role": "teacher", "role_source": "voiceprint",
         "speaker_label": "评委1", "speaker_cluster": "spk1", "quality_flags": []},
        {"segment_id": "s1", "seg_index": 1, "start_ms": 1000, "end_ms": 2000, "wav_start_ms": 1000, "wav_end_ms": 2000,
         "text": STUDENT_ANSWER, "raw_text": STUDENT_ANSWER, "role": "student", "role_source": "voiceprint",
         "speaker_label": "学生", "speaker_cluster": "spk0", "quality_flags": []},
    ])["items"]
    anchors = collect_ai_anchors(items)
    assert {"q1", "a1"} <= {a["local_id"] for a in anchors}
    prompt = build_ai_suggestion_prompt(anchors)
    assert "teacher_question" in prompt and TEACHER_QUESTION in prompt
    assert "wav_start_ms" not in prompt  # 模型不接触原始音频范围

    ok, err = parse_ai_suggestion_response(json.dumps({
        "suggestions": [{"text": "补充双阈值滞回参数的实验对照说明。", "based_on_local_ids": ["q1", "a1"]}]
    }, ensure_ascii=False), anchors)
    assert err == "" and ok and ok[0]["based_on_local_ids"] == ["q1", "a1"]

    bad_unknown, err_unknown = parse_ai_suggestion_response(json.dumps({
        "suggestions": [{"text": "补充双阈值滞回参数的实验对照说明。", "based_on_local_ids": ["q1", "x99"]}]
    }, ensure_ascii=False), anchors)
    assert bad_unknown is None and "unknown_based_on_local_ids" in err_unknown

    bad_student_only, err_student = parse_ai_suggestion_response(json.dumps({
        "suggestions": [{"text": "仅复述学生回答内容重写一遍。", "based_on_local_ids": ["a1"]}]
    }, ensure_ascii=False), anchors)
    assert bad_student_only is None and "missing_teacher_anchor" in err_student

    bad_json, err_json = parse_ai_suggestion_response("这不是 JSON", anchors)
    assert bad_json is None and err_json.startswith("invalid_json")
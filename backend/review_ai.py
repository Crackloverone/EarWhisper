# -*- coding: utf-8 -*-
"""证据约束的 AI 推导建议：本地 Qwen 生成 + 服务端证据锚点校验。

约束边界（强制）：
- 模型输入只包含复盘引擎已抽取并通过角色/证据校验的锚点（老师问题、老师明确要求、学生回答/回应）；
- 模型只能从候选锚点 local_id 中选择 based_on_local_ids，不能直接指定证据分段/音频范围；
- 证据 segment_id 与音频范围由服务端从被引用锚点回填，模型无法伪造；
- 输出必须至少引用一个老师问题/老师明确要求锚点；任何非法/越界引用都会被拒绝；
- AI 建议永远是 ai_generated=true、is_teacher_quote=false，不得作为老师原话引用。
"""
from __future__ import annotations

import json
from typing import Any

from .review import AI_DISCLAIMER

AI_SUGGESTION_SYSTEM_PROMPT = """你是严谨的答辩复盘助理，只根据给定的“复盘证据锚点”生成证据约束的 AI 推导建议。
硬性规则：
1. 只能使用 items 中明确出现的信息，不得编造老师未说过的话、实验数据、指标、文献或答辩稿内容。
2. 每条建议必须给出 based_on_local_ids，且只能从 items 的 local_id 中选择，不能编造 ID；
   每条建议至少引用一个 type 为 teacher_question 或 teacher_opinion 的锚点。
3. 建议是“可供学生改进/补充”的 AI 推导，不是老师原话；不得把建议写成老师直接引语，不得冒充老师意见。
4. 如果现有证据不足以支撑有依据的建议，返回 {"suggestions": []}。
5. 只输出一个严格 JSON 对象，不要 Markdown 代码块、解释或额外文字。
输出格式：
{"suggestions":[{"text":"可执行的改进建议","based_on_local_ids":["q1","a1"]}]}
"""

MAX_TEACHER_ANCHORS = 8
MAX_STUDENT_ANCHORS = 3
MAX_ANCHOR_TEXT_CHARS = 260
MAX_SUGGESTIONS = 3
MAX_SUGGESTION_CHARS = 350

_TEACHER_TYPES = ("teacher_question", "teacher_opinion")
_STUDENT_TYPES = ("student_answer", "student_response")


def _clean_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


def _anchor_of_item(item: dict, *, linked_teacher_ids: list[str] | None = None) -> dict:
    return {
        "local_id": str(item.get("local_id") or ""),
        "type": str(item.get("item_type") or ""),
        "speaker_label": str(item.get("speaker_label") or ""),
        "text": _clean_text(item.get("quote_text") or item.get("confirmed_text") or "", MAX_ANCHOR_TEXT_CHARS),
        "evidence_segment_ids": list(item.get("evidence_segment_ids") or []),
        "source_audio_ranges": [dict(r) for r in (item.get("source_audio_ranges") or [])],
        "linked_teacher_ids": list(linked_teacher_ids or []),
    }


def collect_ai_anchors(items: list[dict]) -> list[dict]:
    """从已抽取的复盘项中收集可被 Qwen 引用的证据锚点（仅内部使用，含证据范围）。"""
    teacher_anchors: list[dict] = []
    student_anchors: list[dict] = []
    student_by_id: dict[str, dict] = {}
    for item in items or []:
        itype = item.get("item_type")
        if itype not in _TEACHER_TYPES + _STUDENT_TYPES:
            continue
        if not item.get("evidence_segment_ids"):
            continue
        local_id = str(item.get("local_id") or "")
        if not local_id:
            continue
        if itype in _TEACHER_TYPES:
            anchor = _anchor_of_item(item)
            teacher_anchors.append(anchor)
        else:
            md = item.get("metadata") or {}
            linked: list[str] = []
            for qid in md.get("linked_question_local_ids") or []:
                if str(qid) not in linked:
                    linked.append(str(qid))
            for qid in (item.get("parent_item_local_id"), item.get("local_question_id")):
                if qid and str(qid) not in linked:
                    linked.append(str(qid))
            anchor = _anchor_of_item(item, linked_teacher_ids=linked)
            student_anchors.append(anchor)
            student_by_id[local_id] = anchor

    selected_teachers = teacher_anchors[:MAX_TEACHER_ANCHORS]
    teacher_ids = {a["local_id"] for a in selected_teachers}
    # 将学生回答文本挂到对应老师锚点上下文里，并仅保留与已选老师锚点关联的学生锚点
    for a in selected_teachers:
        a["student_answers"] = [
            s["text"] for s in student_anchors
            if a["local_id"] in (s.get("linked_teacher_ids") or [])
        ][:3]
    selected_students = [
        s for s in student_anchors
        if any(lid in teacher_ids for lid in (s.get("linked_teacher_ids") or []))
    ][:MAX_STUDENT_ANCHORS]
    return selected_teachers + selected_students


def _public_anchor(anchor: dict) -> dict:
    """发送给模型的锚点视图：不暴露音频范围/分段 JSON，只保留可引用 ID、类型与文本。"""
    out = {
        "local_id": anchor["local_id"],
        "type": anchor["type"],
        "speaker_label": anchor.get("speaker_label") or "",
        "text": anchor.get("text") or "",
    }
    if anchor["type"] in _TEACHER_TYPES and anchor.get("student_answers"):
        out["student_answers"] = list(anchor["student_answers"])
    if anchor.get("linked_teacher_ids"):
        out["linked_teacher_ids"] = list(anchor["linked_teacher_ids"])
    return out


def build_ai_suggestion_prompt(anchors: list[dict]) -> str:
    payload = {
        "items": [_public_anchor(a) for a in anchors],
        "allowed_types_requirement": "每条建议至少引用 1 个 teacher_question 或 teacher_opinion 锚点",
        "max_suggestions": MAX_SUGGESTIONS,
    }
    return (
        "请根据以下证据锚点生成 1–3 条可执行的答辩改进建议。\n"
        "再次强调：只能引用 items 中存在的 local_id，每条建议必须给出 based_on_local_ids；"
        "不得编造老师原话、数据或事实；证据不足时返回 {\"suggestions\": []}；只输出严格 JSON 对象。\n"
        "输出格式：{\"suggestions\":[{\"text\":\"可执行的改进建议\",\"based_on_local_ids\":[\"q1\",\"a1\"]}]}\n"
        "证据锚点（JSON）：\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def _extract_json_object(raw: str) -> Any:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty_response")
    # 去掉 Markdown 代码围栏（如果有）
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("response_not_json_object")


def parse_ai_suggestion_response(raw: str, anchors: list[dict]) -> tuple[list[dict] | None, str]:
    """解析并校验 Qwen 输出。成功返回 (suggestions, "")；失败返回 (None, reason)。

    空 suggestions 是合法输出（表示证据不足），返回 ([], "")。
    """
    try:
        data = _extract_json_object(raw)
    except Exception as exc:
        return None, f"invalid_json:{exc}"
    if not isinstance(data, dict) or not isinstance(data.get("suggestions"), list):
        return None, "missing_suggestions_list"
    raw_items = data.get("suggestions") or []
    if not raw_items:
        return [], ""

    allowed = {a["local_id"]: a for a in anchors if a.get("local_id")}
    teacher_ids = {lid for lid, a in allowed.items() if a.get("type") in _TEACHER_TYPES}
    if not teacher_ids:
        return None, "no_teacher_anchor_available"

    valid: list[dict] = []
    seen_text: set[str] = set()
    rejected_reasons: list[str] = []
    for entry in raw_items:
        if len(valid) >= MAX_SUGGESTIONS:
            break
        if not isinstance(entry, dict):
            rejected_reasons.append("entry_not_object")
            continue
        text = str(entry.get("text") or "").strip()
        if text.startswith(AI_DISCLAIMER + "："):
            text = text[len(AI_DISCLAIMER) + 1:].strip()
        elif text.startswith(AI_DISCLAIMER):
            text = text[len(AI_DISCLAIMER):].lstrip("：: ").strip()
        if len(text) < 4:
            rejected_reasons.append("text_too_short")
            continue
        if len(text) > MAX_SUGGESTION_CHARS:
            text = text[:MAX_SUGGESTION_CHARS].rstrip()
        raw_ids = entry.get("based_on_local_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            rejected_reasons.append("missing_based_on_local_ids")
            continue
        cited: list[str] = []
        for x in raw_ids:
            lid = str(x or "").strip()
            if lid and lid not in cited:
                cited.append(lid)
        if not cited:
            rejected_reasons.append("missing_based_on_local_ids")
            continue
        unknown = [lid for lid in cited if lid not in allowed]
        if unknown:
            rejected_reasons.append(f"unknown_based_on_local_ids:{','.join(unknown)}")
            continue
        if not any(lid in teacher_ids for lid in cited):
            rejected_reasons.append("missing_teacher_anchor")
            continue
        if text in seen_text:
            continue
        seen_text.add(text)
        valid.append({"text": text, "based_on_local_ids": cited})

    if not valid:
        reason = ";".join(dict.fromkeys(rejected_reasons)) or "no_valid_suggestion"
        return None, f"all_suggestions_rejected:{reason}"
    return valid, ""


def build_ai_suggestion_items(suggestions: list[dict], anchors: list[dict], *,
                              provider: str, model: str, start_index: int = 1,
                              order_start: int = 0) -> list[dict]:
    """把校验后的建议构造成 review_items（证据分段/音频范围由服务端锚点回填）。"""
    by_id = {a["local_id"]: a for a in anchors if a.get("local_id")}
    out: list[dict] = []
    for idx, sug in enumerate(suggestions):
        cited_ids = [lid for lid in (sug.get("based_on_local_ids") or []) if lid in by_id]
        if not cited_ids:
            continue
        anchors_cited = [by_id[lid] for lid in cited_ids]
        teacher_cited = [a for a in anchors_cited if a.get("type") in _TEACHER_TYPES]
        if not teacher_cited:
            continue
        ev_ids: list[str] = []
        ranges: list[dict] = []
        seen_ranges: set[tuple] = set()
        for a in anchors_cited:
            for sid in a.get("evidence_segment_ids") or []:
                if str(sid) not in ev_ids:
                    ev_ids.append(str(sid))
            for r in a.get("source_audio_ranges") or []:
                key = (r.get("segment_id"), r.get("start_ms"), r.get("end_ms"),
                       r.get("wav_start_ms"), r.get("wav_end_ms"))
                if key not in seen_ranges:
                    seen_ranges.add(key)
                    ranges.append(dict(r))
        if not ev_ids or not ranges:
            continue
        full_text = f"{AI_DISCLAIMER}：{sug['text']}"
        out.append({
            "local_id": f"ai{start_index + idx}",
            "local_question_id": None,
            "parent_item_local_id": teacher_cited[0]["local_id"],
            "item_type": "ai_suggestion",
            "original_text": full_text,
            "confirmed_text": full_text,
            "quote_text": full_text,
            "char_start": 0,
            "char_end": len(full_text),
            "speaker_cluster": None,
            "speaker_label": "AI 分析（不是老师）",
            "role": "ai",
            "role_source": "system_generated",
            "role_verification_status": "not_applicable",
            "evidence_segment_ids": ev_ids,
            "answer_segment_ids": [],
            "source_audio_ranges": ranges,
            "extraction_method": "llm_qwen_evidence_constrained",
            "extraction_basis": "qwen_grounded_only_on_supplied_review_anchor_items",
            "confidence_or_rank": 0.55,
            "confidence_calibration_status": "uncalibrated_rank_only",
            "review_status": "pending_confirmation",
            "is_teacher_quote": False,
            "ai_generated": True,
            "risk_flags": ["ai_inferred_not_teacher_quote", "qwen_generated_requires_human_confirmation"],
            "metadata": {
                "task_category": "ai_inferred_suggestion",
                "derived_from_item_local_ids": cited_ids,
                "source_anchor_types": {lid: by_id[lid]["type"] for lid in cited_ids},
                "generation_mode": "qwen_evidence_constrained",
                "llm_provider": provider,
                "llm_model": model,
                "grounding_rule": "based_on_local_ids_subset_of_supplied_anchors; evidence_segments_backfilled_server_side",
                "disclaimer": "AI 推导建议，不是老师原话",
            },
            "order_index": order_start + idx,
        })
    return out
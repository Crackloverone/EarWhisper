# -*- coding: utf-8 -*-
"""答辩纪要生成：原始转写 + 声纹角色 + 答辩稿/术语库 -> 本地大模型纠错润色 -> 结构化纪要。

设计目标：
- 不编造现场没有出现过的内容；模型只做错字/近音词/专业术语修正与分条整理；
- 未配置或调用大模型失败时，明确标注 llm_used=False 并退回确定性规则整理；
- 结果保存到 data/defense/minutes/<run_id>.json，可反复查看和人工修订。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .config import settings

MINUTES_DIR = settings.data_dir / "defense" / "minutes"

SYSTEM_PROMPT = """你是高校课程答辩纪要整理助手。你会收到三份输入：
1. 答辩现场原始语音转写（按时间顺序，带说话人标签）；
2. 本次答辩对应的答辩稿（参考主题与专业术语）；
3. 可选的术语库/专有名词。

任务：结合答辩稿与术语库，先纠正转写中的同音错字、近音词、识别不准的专业术语，再整理为结构化答辩纪要。
硬性要求：
- 只能基于原始转写整理，不得编造没有出现过的提问、回答或点评；
- 主讲人（学生）与评委（教师）角色由汇报阶段主讲人声纹自动确认；若仍有无法确认角色的说话人，保持“未确认”，不要擅自认定成老师、不要编造提问或点评；
- 如果某段明显听不清或不确定，保留原意并标注“（待确认）”。
只输出一个 JSON 对象，不要输出 Markdown 代码块或额外解释。JSON 字段：
{
  "summary": "100-200字的答辩整体摘要",
  "corrections": [{"before":"原始错词","after":"修正词","reason":"同音/术语/近音"}],
  "presentation": ["仅限汇报阶段的学生要点1","要点2"],
  "questions": [{"question":"老师提问原文","answer":"紧随其后的答辩阶段学生回答要点","speaker":"老师/未确认"}],
  "suggestions": ["老师建议或点评要点"],
  "todos": ["答辩后需要修改/补充的事项"]
}
其中 corrections 最多 20 条；没有内容的数组保持 []。答辩阶段的学生回答必须放入对应 questions[].answer，不能放入 presentation。questions 按现场时间顺序排列，形成一个个 Q&A。"""


def _fmt_ms(ms) -> str:
    try:
        s = max(0, int(round(float(ms) / 1000.0)))
    except Exception:
        s = 0
    return f"{s // 60:02d}:{s % 60:02d}"


def _role_label(role: str) -> str:
    return {"student": "学生", "teacher": "老师", "other": "其他", "unknown": "未确认"}.get(role or "unknown", "未确认")


def _phase_ranges(phases: list[dict] | None) -> list[tuple[int, int | None, str]]:
    """把答辩阶段记录转换成按录音偏移量排序的区间。"""
    rows = []
    for item in phases or []:
        phase = str(item.get("phase") or "").strip()
        if not phase:
            continue
        try:
            offset = max(0, int(item.get("audio_offset_ms") or 0))
        except Exception:
            continue
        rows.append((offset, phase))
    rows.sort(key=lambda x: x[0])
    return [(start, rows[i + 1][0] if i + 1 < len(rows) else None, phase)
            for i, (start, phase) in enumerate(rows)]


def _segment_phase(seg: dict, ranges: list[tuple[int, int | None, str]]) -> str:
    if not ranges:
        return ""
    try:
        start = int(seg.get("start_ms") or 0)
    except Exception:
        start = 0
    current = ""
    for lo, hi, phase in ranges:
        if start >= lo and (hi is None or start < hi):
            current = phase
        elif start < lo:
            break
    return current


def _is_question_text(text: str) -> bool:
    return any(k in text for k in ("?", "？", "提问", "问一下", "为什么", "怎么", "如何", "是否", "能不能",
                                   "你这个", "你的", "等一下", "什么模型", "什么方法", "怎么样"))


def _qa_start_index(segments: list[dict], ranges: list[tuple[int, int | None, str]]) -> int | None:
    """阶段偏移缺失或全为 0 时，从第一条明确问题推断 QA 起点。"""
    qa_ranges = [(lo, hi) for lo, hi, phase in ranges if phase == "qa"]
    if not qa_ranges or any(lo > 0 for lo, _ in qa_ranges):
        return None
    for index, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if index > 0 and text and _is_question_text(text):
            return index
    return None


def _is_qa_segment(seg: dict, index: int, ranges: list[tuple[int, int | None, str]], inferred_start: int | None) -> bool:
    if inferred_start is not None:
        return index >= inferred_start
    return _segment_phase(seg, ranges) == "qa"


def _fallback_minutes(segments: list[dict], phases: list[dict] | None = None) -> dict:
    presentation: list[str] = []
    questions: list[dict] = []
    suggestions: list[str] = []
    ranges = _phase_ranges(phases)
    inferred_start = _qa_start_index(segments, ranges)
    pending: list[dict] = []
    for index, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        role = seg.get("role") or "unknown"
        label = seg.get("speaker_label") or _role_label(role)
        phase = _segment_phase(seg, ranges)
        in_qa = _is_qa_segment(seg, index, ranges, inferred_start)
        if role == "student" and not in_qa:
            presentation.append(text)
        elif role == "student" and in_qa:
            if pending:
                pending[-1]["answer"] = (pending[-1]["answer"] + " " + text).strip()
            else:
                # 没有前置问题时保留在问答区，避免把答辩回答误归入汇报。
                questions.append({"question": "（问题未识别）", "answer": text, "speaker": "未确认"})
        elif role == "teacher":
            if in_qa and _is_question_text(text):
                if pending and not pending[-1]["answer"]:
                    pending[-1]["question"] = (pending[-1]["question"] + " " + text).strip()
                else:
                    item = {"question": text, "answer": "", "speaker": label}
                    questions.append(item)
                    pending.append(item)
            elif in_qa:
                suggestions.append(text)
            elif _is_question_text(text):
                questions.append({"question": text, "answer": "", "speaker": label})
            else:
                suggestions.append(text)
        else:
            if in_qa:
                if _is_question_text(text):
                    if pending and not pending[-1]["answer"]:
                        pending[-1]["question"] = (pending[-1]["question"] + " " + text).strip()
                    else:
                        item = {"question": text, "answer": "", "speaker": label}
                        questions.append(item)
                        pending.append(item)
                elif pending:
                    pending[-1]["answer"] = (pending[-1]["answer"] + " " + text).strip()
                else:
                    questions.append({"question": "（问题未识别）", "answer": text, "speaker": label})
            else:
                presentation.append(text)
    summary = "；".join((presentation or [s.get("text", "") for s in segments if s.get("text")])[:3])
    return {
        "summary": (summary[:220] + ("…" if len(summary) > 220 else "")) or "尚未生成答辩摘要",
        "corrections": [], "presentation": presentation, "questions": questions,
        "suggestions": suggestions, "todos": [],
    }


def _apply_phase_boundary(minutes: dict, segments: list[dict], phases: list[dict] | None) -> dict:
    """在有阶段记录时，确保 QA 阶段学生语音进入 Q&A，而不是汇报列表。"""
    ranges = _phase_ranges(phases)
    if not ranges or not any(phase == "qa" for _, _, phase in ranges):
        return minutes
    inferred_start = _qa_start_index(segments, ranges)
    qa_student = [(seg.get("text") or "").strip() for index, seg in enumerate(segments)
                  if _is_qa_segment(seg, index, ranges, inferred_start) and seg.get("role") == "student"
                  and (seg.get("text") or "").strip()]
    if not qa_student:
        return minutes
    # 过滤模型误放进汇报内容的 QA 学生原文，保留真正汇报阶段的学生内容。
    kept = []
    for item in minutes.get("presentation") or []:
        text = str(item).strip()
        if text and not any(text == answer or text in answer or answer in text for answer in qa_student):
            kept.append(text)
    minutes["presentation"] = kept
    # 如果模型没有提供回答，按录音顺序把 QA 阶段的学生回答补到最近的问题后面。
    questions = minutes.get("questions") or []
    for answer in qa_student:
        if any(answer == str(q.get("answer") or "").strip() or answer in str(q.get("answer") or "") for q in questions):
            continue
        target = next((q for q in reversed(questions) if not str(q.get("answer") or "").strip()), None)
        if target is not None:
            target["answer"] = answer
        else:
            questions.append({"question": "（问题未识别）", "answer": answer, "speaker": "未确认"})
    minutes["questions"] = questions
    return minutes


def _extract_json(text: str) -> dict | None:
    raw = (text or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _normalize_llm_obj(obj: dict) -> dict:
    def str_list(v, limit=40):
        if not isinstance(v, list):
            return []
        out = []
        for x in v:
            s = str(x).strip() if not isinstance(x, dict) else json.dumps(x, ensure_ascii=False)
            if s:
                out.append(s[:1200])
            if len(out) >= limit:
                break
        return out

    qs = []
    for q in (obj.get("questions") or [])[:30]:
        if isinstance(q, dict):
            qs.append({"question": str(q.get("question") or "").strip()[:1200],
                       "answer": str(q.get("answer") or "").strip()[:1200],
                       "speaker": str(q.get("speaker") or "未确认").strip()[:30]})
        elif str(q).strip():
            qs.append({"question": str(q).strip()[:1200], "answer": "", "speaker": "未确认"})
    corr = []
    for c in (obj.get("corrections") or [])[:30]:
        if isinstance(c, dict):
            before, after = str(c.get("before") or "").strip(), str(c.get("after") or "").strip()
            if before or after:
                corr.append({"before": before[:200], "after": after[:200],
                             "reason": str(c.get("reason") or "模型校正").strip()[:80]})
    return {
        "summary": str(obj.get("summary") or "").strip()[:1500],
        "corrections": corr,
        "presentation": str_list(obj.get("presentation")),
        "questions": qs,
        "suggestions": str_list(obj.get("suggestions")),
        "todos": str_list(obj.get("todos"), 20),
    }


def build_prompt(segments: list[dict], script_text: str, terms: list[str], phases: list[dict] | None = None) -> str:
    lines = []
    ranges = _phase_ranges(phases)
    inferred_start = _qa_start_index(segments, ranges)
    for index, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        label = seg.get("speaker_label") or _role_label(seg.get("role") or "unknown")
        role = _role_label(seg.get("role") or "unknown")
        phase = "qa" if _is_qa_segment(seg, index, ranges, inferred_start) else ("presentation" if ranges else "")
        phase_label = f"·{phase}" if phase else ""
        lines.append(f"[{_fmt_ms(seg.get('start_ms'))}][{label}·{role}{phase_label}] {text}")
    transcript = "\n".join(lines)[:12000] or "（无可用转写）"
    script = (script_text or "（未提供答辩稿）").strip()[:6000]
    term_text = "、".join([t for t in (terms or []) if t][:120]) or "（未提供术语库）"
    return (
        "【答辩稿（参考主题与术语）】\n" + script + "\n\n"
        "【术语库】\n" + term_text + "\n\n"
        "【答辩现场原始转写】\n" + transcript + "\n\n"
        "请输出严格符合要求的 JSON 答辩纪要："
    )


def save_minutes(run_id: str, payload: dict) -> dict:
    MINUTES_DIR.mkdir(parents=True, exist_ok=True)
    path = MINUTES_DIR / f"{run_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return payload


def load_minutes(run_id: str) -> dict | None:
    path = MINUTES_DIR / f"{run_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


async def generate_minutes(offline, llm, run_id: str, script_text: str = "", *, force: bool = False) -> dict:
    detail = offline.get_run(run_id)
    segments = detail.get("segments") or []
    session = detail.get("session") or {}
    title = session.get("title") or "答辩"
    phases: list[dict] = []
    try:
        mgr = getattr(offline, "mgr", None)
        sid = detail.get("run", {}).get("session_id")
        if mgr is not None and sid:
            phases = mgr.list_phases(sid) or []
    except Exception:
        phases = []
    if not force:
        cached = load_minutes(run_id)
        if cached and cached.get("status") == "ok" and cached.get("llm_used"):
            out = dict(cached)
            out["reused"] = True
            return out
    terms: list[str] = []
    try:
        term_res = offline.list_terms(include_disabled=False)
        for row in term_res.get("terms") or []:
            t = row.get("term") or ""
            if t:
                terms.append(t)
    except Exception:
        pass
    fallback = _fallback_minutes(segments, phases)
    payload = {
        "status": "ok", "run_id": run_id, "session_id": detail.get("run", {}).get("session_id"),
        "title": title, "generated_at": time.time(), "llm_used": False, "provider": "", "model": "",
        "error": "", "segments_used": len([s for s in segments if (s.get("text") or "").strip()]),
        **fallback,
    }
    if llm is not None:
        try:
            prompt = build_prompt(segments, script_text, terms, phases)
            raw, model, provider = await llm.complete(SYSTEM_PROMPT, prompt, timeout_s=90.0,
                                                       temperature=0.1, max_tokens=1600)
            obj = _extract_json(raw)
            if obj is not None:
                norm = _normalize_llm_obj(obj)
                payload.update(norm)
                payload["llm_used"] = True
                payload["provider"] = provider
                payload["model"] = model
                payload["algorithm"] = "llm_correction_with_script_and_terms"
                _apply_phase_boundary(payload, segments, phases)
            else:
                payload["error"] = "大模型返回内容不是合法 JSON，已使用确定性规则整理"
                payload["algorithm"] = "deterministic_fallback"
        except Exception as exc:
            payload["error"] = f"大模型校正失败：{type(exc).__name__}: {exc}"
            payload["algorithm"] = "deterministic_fallback"
    else:
        payload["error"] = "未配置可用大模型，已使用确定性规则整理"
        payload["algorithm"] = "deterministic_fallback"
    return save_minutes(run_id, payload)

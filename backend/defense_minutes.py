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
  "presentation": ["学生汇报要点1","要点2"],
  "questions": [{"question":"老师提问原文","answer":"学生回答要点","speaker":"老师/未确认"}],
  "suggestions": ["老师建议或点评要点"],
  "todos": ["答辩后需要修改/补充的事项"]
}
其中 corrections 最多 20 条；没有内容的数组保持 []。"""


def _fmt_ms(ms) -> str:
    try:
        s = max(0, int(round(float(ms) / 1000.0)))
    except Exception:
        s = 0
    return f"{s // 60:02d}:{s % 60:02d}"


def _role_label(role: str) -> str:
    return {"student": "学生", "teacher": "老师", "other": "其他", "unknown": "未确认"}.get(role or "unknown", "未确认")


def _fallback_minutes(segments: list[dict]) -> dict:
    presentation: list[str] = []
    questions: list[dict] = []
    suggestions: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        role = seg.get("role") or "unknown"
        label = seg.get("speaker_label") or _role_label(role)
        if role == "student":
            presentation.append(text)
        elif role == "teacher":
            if any(k in text for k in ("?", "？", "提问", "问一下", "为什么", "怎么", "如何", "是否", "能不能")):
                questions.append({"question": text, "answer": "", "speaker": label})
            else:
                suggestions.append(text)
        else:
            questions.append({"question": text, "answer": "", "speaker": label})
    summary = "；".join((presentation or [s.get("text", "") for s in segments if s.get("text")])[:3])
    return {
        "summary": (summary[:220] + ("…" if len(summary) > 220 else "")) or "尚未生成答辩摘要",
        "corrections": [], "presentation": presentation, "questions": questions,
        "suggestions": suggestions, "todos": [],
    }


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


TRANSCRIPT_CHAR_LIMIT = 12000
SCRIPT_CHAR_LIMIT = 6000
CHUNK_TRANSCRIPT_LIMIT = 9000


def _render_transcript(segments: list[dict]) -> str:
    """把转写分段渲染成带时间戳/说话人的文本（保留原始顺序）。"""
    lines = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        label = seg.get("speaker_label") or _role_label(seg.get("role") or "unknown")
        role = _role_label(seg.get("role") or "unknown")
        lines.append(f"[{_fmt_ms(seg.get('start_ms'))}][{label}·{role}] {text}")
    return "\n".join(lines)


def build_prompt(segments: list[dict], script_text: str, terms: list[str], *, transcript_limit: int = TRANSCRIPT_CHAR_LIMIT) -> str:
    transcript = _render_transcript(segments)[:transcript_limit] or "（无可用转写）"
    script = (script_text or "（未提供答辩稿）").strip()[:SCRIPT_CHAR_LIMIT]
    term_text = "、".join([t for t in (terms or []) if t][:120]) or "（未提供术语库）"
    return (
        "【答辩稿（参考主题与术语）】\n" + script + "\n\n"
        "【术语库】\n" + term_text + "\n\n"
        "【答辩现场原始转写】\n" + transcript + "\n\n"
        "请输出严格符合要求的 JSON 答辩纪要："
    )


def split_segments_for_chunks(segments: list[dict], limit: int = CHUNK_TRANSCRIPT_LIMIT) -> list[list[dict]]:
    """长转写按渲染后字符数切块（长答辩可能超过单次 prompt 上限，避免后半段被直接截断）。"""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_len = 0
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        line_len = len(text) + 32
        if cur and cur_len + line_len > limit:
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(seg)
        cur_len += line_len
    if cur:
        chunks.append(cur)
    return chunks


def _dedupe_append(base: list, extra: list, cap: int) -> list:
    seen = {json.dumps(x, ensure_ascii=False, sort_keys=True) for x in base}
    for item in extra:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        base.append(item)
        if len(base) >= cap:
            break
    return base


def _merge_chunk_results(parts: list[dict]) -> dict:
    merged = {"summary": "", "corrections": [], "presentation": [], "questions": [],
              "suggestions": [], "todos": []}
    summaries: list[str] = []
    for idx, part in enumerate(parts, 1):
        summary = (part.get("summary") or "").strip()
        if summary and summary not in summaries:
            summaries.append(summary if len(parts) == 1 else f"【第 {idx} 段】{summary}")
        _dedupe_append(merged["corrections"], part.get("corrections") or [], 60)
        _dedupe_append(merged["presentation"], part.get("presentation") or [], 40)
        _dedupe_append(merged["questions"], part.get("questions") or [], 80)
        _dedupe_append(merged["suggestions"], part.get("suggestions") or [], 40)
        _dedupe_append(merged["todos"], part.get("todos") or [], 40)
    merged["summary"] = "\n".join(summaries)[:4000]
    return merged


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
    if not force:
        cached = load_minutes(run_id)
        if cached and cached.get("status") == "ok" and (cached.get("llm_used") or llm is None):
            # 大模型生成的纪要直接复用；纯规则版纪要在之后仍没有大模型时也复用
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
    fallback = _fallback_minutes(segments)
    payload = {
        "status": "ok", "run_id": run_id, "session_id": detail.get("run", {}).get("session_id"),
        "title": title, "generated_at": time.time(), "llm_used": False, "provider": "", "model": "",
        "error": "", "segments_used": len([s for s in segments if (s.get("text") or "").strip()]),
        **fallback,
    }
    if llm is not None:
        try:
            chunks = split_segments_for_chunks(segments)
            if len(chunks) <= 1:
                # 常规长度：单次调用（与原有行为一致）
                prompt = build_prompt(segments, script_text, terms)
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
                else:
                    payload["error"] = "大模型返回内容不是合法 JSON，已使用确定性规则整理"
                    payload["algorithm"] = "deterministic_fallback"
            else:
                # 长答辩：分块 map-reduce，逐块生成结构化纪要后按字段合并去重，避免超出单次 prompt 被截断
                parts: list[dict] = []
                errors: list[str] = []
                provider = model = ""
                for idx, chunk in enumerate(chunks, 1):
                    try:
                        prompt = build_prompt(chunk, script_text, terms, transcript_limit=CHUNK_TRANSCRIPT_LIMIT)
                        raw, model_i, provider_i = await llm.complete(SYSTEM_PROMPT, prompt, timeout_s=90.0,
                                                                       temperature=0.1, max_tokens=1600)
                        obj = _extract_json(raw)
                        if obj is None:
                            errors.append(f"第 {idx} 块返回不是合法 JSON")
                            continue
                        parts.append(_normalize_llm_obj(obj))
                        if not provider:
                            provider, model = provider_i, model_i
                    except Exception as exc:
                        errors.append(f"第 {idx} 块失败：{type(exc).__name__}: {exc}")
                if parts:
                    payload.update(_merge_chunk_results(parts))
                    payload["llm_used"] = True
                    payload["provider"] = provider
                    payload["model"] = model
                    payload["chunks"] = len(chunks)
                    payload["algorithm"] = "llm_chunked_correction_with_script_and_terms"
                    if errors:
                        payload["error"] = "部分分块大模型校正失败，已合并其余分块结果：" + "；".join(errors)
                else:
                    payload["error"] = "大模型分块校正全部失败：" + "；".join(errors)
                    payload["algorithm"] = "deterministic_fallback"
        except Exception as exc:
            payload["error"] = f"大模型校正失败：{type(exc).__name__}: {exc}"
            payload["algorithm"] = "deterministic_fallback"
    else:
        payload["error"] = "未配置可用大模型，已使用确定性规则整理"
        payload["algorithm"] = "deterministic_fallback"
    return save_minutes(run_id, payload)
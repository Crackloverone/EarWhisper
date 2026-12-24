# -*- coding: utf-8 -*-
"""Round 7 复盘 Mixin：版本化生成、人工确认/改配/撤销、证据校验与 JSON/Markdown 导出。"""
from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
import uuid

from .offline_core import OfflineError, iso_ts, now_ts
from .review import (
    AI_DISCLAIMER, REVIEW_ALGORITHM, REVIEW_ENGINE_VERSION,
    make_review_items, role_attribution_errors, validate_review_items,
)
from .review_ai import (
    AI_SUGGESTION_SYSTEM_PROMPT, build_ai_suggestion_items, build_ai_suggestion_prompt,
    collect_ai_anchors, parse_ai_suggestion_response,
)


def _jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _jload(raw, default):
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw or "")
    except Exception:
        return default


def _review_item_dict(row) -> dict:
    d = dict(row)
    for key in ("evidence_segment_ids", "answer_segment_ids", "source_audio_ranges", "risk_flags"):
        d[key] = _jload(d.get(key), [])
    d["metadata"] = _jload(d.get("metadata_json"), {})
    d.pop("metadata_json", None)
    d["is_teacher_quote"] = bool(d.get("is_teacher_quote"))
    d["ai_generated"] = bool(d.get("ai_generated"))
    d["confidence_or_rank"] = float(d.get("confidence_or_rank") or 0.0)
    itype = d.get("item_type")
    if itype == "teacher_opinion":
        d["task_category"] = "teacher_explicit_requirement"
        d["task_category_label"] = "老师明确要求（原话）"
    elif itype == "ai_suggestion":
        d["task_category"] = "ai_inferred_suggestion"
        d["task_category_label"] = "AI 推导建议（非老师原话）"
    elif itype == "teacher_question":
        d["task_category"] = "teacher_question"
        d["task_category_label"] = "老师提问"
    else:
        d["task_category"] = itype
        d["task_category_label"] = {"student_answer": "学生回答", "student_response": "学生回应",
                                    "pending_confirmation": "待人工确认"}.get(itype, itype)
    return d


class OfflineReviewMixin:
    # ------------------------------------------------------------------ 内部辅助
    def _review_segments(self, run_id: str) -> tuple[dict, list[dict], dict]:
        detail = self.get_run(run_id)
        segments = detail.get("segments") or []
        summary = (detail.get("run") or {}).get("summary") or {}
        audio_meta = summary.get("audio") or {}
        duration = int(audio_meta.get("timeline_duration_ms") or max(
            [int(s.get("end_ms") or 0) for s in segments] or [0]))
        wav_duration = int(audio_meta.get("wav_duration_ms") or max(
            [int(s.get("wav_end_ms") or 0) for s in segments] or [0]))
        audio = {
            "session_id": (detail.get("run") or {}).get("session_id"),
            "audio_url": (detail.get("run") or {}).get("audio_url"),
            "duration_ms": duration, "wav_duration_ms": wav_duration,
        }
        return detail, segments, audio

    @staticmethod
    def _review_fingerprint(segments: list[dict], audio: dict, extra: dict | None = None) -> str:
        basis = []
        for s in segments:
            basis.append({
                "segment_id": s.get("segment_id"), "seg_index": s.get("seg_index"),
                "text": s.get("text") or "", "raw_text": s.get("raw_text") or "",
                "role": s.get("role"), "role_source": s.get("role_source"),
                "speaker_cluster": s.get("speaker_cluster"), "speaker_label": s.get("speaker_label"),
                "start_ms": s.get("start_ms"), "end_ms": s.get("end_ms"),
                "wav_start_ms": s.get("wav_start_ms"), "wav_end_ms": s.get("wav_end_ms"),
                "quality_flags": s.get("quality_flags") or [],
            })
        payload = {"segments": basis, "audio": audio, "engine": REVIEW_ENGINE_VERSION}
        if extra:
            payload["ai_suggestion_generation"] = extra
        return hashlib.sha256(_jdump(payload).encode("utf-8")).hexdigest()

    def _review_run_rows(self, conn, run_id: str) -> list[dict]:
        rows = conn.execute(
            "SELECT * FROM review_runs WHERE run_id=? ORDER BY version_no DESC, created_at DESC",
            (run_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["config"] = _jload(d.get("config_json"), {})
            d["summary"] = _jload(d.get("summary_json"), {})
            out.append(d)
        return out

    # ------------------------------------------------------------------ 生成/查询
    @staticmethod
    def _qwen_model_name(llm) -> str:
        return str(getattr(llm, "ollama_model", "") or "").strip()

    async def _generate_ai_suggestions(self, llm, base_items: list[dict], rule_ai_items: list[dict],
                                       segments: list[dict], audio: dict) -> tuple[list[dict], dict]:
        """AI 推导建议：优先本地 Qwen 证据约束生成；无模型/失败/校验不通过时回退确定性规则。"""
        anchors = collect_ai_anchors(base_items)
        diag = {
            "engine": "deterministic_rule_fallback",
            "llm_used": False,
            "provider": "",
            "model": "",
            "attempted_provider": "",
            "attempted_model": "",
            "anchor_count": len(anchors),
            "anchor_local_ids": [a["local_id"] for a in anchors],
            "suggestion_count": 0,
            "persisted_suggestion_count": 0,
            "fallback_used": False,
            "fallback_reason": "",
            "error": "",
            "llm_ms": 0.0,
        }

        def use_rule_fallback(reason: str, error: str = "") -> tuple[list[dict], dict]:
            diag.update({
                "engine": "deterministic_rule_fallback",
                "llm_used": False,
                "provider": "",
                "model": "",
                "fallback_used": bool(rule_ai_items),
                "fallback_reason": reason,
                "error": error,
            })
            out: list[dict] = []
            for it in rule_ai_items:
                copied = dict(it)
                md = dict(copied.get("metadata") or {})
                md["generation_mode"] = "deterministic_rule_fallback"
                md["fallback_reason"] = reason
                copied["metadata"] = md
                out.append(copied)
            diag["suggestion_count"] = len(out)
            return out, diag

        if not anchors:
            diag.update({
                "engine": "no_teacher_evidence_anchor",
                "fallback_reason": "无可约束 AI 建议的老师问题/明确要求证据锚点",
            })
            return [], diag
        if llm is None or not getattr(llm, "ollama_ok", False) or not hasattr(llm, "complete"):
            return use_rule_fallback("本地 Qwen/Ollama 不可用，已回退确定性规则")

        model_hint = self._qwen_model_name(llm) or "qwen"
        diag["attempted_provider"] = "ollama"
        diag["attempted_model"] = model_hint
        prompt = build_ai_suggestion_prompt(anchors)
        t_llm = time.perf_counter()
        used_schema = False

        def _mark_schema(ok_flag: bool) -> None:
            nonlocal used_schema
            used_schema = bool(ok_flag)

        try:
            from .structured_output import AI_SUGGESTION_JSON_SCHEMA, complete_with_schema
            raw, used_model, provider = await complete_with_schema(
                llm, AI_SUGGESTION_SYSTEM_PROMPT, prompt,
                schema=AI_SUGGESTION_JSON_SCHEMA, timeout_s=90.0, temperature=0.1, max_tokens=900,
                on_schema_used=_mark_schema,
            )
        except Exception as exc:
            diag["llm_ms"] = round((time.perf_counter() - t_llm) * 1000.0, 1)
            return use_rule_fallback("本地 Qwen 调用失败，已回退确定性规则",
                                     f"{type(exc).__name__}: {exc}")
        diag["llm_ms"] = round((time.perf_counter() - t_llm) * 1000.0, 1)
        diag["json_schema_used"] = bool(used_schema)
        used_provider = str(provider or "ollama")
        used_model = str(used_model or model_hint)

        parsed, parse_error = parse_ai_suggestion_response(raw, anchors)
        if parsed is None:
            return use_rule_fallback("本地 Qwen 输出未通过证据约束校验，已回退确定性规则", parse_error)
        if not parsed:
            if rule_ai_items:
                return use_rule_fallback("本地 Qwen 未返回有证据支撑的建议，已回退确定性规则")
            diag.update({
                "engine": "qwen_evidence_constrained", "llm_used": True,
                "provider": used_provider, "model": used_model,
                "suggestion_count": 0, "fallback_used": False,
            })
            return [], diag

        order_start = max([int(it.get("order_index") or 0) for it in base_items] or [-1]) + 1
        new_items = build_ai_suggestion_items(
            parsed, anchors, provider=used_provider, model=used_model,
            start_index=1, order_start=order_start)
        if not new_items:
            return use_rule_fallback("本地 Qwen 建议缺少有效证据锚点，已回退确定性规则")
        ai_validation = validate_review_items(
            new_items, segments, audio["duration_ms"], audio["wav_duration_ms"])
        if not ai_validation["valid"]:
            return use_rule_fallback(
                "本地 Qwen 建议未通过证据校验，已回退确定性规则",
                json.dumps(ai_validation["errors"], ensure_ascii=False))
        diag.update({
            "engine": "qwen_evidence_constrained", "llm_used": True,
            "provider": used_provider, "model": used_model,
            "suggestion_count": len(new_items), "fallback_used": False,
            "fallback_reason": "", "error": "",
        })
        return new_items, diag

    async def generate_review(self, run_id: str, *, force_rerun: bool = False, llm=None) -> dict:
        t0 = time.perf_counter()
        detail, segments, audio = self._review_segments(run_id)
        session_id = (detail.get("run") or {}).get("session_id")
        # Ollama 可能在应用启动后才启动：本地模型未就绪时轻量刷新一次状态（≤1.5s）
        if llm is not None and not getattr(llm, "ollama_ok", False) and hasattr(llm, "refresh_status"):
            try:
                await llm.refresh_status()
            except Exception:
                pass
        qwen_ready = bool(llm is not None and getattr(llm, "ollama_ok", False))
        qwen_model = self._qwen_model_name(llm) if qwen_ready else ""
        ai_engine_hint = "qwen_evidence_constrained" if qwen_ready else "deterministic_rule_fallback"
        digest = self._review_fingerprint(segments, audio, {
            "ai_suggestion_engine": ai_engine_hint,
            "ai_suggestion_model": qwen_model,
        })
        with self._lock():
            conn = self._conn()
            latest = conn.execute(
                "SELECT * FROM review_runs WHERE run_id=? ORDER BY version_no DESC, created_at DESC LIMIT 1",
                (run_id,)).fetchone()
            existing_id = None
            if latest and not force_rerun and latest["input_digest"] == digest and latest["status"] == "completed":
                existing_id = latest["review_run_id"]
        if existing_id:
            out = self.get_review(run_id, existing_id)
            out["reused"] = True
            out["timings_ms"] = {"total_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
            return out

        tracemalloc.start()
        tracemalloc.reset_peak()
        try:
            extracted = make_review_items(segments)
            all_items = extracted["items"]
            diags = dict(extracted["diagnostics"])
            rule_ai_items = [it for it in all_items if it["item_type"] == "ai_suggestion"]
            base_items = [it for it in all_items if it["item_type"] != "ai_suggestion"]
            _, peak_mem = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # 本地 Qwen 调用全程不持有 SQLite 锁，避免阻塞其他复盘/转写操作
        ai_items, ai_gen = await self._generate_ai_suggestions(
            llm, base_items, rule_ai_items, segments, audio)
        items = base_items + ai_items
        for idx, it in enumerate(items):
            it["order_index"] = idx
        validation = validate_review_items(items, segments, audio["duration_ms"], audio["wav_duration_ms"])
        invalid_ids = {e["local_id"] for e in validation["errors"]}
        valid_items = [it for it in items if it["local_id"] not in invalid_ids]
        # 过滤掉因无效引用导致的悬空子项
        valid_ids = {it["local_id"] for it in valid_items}
        valid_items = [it for it in valid_items if not it.get("parent_item_local_id") or it["parent_item_local_id"] in valid_ids]
        counts: dict[str, int] = {}
        for it in valid_items:
            counts[it["item_type"]] = counts.get(it["item_type"], 0) + 1
        ai_gen["persisted_suggestion_count"] = counts.get("ai_suggestion", 0)
        diags.update({
            "item_count": len(valid_items),
            "item_type_counts": counts,
            "ai_inferred_suggestions": counts.get("ai_suggestion", 0),
            "pending_items": counts.get("pending_confirmation", 0),
        })
        qwen_used = bool(ai_gen.get("llm_used"))
        algorithm = ("qwen_evidence_constrained_ai_suggestions_plus_rule_review"
                     if qwen_used else "deterministic_rules_plus_confirmed_roles_and_segment_evidence")

        now = now_ts()
        with self._lock():
            conn = self._conn()
            latest = conn.execute(
                "SELECT * FROM review_runs WHERE run_id=? ORDER BY version_no DESC, created_at DESC LIMIT 1",
                (run_id,)).fetchone()
            existing_id = None
            if latest and not force_rerun and latest["input_digest"] == digest and latest["status"] == "completed":
                existing_id = latest["review_run_id"]
            else:
                version_no = int(latest["version_no"]) + 1 if latest else 1
                parent_id = latest["review_run_id"] if latest else None
                review_run_id = "rev_" + uuid.uuid4().hex[:14]
                id_map = {it["local_id"]: f"{review_run_id}_{it['local_id']}" for it in valid_items}
                inserted = 0
                for it in valid_items:
                    item_id = id_map[it["local_id"]]
                    qid = id_map.get(it.get("local_question_id")) if it.get("local_question_id") else None
                    parent_id_global = id_map.get(it.get("parent_item_local_id")) if it.get("parent_item_local_id") else None
                    md = dict(it.get("metadata") or {})
                    if "linked_question_local_ids" in md:
                        md["linked_question_ids"] = [id_map.get(x, x) for x in md.pop("linked_question_local_ids") or []]
                    if "derived_from_item_local_ids" in md:
                        _local_src = list(md.get("derived_from_item_local_ids") or [])
                        md["derived_from_item_ids"] = [id_map.get(x, x) for x in _local_src]
                        md["derived_from_item_local_ids"] = _local_src
                    if "question_local_id" in md:
                        md["question_id"] = id_map.get(md.pop("question_local_id"))
                    if "response_to_opinion_local_id" in md:
                        md["response_to_opinion_id"] = id_map.get(md.pop("response_to_opinion_local_id"))
                    conn.execute(
                        "INSERT INTO review_items (item_id, review_run_id, run_id, session_id, item_type, question_id,"
                        " parent_item_id, order_index, original_text, confirmed_text, quote_text, char_start, char_end,"
                        " speaker_cluster, speaker_label, role, role_source, role_verification_status,"
                        " evidence_segment_ids, answer_segment_ids, source_audio_ranges, extraction_method,"
                        " extraction_basis, confidence_or_rank, confidence_calibration_status, review_status,"
                        " is_teacher_quote, ai_generated, risk_flags, metadata_json, created_at, updated_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (item_id, review_run_id, run_id, session_id, it["item_type"], qid, parent_id_global,
                         int(it.get("order_index") or 0), it.get("original_text") or "", it.get("confirmed_text") or "",
                         it.get("quote_text") or "", int(it.get("char_start") or 0), int(it.get("char_end") or 0),
                         it.get("speaker_cluster"), it.get("speaker_label") or "", it.get("role") or "unknown",
                         it.get("role_source") or "none", it.get("role_verification_status") or "unconfirmed",
                         _jdump(it.get("evidence_segment_ids") or []), _jdump(it.get("answer_segment_ids") or []),
                         _jdump(it.get("source_audio_ranges") or []), it.get("extraction_method") or "",
                         it.get("extraction_basis") or "", float(it.get("confidence_or_rank") or 0.0),
                         it.get("confidence_calibration_status") or "uncalibrated_rank_only",
                         it.get("review_status") or "pending_confirmation", 1 if it.get("is_teacher_quote") else 0,
                         1 if it.get("ai_generated") else 0, _jdump(it.get("risk_flags") or []), _jdump(md), now, now))
                    inserted += 1
                self._recompute_question_answers(conn, review_run_id, run_id)
                role_errs = role_attribution_errors(valid_items)
                summary = {
                    "diagnostics": diags, "evidence_validation": {
                        "checked_count": validation["checked_count"], "valid_count": validation["valid_count"],
                        "invalid_count": validation["invalid_count"],
                        "rejected_invalid_items": validation["errors"],
                        "validated_after_persistence": True,
                    },
                    "role_attribution_errors": role_errs,
                    "inserted_items": inserted,
                    "disclaimer": "老师提问/老师明确要求仅来自人工确认或声纹确认的教师发言；AI 推导建议由本地 Qwen 证据约束生成（或规则兜底），不是老师原话。",
                    "llm_used": qwen_used,
                    "llm_provider": ai_gen.get("provider") or "",
                    "llm_model": ai_gen.get("model") or "",
                    "ai_suggestion_generation": ai_gen,
                    "algorithm": algorithm,
                }
                config_obj = {
                    "llm_used": qwen_used,
                    "llm_provider": ai_gen.get("provider") or "",
                    "llm_model": ai_gen.get("model") or "",
                    "ai_suggestion_generation": ai_gen,
                    "algorithm": algorithm,
                    "engine_version": REVIEW_ENGINE_VERSION,
                }
                conn.execute(
                    "INSERT INTO review_runs (review_run_id, run_id, session_id, version_no, parent_review_run_id,"
                    " input_digest, status, config_json, summary_json, created_at, completed_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (review_run_id, run_id, session_id, version_no, parent_id, digest, "completed",
                     _jdump(config_obj), _jdump(summary), now, now))
                conn.commit()
        if existing_id:
            out = self.get_review(run_id, existing_id)
            out["reused"] = True
            out["timings_ms"] = {"total_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
            return out
        out = self.get_review(run_id, review_run_id)
        out["reused"] = False
        out["timings_ms"] = {"generate_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                             "llm_ms": ai_gen.get("llm_ms", 0.0),
                             "total_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
        out["peak_memory_kb"] = round(peak_mem / 1024.0, 1)
        return out

    def list_reviews(self, run_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            if not conn.execute("SELECT 1 FROM offline_runs WHERE run_id=?", (run_id,)).fetchone():
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            rows = self._review_run_rows(conn, run_id)
        return {"run_id": run_id, "reviews": [{
            "review_run_id": r["review_run_id"], "version_no": r["version_no"], "status": r["status"],
            "parent_review_run_id": r["parent_review_run_id"], "created_at": r["created_at"],
            "completed_at": r["completed_at"], "summary": r["summary"],
        } for r in rows], "count": len(rows)}

    def get_review(self, run_id: str, review_run_id: str | None = None) -> dict:
        with self._lock():
            conn = self._conn()
            if not conn.execute("SELECT 1 FROM offline_runs WHERE run_id=?", (run_id,)).fetchone():
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            if review_run_id:
                rr = conn.execute("SELECT * FROM review_runs WHERE run_id=? AND review_run_id=?",
                                  (run_id, review_run_id)).fetchone()
            else:
                rr = conn.execute("SELECT * FROM review_runs WHERE run_id=? ORDER BY version_no DESC, created_at DESC LIMIT 1",
                                  (run_id,)).fetchone()
        if not rr:
            raise OfflineError("review_not_found", "复盘版本不存在，请先生成答辩复盘", 404)
        review_run = dict(rr)
        review_run["config"] = _jload(review_run.get("config_json"), {})
        review_run["summary"] = _jload(review_run.get("summary_json"), {})
        with self._lock():
            conn = self._conn()
            rows = conn.execute("SELECT * FROM review_items WHERE review_run_id=? ORDER BY order_index, item_id",
                                (rr["review_run_id"],)).fetchall()
            versions = self._review_run_rows(conn, run_id)
            undo_rows = conn.execute(
                "SELECT DISTINCT item_id FROM review_actions WHERE review_run_id=?"
                " AND action='update' AND reverted=0", (rr["review_run_id"],)).fetchall()
        undoable = {r["item_id"] for r in undo_rows}
        items = [_review_item_dict(r) for r in rows]
        for it in items:
            it["can_undo"] = it["item_id"] in undoable
        for it in items:
            md = it.get("metadata") or {}
            if it["item_type"] == "ai_suggestion":
                src_ids = [str(x) for x in (md.get("derived_from_item_ids") or [])]
                statuses = {sid: next((x.get("review_status") for x in items if x["item_id"] == sid), None)
                            for sid in src_ids}
                it["source_opinion_statuses"] = statuses
                it["source_rejected"] = any(v == "rejected" for v in statuses.values())
        for it in items:
            md = it.get("metadata") or {}
            if it["item_type"] == "teacher_question":
                it["answers"] = [a for a in items if a["item_type"] == "student_answer" and (
                    a.get("question_id") == it["item_id"] or it["item_id"] in (a.get("metadata") or {}).get("linked_question_ids", []))]
                it["unanswered"] = len(it.get("answer_segment_ids") or []) == 0
                it["is_follow_up"] = bool(md.get("is_follow_up"))
                it["question_kind"] = md.get("question_kind") or ("follow_up" if it["is_follow_up"] else "primary")
                it["answer_status"] = "answered" if not it["unanswered"] else "unanswered"
        questions = [i for i in items if i["item_type"] == "teacher_question"]
        teacher_opinions = [i for i in items if i["item_type"] == "teacher_opinion"]
        ai_suggestions = [i for i in items if i["item_type"] == "ai_suggestion"]
        # 仅保留真正的回答/对老师意见的回应；旧版本中的 student_statement（演讲陈述）前端不再展示
        answers = [i for i in items if i["item_type"] in ("student_answer", "student_response")]
        answered_qids = {q["item_id"] for q in questions if not q["unanswered"]}
        pending_items = []
        for i in items:
            if i["item_type"] != "pending_confirmation":
                continue
            subtype = (i.get("metadata") or {}).get("subtype")
            if subtype == "no_explicit_teacher_opinion":
                # 旧版本兼容：不再把“未识别到修改意见”作为待人工确认项展示
                continue
            if subtype == "unanswered_question":
                refq = (i.get("metadata") or {}).get("question_id") or i.get("parent_item_id")
                if refq in answered_qids:
                    continue
            pending_items.append(i)
        _, segments, audio = self._review_segments(run_id)
        validation = validate_review_items(items, segments, audio["duration_ms"], audio["wav_duration_ms"])
        return {
            "review_run": review_run,
            "versions": [{"review_run_id": r["review_run_id"], "version_no": r["version_no"],
                          "created_at": r["created_at"], "completed_at": r["completed_at"],
                          "summary": r["summary"]} for r in versions],
            "run_id": run_id, "session_id": review_run.get("session_id"),
            "questions": questions, "teacher_opinions": teacher_opinions,
            "ai_suggestions": ai_suggestions, "answers": answers,
            "pending_items": pending_items,
            "all_items": items,
            "evidence_segments": [{
                "segment_id": s.get("segment_id"), "seg_index": s.get("seg_index"),
                "start_ms": s.get("start_ms"), "end_ms": s.get("end_ms"),
                "wav_start_ms": s.get("wav_start_ms"), "wav_end_ms": s.get("wav_end_ms"),
                "speaker_cluster": s.get("speaker_cluster"), "speaker_label": s.get("speaker_label"),
                "role": s.get("role"), "role_source": s.get("role_source"),
                "text": s.get("text"), "raw_text": s.get("raw_text"),
                "quality_flags": s.get("quality_flags") or [],
            } for s in segments],
            "audio": audio,
            "evidence_validation": validation,
            "role_attribution_errors": role_attribution_errors(items),
            "disclaimer": "老师提问/老师明确修改要求来自人工确认或声纹确认的教师发言；AI 推导建议是系统生成，不是老师原话。",
            "confidence_note": "confidence_or_rank 未校准，只作排序/复核优先级，不代表统计正确概率。",
        }

    def get_review_by_id(self, review_run_id: str) -> dict:
        with self._lock():
            row = self._conn().execute("SELECT run_id FROM review_runs WHERE review_run_id=?",
                                       (review_run_id,)).fetchone()
        if not row:
            raise OfflineError("review_not_found", "复盘版本不存在", 404)
        return self.get_review(row["run_id"], review_run_id)

    # ------------------------------------------------------------------ 人工确认/改配/撤销
    def _recompute_question_answers(self, conn, review_run_id: str, run_id: str) -> None:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM review_items WHERE review_run_id=? ORDER BY order_index, item_id",
            (review_run_id,)).fetchall()]
        answers = [r for r in rows if r["item_type"] == "student_answer"]
        updated_q_answers: dict[str, list[str]] = {}
        for q in [r for r in rows if r["item_type"] == "teacher_question"]:
            md = _jload(q.get("metadata_json"), {})
            linked = []
            seg_ids: list[str] = []
            for a in answers:
                amd = _jload(a.get("metadata_json"), {})
                if a.get("question_id") == q["item_id"] or q["item_id"] in (amd.get("linked_question_ids") or []):
                    linked.append(a["item_id"])
                    for sid in _jload(a.get("evidence_segment_ids"), []):
                        if sid not in seg_ids:
                            seg_ids.append(sid)
            updated_q_answers[q["item_id"]] = seg_ids
            md["answer_status"] = "answered" if seg_ids else "unanswered"
            md["unanswered"] = not bool(seg_ids)
            risk = _jload(q.get("risk_flags"), [])
            if seg_ids:
                risk = [f for f in risk if f != "unanswered_question"]
            elif "unanswered_question" not in risk:
                risk.append("unanswered_question")
            conn.execute(
                "UPDATE review_items SET answer_segment_ids=?, metadata_json=?, risk_flags=?, updated_at=? WHERE item_id=?",
                (_jdump(seg_ids), _jdump(md), _jdump(risk), now_ts(), q["item_id"]))
        # 清理已被人工配对解决的未回答 pending 项（保留原始 item 记录，仅在状态上标 resolved）
        for p in [r for r in rows if r["item_type"] == "pending_confirmation"]:
            pmd = _jload(p.get("metadata_json"), {})
            if pmd.get("subtype") == "unanswered_question":
                qid = pmd.get("question_id") or p.get("parent_item_id")
                if qid in updated_q_answers and updated_q_answers[qid]:
                    conn.execute("UPDATE review_items SET review_status='resolved', updated_at=? WHERE item_id=?",
                                 (now_ts(), p["item_id"]))

    def _require_review_item(self, conn, review_run_id: str | None, item_id: str) -> dict:
        row = conn.execute("SELECT * FROM review_items WHERE item_id=?", (item_id,)).fetchone()
        if not row:
            raise OfflineError("review_item_not_found", "复盘项不存在", 404)
        d = dict(row)
        if review_run_id and d["review_run_id"] != review_run_id:
            raise OfflineError("review_item_not_in_review", "复盘项不属于该复盘版本", 404)
        return d

    @staticmethod
    def _linked_ai_rows(conn, review_run_id: str, opinion_item_id: str) -> list[tuple[dict, dict]]:
        out = []
        rows = conn.execute(
            "SELECT * FROM review_items WHERE review_run_id=? AND item_type='ai_suggestion'",
            (review_run_id,)).fetchall()
        for r in rows:
            d = dict(r)
            md = _jload(d.get("metadata_json"), {})
            if opinion_item_id in [str(x) for x in (md.get("derived_from_item_ids") or [])]:
                out.append((d, md))
        return out

    def update_review_item(self, item_id: str, payload: dict, *, review_run_id: str | None = None) -> dict:
        payload = payload or {}
        allowed_keys = {"review_status", "confirmed_text", "question_id"}
        unknown = set(payload) - allowed_keys
        if unknown:
            raise OfflineError("unsupported_fields", f"不允许修改字段：{sorted(unknown)}", 400)
        if not payload:
            raise OfflineError("empty_edit", "没有需要修改的复盘字段", 400)
        with self._lock():
            conn = self._conn()
            row = self._require_review_item(conn, review_run_id, item_id)
            review_run_id = row["review_run_id"]
            run_id = row["run_id"]
            before = {
                "review_status": row["review_status"], "confirmed_text": row["confirmed_text"],
                "question_id": row.get("question_id"), "metadata_json": row.get("metadata_json") or "{}",
                "parent_item_id": row.get("parent_item_id"),
            }
            sets: dict[str, object] = {}
            if "review_status" in payload:
                status = str(payload.get("review_status") or "")
                if status not in ("pending_confirmation", "confirmed", "rejected"):
                    raise OfflineError("invalid_review_status",
                                       "review_status 必须是 pending_confirmation / confirmed / rejected", 400)
                sets["review_status"] = status
            if "confirmed_text" in payload:
                txt = str(payload.get("confirmed_text") or "").strip()
                if len(txt) > 2000:
                    raise OfflineError("text_too_long", "确认文本过长（>2000 字）", 400)
                sets["confirmed_text"] = txt
            if "question_id" in payload:
                if row["item_type"] not in ("student_answer", "student_response"):
                    raise OfflineError("question_reassign_not_allowed", "只有学生回答/回应可重新关联问题", 400)
                target_qid = payload.get("question_id")
                if not target_qid:
                    raise OfflineError("invalid_question_id", "必须指定同一复盘版本中的老师问题", 400)
                target = conn.execute(
                    "SELECT * FROM review_items WHERE item_id=? AND review_run_id=? AND item_type='teacher_question'",
                    (target_qid, review_run_id)).fetchone()
                if not target:
                    raise OfflineError("question_not_found", "目标老师问题不存在于当前复盘版本", 400)
                sets["question_id"] = target_qid
                sets["parent_item_id"] = target_qid
                md = _jload(row.get("metadata_json"), {})
                if row["item_type"] == "student_answer":
                    md["linked_question_ids"] = [target_qid]
                    md["manual_pairing_corrected"] = True
                else:
                    md["response_to_opinion_id"] = target_qid
                sets["metadata_json"] = _jdump(md)
            if row["item_type"] == "ai_suggestion" and "review_status" in sets:
                md = _jload(sets.get("metadata_json") or row.get("metadata_json"), {})
                if sets["review_status"] == "confirmed":
                    for sid in [str(x) for x in (md.get("derived_from_item_ids") or [])]:
                        srow = conn.execute("SELECT review_status FROM review_items WHERE item_id=?", (sid,)).fetchone()
                        if srow and srow["review_status"] == "rejected":
                            raise OfflineError("ai_source_rejected",
                                               "来源老师意见已被拒绝，不能确认该 AI 建议；请先撤销来源意见的拒绝", 409)
                if md.pop("auto_rejected_due_to_source_opinion_id", None) is not None or md.pop("auto_rejected_from_status", None) is not None:
                    if "metadata_json" not in sets:
                        sets["metadata_json"] = _jdump(md)
            after_cmp = {
                "review_status": sets.get("review_status", before["review_status"]),
                "confirmed_text": sets.get("confirmed_text", before["confirmed_text"]),
                "question_id": sets.get("question_id", before["question_id"]),
                "metadata_json": sets.get("metadata_json", before["metadata_json"]),
                "parent_item_id": sets.get("parent_item_id", before["parent_item_id"]),
            }
            if after_cmp == before:
                return {"ok": True, "already": True, "item": _review_item_dict(row)}
            cascade_ai: list[dict] = []
            if row["item_type"] in ("teacher_opinion", "teacher_question") and "review_status" in sets:
                new_status = str(sets["review_status"])
                for ai_row, ai_md in self._linked_ai_rows(conn, review_run_id, item_id):
                    cur_status = ai_row["review_status"]
                    if new_status == "rejected" and cur_status != "rejected":
                        new_md = dict(ai_md)
                        new_md["auto_rejected_due_to_source_opinion_id"] = item_id
                        new_md["auto_rejected_from_status"] = cur_status
                        cascade_ai.append({
                            "item_id": ai_row["item_id"], "before_status": cur_status,
                            "after_status": "rejected", "before_metadata_json": ai_row["metadata_json"],
                        })
                        conn.execute(
                            "UPDATE review_items SET review_status='rejected', metadata_json=?, updated_at=? WHERE item_id=?",
                            (_jdump(new_md), now_ts(), ai_row["item_id"]))
                    elif new_status in ("confirmed", "pending_confirmation") and ai_md.get("auto_rejected_due_to_source_opinion_id") == item_id:
                        restored = str(ai_md.get("auto_rejected_from_status") or "pending_confirmation")
                        new_md = dict(ai_md)
                        new_md.pop("auto_rejected_due_to_source_opinion_id", None)
                        new_md.pop("auto_rejected_from_status", None)
                        cascade_ai.append({
                            "item_id": ai_row["item_id"], "before_status": cur_status,
                            "after_status": restored, "before_metadata_json": ai_row["metadata_json"],
                        })
                        conn.execute(
                            "UPDATE review_items SET review_status=?, metadata_json=?, updated_at=? WHERE item_id=?",
                            (restored, _jdump(new_md), now_ts(), ai_row["item_id"]))
            sets["updated_at"] = now_ts()
            cols = ", ".join(f"{k}=?" for k in sets)
            conn.execute(f"UPDATE review_items SET {cols} WHERE item_id=?", (*sets.values(), item_id))
            detail = {"before": before, "after": after_cmp, "changed_fields": sorted(payload),
                      "cascade_ai": cascade_ai}
            cur = conn.execute(
                "INSERT INTO review_actions (review_run_id, item_id, session_id, action, detail, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (review_run_id, item_id, row["session_id"], "update", _jdump(detail), now_ts()))
            action_id = int(cur.lastrowid)
            self._recompute_question_answers(conn, review_run_id, run_id)
            conn.commit()
            new_row = conn.execute("SELECT * FROM review_items WHERE item_id=?", (item_id,)).fetchone()
        return {"ok": True, "already": False, "action_id": action_id,
                "item": _review_item_dict(new_row), "cascade_ai": cascade_ai}

    def undo_review_item(self, item_id: str, *, review_run_id: str | None = None) -> dict:
        with self._lock():
            conn = self._conn()
            row = self._require_review_item(conn, review_run_id, item_id)
            act = conn.execute(
                "SELECT * FROM review_actions WHERE item_id=? AND action='update' AND reverted=0"
                " ORDER BY action_id DESC LIMIT 1", (item_id,)).fetchone()
            if not act:
                return {"ok": True, "already": True, "item": _review_item_dict(row)}
            detail = _jload(act["detail"], {})
            before = detail.get("before") or {}
            conn.execute(
                "UPDATE review_items SET review_status=?, confirmed_text=?, question_id=?, parent_item_id=?,"
                " metadata_json=?, updated_at=? WHERE item_id=?",
                (before.get("review_status") or "pending_confirmation", before.get("confirmed_text") or "",
                 before.get("question_id"), before.get("parent_item_id"),
                 before.get("metadata_json") or "{}", now_ts(), item_id))
            conn.execute("UPDATE review_actions SET reverted=1 WHERE action_id=?", (act["action_id"],))
            # 若该操作曾级联拒绝/恢复关联 AI 建议，撤销时同步恢复其原状态（用户后续手动改过则不覆盖）
            restored_cascade = []
            for c in detail.get("cascade_ai") or []:
                ai_row = conn.execute("SELECT * FROM review_items WHERE item_id=?", (c.get("item_id"),)).fetchone()
                if not ai_row:
                    continue
                ai_md = _jload(ai_row["metadata_json"], {})
                if (ai_md.get("auto_rejected_due_to_source_opinion_id") == item_id
                        or (ai_row["review_status"] == c.get("after_status") and c.get("after_status") != "rejected")):
                    conn.execute(
                        "UPDATE review_items SET review_status=?, metadata_json=?, updated_at=? WHERE item_id=?",
                        (c.get("before_status") or "pending_confirmation",
                         c.get("before_metadata_json") or "{}", now_ts(), c.get("item_id")))
                    restored_cascade.append({"item_id": c.get("item_id"),
                                             "status": c.get("before_status") or "pending_confirmation"})
            conn.execute(
                "INSERT INTO review_actions (review_run_id, item_id, session_id, action, detail, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (row["review_run_id"], item_id, row["session_id"], "undo",
                 _jdump({"reverted_action_id": act["action_id"], "restored_cascade_ai": restored_cascade}), now_ts()))
            self._recompute_question_answers(conn, row["review_run_id"], row["run_id"])
            conn.commit()
            new_row = conn.execute("SELECT * FROM review_items WHERE item_id=?", (item_id,)).fetchone()
        return {"ok": True, "already": False, "reverted_action_id": act["action_id"],
                "item": _review_item_dict(new_row), "restored_cascade_ai": restored_cascade}

    # ------------------------------------------------------------------ 导出
    def export_review(self, review_run_id: str, fmt: str = "json") -> tuple[str, str, bytes]:
        rev = self.get_review_by_id(review_run_id)
        fmt = (fmt or "json").lower()
        if fmt not in ("json", "md", "markdown"):
            raise OfflineError("invalid_format", "导出格式仅支持 json / md", 400)
        validation = validate_review_items(rev["all_items"], rev["evidence_segments"],
                                           rev["audio"]["duration_ms"], rev["audio"]["wav_duration_ms"])
        if not validation["valid"]:
            raise OfflineError("invalid_evidence_in_export", f"复盘版本存在无效证据引用，拒绝导出：{validation['errors']}", 422)
        sid = rev.get("session_id") or "session"
        rr = rev["review_run"]
        if fmt == "json":
            payload = {
                "export_type": "earwhisper_round7_defense_review",
                "exported_at": iso_ts(now_ts()),
                "session_id": sid, "run_id": rev.get("run_id"),
                "review_run": {k: rr.get(k) for k in ("review_run_id", "version_no", "created_at", "completed_at", "summary")},
                "review_run_config": rr.get("config") or {},
                "disclaimer": "老师提问/老师明确要求来自声纹自动确认的教师发言；AI 推导建议不是老师原话；未匹配到主讲人声纹的角色保持匿名。",
                "audio": rev.get("audio"),
                "questions": rev.get("questions"), "teacher_opinions": rev.get("teacher_opinions"),
                "ai_suggestions": rev.get("ai_suggestions"), "answers": rev.get("answers"),
                "pending_items": rev.get("pending_items"),
                "all_items": rev.get("all_items"),
                "evidence_validation": validation,
                "role_attribution_errors": rev.get("role_attribution_errors"),
                "evidence_segments": rev.get("evidence_segments"),
            }
            return f"earwhisper_review_{sid}_{review_run_id}.json", "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

        def esc(x):
            return str(x or "").replace("|", "\\|").replace("\n", " ")

        def ev_refs(item):
            segs = ", ".join(f"`{x}`" for x in item.get("evidence_segment_ids") or [])
            rs = "; ".join(f"{r.get('segment_id')} WAV {r.get('wav_start_ms')}–{r.get('wav_end_ms')}ms"
                           for r in item.get("source_audio_ranges") or [])
            return f"证据段：{segs}；原声：{rs}"

        status_label = {"pending_confirmation": "待确认", "confirmed": "已确认", "rejected": "已拒绝", "resolved": "已处理"}
        ai_gen = (rr.get("summary") or {}).get("ai_suggestion_generation") or {}
        if ai_gen.get("llm_used"):
            gen_mode = (f"本地 Qwen 证据约束生成（{ai_gen.get('model') or ai_gen.get('provider') or 'ollama'}）"
                        " + 规则抽取与证据校验")
        elif ai_gen.get("fallback_used"):
            gen_mode = "规则抽取与证据校验 + 确定性规则兜底"
        else:
            gen_mode = "规则抽取与证据校验"
        lines = [
            f"# EarWhisper 答辩复盘 · {sid}", "",
            f"- 转写版本：`{rev.get('run_id')}`；复盘版本：v{rr.get('version_no')}（`{review_run_id}`）",
            f"- 生成方式：{gen_mode}",
            f"- 免责声明：{rev.get('disclaimer')}", "",
            "## 一、老师提问与学生回答（角色由声纹自动确认）", "",
        ]
        if not rev["questions"]:
            lines.append("- 未识别到符合规则的已自动确认教师提问（不等于没有提问，可结合原声核对）。")
        for i, q in enumerate(rev["questions"], 1):
            kind = "追问" if q.get("is_follow_up") else "提问"
            lines.append(f"### Q{i}（{kind} · {q.get('speaker_label')} · {status_label.get(q.get('review_status'), q.get('review_status'))}）")
            lines.append(f"> {q.get('quote_text')}")
            qmd = q.get("metadata") or {}
            subs = qmd.get("subquestions") or []
            if len(subs) > 1:
                lines.append("- 复合问题子问题：")
                for si, sub in enumerate(subs, 1):
                    lines.append(f"  {si}. {sub.get('quote_text')}")
            lines.append(f"- {ev_refs(q)}")
            if q.get("answers"):
                for a in q["answers"]:
                    lines.append(f"- 学生回答（{a.get('speaker_label')} · {status_label.get(a.get('review_status'), a.get('review_status'))}）：{a.get('quote_text')}")
                    lines.append(f"  - {ev_refs(a)}")
            else:
                lines.append("- 学生回答：**未回答（待人工确认，不代表一定没有回答）**")
            lines.append("")
        cn_num = ["零", "一", "二", "三", "四", "五", "六"]
        sec_cursor = 1
        if rev["teacher_opinions"]:
            sec_cursor += 1
            lines += [f"## {cn_num[sec_cursor]}、老师明确修改要求（原话证据，角色由声纹自动确认）", ""]
            for i, op in enumerate(rev["teacher_opinions"], 1):
                lines.append(f"### 要求 {i}（{op.get('speaker_label')} · {status_label.get(op.get('review_status'), op.get('review_status'))}）")
                lines.append(f"> {op.get('quote_text')}")
                lines.append(f"- 依据：{op.get('extraction_basis')}；类型：老师明确要求")
                opmd = op.get("metadata") or {}
                if opmd.get("enumeration_marker") and opmd.get("enumeration_marker") != "无序号":
                    lines.append(f"- 枚举标记：{opmd.get('enumeration_marker')}；可独立确认/拒绝/撤销/原声回听")
                if opmd.get("ambiguous_requirement"):
                    lines.append("- 歧义提示：该条含不确定措辞，保持待人工确认，不自动视为已确认事实")
                lines.append(f"- {ev_refs(op)}")
                lines.append("")
        sec_cursor += 1
        lines += [f"## {cn_num[sec_cursor]}、AI 推导建议（{AI_DISCLAIMER}，不得作为老师引用）", ""]
        if not rev["ai_suggestions"]:
            lines.append("- 无可用的 AI 推导建议。")
        for i, ai in enumerate(rev["ai_suggestions"], 1):
            lines.append(f"{i}. {ai.get('quote_text')}")
            lines.append(f"   - 依据：{ai.get('extraction_basis')}；状态：{status_label.get(ai.get('review_status'), ai.get('review_status'))}")
            aimd = ai.get("metadata") or {}
            src_ids = [str(x) for x in (aimd.get("derived_from_item_ids") or [])]
            src_statuses = ai.get("source_opinion_statuses") or {}
            if src_ids:
                src_desc = "、".join(
                    f"{sid}（{status_label.get(src_statuses.get(sid), src_statuses.get(sid) or '未找到')}）"
                    for sid in src_ids)
                lines.append(f"   - 关联来源：{src_desc}")
            lines.append(f"   - {ev_refs(ai)}")
        if rev["pending_items"]:
            sec_cursor += 1
            lines += ["", f"## {cn_num[sec_cursor]}、待人工确认事项", ""]
            for i, p in enumerate(rev["pending_items"], 1):
                subtype = (p.get("metadata") or {}).get("subtype") or "pending"
                lines.append(f"{i}. [{subtype}] {p.get('quote_text')}")
                lines.append(f"   - 状态：{status_label.get(p.get('review_status'), p.get('review_status'))}")
                lines.append(f"   - 说话人：{p.get('speaker_label')}（角色确认状态：{p.get('role_verification_status')}）")
                lines.append(f"   - {ev_refs(p)}")
        sec_cursor += 1
        lines += ["", f"## {cn_num[sec_cursor]}、证据分段索引", "",
                  "| 分段 | 时间轴(ms) | WAV(ms) | 说话人 | 角色 | 确认文本 |", "|---|---|---|---|---|---|"]
        for s in rev["evidence_segments"]:
            lines.append(f"| `{s.get('segment_id')}` | {s.get('start_ms')}–{s.get('end_ms')} | {s.get('wav_start_ms')}–{s.get('wav_end_ms')} |"
                         f" {esc(s.get('speaker_label'))} | {s.get('role')}({s.get('role_source')}) | {esc(s.get('text'))} |")
        lines.append("")
        return f"earwhisper_review_{sid}_{review_run_id}.md", "text/markdown; charset=utf-8", "\n".join(lines).encode("utf-8")

    def review_status(self) -> dict:
        with self._lock():
            conn = self._conn()
            try:
                runs = conn.execute("SELECT COUNT(*) FROM review_runs").fetchone()[0]
                items = conn.execute("SELECT COUNT(*) FROM review_items").fetchone()[0]
            except Exception:
                runs = items = None
        return {
            "enabled": True, "algorithm": REVIEW_ALGORITHM,
            "engine_version": REVIEW_ENGINE_VERSION,
            "llm_used": True, "llm_available_integration": True,
            "llm_note": "AI 推导建议由本地 Ollama Qwen 基于已校验证据锚点生成；无可用本地模型、输出非 JSON 或证据校验失败时回退确定性规则。",
            "review_runs": runs, "review_items": items,
            "teacher_label_policy": "仅 role_source in (manual, verified, voiceprint) 且 role=teacher 才标注为老师",
            "ai_suggestion_policy": "AI 推导建议由本地 Qwen 证据约束生成（规则兜底），独立类型、ai_generated=true、is_teacher_quote=false，禁止作为老师原话引用",
            "evidence_validator": "rejects missing segment_id and out-of-bounds audio ranges; AI suggestions only cite supplied review anchors and server-backfilled evidence",
        }
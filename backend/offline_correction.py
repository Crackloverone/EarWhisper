# -*- coding: utf-8 -*-
"""Round 6 纠错 Mixin：术语库/来源、候选建议持久化、人工接受/拒绝/撤销与版本隔离。"""
from __future__ import annotations

import hashlib
import json
import time
import uuid

from .correction import (
    CALIBRATION_STATUS, MODE_ALIASES, MODES, SOURCE_TYPES, classify_risk, correction_env_config,
    dump_json, extract_terms_from_authorized_text, generate_candidates, normalize_term,
    parse_json, pinyin_sequence, split_chunks, term_key,
)
from .offline_core import OfflineError, now_ts


def _row_dict(row) -> dict:
    return dict(row) if row is not None else {}


class OfflineCorrectionMixin:
    # ------------------------------------------------------------------ 配置/诊断
    def correction_status(self) -> dict:
        cfg = correction_env_config()
        out = {
            "enabled": cfg["enabled"], "mode": cfg["mode"], "requested_mode": cfg["requested_mode"],
            "mode_source": cfg["mode_source"], "env_var": cfg["env_var"], "flags": cfg["flags"],
            "pinyin_available": cfg["pinyin_available"], "degraded": cfg["degraded"],
            "degradation_notes": cfg["degradation_notes"],
            "confidence_calibration_status": CALIBRATION_STATUS,
            "llm_enabled": cfg["llm_enabled"], "llm_note": cfg["llm_note"],
            "auto_apply_default": False,
        }
        try:
            with self._lock():
                conn = self._conn()
                out["term_count"] = conn.execute(
                    "SELECT COUNT(*) FROM project_terms WHERE enabled=1").fetchone()[0]
                out["source_count"] = conn.execute(
                    "SELECT COUNT(*) FROM term_sources WHERE authorized=1").fetchone()[0]
                out["suggestion_count"] = conn.execute(
                    "SELECT COUNT(*) FROM correction_suggestions").fetchone()[0]
        except Exception:
            out["term_count"] = None
        return out

    # ------------------------------------------------------------------ 术语库与来源
    def import_terms(self, payload: dict) -> dict:
        """从用户明确授权的项目资料写入术语与来源；未授权直接拒绝。"""
        payload = payload or {}
        if payload.get("authorized") is not True:
            raise OfflineError("source_not_authorized", "必须明确确认资料已授权，才会写入项目术语库", 403)
        source_type = str(payload.get("source_type") or "").strip()
        if source_type not in SOURCE_TYPES:
            raise OfflineError("invalid_source_type",
                               f"source_type 必须是 {SOURCE_TYPES} 之一", 400)
        text = normalize_term(payload.get("text") or "")
        raw_terms = payload.get("terms")
        name = normalize_term(payload.get("name") or "") or source_type
        location = normalize_term(payload.get("location") or "") or ("manual" if source_type == "manual" else name)
        domain_default = normalize_term(payload.get("domain") or "")
        if not text and not raw_terms:
            raise OfflineError("empty_source", "缺少可导入的授权文本或术语条目", 400)
        if isinstance(raw_terms, str):
            raw_terms = [raw_terms]
        entries: list[dict] = []
        if isinstance(raw_terms, list) and raw_terms:
            for item in raw_terms:
                if isinstance(item, dict):
                    term = normalize_term(item.get("term") or "")
                    aliases = item.get("aliases") or []
                    if isinstance(aliases, str):
                        aliases = [aliases]
                    entries.append({
                        "term": term,
                        "aliases": [normalize_term(a) for a in aliases if normalize_term(a)],
                        "domain": normalize_term(item.get("domain") or domain_default),
                    })
                else:
                    term = normalize_term(item or "")
                    if term:
                        entries.append({"term": term, "aliases": [], "domain": domain_default})
        elif text:
            extracted = extract_terms_from_authorized_text(text, source_type)
            entries = [{"term": t, "aliases": [], "domain": domain_default} for t in extracted]
        if not entries:
            raise OfflineError("no_terms_extracted", "未从授权资料中提取到可用术语（至少 2 个字符）", 400)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        source_id = "src_" + uuid.uuid4().hex[:12]
        now = now_ts()
        out_terms = []
        with self._lock():
            conn = self._conn()
            conn.execute(
                "INSERT INTO term_sources (source_id, name, source_type, location, authorized, content_digest, char_count, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (source_id, name, source_type, location, 1, digest, len(text), now))
            for chunk in split_chunks(text, source_id) if text else []:
                conn.execute(
                    "INSERT INTO term_chunks (chunk_id, source_id, term_id, text, location, created_at)"
                    " VALUES (?,?,?,?,?,?)",
                    ("chk_" + uuid.uuid4().hex[:12], source_id, "", chunk["text"], chunk["location"], now))
            for entry in entries:
                term = entry["term"]
                if len(term) < 2:
                    continue
                norm = term_key(term)
                existing = conn.execute(
                    "SELECT * FROM project_terms WHERE source_id=? AND normalized_term=?",
                    (source_id, norm)).fetchone()
                if existing:
                    out_terms.append(self._term_to_dict(existing, source_name=name, source_location=location))
                    continue
                py_list = pinyin_sequence(term)
                term_id = "term_" + uuid.uuid4().hex[:12]
                aliases = [a for a in dict.fromkeys(entry["aliases"] + ([term] if term not in entry["aliases"] else []))]
                conn.execute(
                    "INSERT INTO project_terms (term_id, term, normalized_term, pinyin, pinyin_json, aliases, domain,"
                    " source_id, source_location, source_type, created_at, updated_at, enabled)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (term_id, term, norm, " ".join(py_list), dump_json(py_list), dump_json(aliases),
                     entry.get("domain") or "", source_id, location, source_type, now, now, 1))
                row = conn.execute("SELECT * FROM project_terms WHERE term_id=?", (term_id,)).fetchone()
                out_terms.append(self._term_to_dict(row, source_name=name, source_location=location))
            conn.commit()
        return {
            "ok": True, "source_id": source_id, "source_type": source_type,
            "name": name, "location": location, "authorized": True,
            "term_count": len(out_terms), "terms": out_terms,
        }

    def add_manual_term(self, payload: dict) -> dict:
        payload = dict(payload or {})
        payload["authorized"] = payload.get("authorized", True) is True
        payload["source_type"] = "manual"
        payload.setdefault("name", "用户手工词条")
        payload.setdefault("location", "manual")
        term = normalize_term(payload.get("term") or payload.get("text") or "")
        if len(term) < 2:
            raise OfflineError("invalid_term", "术语至少需要 2 个字符", 400)
        payload["terms"] = [{"term": term, "aliases": payload.get("aliases") or [], "domain": payload.get("domain") or ""}]
        payload.setdefault("text", term)
        return self.import_terms(payload)

    @staticmethod
    def _term_to_dict(row, *, source_name: str | None = None, source_location: str | None = None) -> dict:
        d = _row_dict(row)
        aliases = parse_json(d.get("aliases"), [])
        d["aliases"] = aliases
        d["pinyin_json"] = parse_json(d.get("pinyin_json"), [])
        d["enabled"] = bool(d.get("enabled", 1))
        if source_name is not None:
            d["source_name"] = source_name
        if source_location is not None:
            d["source_location"] = source_location
        return d

    def list_terms(self, include_disabled: bool = True) -> dict:
        with self._lock():
            conn = self._conn()
            q = ("SELECT t.*, s.name AS source_name, s.location AS source_location_db,"
                 " s.source_type AS source_type_join FROM project_terms t"
                 " LEFT JOIN term_sources s ON s.source_id=t.source_id")
            if not include_disabled:
                q += " WHERE t.enabled=1"
            q += " ORDER BY t.created_at DESC, t.term_id"
            rows = conn.execute(q).fetchall()
            sources = conn.execute("SELECT * FROM term_sources ORDER BY created_at DESC").fetchall()
        terms = []
        for r in rows:
            d = self._term_to_dict(r)
            d["source_name"] = d.get("source_name") or ""
            d["source_location"] = d.get("source_location") or d.get("source_location_db") or ""
            terms.append(d)
        return {"terms": terms, "count": len(terms),
                "sources": [dict(s) for s in sources]}

    def update_term(self, term_id: str, payload: dict) -> dict:
        payload = payload or {}
        with self._lock():
            conn = self._conn()
            row = conn.execute("SELECT * FROM project_terms WHERE term_id=?", (term_id,)).fetchone()
            if not row:
                raise OfflineError("term_not_found", "术语不存在", 404)
            sets, params = [], []
            if "enabled" in payload:
                sets.append("enabled=?")
                params.append(1 if payload.get("enabled") else 0)
            if "aliases" in payload:
                aliases = payload.get("aliases") or []
                if isinstance(aliases, str):
                    aliases = [aliases]
                aliases = [normalize_term(a) for a in aliases if normalize_term(a)]
                current = parse_json(row["aliases"], [])
                merged = list(dict.fromkeys(current + aliases))
                sets.append("aliases=?")
                params.append(dump_json(merged))
            if "domain" in payload:
                sets.append("domain=?")
                params.append(normalize_term(payload.get("domain") or ""))
            if not sets:
                raise OfflineError("empty_edit", "没有需要修改的术语字段", 400)
            sets.append("updated_at=?")
            params.append(now_ts())
            params.append(term_id)
            conn.execute(f"UPDATE project_terms SET {', '.join(sets)} WHERE term_id=?", params)
            conn.commit()
            row = conn.execute("SELECT * FROM project_terms WHERE term_id=?", (term_id,)).fetchone()
        return {"ok": True, "term": self._term_to_dict(row)}

    def delete_term(self, term_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            row = conn.execute("SELECT term_id FROM project_terms WHERE term_id=?", (term_id,)).fetchone()
            if not row:
                raise OfflineError("term_not_found", "术语不存在", 404)
            conn.execute("DELETE FROM project_terms WHERE term_id=?", (term_id,))
            conn.commit()
        return {"ok": True, "term_id": term_id}

    def _authorized_terms_and_chunks(self, conn):
        rows = conn.execute(
            "SELECT t.*, s.name AS source_name, s.source_type AS source_type_join,"
            " s.location AS source_location_join"
            " FROM project_terms t JOIN term_sources s ON s.source_id=t.source_id"
            " WHERE t.enabled=1 AND s.authorized=1 ORDER BY t.created_at DESC").fetchall()
        terms = []
        for r in rows:
            d = self._term_to_dict(r)
            d["source_name"] = d.get("source_name") or ""
            d["source_type"] = d.get("source_type") or d.get("source_type_join") or ""
            d["source_location"] = d.get("source_location") or d.get("source_location_join") or ""
            terms.append(d)
        chunks = []
        for r in conn.execute(
                "SELECT c.*, s.name AS source_name, s.source_type, s.location AS source_location"
                " FROM term_chunks c JOIN term_sources s ON s.source_id=c.source_id"
                " WHERE s.authorized=1 ORDER BY c.created_at, c.chunk_id").fetchall():
            chunks.append(dict(r))
        return terms, chunks

    # ------------------------------------------------------------------ 建议生成/查询
    @staticmethod
    def _suggestion_to_dict(row) -> dict:
        d = _row_dict(row)
        d["candidate_sources"] = parse_json(d.get("candidate_sources"), [])
        d["evidence_features"] = parse_json(d.get("evidence_features"), {})
        d["risk_flags"] = parse_json(d.get("risk_flags"), [])
        d.update(classify_risk(d["risk_flags"]))  # R7-0：高风险默认折叠展示，但绝不自动应用
        d["confidence_score"] = float(d.get("confidence_score") or 0.0)
        d["confidence_calibration_status"] = d.get("confidence_calibration_status") or CALIBRATION_STATUS
        d["score_label"] = "排序分（未校准，不是正确概率）"
        d["requires_manual_confirmation"] = bool(d.get("requires_manual_confirmation", 1))
        d["auto_apply_allowed"] = False
        d["start_char"] = int(d.get("start_char") or 0)
        d["end_char"] = int(d.get("end_char") or 0)
        d["term_sources"] = (d.get("evidence_features") or {}).get("term_sources") or []
        return d

    def generate_suggestions(self, run_id: str, segment_id: str | None = None, *,
                             mode: str | None = None, pinyin_available: bool | None = None) -> dict:
        t0 = time.perf_counter()
        cfg = correction_env_config()
        if mode is not None:
            canonical = MODE_ALIASES.get(mode, MODE_ALIASES.get(str(mode).lower(), mode))
            if canonical not in MODES:
                raise OfflineError("invalid_mode", f"未知纠错模式：{mode}（可选 {list(MODES)}）", 400)
            cfg["mode"] = canonical
            cfg["flags"] = dict(MODES[canonical])
            if cfg["flags"]["pinyin"] and not cfg["pinyin_available"]:
                cfg["flags"]["pinyin"] = False
                cfg["degraded"] = True
                cfg["degradation_notes"] = list(dict.fromkeys(cfg["degradation_notes"] + ["pinyin_dependency_unavailable"]))
        out_base = {
            "enabled": cfg["enabled"], "mode": cfg["mode"], "requested_mode": cfg["requested_mode"],
            "flags": cfg["flags"], "pinyin_available": cfg["pinyin_available"],
            "degraded": cfg["degraded"], "degradation_notes": cfg["degradation_notes"],
            "confidence_calibration_status": CALIBRATION_STATUS,
            "confidence_score_note": "confidence_score 未校准，仅用于候选排序，不代表统计正确概率",
            "auto_apply": False, "suggestions": [],
        }
        if not cfg["enabled"]:
            out_base["diagnostics"] = {"disabled": True}
            out_base["timings_ms"] = {"generate_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
            return out_base
        with self._lock():
            conn = self._conn()
            run = conn.execute("SELECT * FROM offline_runs WHERE run_id=?", (run_id,)).fetchone()
            if not run:
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            sess = conn.execute("SELECT session_id FROM offline_runs WHERE run_id=?", (run_id,)).fetchone()
            session_id = sess["session_id"]
            q = "SELECT * FROM offline_segments WHERE run_id=?"
            params: list = [run_id]
            if segment_id:
                q += " AND segment_id=?"
                params.append(segment_id)
            q += " ORDER BY seg_index ASC"
            segs = [dict(r) for r in conn.execute(q, params).fetchall()]
            if segment_id and not segs:
                raise OfflineError("segment_not_found", "转写分段不存在", 404)
            term_rows, chunk_rows = self._authorized_terms_and_chunks(conn)
            all_diags = []
            generated = 0
            reused = 0
            inserted_or_reused = []
            try:
                import tracemalloc
                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                tracemalloc.reset_peak()
                current_mem, peak_mem = tracemalloc.get_traced_memory()
            except Exception:
                was_tracing, peak_mem = True, 0
            generation_ms = 0.0
            for seg in segs:
                raw_text = seg.get("raw_text") or ""
                meta = {"segment_id": seg.get("segment_id"), "speaker_cluster": seg.get("speaker_cluster"),
                        "role": seg.get("role"), "quality_flags": parse_json(seg.get("quality_flags"), [])}
                result = generate_candidates(
                    raw_text, term_rows, chunk_rows, config=cfg, segment_meta=meta,
                    pinyin_available=pinyin_available if pinyin_available is not None else cfg["pinyin_available"])
                generation_ms += float(result.get("timings_ms") or 0.0)
                all_diags.append(result.get("diagnostics") or {})
                cands = result.get("candidates") or []
                existing_rows = conn.execute(
                    "SELECT * FROM correction_suggestions WHERE run_id=? AND segment_id=?",
                    (run_id, seg["segment_id"])).fetchall()
                existing_by_key = {
                    (r["start_char"], r["end_char"], r["original_span"], r["proposed_span"]): dict(r)
                    for r in existing_rows
                }
                new_keys = set()
                for c in cands:
                    key = (c["start_char"], c["end_char"], c["original_span"], c["proposed_span"])
                    new_keys.add(key)
                    now = now_ts()
                    old = existing_by_key.get(key)
                    if old:
                        sug_id = old["suggestion_id"]
                        conn.execute(
                            "UPDATE correction_suggestions SET candidate_sources=?, evidence_features=?,"
                            " confidence_score=?, confidence_calibration_status=?, risk_flags=?,"
                            " requires_manual_confirmation=?, auto_apply_allowed=0, term_id=?, term=?, updated_at=?"
                            " WHERE suggestion_id=?",
                            (dump_json(c["candidate_sources"]), dump_json(c["evidence_features"]),
                             float(c["confidence_score"]), c["confidence_calibration_status"],
                             dump_json(c["risk_flags"]), 1 if c.get("requires_manual_confirmation") else 0,
                             c.get("term_id"), c.get("term") or "", now, sug_id))
                        reused += 1
                    else:
                        sug_id = "sug_" + uuid.uuid4().hex[:14]
                        conn.execute(
                            "INSERT INTO correction_suggestions (suggestion_id, run_id, session_id, segment_id,"
                            " original_span, proposed_span, start_char, end_char, candidate_sources, evidence_features,"
                            " confidence_score, confidence_calibration_status, risk_flags, review_status,"
                            " requires_manual_confirmation, auto_apply_allowed, term_id, term, created_at, updated_at)"
                            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (sug_id, run_id, session_id, seg["segment_id"], c["original_span"], c["proposed_span"],
                             c["start_char"], c["end_char"], dump_json(c["candidate_sources"]),
                             dump_json(c["evidence_features"]), float(c["confidence_score"]),
                             c["confidence_calibration_status"], dump_json(c["risk_flags"]), "suggested", 1, 0,
                             c.get("term_id"), c.get("term") or "", now, now))
                        generated += 1
                    inserted_or_reused.append(sug_id)
                # 清理本轮未再出现的旧“待处理”建议；已接受/已拒绝保留供审计
                for key, old in existing_by_key.items():
                    if key not in new_keys and old["review_status"] == "suggested":
                        conn.execute("DELETE FROM correction_suggestions WHERE suggestion_id=?",
                                     (old["suggestion_id"],))
            conn.commit()
            rows = conn.execute(
                "SELECT * FROM correction_suggestions WHERE run_id=?"
                + (" AND segment_id=?" if segment_id else "")
                + " ORDER BY segment_id, start_char, confidence_score DESC",
                ([run_id, segment_id] if segment_id else [run_id])).fetchall()
            suggestions = [self._suggestion_to_dict(r) for r in rows]
            try:
                if not was_tracing:
                    _, peak_mem = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
            except Exception:
                pass
        merged_diags = {
            "mode": cfg["mode"], "term_count": len(term_rows), "chunk_count": len(chunk_rows),
            "empty_knowledge_base": len(term_rows) == 0,
            "pinyin_available": cfg["pinyin_available"],
            "degraded": cfg["degraded"], "degradation_notes": cfg["degradation_notes"],
            "segments_scanned": len(segs), "candidates_generated": generated,
            "existing_suggestions_reused": reused,
        }
        out_base.update({
            "suggestions": suggestions, "diagnostics": merged_diags,
            "timings_ms": {"generate_ms": round(generation_ms, 3),
                           "total_ms": round((time.perf_counter() - t0) * 1000.0, 3)},
            "peak_memory_kb": round(peak_mem / 1024.0, 1),
        })
        return out_base

    def list_suggestions(self, run_id: str, segment_id: str | None = None) -> dict:
        with self._lock():
            conn = self._conn()
            if not conn.execute("SELECT 1 FROM offline_runs WHERE run_id=?", (run_id,)).fetchone():
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            q = "SELECT * FROM correction_suggestions WHERE run_id=?"
            params: list = [run_id]
            if segment_id:
                q += " AND segment_id=?"
                params.append(segment_id)
            q += " ORDER BY segment_id, start_char, confidence_score DESC"
            rows = conn.execute(q, params).fetchall()
        return {"run_id": run_id, "suggestions": [self._suggestion_to_dict(r) for r in rows],
                "confidence_calibration_status": CALIBRATION_STATUS,
                "confidence_score_note": "confidence_score 未校准，仅用于候选排序，不代表统计正确概率"}

    # ------------------------------------------------------------------ 人工确认（走现有修订记录）
    def _require_suggestion(self, conn, suggestion_id: str) -> dict:
        row = conn.execute("SELECT * FROM correction_suggestions WHERE suggestion_id=?", (suggestion_id,)).fetchone()
        if not row:
            raise OfflineError("suggestion_not_found", "纠错建议不存在", 404)
        return dict(row)

    def _log_suggestion_action(self, conn, s: dict, action: str, detail: dict | None = None):
        conn.execute(
            "INSERT INTO correction_actions (suggestion_id, run_id, session_id, action, detail, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (s["suggestion_id"], s["run_id"], s["session_id"], action, dump_json(detail or {}), now_ts()))

    def _latest_segment_text(self, conn, run_id: str, segment_id: str) -> tuple[str, int | None]:
        seg = conn.execute("SELECT raw_text FROM offline_segments WHERE run_id=? AND segment_id=?",
                           (run_id, segment_id)).fetchone()
        if not seg:
            raise OfflineError("segment_not_found", "转写分段不存在", 404)
        row = conn.execute(
            "SELECT edit_id, new_value FROM offline_segment_edits WHERE run_id=? AND segment_id=?"
            " AND field='text' AND reverted=0 ORDER BY edit_id DESC LIMIT 1",
            (run_id, segment_id)).fetchone()
        if row:
            return row["new_value"] or "", int(row["edit_id"])
        return seg["raw_text"] or "", None

    def accept_suggestion(self, suggestion_id: str, *, confirm_fact_change: bool = False) -> dict:
        with self._lock():
            conn = self._conn()
            s = self._require_suggestion(conn, suggestion_id)
            if s["review_status"] == "accepted":
                return {"ok": True, "already": True, "suggestion": self._suggestion_to_dict(s),
                        "edit_id": s.get("review_edit_id")}
            risk_meta = classify_risk(parse_json(s.get("risk_flags"), []))
            if risk_meta.get("requires_fact_change_confirmation") and not confirm_fact_change:
                raise OfflineError("fact_change_confirmation_required",
                                   "该建议可能改变数字、否定词、限定词或实体含义；确认前必须核对原声并显式确认，系统不会自动应用",
                                   409)
            run_id, segment_id = s["run_id"], s["segment_id"]
            raw_row = conn.execute("SELECT raw_text FROM offline_segments WHERE run_id=? AND segment_id=?",
                                   (run_id, segment_id)).fetchone()
            if not raw_row:
                raise OfflineError("segment_not_found", "转写分段不存在", 404)
            raw_text = raw_row["raw_text"] or ""
            current, latest_edit_id = self._latest_segment_text(conn, run_id, segment_id)
            if latest_edit_id is not None:
                raise OfflineError("manual_edit_conflict",
                                   "该分段已有其他人工修订；为避免静默覆盖，请先撤销或人工合并后再处理建议", 409)
            start, end = int(s["start_char"]), int(s["end_char"])
            if start < 0 or end > len(current) or current[start:end] != s["original_span"]:
                raise OfflineError("span_changed", "原文片段位置/内容已变化，建议已失效，请重新生成", 409)
            new_text = current[:start] + s["proposed_span"] + current[end:]
            if len(new_text) > 2000:
                raise OfflineError("text_too_long", "文本过长（>2000 字）", 400)
            now = now_ts()
            cur = conn.execute(
                "INSERT INTO offline_segment_edits (run_id, session_id, segment_id, field, old_value, new_value, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (run_id, s["session_id"], segment_id, "text", current, new_text, now))
            edit_id = int(cur.lastrowid)
            conn.execute(
                "UPDATE correction_suggestions SET review_status='accepted', review_edit_id=?, reviewed_at=?,"
                " updated_at=? WHERE suggestion_id=?",
                (edit_id, now, now, suggestion_id))
            self._log_suggestion_action(conn, s, "accept", {"edit_id": edit_id, "new_text": new_text})
            conn.commit()
            s = self._require_suggestion(conn, suggestion_id)
        return {"ok": True, "already": False, "suggestion": self._suggestion_to_dict(s), "edit_id": edit_id}

    def reject_suggestion(self, suggestion_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            s = self._require_suggestion(conn, suggestion_id)
            if s["review_status"] == "accepted":
                raise OfflineError("accepted_requires_undo", "该建议已被接受，请先撤销接受再拒绝", 409)
            if s["review_status"] == "rejected":
                return {"ok": True, "already": True, "suggestion": self._suggestion_to_dict(s)}
            now = now_ts()
            conn.execute(
                "UPDATE correction_suggestions SET review_status='rejected', reviewed_at=?, updated_at=?"
                " WHERE suggestion_id=?", (now, now, suggestion_id))
            self._log_suggestion_action(conn, s, "reject", {})
            conn.commit()
            s = self._require_suggestion(conn, suggestion_id)
        return {"ok": True, "already": False, "suggestion": self._suggestion_to_dict(s)}

    def undo_suggestion(self, suggestion_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            s = self._require_suggestion(conn, suggestion_id)
            if s["review_status"] == "suggested":
                return {"ok": True, "already": True, "suggestion": self._suggestion_to_dict(s)}
            if s["review_status"] != "accepted":
                raise OfflineError("not_accepted", "只有已接受且尚未撤销的建议可以撤销接受", 409)
            edit_id = s.get("review_edit_id")
            edit = conn.execute("SELECT * FROM offline_segment_edits WHERE edit_id=? AND reverted=0",
                                (edit_id,)).fetchone() if edit_id else None
            if not edit:
                # 修订记录可能已被人工独立撤销；同步建议状态，不重复改动文本
                now = now_ts()
                conn.execute(
                    "UPDATE correction_suggestions SET review_status='suggested', review_edit_id=NULL,"
                    " reviewed_at=?, updated_at=? WHERE suggestion_id=?",
                    (now, now, suggestion_id))
                self._log_suggestion_action(conn, s, "undo_noop_edit_already_reverted", {})
                conn.commit()
                return {"ok": True, "already": True, "suggestion": self._suggestion_to_dict(
                    self._require_suggestion(conn, suggestion_id))}
            latest = conn.execute(
                "SELECT edit_id FROM offline_segment_edits WHERE run_id=? AND segment_id=? AND field='text'"
                " AND reverted=0 ORDER BY edit_id DESC LIMIT 1",
                (s["run_id"], s["segment_id"])).fetchone()
            if latest and int(latest["edit_id"]) != int(edit_id):
                raise OfflineError("later_manual_edits_exist",
                                   "接受该建议后又有新的人工修订，不能直接撤销；请先在修订记录中处理后续修改", 409)
            now = now_ts()
            conn.execute("UPDATE offline_segment_edits SET reverted=1 WHERE edit_id=?", (edit_id,))
            conn.execute(
                "UPDATE correction_suggestions SET review_status='suggested', review_edit_id=NULL,"
                " reviewed_at=?, updated_at=? WHERE suggestion_id=?", (now, now, suggestion_id))
            self._log_suggestion_action(conn, s, "undo", {"reverted_edit_id": edit_id})
            conn.commit()
            s = self._require_suggestion(conn, suggestion_id)
        return {"ok": True, "already": False, "suggestion": self._suggestion_to_dict(s),
                "reverted_edit_id": edit_id}

    # ------------------------------------------------------------------ 工作台读取/导出辅助
    def attach_suggestions_to_segments(self, conn, run_id: str, segments: list[dict]) -> list[dict]:
        rows = conn.execute(
            "SELECT * FROM correction_suggestions WHERE run_id=? ORDER BY segment_id, start_char, confidence_score DESC",
            (run_id,)).fetchall()
        grouped: dict[str, list[dict]] = {}
        for r in rows:
            grouped.setdefault(r["segment_id"], []).append(self._suggestion_to_dict(r))
        for seg in segments:
            seg_id = seg.get("segment_id")
            sugs = grouped.get(seg_id, [])
            seg["suggestions"] = sugs
            raw_text = seg.get("raw_text") or ""
            suggested = raw_text
            for s in sorted(sugs, key=lambda x: x["start_char"], reverse=True):
                if s.get("review_status") == "rejected":
                    continue
                st, en = int(s["start_char"]), int(s["end_char"])
                if 0 <= st <= en <= len(suggested) and suggested[st:en] == s["original_span"]:
                    suggested = suggested[:st] + s["proposed_span"] + suggested[en:]
            seg["suggested_text"] = suggested
            seg["confirmed_text"] = seg.get("text") or raw_text
            seg["suggestion_count"] = len(sugs)
            seg["pending_suggestion_count"] = sum(1 for s in sugs if s.get("review_status") == "suggested")
        return segments
# -*- coding: utf-8 -*-
"""离线转写版本查询、人工修订（文本/说话人/角色/合并/撤销）与导出。"""
from __future__ import annotations

import json
import re

from .offline_core import OfflineError, ROLES, SAMPLE_RATE, iso_ts, now_ts


class OfflineEditMixin:
    # ------------------------------------------------------------------ 基础读取
    @staticmethod
    def _default_speaker_name(cluster_id: str | None) -> str:
        if not cluster_id:
            return "未识别说话人"
        m = re.search(r"(\d+)$", cluster_id)
        if m:
            n = int(m.group(1))
            if 0 <= n < 26:
                return f"说话人 {chr(65 + n)}"
        return cluster_id

    def _speaker_rows(self, conn, run_id: str) -> dict[str, dict]:
        rows = conn.execute(
            "SELECT * FROM offline_speakers WHERE run_id=? ORDER BY cluster_id", (run_id,)).fetchall()
        return {r["cluster_id"]: dict(r) for r in rows}

    @staticmethod
    def _resolve_cluster(cluster_id: str | None, speakers: dict[str, dict]) -> str | None:
        if not cluster_id:
            return None
        cur = cluster_id
        seen = set()
        while cur in speakers and cur not in seen:
            seen.add(cur)
            nxt = speakers[cur].get("merged_into")
            if not nxt:
                return cur
            cur = nxt
        return cur or cluster_id

    def _segment_edits(self, conn, run_id: str, segment_id: str | None = None) -> dict[str, dict[str, str]]:
        q = "SELECT * FROM offline_segment_edits WHERE run_id=? AND reverted=0"
        params: list = [run_id]
        if segment_id is not None:
            q += " AND segment_id=?"
            params.append(segment_id)
        q += " ORDER BY edit_id ASC"
        out: dict[str, dict[str, str]] = {}
        for r in conn.execute(q, params).fetchall():
            out.setdefault(r["segment_id"], {})[r["field"]] = r["new_value"]
        return out

    # ------------------------------------------------------------------ 版本详情
    def get_run(self, run_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            row = conn.execute("SELECT * FROM offline_runs WHERE run_id=?", (run_id,)).fetchone()
            if not row:
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            run = dict(row)
            try:
                summary = json.loads(run.get("summary_json") or "{}")
            except Exception:
                summary = {}
            session = conn.execute("SELECT * FROM defense_sessions WHERE session_id=?", (run["session_id"],)).fetchone()
            seg_rows = conn.execute(
                "SELECT * FROM offline_segments WHERE run_id=? ORDER BY seg_index ASC", (run_id,)).fetchall()
            speakers = self._speaker_rows(conn, run_id)
            edits = self._segment_edits(conn, run_id)
            seg_hist = conn.execute(
                "SELECT field, old_value, new_value, reverted, created_at FROM offline_segment_edits"
                " WHERE run_id=? ORDER BY edit_id DESC LIMIT 40", (run_id,)).fetchall()
            spk_hist = conn.execute(
                "SELECT cluster_id, field, old_value, new_value, reverted, created_at FROM offline_speaker_edits"
                " WHERE run_id=? ORDER BY edit_id DESC LIMIT 40", (run_id,)).fetchall()
        seg_counts: dict[str, int] = {}
        seg_durations: dict[str, int] = {}
        segments = []
        for r in seg_rows:
            seg = dict(r)
            try:
                flags = json.loads(seg.get("quality_flags") or "[]")
            except Exception:
                flags = []
            raw_cluster = seg.get("speaker_cluster")
            seg_edits = edits.get(seg["segment_id"], {})
            cluster = seg_edits.get("speaker_cluster", raw_cluster)
            cluster = self._resolve_cluster(cluster, speakers)
            sp = speakers.get(cluster) if cluster else None
            text = seg_edits.get("text", seg["raw_text"])
            if "role" in seg_edits:
                role, role_source = seg_edits["role"], "manual"
            elif sp and sp.get("role") != "unknown" and sp.get("role_source") != "none":
                role, role_source = sp["role"], (sp.get("role_source") or "manual")
            else:
                role, role_source = (seg.get("role") or "unknown"), (seg.get("role_source") or "none")
            label = None
            if sp and sp.get("display_name"):
                label = sp["display_name"]
            label = label or (self._default_speaker_name(cluster) if cluster else "未识别说话人")
            seg.update({
                "original_speaker_cluster": raw_cluster,
                "original_speaker_label": self._default_speaker_name(raw_cluster) if raw_cluster else "未识别说话人",
                "speaker_cluster": cluster, "speaker_label": label,
                "text": text, "role": role, "role_source": role_source,
                "quality_flags": flags, "edited_fields": sorted(seg_edits.keys()),
                "wav_start_ms": int(round(seg["wav_start_sample"] * 1000.0 / SAMPLE_RATE)),
                "wav_end_ms": int(round(seg["wav_end_sample"] * 1000.0 / SAMPLE_RATE)),
            })
            key = cluster or "__none__"
            seg_counts[key] = seg_counts.get(key, 0) + 1
            seg_durations[key] = seg_durations.get(key, 0) + int(seg["end_ms"] - seg["start_ms"])
            segments.append(seg)
        with self._lock():
            self.attach_suggestions_to_segments(self._conn(), run_id, segments)
        speaker_list = []
        for cid, sp in sorted(speakers.items()):
            children = [c for c in speakers if c != cid and self._resolve_cluster(c, speakers) == cid]
            speaker_list.append({
                "cluster_id": cid,
                "display_name": sp.get("display_name") or self._default_speaker_name(cid),
                "custom_name": sp.get("display_name"),
                "role": sp.get("role") or "unknown",
                "role_source": sp.get("role_source") or "none",
                "verified": bool(sp.get("verified")),
                "similarity": sp.get("similarity"),
                "merged_into": sp.get("merged_into") if sp.get("merged_into") else None,
                "is_merged": bool(sp.get("merged_into")),
                "merged_from": children,
                "own_segment_count": seg_counts.get(cid, 0),
                "own_duration_ms": seg_durations.get(cid, 0),
                "segment_count": seg_counts.get(cid, 0),
                "duration_ms": seg_durations.get(cid, 0),
            })
        return {
            "run": {
                "run_id": run["run_id"], "job_id": run["job_id"], "session_id": run["session_id"],
                "version_no": run["version_no"], "audio_digest": run["audio_digest"],
                "audio_path": run["audio_path"], "model_revision": run["model_revision"],
                "config_digest": run["config_digest"], "speaker_status": run["speaker_status"],
                "created_at": run["created_at"], "completed_at": run["completed_at"],
                "summary": summary, "fake_adapter": bool(summary.get("fake_adapter")),
                "audio_url": f"/api/defense/sessions/{run['session_id']}/audio",
            },
            "session": ({"session_id": session["session_id"], "title": session["title"],
                         "duration_ms": session["duration_ms"], "session_status": session["session_status"],
                         "recording_status": session["recording_status"],
                         "offline_status": session["offline_status"]} if session else None),
            "speakers": speaker_list, "segments": segments,
            "raw_model_clusters": summary.get("speaker", {}).get("raw_clusters") or summary.get("speaker", {}).get("clusters") or [],
            "final_model_clusters": summary.get("speaker", {}).get("clusters") or [],
            "short_segment_merges": summary.get("speaker", {}).get("short_segment_merges") or [],
            "history": {"segment_edits": [dict(r) for r in seg_hist],
                        "speaker_edits": [dict(r) for r in spk_hist]},
        }

    def get_session_transcript(self, session_id: str, run_id: str | None = None,
                               include_detail: bool = True) -> dict:
        session = self.mgr.get_session(session_id)
        if session is None:
            raise OfflineError("session_not_found", "会话不存在", 404)
        with self._lock():
            conn = self._conn()
            runs = conn.execute(
                "SELECT * FROM offline_runs WHERE session_id=? ORDER BY version_no DESC, created_at DESC",
                (session_id,)).fetchall()
            latest_job = conn.execute(
                "SELECT * FROM offline_jobs WHERE session_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (session_id,)).fetchone()
        run_list = []
        for r in runs:
            try:
                sm = json.loads(r["summary_json"] or "{}")
            except Exception:
                sm = {}
            run_list.append({
                "run_id": r["run_id"], "job_id": r["job_id"], "version_no": r["version_no"],
                "created_at": r["created_at"], "completed_at": r["completed_at"],
                "model_revision": r["model_revision"], "speaker_status": r["speaker_status"],
                "segment_count": sm.get("segment_count", 0), "rtf": sm.get("rtf"),
                "fake_adapter": bool(sm.get("fake_adapter")),
                "summary": {k: sm.get(k) for k in ("segment_count", "char_count", "speech_ms", "rtf",
                                                   "speaker", "quality", "audio", "engine") if k in sm},
            })
        selected = run_id
        if not selected and runs:
            selected = runs[0]["run_id"]
        detail = self.get_run(selected) if (selected and include_detail) else None
        jobs = self.list_jobs(session_id)
        return {
            "session_id": session_id,
            "session": {"session_id": session_id, "title": session["title"], "duration_ms": session["duration_ms"],
                        "session_status": session["session_status"], "recording_status": session["recording_status"],
                        "offline_status": session["offline_status"], "created_at": session["created_at"]},
            "runs": run_list, "selected_run_id": selected, "run": detail,
            "latest_job": (self._job_to_dict(dict(latest_job)) if latest_job else None),
            "jobs": jobs, "audio_url": f"/api/defense/sessions/{session_id}/audio",
            "capability": self.capability(),
        }

    # ------------------------------------------------------------------ 人工修订
    def _require_run_and_segment(self, run_id: str, segment_id: str):
        conn = self._conn()
        run = conn.execute("SELECT * FROM offline_runs WHERE run_id=?", (run_id,)).fetchone()
        if not run:
            raise OfflineError("run_not_found", "转写版本不存在", 404)
        seg = conn.execute("SELECT * FROM offline_segments WHERE run_id=? AND segment_id=?",
                           (run_id, segment_id)).fetchone()
        if not seg:
            raise OfflineError("segment_not_found", "转写分段不存在", 404)
        return dict(run), dict(seg)

    def _current_segment_field(self, conn, run_id: str, segment_id: str, seg_raw: dict, field: str):
        row = conn.execute(
            "SELECT new_value FROM offline_segment_edits WHERE run_id=? AND segment_id=? AND field=?"
            " AND reverted=0 ORDER BY edit_id DESC LIMIT 1", (run_id, segment_id, field)).fetchone()
        if row:
            return row["new_value"]
        if field == "text":
            return seg_raw.get("raw_text") or ""
        if field == "speaker_cluster":
            return seg_raw.get("speaker_cluster")
        return seg_raw.get("role") or "unknown"

    def edit_segment(self, run_id: str, segment_id: str, *, text: str | None = None,
                     speaker_cluster: str | None = None, role: str | None = None) -> dict:
        if text is None and speaker_cluster is None and role is None:
            raise OfflineError("empty_edit", "没有需要修改的字段", 400)
        with self._lock():
            conn = self._conn()
            run, seg = self._require_run_and_segment(run_id, segment_id)
            now = now_ts()
            if text is not None:
                new_text = str(text).strip()
                if len(new_text) > 2000:
                    raise OfflineError("text_too_long", "文本过长（>2000 字）", 400)
                old = self._current_segment_field(conn, run_id, segment_id, seg, "text")
                conn.execute(
                    "INSERT INTO offline_segment_edits (run_id, session_id, segment_id, field, old_value, new_value, created_at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (run_id, run["session_id"], segment_id, "text", old, new_text, now))
            if speaker_cluster is not None:
                speakers = self._speaker_rows(conn, run_id)
                if speaker_cluster not in speakers:
                    raise OfflineError("speaker_not_found", f"说话人簇不存在：{speaker_cluster}", 400)
                target = self._resolve_cluster(speaker_cluster, speakers)
                old = self._current_segment_field(conn, run_id, segment_id, seg, "speaker_cluster")
                conn.execute(
                    "INSERT INTO offline_segment_edits (run_id, session_id, segment_id, field, old_value, new_value, created_at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (run_id, run["session_id"], segment_id, "speaker_cluster", old, target, now))
            if role is not None:
                if role not in ROLES:
                    raise OfflineError("invalid_role", f"角色必须是 {ROLES} 之一", 400)
                old = self._current_segment_field(conn, run_id, segment_id, seg, "role")
                conn.execute(
                    "INSERT INTO offline_segment_edits (run_id, session_id, segment_id, field, old_value, new_value, created_at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (run_id, run["session_id"], segment_id, "role", old, role, now))
            conn.commit()
            return {"ok": True, "segment_id": segment_id, "run_id": run_id}

    def undo_segment(self, run_id: str, segment_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            self._require_run_and_segment(run_id, segment_id)
            row = conn.execute(
                "SELECT * FROM offline_segment_edits WHERE run_id=? AND segment_id=? AND reverted=0"
                " ORDER BY edit_id DESC LIMIT 1", (run_id, segment_id)).fetchone()
            if not row:
                raise OfflineError("nothing_to_undo", "该分段没有可撤销的人工修订", 404)
            conn.execute("UPDATE offline_segment_edits SET reverted=1 WHERE edit_id=?", (row["edit_id"],))
            conn.commit()
            return {"ok": True, "undone_field": row["field"], "segment_id": segment_id, "run_id": run_id}

    def update_speaker(self, run_id: str, cluster_id: str, *, display_name: str | None = None,
                       role: str | None = None, merged_into: str | None = None) -> dict:
        if display_name is None and role is None and merged_into is None:
            raise OfflineError("empty_edit", "没有需要修改的说话人字段", 400)
        with self._lock():
            conn = self._conn()
            run = conn.execute("SELECT * FROM offline_runs WHERE run_id=?", (run_id,)).fetchone()
            if not run:
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            speakers = self._speaker_rows(conn, run_id)
            if cluster_id not in speakers:
                raise OfflineError("speaker_not_found", f"说话人簇不存在：{cluster_id}", 400)
            sp = speakers[cluster_id]
            now = now_ts()

            def log(field, old, new):
                conn.execute(
                    "INSERT INTO offline_speaker_edits (run_id, session_id, cluster_id, field, old_value, new_value, created_at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (run_id, run["session_id"], cluster_id, field, old, new, now))

            if display_name is not None:
                name = str(display_name).strip()[:40]
                if not name:
                    raise OfflineError("invalid_name", "说话人名称不能为空", 400)
                log("display_name", sp.get("display_name") or "", name)
                conn.execute("UPDATE offline_speakers SET display_name=?, updated_at=? WHERE run_id=? AND cluster_id=?",
                             (name, now, run_id, cluster_id))
            if role is not None:
                if role not in ROLES:
                    raise OfflineError("invalid_role", f"角色必须是 {ROLES} 之一", 400)
                log("role", sp.get("role") or "unknown", role)
                conn.execute(
                    "UPDATE offline_speakers SET role=?, role_source=?, verified=?, updated_at=?"
                    " WHERE run_id=? AND cluster_id=?",
                    (role, "manual" if role != "unknown" else "none", 1 if role != "unknown" else 0,
                     now, run_id, cluster_id))
            if merged_into is not None:
                target = None if merged_into == "" else merged_into
                if target is not None:
                    if target not in speakers:
                        raise OfflineError("speaker_not_found", f"要合并到的说话人簇不存在：{target}", 400)
                    target = self._resolve_cluster(target, speakers) or target
                    if target == cluster_id:
                        raise OfflineError("merge_cycle", "不能合并到自身或形成环", 400)
                log("merged_into", sp.get("merged_into") or "", target or "")
                conn.execute("UPDATE offline_speakers SET merged_into=?, updated_at=? WHERE run_id=? AND cluster_id=?",
                             (target, now, run_id, cluster_id))
            conn.commit()
            return {"ok": True, "cluster_id": cluster_id, "run_id": run_id}

    def undo_speaker(self, run_id: str, cluster_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            run = conn.execute("SELECT * FROM offline_runs WHERE run_id=?", (run_id,)).fetchone()
            if not run:
                raise OfflineError("run_not_found", "转写版本不存在", 404)
            speakers = self._speaker_rows(conn, run_id)
            if cluster_id not in speakers:
                raise OfflineError("speaker_not_found", f"说话人簇不存在：{cluster_id}", 400)
            row = conn.execute(
                "SELECT * FROM offline_speaker_edits WHERE run_id=? AND cluster_id=? AND reverted=0"
                " ORDER BY edit_id DESC LIMIT 1", (run_id, cluster_id)).fetchone()
            if not row:
                raise OfflineError("nothing_to_undo", "该说话人没有可撤销的人工修订", 404)
            field, old = row["field"], row["old_value"]
            now = now_ts()
            conn.execute("UPDATE offline_speaker_edits SET reverted=1 WHERE edit_id=?", (row["edit_id"],))
            if field == "display_name":
                conn.execute("UPDATE offline_speakers SET display_name=?, updated_at=? WHERE run_id=? AND cluster_id=?",
                             (old or None, now, run_id, cluster_id))
            elif field == "role":
                role = old or "unknown"
                conn.execute(
                    "UPDATE offline_speakers SET role=?, role_source=?, verified=?, updated_at=?"
                    " WHERE run_id=? AND cluster_id=?",
                    (role, "none" if role == "unknown" else "manual", 0 if role == "unknown" else 1,
                     now, run_id, cluster_id))
            elif field == "merged_into":
                conn.execute("UPDATE offline_speakers SET merged_into=?, updated_at=? WHERE run_id=? AND cluster_id=?",
                             (old or None, now, run_id, cluster_id))
            conn.commit()
            return {"ok": True, "undone_field": field, "cluster_id": cluster_id, "run_id": run_id}

    # ------------------------------------------------------------------ 导出
    def export_run(self, run_id: str, fmt: str = "json") -> tuple[str, str, bytes]:
        detail = self.get_run(run_id)
        fmt = (fmt or "json").lower()
        if fmt not in ("json", "md", "markdown"):
            raise OfflineError("invalid_format", "导出格式仅支持 json / md", 400)
        run = detail["run"]
        sid = run["session_id"]
        if fmt == "json":
            payload = {
                "export_type": "earwhisper_round5_transcript", "exported_at": iso_ts(now_ts()),
                "session_id": sid, "audio_url": run["audio_url"],
                "note": "三层文本严格区分：raw_text 为模型原始输出；suggested_text 为系统候选建议（未人工确认、不自动应用）；"
                        "confirmed_text/text 为经人工修订/确认后的当前文本；suggestions 保留每条建议的依据、风险与处理状态。"
                        "start_ms/end_ms 为采集时间轴坐标；wav_start_ms/wav_end_ms 为 recording.wav 内的回听/切片坐标。",
                "run": run, "speakers": detail["speakers"], "segments": detail["segments"],
                "history": detail["history"],
            }
            data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            return f"earwhisper_{sid}_{run_id}.json", "application/json; charset=utf-8", data
        sess = detail.get("session") or {}
        lines = [
            f"# EarWhisper 离线转写 · {sess.get('title') or sid}", "",
            f"- 会话：`{sid}`",
            f"- 转写版本：v{run['version_no']}（`{run_id}`）",
            f"- 模型版本：`{run['model_revision']}`" + ("（测试替身适配器，非真实模型结果）" if run.get("fake_adapter") else ""),
            f"- 时间轴：start_ms/end_ms 为采集时间轴；wav_start_ms/wav_end_ms 对应原音频 `{run['audio_url']}` 可回听片段",
            f"- 说话人阶段：{run['speaker_status']}；角色由汇报阶段主讲人声纹自动确认（主讲人=学生，其他发言人=教师），显示名称可重命名；未匹配角色不代表真实身份", "",
            "## 说话人", "| 簇 | 显示名称 | 角色 | 来源 | 是否合并 |", "|---|---|---|---|---|",
        ]
        for sp in detail["speakers"]:
            merged = f"→ {sp['merged_into']}" if sp.get("merged_into") else "否"
            lines.append(f"| {sp['cluster_id']} | {sp['display_name']} | {sp['role']} | {sp['role_source']} | {merged} |")
        lines += ["", "## 转写分段", "",
                  "| # | 时间轴(ms) | WAV(ms) | 说话人(当前) | 角色 | 原始模型文本 | 系统建议文本 | 人工确认文本 | 质量标记 | 时间来源 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]

        def esc(x):
            return str(x or "").replace("|", "\\|").replace("\n", " ")

        for seg in detail["segments"]:
            flags = ", ".join(seg.get("quality_flags") or [])
            lines.append(
                f"| {seg['seg_index']} | {seg['start_ms']}–{seg['end_ms']} | {seg['wav_start_ms']}–{seg['wav_end_ms']} |"
                f" {esc(seg['speaker_label'])} | {seg['role']}({seg['role_source']}) | {esc(seg['raw_text'])} |"
                f" {esc(seg.get('suggested_text') or seg['raw_text'])} | {esc(seg.get('confirmed_text') or seg['text'])} |"
                f" {esc(flags)} | {seg['time_source']} |")
        lines += ["", "> 说明：原始模型文本（raw_text，即模型原文）永不覆盖；系统建议文本为未校准候选，只有人工接受后才通过既有修订记录进入人工确认文本（人工修订后的当前文本）；模型原文、模型原始分段与 original_speaker_cluster 始终保留，可在工作台撤销修订查看。", ""]
        return f"earwhisper_{sid}_{run_id}.md", "text/markdown; charset=utf-8", "\n".join(lines).encode("utf-8")
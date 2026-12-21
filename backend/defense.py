"""Defense Session 统一会话管理（Round 4 Phase 5 / 7）。

- SQLite（标准库 sqlite3，WAL 模式）保存结构化会话数据；
- 音频二进制存本地文件（由 backend/recorder.py 管理）；
- 会话状态（created/active/finalizing/completed/interrupted/failed）与
  离线任务状态（not_requested/queued/processing/completed/failed）分离，
  本轮离线处理一律保持 not_requested；
- 所有事件强制携带 audio_offset_ms（统一时间轴主依据）与 wall/monotonic 时间；
- 离线处理失败不得删除原始录音；删除会话需显式 delete_audio=True。
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path

_log = logging.getLogger("earwhisper")
if not _log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s earwhisper: %(message)s"))
    _log.addHandler(_h)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS defense_sessions (
    session_id     TEXT PRIMARY KEY,
    title          TEXT NOT NULL,
    created_at     REAL NOT NULL,
    started_at     REAL,
    ended_at       REAL,
    duration_ms    INTEGER DEFAULT 0,
    session_status TEXT NOT NULL DEFAULT 'created',
    recording_status TEXT NOT NULL DEFAULT 'disabled',
    offline_status TEXT NOT NULL DEFAULT 'not_requested',
    script_version TEXT NOT NULL DEFAULT '',
    script_hash    TEXT NOT NULL DEFAULT '',
    script_id      TEXT NOT NULL DEFAULT '',
    model_config   TEXT NOT NULL DEFAULT '{}',
    capability_snapshot TEXT NOT NULL DEFAULT '{}',
    audio_manifest TEXT NOT NULL DEFAULT '{}',
    error_info     TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS session_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    audio_offset_ms INTEGER NOT NULL,
    monotonic_ms  REAL,
    wall_ms       INTEGER,
    source        TEXT NOT NULL DEFAULT 'realtime',
    payload       TEXT NOT NULL DEFAULT '{}',
    schema_version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS phase_history (
    phase_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    phase         TEXT NOT NULL,
    audio_offset_ms INTEGER NOT NULL,
    wall_ms       INTEGER
);
CREATE TABLE IF NOT EXISTS transcript_segments (
    segment_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    start_ms      INTEGER,
    end_ms        INTEGER,
    raw_text      TEXT NOT NULL DEFAULT '',
    recognition_stage TEXT NOT NULL DEFAULT 'streaming',
    speaker_id    TEXT,
    speaker_status TEXT,
    correction_status TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_session ON session_events(session_id, event_id);
CREATE INDEX IF NOT EXISTS idx_phases_session ON phase_history(session_id);
CREATE INDEX IF NOT EXISTS idx_segments_session ON transcript_segments(session_id);

-- Round 5 离线转写：运行版本 / 任务 / 分段 / 说话人 / 人工修订（与实时表严格分离，向后兼容增量迁移）
CREATE TABLE IF NOT EXISTS offline_jobs (
    job_id        TEXT PRIMARY KEY,
    job_key       TEXT NOT NULL,
    session_id    TEXT NOT NULL,
    run_id        TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'queued',
    stage         TEXT NOT NULL DEFAULT 'queued',
    progress      REAL NOT NULL DEFAULT 0,
    attempt       INTEGER NOT NULL DEFAULT 1,
    cancelled     INTEGER NOT NULL DEFAULT 0,
    error_code    TEXT,
    error_message TEXT,
    worker_pid    INTEGER,
    created_at    REAL NOT NULL,
    started_at    REAL,
    finished_at   REAL,
    updated_at    REAL NOT NULL,
    audio_digest  TEXT NOT NULL DEFAULT '',
    model_revision TEXT NOT NULL DEFAULT '',
    config_json   TEXT NOT NULL DEFAULT '{}',
    result_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_offline_jobs_session ON offline_jobs(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_offline_jobs_key ON offline_jobs(job_key, created_at);
CREATE TABLE IF NOT EXISTS offline_runs (
    run_id         TEXT PRIMARY KEY,
    job_id         TEXT NOT NULL,
    session_id     TEXT NOT NULL,
    version_no     INTEGER NOT NULL DEFAULT 1,
    audio_digest   TEXT NOT NULL DEFAULT '',
    audio_path     TEXT NOT NULL DEFAULT '',
    model_revision TEXT NOT NULL DEFAULT '',
    config_json    TEXT NOT NULL DEFAULT '{}',
    config_digest  TEXT NOT NULL DEFAULT '',
    speaker_status TEXT NOT NULL DEFAULT 'not_requested',
    summary_json   TEXT NOT NULL DEFAULT '{}',
    created_at     REAL NOT NULL,
    completed_at   REAL
);
CREATE INDEX IF NOT EXISTS idx_offline_runs_session ON offline_runs(session_id, created_at);
CREATE TABLE IF NOT EXISTS offline_segments (
    segment_id      TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    seg_index       INTEGER NOT NULL DEFAULT 0,
    source_track    TEXT NOT NULL DEFAULT 'offline',
    start_sample    INTEGER NOT NULL,
    end_sample      INTEGER NOT NULL,
    wav_start_sample INTEGER NOT NULL,
    wav_end_sample  INTEGER NOT NULL,
    start_ms        INTEGER NOT NULL,
    end_ms          INTEGER NOT NULL,
    time_source     TEXT NOT NULL DEFAULT 'model_token_timestamp',
    asr_text        TEXT NOT NULL DEFAULT '',
    raw_text        TEXT NOT NULL DEFAULT '',
    speaker_cluster TEXT,
    role            TEXT NOT NULL DEFAULT 'unknown',
    role_source     TEXT NOT NULL DEFAULT 'none',
    quality_flags   TEXT NOT NULL DEFAULT '[]',
    model_revision  TEXT NOT NULL DEFAULT '',
    speaker_score   REAL
);
CREATE INDEX IF NOT EXISTS idx_offline_segments_run ON offline_segments(run_id, seg_index);
CREATE TABLE IF NOT EXISTS offline_segment_edits (
    edit_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    segment_id  TEXT NOT NULL,
    field       TEXT NOT NULL,
    old_value   TEXT,
    new_value   TEXT,
    reverted    INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_offline_seg_edits ON offline_segment_edits(run_id, segment_id, edit_id);
CREATE TABLE IF NOT EXISTS offline_speakers (
    run_id       TEXT NOT NULL,
    session_id   TEXT NOT NULL,
    cluster_id   TEXT NOT NULL,
    display_name TEXT,
    role         TEXT NOT NULL DEFAULT 'unknown',
    role_source  TEXT NOT NULL DEFAULT 'none',
    merged_into  TEXT,
    verified     INTEGER NOT NULL DEFAULT 0,
    similarity   REAL,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    PRIMARY KEY (run_id, cluster_id)
);
CREATE TABLE IF NOT EXISTS offline_speaker_edits (
    edit_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    cluster_id  TEXT NOT NULL,
    field       TEXT NOT NULL,
    old_value   TEXT,
    new_value   TEXT,
    reverted    INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_offline_speaker_edits ON offline_speaker_edits(run_id, cluster_id, edit_id);

-- Round 6 证据约束式转写纠错：项目术语库、来源块、候选建议与人工处理审计（与模型输出/人工修订分层）
CREATE TABLE IF NOT EXISTS term_sources (
    source_id      TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    source_type    TEXT NOT NULL,
    location       TEXT NOT NULL DEFAULT '',
    authorized     INTEGER NOT NULL DEFAULT 0,
    content_digest TEXT NOT NULL DEFAULT '',
    char_count     INTEGER NOT NULL DEFAULT 0,
    created_at     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_terms (
    term_id         TEXT PRIMARY KEY,
    term            TEXT NOT NULL,
    normalized_term TEXT NOT NULL,
    pinyin          TEXT NOT NULL DEFAULT '',
    pinyin_json     TEXT NOT NULL DEFAULT '[]',
    aliases         TEXT NOT NULL DEFAULT '[]',
    domain          TEXT NOT NULL DEFAULT '',
    source_id       TEXT NOT NULL,
    source_location TEXT NOT NULL DEFAULT '',
    source_type     TEXT NOT NULL,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    enabled         INTEGER NOT NULL DEFAULT 1,
    UNIQUE(source_id, normalized_term)
);
CREATE INDEX IF NOT EXISTS idx_project_terms_norm ON project_terms(normalized_term, enabled);
CREATE TABLE IF NOT EXISTS term_chunks (
    chunk_id   TEXT PRIMARY KEY,
    source_id  TEXT NOT NULL,
    term_id    TEXT NOT NULL DEFAULT '',
    text       TEXT NOT NULL,
    location   TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_term_chunks_source ON term_chunks(source_id);
CREATE TABLE IF NOT EXISTS correction_suggestions (
    suggestion_id  TEXT PRIMARY KEY,
    run_id         TEXT NOT NULL,
    session_id     TEXT NOT NULL,
    segment_id     TEXT NOT NULL,
    original_span  TEXT NOT NULL,
    proposed_span  TEXT NOT NULL,
    start_char     INTEGER NOT NULL,
    end_char       INTEGER NOT NULL,
    candidate_sources TEXT NOT NULL DEFAULT '[]',
    evidence_features TEXT NOT NULL DEFAULT '{}',
    confidence_score REAL NOT NULL DEFAULT 0,
    confidence_calibration_status TEXT NOT NULL DEFAULT 'uncalibrated_ranking_only',
    risk_flags     TEXT NOT NULL DEFAULT '[]',
    review_status  TEXT NOT NULL DEFAULT 'suggested',
    requires_manual_confirmation INTEGER NOT NULL DEFAULT 1,
    auto_apply_allowed INTEGER NOT NULL DEFAULT 0,
    term_id        TEXT,
    term           TEXT NOT NULL DEFAULT '',
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL,
    review_edit_id INTEGER,
    reviewed_at    REAL
);
CREATE INDEX IF NOT EXISTS idx_corr_sugg_run ON correction_suggestions(run_id, segment_id, start_char);
CREATE INDEX IF NOT EXISTS idx_corr_sugg_session ON correction_suggestions(session_id);
CREATE TABLE IF NOT EXISTS correction_actions (
    action_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    suggestion_id  TEXT NOT NULL,
    run_id         TEXT NOT NULL,
    session_id     TEXT NOT NULL,
    action         TEXT NOT NULL,
    detail         TEXT NOT NULL DEFAULT '{}',
    created_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_corr_actions_sugg ON correction_actions(suggestion_id, action_id);

-- Round 7 答辩复盘：复盘版本 / 结构化问答与意见项 / 人工修订审计（增量、向后兼容）
CREATE TABLE IF NOT EXISTS review_runs (
    review_run_id       TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    version_no          INTEGER NOT NULL DEFAULT 1,
    parent_review_run_id TEXT,
    input_digest        TEXT NOT NULL DEFAULT '',
    status              TEXT NOT NULL DEFAULT 'completed',
    config_json         TEXT NOT NULL DEFAULT '{}',
    summary_json        TEXT NOT NULL DEFAULT '{}',
    created_at          REAL NOT NULL,
    completed_at        REAL
);
CREATE INDEX IF NOT EXISTS idx_review_runs_run ON review_runs(run_id, version_no);
CREATE INDEX IF NOT EXISTS idx_review_runs_session ON review_runs(session_id);
CREATE TABLE IF NOT EXISTS review_items (
    item_id            TEXT PRIMARY KEY,
    review_run_id      TEXT NOT NULL,
    run_id             TEXT NOT NULL,
    session_id         TEXT NOT NULL,
    item_type          TEXT NOT NULL,
    question_id        TEXT,
    parent_item_id     TEXT,
    order_index        INTEGER NOT NULL DEFAULT 0,
    original_text      TEXT NOT NULL DEFAULT '',
    confirmed_text     TEXT NOT NULL DEFAULT '',
    quote_text         TEXT NOT NULL DEFAULT '',
    char_start         INTEGER NOT NULL DEFAULT 0,
    char_end           INTEGER NOT NULL DEFAULT 0,
    speaker_cluster    TEXT,
    speaker_label      TEXT NOT NULL DEFAULT '',
    role               TEXT NOT NULL DEFAULT 'unknown',
    role_source        TEXT NOT NULL DEFAULT 'none',
    role_verification_status TEXT NOT NULL DEFAULT 'unconfirmed',
    evidence_segment_ids TEXT NOT NULL DEFAULT '[]',
    answer_segment_ids TEXT NOT NULL DEFAULT '[]',
    source_audio_ranges TEXT NOT NULL DEFAULT '[]',
    extraction_method  TEXT NOT NULL DEFAULT '',
    extraction_basis   TEXT NOT NULL DEFAULT '',
    confidence_or_rank REAL NOT NULL DEFAULT 0,
    confidence_calibration_status TEXT NOT NULL DEFAULT 'uncalibrated_rank_only',
    review_status      TEXT NOT NULL DEFAULT 'pending_confirmation',
    is_teacher_quote   INTEGER NOT NULL DEFAULT 0,
    ai_generated       INTEGER NOT NULL DEFAULT 0,
    risk_flags         TEXT NOT NULL DEFAULT '[]',
    metadata_json      TEXT NOT NULL DEFAULT '{}',
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_items_run ON review_items(review_run_id);
CREATE INDEX IF NOT EXISTS idx_review_items_review ON review_items(review_run_id, order_index);
CREATE INDEX IF NOT EXISTS idx_review_items_session ON review_items(session_id);
CREATE TABLE IF NOT EXISTS review_actions (
    action_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    review_run_id  TEXT NOT NULL,
    item_id        TEXT NOT NULL,
    session_id     TEXT NOT NULL,
    action         TEXT NOT NULL,
    detail         TEXT NOT NULL DEFAULT '{}',
    reverted       INTEGER NOT NULL DEFAULT 0,
    created_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_actions_item ON review_actions(item_id, action_id);
"""


class DefenseSessionManager:
    def __init__(self, data_dir: Path):
        self.data_root = Path(data_dir)          # 录音器等音频数据的统一根目录
        self.db_path = self.data_root / "defense" / "sessions.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    # ------------------------------------------------------------------ 会话
    def create_session(self, session_id: str, title: str, script_id: str = "",
                       script_version: str = "", script_hash: str = "",
                       model_config: dict | None = None,
                       capability_snapshot: dict | None = None,
                       recording_enabled: bool = False) -> dict:
        with self._lock:
            self._conn.execute(
                "INSERT INTO defense_sessions (session_id, title, created_at, session_status, "
                " recording_status, script_id, script_version, script_hash, model_config, "
                " capability_snapshot) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (session_id, title, time.time(), "created",
                 "recording" if recording_enabled else "disabled",
                 script_id, script_version, script_hash,
                 json.dumps(model_config or {}, ensure_ascii=False),
                 json.dumps(capability_snapshot or {}, ensure_ascii=False)))
            self._conn.commit()
        return self.get_session(session_id)

    def update_session(self, session_id: str, **fields) -> dict:
        allowed = {"title", "started_at", "ended_at", "duration_ms", "session_status",
                   "recording_status", "offline_status", "audio_manifest", "error_info"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_session(session_id)
        cols = ", ".join(f"{k}=?" for k in updates)
        with self._lock:
            self._conn.execute(
                f"UPDATE defense_sessions SET {cols} WHERE session_id=?",
                (*updates.values(), session_id))
            self._conn.commit()
        return self.get_session(session_id)

    def update_model_config(self, session_id: str, patch: dict) -> dict | None:
        """合并会话 model_config（如汇报阶段锁定的主讲人声纹向量）。"""
        if not patch:
            return self.get_session(session_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT model_config FROM defense_sessions WHERE session_id=?", (session_id,)).fetchone()
            if row is None:
                return None
            try:
                cfg = json.loads(row["model_config"] or "{}")
            except Exception:
                cfg = {}
            if not isinstance(cfg, dict):
                cfg = {}
            cfg.update(patch)
            self._conn.execute(
                "UPDATE defense_sessions SET model_config=? WHERE session_id=?",
                (json.dumps(cfg, ensure_ascii=False), session_id))
            self._conn.commit()
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM defense_sessions WHERE session_id=?", (session_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_sessions(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM defense_sessions ORDER BY created_at DESC").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def delete_session(self, session_id: str, delete_audio: bool = False) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM defense_sessions WHERE session_id=?", (session_id,))
            self._conn.execute("DELETE FROM session_events WHERE session_id=?", (session_id,))
            self._conn.execute("DELETE FROM phase_history WHERE session_id=?", (session_id,))
            self._conn.execute("DELETE FROM transcript_segments WHERE session_id=?", (session_id,))
            for table in ("offline_jobs", "offline_runs", "offline_segments",
                          "offline_segment_edits", "offline_speakers", "offline_speaker_edits",
                          "correction_suggestions", "correction_actions",
                          "review_actions", "review_items", "review_runs"):
                self._conn.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
            self._conn.commit()
            deleted = cur.rowcount > 0
        if deleted and delete_audio:
            import shutil
            audio_dir = self.db_path.parent / session_id
            if audio_dir.exists():
                shutil.rmtree(audio_dir, ignore_errors=True)
        return deleted

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        return {k: row[k] for k in row.keys()}

    # ------------------------------------------------------------------ 事件与时间轴
    def record_event(self, session_id: str, event_type: str, audio_offset_ms: int,
                     payload: dict | None = None, monotonic_ms: float | None = None,
                     source: str = "realtime") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO session_events (session_id, event_type, audio_offset_ms, "
                " monotonic_ms, wall_ms, source, payload, schema_version) VALUES (?,?,?,?,?,?,?,?)",
                (session_id, event_type, int(audio_offset_ms), monotonic_ms,
                 self._now_ms(), source, json.dumps(payload or {}, ensure_ascii=False),
                 SCHEMA_VERSION))
            self._conn.commit()
            return int(cur.lastrowid)

    def record_phase(self, session_id: str, phase: str, audio_offset_ms: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO phase_history (session_id, phase, audio_offset_ms, wall_ms) "
                "VALUES (?,?,?,?)", (session_id, phase, int(audio_offset_ms), self._now_ms()))
            self._conn.commit()
            return int(cur.lastrowid)

    def record_transcript_segment(self, session_id: str, start_ms: int | None,
                                  end_ms: int | None, raw_text: str,
                                  recognition_stage: str = "streaming") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO transcript_segments (session_id, start_ms, end_ms, raw_text, "
                " recognition_stage, speaker_id, speaker_status, correction_status) "
                "VALUES (?,?,?,?,?,NULL,NULL,NULL)",
                (session_id, start_ms, end_ms, raw_text, recognition_stage))
            self._conn.commit()
            return int(cur.lastrowid)

    # ------------------------------------------------------------------ 查询
    def list_events(self, session_id: str, limit: int = 10000) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM session_events WHERE session_id=? ORDER BY event_id LIMIT ?",
                (session_id, limit)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_phases(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM phase_history WHERE session_id=? ORDER BY phase_id",
                (session_id,)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_segments(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM transcript_segments WHERE session_id=? ORDER BY segment_id",
                (session_id,)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_manager: DefenseSessionManager | None = None
_manager_lock = threading.Lock()


def get_defense_manager(data_dir: Path | None = None) -> DefenseSessionManager:
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                from .config import settings
                _manager = DefenseSessionManager(data_dir or settings.data_dir)
    return _manager


def new_session_id() -> str:
    return "ds_" + uuid.uuid4().hex[:16]

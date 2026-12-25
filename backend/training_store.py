"""脱稿自测与训练数据底座：独立 SQLite ``training.db``。

设计约束：
1. 绝不修改老答辩库的表结构或数据；如需引用人工确认过的纠错建议，仅以只读（``mode=ro``）方式读取。
2. 所有写方法内部带 ``threading.RLock`` 短事务与 WAL，调用方再包 try/except，保证数据库异常绝不影响实时耳语。
3. 场次、卡壳明细、熟练度、问答资产、benchmark 记录、策略统计、个人术语纠错分别落表，支持纵向复盘与自学习。
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS training_sessions (
    id TEXT PRIMARY KEY,
    script_id TEXT NOT NULL DEFAULT '',
    script_title TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'self_test',
    llm_mode TEXT NOT NULL DEFAULT 'script',
    started_at REAL NOT NULL,
    ended_at REAL,
    duration_s REAL NOT NULL DEFAULT 0,
    cue_count INTEGER NOT NULL DEFAULT 0,
    reached_cue INTEGER NOT NULL DEFAULT 0,
    progress_ratio REAL NOT NULL DEFAULT 0,
    whisper_count INTEGER NOT NULL DEFAULT 0,
    stall_count INTEGER NOT NULL DEFAULT 0,
    self_recoveries INTEGER NOT NULL DEFAULT 0,
    hint_resumed INTEGER NOT NULL DEFAULT 0,
    resume_count INTEGER NOT NULL DEFAULT 0,
    slot_total INTEGER NOT NULL DEFAULT 0,
    slot_hit INTEGER NOT NULL DEFAULT 0,
    barge_in_count INTEGER NOT NULL DEFAULT 0,
    qa_count INTEGER NOT NULL DEFAULT 0,
    stall_seconds_total REAL NOT NULL DEFAULT 0,
    mean_resume_s REAL NOT NULL DEFAULT 0,
    avg_ladder_level REAL NOT NULL DEFAULT 0,
    score REAL NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_train_sessions_script ON training_sessions(script_id, started_at);

CREATE TABLE IF NOT EXISTS stall_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    cue_index INTEGER NOT NULL DEFAULT 0,
    anchor_pos INTEGER NOT NULL DEFAULT 0,
    started_offset_s REAL NOT NULL DEFAULT 0,
    trigger_reason TEXT NOT NULL DEFAULT 'silence',
    filler_ratio REAL NOT NULL DEFAULT 0,
    repetition_ratio REAL NOT NULL DEFAULT 0,
    no_progress_s REAL NOT NULL DEFAULT 0,
    hint_sent INTEGER NOT NULL DEFAULT 0,
    whisper_id TEXT,
    hint_text TEXT NOT NULL DEFAULT '',
    hint_provider TEXT NOT NULL DEFAULT '',
    hint_strategy TEXT NOT NULL DEFAULT '',
    hint_kind TEXT NOT NULL DEFAULT '',
    ladder_level INTEGER NOT NULL DEFAULT 0,
    resumed INTEGER NOT NULL DEFAULT 0,
    resumed_after_ms INTEGER,
    stall_duration_ms INTEGER NOT NULL DEFAULT 0,
    barged_in INTEGER NOT NULL DEFAULT 0,
    self_recovered INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stall_session ON stall_events(session_id, id);
CREATE INDEX IF NOT EXISTS idx_stall_cue ON stall_events(script_id_placeholder, cue_index);
"""

# 上面的占位索引在真正建表 SQL 里替换成 (session_id, cue_index)
SCHEMA_SQL = SCHEMA_SQL.replace("idx_stall_cue ON stall_events(script_id_placeholder, cue_index)",
                                "idx_stall_cue ON stall_events(session_id, cue_index)") + """
CREATE TABLE IF NOT EXISTS mastery_items (
    user_id TEXT NOT NULL DEFAULT '',
    script_id TEXT NOT NULL,
    item_type TEXT NOT NULL DEFAULT 'cue',
    item_key TEXT NOT NULL,
    cue_index INTEGER NOT NULL DEFAULT 0,
    text_preview TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    stalls INTEGER NOT NULL DEFAULT 0,
    hints INTEGER NOT NULL DEFAULT 0,
    slot_hits INTEGER NOT NULL DEFAULT 0,
    slot_total INTEGER NOT NULL DEFAULT 0,
    mastery_score REAL NOT NULL DEFAULT 50,
    ease_level INTEGER NOT NULL DEFAULT 2,
    streak_ok INTEGER NOT NULL DEFAULT 0,
    next_review_at REAL NOT NULL DEFAULT 0,
    last_seen_at REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, script_id, item_type, item_key)
);

CREATE TABLE IF NOT EXISTS qa_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT '',
    script_id TEXT NOT NULL DEFAULT '',
    cue_index INTEGER NOT NULL DEFAULT 0,
    question_text TEXT NOT NULL,
    speaker TEXT NOT NULL DEFAULT 'other',
    duration_s REAL NOT NULL DEFAULT 0,
    transcript_source TEXT NOT NULL DEFAULT 'offline_refine',
    linked_keywords TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    review_count INTEGER NOT NULL DEFAULT 0,
    reference_answer TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_qa_script ON qa_items(script_id, created_at);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    benchmark TEXT NOT NULL,
    run_at REAL NOT NULL,
    kind TEXT NOT NULL DEFAULT 'virtual_sim',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    config_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_bench_name ON benchmark_runs(benchmark, id);

CREATE TABLE IF NOT EXISTS hint_policy_stats (
    context_key TEXT NOT NULL DEFAULT 'global',
    strategy TEXT NOT NULL,
    trials INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    recent_scores TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL,
    PRIMARY KEY (context_key, strategy)
);

CREATE TABLE IF NOT EXISTS term_feedback (
    wrong TEXT NOT NULL,
    right TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL,
    PRIMARY KEY (wrong, right)
);
"""


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


class TrainingStore:
    """独立训练数据库（线程安全；写失败抛异常由调用方吞掉以保护主链路）。"""

    def __init__(self, db_path: Optional[os.PathLike | str] = None):
        self.db_path = Path(db_path) if db_path is not None else (Path(settings.data_dir) / "training.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(SCHEMA_SQL)
            self._ensure_user_id_column()
            self._conn.commit()

    def _ensure_user_id_column(self) -> None:
        """幂等 schema 迁移：training_sessions / qa_items 增加归属与错题状态列，mastery_items 升级为按账号隔离主键。"""
        try:
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(training_sessions)").fetchall()}
            if "user_id" not in cols:
                self._conn.execute("ALTER TABLE training_sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
                self._conn.commit()
        except Exception:
            pass
        # qa_items 补错题本列
        try:
            qcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(qa_items)").fetchall()}
            for name, ddl in (
                ("user_id", "ALTER TABLE qa_items ADD COLUMN user_id TEXT NOT NULL DEFAULT ''"),
                ("status", "ALTER TABLE qa_items ADD COLUMN status TEXT NOT NULL DEFAULT 'pending'"),
                ("review_count", "ALTER TABLE qa_items ADD COLUMN review_count INTEGER NOT NULL DEFAULT 0"),
                ("reference_answer", "ALTER TABLE qa_items ADD COLUMN reference_answer TEXT NOT NULL DEFAULT ''"),
            ):
                if name not in qcols:
                    self._conn.execute(ddl)
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_qa_user_status ON qa_items(user_id, status)")
            self._conn.commit()
        except Exception:
            pass
        # mastery_items 升级为含 user_id 的四元组主键（旧表不含 user_id 时表内重建迁移，保留旧行）
        try:
            mcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(mastery_items)").fetchall()}
            if mcols and "user_id" not in mcols:
                self._conn.execute("ALTER TABLE mastery_items RENAME TO mastery_items_legacy")
                self._conn.execute("DROP INDEX IF EXISTS idx_mastery_script")
                self._conn.executescript(
                    """
CREATE TABLE IF NOT EXISTS mastery_items (
    user_id TEXT NOT NULL DEFAULT '',
    script_id TEXT NOT NULL,
    item_type TEXT NOT NULL DEFAULT 'cue',
    item_key TEXT NOT NULL,
    cue_index INTEGER NOT NULL DEFAULT 0,
    text_preview TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    stalls INTEGER NOT NULL DEFAULT 0,
    hints INTEGER NOT NULL DEFAULT 0,
    slot_hits INTEGER NOT NULL DEFAULT 0,
    slot_total INTEGER NOT NULL DEFAULT 0,
    mastery_score REAL NOT NULL DEFAULT 50,
    ease_level INTEGER NOT NULL DEFAULT 2,
    streak_ok INTEGER NOT NULL DEFAULT 0,
    next_review_at REAL NOT NULL DEFAULT 0,
    last_seen_at REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, script_id, item_type, item_key)
);
"""
                )
                self._conn.execute(
                    "INSERT INTO mastery_items "
                    "(user_id, script_id, item_type, item_key, cue_index, text_preview, attempts, stalls, hints, "
                    "slot_hits, slot_total, mastery_score, ease_level, streak_ok, next_review_at, last_seen_at) "
                    "SELECT '', script_id, item_type, item_key, cue_index, text_preview, attempts, stalls, hints, "
                    "slot_hits, slot_total, mastery_score, ease_level, 0, next_review_at, last_seen_at FROM mastery_items_legacy"
                )
                self._conn.execute("DROP TABLE mastery_items_legacy")
                self._conn.commit()
            mcols2 = {r["name"] for r in self._conn.execute("PRAGMA table_info(mastery_items)").fetchall()}
            if mcols2 and "streak_ok" not in mcols2:
                self._conn.execute("ALTER TABLE mastery_items ADD COLUMN streak_ok INTEGER NOT NULL DEFAULT 0")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_mastery_script ON mastery_items(user_id, script_id, mastery_score)")
            self._conn.commit()
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ 写入接口
    def start_session(self, session_id: str, script_id: str, script_title: str,
                      mode: str, llm_mode: str, started_at: float,
                      cue_count: int = 0, slot_total: int = 0, user_id: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO training_sessions "
                "(id, script_id, script_title, mode, llm_mode, started_at, cue_count, slot_total, user_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(session_id), str(script_id or ""), str(script_title or ""), str(mode or "self_test"),
                 str(llm_mode or "script"), float(started_at), int(cue_count), int(slot_total), str(user_id or "")),
            )
            self._conn.commit()

    def record_stall(self, session_id: str, cue_index: int, anchor_pos: int,
                     started_offset_s: float, trigger_reason: str = "silence",
                     filler_ratio: float = 0.0, repetition_ratio: float = 0.0,
                     no_progress_s: float = 0.0) -> Optional[int]:
        """卡壳首次确认时建立一条 stall 明细（尚未发耳语时 hint_sent=0）。"""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO stall_events (session_id, cue_index, anchor_pos, started_offset_s, "
                "trigger_reason, filler_ratio, repetition_ratio, no_progress_s, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(session_id), int(cue_index), int(anchor_pos), float(started_offset_s),
                 str(trigger_reason or "silence"), float(filler_ratio), float(repetition_ratio),
                 float(no_progress_s), now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def attach_whisper(self, stall_id: Optional[int], whisper_id: str, cue_index: int,
                       text: str, provider: str, strategy: str, kind: str = "",
                       ladder_level: int = 0, session_id: str = "") -> Optional[int]:
        """耳语发出后回填到已有 stall（若没有 open stall 则新建一条）。"""
        with self._lock:
            target_id = stall_id
            if target_id is None and session_id:
                row = self._conn.execute(
                    "SELECT id FROM stall_events WHERE session_id=? AND whisper_id IS NULL "
                    "ORDER BY id DESC LIMIT 1", (str(session_id),)
                ).fetchone()
                if row is not None:
                    target_id = int(row["id"])
            if target_id is not None:
                self._conn.execute(
                    "UPDATE stall_events SET hint_sent=1, whisper_id=?, hint_text=?, hint_provider=?, "
                    "hint_strategy=?, hint_kind=?, ladder_level=?, cue_index=? WHERE id=?",
                    (str(whisper_id), str(text or "")[:300], str(provider or ""), str(strategy or ""),
                     str(kind or ""), int(ladder_level or 0), int(cue_index), int(target_id)),
                )
            elif session_id:
                cur = self._conn.execute(
                    "INSERT INTO stall_events (session_id, cue_index, hint_sent, whisper_id, hint_text, "
                    "hint_provider, hint_strategy, hint_kind, ladder_level, created_at) "
                    "VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?)",
                    (str(session_id), int(cue_index), str(whisper_id), str(text or "")[:300],
                     str(provider or ""), str(strategy or ""), str(kind or ""), int(ladder_level or 0), time.time()),
                )
                target_id = int(cur.lastrowid)
            self._conn.commit()
            return target_id

    def close_stall(self, stall_id: int, resumed: bool, resumed_after_ms: Optional[int] = None,
                    stall_duration_ms: int = 0, self_recovered: bool = False) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE stall_events SET resumed=?, resumed_after_ms=?, stall_duration_ms=?, self_recovered=? "
                "WHERE id=?",
                (1 if resumed else 0, int(resumed_after_ms) if resumed_after_ms is not None else None,
                 int(max(0, stall_duration_ms)), 1 if self_recovered else 0, int(stall_id)),
            )
            self._conn.commit()

    def mark_barge_in(self, whisper_id: str) -> None:
        if not whisper_id:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE stall_events SET barged_in=1 WHERE whisper_id=?", (str(whisper_id),)
            )
            self._conn.commit()

    def record_strategy_outcome(self, context_key: str, strategy: str, success: bool,
                                window: int = 40) -> None:
        if not strategy:
            return
        key = context_key or "global"
        with self._lock:
            row = self._conn.execute(
                "SELECT trials, successes, recent_scores FROM hint_policy_stats "
                "WHERE context_key=? AND strategy=?", (key, str(strategy))
            ).fetchone()
            trials = int(row["trials"]) + 1 if row else 1
            succ = int(row["successes"]) + (1 if success else 0) if row else (1 if success else 0)
            scores: list = []
            if row:
                try:
                    scores = list(json.loads(row["recent_scores"] or "[]"))
                except Exception:
                    scores = []
            scores.append(1 if success else 0)
            scores = scores[-max(10, int(window)):]
            self._conn.execute(
                "INSERT OR REPLACE INTO hint_policy_stats "
                "(context_key, strategy, trials, successes, recent_scores, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (key, str(strategy), trials, succ, json.dumps(scores), time.time()),
            )
            self._conn.commit()

    def update_mastery_for_session(self, script_id: str, cue_previews: dict[int, str],
                                   cue_slot_hits: dict[int, int], cue_slot_totals: dict[int, int],
                                   cue_stalls: dict[int, int], cue_hints: dict[int, int],
                                   cue_resumed_no_hint: dict[int, int], user_id: str = "") -> None:
        """按场次表现更新句级熟练度与动态遗忘复习间隔（按账号隔离；无提示流畅通过逐级拉长间隔 1/3/7/14 天，薄弱句立即进入记忆债）。"""
        now = time.time()
        script_id = str(script_id or "")
        uid = str(user_id or "")
        if not script_id:
            return
        with self._lock:
            indices = sorted(set(list(cue_previews.keys()) + list(cue_stalls.keys()) + list(cue_slot_totals.keys())))
            for idx in indices:
                key = str(int(idx))
                st = int(cue_stalls.get(idx, 0))
                hh = int(cue_hints.get(idx, 0))
                sh = int(cue_slot_hits.get(idx, 0))
                stt = max(0, int(cue_slot_totals.get(idx, 0)))
                row = self._conn.execute(
                    "SELECT * FROM mastery_items WHERE user_id=? AND script_id=? AND item_type='cue' AND item_key=?",
                    (uid, script_id, key),
                ).fetchone()
                if row is None:
                    attempts = 1
                    prev_stalls = prev_hints = 0
                    prev_sh = prev_st = 0
                    prev_score = 50.0
                    prev_streak = 0
                else:
                    attempts = int(row["attempts"]) + 1
                    prev_stalls = int(row["stalls"])
                    prev_hints = int(row["hints"])
                    prev_sh = int(row["slot_hits"])
                    prev_st = int(row["slot_total"])
                    prev_score = float(row["mastery_score"])
                    prev_streak = int(row["streak_ok"] or 0) if "streak_ok" in row.keys() else 0
                cover = (sh / stt) if stt > 0 else (0.85 if st == 0 else 0.4)
                session_perf = 100.0 * (0.45 * cover + 0.35 * max(0.0, 1.0 - st * 0.28) + 0.20 * max(0.0, 1.0 - hh * 0.22))
                mastery = max(0.0, min(100.0, 0.35 * session_perf + 0.65 * prev_score if attempts > 1 else session_perf))
                ease = 5 if mastery >= 88 else 4 if mastery >= 75 else 3 if mastery >= 60 else 2 if mastery >= 40 else 1
                passed_clean = (st == 0 and hh == 0)
                if passed_clean:
                    prev_streak += 1
                    interval_days = 14 if prev_streak >= 4 else (7 if prev_streak == 3 else (3 if prev_streak == 2 else 1))
                    next_review = now + interval_days * 86400
                else:
                    prev_streak = 0
                    next_review = now
                self._conn.execute(
                    "INSERT OR REPLACE INTO mastery_items "
                    "(user_id, script_id, item_type, item_key, cue_index, text_preview, attempts, stalls, hints, "
                    "slot_hits, slot_total, mastery_score, ease_level, streak_ok, next_review_at, last_seen_at) "
                    "VALUES (?, ?, 'cue', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (uid, script_id, key, int(idx), str(cue_previews.get(idx, ""))[:80], attempts,
                     prev_stalls + st, prev_hints + hh, prev_sh + sh, prev_st + stt,
                     round(mastery, 1), ease, prev_streak, next_review, now),
                )
            self._conn.commit()

    def add_qa_item(self, session_id: str, script_id: str, cue_index: int,
                    question_text: str, speaker: str = "other", duration_s: float = 0.0,
                    source: str = "offline_refine", linked_keywords: Optional[Iterable[str]] = None) -> Optional[int]:
        text = (question_text or "").strip()
        if not text:
            return None
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO qa_items (session_id, script_id, cue_index, question_text, speaker, "
                "duration_s, transcript_source, linked_keywords, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(session_id or ""), str(script_id or ""), int(cue_index), text[:600], str(speaker or "other"),
                 float(duration_s), str(source or "offline_refine"),
                 json.dumps(list(linked_keywords or []), ensure_ascii=False), time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finalize_session(self, session: dict[str, Any]) -> None:
        with self._lock:
            sid = str(session["id"])
            row = self._conn.execute("SELECT score, summary_json FROM training_sessions WHERE id=?", (sid,)).fetchone()
            prev_summary: dict[str, Any] = {}
            if row is not None:
                try:
                    prev_summary = json.loads(row["summary_json"] or "{}") or {}
                except Exception:
                    prev_summary = {}
            # 若整篇背诵大模型评分已先回写并锁定总分，finalize 不覆盖正式总分
            score_val = float(session.get("score") or 0)
            summary_out = dict(session.get("summary") or {})
            if prev_summary.get("recite_final_score") is not None:
                score_val = float(prev_summary["recite_final_score"])
                summary_out = {**prev_summary, **summary_out,
                               "recite_final_score": prev_summary["recite_final_score"],
                               "recite_grade": prev_summary.get("recite_grade", summary_out.get("recite_grade", "")),
                               "score_kind": "recite_overall"}
            for k in ("recite_grade", "recite_provider", "dimensions"):
                if k not in summary_out and k in prev_summary:
                    summary_out[k] = prev_summary[k]
            st_val = session.get("started_at")
            st_val = float(st_val) if st_val else None
            cur = self._conn.execute(
                "UPDATE training_sessions SET started_at=COALESCE(?, started_at), ended_at=?, duration_s=?, reached_cue=?, progress_ratio=?, "
                "whisper_count=?, stall_count=?, self_recoveries=?, hint_resumed=?, resume_count=?, "
                "slot_total=?, slot_hit=?, barge_in_count=?, qa_count=?, stall_seconds_total=?, "
                "mean_resume_s=?, avg_ladder_level=?, score=?, summary_json=? WHERE id=?",
                (st_val, float(session.get("ended_at") or time.time()), float(session.get("duration_s") or 0),
                 int(session.get("reached_cue") or 0), float(session.get("progress_ratio") or 0),
                 int(session.get("whisper_count") or 0), int(session.get("stall_count") or 0),
                 int(session.get("self_recoveries") or 0), int(session.get("hint_resumed") or 0),
                 int(session.get("resume_count") or 0), int(session.get("slot_total") or 0),
                 int(session.get("slot_hit") or 0), int(session.get("barge_in_count") or 0),
                 int(session.get("qa_count") or 0), float(session.get("stall_seconds_total") or 0),
                 float(session.get("mean_resume_s") or 0), float(session.get("avg_ladder_level") or 0),
                 score_val, json.dumps(summary_out, ensure_ascii=False), sid),
            )
            if cur.rowcount == 0:
                # 兜底：若 start_session 未成功落行，finalize 也保证补建行，绝不丢场次
                self._conn.execute(
                    "INSERT OR IGNORE INTO training_sessions (id, script_id, script_title, mode, llm_mode, started_at, cue_count, slot_total) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (sid, str(session.get("script_id") or ""), str(session.get("script_title") or ""),
                     str(session.get("mode") or "speech"), str(session.get("llm_mode") or ""),
                     st_val or float(session.get("ended_at") or time.time()),
                     int(session.get("cue_count") or 0), int(session.get("slot_total") or 0)),
                )
            self._conn.commit()

    def attach_recite_score(self, session_id: str, report: dict[str, Any], user_id: str = "") -> None:
        """把背诵整篇综合评分写回对应场次（场次行不存在时按评分报告补建）。"""
        sid = str(session_id or (report or {}).get("session_id") or "")
        if not sid or not isinstance(report, dict):
            return
        with self._lock:
            row = self._conn.execute("SELECT summary_json FROM training_sessions WHERE id=?", (sid,)).fetchone()
            summary: dict[str, Any] = {}
            if row is not None:
                try:
                    summary = json.loads(row["summary_json"] or "{}") or {}
                except Exception:
                    summary = {}
            score_val = float(report.get("score") or 0.0)
            summary.update({
                "recite_final_score": score_val,
                "recite_grade": report.get("grade") or "",
                "recite_provider": report.get("provider") or "",
                "dimensions": report.get("dimensions") or {},
                "score_kind": "recite_overall",
                "fallback": bool(report.get("fallback")),
            })
            if row is None:
                created_ms = float(report.get("created_at") or 0.0)
                ended_wall = created_ms / 1000.0 if created_ms > 1e11 else time.time()
                dur = max(1.0, float(report.get("duration_seconds") or 1.0))
                obj = report.get("objective") or {}
                st_wall = ended_wall - dur
                self._conn.execute(
                    "INSERT OR REPLACE INTO training_sessions "
                    "(id, script_id, script_title, mode, llm_mode, started_at, ended_at, duration_s, "
                    "reached_cue, progress_ratio, whisper_count, stall_count, slot_total, slot_hit, score, summary_json, user_id) "
                    "VALUES (?, ?, ?, 'recite', 'auto', ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?)",
                    (sid, str(report.get("script_id") or ""), str(report.get("script_title") or "背诵稿"),
                     st_wall, ended_wall, dur, max(0, int(obj.get("attempted_count") or 1) - 1),
                     round(float(obj.get("completion_ratio") or 0.0), 4),
                     int(obj.get("total_whispers") or 0), int(obj.get("total_whispers") or 0), score_val,
                     json.dumps(summary, ensure_ascii=False), str(user_id or report.get("user_id") or "")),
                )
            else:
                self._conn.execute(
                    "UPDATE training_sessions SET score=?, summary_json=?, "
                    "user_id=CASE WHEN COALESCE(user_id,'')='' AND ?<>'' THEN ? ELSE user_id END WHERE id=?",
                    (score_val, json.dumps(summary, ensure_ascii=False),
                     str(user_id or report.get("user_id") or ""), str(user_id or report.get("user_id") or ""), sid),
                )
            self._conn.commit()

    def sync_recite_scores_from_file(self, path: Any = None) -> int:
        """把本地评分 JSON 中尚未进入复盘场次表的背诵场次自动补录（只补缺失，不覆盖）。返回补录条数。"""
        p = Path(path) if path is not None else (Path(self.db_path).parent / "recite_scores.json")
        if not p.exists():
            return 0
        try:
            items = json.loads(p.read_text(encoding="utf-8") or "[]")
        except Exception:
            return 0
        if not isinstance(items, list):
            return 0
        added = 0
        for rep in items[-80:]:
            if not isinstance(rep, dict) or rep.get("status") != "done" or rep.get("score") is None:
                continue
            sid = str(rep.get("session_id") or "")
            if not sid:
                continue
            with self._lock:
                row = self._conn.execute("SELECT id FROM training_sessions WHERE id=?", (sid,)).fetchone()
            if row is None:
                self.attach_recite_score(sid, rep)
                added += 1
        return added

    def list_defense_records(self, limit: int = 40) -> list[dict[str, Any]]:
        """只读老答辩库：把整场答辩记录并入「答辩」标签下查看（绝不写老答辩库）。"""
        db_path = Path(self.db_path).parent / "defense" / "sessions.db"
        if not db_path.exists():
            return []
        try:
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1.0)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    "SELECT session_id, title, created_at, started_at, ended_at, duration_ms, "
                    "session_status, offline_status, script_id FROM defense_sessions "
                    "WHERE started_at IS NOT NULL AND duration_ms > 1000 "
                    "ORDER BY started_at DESC LIMIT ?",
                    (max(1, min(100, int(limit))),),
                ).fetchall()
            finally:
                conn.close()
        except Exception:
            return []
        out: list[dict[str, Any]] = []
        for r in rows:
            st = float(r["started_at"] or r["created_at"] or 0.0)
            if st < 1_000_000_000:
                continue
            dur = round(float(r["duration_ms"] or 0.0) / 1000.0, 2)
            et = float(r["ended_at"]) if r["ended_at"] is not None else st + dur
            out.append({
                "id": str(r["session_id"]), "script_id": str(r["script_id"] or ""),
                "script_title": str(r["title"] or "答辩记录"), "mode": "defense", "llm_mode": "",
                "started_at": st, "ended_at": et, "duration_s": dur, "cue_count": 0, "reached_cue": 0,
                "progress_ratio": 0.0, "whisper_count": 0, "stall_count": 0, "self_recoveries": 0,
                "hint_resumed": 0, "resume_count": 0, "slot_total": 0, "slot_hit": 0,
                "barge_in_count": 0, "qa_count": 0, "stall_seconds_total": 0.0, "mean_resume_s": 0.0,
                "avg_ladder_level": 0.0, "score": 0.0,
                "summary": {
                    "source": "defense_record", "score_kind": "none",
                    "offline_status": r["offline_status"] or "", "session_status": r["session_status"] or "",
                },
            })
        return out

    def record_benchmark(self, benchmark: str, kind: str, metrics: dict[str, Any],
                         config: Optional[dict[str, Any]] = None, notes: str = "") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO benchmark_runs (benchmark, run_at, kind, metrics_json, config_json, notes) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (str(benchmark), time.time(), str(kind), json.dumps(metrics or {}, ensure_ascii=False),
                 json.dumps(config or {}, ensure_ascii=False), str(notes or "")),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def add_term_feedback(self, wrong: str, right: str) -> None:
        wrong = (wrong or "").strip()
        right = (right or "").strip()
        if not wrong or not right or wrong == right or len(wrong) < 2:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO term_feedback (wrong, right, count, updated_at) VALUES (?, ?, 1, ?) "
                "ON CONFLICT(wrong, right) DO UPDATE SET count=count+1, updated_at=excluded.updated_at",
                (wrong, right, time.time()),
            )
            self._conn.commit()

    # ------------------------------------------------------------------ 查询接口
    def policy_table(self, context_key: Optional[str] = None) -> dict[str, dict[str, Any]]:
        with self._lock:
            if context_key:
                rows = self._conn.execute(
                    "SELECT * FROM hint_policy_stats WHERE context_key=?", (str(context_key),)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM hint_policy_stats").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            try:
                recent = json.loads(r["recent_scores"] or "[]")
            except Exception:
                recent = []
            out[str(r["strategy"])] = {
                "trials": int(r["trials"]),
                "successes": int(r["successes"]),
                "recent": recent,
            }
        return out

    def term_corrections(self, min_count: int = 1) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT wrong, right, SUM(count) AS c FROM term_feedback GROUP BY wrong, right "
                "HAVING c >= ? ORDER BY c DESC", (int(min_count),)
            ).fetchall()
        return [(str(r["wrong"]), str(r["right"])) for r in rows]

    def list_sessions(self, limit: int = 30, script_id: Optional[str] = None,
                      mode: Optional[str] = None, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM training_sessions WHERE 1=1"
        params: list[Any] = []
        if script_id:
            sql += " AND script_id=?"
            params.append(str(script_id))
        if mode:
            sql += " AND mode=?"
            params.append(str(mode))
        if user_id is not None:
            sql += " AND COALESCE(user_id, '')=?"
            params.append(str(user_id))
        sql += " ORDER BY started_at DESC LIMIT ?"
        params.append(max(1, min(200, int(limit))))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._session_row_to_dict(r) for r in rows]

    def get_session_detail(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            srow = self._conn.execute("SELECT * FROM training_sessions WHERE id=?", (str(session_id),)).fetchone()
            stalls = self._conn.execute(
                "SELECT * FROM stall_events WHERE session_id=? ORDER BY id ASC", (str(session_id),)
            ).fetchall()
            qas = self._conn.execute(
                "SELECT * FROM qa_items WHERE session_id=? ORDER BY id ASC", (str(session_id),)
            ).fetchall()
        return {
            "session": self._session_row_to_dict(srow) if srow else None,
            "stalls": [self._stall_row_to_dict(r) for r in stalls],
            "qa_items": [dict(r) for r in qas],
        }

    def progress_overview(self, script_id: Optional[str] = None, limit: int = 20,
                          user_id: Optional[str] = None) -> dict[str, Any]:
        """纵向进步复盘聚合：三场景场次趋势（演讲/答辩/背诵）、薄弱句、策略效果、问答与 benchmark。"""
        limit_eff = max(20, min(200, int(limit or 60)))
        # 先把本地已有的整篇背诵评分自动补录到复盘场次表（补齐历史漏记）
        try:
            self.sync_recite_scores_from_file()
        except Exception:
            pass
        sessions = self.list_sessions(limit=limit_eff, script_id=script_id, user_id=user_id)
        # 合并老答辩库中的整场答辩记录（未指定用户时合并公共记录；登录态按账号隔离不混入匿名答辩库）
        # 匿名（user_id 为 None 或 ""）兼容查看本机老公共答辩库记录；登录账号严格按自身场次隔离
        defense_extra = self.list_defense_records(limit=min(60, limit_eff)) if user_id in (None, "") else []
        if script_id:
            defense_extra = [d for d in defense_extra if d.get("script_id") == str(script_id)]
        seen_ids = {str(s["id"]) for s in sessions}
        merged = list(sessions) + [d for d in defense_extra if str(d["id"]) not in seen_ids]
        # 剔除旧版本遗留的未结算僵尸空行（start 时建行但从未正常收尾，ended_at 为空且时长为 0）
        merged = [m for m in merged if not (m.get("ended_at") is None and float(m.get("duration_s") or 0) < 1.0)]
        # 按时间正序方便画趋势折线
        chronological = sorted(merged, key=lambda s: float(s.get("started_at") or 0.0))
        with self._lock:
            msql = "SELECT * FROM mastery_items WHERE item_type='cue'"
            mparams: list[Any] = []
            if script_id:
                msql += " AND script_id=?"
                mparams.append(str(script_id))
            if user_id is not None:
                msql += " AND COALESCE(user_id,'')=?"
                mparams.append(str(user_id))
            msql += " ORDER BY mastery_score ASC, stalls DESC LIMIT 12"
            mrows = self._conn.execute(msql, mparams).fetchall()
            qsql = "SELECT * FROM qa_items"
            qparams: list[Any] = []
            qconds: list[str] = []
            if script_id:
                qconds.append("script_id=?")
                qparams.append(str(script_id))
            if user_id is not None:
                qconds.append("COALESCE(user_id,'')=?")
                qparams.append(str(user_id))
            if qconds:
                qsql += " WHERE " + " AND ".join(qconds)
            qsql += " ORDER BY id DESC LIMIT 30"
            qrows = self._conn.execute(qsql, qparams).fetchall()
            brows = self._conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT 8"
            ).fetchall()
        # 汇总薄弱热力（按当前页脚本的 cue 聚合卡壳）
        heatmap: dict[int, dict[str, Any]] = {}
        for s in chronological:
            detail_stalls = []
            with self._lock:
                srows = self._conn.execute(
                    "SELECT cue_index, COUNT(*) AS n, SUM(hint_sent) AS hs FROM stall_events "
                    "WHERE session_id=? GROUP BY cue_index", (s["id"],)
                ).fetchall()
            for r in srows:
                detail_stalls.append((int(r["cue_index"]), int(r["n"] or 0)))
            for ci, n in detail_stalls:
                cell = heatmap.setdefault(ci, {"cue_index": ci, "stalls": 0, "sessions": 0, "preview": ""})
                cell["stalls"] += n
                cell["sessions"] += 1
        return {
            "sessions": chronological,
            "weakest_cues": [dict(r) for r in mrows],
            "stall_heatmap": sorted(heatmap.values(), key=lambda x: -x["stalls"])[:15],
            "qa_items": [dict(r) for r in qrows],
            "policy_stats": self.policy_table(),
            "benchmarks": [
                {**dict(r), "metrics": json.loads(r["metrics_json"] or "{}")} for r in brows
            ],
        }

    def list_qa_items(self, script_id: Optional[str] = None, limit: int = 50,
                      user_id: Optional[str] = None, status: str = "") -> list[dict[str, Any]]:
        sql = "SELECT * FROM qa_items WHERE 1=1"
        params: list[Any] = []
        if script_id:
            sql += " AND script_id=?"
            params.append(str(script_id))
        if user_id is not None:
            sql += " AND COALESCE(user_id,'')=?"
            params.append(str(user_id))
        if status:
            sql += " AND COALESCE(status,'pending')=?"
            params.append(str(status))
        sql += " ORDER BY CASE WHEN COALESCE(status,'pending')='pending' THEN 0 ELSE 1 END, id DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._qa_row_to_dict(r) for r in rows]

    @staticmethod
    def _qa_row_to_dict(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d.setdefault("user_id", "")
        d.setdefault("status", "pending")
        d.setdefault("review_count", 0)
        d.setdefault("reference_answer", "")
        raw_kw = d.get("linked_keywords")
        if isinstance(raw_kw, list):
            d["linked_keywords"] = [str(x) for x in raw_kw]
        else:
            try:
                parsed = json.loads(raw_kw) if raw_kw else []
                d["linked_keywords"] = [str(x) for x in parsed] if isinstance(parsed, list) else []
            except Exception:
                d["linked_keywords"] = []
        return d

    def upsert_qa_item(self, question_text: str, reference_answer: str = "",
                       linked_keywords: Optional[Iterable[str]] = None, user_id: str = "",
                       source: str = "interview_weak", session_id: str = "",
                       reset_to_pending: bool = False) -> Optional[int]:
        """把答崩/危险问题沉淀进错题本：同一账号同一题干去重更新，不覆盖 review_count；仅在 reset_to_pending 时重置为待补考。"""
        q = str(question_text or "").strip()[:200]
        if not q:
            return None
        uid = str(user_id or "")
        kw_list = [str(x)[:40] for x in (linked_keywords or []) if str(x).strip()][:6]
        kw = json.dumps(kw_list, ensure_ascii=False)
        ref = str(reference_answer or "").strip()[:600]
        with self._lock:
            exist = self._conn.execute(
                "SELECT id, status, reference_answer FROM qa_items WHERE COALESCE(user_id,'')=? AND substr(question_text,1,200)=? LIMIT 1",
                (uid, q),
            ).fetchone()
            if exist:
                new_status = "pending" if reset_to_pending else str(exist["status"] or "pending")
                self._conn.execute(
                    "UPDATE qa_items SET linked_keywords=?, transcript_source=?, status=?, "
                    "reference_answer=CASE WHEN ?<>'' THEN ? ELSE reference_answer END WHERE id=?",
                    (kw, source, new_status, ref, ref, exist["id"]),
                )
                self._conn.commit()
                return int(exist["id"])
            cur = self._conn.execute(
                "INSERT INTO qa_items (session_id, script_id, cue_index, question_text, speaker, duration_s, "
                "transcript_source, linked_keywords, created_at, user_id, status, review_count, reference_answer) "
                "VALUES (?, ?, 0, ?, 'teacher', 0, ?, ?, ?, ?, 'pending', 0, ?)",
                (str(session_id or ""), "coach_v2", q, str(source or "interview_weak"), kw, time.time(), uid, ref),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def mark_qa_result(self, qa_id: int, user_id: str, passed: bool) -> Optional[dict[str, Any]]:
        """补考结果回写：严格校验账号归属；答对标记已稳过，未过保持待补考，复习次数 +1。"""
        uid = str(user_id or "")
        with self._lock:
            row = self._conn.execute("SELECT * FROM qa_items WHERE id=?", (int(qa_id),)).fetchone()
            if row is None or str(row["user_id"] or "") != uid:
                return None
            new_status = "passed" if passed else "pending"
            self._conn.execute(
                "UPDATE qa_items SET status=?, review_count=COALESCE(review_count,0)+1 WHERE id=?",
                (new_status, int(qa_id)),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM qa_items WHERE id=?", (int(qa_id),)).fetchone()
            return self._qa_row_to_dict(updated) if updated else None

    def qa_counts_for_user(self, user_id: str) -> dict[str, int]:
        uid = str(user_id or "")
        with self._lock:
            rows = self._conn.execute(
                "SELECT COALESCE(status,'pending') AS st, COUNT(*) AS n FROM qa_items WHERE COALESCE(user_id,'')=? GROUP BY st",
                (uid,),
            ).fetchall()
        out = {"pending": 0, "passed": 0, "total": 0}
        for r in rows:
            st = str(r["st"] or "pending")
            n = int(r["n"] or 0)
            out[st] = out.get(st, 0) + n
            out["total"] += n
        return out

    def mastery_debt_overview(self, user_id: str, limit_items: int = 16, limit_scripts: int = 6) -> dict[str, Any]:
        """今日记忆债总览：汇总该用户所有掌握度偏低（<75）或已到复习时间的句子，按稿件聚合。"""
        now = time.time()
        uid = str(user_id or "")
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mastery_items WHERE user_id=? AND item_type='cue' ORDER BY mastery_score ASC, last_seen_at DESC LIMIT 1500",
                (uid,),
            ).fetchall()
        debt_rows = []
        total_practiced = 0
        for r in rows:
            d = dict(r)
            total_practiced += 1
            due = float(d.get("next_review_at") or 0) <= now
            weak = float(d.get("mastery_score") or 0) < 75.0
            d["is_due"] = due
            d["is_weak"] = weak
            d["debt_score"] = round(min(float(d.get("mastery_score") or 0), (40.0 if not due and weak else float(d.get("mastery_score") or 0))), 1)
            if due or weak:
                debt_rows.append(d)
        debt_rows.sort(key=lambda x: (float(x.get("mastery_score") or 0), 0 if x.get("is_due") else 1, int(x.get("cue_index") or 0)))
        by_script: dict[str, dict[str, Any]] = {}
        for d in debt_rows:
            sid = str(d["script_id"])
            g = by_script.setdefault(sid, {"script_id": sid, "items": [], "min_cue_index": d["cue_index"]})
            g["items"].append(d)
            g["min_cue_index"] = min(int(g["min_cue_index"]), int(d["cue_index"]))
        scripts = []
        for g in by_script.values():
            its = g["items"]
            # 用第一条样本标题不足以命名稿，统一在接口层补充标题（此处先用第一条 text_preview 或 script_id 占位）
            scripts.append({
                "script_id": g["script_id"],
                "weak_count": len(its),
                "due_count": sum(1 for x in its if x["is_due"]),
                "avg_mastery": round(sum(float(x["mastery_score"]) for x in its) / max(1, len(its)), 1),
                "sample_text": str(its[0].get("text_preview") or "")[:30],
                "previews": [str(x.get("text_preview") or "")[:26] for x in its[:3] if str(x.get("text_preview") or "")],
                "min_cue_index": g["min_cue_index"],
                "item_keys": [str(x["item_key"]) for x in its[:8]],
            })
        scripts.sort(key=lambda x: (-x["weak_count"], x["min_cue_index"]))
        scripts = scripts[:max(1, int(limit_scripts))]
        top_items = debt_rows[:max(1, int(limit_items))]
        return {
            "total_practiced_cues": total_practiced,
            "total_debt_count": len(debt_rows),
            "due_count": sum(1 for x in debt_rows if x["is_due"]),
            "weak_count": sum(1 for x in debt_rows if x["is_weak"]),
            "scripts": scripts,
            "top_items": top_items,
        }

    def due_or_weak_items_for_script(self, script_id: str, user_id: str, limit: int = 8,
                                     item_keys: Optional[list[str]] = None) -> list[dict[str, Any]]:
        sid = str(script_id or "")
        uid = str(user_id or "")
        with self._lock:
            if item_keys:
                rows = []
                for k in item_keys[:20]:
                    r = self._conn.execute(
                        "SELECT * FROM mastery_items WHERE user_id=? AND script_id=? AND item_type='cue' AND item_key=?",
                        (uid, sid, str(k)),
                    ).fetchone()
                    if r is not None:
                        rows.append(dict(r))
            else:
                rows = [dict(r) for r in self._conn.execute(
                    "SELECT * FROM mastery_items WHERE user_id=? AND script_id=? AND item_type='cue' "
                    "AND (mastery_score < 75 OR next_review_at <= ?) ORDER BY mastery_score ASC, cue_index ASC LIMIT ?",
                    (uid, sid, time.time(), max(1, min(20, int(limit)))),
                ).fetchall()]
        rows.sort(key=lambda x: int(x.get("cue_index") or 0))
        return rows

    def mastery_for_script(self, script_id: str, user_id: str = "") -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mastery_items WHERE user_id=? AND script_id=? ORDER BY ease_level ASC, mastery_score ASC, next_review_at ASC",
                (str(user_id or ""), str(script_id)),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_benchmarks(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT ?", (max(1, min(100, int(limit))),)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
                d["config"] = json.loads(d.pop("config_json", "{}") or "{}")
            except Exception:
                pass
            out.append(d)
        return out

    @staticmethod
    def _session_row_to_dict(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        try:
            d["summary"] = json.loads(d.pop("summary_json", "{}") or "{}")
        except Exception:
            d["summary"] = {}
        # 历史版本曾把 time.monotonic() 写进 started_at/ended_at，导致前端显示 1970 年；用系统启动偏移换算回真实 Unix 时间
        offset = time.time() - time.monotonic()
        for key in ("started_at", "ended_at"):
            v = d.get(key)
            if v and float(v) < 1_000_000_000:
                d[key] = round(float(v) + offset, 3)
        return d

    @staticmethod
    def _stall_row_to_dict(r: sqlite3.Row) -> dict[str, Any]:
        return dict(r)


def read_accepted_defense_corrections(defense_db_path: Optional[os.PathLike | str] = None) -> list[tuple[str, str]]:
    """只读提取老答辩库中人工确认（accepted）且未撤销的纠错对；绝不写老库，表不存在时安全返回空。"""
    path = Path(defense_db_path) if defense_db_path else (Path(settings.data_dir) / "defense" / "sessions.db")
    if not path.exists():
        return []
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT s.original_span, s.proposed_span, s.review_status, s.review_edit_id, "
                "s.suggestion_id FROM correction_suggestions s WHERE s.review_status='accepted' LIMIT 300"
            ).fetchall()
            out: list[tuple[str, str]] = []
            for r in rows:
                a = str(r["original_span"] or "").strip()
                b = str(r["proposed_span"] or "").strip()
                if a and b and a != b and len(a) <= 24 and len(b) <= 24:
                    out.append((a, b))
            return out
        finally:
            conn.close()
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 薄弱句专练稿运行时映射（内存，不写入持久稿本库，不污染用户个人稿本库）
# FOCUS_SCRIPTS: focus_script_id -> ScriptModel（句序为 0..N-1）
# FOCUS_META:    focus_script_id -> {"origin_script_id": str, "origin_title": str,
#                                    "user_id": str, "idx_map": {临时句序: 原稿 cue_index}}
# ---------------------------------------------------------------------------
FOCUS_SCRIPTS: dict[str, Any] = {}
FOCUS_META: dict[str, dict[str, Any]] = {}


def register_focus_script(script_model: Any, origin_script_id: str, origin_title: str,
                          user_id: str, idx_map: dict[int, int]) -> str:
    fid = str(script_model.id)
    FOCUS_SCRIPTS[fid] = script_model
    FOCUS_META[fid] = {
        "origin_script_id": str(origin_script_id or ""),
        "origin_title": str(origin_title or ""),
        "user_id": str(user_id or ""),
        "idx_map": {int(k): int(v) for k, v in (idx_map or {}).items()},
    }
    # 防止内存无限增长，只保留最近 200 份专练稿
    if len(FOCUS_SCRIPTS) > 200:
        for k in list(FOCUS_SCRIPTS.keys())[:-150]:
            FOCUS_SCRIPTS.pop(k, None)
            FOCUS_META.pop(k, None)
    return fid

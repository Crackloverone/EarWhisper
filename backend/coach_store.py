"""v2.0 题库记忆档案与「今日记忆债」存储层。

严格约束：
- 挂在现有 TrainingStore 实例上，共享同一个 SQLite training.db 连接与 RLock（WAL 模式）；
- 只新增表（CREATE TABLE IF NOT EXISTS），绝不修改老表列结构；
- 问答资产写回现有 qa_items 表，让「面试被问倒的题 / 期末总答错的题」自动沉淀进押题库。
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Optional

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS coach_quiz_items (
    item_id TEXT PRIMARY KEY,
    deck_id TEXT NOT NULL,
    deck_title TEXT NOT NULL DEFAULT '',
    question TEXT NOT NULL,
    points_json TEXT NOT NULL DEFAULT '[]',
    skeleton TEXT NOT NULL DEFAULT '',
    ref_answer TEXT NOT NULL DEFAULT '',
    lang TEXT NOT NULL DEFAULT 'zh',
    mastery REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'new',
    wrong_count INTEGER NOT NULL DEFAULT 0,
    hint_passes INTEGER NOT NULL DEFAULT 0,
    clean_passes INTEGER NOT NULL DEFAULT 0,
    total_attempts INTEGER NOT NULL DEFAULT 0,
    review_stage INTEGER NOT NULL DEFAULT 0,
    next_review_at REAL NOT NULL DEFAULT 0,
    last_review_at REAL NOT NULL DEFAULT 0,
    last_score INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_cqi_review ON coach_quiz_items(next_review_at);
CREATE INDEX IF NOT EXISTS idx_cqi_deck ON coach_quiz_items(deck_id, updated_at);

CREATE TABLE IF NOT EXISTS coach_interviews (
    id TEXT PRIMARY KEY,
    persona TEXT NOT NULL DEFAULT 'gentle',
    persona_label TEXT NOT NULL DEFAULT '',
    score INTEGER NOT NULL DEFAULT 0,
    grade TEXT NOT NULL DEFAULT '',
    report_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
"""

# 独立稳过的复习间隔：1 天 → 3 天 → 7 天 → 15 天 → 30 天（艾宾浩斯长期巩固）
PASS_STEPS_S = [1 * 86400, 3 * 86400, 7 * 86400, 15 * 86400, 30 * 86400]
# 错题 / 卡壳后的复习间隔：10 分钟（趁热打铁）→ 1 天 → 3 天
WRONG_STEPS_S = [10 * 60, 1 * 86400, 3 * 86400]
# 靠钩子提示才过的复习间隔：12 小时后再独立抽查（防依赖）
HINT_STEPS_S = [12 * 3600, 1 * 86400, 3 * 86400]


def make_item_id(deck_id: str, question: str) -> str:
    h = hashlib.sha1(f"{deck_id}|{question}".encode("utf-8")).hexdigest()
    return h[:20]


def _next_review_text(delta_s: float) -> str:
    if delta_s <= 0:
        return "现在到期"
    if delta_s < 3600:
        return f"{max(1, round(delta_s / 60))} 分钟后"
    if delta_s < 86400:
        return f"{round(delta_s / 3600, 1):g} 小时后"
    days = round(delta_s / 86400, 1)
    return f"{days:g} 天后"


class CoachStore:
    def __init__(self, training_db: Any) -> None:
        self.training_db = training_db
        self._conn = training_db._conn
        self._lock = training_db._lock
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    # ------------------------------------------------------------------ 题库入库与读取
    def register_deck_items(self, deck_id: str, deck_title: str, items: list[dict[str, Any]]) -> list[str]:
        now = time.time()
        ids: list[str] = []
        with self._lock:
            for it in items:
                q = str(it.get("question") or "").strip()
                if not q:
                    continue
                iid = make_item_id(deck_id, q)
                ids.append(iid)
                pts_json = json.dumps(it.get("points") or [], ensure_ascii=False)
                self._conn.execute(
                    """
                    INSERT INTO coach_quiz_items (
                        item_id, deck_id, deck_title, question, points_json, skeleton, ref_answer, lang,
                        next_review_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        deck_title=excluded.deck_title,
                        points_json=excluded.points_json,
                        skeleton=excluded.skeleton,
                        ref_answer=excluded.ref_answer,
                        lang=excluded.lang,
                        updated_at=excluded.updated_at
                    """,
                    (
                        iid, deck_id, deck_title[:80], q[:200], pts_json,
                        str(it.get("skeleton") or "")[:120], str(it.get("ref_answer") or "")[:2000],
                        str(it.get("lang") or "zh"), now, now,
                    ),
                )
            self._conn.commit()
        return ids

    def get_item(self, item_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM coach_quiz_items WHERE item_id = ?", (item_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["points"] = json.loads(d.get("points_json") or "[]")
        except Exception:
            d["points"] = []
        return d

    def record_attempt(self, item_id: str, outcome_status: str, score: int, hint_used: bool = False) -> dict[str, Any]:
        """更新一题的掌握度、错题本状态与下次复习时间。

        outcome_status: passed（通过）| wrong（进错题本）
        hint_used=True 且 passed：不算稳过（status=learning），掌握度微涨、12 小时后再独立抽查。
        """
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM coach_quiz_items WHERE item_id = ?", (item_id,)
            ).fetchone()
            if row is None:
                return {}
            r = dict(row)
            old_m = float(r["mastery"] or 0)
            attempts = int(r["total_attempts"] or 0) + 1
            wrong_cnt = int(r["wrong_count"] or 0)
            hint_passes = int(r["hint_passes"] or 0)
            clean_passes = int(r["clean_passes"] or 0)
            stage = int(r["review_stage"] or 0)

            if outcome_status == "passed" and not hint_used:
                new_m = min(100.0, max(old_m, 58.0) + 24.0)
                new_status = "mastered"
                clean_passes += 1
                interval = PASS_STEPS_S[min(stage, len(PASS_STEPS_S) - 1)]
                stage = min(len(PASS_STEPS_S) - 1, stage + 1)
            elif outcome_status == "passed":
                new_m = min(82.0, max(32.0, old_m + 6.0))
                new_status = "learning"
                hint_passes += 1
                interval = HINT_STEPS_S[min(stage, len(HINT_STEPS_S) - 1)]
            else:
                base = old_m if attempts > 1 else 45.0
                new_m = max(8.0, base - 28.0)
                new_status = "wrong"
                wrong_cnt += 1
                interval = WRONG_STEPS_S[min(stage, len(WRONG_STEPS_S) - 1)]
                stage = 0

            next_at = now + interval
            self._conn.execute(
                """
                UPDATE coach_quiz_items
                SET mastery=?, status=?, wrong_count=?, hint_passes=?, clean_passes=?,
                    total_attempts=?, review_stage=?, next_review_at=?, last_review_at=?,
                    last_score=?, updated_at=?
                WHERE item_id=?
                """,
                (
                    round(new_m, 1), new_status, wrong_cnt, hint_passes, clean_passes,
                    attempts, stage, next_at, now, int(score), now, item_id,
                ),
            )
            self._conn.commit()
        return {
            "item_id": item_id,
            "mastery": round(new_m, 1),
            "status": new_status,
            "next_review_at": next_at,
            "next_review_label": _next_review_text(interval),
            "wrong_count": wrong_cnt,
        }

    def deck_progress(self, deck_id: str, fallback_total: int = 0) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, total_attempts FROM coach_quiz_items WHERE deck_id = ?",
                (deck_id,),
            ).fetchall()
        total = len(rows) if rows else fallback_total
        mastered = sum(1 for r in rows if r["total_attempts"] > 0 and r["status"] == "mastered")
        touched = sum(1 for r in rows if r["total_attempts"] > 0)
        unstable = max(0, touched - mastered)
        untouched = max(0, total - touched)
        return {
            "total": total,
            "mastered": mastered,
            "unstable": unstable,
            "untouched": untouched,
        }

    def wrong_items_for_deck(self, deck_id: str = "") -> list[dict[str, Any]]:
        with self._lock:
            if deck_id:
                rows = self._conn.execute(
                    "SELECT item_id, question FROM coach_quiz_items WHERE deck_id=? AND status='wrong' ORDER BY last_review_at DESC LIMIT 40",
                    (deck_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT item_id, question FROM coach_quiz_items WHERE status='wrong' ORDER BY last_review_at DESC LIMIT 40",
                ).fetchall()
        return [{"item_id": r["item_id"], "question": r["question"]} for r in rows]

    # ------------------------------------------------------------------ 问答资产沉淀
    def record_qa_asset(self, question_text: str, linked_keywords: Optional[list[str]] = None, source: str = "coach_quiz") -> None:
        q = str(question_text or "").strip()
        if not q:
            return
        now = time.time()
        with self._lock:
            # 完全相同的题干去重（已有则不重复插，更新 linked_keywords）
            exist = self._conn.execute(
                "SELECT id FROM qa_items WHERE question_text = ? LIMIT 1", (q[:200],)
            ).fetchone()
            kw = json.dumps(linked_keywords or [], ensure_ascii=False)
            if exist:
                self._conn.execute(
                    "UPDATE qa_items SET linked_keywords=?, transcript_source=? WHERE id=?",
                    (kw, source, exist["id"]),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO qa_items (session_id, script_id, cue_index, question_text, speaker, duration_s, transcript_source, linked_keywords, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("", "coach_v2", 0, q[:200], "teacher", 0.0, source, kw, now),
                )
            self._conn.commit()

    def save_interview(self, report: dict[str, Any], persona: str) -> str:
        import uuid
        iid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO coach_interviews (id, persona, persona_label, score, grade, report_json, created_at) VALUES (?,?,?,?,?,?,?)",
                (iid, persona, str(report.get("persona_label") or ""), int(report.get("score") or 0), str(report.get("grade") or ""), json.dumps(report, ensure_ascii=False), now),
            )
            self._conn.commit()
        return iid

    # ------------------------------------------------------------------ 首页「今日记忆债」与圆环档案
    def memory_debt_summary(self, limit: int = 12) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT item_id, deck_id, deck_title, question, mastery, status, next_review_at, last_review_at, total_attempts
                FROM coach_quiz_items WHERE total_attempts > 0
                ORDER BY next_review_at ASC, mastery ASC
                """
            ).fetchall()
            all_cnt_row = self._conn.execute("SELECT COUNT(*) AS c FROM coach_quiz_items").fetchone()
            total_bank = int(all_cnt_row["c"] if all_cnt_row else 0)

        due_rows = [r for r in rows if float(r["next_review_at"] or 0) <= now]
        wrong_rows = [r for r in rows if r["status"] == "wrong"]
        # 按红（卡壳重灾区/已到期）→ 黄（快忘了）→ 绿（稳过）排序展示圆环，优先暴露薄弱点
        def _ring_color(r: Any) -> str:
            m = float(r["mastery"] or 0)
            is_due = float(r["next_review_at"] or 0) <= now
            if r["status"] == "wrong" or m < 42 or is_due:
                return "red"
            if m < 78 or r["status"] == "learning":
                return "yellow"
            return "green"

        def _status_label(r: Any) -> str:
            c = _ring_color(r)
            if c == "red":
                return "卡壳重灾区" if r["status"] == "wrong" or float(r["mastery"] or 0) < 42 else "今天该复习了"
            if c == "yellow":
                return "快忘了"
            return "稳过"

        ordered = sorted(rows, key=lambda r: ({"red": 0, "yellow": 1, "green": 2}[_ring_color(r)], float(r["mastery"] or 0)))
        rings = [
            {
                "item_id": r["item_id"],
                "deck_id": r["deck_id"],
                "deck_title": r["deck_title"],
                "question": r["question"],
                "mastery": int(round(float(r["mastery"] or 0))),
                "color": _ring_color(r),
                "status_label": _status_label(r),
                "next_review_label": _next_review_text(max(0.0, float(r["next_review_at"] or 0) - now)),
            }
            for r in ordered[:limit]
        ]

        due_count = len(due_rows)
        wrong_count = len(wrong_rows)
        est_minutes = max(1, round(due_count * 0.65)) if due_count > 0 else 0
        if due_count > 0:
            headline = f"你还有 {due_count} 道快忘光的题，花 {est_minutes} 分钟清掉记忆债"
        elif wrong_count > 0:
            headline = f"记忆债清零了，但错题本还躺着 {wrong_count} 道硬骨头，顺手清一下"
        elif rows:
            headline = "太稳了！当前没有到期记忆债，所有练过的题都已排好复习时间"
        else:
            headline = "练过第一轮合书闯关后，这里会按艾宾浩斯曲线帮你盯着遗忘"

        # 传统背诵稿 mastery_items 汇总（只读）
        legacy: dict[str, Any] = {"tracked": 0, "avg_mastery": 0, "weak_count": 0}
        try:
            with self._lock:
                lr = self._conn.execute(
                    "SELECT COUNT(*) AS c, AVG(mastery_score) AS avg_m, SUM(CASE WHEN mastery_score < 55 THEN 1 ELSE 0 END) AS w FROM mastery_items"
                ).fetchone()
            if lr and int(lr["c"] or 0) > 0:
                legacy = {
                    "tracked": int(lr["c"] or 0),
                    "avg_mastery": round(float(lr["avg_m"] or 0)),
                    "weak_count": int(lr["w"] or 0),
                }
        except Exception:
            pass

        return {
            "due_count": due_count,
            "wrong_count": wrong_count,
            "estimated_minutes": est_minutes,
            "headline": headline,
            "has_history": bool(rows),
            "tracked_questions": len(rows),
            "total_bank_questions": total_bank,
            "due_item_ids": [r["item_id"] for r in due_rows[:40]],
            "wrong_item_ids": [r["item_id"] for r in wrong_rows[:40]],
            "rings": rings,
            "legacy_mastery": legacy,
        }

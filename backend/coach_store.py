"""实训场景存储层：模拟考官面试报告与问答资产沉淀。

严格约束：
- 挂在现有 TrainingStore 实例上，共享同一个 SQLite training.db 连接与 RLock（WAL 模式）；
- 只保留 coach_interviews 表，绝不修改老表列结构、绝不删除用户历史数据；
- 面试中被问倒/回答不稳的题目自动写入 training.db 的 qa_items 表，供复盘统一查看。
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional

SCHEMA_SQL = """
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


class CoachStore:
    def __init__(self, training_db: Any) -> None:
        self.training_db = training_db
        self._conn = training_db._conn
        self._lock = training_db._lock
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def record_qa_asset(self, question_text: str, linked_keywords: Optional[list[str]] = None,
                        source: str = "interview_weak", user_id: str = "",
                        reference_answer: str = "", session_id: str = "",
                        reset_to_pending: bool = True) -> Optional[int]:
        """把答崩/危险问题写入账号隔离的错题本；重复题干去重，保留完整参考答法。"""
        q = str(question_text or "").strip()
        if not q:
            return None
        try:
            return self.training_db.upsert_qa_item(
                q, reference_answer=reference_answer, linked_keywords=linked_keywords,
                user_id=user_id, source=source, session_id=session_id,
                reset_to_pending=reset_to_pending,
            )
        except Exception:
            return None

    def save_interview(self, report: dict[str, Any], persona: str) -> str:
        iid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO coach_interviews (id, persona, persona_label, score, grade, report_json, created_at) VALUES (?,?,?,?,?,?,?)",
                (iid, persona, str(report.get("persona_label") or ""), int(report.get("score") or 0), str(report.get("grade") or ""), json.dumps(report, ensure_ascii=False), now),
            )
            self._conn.commit()
        return iid

"""用户账号、专属个人稿本库与历史数据看板存储层。

独立存放于 ``data/users.db``（WAL 模式），与老答辩库、training.db、scripts.json 完全解耦：
- 密码使用 PBKDF2-HMAC-SHA256（160,000 次迭代 + 独立随机盐）哈希存储，绝不保存明文；
- 登录会话使用随机 token（数据库只存 SHA-256 摘要），有效期 30 天；
- 用户专属稿本（``user_scripts``）与统一历史流水（``user_history``）严格按 ``user_id`` 隔离；
- 未登录访问公开提词功能不受任何限制；个人稿本库与看板接口要求有效 Bearer token。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import settings
from .script_model import SAMPLE_SCRIPTS, build_script

USERNAME_RE = re.compile(r"^[\w\u4e00-\u9fa5-]{2,24}$")
TOKEN_TTL_S = 30 * 86400
PBKDF2_ROUNDS = 160000

KIND_LABELS: dict[str, str] = {
    "speech": "演讲提词",
    "self_test": "脱稿自测",
    "recite": "背诵练习",
    "defense": "答辩提词",
    "interview": "模拟面试",
    "defense_sim": "模拟答辩",
    "clinic": "汇报急救",
    "challenge": "60秒挑战",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_tokens_user ON auth_tokens(user_id);
CREATE TABLE IF NOT EXISTS user_scripts (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    scene TEXT NOT NULL DEFAULT '自定义',
    raw_text TEXT NOT NULL,
    cue_segments_json TEXT NOT NULL DEFAULT '[]',
    cue_count INTEGER NOT NULL DEFAULT 0,
    total_chars INTEGER NOT NULL DEFAULT 0,
    estimated_seconds REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_user_scripts_owner ON user_scripts(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS user_history (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    score REAL,
    grade TEXT NOT NULL DEFAULT '',
    duration_s REAL NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_user_history_owner ON user_history(user_id, created_at DESC);
"""


def _token_digest(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), PBKDF2_ROUNDS,
    ).hex()


class AuthBody(BaseModel):
    username: str = Field(default="", max_length=64)
    password: str = Field(default="", max_length=128)


class UserScriptBody(BaseModel):
    title: str = Field(default="", max_length=120)
    text: str = Field(default="", max_length=20000)
    scene: str = Field(default="自定义", max_length=20)
    cue_segments: Optional[list[str]] = Field(default=None, max_length=500)


class UserScriptUpdateBody(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)
    text: Optional[str] = Field(default=None, max_length=20000)
    scene: Optional[str] = Field(default=None, max_length=20)
    cue_segments: Optional[list[str]] = Field(default=None, max_length=500)


class ImportLocalScriptBody(BaseModel):
    script_id: str = Field(default="", max_length=120)


class UserStore:
    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else (Path(settings.data_dir) / "users.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------ 认证与账号
    def _issue_token(self, user_id: str) -> str:
        raw = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO auth_tokens (token_hash, user_id, created_at, expires_at) VALUES (?,?,?,?)",
                (_token_digest(raw), user_id, now, now + TOKEN_TTL_S),
            )
            # 顺手清理该用户已过期会话
            self._conn.execute("DELETE FROM auth_tokens WHERE expires_at < ?", (now,))
            self._conn.commit()
        return raw

    def register(self, username: str, password: str) -> tuple[dict[str, Any], str]:
        uname = str(username or "").strip()
        pwd = str(password or "")
        if not USERNAME_RE.match(uname):
            raise ValueError("用户名需为 2~24 位中文、字母、数字、下划线或短横线")
        if len(pwd) < 6 or len(pwd) > 128:
            raise ValueError("密码长度需为 6~128 位")
        salt = secrets.token_hex(16)
        pwd_hash = _hash_password(pwd, salt)
        uid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            exist = self._conn.execute("SELECT id FROM users WHERE lower(username)=lower(?)", (uname,)).fetchone()
            if exist:
                raise ValueError("该用户名已被注册，可直接登录")
            self._conn.execute(
                "INSERT INTO users (id, username, password_hash, salt, created_at) VALUES (?,?,?,?,?)",
                (uid, uname, pwd_hash, salt, now),
            )
            self._conn.commit()
        return {"id": uid, "username": uname, "created_at": now}, self._issue_token(uid)

    def login(self, username: str, password: str) -> tuple[dict[str, Any], str]:
        uname = str(username or "").strip()
        pwd = str(password or "")
        with self._lock:
            row = self._conn.execute(
                "SELECT id, username, password_hash, salt, created_at FROM users WHERE lower(username)=lower(?)",
                (uname,),
            ).fetchone()
        if row is None:
            raise ValueError("用户名或密码不正确")
        calc = _hash_password(pwd, row["salt"])
        if not hmac.compare_digest(calc, str(row["password_hash"])):
            raise ValueError("用户名或密码不正确")
        u = {"id": row["id"], "username": row["username"], "created_at": row["created_at"]}
        return u, self._issue_token(u["id"])

    def logout(self, token: str) -> None:
        if not token:
            return
        with self._lock:
            self._conn.execute("DELETE FROM auth_tokens WHERE token_hash=?", (_token_digest(token),))
            self._conn.commit()

    def get_user_by_token(self, token: str) -> Optional[dict[str, Any]]:
        if not token:
            return None
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT u.id, u.username, u.created_at FROM auth_tokens t "
                "JOIN users u ON u.id = t.user_id WHERE t.token_hash=? AND t.expires_at > ?",
                (_token_digest(token), now),
            ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "username": row["username"], "created_at": row["created_at"]}

    # ------------------------------------------------------------ 用户专属稿本
    @staticmethod
    def _row_to_script_model(row: sqlite3.Row) -> Any:
        try:
            segs = json.loads(row["cue_segments_json"] or "[]") or None
        except Exception:
            segs = None
        return build_script(
            row["raw_text"], title=row["title"], scene=row["scene"],
            source="user", script_id=row["id"], cue_segments=segs,
        )

    @classmethod
    def _row_to_meta(cls, row: sqlite3.Row) -> dict[str, Any]:
        m = cls._row_to_script_model(row).meta_dict()
        m["owner_id"] = row["user_id"]
        m["scope"] = "user"
        m["source"] = "user"
        return m

    def list_user_scripts(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM user_scripts WHERE user_id=? ORDER BY updated_at DESC LIMIT 300",
                (str(user_id),),
            ).fetchall()
        return [self._row_to_meta(r) for r in rows]

    def get_user_script_row(self, script_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM user_scripts WHERE id=?", (str(script_id),)).fetchone()
        return dict(row) if row is not None else None

    def get_user_script_model(self, script_id: str) -> Optional[Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM user_scripts WHERE id=?", (str(script_id),)).fetchone()
        return self._row_to_script_model(row) if row is not None else None

    def get_user_script_full(self, script_id: str, user_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM user_scripts WHERE id=?", (str(script_id),)).fetchone()
        if row is None:
            return None
        if user_id is not None and str(row["user_id"]) != str(user_id):
            return None
        d = self._row_to_script_model(row).to_dict()
        d["owner_id"] = row["user_id"]
        d["scope"] = "user"
        return d

    def create_user_script(self, user_id: str, title: str, text: str, scene: str = "自定义",
                           cue_segments: Optional[list[str]] = None) -> dict[str, Any]:
        raw = str(text or "").strip()
        if not raw:
            raise ValueError("稿子内容不能为空")
        model = build_script(
            raw, title=(str(title or "").strip() or "未命名稿件")[:120],
            scene=(str(scene or "自定义").strip() or "自定义")[:20], source="user",
            script_id="usr_" + uuid.uuid4().hex[:12], cue_segments=cue_segments,
        )
        if not model.cues:
            raise ValueError("没有识别到可朗读的正文，请检查稿子内容")
        now = time.time()
        meta = model.meta_dict()
        with self._lock:
            self._conn.execute(
                "INSERT INTO user_scripts (id, user_id, title, scene, raw_text, cue_segments_json, cue_count, "
                "total_chars, estimated_seconds, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (model.id, str(user_id), model.title, model.scene, raw, json.dumps(cue_segments or [], ensure_ascii=False),
                 len(model.cues), int(meta.get("total_chars") or 0), float(meta.get("estimated_seconds") or 0), now, now),
            )
            self._conn.commit()
        out = model.to_dict()
        out["owner_id"] = str(user_id)
        out["scope"] = "user"
        return out

    def update_user_script(self, script_id: str, user_id: str, body: dict[str, Any]) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM user_scripts WHERE id=?", (str(script_id),)).fetchone()
            if row is None or str(row["user_id"]) != str(user_id):
                return None
            raw = str(body.get("text") if body.get("text") is not None else row["raw_text"]).strip()
            title = str(body.get("title") if body.get("title") is not None else row["title"]).strip() or "未命名稿件"
            scene = str(body.get("scene") if body.get("scene") is not None else row["scene"]).strip() or "自定义"
            segs = body.get("cue_segments")
            if segs is None:
                try:
                    segs = json.loads(row["cue_segments_json"] or "[]") or None
                except Exception:
                    segs = None
        model = build_script(raw, title=title[:120], scene=scene[:20], source="user",
                             script_id=str(script_id), cue_segments=segs)
        if not model.cues:
            raise ValueError("没有识别到可朗读的正文")
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE user_scripts SET title=?, scene=?, raw_text=?, cue_segments_json=?, cue_count=?, "
                "total_chars=?, estimated_seconds=?, updated_at=? WHERE id=? AND user_id=?",
                (model.title, model.scene, raw, json.dumps(segs or [], ensure_ascii=False), len(model.cues),
                 int(model.total_chars), float(model.estimated_seconds), now, str(script_id), str(user_id)),
            )
            self._conn.commit()
        out = model.to_dict()
        out["owner_id"] = str(user_id)
        out["scope"] = "user"
        return out

    def delete_user_script(self, script_id: str, user_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM user_scripts WHERE id=? AND user_id=?", (str(script_id), str(user_id)),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------ 历史数据流水与看板
    def add_history(self, user_id: str, kind: str, title: str, score: Optional[float] = None,
                    grade: str = "", duration_s: float = 0.0, summary: str = "",
                    detail: Optional[dict[str, Any]] = None, created_at: Optional[float] = None) -> str:
        if not user_id:
            return ""
        hid = uuid.uuid4().hex[:12]
        now = float(created_at or time.time())
        raw_detail = json.dumps(detail or {}, ensure_ascii=False)
        if len(raw_detail) > 60000:
            raw_detail = raw_detail[:60000]
        with self._lock:
            self._conn.execute(
                "INSERT INTO user_history (id, user_id, kind, title, score, grade, duration_s, summary, detail_json, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (hid, str(user_id), str(kind or "speech"), str(title or "未命名")[:120],
                 None if score is None else float(score), str(grade or "")[:8],
                 max(0.0, float(duration_s or 0)), str(summary or "")[:600], raw_detail, now),
            )
            # 每个用户只保留最近 500 条流水，防无限膨胀
            self._conn.execute(
                "DELETE FROM user_history WHERE user_id=? AND id NOT IN "
                "(SELECT id FROM user_history WHERE user_id=? ORDER BY created_at DESC LIMIT 500)",
                (str(user_id), str(user_id)),
            )
            self._conn.commit()
        return hid

    @staticmethod
    def _session_kind(s: dict[str, Any]) -> str:
        mode = str(s.get("mode") or "")
        summary = s.get("summary") if isinstance(s.get("summary"), dict) else {}
        if mode == "recite" or summary.get("scene_mode") == "recite":
            return "recite"
        if mode == "defense" or summary.get("scene_mode") == "defense":
            return "defense"
        if mode == "self_test" or summary.get("self_test"):
            return "self_test"
        return "speech"

    def dashboard(self, user_id: str, training_db: Any = None) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM user_history WHERE user_id=? ORDER BY created_at DESC LIMIT 300",
                (str(user_id),),
            ).fetchall()
        for r in rows:
            try:
                detail = json.loads(r["detail_json"] or "{}") or {}
            except Exception:
                detail = {}
            k = str(r["kind"])
            records.append({
                "id": f"h_{r['id']}",
                "kind": k,
                "kind_label": KIND_LABELS.get(k, k),
                "title": r["title"],
                "score": r["score"],
                "grade": r["grade"] or "",
                "duration_s": round(float(r["duration_s"] or 0), 1),
                "summary": r["summary"] or "",
                "detail": detail,
                "created_at": float(r["created_at"] or 0),
            })

        # 并入该用户在演讲台产生的演讲/自测/背诵/答辩提词场次
        if training_db is not None:
            try:
                sessions = training_db.list_sessions(limit=200, user_id=str(user_id))
            except TypeError:
                sessions = []
            for s in sessions:
                dur = float(s.get("duration_s") or 0)
                if s.get("ended_at") is None and dur < 1.0:
                    continue  # 未收尾的僵尸空行不进看板
                k = self._session_kind(s)
                summary = s.get("summary") if isinstance(s.get("summary"), dict) else {}
                score = s.get("score")
                if summary.get("score_kind") == "none":
                    score = None
                score_v = float(score) if score is not None else None
                grade = str(summary.get("recite_grade") or "") if k == "recite" else ""
                if not grade and score_v is not None:
                    grade = "A" if score_v >= 85 else ("B" if score_v >= 72 else ("C" if score_v >= 58 else "D"))
                stalls = int(s.get("stall_count") or 0)
                whispers = int(s.get("whisper_count") or 0)
                summ = str(summary.get("comment") or summary.get("verdict") or "")[:200]
                if not summ:
                    summ = f"讲读 {dur:.0f} 秒 · 卡壳 {stalls} 次 · 耳语提示 {whispers} 次"
                records.append({
                    "id": f"t_{s['id']}",
                    "kind": k,
                    "kind_label": KIND_LABELS.get(k, k),
                    "title": str(s.get("script_title") or "未命名稿件")[:120],
                    "score": score_v,
                    "grade": grade,
                    "duration_s": round(dur, 1),
                    "summary": summ,
                    "detail": {
                        "stall_count": stalls,
                        "whisper_count": whispers,
                        "self_recoveries": int(s.get("self_recoveries") or 0),
                        "progress_ratio": summary.get("progress_ratio") or s.get("progress_ratio") or 0,
                        "stalls_total_s": s.get("stall_seconds_total") or 0,
                        "session_id": s.get("id"),
                    },
                    "created_at": float(s.get("started_at") or 0),
                })

        records.sort(key=lambda x: float(x.get("created_at") or 0), reverse=True)
        total_n = len(records)
        total_dur = sum(float(r["duration_s"] or 0) for r in records)
        scored = [float(r["score"]) for r in records if r.get("score") is not None]
        avg_score = round(sum(scored) / len(scored), 1) if scored else None

        # 按自然日计算连续练习天数（今天练了从今天开始算，否则从最近一次练习日往前数）
        days = sorted({time.strftime("%Y-%m-%d", time.localtime(r["created_at"])) for r in records if r["created_at"]}, reverse=True)
        streak = 0
        if days:
            day_set = set(days)
            cursor = time.localtime().tm_wday  # noqa: F841 (仅说明时区本地日)
            import datetime
            today_d = datetime.date.today()
            yest_d = today_d - datetime.timedelta(days=1)
            anchor = today_d if today_d.isoformat() in day_set else (yest_d if yest_d.isoformat() in day_set else None)
            while anchor is not None and anchor.isoformat() in day_set:
                streak += 1
                anchor = anchor - datetime.timedelta(days=1)

        kind_counts: dict[str, int] = {}
        for r in records:
            kind_counts[r["kind"]] = kind_counts.get(r["kind"], 0) + 1

        trend_src = [r for r in reversed(records) if r.get("score") is not None][-24:]
        trend = [
            {
                "id": r["id"], "kind": r["kind"], "kind_label": r["kind_label"],
                "title": r["title"], "score": round(float(r["score"]), 1), "created_at": r["created_at"],
            }
            for r in trend_src
        ]
        # 脱稿蜕变报告专用序列：仅统计演讲台真实开讲场次（含耳语/卡壳/自我恢复明细），按时间正序
        stage_recs = [r for r in reversed(records) if str(r.get("id", "")).startswith("t_")][-30:]
        growth_points = []
        for idx, r in enumerate(stage_recs, 1):
            d = r.get("detail") or {}
            growth_points.append({
                "index": idx,
                "date": time.strftime("%m-%d", time.localtime(r["created_at"])) if r.get("created_at") else "",
                "created_at": r["created_at"],
                "title": r["title"],
                "kind": r["kind"],
                "kind_label": r["kind_label"],
                "score": r.get("score"),
                "duration_s": r.get("duration_s") or 0,
                "stall_count": int(d.get("stall_count") or 0),
                "whisper_count": int(d.get("whisper_count") or 0),
                "self_recoveries": int(d.get("self_recoveries") or 0),
            })
        scored_g = [p for p in growth_points if p.get("score") is not None]
        head3 = scored_g[:3]
        tail3 = scored_g[-3:]
        first_score = round(sum(p["score"] for p in head3) / len(head3), 1) if head3 else None
        last_score = round(sum(p["score"] for p in tail3) / len(tail3), 1) if tail3 else None
        head_w = sum(p["whisper_count"] for p in (growth_points[:3] or [])) / max(1, len(growth_points[:3]))
        tail_w = sum(p["whisper_count"] for p in (growth_points[-3:] or [])) / max(1, len(growth_points[-3:]))
        whisper_drop_pct = round((head_w - tail_w) / head_w * 100, 1) if head_w > 0 and len(growth_points) >= 2 else None
        qa_summary: dict[str, int] = {}
        if training_db is not None:
            try:
                qa_summary = training_db.qa_counts_for_user(str(user_id))
            except Exception:
                qa_summary = {}
        growth = {
            "points": growth_points,
            "count": len(growth_points),
            "first_score": first_score,
            "last_score": last_score,
            "score_delta": (round(last_score - first_score, 1) if first_score is not None and last_score is not None else None),
            "whisper_drop_pct": whisper_drop_pct,
            "total_duration_s": round(sum(p["duration_s"] for p in growth_points), 1),
            "total_stalls": sum(p["stall_count"] for p in growth_points),
            "total_whispers": sum(p["whisper_count"] for p in growth_points),
            "total_self_recoveries": sum(p["self_recoveries"] for p in growth_points),
        }
        return {
            "stats": {
                "total_sessions": total_n,
                "total_duration_s": round(total_dur, 1),
                "avg_score": avg_score,
                "streak_days": streak,
                "scored_count": len(scored),
            },
            "kind_counts": [
                {"kind": k, "label": KIND_LABELS.get(k, k), "count": c}
                for k, c in sorted(kind_counts.items(), key=lambda kv: -kv[1])
            ],
            "trend": trend,
            "growth": growth,
            "qa_summary": qa_summary,
            "records": records[:150],
        }


def get_user_store(app: FastAPI) -> UserStore:
    store = getattr(app.state, "user_store", None)
    if store is None:
        db_path = getattr(app.state, "user_store_db_path", None)
        store = UserStore(db_path)
        app.state.user_store = store
    return store


def _extract_bearer(request: Request) -> str:
    auth = str(request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return str(request.cookies.get("ear_token") or "").strip()


def user_from_request(request: Request) -> Optional[dict[str, Any]]:
    if request is None:
        return None
    token = _extract_bearer(request)
    if not token:
        return None
    try:
        return get_user_store(request.app).get_user_by_token(token)
    except Exception:
        return None


def require_user(request: Request) -> dict[str, Any]:
    u = user_from_request(request)
    if not u:
        raise HTTPException(status_code=401, detail="请先登录账号")
    return u


def register_auth_routes(app: FastAPI) -> None:
    if getattr(app, "_ear_auth_routes_registered", False):
        return
    app._ear_auth_routes_registered = True

    @app.post("/api/auth/register")
    async def auth_register(body: AuthBody, request: Request) -> dict[str, Any]:
        store = get_user_store(request.app)
        try:
            user, token = store.register(body.username, body.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"token": token, "user": user}

    @app.post("/api/auth/login")
    async def auth_login(body: AuthBody, request: Request) -> dict[str, Any]:
        store = get_user_store(request.app)
        try:
            user, token = store.login(body.username, body.password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"token": token, "user": user}

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request) -> dict[str, Any]:
        store = get_user_store(request.app)
        store.logout(_extract_bearer(request))
        return {"ok": True}

    @app.get("/api/auth/me")
    async def auth_me(request: Request) -> dict[str, Any]:
        return {"user": require_user(request)}

    # ------------------------------------------------------------ 我的个人稿本库
    @app.get("/api/user/scripts")
    async def list_my_scripts(request: Request) -> dict[str, Any]:
        u = require_user(request)
        return {"scripts": get_user_store(request.app).list_user_scripts(u["id"])}

    @app.post("/api/user/scripts")
    async def create_my_script(body: UserScriptBody, request: Request) -> dict[str, Any]:
        u = require_user(request)
        store = get_user_store(request.app)
        try:
            s = store.create_user_script(u["id"], body.title, body.text, body.scene, body.cue_segments)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"script": s}

    @app.post("/api/user/scripts/import")
    async def import_local_script_to_mine(body: ImportLocalScriptBody, request: Request) -> dict[str, Any]:
        u = require_user(request)
        sid = str(body.script_id or "")
        store_local = getattr(request.app.state, "store", None)
        raw, title, scene, segs = "", "", "自定义", None
        model = store_local.get(sid) if (store_local is not None and not sid.startswith("usr_")) else None
        if model is not None:
            raw, title, scene, segs = model.raw_text, model.title, model.scene, list(getattr(model, "cues", []) or []) or None
        else:
            for smp in SAMPLE_SCRIPTS:
                if smp["id"] == sid:
                    raw, title, scene = smp["text"], smp["title"], smp["scene"]
                    break
        if not raw:
            raise HTTPException(status_code=404, detail="本机稿本不存在")
        store = get_user_store(request.app)
        try:
            s = store.create_user_script(u["id"], title, raw, scene, None)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"script": s}

    @app.get("/api/user/scripts/{script_id}")
    async def get_my_script(script_id: str, request: Request) -> dict[str, Any]:
        u = require_user(request)
        s = get_user_store(request.app).get_user_script_full(script_id, u["id"])
        if s is None:
            raise HTTPException(status_code=404, detail="该稿本不存在或不属于当前账号")
        return {"script": s}

    @app.put("/api/user/scripts/{script_id}")
    async def update_my_script(script_id: str, body: UserScriptUpdateBody, request: Request) -> dict[str, Any]:
        u = require_user(request)
        try:
            s = get_user_store(request.app).update_user_script(script_id, u["id"], body.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if s is None:
            raise HTTPException(status_code=404, detail="该稿本不存在或不属于当前账号")
        return {"script": s}

    @app.delete("/api/user/scripts/{script_id}")
    async def delete_my_script(script_id: str, request: Request) -> dict[str, Any]:
        u = require_user(request)
        ok = get_user_store(request.app).delete_user_script(script_id, u["id"])
        if not ok:
            raise HTTPException(status_code=404, detail="该稿本不存在或不属于当前账号")
        return {"ok": True}

    # ------------------------------------------------------------ 个人历史数据看板
    @app.get("/api/user/dashboard")
    async def get_my_dashboard(request: Request) -> dict[str, Any]:
        u = require_user(request)
        tdb = getattr(request.app.state, "training_db", None)
        data = get_user_store(request.app).dashboard(u["id"], training_db=tdb)
        return {"user": u, **data}

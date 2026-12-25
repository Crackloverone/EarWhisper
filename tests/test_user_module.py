"""用户模块（注册登录 / 个人稿本库隔离 / 历史数据看板）与「面试 + 答辩」双模式测试。

纪律：全部使用 tmp_path 临时 SQLite / JSON 与 FakeLLM，绝不加载真实模型，绝不写入正式 data/ 目录。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from backend import exam_coach
from backend import app as app_module
from backend.coach_api import register_coach_routes
from backend.coach_store import CoachStore
from backend.storage import ScriptStore
from backend.training_store import TrainingStore
from backend.user_store import UserStore, register_auth_routes


class FakeLLM:
    def __init__(self, payload_by_keyword: dict | None = None):
        self.payload_by_keyword = payload_by_keyword or {}
        self.calls = []

    async def complete(self, system_prompt, user_prompt, *, timeout_s=30, temperature=0.2, max_tokens=1000,
                       json_mode=True, json_schema=None):
        self.calls.append({"system": system_prompt, "user": user_prompt, "schema": json_schema})
        for kw, payload in self.payload_by_keyword.items():
            if kw in system_prompt or kw in user_prompt:
                return json.dumps(payload, ensure_ascii=False), "fake-qwen", "ollama"
        return json.dumps({"ok": True}, ensure_ascii=False), "fake-qwen", "ollama"


def _make_request(token: str = "", app_obj: FastAPI = None) -> Request:
    headers = [(b"authorization", f"Bearer {token}".encode("utf-8"))] if token else []
    scope = {"type": "http", "method": "GET", "path": "/", "headers": headers}
    if app_obj is not None:
        scope["app"] = app_obj
    return Request(scope)


@pytest.fixture()
def ctx(tmp_path: Path, monkeypatch):
    tdb = TrainingStore(tmp_path / "training.db")
    ustore = UserStore(tmp_path / "users.db")
    sstore = ScriptStore(tmp_path / "scripts.json")
    # 隔离 backend.app 的全局 state，测试结束自动恢复，不碰正式 data/
    monkeypatch.setattr(app_module.app.state, "store", sstore, raising=False)
    monkeypatch.setattr(app_module.app.state, "user_store", ustore, raising=False)
    monkeypatch.setattr(app_module.app.state, "training_db", tdb, raising=False)

    app = FastAPI()
    app.state.user_store = ustore
    app.state.training_db = tdb
    app.state.coach_store = CoachStore(tdb)
    app.state.llm = FakeLLM({
        "评审老师": {
            "comment": "你的回答提到了流式识别，但缺少具体的延迟测试数据和对比基线。",
            "score": 68,
            "strengths": ["思路表达清楚"],
            "risks": ["缺少实验对照数据", "技术选型依据不足"],
            "reference_answer": "建议按方法原理—测试环境—对比基线—量化结果四步回答，并补充端到端延迟指标。",
            "next_question": "你刚才提到的系统延迟具体是多少毫秒？是在什么硬件与测试集规模下测出来的？",
            "next_points": ["端到端延迟数值", "硬件环境", "测试集规模", "对比基线"],
        },
        "考官": {
            "comment": "项目介绍较具体，但个人贡献边界还不够明确。",
            "score": 76,
            "strengths": ["有项目细节"],
            "risks": ["个人职责边界模糊"],
            "reference_answer": "先明确团队分工，再聚焦你独立负责的两个模块与量化成果。",
            "next_question": "这个项目里哪部分代码是你独立编写的？遇到过最难排查的 bug 是什么？",
            "next_points": ["独立负责模块", "排障过程", "量化结果"],
        },
    })
    app.state.semantic = None
    app.state.engine = None
    register_auth_routes(app)
    register_coach_routes(app)
    with TestClient(app) as client:
        yield client, ustore, tdb, sstore, app
    tdb.close()
    ustore.close()


def _register(client: TestClient, name: str, pwd: str = "secret123") -> tuple[str, dict]:
    r = client.post("/api/auth/register", json={"username": name, "password": pwd})
    assert r.status_code == 200, r.text
    body = r.json()
    return body["token"], body["user"]


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------------------ 认证与账号
def test_register_login_me_logout_flow(ctx):
    client, ustore, _, _, _ = ctx
    token, user = _register(client, "张三_01", "pass12345")
    assert user["username"] == "张三_01" and token

    # 重名与弱密码被拒绝
    assert client.post("/api/auth/register", json={"username": "张三_01", "password": "pass12345"}).status_code == 400
    assert client.post("/api/auth/register", json={"username": "abc", "password": "123"}).status_code == 400
    assert client.post("/api/auth/register", json={"username": "x", "password": "123456"}).status_code == 400

    # 密码哈希落库不含明文
    import sqlite3
    conn = sqlite3.connect(str(ustore.db_path))
    stored_hash = conn.execute("SELECT password_hash FROM users WHERE username=?", ("张三_01",)).fetchone()[0]
    conn.close()
    assert "pass12345" not in stored_hash and len(stored_hash) == 64

    # 登录校验、me 与登出
    assert client.post("/api/auth/login", json={"username": "张三_01", "password": "wrong"}).status_code == 400
    tok2, _ = _register(client, "李四", "pass98765")
    r_login = client.post("/api/auth/login", json={"username": "张三_01", "password": "pass12345"})
    assert r_login.status_code == 200 and r_login.json()["token"]

    me_no = client.get("/api/auth/me")
    assert me_no.status_code == 401
    me_ok = client.get("/api/auth/me", headers=_auth(tok2))
    assert me_ok.status_code == 200 and me_ok.json()["user"]["username"] == "李四"

    client.post("/api/auth/logout", headers=_auth(tok2))
    assert client.get("/api/auth/me", headers=_auth(tok2)).status_code == 401
    assert token  # 旧 token 独立有效


# ------------------------------------------------------------------ 个人稿本库隔离
def test_user_scripts_isolated_between_accounts_and_from_local(ctx):
    client, ustore, _, sstore, fast_api = ctx
    tok_a, ua = _register(client, "用户甲", "pass1111")
    tok_b, ub = _register(client, "用户乙", "pass2222")

    # 未登录新建稿仍写入本机库（原行为不变）
    from backend.app import ScriptCreateBody, ScriptUpdateBody, create_script, delete_script, list_scripts, update_script
    local_res = asyncio.run(create_script(ScriptCreateBody(title="本机公共稿", text="这是本机公共稿子正文第一句。第二句用来凑够字数。", scene="演讲")))
    local_id = local_res["script"]["id"]
    assert local_id

    # 用户甲登录后新建稿进入个人稿本库（usr_ 前缀），不出现在本机 ScriptStore
    ra = asyncio.run(create_script(ScriptCreateBody(title="甲的考研稿", text="这是用户甲的专属讲稿，别人不能修改。", scene="答辩"), _make_request(tok_a, fast_api)))
    sa = ra["script"]
    assert sa["id"].startswith("usr_") and sa["owner_id"] == ua["id"]
    assert sstore.get(sa["id"]) is None

    # 甲的列表有这篇 + 公共稿；乙的列表只有公共稿，没有甲的稿
    la = asyncio.run(list_scripts(_make_request(tok_a, fast_api)))["scripts"]
    lb = asyncio.run(list_scripts(_make_request(tok_b, fast_api)))["scripts"]
    lanon = asyncio.run(list_scripts())["scripts"]
    assert sa["id"] in [x["id"] for x in la] and local_id in [x["id"] for x in la]
    assert sa["id"] not in [x["id"] for x in lb] and local_id in [x["id"] for x in lb]
    assert sa["id"] not in [x["id"] for x in lanon]

    # 乙不能改、不能删甲的稿；未登录也不能改
    assert _raises_http(lambda: asyncio.run(update_script(sa["id"], ScriptUpdateBody(title="篡改"), _make_request(tok_b, fast_api))), 404)
    assert _raises_http(lambda: asyncio.run(update_script(sa["id"], ScriptUpdateBody(title="篡改"), _make_request("", fast_api))), 401)
    assert _raises_http(lambda: asyncio.run(delete_script(sa["id"], _make_request(tok_b, fast_api))), 404)
    # 通用接口对甲自己开放修改
    ok_u = asyncio.run(update_script(sa["id"], ScriptUpdateBody(title="甲改后"), _make_request(tok_a, fast_api)))
    assert ok_u["script"]["title"] == "甲改后"


def _raises_http(fn, code: int) -> bool:
    from fastapi import HTTPException
    try:
        fn()
        return False
    except HTTPException as exc:
        return exc.status_code == code


def test_user_scripts_ownership_strict(ctx):
    client, _, _, _, fast_api = ctx
    from backend.app import ScriptUpdateBody, delete_script, get_script, update_script
    tok_a, _ = _register(client, "alice", "pass1111")
    tok_b, _ = _register(client, "bob", "pass2222")

    r = client.post("/api/user/scripts", json={"title": "Alice 的稿子", "text": "第一句内容要足够长。第二句用来测试分段朗读效果。", "scene": "答辩"}, headers=_auth(tok_a))
    assert r.status_code == 200
    sid = r.json()["script"]["id"]
    assert sid.startswith("usr_")

    assert client.get("/api/user/scripts").status_code == 401
    assert client.get("/api/user/scripts", headers=_auth(tok_b)).json()["scripts"] == []
    assert client.get(f"/api/user/scripts/{sid}", headers=_auth(tok_b)).status_code == 404
    assert client.put(f"/api/user/scripts/{sid}", json={"title": "B 篡改"}, headers=_auth(tok_b)).status_code == 404
    assert client.delete(f"/api/user/scripts/{sid}", headers=_auth(tok_b)).status_code == 404

    # Alice 自己可以通过通用 /api/scripts 函数逻辑读取、更新（提词台直接复用）、删除；乙不能改删
    g = asyncio.run(get_script(sid))
    assert g["script"]["cues"]
    assert _raises_http(lambda: asyncio.run(update_script(sid, ScriptUpdateBody(title="B 篡改"), _make_request(tok_b, fast_api))), 404)
    assert _raises_http(lambda: asyncio.run(delete_script(sid, _make_request(tok_b, fast_api))), 404)
    u_ok = asyncio.run(update_script(sid, ScriptUpdateBody(title="Alice 改后稿"), _make_request(tok_a, fast_api)))
    assert u_ok["script"]["title"] == "Alice 改后稿"
    assert asyncio.run(delete_script(sid, _make_request(tok_a, fast_api))) == {"ok": True}
    assert _raises_http(lambda: asyncio.run(get_script(sid)), 404)


# ------------------------------------------------------------------ 模拟双模式（面试 + 答辩）
def test_engine_defense_and_interview_modes_with_llm_and_rule():
    payload = {
        "comment": "对方法原理有一定说明，但实验测试条件与对比基线没有交代清楚，结论说服力不足。",
        "score": 64,
        "strengths": ["表达连贯"],
        "risks": ["缺少测试集规模与指标口径"],
        "reference_answer": "先答指标数值，再交代测试集规模、硬件与对比方法。",
        "next_question": "你用什么指标衡量提词延迟，有没有和基线方法做对照？",
        "next_points": ["指标定义", "对照基线", "测试环境"],
    }
    fake = FakeLLM({"评审老师": payload})
    eng = exam_coach.InterviewEngine()

    # 答辩模式：首题贴合材料，人设为评委，LLM prompt 走评审老师而非求职考官
    st = eng.start("面向脱稿答辩的耳返教练设计与实现\n本文设计了一种基于多证据跟踪的耳返提词系统。", "strict", 2, mode="defense")
    assert st["mode"] == "defense" and st["mode_label"] == "模拟答辩"
    assert st["persona_label"] == "严谨评审型评委"
    assert "脱稿答辩" in st["question"] or "评委" in st["persona_label"]

    sid = st["session_id"]
    r1 = asyncio.run(eng.submit_turn(fake, sid, "我们的端到端延迟控制在一点五秒以内，使用校园中文演讲音频测试。", 32.0, 1))
    assert r1["provider"] == "qwen" and r1["mode"] == "defense"
    assert "评审老师" in fake.calls[-1]["system"] and "求职面试" not in fake.calls[-1]["system"]
    assert r1["next_question"]

    # 规则兜底也能出答辩报告并带 mode
    eng2 = exam_coach.InterviewEngine()
    st2 = eng2.start("毕业设计答辩稿：基于深度学习的硬币分拣", "gentle", 3, mode="defense")
    sid2 = st2["session_id"]
    r = asyncio.run(eng2.submit_turn(None, sid2, "我们的系统采用 YOLO 目标检测模型，在自建数据集上识别准确率达到百分之九十六，单张推理耗时约十五毫秒。", 30.0, 0))
    assert r["provider"] == "rule" and r["mode"] == "defense"
    r_fin = eng2.finish_early(sid2)
    assert r_fin["mode"] == "defense" and r_fin["mode_label"] == "模拟答辩" and "答辩" in r_fin["summary"]

    # 默认仍为面试模式
    st3 = eng2.start("个人求职简历", "gentle", 3)
    assert st3["mode"] == "interview" and "面试" in st3["mode_label"]


# ------------------------------------------------------------------ 个人历史看板与训练场次隔离
def test_dashboard_aggregates_user_scoped_records(ctx):
    client, ustore, tdb, _, _ = ctx
    tok_a, ua = _register(client, "看板甲", "pass1111")
    tok_b, _ = _register(client, "看板乙", "pass2222")

    # 未登录访问看板 401
    assert client.get("/api/user/dashboard").status_code == 401

    # 匿名急救与登录用户甲的急救：只有甲的进个人历史流水
    clinic_payload = {
        "script_text": "今天我们来讲项目。然后第一部分是背景。然后第二部分是方案。",
        "segments": [{"text": "然后今天我们来讲项目", "start_s": 0, "end_s": 4}], "duration_s": 340.0, "target_s": 300.0,
    }
    client.post("/api/coach/clinic/analyze", json=clinic_payload)
    client.post("/api/coach/clinic/analyze", json=clinic_payload, headers=_auth(tok_a))

    # 用户甲做一轮模拟答辩（2 题）与模拟面试提前结束
    s_def = client.post("/api/coach/interview/start", json={"material": "毕业设计：智能分拣系统", "persona": "strict", "total_turns": 2, "mode": "defense"}, headers=_auth(tok_a)).json()
    assert s_def["mode"] == "defense"
    for txt in ["本文设计了基于深度学习的分拣系统，在测试集上准确率百分之九十五，平均单帧处理时间十五毫秒。",
                "与人工分拣相比，本方案成本更低且能二十四小时运行，创新点在于多特征融合判别。"]:
        res = client.post("/api/coach/interview/turn", json={"session_id": s_def["session_id"], "answer_text": txt, "duration_s": 35.0, "filler_count": 0}, headers=_auth(tok_a)).json()
    assert res["done"] is True and res["report"]["mode"] == "defense"

    # 训练场次写入归属：甲一场 speech、匿名一场 speech
    tdb.start_session("sess_a1", "s1", "甲的演讲稿", "speech", "auto", 1700000000.0, user_id=ua["id"])
    tdb.finalize_session({"id": "sess_a1", "started_at": 1700000000.0, "ended_at": 1700000120.0, "duration_s": 120.0, "score": 82.0, "summary": {"score_kind": "speech_ref"}})
    tdb.start_session("sess_anon", "s2", "匿名演讲稿", "speech", "auto", 1700000300.0, user_id="")
    tdb.finalize_session({"id": "sess_anon", "started_at": 1700000300.0, "ended_at": 1700000400.0, "duration_s": 100.0, "score": 50.0, "summary": {}})

    dash_a = client.get("/api/user/dashboard", headers=_auth(tok_a))
    assert dash_a.status_code == 200
    body_a = dash_a.json()
    kinds = {k["kind"]: k["count"] for k in body_a["kind_counts"]}
    assert kinds.get("defense_sim") == 1 and kinds.get("clinic") == 1 and kinds.get("speech") == 1
    assert "interview" not in kinds  # 甲没做模拟面试，不会把别人的算进来
    assert body_a["stats"]["total_sessions"] == 3
    assert len(body_a["trend"]) >= 1

    # 乙的看板完全为空，不受甲与匿名记录影响
    body_b = client.get("/api/user/dashboard", headers=_auth(tok_b)).json()
    assert body_b["stats"]["total_sessions"] == 0 and body_b["records"] == []

    # training_sessions 按 user_id 过滤校验
    only_a = tdb.list_sessions(user_id=ua["id"])
    assert len(only_a) == 1 and only_a[0]["id"] == "sess_a1"

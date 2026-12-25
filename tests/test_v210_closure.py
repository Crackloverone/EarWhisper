"""v2.1.0 产品闭环测试：错题补考本、句级记忆债与薄弱句专练、60 秒挑战沉淀与蜕变数据、提示策略对比实验。

纪律：全部使用 tmp_path 临时 SQLite / JSON 与 FakeLLM；挂载到不带 lifespan 的干净 FastAPI() 实例上，
同时用 monkeypatch 把主 app 的 state 也指向临时实例，保证绝不读写正式 data/ 目录。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.coach_api import register_coach_routes
from backend.coach_store import CoachStore
from backend.app import build_script
from backend.storage import ScriptStore
from backend.training_store import TrainingStore
from backend.user_store import UserStore, register_auth_routes


class FakeLLM:
    def __init__(self, score: int = 85):
        self.score = score
        self.calls = []

    async def complete(self, system_prompt, user_prompt, *, timeout_s=30, temperature=0.2, max_tokens=1000,
                       json_mode=True, json_schema=None):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        payload = {
            "comment": "按框架完整回答了核心要点，条理清楚。" if self.score >= 60 else "核心概念缺失严重。",
            "score": self.score,
            "strengths": ["结构完整"],
            "risks": [] if self.score >= 60 else ["核心概念缺失"],
            "reference_answer": "第一，明确基本概念与适用前提；第二，给出关键步骤并说明原因；第三，结合实例验证结论并指出边界条件。",
            "next_question": "那它在高并发场景下有什么局限？",
            "next_points": ["高并发局限", "锁竞争", "降级方案"],
            "logic_chain": ["概念", "步骤", "实例"],
            "main_points": [{"point": "基本概念", "score": 40, "evidence": "提到概念"}, {"point": "关键步骤", "score": 40, "evidence": "提到步骤"}],
            "overall_summary": "回答基本完整。",
        }
        return json.dumps(payload, ensure_ascii=False), "fake-qwen", "ollama"


@pytest.fixture()
def ctx(tmp_path: Path, monkeypatch):
    tdb = TrainingStore(tmp_path / "training.db")
    ustore = UserStore(tmp_path / "users.db")
    sstore = ScriptStore(tmp_path / "scripts.json")
    llm = FakeLLM(score=85)
    cstore = CoachStore(tdb)

    # 同时替换主 app 与干净测试 app 的 state，两边都指向 tmp_path；不使用主 app 的 TestClient 避免触发 lifespan
    for target in (app_module.app,):
        monkeypatch.setattr(target.state, "training_db", tdb, raising=False)
        monkeypatch.setattr(target.state, "user_store", ustore, raising=False)
        monkeypatch.setattr(target.state, "store", sstore, raising=False)
        monkeypatch.setattr(target.state, "llm", llm, raising=False)
        monkeypatch.setattr(target.state, "coach_store", cstore, raising=False)
        monkeypatch.setattr(target.state, "interview_engine", None, raising=False)

    clean = FastAPI()
    for attr, val in (("training_db", tdb), ("user_store", ustore), ("store", sstore),
                      ("llm", llm), ("coach_store", cstore), ("interview_engine", None)):
        setattr(clean.state, attr, val)

    wanted = {
        ("GET", "/api/training/qa"),
        ("POST", "/api/training/qa/{qa_id}/status"),
        ("GET", "/api/training/mastery-debt"),
        ("POST", "/api/training/mastery/focus"),
        ("GET", "/api/scripts/{script_id}"),
        ("GET", "/api/scripts"),
    }
    for r in app_module.app.routes:
        if isinstance(r, APIRoute):
            for m in (r.methods or set()):
                if (m, r.path) in wanted:
                    clean.add_api_route(r.path, r.endpoint, methods=[m])
                    break
    register_auth_routes(clean)
    register_coach_routes(clean)

    with TestClient(clean) as client:
        yield client, tdb, ustore, llm, sstore
    tdb.close()
    ustore.close()


def _reg(client: TestClient, name: str) -> str:
    r = client.post("/api/auth/register", json={"username": name, "password": "pass123456"})
    assert r.status_code == 200, r.text
    return r.json()["token"]


def _h(tok: str) -> dict:
    return {"Authorization": f"Bearer {tok}"}


def test_qa_book_user_isolation_long_reference_and_retry_pass(ctx):
    client, tdb, _, llm, _ = ctx
    tok_a = _reg(client, "错题考生甲")
    tok_b = _reg(client, "错题考生乙")
    uid_a = client.get("/api/auth/me", headers=_h(tok_a)).json()["user"]["id"]

    long_ref = "标准答题骨架：" + ("先阐述原理与边界条件，再结合项目实测数据对比说明；最后总结工程取舍与改进方向。" * 8)
    qa_id = tdb.upsert_qa_item(
        "操作系统中死锁产生的四个必要条件是什么？", reference_answer=long_ref,
        linked_keywords=["互斥", "循环等待"], user_id=uid_a,
    )
    assert qa_id is not None

    # 账号隔离：乙看不到甲的错题，也不能改状态
    rb = client.get("/api/training/qa", headers=_h(tok_b)).json()
    assert rb["counts"]["total"] == 0
    assert client.post(f"/api/training/qa/{qa_id}/status?passed=true", headers=_h(tok_b)).status_code == 404

    # 甲能读到完整参考答法（不截断为 30 字）
    ra = client.get("/api/training/qa", headers=_h(tok_a)).json()
    assert ra["counts"]["pending"] == 1, ra
    assert len(ra["items"][0]["reference_answer"]) > 120
    assert isinstance(ra["items"][0]["linked_keywords"], list) and "互斥" in ra["items"][0]["linked_keywords"]
    assert ra["items"][0]["status"] == "pending"

    # 组卷补考：只考选中的原题，忽略不属于本人的 qa_item_ids
    st = client.post(
        "/api/coach/interview/start",
        json={"material": "", "persona": "strict", "total_turns": 5, "mode": "interview", "qa_item_ids": [qa_id, 999999]},
        headers=_h(tok_a),
    )
    assert st.status_code == 200, st.text
    sbody = st.json()
    assert sbody.get("is_retry") is True
    assert sbody["question"] == "操作系统中死锁产生的四个必要条件是什么？"
    assert sbody["total_turns"] == 1

    # 作答良好（FakeLLM score=85）→ 自动销号 + review_count 加 1
    llm.score = 85
    tr = client.post(
        "/api/coach/interview/turn",
        json={"session_id": sbody["session_id"], "answer_text": "互斥、占有且等待、不可剥夺、循环等待四个必要条件，缺一不可。"},
        headers=_h(tok_a),
    )
    assert tr.status_code == 200, tr.text
    tdata = tr.json()
    assert "qa_result" in tdata, tdata
    assert tdata["qa_result"]["passed"] is True and tdata["qa_result"]["status"] == "passed"
    assert tdata["qa_result"]["review_count"] == 1
    assert tdata.get("done") is True or tdata.get("is_last") is True

    ra2 = client.get("/api/training/qa", headers=_h(tok_a)).json()
    assert ra2["counts"]["pending"] == 0 and ra2["counts"]["passed"] == 1
    item2 = ra2["items"][0]
    assert item2["status"] == "passed" and item2["review_count"] == 1
    # preset 原题补考保持原参考骨架基准不被改写，且长答法仍完整保留（未截断为 30 字）
    assert item2["reference_answer"].startswith("标准答题骨架：") and len(item2["reference_answer"]) > 120


def test_qa_retry_fail_keeps_pending_and_increments_review_count(ctx):
    client, tdb, _, llm, _ = ctx
    tok = _reg(client, "补考未过生")
    uid = client.get("/api/auth/me", headers=_h(tok)).json()["user"]["id"]
    qid = tdb.upsert_qa_item("简述 TCP 三次握手的作用与过程。", reference_answer="同步序列号并确认双方收发能力", user_id=uid)

    llm.score = 40
    st = client.post("/api/coach/interview/start", json={"qa_item_ids": [qid], "mode": "interview"}, headers=_h(tok)).json()
    tr = client.post(
        "/api/coach/interview/turn",
        json={"session_id": st["session_id"], "answer_text": "不太清楚，大概是连接一下。"},
        headers=_h(tok),
    ).json()
    assert tr["qa_result"]["passed"] is False
    assert tr["qa_result"]["review_count"] == 1
    after = client.get("/api/training/qa", headers=_h(tok)).json()["items"][0]
    assert after["status"] == "pending" and after["review_count"] == 1


def test_mastery_streak_intervals_debt_and_user_isolation(ctx):
    _, tdb, _, _, _ = ctx
    prev = {0: "今天我们来讲操作系统的死锁必要条件", 1: "首先是互斥条件与占有且等待"}
    kw = dict(cue_previews=prev, cue_slot_hits={0: 2, 1: 2}, cue_slot_totals={0: 2, 1: 2})

    tdb.update_mastery_for_session("sp_m1", **kw, cue_stalls={0: 0, 1: 1}, cue_hints={0: 0, 1: 1}, cue_resumed_no_hint={0: 1, 1: 0}, user_id="u1")
    debt1 = tdb.mastery_debt_overview("u1")
    assert debt1["total_debt_count"] == 1

    tdb.update_mastery_for_session(
        "sp_m1", cue_previews={0: prev[0]}, cue_slot_hits={0: 2}, cue_slot_totals={0: 2},
        cue_stalls={0: 0}, cue_hints={0: 0}, cue_resumed_no_hint={0: 1}, user_id="u1",
    )
    items_u1 = tdb.mastery_for_script("sp_m1", user_id="u1")
    by_idx = {int(x["cue_index"]): x for x in items_u1}
    assert int(by_idx[0]["streak_ok"]) == 2
    assert float(by_idx[0]["next_review_at"]) - float(by_idx[0]["last_seen_at"]) > 2.5 * 86400
    assert int(by_idx[1]["streak_ok"]) == 0

    # 账号隔离：u2 完全看不到 u1 的记忆债
    assert tdb.mastery_debt_overview("u2")["total_practiced_cues"] == 0


def test_focus_script_api_resolve_and_library_clean(ctx):
    client, tdb, _, _, sstore = ctx
    tok = _reg(client, "薄弱句专练生")
    uid = client.get("/api/auth/me", headers=_h(tok)).json()["user"]["id"]

    # 直接往隔离的 ScriptStore 建普通稿
    origin = build_script(
        "缓存命中率的提升直接决定了处理器的有效访存速度。当工作集超过容量时会出现频繁的容量缺失。替换策略不合理会导致抖动现象进一步恶化。",
        title="计组缓存原理测验稿", scene="自定义", source="custom",
    )
    sstore.save(origin)
    sid = origin.id

    # 先手动注入两句薄弱掌握度（第 0 句与第 2 句）
    tdb.update_mastery_for_session(
        sid, cue_previews={0: "缓存命中率", 2: "替换策略不合理"},
        cue_slot_hits={0: 0, 2: 0}, cue_slot_totals={0: 2, 2: 2},
        cue_stalls={0: 2, 2: 1}, cue_hints={0: 2, 2: 1}, cue_resumed_no_hint={0: 0, 2: 0}, user_id=uid,
    )
    debt = client.get("/api/training/mastery-debt", headers=_h(tok)).json()
    assert debt["total_debt_count"] == 2, debt
    assert debt["scripts"][0]["script_id"] == sid

    # 只针对第 0 句（item_key='0'）生成专练临时稿
    fk = client.post("/api/training/mastery/focus", json={"script_id": sid, "item_keys": ["0"], "limit": 8}, headers=_h(tok)).json()
    assert fk["ok"] is True, fk
    fid = fk["script_id"]
    assert fid.startswith("focus_") and fk["origin_script_id"] == sid
    assert len(fk["script"]["cues"]) == 1
    assert fk["origin_cue_indices"] == [0]

    # resolve_script 能解析内存临时稿（前端 GET /api/scripts/{id} 与 WS 提词均走此函数）
    got = client.get(f"/api/scripts/{fid}")
    assert got.status_code == 200, got.text
    # 临时专练稿绝不能污染持久稿本库列表
    lst = client.get("/api/scripts").json()
    items_list = lst if isinstance(lst, list) else (lst.get("scripts") or lst.get("items") or [])
    ids_in_lib = [x.get("id") for x in items_list]
    assert fid not in ids_in_lib

    # 薄弱句为空时给出明确 reason 而不报错
    fk_none = client.post("/api/training/mastery/focus", json={"script_id": sid, "item_keys": ["999"], "limit": 8}, headers=_h(tok)).json()
    assert fk_none["ok"] is False and fk_none.get("reason")


def test_challenge_save_and_dashboard_growth_fields(ctx):
    client, tdb, ustore, _, _ = ctx
    assert client.post("/api/coach/challenge/save", json={"topic": "AI", "result": {"score": 80}}).status_code in (401, 403)

    tok = _reg(client, "挑战蜕变生")
    r = client.post(
        "/api/coach/challenge/save",
        json={"topic": "怎么看大学生用 AI", "result": {"score": 82, "cpm": 210, "max_pause_s": 2.4, "filler_count": 3, "tag": "条理清晰型", "advice": ["放慢语速"]}},
        headers=_h(tok),
    )
    assert r.status_code == 200 and r.json()["ok"] is True, r.text

    uid = client.get("/api/auth/me", headers=_h(tok)).json()["user"]["id"]
    dash = ustore.dashboard(uid)
    assert "growth" in dash and "qa_summary" in dash
    ch_items = [x for x in dash.get("records", []) if x.get("kind") == "challenge"]
    assert len(ch_items) == 1 and ch_items[0]["detail"]["cpm"] == 210


def test_hint_strategy_replay_experiment_reproducible():
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.evaluation.eval_hint_strategies import run_experiment

    m = run_experiment(max_samples=36, seed=20261225)
    a = m["strategy_A_full_script"]
    b = m["strategy_B_ladder_minimal"]
    assert m["sample_count"] == 36
    assert a["hint_exposure_ratio"] > b["hint_exposure_ratio"] + 30.0
    assert b["student_autonomous_ratio"] > 50.0
    assert "非真人" in m["disclaimer"]
    # 同种子重跑结果完全一致（可复现性）
    m2 = run_experiment(max_samples=36, seed=20261225)
    assert m2["strategy_B_ladder_minimal"] == b

"""v2.0 四大极简场景后端测试（合书考官 / 模拟考官 / 汇报急救 / 60 秒挑战 + 记忆债 + 听写 WS）。

测试纪律：
- 全部使用 tmp_path 临时目录与内存 Dummy 引擎/LLM，绝不加载真实模型、绝不读写正式 data/ 目录；
- 显式断言防剧透与防依赖规则：第一次没过只给钩子词，skeleton 绝不返回。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import coach_templates, exam_coach, speech_clinic
from backend.coach_api import register_coach_routes
from backend.coach_store import CoachStore
from backend.training_store import TrainingStore


class FakeLLM:
    """支持 json_schema 参数的伪 LLM，按场景返回稳定 JSON，验证真实结构化解析链路。"""

    def __init__(self, payload_by_keyword: dict[str, dict] | None = None, fail: bool = False):
        self.payload_by_keyword = payload_by_keyword or {}
        self.fail = fail
        self.calls = []

    async def complete(self, system_prompt, user_prompt, *, timeout_s=30, temperature=0.2, max_tokens=1000, json_mode=True, json_schema=None):
        if self.fail:
            raise RuntimeError("simulated llm offline")
        self.calls.append({"system": system_prompt, "user": user_prompt, "schema": json_schema})
        for kw, payload in self.payload_by_keyword.items():
            if kw in system_prompt or kw in user_prompt:
                return json.dumps(payload, ensure_ascii=False), "fake-qwen", "ollama"
        return json.dumps({"ok": True}, ensure_ascii=False), "fake-qwen", "ollama"


# ------------------------------------------------------------------ 模板与拆点
def test_templates_complete_and_well_formed():
    tpls = coach_templates.get_templates()
    ids = {t["id"] for t in tpls}
    assert {"cs_kaoyan_20", "maogai_must", "english_oral", "report_5min"} <= ids
    cs = next(t for t in tpls if t["id"] == "cs_kaoyan_20")
    assert cs["count"] == 20 and len(cs["items"]) == 20
    for it in cs["items"]:
        assert 4 <= len(it["points"]) <= 6, it["question"]
        assert it["skeleton"] and "→" in it["skeleton"]
    en = next(t for t in tpls if t["id"] == "english_oral")
    assert len(en["items"]) == 8
    assert exam_coach._is_english(en["items"][0]["ref_answer"])


def test_rule_points_4_to_6_and_hook_words():
    text = (
        "死锁产生必须同时满足四个条件：一是互斥条件，资源同一时间只能被一个进程独占使用；"
        "二是占有并等待，进程已持有部分资源的同时还在申请新资源且不释放已有资源；"
        "三是不可剥夺条件，进程占有的资源在使用完之前不能被外力强行抢占；"
        "四是循环等待条件，多个进程之间形成首尾相接的资源请求等待环。"
    )
    pts = exam_coach.rule_points_from_text(text, 4, 6)
    assert 4 <= len(pts) <= 6
    hook = exam_coach.extract_hook_word("互斥条件（资源独占）")
    assert hook == "互斥"
    hook2 = exam_coach.extract_hook_word("循环等待条件")
    assert 2 <= len(hook2) <= 4
    assert len(exam_coach.extract_hook_word("Mutual Exclusion condition")) > 0


def test_quiz_anti_spoiler_and_progressive_skeleton():
    item = next(t["items"][0] for t in coach_templates.get_templates() if t["id"] == "cs_kaoyan_20")
    full_ans = item["ref_answer"]
    # 1) 全答对：passed，不展示骨架
    r1 = exam_coach.evaluate_quiz_attempt(item, full_ans, attempt=1)
    assert r1["status"] == "passed"
    assert r1["skeleton"] == ""
    assert r1["hit_count"] >= 3

    # 2) 第一次只说对一点点：retry，只给 1 个钩子词，skeleton 必须为空且所有响应文本不含骨架
    partial_ans = "死锁就是资源被独占，只能一个进程使用。"
    r2 = exam_coach.evaluate_quiz_attempt(item, partial_ans, attempt=1)
    assert r2["status"] == "retry"
    assert r2["hook"]
    assert len(r2["hook"]) <= 4
    assert r2["skeleton"] == ""
    assert item["skeleton"] not in json.dumps(r2, ensure_ascii=False)
    # 未命中的得分点原文绝不直接返回（hit_points 只包含命中的）
    for hp in r2["hit_points"]:
        assert hp in item["points"]

    # 3) 第二次补充仍失败：wrong，给骨架
    r3 = exam_coach.evaluate_quiz_attempt(item, partial_ans, attempt=2)
    assert r3["status"] == "wrong"
    assert r3["skeleton"] == item["skeleton"]

    # 4) give_up 直接给骨架
    r4 = exam_coach.evaluate_quiz_attempt(item, "", attempt=1, give_up=True)
    assert r4["status"] == "wrong" and r4["skeleton"]


def test_meaning_cover_allows_paraphrase_order():
    points = ["互斥条件（资源独占）", "占有并等待", "不可剥夺", "循环等待"]
    # 乱序、换说法但核心字都在
    ans = "首先资源不能被强行走必须等进程自己用完也就是不可剥夺，还有资源只能独占互斥使用，然后拿着已有的还等新的属于占有并等待，最后大家互相等形成循环等待。"
    judged = exam_coach.judge_points(points, ans, semantic=None)
    assert sum(1 for r in judged if r["hit"]) >= 4


def test_parse_source_variants_and_build_deck_rule():
    text_a = "1. 什么是死锁？\n答：资源被独占且互相等待。\n2. 什么是进程？\n答：资源分配的基本单位，有独立地址空间。"
    items_a = exam_coach.parse_source_items(text_a)
    assert len(items_a) == 2
    assert items_a[0]["question"].startswith("什么是死锁")
    assert "资源被独占" in items_a[0]["ref_answer"]

    text_b = "实践是认识的来源。实践是认识发展的动力。实践是检验真理的唯一标准。认识对实践有反作用。正确的理论指导实践取得成功。错误的认识导致实践失败。"
    items_b = exam_coach.parse_source_items(text_b)
    assert len(items_b) >= 1

    import asyncio
    deck = asyncio.run(exam_coach.build_quiz_deck(None, text_a, use_llm=False))
    assert len(deck["items"]) == 2
    assert deck["provider"] == "rule"
    assert len(deck["items"][0]["points"]) >= 2


def test_llm_refine_deck_json_schema_path():
    fake = FakeLLM({
        "命题阅卷专家": {
            "items": [
                {"index": 0, "question": "简述 TCP 三次握手过程？", "points": ["SYN 请求", "SYN+ACK 确认", "ACK 建立"], "skeleton": "SYN → SYN+ACK → ACK"},
            ]
        }
    })
    import asyncio
    deck = asyncio.run(exam_coach.build_quiz_deck(fake, "1. TCP握手？\n答：客户端发SYN，服务端回SYN加ACK，客户端再回ACK完成连接建立。" * 2, use_llm=True))
    assert fake.calls, "应该调用了 LLM"
    assert deck["provider"] in ("qwen", "qwen+rule")


# ------------------------------------------------------------------ 汇报急救与 60 秒挑战
def test_fillers_non_overlap_and_clinic_report():
    f = speech_clinic.find_fillers("然后我们去，就是说然后这个然后，嗯。", 60)
    # “然后”出现 3 次（含“然后然后”中记录但互不重叠），“就是说”1 次，“就是”不重复计算“就是说”里的
    assert f["total"] >= 4
    by_word = {i["word"]: i["count"] for i in f["items"]}
    assert by_word.get("就是说") == 1
    assert by_word.get("就是", 0) == 0
    assert all("label" in t for it in f["items"] for t in it["times"])

    script = coach_templates.REPORT_TEMPLATE_TEXT
    segs = []
    # 构造前 120 秒正常语速（约 180 字/分），后段超速，外加一段卡壳慢速
    for i in range(8):
        t = i * 15.0
        txt = ("各位老师今天我们来讲这个智能系统的设计与实现方案，然后它可以帮助我们解决背诵的问题。" if i != 5 else "嗯。那个。就是。")
        if i in (2, 3):
            txt = (
                "这一段专门用来模拟上台时语速过快像赶火车一样的语速表现，"
                "所以我们故意在这个句子里面放进大量连贯的字词信息让窗口统计出来的每分钟字数超过警戒线水平。"
            )
        segs.append({"text": txt, "start_s": t, "end_s": t + 12.0})
    rep = speech_clinic.analyze_clinic(script, segs, duration_s=360.0, target_s=300.0)
    assert rep["over_ratio"] > 0.19
    assert rep["time_level"] == "danger"
    assert "超时" in rep["time_verdict"]
    assert rep["fillers"]["total"] > 0
    assert any(a["kind"] == "fast" for a in rep["rate_alerts"])
    assert 0 <= rep["score"] <= 100

    import asyncio
    comp = asyncio.run(speech_clinic.compress_script(None, script, target_s=300.0, actual_s=360.0, use_llm=False))
    assert comp["provider"] == "rule" and comp["fallback"] is True
    assert comp["target_label"] == "4:40"  # 300 秒目标留 20 秒缓冲 = 280 秒 = 4分40秒
    assert len(comp["keywords"]) == 5
    assert comp["compressed_script"]


def test_challenge_scoring_and_roast_tags():
    # 流畅有逻辑的 60 秒
    good_text = (
        "我觉得大学生用 AI 写作业是一把双刃剑。首先，它确实能帮我们快速查资料、解释难懂的概念，比如看不懂的代码报错，问它一下就明白了。"
        "但是，如果我们完全依赖它替自己写作业，就会失去独立思考的能力。因为知识只有经过自己的大脑加工，才能真正记住。"
        "所以我的建议是，把 AI 当成学习助手而不是代写工具，用完之后一定要自己复述一遍思路。总之，善用工具而不是被工具支配。"
    )
    good = speech_clinic.evaluate_challenge("AI 写作业", good_text, 58.0, max_pause_s=1.2, pause_count=1)
    bad = speech_clinic.evaluate_challenge(
        "AI 写作业",
        "然后那个然后我觉得吧，然后 AI 挺好的，然后嗯然后那个，就是就是，然后就这样吧然后。",
        45.0, max_pause_s=8.5, pause_count=5,
    )
    assert good["score"] > bad["score"]
    assert good["score"] <= 98 and good["score"] >= 75
    assert len(good["logic_categories"]) >= 2
    assert bad["tag"] and "敢不敢测测" in bad["share_text"]
    assert "我在 X EarWhisper 口才挑战拿到" in bad["share_text"]
    assert bad["max_pause_s"] == 8.5


# ------------------------------------------------------------------ 存储与艾宾浩斯队列
def test_coach_store_ebbinghaus_and_memory_debt(tmp_path: Path):
    tdb = TrainingStore(tmp_path / "training.db")
    store = CoachStore(tdb)
    items = [
        {"question": "简述死锁四个条件", "points": ["互斥", "占有并等待", "不可剥夺", "循环等待"], "skeleton": "互斥→等待→不夺→循环"},
        {"question": "什么是进程", "points": ["资源分配单位", "独立地址空间"], "skeleton": "资源分配→独立空间"},
        {"question": "什么是线程", "points": ["调度单位"], "skeleton": "调度单位"},
    ]
    ids = store.register_deck_items("d1", "测试题库", items)
    assert len(ids) == 3

    # 全部未测时：记忆债为 0（未测新题不算欠债）
    debt0 = store.memory_debt_summary()
    assert debt0["due_count"] == 0 and debt0["has_history"] is False

    # 第 1 题独立通过 → mastered，1 天后复习，不算到期
    m1 = store.record_attempt(ids[0], "passed", 95, hint_used=False)
    assert m1["status"] == "mastered" and m1["mastery"] >= 75
    assert 86000 < m1["next_review_at"] - time.time() <= 86450

    # 第 2 题第一次答错 → wrong，10 分钟后到期（错题本 +1）
    m2 = store.record_attempt(ids[1], "wrong", 30, hint_used=False)
    assert m2["status"] == "wrong"
    assert 540 <= m2["next_review_at"] - time.time() <= 605

    # 第 3 题靠钩子才过 → learning（不算稳过），约 12 小时后抽查
    m3 = store.record_attempt(ids[2], "passed", 82, hint_used=True)
    assert m3["status"] == "learning"
    assert 40000 < m3["next_review_at"] - time.time() <= 43260

    debt = store.memory_debt_summary()
    assert debt["wrong_count"] == 1
    assert debt["tracked_questions"] == 3
    # 把第 1 题也手动改成已到期验证 due_count
    with store._lock:
        store._conn.execute("UPDATE coach_quiz_items SET next_review_at=? WHERE item_id=?", (time.time() - 10, ids[0]))
        store._conn.commit()
    debt2 = store.memory_debt_summary()
    assert debt2["due_count"] == 1  # ids[1] 10 分钟后才到期，此时只有手动过期的 ids[0] 计入到期债
    with store._lock:
        store._conn.execute("UPDATE coach_quiz_items SET next_review_at=? WHERE item_id=?", (time.time() - 5, ids[1]))
        store._conn.commit()
    debt3 = store.memory_debt_summary()
    assert debt3["due_count"] == 2 and debt3["estimated_minutes"] >= 1
    assert "快忘光的题" in debt3["headline"]
    assert len(debt3["rings"]) == 3
    assert {r["color"] for r in debt3["rings"]} >= {"red"}

    # 问答资产写入与去重
    store.record_qa_asset("为什么 TCP 要三次握手？", ["SYN", "ACK"], source="interview_weak")
    store.record_qa_asset("为什么 TCP 要三次握手？", ["SYN", "ACK"], source="interview_weak")
    with tdb._lock:
        cnt = tdb._conn.execute("SELECT COUNT(*) AS c FROM qa_items WHERE question_text=?", ("为什么 TCP 要三次握手？",)).fetchone()["c"]
    assert cnt == 1
    tdb.close()


def test_store_progress_categories_add_up(tmp_path: Path):
    tdb = TrainingStore(tmp_path / "training.db")
    store = CoachStore(tdb)
    items = [
        {"question": f"题目{i}", "points": ["a", "b"], "skeleton": "a→b"}
        for i in range(5)
    ]
    ids = store.register_deck_items("dprog", "进度题库", items)
    store.record_attempt(ids[0], "passed", 90, False)
    store.record_attempt(ids[1], "wrong", 30, False)
    store.record_attempt(ids[2], "passed", 75, True)
    p = store.deck_progress("dprog")
    assert p == {"total": 5, "mastered": 1, "unstable": 2, "untouched": 2}
    tdb.close()


# ------------------------------------------------------------------ 模拟考官面试
def test_interview_rule_fallback_full_flow(tmp_path: Path):
    tdb = TrainingStore(tmp_path / "training.db")
    store = CoachStore(tdb)
    eng = exam_coach.InterviewEngine()
    st = eng.start(material="做过一个离线语音识别提词器项目，负责后端与算法。", persona="strict", total_turns=3)
    assert st["turn"] == 1 and st["question"]

    import asyncio
    r1 = asyncio.run(eng.submit_turn(None, st["session_id"], "嗯。我叫张三，做了个项目。", 5.0, 2))
    assert r1["done"] is False and r1["next_question"] != st["question"]
    assert r1["provider"] == "rule"
    # 答得极差进入 is_weak
    assert r1["is_weak"] is True
    # 写入问答资产
    store.record_qa_asset(st["question"], ["背景", "结果"], source="interview_weak")

    r2 = asyncio.run(eng.submit_turn(None, st["session_id"], "我主要负责后端流式语音识别管道的优化，把延迟从三秒降到了五百毫秒，并且设计了断句算法和异常重连机制，最后系统测试稳定运行。", 45.0, 1))
    assert r2["done"] is False and r2["next_question"]

    r3 = asyncio.run(eng.submit_turn(None, st["session_id"], "最大的困难是嘈杂环境下的误触发问题，我们通过声纹门控和多特征投票机制把误报率降低了很多，后续还打算引入更多测试数据。", 38.0, 0))
    assert r3["done"] is True and isinstance(r3["report"], dict)
    rep = r3["report"]
    assert rep["grade"] in ("A", "B", "C", "D")
    assert len(rep["dangerous_questions"]) == 3
    assert rep["turns"][0]["question"] == st["question"]
    tdb.close()


def test_interview_with_fake_llm():
    fake = FakeLLM({
        "考官": {
            "comment": "你只说了项目名字，没说清你解决了什么具体问题，缺乏说服力。",
            "score": 52,
            "strengths": ["敢开口"],
            "risks": ["缺少量化数据", "个人贡献模糊"],
            "reference_answer": "用背景-难点-行动-结果结构展开，给出具体指标。",
            "next_question": "你刚才说负责算法优化，具体用了什么算法把延迟降下来的？",
            "next_points": ["具体算法名", "优化原理", "对比指标"],
        }
    })
    eng = exam_coach.InterviewEngine()
    st = eng.start("我做过语音识别项目", "stress", 2)
    import asyncio
    r1 = asyncio.run(eng.submit_turn(fake, st["session_id"], "我做了语音识别算法的优化工作，主要是提升识别速度和准确率。", 12.0, 3))
    assert r1["provider"] == "qwen"
    assert r1["turn_score"] == 52
    assert "具体用了什么算法" in r1["next_question"]


# ------------------------------------------------------------------ HTTP API + WebSocket 集成测试（干净独立 app）
class DummyAsrEngine:
    """模拟流式 ASR + Paraformer refine，用于验证 WS 听写协议（音频流→partial→final 精修）。"""

    def new_stream(self, lang: str = "zh"):
        return {"chunks": 0}

    def accept_and_decode(self, stream, samples, lang="zh"):
        stream["chunks"] += 1
        return f"流式片段{stream['chunks']}", False

    def refine(self, audio, fallback="", lang="zh"):
        # Paraformer 精修返回干净高质量文本
        return "精修后的高质量作答文本"


@pytest.fixture()
def v2_client(tmp_path: Path):
    app = FastAPI()
    tdb = TrainingStore(tmp_path / "training.db")
    app.state.training_db = tdb
    app.state.llm = None
    app.state.engine = DummyAsrEngine()
    app.state.semantic = None
    register_coach_routes(app)
    with TestClient(app) as client:
        yield client
    tdb.close()


def test_v2_http_apis_end_to_end(v2_client: TestClient):
    # 1) 模板列表 & 一键建题库
    tpls = v2_client.get("/api/coach/templates").json()["templates"]
    assert len(tpls) >= 4
    r_deck = v2_client.post("/api/coach/quiz/deck", json={"template_id": "cs_kaoyan_20", "use_llm": False})
    assert r_deck.status_code == 200
    deck = r_deck.json()
    assert deck["deck_id"] == "tpl_cs_kaoyan_20"
    assert len(deck["items"]) == 20
    item0 = deck["items"][0]

    # 2) 第一次作答只给一个钩子不露骨架
    r_ev1 = v2_client.post("/api/coach/quiz/evaluate", json={
        "deck_id": deck["deck_id"], "item_index": 0, "item_id": item0["item_id"],
        "answer_text": "只能一个进程用的互斥资源", "attempt": 1,
    })
    d1 = r_ev1.json()
    assert d1["status"] == "retry" and d1["skeleton"] == "" and d1["hook"]

    # 3) 补充作答带 hint_used=True：通过后 status 为 learning（记忆防依赖），而非 mastered
    r_ev2 = v2_client.post("/api/coach/quiz/evaluate", json={
        "deck_id": deck["deck_id"], "item_index": 0, "item_id": item0["item_id"],
        "answer_text": item0["ref_answer"], "attempt": 2, "hint_used": True,
    })
    d2 = r_ev2.json()
    assert d2["status"] == "passed"
    assert d2["memory"]["status"] == "learning"

    # 4) 第二题答错进错题本 + 写入押题问答资产
    item1 = deck["items"][1]
    r_ev3 = v2_client.post("/api/coach/quiz/evaluate", json={
        "item_id": item1["item_id"], "answer_text": "不知道", "attempt": 2,
    })
    assert r_ev3.json()["status"] == "wrong"

    # 5) 记忆债与错题本查询 & 按 ID 组卷
    debt = v2_client.get("/api/coach/memory/debt").json()
    assert debt["wrong_count"] == 1 and debt["tracked_questions"] == 2
    wrong = v2_client.get("/api/coach/wrong-book", params={"deck_id": deck["deck_id"]}).json()
    assert wrong["count"] == 1
    by_ids = v2_client.get("/api/coach/quiz/items", params={"ids": debt["wrong_item_ids"][0]}).json()
    assert by_ids["count"] == 1 and by_ids["items"][0]["item_id"] == item1["item_id"]

    # 6) 汇报急救与压稿
    rc = v2_client.post("/api/coach/clinic/analyze", json={
        "script_text": coach_templates.REPORT_TEMPLATE_TEXT,
        "segments": [{"text": "然后今天我们来讲这个项目，然后效果不错。", "start_s": 0, "end_s": 5}],
        "duration_s": 330.0, "target_s": 300.0,
    })
    assert rc.status_code == 200 and rc.json()["duration_label"] == "5:30"
    rc2 = v2_client.post("/api/coach/clinic/compress", json={"script_text": coach_templates.REPORT_TEMPLATE_TEXT, "target_s": 300.0})
    assert rc2.status_code == 200 and rc2.json()["target_label"] == "4:40"

    # 7) 60 秒挑战
    topics = v2_client.get("/api/coach/challenge/topics").json()["topics"]
    assert len(topics) >= 5
    ch = v2_client.post("/api/coach/challenge/evaluate", json={
        "topic": topics[0], "transcript": "首先我觉得有好处，因为它能提高效率，比如查资料。但是也要小心依赖，所以要用好工具。", "duration_s": 58.0, "max_pause_s": 2.0,
    }).json()
    assert 0 < ch["score"] <= 98 and ch["share_text"]

    # 8) 模拟考官面试全流程（3 轮，第 3 轮直接出报告并写入问答资产）
    s0 = v2_client.post("/api/coach/interview/start", json={"material": "离线耳返教练项目", "persona": "strict", "total_turns": 3}).json()
    sid = s0["session_id"]
    ans_list = [
        "嗯，我叫李明，做过一个项目。",
        "我负责语音识别后端的并发管道与回声消除模块，通过把推理放到独立线程池让实时帧率提高了三倍。",
        "难点是多人说话时声纹混淆导致误触发，我加了说话人嵌入向量相似度门控和重叠语音检测，把误报压低了百分之六十。",
    ]
    for i, a in enumerate(ans_list):
        resp = v2_client.post("/api/coach/interview/turn", json={"session_id": sid, "answer_text": a, "duration_s": 35.0, "filler_count": 1 if i == 0 else 0})
        assert resp.status_code == 200
        body = resp.json()
        if i < 2:
            assert body["done"] is False
        else:
            assert body["done"] is True and body["report"]["saved_id"]


def test_v2_dictate_websocket(v2_client: TestClient):
    with v2_client.websocket_connect("/ws/coach-dictate") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "ready"

        # push 模式：begin → 发音频帧 → 收到 partial → end 收到 refine 精修 final
        ws.send_json({"type": "begin", "mode": "push", "lang": "zh"})
        assert ws.receive_json()["type"] == "begun"
        chunk = np.ones(640, dtype=np.int16) * 2000  # 40ms 非静音
        for _ in range(30):  # 1.2 秒音频
            ws.send_bytes(chunk.tobytes())
        # 把服务端排队的 partial 消息收掉（不阻塞：基于 len 计数）
        got_partial = False
        for _ in range(30):
            msg = ws.receive_json()
            if msg["type"] == "partial":
                got_partial = True
                break
        assert got_partial
        ws.send_json({"type": "end"})
        final = {}
        for _ in range(60):
            msg = ws.receive_json()
            if msg["type"] == "final":
                final = msg
                break
        assert final.get("type") == "final"
        assert final["text"] == "精修后的高质量作答文本"

        # 60 秒挑战连续模式：begin continuous 后持续发静音，验证流式 partial 不报错
        ws.send_json({"type": "begin", "mode": "continuous", "lang": "zh"})
        for _ in range(20):
            if ws.receive_json().get("type") == "begun":
                break
        for _ in range(5):
            ws.send_bytes(chunk.tobytes())
        ws.send_json({"type": "end"})
        final2 = {}
        for _ in range(60):
            msg = ws.receive_json()
            if msg["type"] == "final":
                final2 = msg
                break
        assert final2.get("type") == "final"


# ------------------------------------------------------------------ v2.0.0 打磨回归测试
def test_hook_words_never_cut_half_words_across_builtin_decks():
    from backend import coach_templates

    assert exam_coach.extract_hook_word("占有并等待") == "占有"
    assert exam_coach.extract_hook_word("循环等待条件") == "循环等待"
    assert exam_coach.extract_hook_word("不可剥夺（不可抢占）") == "不可剥夺"

    for tpl in coach_templates.get_templates():
        for it in (tpl.get("items") or []):
            for p in it.get("points", []):
                h = exam_coach.extract_hook_word(p)
                assert h and h.strip() == h, (p, h)
                is_pure_zh = all("\u4e00" <= ch <= "\u9fff" for ch in h)
                if is_pure_zh:
                    assert len(h) <= 4, (p, h)
                    assert h[0] not in ("有", "的", "了", "和", "与", "及", "或"), (p, h)
                    assert h[-1] not in ("的", "了", "并", "和", "与", "及", "或"), (p, h)
                    assert not any(ch in h for ch in "的了并和与及或"), (p, h)
                    assert h not in ("优点", "定义", "成因"), (p, h)
                else:
                    # 英文或混合钩子不能从英文单词中间腰斩（如 cket / able）
                    assert "cket" not in h or "Socket" in h, (p, h)


def test_clinic_timeout_threshold_and_zero_rate_wording():
    # 5 分钟目标讲 340 秒（超时 13.3%，>10% 红线）应判为超时危险，不再写「轻微超时」
    segs = [{"text": "这一段是汇报内容然后继续讲下去", "start_s": i * 34.0, "end_s": i * 34.0 + 20.0} for i in range(10)]
    rep = speech_clinic.analyze_clinic("", segs, 340.0, 300.0)
    assert rep["time_level"] == "danger"
    assert "大概率" in rep["time_verdict"] and "轻微" not in rep["time_verdict"]

    # 极低语速/长时间静音窗口提示「几乎没听到声音」而不是「跌到 0 字/分」
    long_segs = [
        {"text": "大家好今天我们汇报一个很长的题目然后要讲很多内容希望大家喜欢", "start_s": 0.0, "end_s": 10.0},
        {"text": "啊", "start_s": 30.0, "end_s": 31.0},
        {"text": "嗯", "start_s": 55.0, "end_s": 56.0},
    ]
    rep2 = speech_clinic.analyze_clinic("", long_segs, 80.0, 60.0)
    for a in rep2["rate_alerts"]:
        assert "跌到 0 字" not in a["message"]


def test_compress_prefers_qwen_in_golden_band(monkeypatch):
    import asyncio

    # 构造约 1100 汉字的 Qwen 稿，落在 5 分钟预留缓冲后 1120 字目标的黄金区间（0.82~1.15）内
    unit = "我们设计了多证据融合的流式语音跟踪算法，结合拼音相似度与句边界停顿决策，只在检测到卡壳后输出未读内容，保证提示不提前不重复。"
    qwen_text = unit * 18  # 约 1180 字
    qwen_text2 = qwen_text  # 不触发二次扩写

    async def fake_cws(llm, sys_p, usr_p, **kw):
        return json.dumps({
            "compressed_script": qwen_text2,
            "keywords": ["语音跟踪", "卡壳检测", "拼音对齐", "延迟优化", "语义兜底"],
            "cut_summary": "已保留核心算法与实验结论，删减重复铺垫",
        }, ensure_ascii=False), "qwen2.5:3b", "ollama"

    monkeypatch.setattr(speech_clinic, "complete_with_schema", fake_cws)
    script_src = unit * 50
    res = asyncio.run(speech_clinic.compress_script(object(), script_src, target_s=300.0, use_llm=True))
    assert res["provider"] == "qwen" and res["fallback"] is False
    assert res["compressed_script"] == qwen_text2
    assert "（已按目标" not in res["cut_summary"]
    assert res["cut_summary"].count("（") == res["cut_summary"].count("）")

    # Qwen 稿严重偏离（只有 80 字）→ 退回规则精准配平稿，cut_summary 不出现括号套括号
    async def fake_short(llm, sys_p, usr_p, **kw):
        return json.dumps({
            "compressed_script": "短稿只有八十来个字远远不够讲满五分钟啊。" * 3,
            "keywords": ["短"],
            "cut_summary": "精简稿",
        }, ensure_ascii=False), "qwen2.5:3b", "ollama"

    monkeypatch.setattr(speech_clinic, "complete_with_schema", fake_short)
    res2 = asyncio.run(speech_clinic.compress_script(object(), script_src, target_s=300.0, use_llm=True))
    assert res2["fallback"] is True
    assert "（" not in res2["cut_summary"] or res2["cut_summary"].count("（") == 1

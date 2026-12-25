"""演讲实训场景后端测试（模拟考官面试 / 汇报急救 / 60 秒挑战 + 实时自由听写 WS）。

测试纪律：
- 全部使用 tmp_path 临时目录与内存 Dummy 引擎/LLM，绝不加载真实模型、绝不读写正式 data/ 目录；
- 已下线的「期末合书刷题 / 记忆债 / 错题本 / 题库模板」HTTP 接口一律断言 404。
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


def test_meaning_cover_allows_paraphrase_order():
    points = ["互斥条件（资源独占）", "占有并等待", "不可剥夺", "循环等待"]
    # 乱序、换说法但核心字都在
    ans = "首先资源不能被强行走必须等进程自己用完也就是不可剥夺，还有资源只能独占互斥使用，然后拿着已有的还等新的属于占有并等待，最后大家互相等形成循环等待。"
    judged = exam_coach.judge_points(points, ans, semantic=None)
    assert sum(1 for r in judged if r["hit"]) >= 4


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


def test_removed_quiz_and_memory_routes_return_404(v2_client: TestClient):
    assert v2_client.get('/api/coach/templates').status_code == 404
    assert v2_client.get('/api/coach/templates/cs_kaoyan_20').status_code == 404
    assert v2_client.post('/api/coach/quiz/deck', json={'template_id': 'cs_kaoyan_20'}).status_code == 404
    assert v2_client.get('/api/coach/quiz/items').status_code == 404
    assert v2_client.post('/api/coach/quiz/preview', json={}).status_code == 404
    assert v2_client.post('/api/coach/quiz/evaluate', json={}).status_code == 404
    assert v2_client.get('/api/coach/memory/debt').status_code == 404
    assert v2_client.get('/api/coach/wrong-book').status_code == 404


def test_interview_clinic_challenge_http_end_to_end(v2_client: TestClient):
    # 汇报急救与压稿
    rc = v2_client.post("/api/coach/clinic/analyze", json={
        "script_text": coach_templates.REPORT_TEMPLATE_TEXT,
        "segments": [{"text": "然后今天我们来讲这个项目，然后效果不错。", "start_s": 0, "end_s": 5}],
        "duration_s": 330.0, "target_s": 300.0,
    })
    assert rc.status_code == 200 and rc.json()["duration_label"] == "5:30"
    rc2 = v2_client.post("/api/coach/clinic/compress", json={"script_text": coach_templates.REPORT_TEMPLATE_TEXT, "target_s": 300.0})
    assert rc2.status_code == 200 and rc2.json()["target_label"] == "4:40"

    # 60 秒挑战
    topics = v2_client.get("/api/coach/challenge/topics").json()["topics"]
    assert len(topics) >= 5
    ch = v2_client.post("/api/coach/challenge/evaluate", json={
        "topic": topics[0], "transcript": "首先我觉得有好处，因为它能提高效率，比如查资料。但是也要小心依赖，所以要用好工具。", "duration_s": 58.0, "max_pause_s": 2.0,
    }).json()
    assert 0 < ch["score"] <= 98 and ch["share_text"]

    # 模拟考官面试全流程（3 轮，第 3 轮直接出报告并写入问答资产）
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

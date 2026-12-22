"""答辩问答助听（backend/qa_assist.py）测试：题型/关键词/稿本依据/流式收句/主讲人跳过/LLM 压缩。"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from backend.qa_assist import (
    QAAssistant,
    apply_llm_fallback,
    apply_llm_refinement,
    build_hint_card,
    classify_question,
    extract_keywords,
    extract_script_terms,
    find_script_evidence,
    looks_like_question,
)
from backend.script_model import build_script


SAMPLE_TEXT = (
    "大家好，我叫张三。我的课题是耳语提词系统，采用流式语音识别和语义对齐。"
    "系统包含声纹门控、热词偏置和耳返语音提醒三个模块。"
    "我们做了消融实验，对比了基线和完整模型，准确率提升了12%，参数量为18M。"
    "创新点是双速识别与闲时预取。"
    "不足之处是嘈杂环境鲁棒性不够，下一步会优化麦克风阵列。"
)


def make_script():
    return build_script(SAMPLE_TEXT, title="耳语提词系统答辩", scene="答辩")


def test_question_detection_and_classification():
    assert looks_like_question("你的消融实验为什么没有和模型B对比？")
    assert looks_like_question("请解释一下声纹门控的作用")
    assert not looks_like_question("嗯，好的。")
    assert not looks_like_question("今天天气不错。")

    cls = classify_question("你的消融实验只做了模块A，为什么没有和模型B对比？参数量是多少？")
    assert cls["type"] == "experiment"
    assert cls["label"] == "实验与数据"
    assert "参数量" in cls["cues"] or "消融" in cls["cues"]
    assert cls["skeleton"]

    assert classify_question("这个系统的创新点是什么？")["type"] == "innovation"
    assert classify_question("为什么选用流式识别而不用离线识别？")["type"] == "method"
    assert classify_question("嘈杂环境下的局限怎么改进？")["type"] == "limitation"
    assert classify_question("这项工作的工作量是多少，你负责哪部分？")["type"] == "workload"
    assert classify_question("听起来不错，继续吧。")["type"] == "general"


def test_terms_keywords_and_evidence():
    script = make_script()
    terms = extract_script_terms(script)
    assert any("消融实验" in t for t in terms)
    assert any("参数量" in t for t in terms)
    assert any("声纹门控" in t for t in terms)

    q = "你的消融实验只做了模块A，为什么没有和模型B对比？参数量是多少？"
    kws = extract_keywords(q, terms, ["消融", "参数量"])
    assert "消融实验" in kws
    assert "参数量" in kws
    # 更完整的词应替换短碎片
    assert "数量" not in kws

    ev = find_script_evidence(q, kws, script)
    assert ev
    assert ev[0]["cue_number"] == 4
    assert "消融实验" in ev[0]["text"]


def test_build_hint_card_rule_fields_and_missing_evidence():
    script = make_script()
    terms = extract_script_terms(script)
    card = build_hint_card(
        "你的消融实验只做了模块A，为什么没有和模型B对比？参数量是多少？",
        script, terms, card_id="qa_test", created_at=1000.0,
    )
    assert card["id"] == "qa_test"
    assert card["question_type"] == "experiment"
    assert card["type_label"] == "实验与数据"
    assert card["keywords"]
    assert card["points"]
    assert any("消融实验" in p for p in card["points"])
    assert any("12%" in p for p in card["points"])
    assert any("18M" in p for p in card["points"])
    assert card["evidence"][0]["cue_number"] == 4
    assert "回答要点" in card["spoken"]
    assert "消融实验" in card["spoken"] and "12%" in card["spoken"]
    assert "思路：" not in card["spoken"] and "关键词：" not in card["spoken"]
    assert "消融实验" in card["detailed_answer"] and "18M" in card["detailed_answer"]
    assert card["llm_used"] is False
    assert card["audio_url"] is None

    # 稿本没有覆盖的问题：不编造依据
    miss = build_hint_card("这项工作的工作量是多少，你负责哪部分？", script, terms)
    assert miss["question_type"] == "workload"
    assert miss["evidence"] == []
    assert any("稿本未提及" in p for p in miss["points"])
    assert "别编造" in miss["spoken"]
    assert "稿本" in miss["detailed_answer"]

    # 英文问题：英文关键点、详细回答与播报
    en_text = "The system uses streaming speech recognition and semantic alignment. We compare our model with a baseline and report accuracy and latency."
    en_script = build_script(en_text, title="English defense", scene="答辩")
    en_card = build_hint_card("Why did you use this model instead of the baseline, and what is the latency?", en_script)
    assert en_card["type_label"]
    assert en_card["points"]
    assert en_card["detailed_answer"]
    assert "Key points" in en_card["spoken"]


def test_project_qa_library_imported_and_gives_correct_hints():
    """v1.6.5 项目问答库：内置样例可用、每条问题都能命中对应答案，并与已知事实一致。"""
    from backend.project_qa import PROJECT_QA_PAIRS, project_qa_script_text
    from backend.script_model import SAMPLE_SCRIPTS
    from backend.storage import sample_list

    assert any(s["id"] == "sample-project-qa" for s in SAMPLE_SCRIPTS)
    assert any(s["id"] == "sample-project-qa" for s in sample_list())

    script = build_script(project_qa_script_text(), title="答辩 · 项目问答库", scene="答辩")
    terms = extract_script_terms(script)
    for i, item in enumerate(PROJECT_QA_PAIRS):
        card = build_hint_card(str(item["question"]), script, terms)
        paras = {
            cue.paragraph
            for ev in card["evidence"]
            for cue in script.cues
            if cue.index == ev["cue_index"]
        }
        assert i in paras, f"Q{i + 1} 命中错误段落：{item['question']} -> {paras}"
        assert card["spoken"].startswith("回答要点：")
        assert "思路：" not in card["spoken"] and "关键词：" not in card["spoken"]
        assert str(item["answer"])[:12] in card["detailed_answer"]

    cards = [build_hint_card(str(item["question"]), script, terms) for item in PROJECT_QA_PAIRS]
    assert "五层离线架构" in cards[4]["spoken"] and "采集交互层" in cards[4]["spoken"]
    assert all(name in cards[5]["spoken"] for name in ("声学前端门控", "双语流式识别", "讲稿模糊对齐", "提词与耳返播报", "答辩问答助听"))
    for module_q in ("系统包含哪些模块？", "你的系统由哪几个模块组成？", "系统吧包含哪些模块"):
        module_card = build_hint_card(module_q, script, terms)
        assert "五个功能模块" in module_card["spoken"] and "声学前端门控" in module_card["spoken"]
        assert "答辩问答助听" in module_card["spoken"]
    interrupt_card = build_hint_card("什么叫开口即打断", script, terms)
    assert "耳机正在播放耳语提示音" in interrupt_card["detailed_answer"]
    assert "40ms" not in interrupt_card["spoken"]
    assert "260ms" in cards[10]["spoken"] and "260ms" in cards[10]["detailed_answer"]
    assert "WH_KEYBOARD_LL" in cards[17]["spoken"] and "RegisterHotKey" in cards[17]["spoken"]
    assert "0.75" in cards[25]["detailed_answer"] and "耳返短句" in cards[25]["spoken"]


def test_hint_card_gives_concrete_answer_and_detail():
    """耳返必须直接播报具体答案；模块问题不能被流程描述冒答。"""
    from backend.script_model import SAMPLE_SCRIPTS

    # 内置开场陈述没有写模块组成：必须明确提示未提及，不能用“做了提词系统/实时判断”等流程句代替
    data = next(x for x in SAMPLE_SCRIPTS if x["id"] == "sample-defense")
    sample = build_script(data["text"], title=data["title"], scene=data["scene"])
    sample_terms = extract_script_terms(sample)
    missing = build_hint_card("请你介绍一下你的课题和系统包含哪些模块？", sample, sample_terms)
    assert missing["evidence"] == []
    assert any("模块组成" in p for p in missing["points"])
    assert "稿本未提及模块组成" in missing["spoken"]
    assert "只用耳朵听" not in missing["spoken"]
    assert "实时判断你讲到了哪里" not in missing["spoken"]
    assert "只用耳朵听的提词系统" not in missing["detailed_answer"]

    # 稿本写明三个模块时：直接给模块答案，不混入课题/流程描述
    custom = build_script(
        "大家好，我叫张三。我的课题是耳语提词系统，采用流式语音识别和语义对齐。"
        "系统包含声纹门控、热词偏置和耳返语音提醒三个模块。"
        "我们做了消融实验，对比了基线和完整模型，准确率提升了12%，参数量为18M。",
        title="答辩问答", scene="答辩",
    )
    terms = extract_script_terms(custom)
    card = build_hint_card("请你介绍一下你的课题和系统包含哪些模块？", custom, terms)
    assert [c["cue_number"] for c in card["evidence"]] == [3]
    assert card["points"] == ["系统包含声纹门控、热词偏置和耳返语音提醒三个模块"]
    assert "回答要点" in card["spoken"]
    assert "声纹门控" in card["spoken"] and "热词偏置" in card["spoken"] and "耳返语音提醒" in card["spoken"]
    assert "思路：" not in card["spoken"] and "关键词：" not in card["spoken"]
    assert not card["points"][0].startswith("我的课题")
    assert "只用耳朵听" not in card["detailed_answer"]

    # 多个依据合并时，详细回答也给出完整数据
    exp = build_hint_card("你们做了哪些实验，准确率提升了多少，参数量是多少？", custom)
    assert "消融实验" in exp["spoken"] and "18M" in exp["spoken"]
    assert "12%" in exp["detailed_answer"]


def test_apply_llm_fallback_marks_model_supplement():
    card = build_hint_card("这个项目的经费预算是多少？", make_script())
    assert card["evidence"] == []
    raw = "{\"keywords\":[\"预算\"],\"points\":[\"说明预算口径\",\"按模块优先级分配\"],\"detailed_answer\":\"说明预算口径和分配原则，具体金额以项目实际为准。\",\"spoken\":\"说明预算口径和分配原则。\"}"
    updated = apply_llm_fallback(card, raw, provider="ollama", model="qwen")
    assert updated is not None
    assert updated["answer_source"] == "llm_fallback"
    assert updated["grounded"] is False
    assert updated["llm_used"] is True
    assert updated["detailed_answer"].startswith("模型补充（非稿本依据）：")
    assert updated["spoken"].startswith("模型补充：")
    assert apply_llm_fallback(card, "这不是 JSON") is None


def test_qa_assistant_llm_fallback_answers_outside_script():
    async def run():
        events = []

        async def on_event(ev):
            events.append(ev)

        llm = FakeQAFallbackLLM()
        tts = FakeQATTS()
        q = "请介绍一下这个项目的经费预算是多少，为什么这样分配？"
        qa = QAAssistant(
            engine=FakeQAEngine(q), script=make_script(), tts=tts, llm=llm, on_event=on_event,
            llm_timeout_s=1.5, llm_fallback=True, fallback_timeout_s=6.5,
        )
        card = await qa.sim_text(q)
        assert card is not None and card["evidence"] == []
        for _ in range(60):
            if any(e.get("type") == "qa_hint_update" for e in events):
                break
            await asyncio.sleep(0.02)
        updates = [e for e in events if e.get("type") == "qa_hint_update"]
        assert len(updates) == 1
        upd = updates[0]
        assert upd["answer_source"] == "llm_fallback"
        assert upd["grounded"] is False
        assert upd["evidence"] == []
        assert upd["spoken"].startswith("模型补充：")
        assert "经费预算" in upd["keywords"]
        assert llm.calls and llm.calls[0][2] == 6.5
        assert "没有检索到当前问题的直接依据" in llm.calls[0][0]
        assert "稿本没有该问题的直接答案" in llm.calls[0][1]

        # 缓存命中不重复调用模型
        n = len(llm.calls)
        card2 = await qa.sim_text(q)
        await asyncio.sleep(0.05)
        assert card2 is not None and card2["answer_source"] == "llm_fallback"
        assert len(llm.calls) == n
        await qa.close()

    asyncio.run(run())


def test_qa_assistant_llm_fallback_can_be_disabled():
    async def run():
        events = []

        async def on_event(ev):
            events.append(ev)

        llm = FakeQAFallbackLLM()
        qa = QAAssistant(
            engine=FakeQAEngine("这个项目的经费预算是多少？"), script=make_script(),
            llm=llm, on_event=on_event, llm_fallback=False,
        )
        card = await qa.sim_text("这个项目的经费预算是多少？")
        await asyncio.sleep(0.1)
        assert card is not None and card["evidence"] == []
        assert "稿本未提及" in card["spoken"]
        assert not llm.calls
        assert not [e for e in events if e.get("type") == "qa_hint_update"]
        await qa.close()

    asyncio.run(run())


def test_apply_llm_refinement_validates_json():
    card = build_hint_card("这个系统的创新点是什么？", make_script())
    raw = "```json\n{\"keywords\":[\"创新点\",\"双速识别\"],\"points\":[\"讲双速识别\",\"讲闲时预取\"],\"spoken\":\"创新点，讲双速识别和闲时预取。\"}\n```"
    updated = apply_llm_refinement(card, raw, provider="ollama", model="qwen")
    assert updated is not None
    assert updated["llm_used"] is True
    assert updated["points"] == ["讲双速识别", "讲闲时预取"]
    assert updated["spoken"] == "创新点，讲双速识别和闲时预取。"
    assert updated["keywords"] == ["创新点", "双速识别"]
    # 非 JSON 原样保留规则卡
    assert apply_llm_refinement(card, "这不是 JSON") is None
    assert apply_llm_refinement(card, "{\"keywords\":[],\"points\":[]}") is None


class FakeQAEngine:
    def __init__(self, text="这个系统的创新点是什么？", endpoint=False):
        self.text = text
        self.endpoint = endpoint
        self.streams = 0
        self.resets = 0

    def new_stream(self, hotwords=None, lang="zh"):
        self.streams += 1
        return object()

    def reset_stream(self, stream, lang="zh"):
        self.resets += 1

    def accept_and_decode(self, stream, samples, lang="zh"):
        return self.text, bool(self.endpoint)


class FakeQATTS:
    available = True

    def __init__(self):
        self.calls = []

    async def ensure_async(self, text, voice="xiaoyu", speed=0, timeout=8.0, priority=0, lane="main"):
        self.calls.append((text, voice, speed))
        return "/tmp/fake.wav"

    def url_for(self, text, voice="xiaoyu", speed=0):
        return "/api/audio/fakeqa.wav"


class FakeSpeaker:
    available = True

    def __init__(self, sim=1.0):
        self.sim = sim

    def embed(self, samples):
        return np.asarray([1.0, 0.0], dtype=np.float32)

    def similarity(self, a, b):
        return float(self.sim)


class FakeQACompleteLLM:
    def __init__(self):
        self.calls = []

    async def complete(self, system_prompt, user_prompt, *, timeout_s=60.0, temperature=0.1, max_tokens=1400):
        self.calls.append((system_prompt, user_prompt, timeout_s))
        return (
            "{\"keywords\":[\"创新点\",\"双速识别\"],\"points\":[\"讲双速识别\",\"讲闲时预取\"],"
            "\"spoken\":\"创新点，讲双速识别和闲时预取。\"}",
            "fake-model",
            "ollama",
        )

    def status(self):
        return {"available": True}


class FakeQAFallbackLLM:
    def __init__(self):
        self.calls = []

    async def complete(self, system_prompt, user_prompt, *, timeout_s=60.0, temperature=0.1, max_tokens=1400):
        self.calls.append((system_prompt, user_prompt, timeout_s))
        return (
            "{\"keywords\":[\"经费预算\",\"分配原则\"],\"points\":[\"说明预算口径\",\"按模块优先级分配\",\"预留联调与测试余量\"],"
            "\"detailed_answer\":\"这类问题答辩稿没有直接数据，应说明预算口径，并按核心模块、联调和测试的优先级分配，具体金额请以项目实际预算为准。\","
            "\"spoken\":\"经费预算稿本未写，说明口径和分配原则，不要报具体金额。\"}",
            "fake-fallback",
            "ollama",
        )

    def status(self):
        return {"available": True}


def _tone_bytes(seconds=0.4, freq=440.0, amp=0.1):
    n = int(16000 * seconds)
    t = np.arange(n, dtype=np.float32) / 16000.0
    x = (np.sin(2 * np.pi * freq * t) * amp * 32768).astype("<i2")
    return x.tobytes()


def _silence_bytes(seconds=0.8):
    return np.zeros(int(16000 * seconds), dtype="<i2").tobytes()


def test_qa_assistant_streaming_finalizes_and_emits_card():
    async def run():
        events = []

        async def on_event(ev):
            events.append(ev)

        script = make_script()
        engine = FakeQAEngine("这个系统的创新点是什么？")
        tts = FakeQATTS()
        qa = QAAssistant(engine=engine, script=script, tts=tts, on_event=on_event)
        assert not qa.active
        # 非激活状态不喂音频
        await qa.feed_audio(_tone_bytes())
        assert events == []
        assert engine.streams == 0

        qa.set_active(True)
        await qa.feed_audio(_tone_bytes(0.4))
        partials = [e for e in events if e.get("type") == "qa_partial"]
        assert partials and partials[-1]["text"] == "这个系统的创新点是什么？"
        assert [e for e in events if e.get("type") == "qa_hint"] == []
        # 静音 0.8s：触发收句
        await qa.feed_audio(_silence_bytes(0.8))
        cards = [e for e in events if e.get("type") == "qa_hint"]
        assert len(cards) == 1
        card = cards[0]
        assert card["type"] == "qa_hint"
        assert card["question_type"] == "innovation"
        assert card["question"] == "这个系统的创新点是什么？"
        assert card["audio_url"] == "/api/audio/fakeqa.wav"
        assert "双速识别" in card["spoken"]
        assert tts.calls
        # 关闭后不再识别
        await qa.close()
        await qa.feed_audio(_tone_bytes())
        assert len([e for e in events if e.get("type") == "qa_hint"]) == 1
        assert engine.resets >= 1

    asyncio.run(run())


def test_qa_assistant_english_hint_uses_english_voice():
    async def run():
        async def on_event(ev):
            pass

        tts = FakeQATTS()
        tts.voices = ["xiaoya", "en_lessac"]
        script = build_script(
            "Hello everyone. My project is EarWhisper, a realtime teleprompter using streaming speech recognition. "
            "The innovation is dual-speed recognition and idle prefetch.",
            title="EarWhisper Defense", scene="答辩",
        )
        qa = QAAssistant(engine=FakeQAEngine(), script=script, tts=tts, on_event=on_event, voice="xiaoya")
        card = await qa.sim_text("What is the main innovation of your system?")
        assert card is not None
        assert card["question_type"] == "innovation"
        assert tts.calls and tts.calls[-1][1] == "en_lessac"
        await qa.close()

    asyncio.run(run())


def test_qa_assistant_skips_non_questions_and_presenter_answers():
    async def run():
        events = []

        async def on_event(ev):
            events.append(ev)

        # 1) 普通陈述不生成卡片
        script = make_script()
        qa = QAAssistant(engine=FakeQAEngine("嗯，好的，我明白了。"), script=script, on_event=on_event)
        qa.set_active(True)
        await qa.sim_text("嗯，好的，我明白了。")
        assert [e for e in events if e.get("type") == "qa_hint"] == []
        assert any(e.get("type") == "qa_skip" and e.get("reason") == "not_question" for e in events)
        await qa.close()

        # 2) 主讲人自己的回答（声纹相似度高）跳过提问提示
        events2 = []

        async def on_event2(ev):
            events2.append(ev)

        engine = FakeQAEngine("你的创新点是什么？")
        qa2 = QAAssistant(
            engine=engine, script=script, speaker=FakeSpeaker(sim=0.9),
            presenter_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
            on_event=on_event2,
        )
        qa2.set_active(True)
        await qa2.feed_audio(_tone_bytes(0.4))
        await qa2.feed_audio(_silence_bytes(0.8))
        assert [e for e in events2 if e.get("type") == "qa_hint"] == []
        assert any(e.get("type") == "qa_skip" and e.get("reason") == "presenter" for e in events2)
        await qa2.close()

        # 3) 评委（相似度低）正常生成卡片
        events3 = []

        async def on_event3(ev):
            events3.append(ev)

        qa3 = QAAssistant(
            engine=FakeQAEngine("你的创新点是什么？"), script=script, speaker=FakeSpeaker(sim=0.1),
            presenter_embedding=np.asarray([1.0, 0.0], dtype=np.float32),
            on_event=on_event3,
        )
        qa3.set_active(True)
        await qa3.feed_audio(_tone_bytes(0.4))
        await qa3.feed_audio(_silence_bytes(0.8))
        assert len([e for e in events3 if e.get("type") == "qa_hint"]) == 1
        await qa3.close()

    asyncio.run(run())


def test_qa_assistant_llm_refinement_updates_card():
    async def run():
        events = []

        async def on_event(ev):
            events.append(ev)

        llm = FakeQACompleteLLM()
        tts = FakeQATTS()
        qa = QAAssistant(
            engine=FakeQAEngine(), script=make_script(), tts=tts, llm=llm, on_event=on_event,
            llm_timeout_s=1.5,
        )
        card = await qa.sim_text("这个系统的创新点是什么？")
        assert card is not None
        # 等待后台 LLM 压缩完成
        for _ in range(60):
            if any(e.get("type") == "qa_hint_update" for e in events):
                break
            await asyncio.sleep(0.02)
        updates = [e for e in events if e.get("type") == "qa_hint_update"]
        assert len(updates) == 1
        upd = updates[0]
        assert upd["id"] == card["id"]
        assert upd["type"] == "qa_hint_update"
        assert upd["question_type"] == "innovation"
        assert upd["llm_used"] is True
        assert upd["points"] == ["讲双速识别", "讲闲时预取"]
        assert upd["spoken"] == "创新点，讲双速识别和闲时预取。"
        assert llm.calls and llm.calls[0][2] == 1.5
        assert "答辩稿依据" in llm.calls[0][1]

        # 同一问题再次出现时命中 LLM 缓存，不再调用 LLM
        n = len(llm.calls)
        card2 = await qa.sim_text("这个系统的创新点是什么？")
        await asyncio.sleep(0.05)
        assert card2 is not None
        assert card2["llm_used"] is True
        assert len(llm.calls) == n
        await qa.close()

    asyncio.run(run())


def test_defense_ws_qa_phase_emits_and_persists_cards(tmp_path):
    """端到端：答辩会话 -> qa 阶段音频 -> qa_hint 下发 -> SQLite 事件与 /qa 接口可查。"""
    import time
    from fastapi.testclient import TestClient

    from types import SimpleNamespace

    from backend import app as app_mod
    from backend.defense import DefenseSessionManager
    from backend.storage import ScriptStore
    from conftest import DummyEngine, DummyLLM, DummyTTS

    class QAEngine(DummyEngine):
        text = "这个系统的创新点是什么？"

        def accept_and_decode(self, stream, samples, lang="zh"):
            return self.text, False

    app_mod.app.state.store = ScriptStore(tmp_path / "scripts.json")
    app_mod.app.state.engine = QAEngine()
    app_mod.app.state.tts = DummyTTS()
    app_mod.app.state.llm = DummyLLM(delay=0)
    app_mod.app.state.offline = SimpleNamespace(capability=lambda: {"available": False})
    app_mod.app.state.defense_mgr = DefenseSessionManager(tmp_path / "defense_data")
    app_mod.app.state.recorders = {}
    app_mod.app.state.started_at = time.time()
    app_mod.app.state.speaker = None
    client = TestClient(app_mod.app)

    with client.websocket_connect("/ws/session?script_id=sample-defense") as ws:
        init = ws.receive_json()
        assert init["type"] == "session_state"
        ws.send_json({
            "type": "defense_session", "action": "start",
            "recording_enabled": True, "consent_ok": True, "title": "问答助听测试",
        })
        state = None
        for _ in range(20):
            m = ws.receive_json()
            if m.get("type") == "defense_state" and m.get("phase") == "presentation":
                state = m
                break
        assert state is not None
        sid = state["session_id"]
        assert sid

        ws.send_json({"type": "defense_session", "action": "phase", "phase": "qa"})
        for _ in range(30):
            m = ws.receive_json()
            if m.get("type") == "defense_state" and m.get("phase") == "qa":
                break
        else:
            raise AssertionError("未收到 qa 阶段切换消息")

        # 40ms 有声帧（640 采样）
        tone = (np.sin(2 * np.pi * 440 * np.arange(640) / 16000.0) * 0.1 * 32767).astype("<i2").tobytes()
        ws.send_bytes(tone)
        got_partial = False
        for _ in range(20):
            m = ws.receive_json()
            if m.get("type") == "qa_partial" and m.get("text") == QAEngine.text:
                got_partial = True
                break
        assert got_partial

        # 30 帧静音 = 1.2s，触发收句
        silent = np.zeros(640, dtype="<i2").tobytes()
        for _ in range(30):
            ws.send_bytes(silent)
        card_msg = None
        for _ in range(80):
            m = ws.receive_json()
            if m.get("type") == "qa_hint":
                card_msg = m
                break
        assert card_msg is not None
        assert card_msg["question_type"] == "innovation"
        assert card_msg["question"] == QAEngine.text
        assert "points" in card_msg and "spoken" in card_msg
        assert card_msg["audio_url"] is None  # DummyTTS 不可用：仍下发文字卡

        ws.send_json({"type": "defense_session", "action": "end"})
        ended = None
        for _ in range(20):
            m = ws.receive_json()
            if m.get("type") == "defense_state" and m.get("ended"):
                ended = m
                break
        assert ended is not None and ended["session_id"] == sid

    r = client.get(f"/api/defense/sessions/{sid}/qa")
    assert r.status_code == 200
    cards = r.json()["cards"]
    assert len(cards) == 1
    assert cards[0]["id"] == card_msg["id"]
    assert cards[0]["question_type"] == "innovation"
    assert cards[0]["question"] == QAEngine.text
    # 事件也写入 session_events，供纪要/复盘统一读取
    events = app_mod.app.state.defense_mgr.list_events(sid, limit=1000)
    assert any(e["event_type"] == "qa_hint" and e["source"] == "qa_assist" for e in events)
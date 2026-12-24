"""提词大脑「精炼关键词」模式：原稿子序列校验、半句截取、批量预生成与会话接入。"""
import asyncio
import json
import re
import time

from backend.condensed_hints import build_condensed_hint, parse_condensed_response
from backend.llm import LLMService
from backend.script_model import build_script
from conftest import DummyLLM, make_harness, run


SOURCE = "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。"
EXAMPLE_HINT = "山河破碎，仁人志士，义无反顾"
FULL_SPEECH = (
    "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"
    "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。"
)


def test_condensed_example_and_mid_sentence_slice():
    hint = build_condensed_hint(EXAMPLE_HINT, SOURCE, "zh")
    assert hint is not None
    assert hint.text == EXAMPLE_HINT
    assert hint.norm == "山河破碎仁人志士义无反顾"
    # 已经讲到“之时”（包括前面已讲部分）后，只提示还没讲到的关键词
    assert hint.slice_after(0) == EXAMPLE_HINT
    assert hint.slice_after(7) == "仁人志士，义无反顾"
    # 已经讲到“仁人”后，不应再重复已讲过的词
    assert hint.slice_after(11) == "志士，义无反顾"
    # 整句都讲完了
    assert hint.slice_after(len("是山河破碎之时无数仁人志士义无反顾以血肉之躯撑起民族的脊梁")) is None


def test_condensed_rejects_hallucinated_out_of_order_or_unshortened():
    assert build_condensed_hint("山河破碎，仁人志士，义无反顾", "短句" + SOURCE, "zh") is not None
    assert build_condensed_hint("山河破碎，完全编造", SOURCE, "zh") is None
    assert build_condensed_hint("义无反顾，山河破碎", SOURCE, "zh") is None
    assert build_condensed_hint(SOURCE, SOURCE, "zh") is None
    assert build_condensed_hint("短", SOURCE, "zh") is None
    assert build_condensed_hint("", SOURCE, "zh") is None


def test_condensed_english_keywords_and_slice():
    source = "When the storm came, countless people stood up without hesitation and held up the nation."
    hint = build_condensed_hint("storm came, people stood up, held up nation", source, "en")
    assert hint is not None
    assert hint.text == "storm came people stood up held up nation"
    # 讲到 "When the storm came, countless people" 后，前面关键词不再重复
    consumed = len("whenthestormcamecountlesspeople")
    assert hint.slice_after(consumed) == "stood up held up nation"
    assert build_condensed_hint("storm came, invented words", source, "en") is None


def test_parse_condensed_response_accepts_fence_and_maps():
    cues = {0: SOURCE, 1: "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"}
    raw = "```json\n" + json.dumps({
        "hints": [
            {"cue": 0, "hint": EXAMPLE_HINT},
            {"cue": 1, "hint": "爱国，历史长河，先辈担当"},
            {"cue": 99, "hint": "越界"},
        ]
    }, ensure_ascii=False) + "\n```"
    out = parse_condensed_response(raw, cues, "zh")
    assert set(out) == {0, 1}
    assert out[0].text == EXAMPLE_HINT
    assert out[1].text == "爱国，历史长河，先辈担当"
    # 直接以 cue 编号为 key 的映射也兼容
    out2 = parse_condensed_response(json.dumps({"0": EXAMPLE_HINT}, ensure_ascii=False), cues, "zh")
    assert out2[0].text == EXAMPLE_HINT


def test_prepare_condensed_hints_batches_and_caches():
    async def scene():
        cues_text = [
            "第一句话里藏着不少需要精炼的关键词内容。",
            "第二句话也要把核心信息压缩成更短的提示。",
            "第三句话同样提前抽取关键词方便卡顿时回忆。",
            "第四句话保留动词和名词作为记忆锚点即可。",
            "第五句话讲完以后就要进入下一段新的内容。",
            "第六句话仍然属于这一批提前生成的提示词。",
            "第七句话用来验证跨批次生成与结果缓存。",
        ]
        script = build_script("".join(cues_text), scene="speech")
        svc = LLMService()
        svc.ollama_ok = True
        svc.ollama_model = "qwen2.5:3b"
        calls = []

        async def fake_complete(system_prompt, user_prompt, **kwargs):
            calls.append(user_prompt)
            items = []
            for m in re.finditer(r"^(\d+): (.+)$", user_prompt, flags=re.M):
                idx = int(m.group(1))
                text = script.cues[idx].text
                chars = [c for c in text if c.isalnum()]
                # 取原句第 2–5 个字作为合法的精炼子序列
                items.append({"cue": idx, "hint": "".join(chars[1:5])})
            return json.dumps(items, ensure_ascii=False), "qwen2.5:3b", "ollama"

        svc.complete = fake_complete  # type: ignore[method-assign]
        hints = await svc.prepare_condensed_hints(script)
        assert len(hints) == len(script.cues)
        assert len(calls) == 2, "7 句中文稿应按每批 6 句分两批预生成"
        assert svc.condensed_model_for(script) == "qwen2.5:3b"
        # 同一稿本再次请求直接命中缓存，不重复调用模型
        again = await svc.prepare_condensed_hints(script)
        assert len(calls) == 2
        assert len(again) == len(script.cues)
        # 取某句关键词
        first = script.cues[0]
        assert svc.condensed_hint(script, 0) == hints[0].text
        assert svc.condensed_hint(script, 0, pos=first.char_start + 1) == hints[0].slice_after(1)

    run(scene())


class FakeCondensedLLM(DummyLLM):
    def __init__(self, hints=None):
        super().__init__(delay=0.0)
        self.prepared = 0
        self._hints = hints if hints is not None else {
            0: "爱国，历史长河，先辈担当",
            1: "山河破碎，仁人志士，义无反顾",
        }

    async def prepare_condensed_hints(self, script, progress_cb=None):
        self.prepared += 1
        if progress_cb:
            progress_cb(len(self._hints), len(script.cues))
        return {}

    def condensed_hint(self, script, cue_index, pos=None):
        return self._hints.get(cue_index)

    def condensed_model_for(self, script):
        return "qwen2.5:3b"


def test_session_uses_prepared_condensed_hint_for_next_cue():
    async def scene():
        script = build_script(FULL_SPEECH, scene="speech")
        assert len(script.cues) >= 2
        fake = FakeCondensedLLM()
        h = make_harness(config={"threshold": 1.2, "llm_mode": "condensed", "repeat_limit": 1},
                         llm=fake, script=script)
        try:
            s = h.session
            await s.start()
            await asyncio.sleep(0.05)
            assert fake.prepared >= 1, "开讲前应触发按段落预生成"
            # 模仿已经讲到第一句末尾（接近 90%），卡顿时应提示第二句的关键词
            pos = script.cues[0].char_start + max(1, int(script.cues[0].char_count * 0.9))
            anchor_t = s.last_progress_at
            before = len(h.of("whisper"))
            await s._generate_whisper(s.whisper_generation, pos, anchor_t, 1.2, 0, time.monotonic(), 0)
            ws = h.of("whisper")[before:]
            assert ws, "应生成一条耳语"
            w = ws[-1]
            assert w["provider"] == "llm-condensed"
            assert w["text"] == "山河破碎，仁人志士，义无反顾"
            assert w["cue_index"] == script.cues[1].index
            assert w["model"] == "qwen2.5:3b"
        finally:
            h.session.close()

    run(scene())


def test_session_falls_back_to_original_when_condensed_not_ready():
    async def scene():
        script = build_script(FULL_SPEECH, scene="speech")
        fake = FakeCondensedLLM(hints={})
        h = make_harness(config={"threshold": 1.2, "llm_mode": "condensed", "repeat_limit": 1},
                         llm=fake, script=script)
        try:
            s = h.session
            await s.start()
            await asyncio.sleep(0.05)
            pos = script.cues[0].char_start + max(1, int(script.cues[0].char_count * 0.9))
            anchor_t = s.last_progress_at
            before = len(h.of("whisper"))
            await s._generate_whisper(s.whisper_generation, pos, anchor_t, 1.2, 0, time.monotonic(), 0)
            ws = h.of("whisper")[before:]
            assert ws
            w = ws[-1]
            assert w["provider"] == "script-fallback"
            assert w["fallback"] is True
            assert w["text"] == script.cues[1].text.strip()
        finally:
            h.session.close()

    run(scene())
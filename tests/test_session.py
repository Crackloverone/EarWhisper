"""会话状态机：卡顿触发、恢复识别、重复提醒、跳稿清空、手动停一下、暂停、语音指令。"""
import asyncio
import time

from backend import session as session_mod
from backend.session import (
    count_fixed_units,
    detect_voice_command,
    is_substantive,
    truncate_fixed_hint,
)
from conftest import DummyLLM, cue_norm, run, sample_script


# ------------------------------------------------------------------ 纯函数
def test_detect_voice_command_positive():
    assert detect_voice_command("跳过") == "skip"
    assert detect_voice_command("下一段") == "skip"
    assert detect_voice_command("跳过。") == "skip"
    assert detect_voice_command("skip") == "skip"
    assert detect_voice_command("重来") == "restart"
    assert detect_voice_command("重新开始") == "restart"
    assert detect_voice_command("restart") == "restart"
    assert detect_voice_command("停") == "stop"
    assert detect_voice_command("停一下") == "stop"
    assert detect_voice_command("暂停") == "stop"
    assert detect_voice_command("stop") == "stop"
    assert detect_voice_command("先停一下") == "stop"
    # 单字“停”必须精确匹配，避免把“好的停/停车”之类误当指令
    assert detect_voice_command("好的停") is None


def test_detect_voice_command_negative():
    assert detect_voice_command("") is None
    assert detect_voice_command("各位老师好") is None
    assert detect_voice_command("今天我们跳过这个部分继续往下讲") is None
    assert detect_voice_command("停车") is None
    assert detect_voice_command("我停在了这里") is None
    assert detect_voice_command("重启系统") is None


def test_is_substantive():
    assert is_substantive("嗯嗯那个") is False
    assert is_substantive("啊") is False
    assert is_substantive("我们继续讲") is True
    assert is_substantive("今天我答辩的题目") is True


def test_fixed_hint_truncation_units():
    assert count_fixed_units("爱国，藏在历史长河里。") == 9
    assert truncate_fixed_hint("爱国，藏在历史长河里，是风雨来时", 8) == "爱国，藏在历史长河"
    assert truncate_fixed_hint("爱国，藏在历史长河里", 4) == "爱国，藏在"
    assert truncate_fixed_hint("Good morning, professors and students", 2) == "Good morning"
    assert truncate_fixed_hint("Real-time alignment keeps latency low.", 3) == "Real-time alignment keeps"
    assert truncate_fixed_hint("The budget is $1,200 for the project.", 5) == "The budget is $1,200 for"
    # 原稿不足设定字数时原样返回
    assert truncate_fixed_hint("谢谢大家。", 16) == "谢谢大家。"
    assert truncate_fixed_hint("Thanks everyone.", 20) == "Thanks everyone."


def test_config_clamps(harness_factory):
    async def scene():
        h = harness_factory()
        s = h.session
        assert s.config["threshold"] == 1.5
        assert s.config["hint_mode"] == "resume_stop"
        assert s.config["hint_chars"] == 16
        s._merge_config({"threshold": 99, "repeat_limit": 9, "speed": 5, "llm_mode": "bogus", "voice": "nope",
                         "hint_mode": "bogus", "hint_chars": 99})
        assert s.config["threshold"] == 4.0
        assert s.config["repeat_limit"] == 3
        assert s.config["speed"] == 1
        assert s.config["llm_mode"] == "script"   # 非法值被忽略
        assert s.config["voice"] == "xiaoyu"
        assert s.config["hint_mode"] == "resume_stop"
        assert s.config["hint_chars"] == 30
        s._merge_config({"threshold": 0.1, "repeat_limit": 0, "speed": -9,
                         "hint_mode": "fixed", "hint_chars": 1})
        assert s.config["threshold"] == 1.0
        assert s.config["repeat_limit"] == 1
        assert s.config["speed"] == -1
        assert s.config["hint_mode"] == "fixed"
        assert s.config["hint_chars"] == 4

    run(scene())


def test_initial_state_shape():
    h = run(_initial_state_scene())
    assert h["type"] == "session_state"
    assert h["started"] is False
    assert h["config"]["threshold"] >= 1.0
    assert len(h["cues"]) == 10
    assert h["last_whisper"] is None
    assert "models" in h and "asr" in h["models"] and "llm" in h["models"]


async def _initial_state_scene():
    from conftest import make_harness
    h = make_harness()
    try:
        return h.session.initial_state()
    finally:
        h.session.close()


# ------------------------------------------------------------------ 卡顿与恢复
def test_stall_triggers_whisper_then_resume(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        t0 = time.monotonic()
        w = await h.wait_type("whisper", timeout=4.5)
        elapsed = time.monotonic() - t0
        assert w is not None, "卡顿后应触发耳语"
        assert w["provider"] == "script"
        assert w["is_repeat"] is False
        assert w["text"] == script.cues[1].text
        assert 1.5 <= w["stall_seconds"] <= 2.8
        assert w["decision_ms"] < 1500
        assert elapsed < 3.0
        assert w["event"]["kind"] == "whisper"
        assert w["stats"]["whisper_count"] == 1
        assert w["stats"]["last_response_ms"] == w["decision_ms"]
        assert w["audio_url"] is None           # 替身 TTS 不可用，前端走浏览器语音兜底
        assert s.last_whisper is not None

        # 讲者重新开口：立刻发 resume，并清掉耳语显示
        await s.sim_text(cue_norm(script, 1)[:8])
        r = await h.wait_type("resume", timeout=1.5)
        assert r is not None
        assert r["had_whisper"] is True
        assert r["whisper_id"] == w["id"]
        assert r["cue_index"] == 1
        assert r["stats"]["resume_count"] == 1
        state = h.of("session_state")[-1]
        assert state["last_whisper"] is None
        # 恢复后 0.6 秒内不应再冒耳语
        await asyncio.sleep(0.6)
        assert len(h.of("whisper")) == 1

    run(scene())


def test_fixed_hint_mode_emits_exact_chars_without_llm(harness_factory):
    async def scene():
        llm = DummyLLM(delay=0.6, provider="llm")
        h = harness_factory(
            config={"threshold": 1.2, "repeat_limit": 1, "hint_mode": "fixed", "hint_chars": 8, "llm_mode": "auto"},
            llm=llm,
        )
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        w = await h.wait_type("whisper", timeout=3.5)
        assert w is not None
        assert w["provider"] == "script"
        assert w["hint_mode"] == "fixed"
        assert w["hint_chars"] == 8
        assert w["text"] == "今天我答辩的题目"
        assert count_fixed_units(w["text"]) == 8
        assert w["llm_ms"] == 0
        assert llm.calls == [], "固定字数模式应直接从原稿截取，不等待大模型"
        assert w["decision_ms"] < 1000

        # 讲者重新开口：仍会通知前端 resume（固定模式由前端决定不打断正在读的提示）
        await s.sim_text(cue_norm(script, 1)[:6])
        r = await h.wait_type("resume", timeout=1.5)
        assert r is not None
        assert r["hint_mode"] == "fixed"
        assert r["event"]["detail"].endswith("固定字数提示会继续读完")
        await s.stop()

    run(scene())


def test_no_whisper_before_threshold(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 2.0, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0)[:8])
        await asyncio.sleep(1.2)
        assert h.of("whisper") == []
        w = await h.wait_type("whisper", timeout=4.0)
        assert w is not None
        assert w["stall_seconds"] >= 2.0
        assert w["threshold"] == 2.0

    run(scene())


def test_hold_suppresses_whisper_and_auto_releases(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await s.set_hold(True)
        assert s.holding is True
        await asyncio.sleep(1.9)           # 超过阈值也不提词
        assert h.of("whisper") == []
        # 再次开口：自动解除 hold 并继续对齐
        await s.sim_text(cue_norm(script, 1)[:6])
        assert s.holding is False
        assert any(e["kind"] == "unhold" for e in s.events)
        w = await h.wait_type("whisper", timeout=4.0)
        assert w is not None

    run(scene())


def test_pause_blocks_and_resume_restarts_timer(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await s.pause()
        assert s.paused is True
        await asyncio.sleep(1.8)
        assert h.of("whisper") == []
        await s.resume()
        assert s.paused is False
        # 恢复后重新计 1.5 秒
        await asyncio.sleep(0.9)
        assert h.of("whisper") == []
        w = await h.wait_type("whisper", timeout=3.0)
        assert w is not None

    run(scene())


def test_stop_ends_session_without_whisper(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await s.stop()
        assert s.finished is True
        state = h.of("session_state")[-1]
        assert state["finished"] is True
        await asyncio.sleep(1.8)
        assert h.of("whisper") == []

    run(scene())


def test_same_excursion_repeat_reminder_and_metrics(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.2, "repeat_limit": 2})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        first = await h.wait_type("whisper", timeout=3.5)
        assert first is not None and first["is_repeat"] is False
        second = await h.wait_type("whisper", timeout=7.0, where=lambda m: m.get("is_repeat") is True)
        assert second is not None, "同一轮停顿超过冷却时间应再次轻声提醒"
        assert second["text"] == first["text"]
        assert second["decision_ms"] < 1200
        assert second["event"]["kind"] == "whisper"
        assert second["stats"]["whisper_count"] == 2
        # 再次提醒不污染首次响应指标
        assert second["stats"]["last_response_ms"] == first["decision_ms"]
        assert len(s.stats["response_ms"]) == 1
        assert len(s.stats["lead_ms"]) == 1
        await s.stop()

    run(scene())


def test_cross_cue_whisper_does_not_retrigger_every_tick(harness_factory):
    """句尾卡顿提示“下一句”时，提示目标句与当前句不同，也不能绕过冷却反复重播。"""
    async def scene():
        h = harness_factory(config={"threshold": 1.2, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        # 读到第 2 句约 92% 处：系统会提示下一句（第 3 句），二者 cue 下标不同
        await s.sim_text(cue_norm(script, 1)[:22])
        assert script.cue_index_at(s.aligner.pos) in (1, 2)
        first = await h.wait_type("whisper", timeout=3.5)
        assert first is not None
        assert first["cue_index"] != first["trigger_cue_index"]
        # 同一轮停顿里 repeat_limit=1：等待超过冷却时间也不应再次触发
        await asyncio.sleep(2.8)
        whispers = h.of("whisper")
        assert len(whispers) == 1, f"跨句提示被反复触发：{len(whispers)} 次"
        assert s.stats["whisper_count"] == 1
        await s.stop()

    run(scene())


def test_auto_jump_clears_old_whisper_in_state_and_whispers_new_cue(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.2, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        first = await h.wait_type("whisper", timeout=3.5)
        assert first is not None and first["cue_index"] == 1
        # 讲者直接跳到第 5 句（index 4）
        await s.sim_text(cue_norm(script, 4))
        align = await h.wait_type("align", timeout=2.0, where=lambda m: m.get("jump") == "skip")
        assert align is not None
        assert align["cue_index"] == 5
        assert align["pos"] == 104
        await asyncio.sleep(0.15)
        state = h.of("session_state")[-1]
        assert state["last_whisper"] is None, "跳稿后旧耳语不能借状态同步复活"
        assert state["align"]["cue_index"] == 5
        # 新位置卡顿后给出新的提示，而不是旧耳语
        second = await h.wait_type("whisper", timeout=4.0, where=lambda m: m["id"] != first["id"])
        assert second is not None
        assert second["text"] != first["text"]
        assert second["text"] == script.cues[5].text
        assert second["cue_index"] == 5
        assert second["is_repeat"] is False
        await s.stop()

    run(scene())


# ------------------------------------------------------------------ 语音指令与手动控制
def test_voice_commands_skip_restart_stop(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await s.sim_text("跳过")
        jump = await h.wait_type("jump", timeout=1.5, where=lambda m: m.get("kind") == "skip")
        assert jump is not None
        # 讲完 cue0 后当前句是 cue1（index 1），“跳过”跳掉当前句落到 cue2（index 2）
        assert jump["cue_index"] == 2
        assert jump["event"]["kind"] == "skip"
        assert jump["stats"]["jump_count"] == 1
        assert s.last_whisper is None
        assert h.of("command")[-1]["command"] == "skip"

        # 讲到第 3 句（index 2）中途后说“重来” → 回到当前句开头
        await s.sim_text(cue_norm(script, 2)[:10])
        assert script.cue_index_at(s.aligner.pos) == 2
        assert s.aligner.pos > script.cues[2].char_start
        before_cue = script.cue_index_at(s.aligner.pos)
        await s.sim_text("重来")
        jump2 = await h.wait_type("jump", timeout=1.5, where=lambda m: m.get("kind") == "restart")
        assert jump2 is not None
        assert jump2["cue_index"] == before_cue
        assert s.aligner.pos == script.cues[before_cue].char_start

        # 说“停” → 立即暂停监听
        await s.sim_text("停")
        cmd = await h.wait_type("command", timeout=1.0, where=lambda m: m.get("command") == "stop")
        assert cmd is not None
        assert s.paused is True
        assert cmd["stats"]["jump_count"] == 1

    run(scene())


def test_manual_controls_clear_whisper_and_finish(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        w = await h.wait_type("whisper", timeout=4.0)
        assert w is not None

        await s.skip_cue()
        jump = await h.wait_type("jump", timeout=1.5)
        assert jump is not None and jump["kind"] == "skip"
        # 讲完 cue0 后当前句是 cue1，手动跳过当前句落到 cue2
        assert jump["cue_index"] == 2
        assert jump["event"] is not None
        assert s.last_whisper is None
        assert h.of("session_state")[-1]["last_whisper"] is None

        await s.sim_text(cue_norm(script, 2)[:6])
        assert script.cue_index_at(s.aligner.pos) == 2
        await s.restart_cue()
        assert s.aligner.pos == script.cues[2].char_start

        await s.seek_cue(9)
        await s.skip_cue()
        assert s.finished is True
        state = h.of("session_state")[-1]
        assert state["finished"] is True

    run(scene())


def test_llm_slow_falls_back_quickly(harness_factory):
    """提词大脑慢/异常时不能拖住耳语：替身耗时 40ms，耳语仍应在阈值后 1 秒内送达。"""
    async def scene():
        slow_llm = DummyLLM(delay=0.04, provider="script")
        h = harness_factory(config={"threshold": 1.2, "repeat_limit": 1}, llm=slow_llm)
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 2)[:10])
        w = await h.wait_type("whisper", timeout=3.5)
        assert w is not None
        assert w["decision_ms"] < 1000
        assert w["compute_ms"] >= 30
        assert slow_llm.calls, "应调用提词大脑"
        await s.stop()

    run(scene())
def test_semantic_fallback_does_not_far_jump_on_similar_content():
    """20% 处内容与后文相似时，语义兜底只能小步往前，不能直接跳到远处已读区域。"""
    from backend.session import CoachSession
    from conftest import DummyEngine, DummyTTS

    class FakeSemantic:
        available = True
        def __init__(self):
            self.pairs = []
            self.cue_scores = []
        def prepare(self, script):
            return True
        def match(self, text, script, top_k=3):
            return list(self.pairs)[:top_k]
        def score_cues(self, text, script, cue_indices):
            allowed = set(cue_indices)
            return [(idx, score) for idx, score in self.cue_scores if idx in allowed]

    async def scene():
        script = sample_script()
        fake = FakeSemantic()
        events = []
        async def send(m):
            events.append(m)
        s = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(),
                         {"voice": "xiaoyu", "llm_mode": "script"}, semantic=fake)
        s.started = True
        s.started_at = s._now()
        s.last_progress_at = s._now()
        s.aligner.seek_cue(1, 0)
        try:
            # 当前句仍是最像的（0.80），远处第 9 句 0.95：旧逻辑会远跳，新逻辑必须留在原地
            fake.pairs = [(9, 0.95), (1, 0.80)]
            await s._apply_alignment("这是一段完全不同的临场发挥内容", "sim")
            await asyncio.sleep(0.25)
            assert script.cue_index_at(s.aligner.pos) == 1
            assert s.stats["semantic_jumps"] == 0
            # 紧邻的下一句足够像（0.80）且比当前句更像 → 允许小步前移
            fake.pairs = [(2, 0.80), (1, 0.55)]
            s._last_semantic_at = 0.0
            await s._apply_alignment("这又是一段临场发挥但接着下一句说", "sim")
            for _ in range(20):
                await asyncio.sleep(0.05)
                if s.stats["semantic_jumps"] > 0:
                    break
            assert script.cue_index_at(s.aligner.pos) == 2
            assert s.stats["semantic_jumps"] == 1
        finally:
            s.close()

    run(scene())


def test_semantic_rephrase_completes_current_cue():
    """A high-confidence paraphrase of the active cue advances to its successor."""
    from backend.session import CoachSession
    from conftest import DummyEngine, DummyTTS

    class FakeSemantic:
        available = True
        def __init__(self):
            self.cue_scores = []
        def prepare(self, script):
            return True
        def match(self, text, script, top_k=3):
            return []
        def score_cues(self, text, script, cue_indices):
            allowed = set(cue_indices)
            return [(idx, score) for idx, score in self.cue_scores if idx in allowed]

    class FakeNli:
        def score_pair(self, premise, hypothesis):
            return {"probabilities": {"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02}}

    async def scene():
        script = sample_script()
        fake = FakeSemantic()
        events = []
        async def send(message):
            events.append(message)
        session = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(),
                               {"voice": "xiaoyu", "llm_mode": "script"}, semantic=fake, nli=FakeNli())
        session.started = True
        session.started_at = session._now()
        session.last_progress_at = session._now()
        session.aligner.seek_cue(2, 6)
        fake.cue_scores = [(2, 0.80), (3, 0.55), (4, 0.40)]
        old_pos = session.aligner.pos
        try:
            await session._run_semantic_fallback(
                "汇报讲到一半，突然卡壳", old_pos, 2, "asr", session._semantic_generation
            )
            assert script.cue_index_at(session.aligner.pos) == 3
            assert session.stats["semantic_jumps"] == 1
            aligned = [m for m in events if m.get("type") == "align"][-1]
            assert aligned["source"] == "asr-semantic-complete"
            assert aligned["confidence"] == 0.80
        finally:
            session.close()

    run(scene())


def test_semantic_rephrase_completion_respects_confidence_and_progress(monkeypatch):
    """Weak, ambiguous, early, disabled, and final-cue cases never auto-complete."""
    from backend import session as session_module
    from backend.session import CoachSession
    from conftest import DummyEngine, DummyTTS

    class FakeSemantic:
        available = True
        def __init__(self, cue_scores):
            self.cue_scores = cue_scores
        def prepare(self, script):
            return True
        def match(self, text, script, top_k=3):
            return []
        def score_cues(self, text, script, cue_indices):
            allowed = set(cue_indices)
            return [(idx, score) for idx, score in self.cue_scores if idx in allowed]

    async def check_case(cue_index, offset, cue_scores, nli_score=0.95, semantic_enabled=True, config=None):
        script = sample_script()
        events = []
        async def send(message):
            events.append(message)
        matcher = FakeSemantic(cue_scores)
        class FakeNli:
            def score_pair(self, premise, hypothesis):
                return {"probabilities": {"entailment": nli_score, "neutral": 1 - nli_score, "contradiction": 0.0}}
        merged_config = {"voice": "xiaoyu", "llm_mode": "script", **(config or {})}
        session = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(),
                               merged_config, semantic=matcher, nli=FakeNli())
        session.started = True
        session.started_at = session._now()
        session.last_progress_at = session._now()
        session.aligner.seek_cue(cue_index, offset)
        old_pos = session.aligner.pos
        monkeypatch.setattr(session_module.settings, "semantic_enabled", semantic_enabled)
        try:
            await session._run_semantic_fallback(
                "汇报讲到一半，突然卡壳", old_pos, cue_index, "asr", session._semantic_generation
            )
            return script.cue_index_at(session.aligner.pos), session.stats["semantic_jumps"]
        finally:
            session.close()

    async def scene():
        assert await check_case(2, 6, [(2, 0.71), (3, 0.50)]) == (2, 0)
        assert await check_case(2, 6, [(2, 0.80), (3, 0.75)]) == (2, 0)
        assert await check_case(2, 5, [(2, 0.90), (3, 0.50)]) == (2, 0)
        assert await check_case(2, 6, [(2, 0.90), (3, 0.50)], semantic_enabled=False) == (2, 0)
        assert await check_case(2, 6, [(2, 0.90), (3, 0.50)], nli_score=0.89) == (2, 0)
        assert await check_case(2, 6, [(2, 0.71), (3, 0.50)], nli_score=0.99,
                                config={"semantic_bge_threshold": 0.70, "semantic_nli_threshold": 0.98}) == (3, 1)
        assert await check_case(9, 6, [(9, 0.90)]) == (9, 0)

    run(scene())

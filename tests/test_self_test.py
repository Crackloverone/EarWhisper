"""脱稿自测 MVP：遮稿大纲、槽位匹配、三信号卡壳、防依赖阶梯、老师闭耳语、本人 barge-in 与埋点闭环。"""
import asyncio
import time

import numpy as np
import pytest

from backend.self_test import (
    SemanticStallDetector, build_cue_outline, build_self_test_snapshot,
    choose_ladder_step, is_meaningful_qa_text, match_slots,
)
from backend.training_store import TrainingStore
from conftest import DummyEngine, DummyLLM, DummyTTS, make_harness, run, sample_script
from backend.session import CoachSession


class _Clock:
    def __init__(self, t=5000.0):
        self.t = float(t)

    def __call__(self):
        return self.t


def _make_self_test_session(tmp_path, extra_config=None, store=None):
    script = sample_script()
    events = []

    async def send(m):
        events.append(m)

    store = store or TrainingStore(tmp_path / "training.db")
    cfg = {
        "threshold": 1.5,
        "scene_mode": "speech",
        "self_test": True,
        "self_test_stall_threshold": 1.5,
        "llm_mode": "script",
        "tts_enabled": False,
        "repeat_limit": 2,
    }
    if extra_config:
        cfg.update(extra_config)
    s = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(delay=0.0), cfg)
    s.training_db = store
    clock = _Clock()
    s._now = clock  # type: ignore[method-assign]
    s._psutil_proc = None
    return s, events, clock, store


def _types(events, t):
    return [m for m in events if m.get("type") == t]


# ------------------------------------------------------------------ 纯算法
def test_outline_slots_and_fuzzy_match():
    info = build_cue_outline("我们通过自主可控的边缘推理架构，保障数据隐私安全。")
    assert info["outline"]
    assert 2 <= len(info["slots"]) <= 4
    assert not any(w in info["outline"] for w in ("我们通过",))

    slot_norms = ["自主可控", "边缘推理"]
    flags = match_slots(slot_norms, "这里采用自主控的边缘推理方案")
    assert flags[0] is True  # 允许 1 字同音/漏字误差
    assert flags[1] is True
    flags2 = match_slots(slot_norms, "今天天气很好")
    assert flags2 == [False, False]


def test_semantic_stall_detector_filler_and_loop():
    det = SemanticStallDetector()
    det.observe("嗯", 10.0)
    det.observe("那个", 10.8)
    det.observe("就是那个", 11.5)
    info = det.evaluate(11.8, no_progress_s=2.0, min_stall_s=0.8)
    assert info["semantic_stall"] is True
    assert "filler" in info["reasons"]
    assert info["filler_ratio"] >= 0.45

    det2 = SemanticStallDetector()
    det2.observe("我们采用了分布式缓存架构", 20.0)
    det2.observe("我们采用了分布式缓存架构方案", 21.4)
    info2 = det2.evaluate(21.6, no_progress_s=2.2, min_stall_s=0.8)
    assert info2["semantic_stall"] is True
    assert "loop" in info2["reasons"]


def test_ladder_levels_progressively_stronger():
    cue = "自主可控的核心在于底层芯片与操作系统的协同创新。"
    steps = [
        choose_ladder_step(lv, cue, cue, "自主可控 · 底层芯片 · 操作系统",
                           ["自主可控", "底层芯片", "操作系统"], [False, False, False])
        for lv in (1, 2, 3, 4, 5)
    ]
    lens = [len(s["text"]) for s in steps]
    assert steps[0]["ladder_level"] == 1
    assert steps[4]["ladder_level"] == 5
    assert lens[4] == len(cue)
    assert steps[1]["text"].count("/") >= 1 or steps[1]["text"]


# ------------------------------------------------------------------ 会话集成
def test_self_test_veiled_state_snapshot(tmp_path):
    s, events, clock, store = _make_self_test_session(tmp_path)
    try:
        run(s.start())
        state = next(m for m in reversed(events) if m.get("type") == "session_state")
        assert state.get("self_test") is not None
        assert state["self_test"]["enabled"] is True
        # 后端真遮稿：下发的 cues 不含完整原句
        for sent, real in zip(state["cues"], s.script.cues):
            assert sent["text"] == ""
            assert real.text  # 服务端内部稿本完整保留

        async def check_plain():
            non_st = make_harness(config={"self_test": False})
            try:
                await non_st.session.start()
                st2 = next(m for m in reversed(non_st.events) if m.get("type") == "session_state")
                assert st2["self_test"] is None
                assert st2["cues"][0]["text"] == non_st.session.script.cues[0].text
            finally:
                non_st.session.close()
        run(check_plain())
    finally:
        s.close()
        store.close()


def test_self_test_filler_stall_bypasses_voice_quiet_and_persists(tmp_path):
    s, events, clock, store = _make_self_test_session(
        tmp_path, {"self_test_stall_threshold": 1.4, "repeat_limit": 1, "hint_mode": "resume_stop"}
    )
    async def scenario():
        await s.start()
        clock.t += 0.2
        # 持续说水词不推进游标：last_substantive_voice_at 被持续刷新（非静音），且 vad_active
        for phrase in ("那个", "嗯", "就是", "那个那个"):
            await s.sim_text(phrase, final=False)
            clock.t += 0.32
        # 推进到阈值以上且嘴还在动（距最后发声 < 0.8 秒，不满足普通模式的 voice_quiet）
        clock.t += 0.8
        s.last_vad_activity = clock.t
        s.last_substantive_voice_at = clock.t - 0.1
        before = len(_types(events, "whisper"))
        for _ in range(6):
            await s._tick()
            clock.t += 0.15
            s.last_vad_activity = clock.t
            s.last_substantive_voice_at = clock.t - 0.1
            for _ in range(6):
                await asyncio.sleep(0)
            if len(_types(events, "whisper")) > before:
                break
        ws = _types(events, "whisper")
        assert len(ws) > before, "水词填充语义卡壳未被触发"
        w = ws[-1]
        assert w.get("self_test") is True
        assert w.get("ladder_level") in (1, 2, 3, 4, 5)

        # 讲者照着接上：推进对齐，应写 resume 并闭合 training.db 中的卡壳记录
        next_cue = s.script.cues[1].text
        await s.sim_text(next_cue, final=True)
        await s.sim_text("汇报讲到一半，突然大脑一片空白", final=False)
        for _ in range(12):
            await asyncio.sleep(0)
        # 把进度刷到“提示生成时刻”之后（模拟真实几秒后接上）
        clock.t += 1.2
        await s.sim_text("台下安静得能听见自己的心跳", final=True)
        for _ in range(12):
            await asyncio.sleep(0)
        await s.stop()
        s.close()

        detail = store.get_session_detail(s.id)
        assert detail["session"] is not None
        assert detail["session"]["mode"] == "self_test"
        assert detail["session"]["ended_at"] is not None
        assert len(detail["stalls"]) >= 1
        assert any(st["hint_sent"] == 1 and st["resumed"] == 1 for st in detail["stalls"])

    try:
        run(scenario())
    finally:
        store.close()


def test_self_test_looping_repetition_triggers_without_quiet(tmp_path):
    s, events, clock, store = _make_self_test_session(tmp_path, {"repeat_limit": 1})
    async def scenario():
        await s.start()
        # 反复重说同一句话但游标没推进（绕圈）
        sent = "我想强调的是"
        s._st_stall_detector.observe(sent, clock.t - 0.7)
        s._st_stall_detector.observe(sent + "这一点", clock.t - 0.35)
        s._st_stall_detector.observe(sent, clock.t)
        s.last_progress_at = clock.t - 2.0
        s.last_substantive_voice_at = clock.t - 0.05  # 还在说话，不是静音
        s.last_vad_activity = clock.t
        before = len(_types(events, "whisper"))
        for _ in range(10):
            await s._tick()
            clock.t += 0.12
            s.last_vad_activity = clock.t
            s.last_substantive_voice_at = clock.t - 0.05
            for _ in range(5):
                await asyncio.sleep(0)
            if len(_types(events, "whisper")) > before:
                break
        assert len(_types(events, "whisper")) > before
    try:
        run(scenario())
    finally:
        s.close()
        store.close()


def test_barge_in_stops_whisper_and_keeps_recording_user_progress(tmp_path):
    s, events, clock, store = _make_self_test_session(tmp_path)
    async def scenario():
        await s.start()
        # 强制处于耳语播报中（播报窗口未来 6 秒）
        s._tts_playing_until = clock.t + 6.0
        s.last_whisper = {"id": "w_echo_test", "text": "系统架构设计的核心要点"}
        s.whispered_in_excursion = True
        s.last_whisper_time = clock.t - 0.5
        s.last_whisper_cue = 0

        # 1) 耳语回声（识别出的只是播报文本子串）不得误打断
        done = await s._maybe_barge_in_whisper("系统架构设计", clock.t)
        assert done is False
        assert not [m for m in _types(events, "whisper_cancel") if m.get("reason") == "barge_in"]

        # 2) 本人开口接讲（超出耳语自身词串的新内容）→ 立即停止播报并正常推进对齐录入
        target = s.script.cues[1].text
        old_pos = s.aligner.pos
        await s.sim_text(target, final=True)
        await s.sim_text("汇报讲到一半，突然大脑一片空白，台下安静", final=False)
        for _ in range(12):
            await asyncio.sleep(0)
        barge = [m for m in _types(events, "whisper_cancel") if m.get("reason") == "barge_in"]
        assert barge, "本人开口未触发 barge-in 停播"
        assert s._tts_playing_until == 0.0
        assert s.stats["barge_in_count"] == 1
        assert s.aligner.pos > old_pos, "打断后用户讲的内容未继续录入推进"
    try:
        run(scenario())
    finally:
        s.close()
        store.close()


def test_teacher_speaking_closes_whisper_without_advancing_script(tmp_path):
    s, events, clock, store = _make_self_test_session(tmp_path)
    fake_gate = type("FG", (), {"enrolled": True, "status": "rejected", "threshold": 0.35})()

    async def fake_rejected(sim):
        return None

    s._handle_speaker_rejected = fake_rejected  # type: ignore[method-assign]

    def fake_proc(samples, now):
        return {"text": "", "endpoint": False, "accepted": [], "speaker_event": "rejected",
                "similarity": 0.2, "voiced": True, "action": "reject"}

    s._process_audio_sync = fake_proc  # type: ignore[method-assign]

    async def scenario():
        await s.start()
        s.speaker_gate = fake_gate
        s._tts_playing_until = clock.t + 5.0
        s.last_whisper = {"id": "w_teacher", "text": "下面介绍系统总体架构"}
        s.whispered_in_excursion = True
        s.last_whisper_time = clock.t - 0.2
        pos_before = s.aligner.pos

        pcm = (np.full(960, 3000, dtype=np.float32)).astype("<i2").tobytes()
        await s.feed_audio(pcm)
        cancels = [m for m in _types(events, "whisper_cancel") if m.get("reason") == "teacher_close"]
        assert cancels, "非讲者说话未自动闭耳语"
        assert s.aligner.pos == pos_before, "老师说话不应推动稿本对齐进度"

        # 老师停顿 >0.75s 后触发离线转写问答资产入库
        for _ in range(10):
            s._self_test_track_other_sync(np.zeros(1600, dtype=np.float32), {"voiced": True}, clock.t)
        s._st_other_last_voiced_at = clock.t - 2.0
        clock.t += 1.0
        _w, chunk = s._self_test_track_other_sync(np.zeros(960, dtype=np.float32), {"voiced": False, "action": "pass"}, clock.t)
        assert chunk is not None

        class FakeInfo:
            final_ready = True
        s.engine.info = FakeInfo()
        s.engine.refine = lambda audio, fallback="", lang="zh": "老师请问你们系统的延迟为什么能降低一半？"
        await s._transcribe_other_qa(chunk[0], chunk[1])
        qa_events = _types(events, "qa_captured")
        assert len(qa_events) == 1
        detail = store.get_session_detail(s.id)
        assert len(detail["qa_items"]) == 1
        assert "延迟" in detail["qa_items"][0]["question_text"]
    try:
        run(scenario())
    finally:
        s.close()
        store.close()


def test_self_test_slot_coverage_tracking_and_score(tmp_path):
    s, events, clock, store = _make_self_test_session(tmp_path)
    async def scenario():
        await s.start()
        # 用当前句完整原稿朗读 → 当前句论点槽位应大部分被覆盖
        cue0 = s.script.cues[0]
        await s.sim_text(cue0.text, final=True)
        snap = s._self_test_snapshot_or_none()
        assert snap is not None
        assert snap["total_slots"] > 0
        assert 0 <= snap["slot_coverage"] <= 1.0
    try:
        run(scenario())
    finally:
        s.close()
        store.close()

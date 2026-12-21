# -*- coding: utf-8 -*-
"""Round 8 自适应卡壳检测（A-E 策略）、个性化冷启动与配置开关专项测试。"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from backend.stall_policy import (
    DEFAULT_STALL_POLICY,
    STALL_POLICY_ENV,
    PersonalPauseBaseline,
    StallFeatures,
    StallPolicyEvaluator,
    load_stall_policy,
    resolve_stall_policy,
    stall_policy_info,
)
from conftest import cue_norm, make_harness, run, sample_script


def feat(**kw):
    base = dict(now=10.0, no_prog=0.0, base_threshold=2.0, vad_active=False, quiet_for=2.0,
                at_cue_end=False, cue_progress=0.3, align_confidence=0.9, recent_speech_rate=4.5,
                whispered_in_excursion=False, whisper_count_in_excursion=0, repeat_limit=2)
    base.update(kw)
    return StallFeatures(**base)


def warm(ev: StallPolicyEvaluator, values=(0.8, 0.8, 0.8, 0.8)):
    for v in values:
        assert ev.observe_natural_pause(v)


# ------------------------------------------------------------------ 配置与默认保护
def test_env_default_is_A_and_invalid_falls_back(monkeypatch):
    monkeypatch.delenv(STALL_POLICY_ENV, raising=False)
    name, source, raw = resolve_stall_policy()
    assert name == DEFAULT_STALL_POLICY == "A"
    assert source == "default" and raw is None
    info = stall_policy_info()
    assert info["name"] == "A" and info["default"] == "A" and info["adaptive"] is False

    monkeypatch.setenv(STALL_POLICY_ENV, "e")
    info = load_stall_policy()
    assert info["name"] == "E" and info["source"] == "env" and info["label"] == "final_candidate"

    monkeypatch.setenv(STALL_POLICY_ENV, "not-a-policy")
    info = stall_policy_info()
    assert info["name"] == "A"
    assert info["source"] == "env_invalid_fallback"
    assert info["requested_env"] == "not-a-policy"


def test_preset_flag_progression():
    # 读取模块内 PREsets 的名称通过 evaluator 校验即可
    for name in "ABCDE":
        ev = StallPolicyEvaluator(name)
        assert ev.policy == name
    assert StallPolicyEvaluator("A").preset["adaptive"] is False
    assert StallPolicyEvaluator("B").preset["adaptive"] is True
    assert StallPolicyEvaluator("B").preset["use_progress"] is False
    assert StallPolicyEvaluator("C").preset["use_progress"] is True
    assert StallPolicyEvaluator("D").preset["use_history"] is True
    assert StallPolicyEvaluator("E").preset["use_guards"] is True


# ------------------------------------------------------------------ 个性化基线：冷启动 / 异常保护 / 隔离
def test_baseline_cold_start_then_personalized():
    b = PersonalPauseBaseline(2.0, min_samples=4)
    assert not b.is_warm()
    assert b.adaptive_threshold()[0] == 2.0
    assert b.adaptive_threshold()[1] == "baseline_cold_start"
    for v in (0.4, 0.42, 0.38, 0.41):
        assert b.add_sample(v)
    assert b.is_warm()
    th, label = b.adaptive_threshold()
    assert label == "baseline_personalized"
    # 0.4 + 1.10 = 1.5，被夹在 base*min_ratio=1.7
    assert th == 1.7
    # 慢语速停顿较长 → 阈值上移且不会超过 base*max_ratio
    b2 = PersonalPauseBaseline(2.0, min_samples=4)
    for v in (0.9, 0.92, 0.88, 0.91):
        b2.add_sample(v)
    th2, _ = b2.adaptive_threshold()
    assert 1.9 <= th2 <= 3.1
    assert th2 > th


def test_baseline_single_outlier_cannot_pollute():
    b = PersonalPauseBaseline(2.0, min_samples=4)
    for v in (0.4, 0.41, 0.39, 0.42, 0.40):
        b.add_sample(v)
    before = b.adaptive_threshold()[0]
    assert b.add_sample(8.0) is False          # 超出 max_pause 直接丢弃
    assert b.add_sample(float("nan")) is False
    # 4.5 在允许范围内，但会被 winsorize 到稳健上界以内，不应把中位数带飞
    assert b.add_sample(4.5) is True
    assert max(b.samples) <= 1.2
    after = b.adaptive_threshold()[0]
    assert abs(after - before) <= 0.15
    assert after <= 2.0 * 1.55


def test_baseline_is_per_evaluator_instance():
    e1 = StallPolicyEvaluator("B", base_threshold=2.0)
    warm(e1)
    e2 = StallPolicyEvaluator("B", base_threshold=2.0)
    assert e1.baseline_stats()["count"] == 4 and e1.baseline_stats()["warm"] is True
    assert e2.baseline_stats()["count"] == 0 and e2.baseline_stats()["warm"] is False
    assert e2.evaluate(feat(no_prog=1.8)).effective_threshold == 2.0
    e1.reset_personalization()
    assert e1.baseline_stats()["count"] == 0


# ------------------------------------------------------------------ A-E 决策行为
def test_A_fixed_strategy_and_repeat_rules():
    ev = StallPolicyEvaluator("A", base_threshold=2.0)
    warm(ev)  # 即使有基线数据，A 也不得改变固定阈值
    d = ev.evaluate(feat(no_prog=1.9))
    assert d.action == "wait" and d.should_trigger is False
    assert d.effective_threshold == 2.0
    d = ev.evaluate(feat(no_prog=2.0, quiet_for=1.0))
    assert d.action == "trigger" and d.should_trigger is True
    assert "stall_threshold_reached" in d.reasons
    # 语音活动未安静：未到 voice_capped 前等待，超过后兜底触发
    assert ev.evaluate(feat(no_prog=2.0, vad_active=True, quiet_for=0.2)).action == "wait"
    assert ev.evaluate(feat(no_prog=3.6, vad_active=True, quiet_for=0.2)).action == "trigger"
    # 同一轮重复冷却 / 次数上限
    d = ev.evaluate(feat(no_prog=5.0, whispered_in_excursion=True, whisper_count_in_excursion=1,
                         last_whisper_age=1.0))
    assert d.action == "suppress" and "repeat_cooldown" in d.reasons
    d = ev.evaluate(feat(no_prog=5.0, whispered_in_excursion=True, whisper_count_in_excursion=2,
                         last_whisper_age=10.0))
    assert d.action == "suppress" and "repeat_limit_reached" in d.reasons


def test_B_adaptive_threshold_improves_slow_talker_and_keeps_cold_start():
    ev = StallPolicyEvaluator("B", base_threshold=2.0)
    assert ev.evaluate(feat(no_prog=1.6)).effective_threshold == 2.0
    warm(ev)
    th = ev.evaluate(feat(no_prog=0.0)).effective_threshold
    assert th == 1.9  # median 0.8 + margin 1.1
    d = ev.evaluate(feat(no_prog=1.8))
    assert d.action == "wait" and d.effective_threshold == 1.9
    d = ev.evaluate(feat(no_prog=1.9, quiet_for=1.0))
    assert d.action == "trigger" and d.should_trigger is True
    assert "baseline_personalized" in d.reasons


def test_C_progress_end_grace_and_confidence_guards():
    ev = StallPolicyEvaluator("C", base_threshold=2.0)
    warm(ev)
    base_eff = ev.evaluate(feat(no_prog=0.0)).effective_threshold
    assert base_eff == 1.9
    # 句末保护：1.9 + 1.2 = 3.1
    d = ev.evaluate(feat(no_prog=2.3, quiet_for=2.3, at_cue_end=True, cue_progress=0.95))
    assert d.action == "wait" and d.effective_threshold == 3.1
    assert "cue_end_natural_pause_grace" in d.reasons
    d = ev.evaluate(feat(no_prog=3.1, quiet_for=3.1, at_cue_end=True, cue_progress=0.95))
    assert d.action == "trigger" and d.should_trigger is True
    assert "trigger_at_cue_end_with_grace" in d.reasons
    # 低置信度 / 近跳段 / 近重讲加保护秒数，但不改变原始特征
    d = ev.evaluate(feat(no_prog=2.2, align_confidence=0.2))
    assert d.action == "wait" and d.effective_threshold == 2.25
    assert "low_align_confidence_guard" in d.reasons
    d = ev.evaluate(feat(no_prog=2.2, last_jump_age=0.5))
    assert d.action == "wait" and d.effective_threshold == 2.25
    assert "recent_jump_progress_guard" in d.reasons
    d = ev.evaluate(feat(no_prog=2.2, last_restart_age=0.5))
    assert d.action == "wait" and d.effective_threshold == 2.25
    assert "recent_restart_progress_guard" in d.reasons


def test_D_rate_adjust_bounded():
    ev = StallPolicyEvaluator("D", base_threshold=2.0)
    warm(ev)
    slow = ev.evaluate(feat(no_prog=0.0, recent_speech_rate=2.8))
    fast = ev.evaluate(feat(no_prog=0.0, recent_speech_rate=6.0))
    normal = ev.evaluate(feat(no_prog=0.0, recent_speech_rate=4.5))
    assert normal.effective_threshold == 1.9
    assert slow.effective_threshold == 2.15 and "recent_slow_speech_rate" in slow.reasons
    assert fast.effective_threshold == 1.7 and "recent_fast_speech_rate" in fast.reasons
    # 慢语速在 2.0s 不应触发，超过 2.15 才触发
    assert ev.evaluate(feat(no_prog=2.05, quiet_for=2.05, recent_speech_rate=2.8)).action == "wait"
    assert ev.evaluate(feat(no_prog=2.15, quiet_for=2.15, recent_speech_rate=2.8)).action == "trigger"


def test_E_guards_block_false_prompts_and_emit_visual_feedback():
    ev = StallPolicyEvaluator("E", base_threshold=2.0)
    warm(ev)
    # 他人插话
    d = ev.evaluate(feat(no_prog=4.0, vad_active=True, quiet_for=0.1, other_speaker_active=True))
    assert d.action == "wait" and d.should_trigger is False
    assert "other_speaker_active_guard" in d.reasons
    assert d.visual_feedback == "other_speaker_detected"
    # 持续讲话但 ASR 未推进（重复上一句/ASR 误识别）
    d = ev.evaluate(feat(no_prog=4.0, vad_active=True, quiet_for=0.1, speech_active_no_progress=True))
    assert d.action == "wait" and d.should_trigger is False
    assert "active_speech_without_progress_guard" in d.reasons
    assert d.visual_feedback == "checking_script_position"
    assert d.diagnostics["leak_cost"] == "delayed_observation"
    # 跳段后低置信度
    d = ev.evaluate(feat(no_prog=5.0, quiet_for=5.0, last_jump_age=0.5, align_confidence=0.2))
    assert d.action == "wait" and "post_jump_low_confidence_guard" in d.reasons
    # 重讲中（VAD 活跃）
    d = ev.evaluate(feat(no_prog=4.0, vad_active=True, quiet_for=0.1, last_restart_age=0.5))
    assert d.action == "wait" and "restart_repetition_guard" in d.reasons
    # 正常安静卡壳：无保护触发
    d = ev.evaluate(feat(no_prog=1.9, quiet_for=1.9))
    assert d.action == "trigger" and d.should_trigger is True
    assert d.diagnostics["leak_cost"] == "none"


def test_E_recovery_evidence_and_visual_feedback_on_low_conf_trigger():
    ev = StallPolicyEvaluator("E", base_threshold=2.0)
    warm(ev)
    d = ev.evaluate(feat(no_prog=0.3, last_recovery_age=0.05))
    assert d.action == "idle" and d.should_trigger is False
    assert "recovery_evidence" in d.reasons
    # 低置信度但其它 guard 不阻断时允许触发，同时给出非侵入式提示，避免漏检
    d = ev.evaluate(feat(no_prog=4.0, quiet_for=4.0, align_confidence=0.2, cue_progress=0.4))
    assert d.action == "trigger" and d.should_trigger is True
    assert d.visual_feedback == "low_confidence_watch"
    assert any("对齐置信度偏低" in w for w in d.warnings)


# ------------------------------------------------------------------ Session 集成（默认保护 / 显式开启 E）
def test_session_default_A_keeps_evaluator_off(monkeypatch):
    monkeypatch.delenv(STALL_POLICY_ENV, raising=False)

    async def scene():
        h = make_harness()
        try:
            s = h.session
            assert s.stall_policy_name == "A"
            assert s._stall_evaluator is None
            st = s.initial_state()
            assert st["stall_policy"]["name"] == "A"
            assert st["stall_policy"]["default"] == "A"
        finally:
            h.session.close()

    run(scene())


def test_session_E_trigger_has_diagnostics_and_resume_cancels(monkeypatch):
    monkeypatch.setenv(STALL_POLICY_ENV, "E")

    async def scene():
        h = make_harness(config={"threshold": 1.5, "repeat_limit": 1})
        s = h.session
        script = sample_script()
        try:
            assert s.stall_policy_name == "E"
            assert s._stall_evaluator is not None
            await s.start()
            await s.sim_text(cue_norm(script, 0))
            t0 = time.monotonic()
            w = await h.wait_type("whisper", timeout=4.5)
            assert w is not None and time.monotonic() - t0 < 3.5
            assert w.get("stall_policy") == "E"
            assert isinstance(w.get("stall_decision"), dict)
            assert w["stall_decision"]["should_trigger"] is True
            assert "stall_threshold_reached" in w["stall_reasons"]
            # 恢复讲话应立即 resume，且之后短时间不再重复触发
            await s.sim_text(cue_norm(script, 1)[:8])
            r = await h.wait_type("resume", timeout=1.5)
            assert r is not None and r["had_whisper"] is True
            await asyncio_sleep(0.6)
            assert len(h.of("whisper")) == 1
            ticks = [m for m in h.of("tick") if m.get("stall_policy") == "E"]
            assert ticks and isinstance(ticks[-1].get("stall_decision"), dict)
        finally:
            s.close()

    run(scene())


async def asyncio_sleep(seconds: float):
    import asyncio
    await asyncio.sleep(seconds)


# ------------------------------------------------------------------ API 状态
def test_api_stall_status_default_and_env_switch(monkeypatch, tmp_path):
    from backend import app as app_module
    from backend.app import app
    from backend.storage import ScriptStore
    from conftest import DummyEngine, DummyLLM, DummyTTS

    app.state.store = ScriptStore(tmp_path / "scripts.json")
    app.state.engine = DummyEngine()
    app.state.tts = DummyTTS()
    app.state.llm = DummyLLM(delay=0.01)
    app.state.started_at = time.time()
    client = TestClient(app)

    monkeypatch.delenv(STALL_POLICY_ENV, raising=False)
    r = client.get("/api/stall/status")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "A" and data["source"] == "default"
    assert data["default_unchanged"] is True
    assert data["experimental_switch"] == STALL_POLICY_ENV
    h = client.get("/api/health").json()
    assert h["stall_policy"]["name"] == "A"

    monkeypatch.setenv(STALL_POLICY_ENV, "E")
    r = client.get("/api/stall/status")
    data = r.json()
    assert data["name"] == "E" and data["source"] == "env"
    assert data["default_unchanged"] is False

    monkeypatch.setenv(STALL_POLICY_ENV, "bogus")
    data = client.get("/api/stall/status").json()
    assert data["name"] == "A"
    assert data["source"] == "env_invalid_fallback"
    assert data["default_unchanged"] is True
    assert app_module.stall_policy_info()["name"] == "A"
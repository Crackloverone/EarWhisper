# -*- coding: utf-8 -*-
"""Round 5.3 候选与默认策略切换单测（默认 r53_b_vad_confirm）。

- 候选 A (`r53_a_partial`)：A 类首次到达立即评估一次，但仍需 3 tick，且单字/两字不放行。
- 候选 B (`r53_b_vad_confirm`)：持续 VAD 候选累计 >=3 tick 后，首个 A/C 超时确认 tick 即取消；
  回声 B/纯 VAD/单字不取消。
- 候选 C (`r53_c_two_stage`)：只发 barge_candidate / barge_candidate_cleared 事件；
  B 类回声到来时清除候选，最终仍需 A 确认。

说明：状态机模拟测试（sim_text/VAD），真实 Chromium+WS 证据见 r5_3_eval。
"""
import asyncio

from conftest import make_harness
from backend.session import (
    BARGE_POLICY_PRESETS,
    DEFAULT_BARGE_POLICY,
    barge_policy_info,
    load_barge_policy,
)


def fake_playing(s, whisper_text="今天我答辩的题目是基于深度学习的智能耳返提词系统",
                 est_ms=5000, window_s=10.0):
    s.play_state = {"whisper_id": "w_t", "state": "playing", "started_at": s._now(),
                    "est_duration_ms": est_ms, "updated_at": None, "stale_events": 0}
    s._echo_guard = {"active": True, "text": whisper_text, "until": s._now() + window_s}
    s._reset_asr_evidence()


def use_policy(s, name):
    s._barge_policy = dict(BARGE_POLICY_PRESETS[name])
    s._barge_policy["name"] = name


async def tick_vad(s, n, step=0.11):
    for _ in range(n):
        s.last_vad_activity = s._now()
        await s._tick()
        await asyncio.sleep(step)


def barge_cancels(h):
    return [m for m in h.events
            if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]


class TestR53Candidates:
    async def _run(self, fn):
        h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
        s = h.session
        await s.start()
        try:
            await fn(h, s)
        finally:
            s.close()

    def test_candidate_a_immediate_eval_only_on_a_transition(self):
        async def fn(h, s):
            use_policy(s, "r53_a_partial")
            fake_playing(s)
            # 先有上一句残留单字“人”（C），再单调续写为 A 类文本
            s._record_asr_evidence("人", s._now(), stable=True)
            s._recent_asr_is_echo = False
            s._last_barge_grade = "C"
            s.last_vad_activity = s._now()
            await s._on_asr_update("人下面我说一下", False, s._now())
            # 首次 A：立即评估一次，计 1 tick，但 3 tick 未满不得取消
            assert s._barge_vad_ticks == 1
            assert barge_cancels(h) == []
            # 同一 A 的后续 ASR 帧不应再次额外计 tick（避免绕过 3 tick）
            s.last_vad_activity = s._now()
            await s._on_asr_update("人下面我说一下", False, s._now())
            assert s._barge_vad_ticks == 1
            await tick_vad(s, 2)
            cancels = barge_cancels(h)
            assert len(cancels) == 1
            assert (cancels[0].get("server_timing") or {}).get("barge_via") == "asr_A"

            # 候选 A 仍不得放行单字/两字
            before = len(barge_cancels(h))
            fake_playing(s)
            await s.sim_text("人", True)
            await tick_vad(s, 8)
            assert len(barge_cancels(h)) == before
        asyncio.run(self._run(fn))

    def test_candidate_b_vad_confirm_requires_final_a_and_blocks_echo(self):
        async def fn(h, s):
            use_policy(s, "r53_b_vad_confirm")
            fake_playing(s)
            # 持续 VAD 候选 + 单字 C：不能仅凭 VAD/单字取消
            await s.sim_text("人", True)
            await tick_vad(s, 8)
            assert barge_cancels(h) == [], "候选 B 不得仅凭持续 VAD+单字取消"
            # 回声前缀 B：持续 VAD 也不能放行
            fake_playing(s)
            await s.sim_text("人今天我答辩的题目是", True)
            await tick_vad(s, 12)
            assert barge_cancels(h) == [], "外放回声 B 类不得因持续 VAD 放行"
            # 真实 A 确认：VAD 候选已满足去抖，首个确认 tick 即取消
            fake_playing(s)
            await s.sim_text("人", True)
            await tick_vad(s, 4)
            assert barge_cancels(h) == []
            await s.sim_text("下面我说一下实验进展", True)
            s.last_vad_activity = s._now()
            await s._tick()
            cancels = barge_cancels(h)
            assert len(cancels) == 1
            st = cancels[0].get("server_timing") or {}
            assert st.get("barge_via") == "vad_confirm_a"
            assert st.get("vad_confirm") is True
            assert (st.get("vad_run_ticks_at_cancel") or 0) >= 3
        asyncio.run(self._run(fn))

    def test_candidate_c_emits_candidate_and_clears_on_echo(self):
        async def fn(h, s):
            use_policy(s, "r53_c_two_stage")
            fake_playing(s)
            await s.sim_text("人", True)
            await tick_vad(s, 2)
            cand = [m for m in h.events if m.get("type") == "barge_candidate"]
            assert len(cand) == 1, "持续 VAD+非 B 证据应建立两阶段暂停候选"
            assert cand[0].get("action") == "pause"
            assert barge_cancels(h) == [], "候选阶段不得直接取消"
            # 回声到来：清除候选让前端恢复，且不取消
            await s.sim_text("人今天我答辩的题目是", True)
            s.last_vad_activity = s._now()
            await s._tick()
            cleared = [m for m in h.events if m.get("type") == "barge_candidate_cleared"]
            assert cleared and cleared[-1].get("reason") == "echo_B"
            assert barge_cancels(h) == []
            await tick_vad(s, 10)
            assert barge_cancels(h) == [], "回声 B 类持续不得转成取消"
        asyncio.run(self._run(fn))

    def test_candidate_c_final_confirmation_cancels_after_candidate(self):
        async def fn(h, s):
            use_policy(s, "r53_c_two_stage")
            fake_playing(s)
            await s.sim_text("人", True)
            await tick_vad(s, 2)
            assert len([m for m in h.events if m.get("type") == "barge_candidate"]) == 1
            await s.sim_text("下面我说一下", True)
            s.last_vad_activity = s._now()
            await s._tick()
            cancels = barge_cancels(h)
            assert len(cancels) == 1
            assert (cancels[0].get("server_timing") or {}).get("barge_via") == "vad_confirm_a"
        asyncio.run(self._run(fn))


def test_default_barge_policy_is_r53_b_vad_confirm(monkeypatch):
    monkeypatch.delenv("EARWHISPER_BARGE_POLICY", raising=False)
    policy = load_barge_policy()
    assert DEFAULT_BARGE_POLICY == "r53_b_vad_confirm"
    assert policy["name"] == "r53_b_vad_confirm"
    assert policy.get("vad_confirm") is True
    info = barge_policy_info()
    assert info["name"] == "r53_b_vad_confirm"
    assert info["default"] == "r53_b_vad_confirm"
    assert info["source"] == "default"


def test_explicit_joint_c3_and_r51_rollback(monkeypatch):
    monkeypatch.setenv("EARWHISPER_BARGE_POLICY", "joint_c3")
    p = load_barge_policy()
    assert p["name"] == "joint_c3" and p.get("vad_confirm") is not True
    assert barge_policy_info()["source"] == "env"

    monkeypatch.setenv("EARWHISPER_BARGE_POLICY", "r51")
    p = load_barge_policy()
    assert p["name"] == "r51" and p["mode"] == "legacy"


def test_invalid_barge_policy_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("EARWHISPER_BARGE_POLICY", "not_a_real_policy")
    p = load_barge_policy()
    assert p["name"] == "r53_b_vad_confirm"
    info = barge_policy_info()
    assert info["name"] == "r53_b_vad_confirm"
    assert info["source"] == "env_invalid_fallback"
    assert info["requested_env"] == "not_a_real_policy"
"""Round 5.2 回归测试：Barge-in 联合证据判定（A/B/C 三态）与 D-2 修复。

覆盖：
- 单字/两字 ASR 幻觉（"人"/"好的"）归为 C 类证据不足，不得放行；
- 回声前缀（包含度高）归为 B 类疑似回声，保护播放；
- A 类需同时满足长度、新鲜度与稳定性（两次确认），陈旧/未稳定证据不放行；
- C 类有界观察窗口：持续 VAD + 短文本证据超时后可按 C 超时取消一次；
- 纯 VAD 无文本或仅单字不触发 C 超时（避免把噪声/回声误当用户讲话）；
- 正常不同内容的用户语音仍经 A 类 + 3 tick 取消，并标记 barge_via=asr_A。

说明：本文件为状态机/模拟文本测试（sim_text + VAD 注入），不冒充真实音频或真人声学测试；
真实 Chromium + WebSocket 合成/TTS 音频验证见 r5_2_eval 证据。
"""
import asyncio

from conftest import make_harness
from backend.session import BARGE_POLICY_PRESETS


def fake_playing(s, whisper_text="今天我答辩的题目是基于深度学习的智能耳返提词系统",
                 est_ms=5000, window_s=10.0):
    s.play_state = {"whisper_id": "w_t", "state": "playing", "started_at": s._now(),
                    "est_duration_ms": est_ms, "updated_at": None, "stale_events": 0}
    s._echo_guard = {"active": True, "text": whisper_text, "until": s._now() + window_s}
    s._reset_asr_evidence()


async def tick_vad(s, n, step=0.11):
    for _ in range(n):
        s.last_vad_activity = s._now()
        await s._tick()
        await asyncio.sleep(step)


def barge_cancels(h):
    return [m for m in h.events
            if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]


class TestJointEvidenceR52:
    async def _run(self, fn):
        h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
        s = h.session
        await s.start()
        # 本文件验证 Round 5.2 joint_c3 机制（现为可回滚策略）；默认策略 r53_b_vad_confirm
        # 的 3 tick 前移行为由 tests/test_barge_r53_candidates.py 覆盖。
        s._barge_policy = dict(BARGE_POLICY_PRESETS["joint_c3"])
        s._barge_policy["name"] = "joint_c3"
        try:
            await fn(h, s)
        finally:
            s.close()

    def test_single_and_two_char_hallucination_are_not_user_evidence(self):
        async def fn(h, s):
            fake_playing(s)
            assert s._barge_policy["mode"] == "joint", "应启用联合证据判定（默认 r53_b_vad_confirm 基于 C3）"
            await s.sim_text("人", True)
            assert s._recent_asr_is_echo is False
            assert s._evidence_kind(s._recent_asr_text, s._now()) == "C"
            assert s._barge_allowed(s._now()) is False
            await tick_vad(s, 4)  # ~0.44s，短于 C 观察窗口
            assert barge_cancels(h) == [], "单字幻觉不得触发 barge"

            fake_playing(s)
            await s.sim_text("好的", True)
            assert s._evidence_kind(s._recent_asr_text, s._now()) == "C"
            assert s._barge_allowed(s._now()) is False
            await tick_vad(s, 5)
            assert barge_cancels(h) == [], "两字短语音不得在观察窗口内触发 barge"
        asyncio.run(self._run(fn))

    def test_echo_prefix_containment_guarded(self):
        async def fn(h, s):
            fake_playing(s)
            # 真实 ASR 回声常见带上一句残留前缀“人”的回声前缀 partial
            await s.sim_text("人今天我答辩的题目是", True)
            assert s._recent_asr_is_echo is False, "对齐层仍保持 R5.1 语义（允许用户按提示接话恢复）"
            assert s._barge_echo_suspect("人今天我答辩的题目是", s._now()) is True, \
                "打断证据层：包含度≥0.65 应判为疑似回声"
            assert s._evidence_kind(s._recent_asr_text, s._now()) == "B"
            assert s._barge_allowed(s._now()) is False
            await tick_vad(s, 6)
            assert barge_cancels(h) == [], "回声前缀不得触发 barge"
        asyncio.run(self._run(fn))

    def test_a_evidence_requires_freshness_and_stability(self):
        async def fn(h, s):
            fake_playing(s)
            now = s._now()
            # 首次 len>=3 文本（未稳定）：C，不应放行
            s._record_asr_evidence("下面我说", now, stable=False)
            s._recent_asr_is_echo = False
            s._recent_asr_at = now - 0.9  # 陈旧证据
            assert s._evidence_kind(s._recent_asr_text, now) == "C"
            assert s._barge_allowed(now) is False, "陈旧 ASR 证据不得放行"

            fake_playing(s)
            now = s._now()
            s._record_asr_evidence("下面我说", now, stable=False)
            s._recent_asr_is_echo = False
            assert s._evidence_kind(s._recent_asr_text, now) == "C", "未确认稳定前仍为 C"
            s._record_asr_evidence("下面我说", now, stable=False)
            s._recent_asr_is_echo = False
            assert s._evidence_kind(s._recent_asr_text, s._now()) == "A"
            assert s._barge_allowed(s._now()) is True

            # 单调续写（前缀扩展）视为稳定，避免 ASR 正常多吐一个字恰好撞上 tick 时清零进度
            fake_playing(s)
            now = s._now()
            s._record_asr_evidence("下面我", now, stable=False)
            s._recent_asr_is_echo = False
            assert s._evidence_kind(s._recent_asr_text, now) == "C"  # 首次 len=3 仍需稳定确认
            s._record_asr_evidence("下面我说", now + 0.02, stable=False)
            s._recent_asr_is_echo = False
            assert s._evidence_kind(s._recent_asr_text, now + 0.02) == "A"
        asyncio.run(self._run(fn))

    def test_c_bounded_window_with_short_text_cancels_once(self):
        async def fn(h, s):
            fake_playing(s)
            await s.sim_text("好的", True)  # C 类两字短文本
            # 持续 VAD 超过 C 观察窗口（0.8s）+ 3 tick
            await tick_vad(s, 16)
            cancels = barge_cancels(h)
            assert len(cancels) == 1, "C 类不得被永久压制：有界观察窗口超时后应取消一次"
            st = cancels[0].get("server_timing") or {}
            assert st.get("barge_via") == "c_timeout"
            assert st.get("vad_ticks_required") == 3
            assert (st.get("c_elapsed_ms_at_cancel") or 0) >= 800
        asyncio.run(self._run(fn))

    def test_pure_vad_or_single_char_never_c_timeout(self):
        async def fn(h, s):
            fake_playing(s)
            # 完全无 ASR 文本：持续 VAD 不触发 C 超时（保护纯回声/噪声）
            await tick_vad(s, 16)
            assert barge_cancels(h) == [], "无文本证据的持续 VAD 不得借 C 超时取消"

            fake_playing(s)
            await s.sim_text("人", True)  # 单字不满足 C 超时最短文本
            await tick_vad(s, 16)
            assert barge_cancels(h) == [], "单字残留不得借 C 超时取消"
        asyncio.run(self._run(fn))

    def test_distinct_fresh_text_barges_via_asr_a_three_ticks(self):
        async def fn(h, s):
            fake_playing(s)
            await s.sim_text("下面我说一下实验进展", True)
            assert s._barge_allowed(s._now()) is True
            await tick_vad(s, 4)
            cancels = barge_cancels(h)
            assert len(cancels) == 1
            st = cancels[0].get("server_timing") or {}
            assert st.get("vad_ticks_required") == 3
            assert st.get("barge_via") == "asr_A"
            assert s.play_state["state"] == "stopping"
        asyncio.run(self._run(fn))
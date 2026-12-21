"""Round 5.1 回归测试：Barge-in 回声保护不得被陈旧的上一段 ASR 文本绕过。

缺陷（R5.1 真实浏览器 + 合成 WS 注入发现）：
- 上一句（cue0）的 ASR partial 文本留在 _recent_asr_text 且 _recent_asr_is_echo=False；
- 新耳语发出 / play_started 后，回声窗口内只要有 VAD 活动（即使只是 TTS 回声、复述原文或短噪声），
  _barge_allowed() 读到旧文本就放行，3 个 tick 后误取消播放（实测 ~219ms barge）。
修复：
- 发出新耳语时与收到 play_started 时，清空 _recent_asr_text 并重置 _recent_asr_is_echo=True，
  窗口内必须等待当前播放期间的新 ASR 证据；新证据若为同文本回声仍被重叠度保护。
"""
import asyncio

from conftest import make_harness


def _playing_queued(s, whisper_id="w1"):
    s.play_state = {"whisper_id": whisper_id, "state": "queued", "started_at": None,
                    "est_duration_ms": 2000, "updated_at": None, "stale_events": 0}
    s._echo_guard = {"active": True, "text": "今天我答辩的题目是", "until": s._now() + 5.0}


async def _tick_vad(s, n=4, step=0.11):
    for _ in range(n):
        s.last_vad_activity = s._now()
        await s._tick()
        await asyncio.sleep(step)


def barge_cancels(h):
    return [m for m in h.events
            if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]


class TestBargeStaleEvidence:
    async def _run(self, fn):
        h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
        s = h.session
        await s.start()
        try:
            await fn(h, s)
        finally:
            s.close()

    def test_stale_text_cleared_on_play_started_no_false_barge(self):
        async def fn(h, s):
            _playing_queued(s)
            # 模拟上一句留存下来的非回声 ASR 证据
            s._recent_asr_text = "各位老师好我是今天的答辩人"
            s._recent_asr_is_echo = False
            assert s._barge_allowed(s._now()) is True  # 修复前：旧文本会让回声窗口放行
            await s.on_play_event("play_started", "w1")
            assert s._recent_asr_text == "", "play_started 必须清空上一段陈旧 ASR 文本"
            assert s._recent_asr_is_echo is True
            assert s._barge_allowed(s._now()) is False, "当前播放窗口没有新文本证据时不得放行"
            await _tick_vad(s, 5)
            assert barge_cancels(h) == [], "只有陈旧文本时，VAD 活跃不得误触发 Barge-in"
            assert s.play_state["state"] == "playing"
        asyncio.run(self._run(fn))

    def test_fresh_different_text_still_barges(self):
        async def fn(h, s):
            _playing_queued(s)
            await s.on_play_event("play_started", "w1")
            # 当前播放期间用户说了不同内容（低重合文本）
            await s.sim_text("下面汇报我的毕业设计", True)
            assert s._recent_asr_text == "下面汇报我的毕业设计"
            assert s._recent_asr_is_echo is False
            assert s._barge_allowed(s._now()) is True
            await _tick_vad(s, 4)
            assert len(barge_cancels(h)) == 1, "新的非回声用户语音证据应正常触发一次打断"
            assert barge_cancels(h)[0].get("server_timing", {}).get("vad_ticks_required") == 3
            assert s.play_state["state"] == "stopping"
        asyncio.run(self._run(fn))

    def test_fresh_echo_text_still_guarded(self):
        async def fn(h, s):
            _playing_queued(s)
            await s.on_play_event("play_started", "w1")
            await s.sim_text("今天我答辩的题目是", True)  # 与回声文本完全重合
            assert s._recent_asr_is_echo is True
            await _tick_vad(s, 5)
            assert barge_cancels(h) == [], "当前窗口内的同文本回声仍应被回声保护拦截"
            assert s.play_state["state"] == "playing"
        asyncio.run(self._run(fn))
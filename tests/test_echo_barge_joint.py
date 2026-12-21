"""回声保护与 Barge-in 联合审计（Round 4.1 任务三，T01–T12）。

性质：状态机模拟测试（sim 文本 + VAD 注入，无真实音频）。
更高级别的验证（合成音频管线、浏览器实际播放、真人声学）分别由
tools/evaluation 的 WS 评测与真人实验承担，本文件不冒充之。
"""
import asyncio

from backend.script_model import normalize_text
from conftest import make_harness


def fake_playing(s, whisper_text, est_ms=2000, window_s=5.0):
    """构造播放中状态：耳语文本 + 回声窗口（时长可控）。"""
    s.play_state = {"whisper_id": "w_t", "state": "playing", "started_at": s._now(),
                    "est_duration_ms": est_ms, "updated_at": None, "stale_events": 0}
    s._echo_guard = {"active": True, "text": normalize_text(whisper_text),
                     "until": s._now() + window_s}
    s._recent_asr_text = ""
    s._recent_asr_is_echo = True


async def tick_vad(s, n=4, step=0.11):
    for _ in range(n):
        s.last_vad_activity = s._now()
        await s._tick()
        await asyncio.sleep(step)


def barge_cancels(h):
    return [m for m in h.events
            if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]


class TestJointTScenarios:
    async def _run(self, scenario, assert_fn):
        h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
        s = h.session
        await s.start()
        await scenario(h, s)
        await assert_fn(h, s)
        s.close()

    def test_T01_pure_echo_no_barge(self):
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.sim_text("我是今天的答辩人", True)      # 纯回声文本
            await tick_vad(s, 5)
        async def assert_fn(h, s):
            assert barge_cancels(h) == [], "纯回声不得触发 Barge-in 自取消"
            assert s.play_state["state"] == "playing", "无打断时保持播放状态"
            assert s._echo_suspect_count >= 1, "回声应被标记"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T02_T03_T04_user_speaks_during_playback_interrupts(self):
        """T02/T03/T04：播放中（窗口内）用户说不同内容 → 必须真正打断。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人", est_ms=2000, window_s=8.0)
            await asyncio.sleep(0.1)                          # 播放 200ms 后开口
            await s.sim_text("今天我答辩的题目是", True)      # 不同内容 → 用户证据
            await tick_vad(s, 4)
        async def assert_fn(h, s):
            cancels = barge_cancels(h)
            assert len(cancels) == 1, f"播放中用户开口必须打断（T02–T04），实际 {len(cancels)}"
            assert s.play_state["state"] == "stopping"
            assert cancels[0]["barge_ms"] is not None
        asyncio.run(self._run(scenario, assert_fn))

    def test_T05_exact_repeat_not_interrupting_boundary(self):
        """T05：复述与 TTS 完全一致 → 与回声不可区分，窗口内不打断（能力边界），
        窗口过期后恢复处理（不永久过滤）。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人", window_s=3.0)
            await s.sim_text("我是今天的答辩人", True)
            await tick_vad(s, 5)
            # 窗口过期后复述恢复正常处理
            s._echo_guard = {"active": True, "text": normalize_text("我是今天的答辩人"),
                             "until": s._now() - 1.0}
            s._recent_asr_is_echo = True
            await s.sim_text("我是今天的答辩人", True)
        async def assert_fn(h, s):
            assert barge_cancels(h) == [], "复述原文与回声不可区分：窗口内不打断（记录为边界）"
            assert s.aligner.pos > 0, "窗口过期后复述应正常进入对齐（不被永久过滤）"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T06_partial_overlap_below_threshold_interrupts(self):
        """T06：部分一致（重合度 < 0.75）→ 视为用户语音，可以打断。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.sim_text("今天天气真的不错", True)        # 低重合
            await tick_vad(s, 4)
        async def assert_fn(h, s):
            assert len(barge_cancels(h)) == 1, "低重合文本是用户语音，应打断"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T06b_high_overlap_interrupts_not(self):
        """T06 补充：接近完整重合（≥0.75）→ 疑似回声，不打断。
        （前缀复述 <0.75 是产品核心接话流程，必须放行并打断——
        见 test_T06_partial_overlap_below_threshold_interrupts。）"""
        async def scenario(h, s):
            whisper_text = "我是今天的答辩人请大家多多指教"     # 16 字
            fake_playing(s, whisper_text)
            await s.sim_text("我是今天的答辩人请大家多", True)  # 13/16 = 0.8125 ≥ 0.75
            await tick_vad(s, 5)
        async def assert_fn(h, s):
            assert barge_cancels(h) == [], "接近完整重合按疑似回声处理（防自取消）"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T07_different_content_interrupts(self):
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.sim_text("下面我讲一下研究背景", True)
            await tick_vad(s, 4)
        async def assert_fn(h, s):
            assert len(barge_cancels(h)) == 1
        asyncio.run(self._run(scenario, assert_fn))

    def test_T08_simultaneous_speech_interrupts_once(self):
        """T08：用户与 TTS 同时发声 → 用户文本证据触发一次打断（stopping 防抖）。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.sim_text("我接着说第二部分", True)
            await tick_vad(s, 8)                              # 持续语音
        async def assert_fn(h, s):
            assert len(barge_cancels(h)) == 1, "同时发声应触发一次打断（防抖）"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T09_after_play_done_normal_resume(self):
        """T09：播放结束后立即开口 → 无 Barge（无播放可打断），走正常进度。
        （注：从稿首起跳的短句会被跳段最小证据门槛抑制，真实场景连续讲述
        会累积证据，此处按真实场景喂完整句。）"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.on_play_event("play_done", "w_t")          # 播放完成
            await s.sim_text("今天我答辩的题目是基于深度学习的智能耳返提词系统", True)
            await tick_vad(s, 5)
        async def assert_fn(h, s):
            assert barge_cancels(h) == [], "播放结束后不应有 Barge 取消"
            assert s.play_state["state"] == "completed"
            assert s.aligner.pos > 0, "结束后开口应正常推进"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T10_residual_echo_after_cancel_suppressed(self):
        """T10：取消后的残余回声（0.3s 尾巴窗口）→ 文本重合被抑制，不产生新取消。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.on_play_event("play_cancelled", "w_t")     # 残余窗口 0.3s
            await s.sim_text("我是今天的答辩人", True)
            await tick_vad(s, 5)
        async def assert_fn(h, s):
            assert barge_cancels(h) == []
            assert s.aligner.pos == 0, "残余回声不得推进讲稿"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T11_short_noise_no_barge(self):
        """T11：短噪声/呼吸（VAD < 300ms）不打断；窗口内无文本证据的持续噪声也不打断。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await tick_vad(s, 2)                              # 仅 2 tick（<300ms）
            await asyncio.sleep(0.5)
            await tick_vad(s, 6)                              # 持续但无文本证据
        async def assert_fn(h, s):
            assert barge_cancels(h) == [], "无文本证据的噪声不得打断"
        asyncio.run(self._run(scenario, assert_fn))

    def test_T12_repeated_whispers_and_interrupts(self):
        """T12：连续多次耳语与打断：新耳语替换旧状态，每次都能正确打断。"""
        async def scenario(h, s):
            fake_playing(s, "我是今天的答辩人")
            await s.sim_text("今天讲第一部分", True)
            await tick_vad(s, 4)                              # 第一次打断
            assert s.play_state["state"] == "stopping"
            fake_playing(s, "第二部分，我们来看方法")         # 第二次耳语（新 id）
            await s.sim_text("老师请问一个问题", True)
            await tick_vad(s, 4)                              # 第二次打断
        async def assert_fn(h, s):
            cancels = barge_cancels(h)
            assert len(cancels) == 2, f"连续两次打断应各触发一次，实际 {len(cancels)}"
            assert s.play_state["state"] == "stopping"
        asyncio.run(self._run(scenario, assert_fn))

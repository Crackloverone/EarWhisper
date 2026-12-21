"""Round 4 阶段管理 / 播放生命周期 / 回声保护 / Barge-in 逻辑层测试。"""
import asyncio

from backend.script_model import normalize_text
from conftest import make_harness


class TestPhaseGating:
    def test_qa_phase_no_alignment_no_whisper(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.set_phase("qa")
            pos0 = s.aligner.pos
            # 问答阶段：老师讲话（哪怕与稿本有关）不得推进对齐
            await s.sim_text("现有的屏幕提词器需要一直盯着屏幕眼神会飘", True)
            assert s.aligner.pos == pos0, "问答阶段不得推进讲稿对齐"
            assert s.align_committed == "", "问答文本不得污染对齐上下文"
            s.sim_settle()
            w = await h.wait_type("whisper", timeout=2.5)
            assert w is None, "问答阶段不得触发耳语"
            # 切回陈述阶段：恢复对齐
            await s.set_phase("presentation")
            await s.sim_text("现有的屏幕提词器需要一直盯着屏幕眼神会飘", True)
            assert s.aligner.pos > pos0, "返回陈述阶段后应恢复对齐"
            s.close()
        asyncio.run(run())

    def test_phase_switch_cancels_pending_and_keeps_pos(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.sim_text("各位老师好我是今天的答辩人", True)
            pos0 = s.aligner.pos
            await s.set_phase("feedback")
            assert s.aligner.pos == pos0, "阶段切换保留讲稿位置"
            assert s.align_committed == s.script.norm[:pos0], "切换后对齐上下文重置为稿本前缀"
            phases = [m for m in h.events if m.get("type") == "phase"]
            assert phases and phases[-1]["phase"] == "feedback"
            s.close()
        asyncio.run(run())


class TestPlayLifecycle:
    def test_play_events_and_stale_guard(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.sim_text("各位老师好", True)
            s.sim_settle()
            w = await h.wait_type("whisper", timeout=5.0)
            assert w is not None
            assert s.play_state["state"] == "queued"
            assert s.play_state["whisper_id"] == w["id"]
            await s.on_play_event("play_started", w["id"])
            assert s.play_state["state"] == "playing"
            assert s.play_state["started_at"] is not None
            # 过期事件不得污染当前播放
            await s.on_play_event("play_done", "w_stale")
            assert s.play_state["stale_events"] == 1
            assert s.play_state["state"] == "playing"
            # 当前耳语正常完成
            await s.on_play_event("play_done", w["id"])
            assert s.play_state["state"] == "completed"
            states = [m for m in h.events if m.get("type") == "play_state"]
            assert [m["state"] for m in states] == ["playing", "completed"]
            s.close()
        asyncio.run(run())


class TestEchoProtection:
    def test_echo_suspect_suppresses_progress_but_not_recording_path(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.sim_text("各位老师好", True)          # pos=5
            echo_text = normalize_text("我是今天的答辩人")
            s.play_state = {"whisper_id": "w_echo", "state": "playing",
                            "started_at": s._now(), "est_duration_ms": 3000,
                            "updated_at": None, "stale_events": 0}
            s._echo_guard = {"active": True, "text": echo_text, "until": s._now() + 10.0}
            pos0 = s.aligner.pos
            # 与播放中耳语文本一致 → 疑似回声：不进对齐、不触发恢复
            await s.sim_text("我是今天的答辩人", True)
            assert s.aligner.pos == pos0, "疑似回声不得推进进度"
            assert s._echo_suspect_count >= 1
            # 时间轴计数不受影响（录音旁路语义由 recorder 承担，sim 无音频）
            # 窗口过期后同样文本恢复正常处理（用户真实复述不被永久过滤）
            s._echo_guard = {"active": True, "text": echo_text, "until": s._now() - 1.0}
            await s.sim_text("我是今天的答辩人", True)
            assert s.aligner.pos > pos0, "窗口过期后用户复述应正常进入对齐"
            s.close()
        asyncio.run(run())

    def test_different_text_during_window_is_not_echo(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.sim_text("各位老师好", True)
            s.play_state = {"whisper_id": "w_e2", "state": "playing", "started_at": s._now(),
                            "est_duration_ms": 3000, "updated_at": None, "stale_events": 0}
            s._echo_guard = {"active": True, "text": normalize_text("我是今天的答辩人"),
                             "until": s._now() + 10.0}
            pos0 = s.aligner.pos
            # 播放窗口内说不同内容 → 用户真实语音，必须保留
            await s.sim_text("今天我答辩的题目是", True)
            assert s.aligner.pos > pos0, "窗口内不同文本是用户语音，不得过滤"
            assert s._echo_suspect_count == 0
            s.close()
        asyncio.run(run())


class TestBargeIn:
    def test_vad_activity_during_playback_triggers_cancel(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            s.play_state = {"whisper_id": "w_b", "state": "playing", "started_at": s._now(),
                            "est_duration_ms": 3000, "updated_at": None, "stale_events": 0}
            s._echo_guard = {"active": False, "text": "", "until": -1e9}
            for _ in range(6):                        # 模拟持续语音活动
                s.last_vad_activity = s._now()
                await s._tick()
                await asyncio.sleep(0.12)
            cancels = [m for m in h.events if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]
            assert len(cancels) == 1, "播放中持续语音活动应触发 Barge-in 取消（且仅一次）"
            assert s.play_state["state"] == "stopping", "Barge-in 后应进入 stopping 防抖状态"
            assert s.stats.get("barge_ms") is not None
            assert cancels[0]["audio_offset_ms"] >= 0
            s.close()
        asyncio.run(run())

    def test_no_barge_when_not_playing(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            s.play_state = {"whisper_id": None, "state": "idle", "started_at": None,
                            "est_duration_ms": 0, "updated_at": None, "stale_events": 0}
            for _ in range(5):
                s.last_vad_activity = s._now()
                await s._tick()
                await asyncio.sleep(0.12)
            cancels = [m for m in h.events if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]
            assert cancels == []
            s.close()
        asyncio.run(run())

    def test_echo_window_blocks_barge_without_user_text_evidence(self):
        """回声窗口内、无"不同于耳语文本"的用户文本证据时，语音活动不得触发
        Barge-in（防自取消循环）。窗口内不同文本的打断见 test_echo_barge_joint.py。"""
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            s.play_state = {"whisper_id": "w_b2", "state": "playing", "started_at": s._now(),
                            "est_duration_ms": 3000, "updated_at": None, "stale_events": 0}
            s._echo_guard = {"active": True, "text": "x", "until": s._now() + 10.0}
            for _ in range(5):
                s.last_vad_activity = s._now()
                await s._tick()
                await asyncio.sleep(0.12)
            cancels = [m for m in h.events if m.get("type") == "whisper_cancel" and m.get("reason") == "barge"]
            assert cancels == [], "回声窗口内不得触发 Barge-in"
            s.close()
        asyncio.run(run())

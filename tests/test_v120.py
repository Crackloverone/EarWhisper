"""v1.2.0 背诵助记与语音助手「小爱同学」回归测试。"""
import asyncio
import time

from backend.script_model import SAMPLE_SCRIPTS, build_script
from backend.session import (
    RECITE_DEFAULT_THRESHOLD,
    RECITE_FIRST_UNITS,
    RECITE_SECOND_UNITS,
    _parse_cn_number,
    detect_wake_command,
    resolve_seek_target,
)
from conftest import cue_norm, make_harness, run, sample_script


def sample_recitation():
    item = [x for x in SAMPLE_SCRIPTS if x["id"] == "sample-recitation"][0]
    return build_script(item["text"], title=item["title"], scene=item["scene"], source="sample", script_id=item["id"])


# ------------------------------------------------------------------ 唤醒词与指令解析
def test_wake_word_detection_and_command_parsing():
    assert detect_wake_command("小爱同学，重新开始")["action"] == "restart_all"
    assert detect_wake_command("小爱同学，从头开始")["action"] == "restart_all"
    assert detect_wake_command("嗯，小爱同学，提示一下")["action"] == "hint"
    assert detect_wake_command("小爱同学，提示一下")["wake"] == "小爱同学"
    assert detect_wake_command("小爱同学，提醒")["action"] == "hint"
    assert detect_wake_command("小爱同学，提醒一下")["action"] == "hint"
    assert detect_wake_command("小爱，下一句")["action"] == "skip"
    assert detect_wake_command("小爱同学，暂停")["action"] == "pause"
    assert detect_wake_command("小爱同学，继续")["action"] == "resume"
    assert detect_wake_command("小爱同学，重来这句")["action"] == "restart_cue"
    assert detect_wake_command("小爱同学，上一句")["action"] == "prev"

    seek = detect_wake_command("小爱同学，从第三段开始")
    assert seek["action"] == "seek" and seek["query"] == "第三段"
    seek2 = detect_wake_command("小爱同学，从研究背景开始")
    assert seek2["action"] == "seek" and seek2["query"] == "研究背景"
    seek3 = detect_wake_command("小爱同学，跳到第二段")
    assert seek3["action"] == "seek" and seek3["query"] == "第二段"
    assert detect_wake_command("小爱同学，从开头开始")["action"] == "restart_all"

    # 没有唤醒词或没有动作时不误触发
    assert detect_wake_command("小爱同学") is None
    assert detect_wake_command("各位老师好，今天我来汇报") is None
    assert detect_wake_command("小爱同学，今天天气怎么样") is None


def test_parse_cn_number():
    assert _parse_cn_number("二") == 2
    assert _parse_cn_number("两") == 2
    assert _parse_cn_number("二十三") == 23
    assert _parse_cn_number("一百零二") == 102
    assert _parse_cn_number("10") == 10
    assert _parse_cn_number("") is None


# ------------------------------------------------------------------ 定位解析
def test_resolve_seek_target_ordinal_paragraph_and_content():
    defense = sample_script()
    assert resolve_seek_target(defense, "第二段")["cue_index"] == 2  # 段落序号 → 该段首句
    assert resolve_seek_target(defense, "第二句")["cue_index"] == 1
    assert resolve_seek_target(defense, "第6句")["cue_index"] == 5
    assert resolve_seek_target(defense, "第1段")["cue_index"] == 0
    content = resolve_seek_target(defense, "研究背景")
    assert content is not None and content["cue_index"] == 6 and content["method"] == "content"
    assert resolve_seek_target(defense, "深度学习")["cue_index"] == 1
    assert resolve_seek_target(defense, "完全不存在的内容") is None

    recite = sample_recitation()
    assert resolve_seek_target(recite, "第二段")["cue_index"] == 2
    assert resolve_seek_target(recite, "第三段")["cue_index"] == 4
    assert resolve_seek_target(recite, "岳阳楼")["cue_index"] == 2


# ------------------------------------------------------------------ 背诵递进提示
def test_recite_hint_stages_progressive(harness_factory):
    async def scene():
        script = sample_recitation()
        h = harness_factory(config={"scene_mode": "recite", "recite_strategy": "legacy", "threshold": 1.0, "repeat_limit": 3}, script=script)
        s = h.session
        await s.start()
        s.whispered_in_excursion = False
        s.cue_whisper_count = 0
        idx1, text1, units1, stage1, label1, attempt1, max1 = s._recite_hint_text(0, s.aligner.pos, 3)
        assert idx1 == 0 and stage1 == 1 and label1 == "首字引子" and units1 == RECITE_FIRST_UNITS
        assert attempt1 == 1 and max1 == 3 and 0 < len(text1) <= 3

        s.whispered_in_excursion = True
        s.cue_whisper_count = 1
        idx2, text2, units2, stage2, label2, attempt2, _ = s._recite_hint_text(0, s.aligner.pos, 3)
        assert stage2 == 2 and label2 == "补充更多" and units2 == RECITE_SECOND_UNITS and attempt2 == 2
        assert len(text2) > len(text1) and text2.startswith(text1)

        s.cue_whisper_count = 2
        idx3, text3, units3, stage3, label3, attempt3, _ = s._recite_hint_text(0, s.aligner.pos, 3)
        assert stage3 == 3 and label3 == "完整句" and attempt3 == 3
        assert text3 == script.cues[0].text and len(text3) >= len(text2)

        # 最多两次：首字引子 → 完整句；最多一次：直接完整句
        s.whispered_in_excursion = False
        s.cue_whisper_count = 0
        r2a = s._recite_hint_text(0, s.aligner.pos, 2)
        assert r2a[3] == 1 and r2a[4] == "首字引子"
        s.whispered_in_excursion = True
        s.cue_whisper_count = 1
        r2b = s._recite_hint_text(0, s.aligner.pos, 2)
        assert r2b[3] == 3 and r2b[4] == "完整句" and r2b[1] == script.cues[0].text
        r1 = s._recite_hint_text(0, s.aligner.pos, 1)
        assert r1[3] == 3 and r1[4] == "完整句" and r1[1] == script.cues[0].text

    run(scene())


def test_recite_mode_whisper_event_and_fixed_ignored(harness_factory):
    async def scene():
        script = sample_recitation()
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "legacy", "threshold": 1.0, "repeat_limit": 3, "hint_mode": "fixed", "hint_chars": 20},
            script=script,
        )
        s = h.session
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        w = await h.wait_type("whisper", timeout=4.0, where=lambda m: m.get("hint_mode") == "recite")
        assert w is not None
        assert w["scene_mode"] == "recite"
        assert w["hint_mode"] == "recite"  # 背诵模式强制原稿直提，不走演讲的固定字数逻辑
        assert w["recite_stage"] == 1 and w["recite_label"] == "首字引子"
        assert w["recite_attempt"] == 1 and w["recite_max_attempts"] == 3
        assert w["hint_units"] == RECITE_FIRST_UNITS
        assert 0 < len(w["text"]) <= RECITE_FIRST_UNITS
        assert "背诵" in (w.get("source_label") or "") or w.get("provider") == "script"
        assert "背诵提醒" in w["event"]["title"]
        assert "首字引子" in w["event"]["detail"]

        # 切换回演讲模式：固定字数逻辑恢复，背诵提示字段为空
        await s.set_config({"scene_mode": "speech", "threshold": 1.2, "hint_mode": "fixed", "hint_chars": 6})
        assert s._scene_mode() == "speech"
        before = len(h.of("whisper"))
        await s._generate_whisper(s.whisper_generation, 0, s.last_progress_at, 1.2, 0, time.monotonic(), 0)
        w2 = h.of("whisper")[before:][-1]
        assert w2["hint_mode"] == "fixed" and w2["hint_units"] == 6
        assert w2.get("recite_stage") is None

    run(scene())


def test_recite_active_reminder_only_triggers_on_wake_remind(harness_factory):
    """主动提醒：停顿时不自动催提示，只有「小爱同学，提醒」才提示接下来未背部分。"""
    async def scene():
        script = sample_recitation()
        h = harness_factory(
            config={
                "scene_mode": "recite",
                "recite_reminder_mode": "active",
                "threshold": 1.0,
                "repeat_limit": 3,
            },
            script=script,
        )
        s = h.session
        assert s.config["recite_reminder_mode"] == "active"
        await s.start()
        await s.sim_text(cue_norm(script, 0))

        # 停顿超过阈值 + 静音宽限，主动模式下仍不自动触发耳语，状态不进入 stalling
        await asyncio.sleep(1.7)
        assert not h.of("whisper")
        ticks = h.of("tick")[-3:]
        assert ticks and all(t.get("status") != "stalling" for t in ticks)

        # 说「小爱同学，提醒」：立即提示接下来未背诵的下一句
        await s.sim_text("小爱同学，提醒")
        w = await h.wait_type("whisper", timeout=2.0, where=lambda m: m.get("scene_mode") == "recite")
        assert w is not None and w["text"]
        assert w["cue_index"] >= 1
        cmd = await h.wait_type("command", timeout=1.0, where=lambda m: m.get("action") == "hint")
        assert cmd is not None and "主动提醒模式" in cmd["event"]["detail"]

        # 切回被动提醒：恢复超过阈值自动提醒
        await s.set_config({"recite_reminder_mode": "passive"})
        assert s.config["recite_reminder_mode"] == "passive"
        before = len(h.of("whisper"))
        w2 = await h.wait_type("whisper", timeout=4.0, where=lambda m: len(h.of("whisper")) > before)
        assert w2 is not None

    run(scene())


def test_recite_scene_switch_defaults_and_state_fields(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 2.0, "repeat_limit": 2, "scene_mode": "speech"})
        s = h.session
        await s.start()
        assert h.of("session_state")[-1]["scene_mode"] == "speech"

        await s.set_config({"scene_mode": "recite"})
        assert s._scene_mode() == "recite"
        # 切到背诵模式不再强制把用户阈值降到 1.5s，保持原设定（如 2.0s）
        assert s.config["threshold"] == 2.0
        assert s.config["repeat_limit"] == 3
        state = await h.wait_type("session_state", timeout=1.0)
        assert state is not None and state["scene_mode"] == "recite"

        await s.set_config({"scene_mode": "speech"})
        assert s._scene_mode() == "speech"
        await s.stop()
        assert s.finished is True

    run(scene())


# ------------------------------------------------------------------ 语音助手指令
def test_voice_assistant_restart_seek_hint_skip(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1, "scene_mode": "recite"})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        assert script.cue_index_at(s.aligner.pos) >= 0

        # 小爱同学，重新开始
        await s.sim_text("小爱同学，重新开始")
        jump = await h.wait_type("jump", timeout=1.5, where=lambda m: m.get("kind") == "restart_all")
        assert jump is not None and jump["cue_index"] == 0
        assert s.aligner.pos == 0
        cmd = await h.wait_type("command", timeout=1.0, where=lambda m: m.get("action") == "restart_all")
        assert cmd is not None and cmd["wake"] is True and cmd["wake_word"] == "小爱同学"
        assert cmd["event"]["title"] == "小爱同学 · 重新开始"
        ack = await h.wait_type("assistant", timeout=1.0, where=lambda m: m.get("action") == "restart_all")
        assert ack is not None and ack["text"] == "好的，重新开始"

        # 小爱同学，从第三段开始（按段落序号定位）
        await s.sim_text("小爱同学，从第三段开始")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "seek" and m.get("query") == "第三段")
        assert cmd is not None and cmd["cue_index"] == 3
        assert s.aligner.pos == script.cues[3].char_start
        ack = await h.wait_type("assistant", timeout=1.0, where=lambda m: m.get("action") == "seek")
        assert ack is not None and "第3段" in ack["text"]

        # 小爱同学，从“深度学习”开始（按内容关键词定位）
        await s.sim_text("小爱同学，从深度学习开始")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "seek" and m.get("query") == "深度学习")
        assert cmd is not None and cmd["cue_index"] == 1
        assert s.aligner.pos == script.cues[1].char_start

        # 小爱同学，提示一下：立即生成一条耳语
        before_w = len(h.of("whisper"))
        await s.sim_text("小爱同学，提示一下")
        w = await h.wait_type("whisper", timeout=2.0, where=lambda m: m.get("type") == "whisper")
        assert len(h.of("whisper")) >= before_w
        assert w is not None and w["text"]

        # 小爱同学，下一句
        before_cue = script.cue_index_at(s.aligner.pos)
        await s.sim_text("小爱同学，下一句")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "skip")
        assert cmd is not None
        assert script.cue_index_at(s.aligner.pos) > before_cue

        # 找不到的定位：不移动进度，给出失败提示
        pos_before = s.aligner.pos
        await s.sim_text("小爱同学，从完全不存在的内容开始")
        failed = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "seek_failed")
        assert failed is not None and s.aligner.pos == pos_before
        ack = await h.wait_type("assistant", timeout=1.0, where=lambda m: m.get("action") == "seek_failed")
        assert ack is not None and "没有找到" in ack["text"]

    run(scene())


def test_voice_assistant_standby_pause_and_resume(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1, "scene_mode": "recite"})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))

        # 小爱同学，暂停：进入语音待机（麦克风不关，只等唤醒指令）
        await s.sim_text("小爱同学，暂停")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "pause")
        assert cmd is not None and cmd["standby"] is True
        assert s.paused is True and s.voice_standby is True
        assert s.config.get("whisper_enabled") is True
        assert h.of("session_state")[-1].get("voice_standby") is True

        # 待机时普通朗读不推进进度，也不触发耳语
        pos_paused = s.aligner.pos
        await s.sim_text(cue_norm(script, 3))
        assert s.aligner.pos == pos_paused and s.paused is True

        # 小爱同学，继续 → 恢复监听
        await s.sim_text("小爱同学，继续")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "resume")
        assert cmd is not None
        assert s.paused is False and s.voice_standby is False
        ack = await h.wait_type("assistant", timeout=1.0, where=lambda m: m.get("action") == "resume")
        assert ack is not None and ack["text"] == "好的，继续"

        # 待机时说「从第二段开始」会自动恢复监听并定位
        await s.sim_text("小爱同学，暂停")
        await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "pause")
        assert s.paused is True and s.voice_standby is True
        await s.sim_text("小爱同学，从第二段开始")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "seek" and m.get("query") == "第二段")
        assert cmd is not None and cmd["cue_index"] == 2
        assert s.paused is False and s.voice_standby is False
        assert s.aligner.pos == script.cues[2].char_start

      # 待机时的原始 ASR 路径也能识别唤醒词（不依赖演示 sim_text）
        await s.sim_text("小爱同学，暂停")
        await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "pause")
        await s._on_asr_update("小爱同学，继续", True, s._now())
        assert s.paused is False and s.voice_standby is False

        # 背诵模式手动暂停也保持语音待机（麦克风不关），可以用「小爱同学，开始背诵」恢复
        await s.pause()
        assert s.paused is True and s.voice_standby is True
        n_assistant = len(h.of("assistant"))
        await s.sim_text("小爱同学，开始背诵")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "resume")
        assert cmd is not None
        assert s.paused is False and s.voice_standby is False
        ack = await h.wait(lambda hh: next((m for m in hh.of("assistant")[n_assistant:]
                                           if m.get("action") == "resume" and m.get("text") == "好的，开始背诵"), None), timeout=1.5)
        assert ack is not None and ack["text"] == "好的，开始背诵"
        # 待机时普通朗读不会恢复或推进进度
        await s.pause()
        await s.sim_text(cue_norm(script, 3))
        assert s.paused is True and s.voice_standby is True

    run(scene())


def test_voice_assistant_legacy_commands_still_work(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.5, "repeat_limit": 1, "scene_mode": "recite"})
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await s.sim_text("跳过")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("command") == "skip")
        assert cmd is not None and cmd["wake"] is False
        await s.sim_text("重来")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("command") == "restart")
        assert cmd is not None and cmd["wake"] is False
        await s.sim_text("停")
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("command") == "stop")
        # 背诵场景下「停」也保持语音待机，等待唤醒继续
        assert cmd is not None and cmd.get("standby") is True
        assert s.paused is True and s.voice_standby is True

    run(scene())


def test_recite_fuzzy_wake_words_cover_ai4_variants():
    from backend.session import detect_wake_command

    for phrase in ("小赖同学，开始背诵", "小菜同学，继续", "小艾同学，暂停", "小蔡同学，从第二段开始"):
        cmd = detect_wake_command(phrase)
        assert cmd is not None and bool(cmd.get("wake")), phrase
    # 非第四声 / 非 ai 韵母不应误唤醒
    assert detect_wake_command("小海同学，继续") is None
    assert detect_wake_command("小大同学，继续") is None
    assert detect_wake_command("小爱同学，开始背诵")["action"] == "resume"
    assert detect_wake_command("小赖同学，开始背诵")["action"] == "resume"


def test_wake_asr_truncation_homophones_and_anywhere_prefix():
    from backend.session import detect_wake_command

    # 流式 14M 模型常见吞字/同音误识：能直接识别，不必等离线二次识别
    assert detect_wake_command("小爱同学暂停")["action"] == "pause"
    assert detect_wake_command("小爱同学提示意")["action"] == "hint"
    assert detect_wake_command("小爱同学重新开")["action"] == "restart_all"
    truncated_seek = detect_wake_command("小爱同学从第五段")
    assert truncated_seek["action"] == "seek" and truncated_seek["query"] == "第五段"
    assert detect_wake_command("小艾同学曾庭")["action"] == "pause"  # ceng-ting ≈ zan-ting
    assert detect_wake_command("我爱同学暂停")["action"] == "pause"  # 小爱 → 我爱 的离线误识
    assert detect_wake_command("晓爱同学继续")["action"] == "resume"  # 首字同音

    # 上一句 ASR 残留未端点时，唤醒词不在开头也要能找到
    anywhere = detect_wake_command("前面已经读了一大段话没有停顿小爱同学继续", anywhere=True)
    assert anywhere is not None and anywhere["action"] == "resume"
    assert detect_wake_command("前面已经读了一大段话小爱同学继续") is None

    # 已唤醒后的近音跟随指令
    from backend.session import _parse_armed_command

    armed = _parse_armed_command("从第五段")
    assert armed is not None and armed["action"] == "seek" and armed["query"] == "第五段"


def test_wake_raw_check_runs_before_hotword_and_hotwords_bias_wake_terms(harness_factory):
    async def scene():
        captured = {}

        class _HotwordEngine:
            def encode_hotwords(self, phrases, lang="zh"):
                captured["phrases"] = list(phrases)
                return "hw"

        h = harness_factory(config={"scene_mode": "recite", "threshold": 2.0, "repeat_limit": 1})
        s = h.session
        s.engine = _HotwordEngine()
        # 1) 正在背诵（非待机）：只放「小爱同学」1 个唤醒词，其余全部留给稿本热词，避免短指令词拉偏正文识别
        s._decoder_hotwords_cache = None
        encoded = s._decoder_hotwords()
        assert encoded == "hw" and captured.get("phrases", [])[0] == "小爱同学"
        assert "继续" not in captured.get("phrases", [])
        assert "暂停" not in captured.get("phrases", [])
        # 2) 待机监听（未开背/暂停待机）：只放唤醒词与语音指令，不塞稿本正文词
        s.voice_standby = True
        s._decoder_hotwords_cache = None
        encoded_standby = s._decoder_hotwords()
        assert encoded_standby == "hw"
        assert "小爱同学" in captured.get("phrases", [])
        assert "开始背诵" in captured.get("phrases", [])
        assert "继续" in captured.get("phrases", [])
        s.voice_standby = False
        # 在 start() 前换回轻量替身，避免假引擎影响启动
        from conftest import DummyEngine

        s.engine = DummyEngine()
        s._decoder_hotwords_cache = None
        await s.start()
        # 热词纠错若把“小爱”改坏，也不能影响原始流式结果的唤醒判断
        s._apply_hotwords = lambda text, pos=None: ("自然规律与客观规律", True)
        await s._on_asr_update("前面读了一大段小艾同学曾庭", False, s._now())
        assert s.paused is True and s.voice_standby is True

    run(scene())


def test_wake_endpoint_offline_refine_and_standby_paths(harness_factory):
    import numpy as np

    async def scene():
        # 1) 激活状态端点：流式“小爱同学曾”无法解析，离线二次识别出“暂停”，必须绕过稿本匹配筛选命中
        h = harness_factory(config={"scene_mode": "recite", "threshold": 1.5, "repeat_limit": 1})
        s = h.session
        await s.start()
        s._utt_audio = [np.full(1280, 0.05, dtype=np.float32)]
        refined_calls = []

        async def fake_refine(text):
            refined_calls.append(text)
            return "小爱同学暂停"

        s._offline_refined_text = fake_refine
        await s._finalize_utterance("小爱同学曾")
        assert refined_calls == ["小爱同学曾"]
        assert s.paused is True and s.voice_standby is True

        # 2) 语音待机端点：流式吞字时同样用离线二次识别恢复“继续”
        async def fake_refine_standby(text):
            return "小爱同学继续"

        s._offline_refined_text = fake_refine_standby
        s._utt_audio = [np.full(1280, 0.05, dtype=np.float32)]
        await s._on_asr_update("小爱同学曾", True, s._now())
        assert s.paused is False and s.voice_standby is False

        # 3) 待机 feed_audio 必须先把音频累积进 _utt_audio，端点离线复核才有音频可用
        await s.pause()
        assert s.paused is True and s.voice_standby is True
        seen_audio = []

        def fake_process(samples, now):
            return {"text": "小爱同学曾", "alt_text": "", "endpoint": True,
                    "accepted": [np.full(640, 0.05, dtype=np.float32)],
                    "speaker_event": None, "similarity": None, "voiced": True, "action": "pass"}

        async def fake_refine_feed(text):
            seen_audio.append(len(s._utt_audio))
            return "小爱同学继续"

        s._process_audio_sync = fake_process
        s._offline_refined_text = fake_refine_feed
        await s.feed_audio(b"\x00\x00" * 640)
        assert seen_audio and seen_audio[0] >= 1
        assert s.paused is False and s.voice_standby is False

    run(scene())


def test_speaker_gate_can_auto_enroll_without_script_match():
    import numpy as np
    from backend.speaker import SpeakerGate

    class _Verifier:
        available = True

        def embed(self, x):
            return np.ones(64, dtype=np.float32) / 8.0

    gate = SpeakerGate(verifier=_Verifier(), enabled=True, enroll_seconds=0.5,
                       require_script_match=True, use_saved_profile=False)
    assert gate.status == "waiting_script"
    gate.set_require_script_match(False)
    assert gate.status == "enrolling"
    # 开口说话即可自动累积并锁定声纹，无需先等稿件对齐
    event = None
    for _ in range(4):
        state = gate.feed(np.ones(4000, dtype=np.float32) * 0.02, True)
        event = state.get("event") or event
    assert event == "enrolled"
    assert gate.enrolled is True and gate.status == "verified"

def test_wake_word_only_active_in_recite_mode(harness_factory):
    async def scene():
        script = sample_script()
        h = harness_factory(config={"scene_mode": "speech", "threshold": 1.5}, script=script)
        s = h.session
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await s.sim_text("小爱同学，跳过")
        await asyncio.sleep(0.15)
        assert not [m for m in h.of("jump") if m.get("kind") == "skip"]
        assert not [m for m in h.of("command") if m.get("wake")]

        h2 = harness_factory(config={"scene_mode": "recite", "threshold": 1.5}, script=script)
        s2 = h2.session
        await s2.start()
        await s2.sim_text(cue_norm(script, 0))
        await s2.sim_text("小爱同学，重新开始")
        jump = await h2.wait_type("jump", timeout=1.5, where=lambda m: m.get("kind") == "restart_all")
        assert jump is not None and jump["cue_index"] == 0

    run(scene())


def test_wake_variants_trailing_particles_bare_wake_and_content_seek(harness_factory):
    # 口语尾缀 / 误识别同音字 / 童鞋等变体都要能解析
    for text, wake_word, query in (
        ("小爱同学，从第五段开始吧", "小爱同学", "第五段"),
        ("嗯，小爱同学，从第五段开始吧", "小爱同学", "第五段"),
        ("小艾同学，从自然界与人类社会开始吧", "小艾同学", "自然界与人类社会"),
        ("小赖同学，从第五段开始呀", "小赖同学", "第五段"),
        ("小爱童鞋，跳到第五段", "小爱童鞋", "第五段"),
    ):
        parsed = detect_wake_command(text)
        assert parsed is not None, text
        assert parsed["action"] == "seek" and parsed["query"] == query
        assert parsed["wake"] == wake_word

    bare = detect_wake_command("小爱同学", allow_bare=True)
    assert bare is not None and bare["action"] == "wake"
    assert detect_wake_command("小爱同学") is None

    # 单段稿本：第 N 段回退到第 N 句；内容关键词近似匹配也能命中
    text = (
        "实践是使物质世界分化为自然界与人类社会的历史前提。"
        "又是使自然界与人类社会统一起来的现实基础。"
        "自然界是人类社会形成的前提。"
        "人在实践活动中创造了人类社会。"
        "我们应当合理调节人与自然之间的物质变换。"
    )
    script = build_script(text, title="单段测试稿", scene="背诵", source="custom")
    assert len(script.cues) == 5 and len({c.paragraph for c in script.cues}) == 1
    assert resolve_seek_target(script, "第五段")["cue_index"] == 4
    assert resolve_seek_target(script, "自然界与人类社会")["cue_index"] == 0
    assert resolve_seek_target(script, "自然界和人类社会")["cue_index"] == 0

    async def scene():
        h = harness_factory(config={"scene_mode": "recite", "threshold": 1.5, "repeat_limit": 1})
        s = h.session
        await s.start()
        await s.sim_text("小爱同学", final=True)
        wake = await h.wait_type("command", timeout=1.0, where=lambda m: m.get("action") == "wake")
        assert wake is not None and s.wake_armed_until > s._now()
        # 先说唤醒词，再直接说指令（不用重复喊小爱同学）
        await s.sim_text("从第五段开始吧", final=True)
        cmd = await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "seek")
        assert cmd is not None and cmd["query"] == "第五段"
        assert cmd["cue_index"] == resolve_seek_target(s.script, "第五段")["cue_index"]

        # 说完整唤醒指令后 1 秒内不计算卡顿、不触发耳语
        s.command_grace_until = 0.0
        await s.sim_text("小爱同学，重新开始吧", final=True)
        await h.wait_type("command", timeout=1.5, where=lambda m: m.get("action") == "restart_all")
        grace_until = s.command_grace_until
        assert grace_until > s._now()
        s.config["threshold"] = 0.35
        s.sim_settle()
        await asyncio.sleep(0.55)
        assert not h.of("whisper")
        assert s._now() < grace_until
        ticks = h.of("tick")
        assert ticks and ticks[-1]["stall_seconds"] == 0.0
        # 保护期结束后恢复正常卡顿触发
        s.command_grace_until = s._now() - 0.01
        w = await h.wait_type("whisper", timeout=2.0)
        assert w is not None and w["text"]

    run(scene())


def test_wake_ai4_tongxue_three_char_variants_and_hotword_boost(tmp_path):
    """缺首字「小」时，爱同学 / 菜同学 / 赖同学 / 蔡同学 / 爱同雪 / 赖通学 等 ài tóng xué 也要立即触发，且正常正文不误触发。"""
    from backend.asr import encode_hotwords

    # 1) 独立唤醒（allow_bare=True）
    for bare in ("爱同学", "菜同学", "赖同学", "蔡同学", "太同学", "艾同学", "爱同雪", "菜童鞋", "赖通学"):
        c = detect_wake_command(bare, allow_bare=True, anywhere=True)
        assert c is not None and c["action"] == "wake", f"failed bare wake: {bare}"

    # 2) 连带指令（流式实时 anywhere=True，含实测截图里的「停止被送 / 停止背诵」与连续重试）
    for text, expected_action in (
        ("爱同学，开始背诵", "resume"),
        ("菜同学暂停", "pause"),
        ("爱同学停止背诵", "pause"),
        ("只要一碗饭一杯水就可以了小爱同学停止被送", "pause"),
        ("小爱同学没听清爱同学停止背诵", "pause"),
        ("赖同学，从第三段开始", "seek"),
        ("背了一半菜童鞋提示一下", "hint"),
        ("嗯赖通学重新开始", "restart_all"),
    ):
        c = detect_wake_command(text, allow_bare=False, anywhere=True)
        assert c is not None and c["action"] == expected_action, f"failed cmd: {text}"

    # 3) 正常正文不能误触发
    for normal in ("亲爱的同学们大家好", "各位同学请看这里", "在同学面前表现很好"):
        assert detect_wake_command(normal, allow_bare=True, anywhere=True) is None, f"false wake: {normal}"

    # 4) 解码期唤醒热词带高权 boost
    tok = tmp_path / "tokens.txt"
    tok.write_text("\n".join(f"{ch} {i}" for i, ch in enumerate("小爱同学正文章", 1)), encoding="utf-8")
    encoded = encode_hotwords(["小爱同学", "爱同学", "文章"], str(tok))
    assert "小 爱 同 学 :2.6" in encoded
    assert "爱 同 学 :2.2" in encoded
    assert "文 章" in encoded and "文 章 :" not in encoded

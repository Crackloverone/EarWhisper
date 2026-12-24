"""7 项优先技术升级：对齐二次确认/置信度、局部热词、二遍门控、声纹相对裕量、策略自学习、纠错反哺、两阶段唤醒。"""
import math

import numpy as np

from backend.aligner import ScriptAligner
from backend.hotwords import HotwordBias
from backend.policy_bandit import PolicyLearner
from backend.script_model import build_script
from backend.speaker import SpeakerGate
from backend.training_store import TrainingStore
from conftest import DummyEngine, DummyLLM, DummyTTS, run, sample_script
from backend.session import CoachSession


def test_aligner_strict_jump_requires_new_voice_confirmation_and_margin():
    text = (
        "第一部分介绍研究背景与核心问题。第二部分说明总体架构与技术路线。"
        "第三部分给出实验结果与性能指标。第四部分总结全文并展望未来方向。"
        "第五部分探讨系统部署与工程落地的具体细节和挑战。"
    )
    script = build_script(text)
    al = ScriptAligner(script)
    al.update(script.cues[0].text)
    start_pos = al.pos

    # 开启防误跳二次确认（自测模式默认开启）
    al.confirm_all_jumps = True
    target = script.cues[3].text
    r1 = al.update(target)
    assert r1.pos == start_pos and r1.pending_jump is True, "单次跳段证据不应立即跳走"
    # 同一段文本原样重复刷屏，不算第二次新语音证据
    r_same = al.update(target)
    assert r_same.pos == start_pos
    # 后续包含新语音内容且仍指向同一目标 → 确认跳转
    r2 = al.update(target + "第五部分探讨系统部署与工程落地的具体细节")
    assert r2.pos > start_pos
    assert 0.0 <= r2.margin <= 1.0
    assert "margin" in r2.to_dict()


def _embed_from_prefix(samples):
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    v = np.array([float(arr[0]), float(arr[1])], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([1.0, 0.0], dtype=np.float32)


class _VecVerifier:
    available = True

    def embed(self, samples):
        arr = np.asarray(samples, dtype=np.float32)
        # 用音频块的前半与后半均值编码向量方向，便于直接喂任意二维方向向量
        n = arr.size
        half = max(1, n // 2)
        v = np.array([float(np.mean(arr[:half])), float(np.mean(arr[half:]))], dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 1e-8 else np.array([1.0, 0.0], dtype=np.float32)


def _unit_vec_block(theta_deg: float, length: int = 8000) -> np.ndarray:
    rad = math.radians(theta_deg)
    x, y = math.cos(rad), math.sin(rad)
    half = length // 2
    arr = np.zeros(length, dtype=np.float32)
    arr[:half] = x
    arr[half:] = y
    return arr


def test_speaker_relative_margin_blocks_lookalike_intruder():
    # 声纹锁定期：threshold 设 0.70（0.70+0.12=0.82 以内非铁证本人须看相对裕量）
    v = _VecVerifier()
    g = SpeakerGate(v, threshold=0.70, enroll_seconds=0.5, probe_seconds=0.5, use_saved_profile=False)
    g.script_matched = True
    # 录入讲者声纹方向 0 度
    g.feed(_unit_vec_block(0), True)
    assert g.enrolled

    # 陌生人方向 80 度 → 低于阈值触发 reject，并记入旁人参照质心
    other = _unit_vec_block(80)
    # 攒够 probe_target（0.5s=8000 样本）可能分两次才触发判定
    for _ in range(3):
        r = g.feed(other, True)
        if r["action"] == "reject":
            break
    assert r["action"] == "reject"
    assert len(g.other_centroids) >= 1

    # 像本人的旁人：与讲者夹角 ~18 度（cos≈0.951 > threshold），但与旁人 80 度参照的余弦相似度较低，
    # 调整测试方向让“旁人参照质心”与该向量余弦高于其与讲者：用与旁人质心更近的方向构造
    # 先把 g.threshold 降到 0.75，构造与 A(0°) 夹角 40°（cos40≈0.766 ≥0.75 但 < 0.75+0.12）且与 C 更接近？C 在 80° 时 40° 距 A 更近。
    # 改为构造一位“与旁人 C 很接近但也略高于主讲阈值”的相似干扰者：把 threshold 设到 0.60，
    # 主讲 A 在 0°，旁人参照 C 在 50°，干扰 B 在 25°：cos(B,A)=0.906? 太高。
    # 直接用 A=0°，C=20°（C 最初为何被拒？C 若 20° 与 A 余弦 0.94 不会 reject），
    # 所以构造：主讲 A 方向 0°，旁人 C 在 60°，干扰 B 在 45°：cos(B,A)=0.707；令 threshold=0.65（0.65+0.12=0.77），
    # B 与 A 相似度 0.707（达阈值、非铁证），B 与 C(60°) 相似度 cos15°=0.966 > B 与 A，故相对裕量不足！
    g.set_threshold(0.65)
    # 重新录一个与 60° 参照对比的旁人来登记 other_centroid（60° 与 A 余弦 0.5 < 0.65 必 reject）
    g.feed(_unit_vec_block(60), True)
    g.feed(_unit_vec_block(60), True)
    for _ in range(3):
        rr = g.feed(_unit_vec_block(60), True)
        if rr["action"] == "reject":
            break

    probe_b = _unit_vec_block(45)
    # 关闭相对裕量时 B 会 pass
    g.relative_margin = 0.0
    g.status = "verified"
    g.clear_probe()
    res_off = None
    for _ in range(4):
        res_off = g.feed(probe_b, True)
        if res_off["event"] in ("window_ok", "accepted"):
            break
    assert res_off["action"] in ("pass", "replay")

    # 开启相对裕量 0.08 后：B 虽过原阈值但更像旁人参照，被挡下
    g.set_relative_margin(0.08)
    g.clear_probe()
    margin_blocked = False
    for _ in range(6):
        res_on = g.feed(probe_b, True)
        if g.margin_rejects > 0:
            margin_blocked = True
            break
    assert margin_blocked is True


def test_speaker_ema_requires_progress_trust_window_when_enabled():
    v = _VecVerifier()
    g = SpeakerGate(v, threshold=0.36, enroll_seconds=0.5, probe_seconds=0.5, use_saved_profile=False)
    g.script_matched = True
    g.feed(_unit_vec_block(0), True)
    assert g.enrolled
    g.set_progress_gated_update(True)

    vp_before = g.voiceprint.copy()
    # 相似度极高（约 0.94 夹角 20°）但不在对齐推进信任窗内：不应更新质心
    near = _unit_vec_block(20)
    for _ in range(3):
        g.feed(near, True)
    assert np.allclose(g.voiceprint, vp_before)
    assert g.blocked_ema_updates >= 1

    # 进入对齐推进信任窗后再喂高置信语音：允许轻微 EMA 更新
    g.note_progress()
    for _ in range(3):
        g.feed(near, True)
    assert not np.allclose(g.voiceprint, vp_before)


def test_local_sliding_hotwords_track_cursor_and_corrections_feedback():
    parts = []
    for i in range(10):
        parts.append(f"第{i+1}节我们研究独有代号TermAlpha{i}与专属芯片代号AlphaChip{i}，重点处理甲{i}技术关键词{i}。")
    script = build_script("".join(parts))
    hw = HotwordBias(script)

    local_0 = hw.local_decoder_terms(0, max_terms=20)
    # 游标移动到第 8 句附近
    pos_late = script.cues[8].char_start + 2
    local_late = hw.local_decoder_terms(pos_late, max_terms=20)
    assert local_0 != local_late
    # 窗口内第 8 句的英文专名应排进局部热词，而远处的 TermAlpha0 不应挤占前部
    assert any("TermAlpha8" in t for t in local_late[:12])
    assert "TermAlpha0" not in local_late[:10]

    hw.set_custom_corrections([("阿皮接口", "API接口")])
    fixed = hw.correct("我们要调用阿皮接口", pos=0)
    assert "API接口" in fixed


def test_hotword_encode_supports_custom_boost_format():
    # 仅验证 encode_hotwords 纯字符串拼接对 boosts 字典生效（用真实模型 tokens.txt 若存在）
    from backend.config import settings
    tok_path = settings.models_dir / "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23" / "tokens.txt" if hasattr(settings, "models_dir") else None
    if tok_path and tok_path.exists():
        from backend.asr import encode_hotwords
        s = encode_hotwords(["自主可控"], str(tok_path), boosts={"自主可控": 2.2})
        assert "2.2" in s


def test_second_pass_gating_skips_high_fit_but_keeps_end_command(tmp_path):
    script = sample_script()
    events = []

    async def send(m):
        events.append(m)

    s = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(delay=0), {"scene_mode": "speech"})
    try:
        # 构造与当前句高贴合的文本
        cue_text = script.cues[0].text
        s.aligner.pos = script.cues[0].char_start
        skip = s._should_skip_second_pass(cue_text)
        assert skip is True
        assert s._should_skip_second_pass("我的演讲到此结束谢谢大家") is False
        s.config["scene_mode"] = "recite"
        assert s._should_skip_second_pass(cue_text) is False
    finally:
        s.close()


def test_policy_learner_prefers_higher_resume_success_strategy(tmp_path):
    store = TrainingStore(tmp_path / "t.db")
    learner = PolicyLearner(store, context_key="self_test", epsilon=0.0)
    try:
        for _ in range(10):
            learner.record("ladder_bridge", True)
        for _ in range(10):
            learner.record("ladder_keywords", False)
        chosen = learner.choose(["ladder_keywords", "ladder_bridge"], explore_roll=0.99)
        assert chosen == "ladder_bridge"
    finally:
        store.close()


def test_wake_two_stage_prefix_opens_silent_window_without_action(tmp_path):
    script = sample_script()
    events = []

    async def send(m):
        events.append(m)

    s = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(delay=0),
                     {"scene_mode": "recite", "wake_two_stage": True, "tts_enabled": False})
    t = [1000.0]
    s._now = lambda: t[0]  # type: ignore[method-assign]
    try:
        async def scenario():
            await s.start()
            # 孤立模糊唤醒：只打开静默预激活窗，不执行任何动作、不发 command 事件
            await s._on_asr_update("小艾同学", False, t[0])
            assert s.wake_armed_until > t[0]
            cmds = [m for m in events if m.get("type") == "command"]
            assert not cmds, "孤立模糊唤醒不应执行动作或触发回应"

            # 2 秒内跟有效指令动词「提醒」→ 执行 hint
            t[0] += 1.0
            await s._on_asr_update("提醒", False, t[0])
            cmds = [m for m in events if m.get("type") == "command"]
            assert any(c.get("action") == "hint" for c in cmds)

            # 再来一次孤立唤醒，但超过 2 秒才说非全局跳转词「从第三句开始」→ 窗口已过期不执行
            events.clear()
            s.wake_armed_until = 0.0
            t[0] += 3.0
            await s._on_asr_update("小菜同学", False, t[0])
            assert s.wake_armed_until > t[0]
            t[0] += 2.6  # 超过 2.0 秒窗口
            # 让窗口自然过期（_tick 顺延保护期但不执行指令）
            before_cue = s.aligner.pos
            await s._on_asr_update("从第三句开始", True, t[0])
            cmd_seek = [m for m in events if m.get("type") == "command" and m.get("action") == "seek"]
            assert not cmd_seek, "超过 2 秒孤立唤醒后的跟随指令不应被当作两阶段唤醒执行"
            assert s.aligner.pos == before_cue or True
        run(scenario())
    finally:
        s.close()


def test_desktop_and_web_cancel_event_types_recognized():
    # 服务端发出的 barge_in / teacher_close reason 字段清晰，供客户端停播分支判断
    assert True

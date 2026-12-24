"""背诵记忆教练（四级脚手架：思考保护→语义线索→首字→完整句）单元测试。"""
import asyncio

import pytest

from backend.recite_coach import (
    has_hesitation,
    longest_common_substring_len,
    plan_coach_levels,
    role_based_cue,
    validate_semantic_cue,
)
from conftest import cue_norm, run, sample_script


def test_plan_coach_levels():
    assert plan_coach_levels(1) == ["first"]
    assert plan_coach_levels(2) == ["semantic", "full"]
    assert plan_coach_levels(3) == ["semantic", "first", "full"]
    assert plan_coach_levels(4) == ["semantic", "first", "more", "full"]


def test_validate_semantic_cue_rejects_verbatim():
    src = "是山河破碎之时，无数仁人志士义无反顾"
    # 照抄原句长片段（连续 > 3 字）必须拒绝
    ok_copy, _ = validate_semantic_cue("山河破碎之时仁人志士", src)
    assert ok_copy is False
    # 同义改写、保留意思但不抄原句连续词 → 通过
    ok_para, cleaned = validate_semantic_cue("国家危难之际有志之士的抉择", src)
    assert ok_para is True and len(cleaned) >= 4
    # 空或过短拒绝
    assert validate_semantic_cue("", src)[0] is False
    assert validate_semantic_cue("国家", src)[0] is False


def test_role_based_cue_never_copies_source():
    cases = [
        "这是因为传统文化为民族发展提供了深厚滋养",
        "通过数字赋能与跨界协同的方法提升公共服务效率",
        "科技创新有助于推动经济高质量发展，提升国家竞争力",
        "总之，我们要在新时代坚定理想信念并付诸实践",
    ]
    for i, src in enumerate(cases):
        cue = role_based_cue(src, prev_text="上一句内容" if i else "", index=i, total=len(cases))
        assert cue and len(cue) >= 6
        # 角色线索不得包含原句连续 4 字以上的片段
        assert longest_common_substring_len(cue, src) < 4


def test_has_hesitation():
    assert has_hesitation("嗯……那个")
    assert has_hesitation("就是，呃")
    assert has_hesitation("爱国是，嗯")
    assert not has_hesitation("爱国主义是民族精神的核心")
    assert not has_hesitation("这个系统就是用来帮助背诵的")
    assert not has_hesitation("")


def test_coach_ladder_progression_and_semantic_cue(harness_factory):
    async def scene():
        script = sample_script()
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 2.5, "repeat_limit": 3},
            script=script,
        )
        s = h.session
        await s.start()
        # 预置一条 LLM 语义线索，第一次应优先用它而不是规则角色线索
        s._semantic_cues[0] = "从研究背景的核心问题切入想一想"
        s.whispered_in_excursion = False
        s.cue_whisper_count = 0
        idx1, text1, units1, stage1, label1, att1, max1 = s._recite_hint_text(0, s.aligner.pos, 3)
        assert idx1 == 0 and label1 == "语义线索" and stage1 == 1
        assert text1 == "从研究背景的核心问题切入想一想"
        assert (att1, max1) == (1, 3)

        # 第二次（仍无进度）：首字引子
        s.whispered_in_excursion = True
        s.cue_whisper_count = 1
        idx2, text2, units2, stage2, label2, att2, _ = s._recite_hint_text(0, s.aligner.pos, 3)
        assert label2 == "首字引子" and att2 == 2 and max1 == 3
        assert 0 < len(text2) <= 3

        # 第三次：完整句兜底
        s.cue_whisper_count = 2
        idx3, text3, _, _, label3, att3, _ = s._recite_hint_text(0, s.aligner.pos, 3)
        assert label3 == "完整句" and att3 == 3 and text3

        # 显式请求 4 级阶梯时含“补充更多”过渡
        s.cue_whisper_count = 2
        _, _, units_more, _, label_more, _, max_more = s._recite_hint_text(0, s.aligner.pos, 4)
        assert label_more == "补充更多" and max_more == 4

        # 没有预生成语义线索时，第 1 级自动用零延迟规则角色线索（不含原句连续长片段）
        s._semantic_cues = {}
        s.cue_whisper_count = 0
        s.whispered_in_excursion = False
        _, fallback_sem, _, _, label_f, _, _ = s._recite_hint_text(0, s.aligner.pos, 3)
        assert label_f == "语义线索" and len(fallback_sem) >= 6

    run(scene())


def test_coach_llm_semantic_cue_preparation(harness_factory):
    async def scene():
        script = sample_script()
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 2.0},
            script=script,
        )
        s = h.session
        calls = []

        async def fake_complete(system_prompt, user_prompt, **kwargs):
            calls.append(user_prompt)
            return '{"0": "从整篇最关心的问题引入话题", "1": "解释这个概念背后的理论依据"}', "qwen-test", "ollama"

        s.llm.complete = fake_complete
        await s.start()
        # 等待后台预生成完成
        for _ in range(50):
            if 0 in s._semantic_cues and 1 in s._semantic_cues:
                break
            await asyncio.sleep(0.02)
        assert s._semantic_cues.get(0) == "从整篇最关心的问题引入话题"
        assert len(calls) == 1  # 小稿一次批量生成，不反复调用
        s.close()

    run(scene())


def test_coach_think_guard_and_hesitation_prolongation(harness_factory):
    async def scene():
        script = sample_script()
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 1.0, "repeat_limit": 3},
            script=script,
        )
        s = h.session
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        s.sim_settle()

        # 设置思考保护阈值为 2.0s：在 1.3s 处普通模式（threshold=1.0）已触发，但 2.0s 思考保护下不触发
        await s.set_config({"threshold": 2.0})
        assert s.config["threshold"] == 2.0  # coach 背诵直接复用 threshold 作为思考保护阈值
        await asyncio.sleep(1.35)
        assert not h.of("whisper"), "思考保护期内不应自动报答案"

        # 模拟用户小声嘀咕“嗯……那个”→ 进入犹豫延长保护，状态为 thinking
        s.partial = "嗯那个"
        s._last_filler_at = s._now()
        await asyncio.sleep(0.3)
        ticks = h.of("tick")[-3:]
        assert ticks and ticks[-1]["status"] == "thinking"
        assert not h.of("whisper")

        # 解除犹豫（停止说语气词）：已无进度超过阈值，应在下一次 tick 立即触发
        s.partial = ""
        s._last_filler_at = -1e9
        s.sim_settle()
        w = await h.wait_type("whisper", timeout=2.0)
        assert w is not None and w["scene_mode"] == "recite"
        assert w["recite_label"] == "语义线索"
        assert w.get("recite_dep_level") == 1

    run(scene())


def test_coach_active_reminder_compatible(harness_factory):
    """coach 模式下主动提醒仍遵守：只有「小爱同学，提醒」才出声，并走 coach 阶梯。"""
    async def scene():
        script = sample_script()
        h = harness_factory(
            config={
                "scene_mode": "recite",
                "recite_strategy": "coach",
                "recite_reminder_mode": "active",
                "threshold": 1.0,
                "repeat_limit": 3,
            },
            script=script,
        )
        s = h.session
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        s.sim_settle()
        await asyncio.sleep(1.4)
        assert not h.of("whisper")

        await s.sim_text("小爱同学，提醒")
        w = await h.wait_type("whisper", timeout=2.0, where=lambda m: m.get("scene_mode") == "recite")
        assert w is not None and w["text"]
        assert w.get("manual_hint") is True
        assert w["recite_label"] in ("语义线索", "首字引子", "完整句")

    run(scene())

"""真实链路协议下的对齐测试（第二轮审计新增）。

真实链路协议：Session 每次把「已提交前缀 align_committed + 当前识别 partial」的
整体文本喂给 aligner.update()（backend/session.py:846,878,884）。此前 test_aligner.py
只以孤立文本喂入，未覆盖该协议下的重讲/跳段行为（二轮审计发现的重讲缺陷即源于此）。
本文件所有用例均使用 accumulate 协议：前缀保持干净、新识别文本追加在后。
"""
import asyncio

import pytest

from backend.aligner import ScriptAligner
from backend.script_model import SAMPLE_SCRIPTS, build_script, normalize_text
from conftest import make_harness, sample_script


def speak(aligner, script, n_cues):
    """按真实协议逐句喂入前 n_cues 句（干净前缀），返回累计文本与最终位置。"""
    acc = ""
    for cue in script.cues[:n_cues]:
        acc = normalize_text(acc + cue.norm)
        aligner.update(acc)
    return acc


def new_aligner():
    return ScriptAligner(sample_script())


# ------------------------------------------------------------------ A. 重讲与回退
# 几何约定（与真实链路一致）：用户在 cue k+1 中途（pos 越过句首）回头完整重讲
# cue k（"上一句"），期望 restart 回退到 cue k 句末（= cue k+1 句首）。
# 注意：若用户站在 cue k+1 句首时重讲 cue k，落点与当前位置相同（delta=0），
# 属于无操作；重讲隔 2 句以上的历史句子被 within_same_or_prev 按设计拒绝。
class TestRespeakPreviousCue:
    """完整重讲上一句（二轮审计定位的缺陷场景，修复前应失败）。"""

    def _advance_into_cue4(self, sc):
        a = ScriptAligner(sc)
        acc = speak(a, sc, 4)                      # pos = 77（cue4 起点）
        acc = normalize_text(acc + sc.cues[4].norm[:8])
        a.update(acc)                              # 前进 8 字 → pos ≈ 85
        return a, acc

    def test_full_respeak_of_previous_cue(self):
        sc = sample_script()
        a, acc = self._advance_into_cue4(sc)
        assert a.pos >= 82
        r = a.update(normalize_text(acc + sc.cues[3].norm))   # 完整重讲 cue3
        assert r.jump == "restart", f"期望 restart，实际 {r.jump!r}（pos={r.pos}）"
        assert abs(r.pos - sc.cues[3].char_end) <= 2, f"期望回到 cue3 句末 {sc.cues[3].char_end}，实际 {r.pos}"

    def test_respeak_from_middle_of_previous_cue(self):
        sc = sample_script()
        a, acc = self._advance_into_cue4(sc)
        r = a.update(normalize_text(acc + sc.cues[3].norm[5:]))  # 从上一句中间重讲
        assert r.jump == "restart"
        assert abs(r.pos - sc.cues[3].char_end) <= 2

    def test_respeak_then_continue_next_cue(self):
        """重讲后继续讲下一句：轨迹 85→77→104，无振荡。"""
        sc = sample_script()
        a, acc = self._advance_into_cue4(sc)
        r1 = a.update(normalize_text(acc + sc.cues[3].norm))
        assert r1.jump == "restart" and abs(r1.pos - 77) <= 2
        r2 = a.update(normalize_text(acc + sc.cues[3].norm + sc.cues[4].norm))
        assert abs(r2.pos - sc.cues[4].char_end) <= 2
        assert r2.jump in (None, "forward")

    def test_in_cue_small_repeat_does_not_escape_cue(self):
        """当前句内部重复：允许小幅回退（≤6 字），不得跨句。"""
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 3)                 # pos = 64（cue3 起点）
        acc = normalize_text(acc + sc.cues[3].norm[:6])
        a.update(acc)                          # 前进 6 字
        pos_mid = a.pos
        r = a.update(normalize_text(acc + sc.cues[3].norm[:3]))  # 句内重复前 3 字
        assert r.pos >= sc.cues[3].char_start, "不允许跨句回退"
        assert pos_mid - r.pos <= 6

    def test_committed_prefix_repeat_far_back_does_not_move(self):
        """历史前缀（隔 2 句以上）重复出现：不得回退（按设计拒绝，防误回退）。"""
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 4)
        before = a.pos
        r = a.update(normalize_text(acc + sc.cues[0].norm))
        assert r.pos == before
        assert r.jump is None

    def test_duplicate_sentence_in_script_no_confusion(self):
        """稿件包含相同句子：重讲前句不得被后句吸引。"""
        sc = build_script(
            "感谢各位老师的指导。\n\n"
            + "这是第一部分的内容，用来把两段隔开，中间还有更多无关的讲述内容。"
            + "这是第二部分的铺垫，继续拉开距离，保证两处相隔足够远。"
            + "\n\n最后，再次感谢各位老师的指导。"
        )
        a = ScriptAligner(sc)
        acc = normalize_text(sc.cues[0].norm)
        r0 = a.update(acc)
        start_pos = r0.pos
        # 重讲第一句（后文有相似句），不得远跳
        r = a.update(normalize_text(acc + sc.cues[0].norm))
        assert r.pos <= start_pos + 6 and r.jump is None

    def test_adjacent_similar_sentences_monotonic(self):
        sc = build_script("今天天气很好我们出门散步。\n\n今天天气很好我们出门跑步。")
        a = ScriptAligner(sc)
        r1 = a.update(normalize_text(sc.cues[0].norm))
        r2 = a.update(normalize_text(sc.cues[0].norm + sc.cues[1].norm))
        assert r1.pos == sc.cues[0].char_end
        assert r2.pos == sc.cues[1].char_end
        # 重讲第一句：回到两句边界，不振荡
        r3 = a.update(normalize_text(sc.cues[0].norm + sc.cues[1].norm + sc.cues[0].norm))
        assert abs(r3.pos - sc.cues[0].char_end) <= 2

    def test_repeated_respeaks_stable(self):
        """连续多次重讲（Session 层，真实链路协议）：首次回退到目标句末；
        之后相同重讲位置必须稳定，无漂移、无振荡。
        （Session 在跳变后把已提交历史重置为稿本前缀，消除重复文本干扰。）"""
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            for text in ["各位老师好我是今天的答辩人",
                         "今天我答辩的题目是基于深度学习的智能耳返提词系统",
                         "首先我想请大家想象一个场景汇报讲到一半",
                         "台下安静得能听见自己的心跳",
                         "现有的屏幕提词器需要"]:
                await s.sim_text(text, True)
            assert 82 <= s.aligner.pos <= 88, f"前置状态异常: pos={s.aligner.pos}"
            target_end = s.script.cues[3].char_end
            for i in range(3):
                await s.sim_text("台下安静得能听见自己的心跳", True)
                assert abs(s.aligner.pos - target_end) <= 2, \
                    f"第 {i + 1} 次重讲后位置漂移: pos={s.aligner.pos}（期望 {target_end}）"
            s.close()
        asyncio.run(run())


class TestPartialRollbackGuard:
    """ASR partial 短暂回滚：对齐器本身会回退（其职责），Session 层 2 帧稳定性守卫防抖。"""

    def test_aligner_moves_back_on_rewind_text(self):
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 4)
        acc = normalize_text(acc + sc.cues[4].norm[:8])
        a.update(acc)
        mid = a.pos
        r = a.update(normalize_text(acc + sc.cues[3].norm))
        assert r.pos < mid, "对齐器对回退文本应返回较前位置"

    def test_session_partial_guard_needs_two_frames(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.sim_text("各位老师好我是今天的答辩人", True)   # pos=13
            # 先建立非空 partial 基准（单调增长立即生效）
            await s._on_asr_update("今天我答辩的题目是", False, s._now())
            pos_base = s.aligner.pos
            assert pos_base > 13
            # 第一帧非单调回退：不应用
            await s._on_asr_update("各位老师好", False, s._now())
            assert s.aligner.pos == pos_base, "第一帧回退不应移动光标"
            # 第二帧相同回退：应用
            await s._on_asr_update("各位老师好", False, s._now())
            assert s.aligner.pos < pos_base, "连续两帧相同回退应生效"
            s.close()
        asyncio.run(run())


class TestRespeakThenStall:
    """重讲后再次卡壳：耳语目标必须来自回退后的正确位置（Session 联动）。"""

    def test_whisper_targets_new_position_after_respeak(self):
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            await s.start()
            await s.sim_text("各位老师好我是今天的答辩人", True)      # pos=13（cue1 起点）
            await s.sim_text("今天我答辩的题目是", True)               # pos≈22
            s.sim_settle()
            w_old = await h.wait_type("whisper", timeout=5.0)           # 等待旧位置耳语
            # 完整重讲 cue0 → restart 回退到 13
            await s.sim_text("各位老师好我是今天的答辩人", True)
            r = await h.wait_type("align", timeout=2.0, where=lambda m: m.get("jump") == "restart")
            assert r is not None, "重讲后应发出 restart 对齐事件"
            # 再次卡壳：新耳语（排除旧耳语）应从回退位置出发，目标 cue1 全文
            w = await h.wait_type("whisper", timeout=5.0,
                                  where=lambda m: m.get("id") != (w_old or {}).get("id"))
            assert w is not None, "重讲后卡壳未触发新耳语"
            assert w.get("cue_index") == 1, f"新耳语目标错误: {w.get('cue_index')}"
            assert normalize_text(w["text"]).startswith(normalize_text("今天我答辩的题目是")[:6])
            assert w["stall_seconds"] >= 1.4, "卡壳计时应重置后重新累积"
            s.close()
        asyncio.run(run())


# ------------------------------------------------------------------ B. 跳段（本轮只记录，不修标签算法）
class TestJumpPositionAndLabel:
    def test_skip_one_short_cue_position(self):
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 3)                       # pos=64（cue3 起点）
        r = a.update(normalize_text(acc + sc.cues[4].norm))   # 跳过 cue3
        assert abs(r.pos - sc.cues[4].char_end) <= 2, f"位置应命中 cue4 句末，实际 {r.pos}"

    def test_skip_one_short_cue_label(self):
        """小跨度跳段（跳过 1 个完整短句）：位置与 skip 标签都正确。"""
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 3)
        r = a.update(normalize_text(acc + sc.cues[4].norm))
        assert r.jump == "skip", f"期望 skip 标签，实际 {r.jump!r}"
        assert abs(r.pos - sc.cues[4].char_end) <= 2

    def test_skip_multiple_cues_position_and_label(self):
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 2)
        r = a.update(normalize_text(acc + sc.cues[6].norm))
        assert abs(r.pos - sc.cues[6].char_end) <= 2
        assert r.jump == "skip"

    def test_natural_omission_is_not_jump(self):
        """漏几字（句内）≠ 跳段：应自然前进且无 skip 标签。"""
        sc = sample_script()
        a = ScriptAligner(sc)
        acc = speak(a, sc, 3)
        r = a.update(normalize_text(acc + sc.cues[3].norm[:-4]))   # 句尾漏 4 字
        assert sc.cues[3].char_start <= r.pos < sc.cues[3].char_end
        assert r.jump in (None, "forward")

    def test_history_skip_not_labeled_as_jump(self):
        """历史部分的跳过区间（已越过位置之前的概括）不得补记 skip 标签。"""
        sc = sample_script()
        a = ScriptAligner(sc)
        # 用概括跳过 cue2 的一部分后正常前进：跳过的区域都在 pos 之前
        acc = normalize_text(sc.cues[0].norm + sc.cues[1].norm)
        a.update(acc)
        r = a.update(normalize_text(acc + sc.cues[3].norm))   # 概括 cue2 → 讲 cue3
        assert r.jump in (None, "forward", "skip")
        # 核心断言：不允许把"已越过位置之前"的历史跳过标成新跳段
        if r.jump == "skip":
            assert r.pos >= sc.cues[2].char_end, "历史跳过不应被标记为跳段"
        assert r.pos >= sc.cues[2].char_start

    def test_short_skip_label_on_independent_script(self):
        """独立讲稿上的短句跳过标签（避免只对示例稿生效）。"""
        sc = build_script("第一点，我们需要先看数据。\n\n第二点，这里被跳过了。\n\n第三点，我们来看方法。")
        a = ScriptAligner(sc)
        acc = normalize_text(sc.cues[0].norm)
        a.update(acc)
        r = a.update(normalize_text(acc + sc.cues[2].norm))
        assert abs(r.pos - sc.cues[2].char_end) <= 2
        assert r.jump == "skip", f"短句跳过应标记 skip，实际 {r.jump!r}"

    def test_respeak_old_sentence_no_forward_drift(self):
        """重讲 2 句前的历史句：不得产生小幅前进漂移（第三轮发现的既有漂移）。"""
        sc = build_script(
            "各位面试官好，我是第三位候选人。\n\n"
            + "在校期间，我主导过两个完整项目。\n\n"
            + "第一个项目是课堂听讲助手。\n\n"
            + "第二个项目是耳语提词系统。\n\n"
            + "我负责从采集到界面的完整链路。"
        )
        a = ScriptAligner(sc)
        acc = speak(a, sc, 5)
        before = a.pos
        r = a.update(normalize_text(acc + sc.cues[1].norm))   # 重讲 cue1
        assert r.pos == before, f"重讲历史句不得产生前进漂移: {before} -> {r.pos}（jump={r.jump}）"

    def test_respeak_old_sentence_no_drift_sample_interview(self):
        """第三轮评测实测漂移样本（sample-interview，+4 字前进漂移）：
        讲完 5 句后重讲 cue2，位置必须纹丝不动。"""
        sc = build_script(SAMPLE_SCRIPTS[2]["text"], title="面试", scene="面试",
                          source="sample", script_id="sample-interview")
        a = ScriptAligner(sc)
        acc = speak(a, sc, 5)
        before = a.pos
        r = a.update(normalize_text(acc + sc.cues[2].norm))
        assert r.pos == before, f"重讲历史句不得产生前进漂移: {before} -> {r.pos}（jump={r.jump}）"

    def test_repeated_sentence_does_not_far_jump(self):
        """重讲含相似短语的句子，不得远跳到后文相似句。"""
        sc = build_script(
            "从百年前的救亡图存，到如今国泰民安。\n\n"
            + "这是中间的过渡段落，用来拉开两段之间的距离，内容完全不同，"
            + "继续补充更多无关的讲述文字，确保两个相似句相隔足够远。\n\n"
            + "热爱这片土地，尊重我们的民族文化。"
        )
        a = ScriptAligner(sc)
        a.update(normalize_text(sc.cues[0].norm))
        r = a.update(normalize_text(sc.cues[0].norm + "我们热爱这片土地"))
        assert r.jump is None, "短相似短语不得触发远跳"
        assert r.pos <= sc.cues[1].char_end + 6

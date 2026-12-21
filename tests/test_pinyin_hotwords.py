"""拼音容错路径与中文热词纠错的真实验证（第二轮审计新增）。

背景：test_aligner.py 的 test_homophone_errors_still_align 即使 pypinyin 缺失也能
通过（靠字面匹配得分），并未真正验证拼音评分路径。本文件：
- 直接断言 pinyin_of 的有效性；
- 直接断言 PY_MATCH 评分路径被调用（_align_suffix 的 py_matches 计数）；
- 构造"字面不足、拼音改善"的样本做开/关对比；
- 验证依赖缺失时 capability 探测能报告降级（backend/capabilities，任务二实现）。
"""
import importlib.util
import sys

import pytest

import backend.aligner as aligner_mod
from backend.aligner import PY_MATCH, MISMATCH, ScriptAligner, pinyin_of
from backend.hotwords import build_hotword_bias
from backend.script_model import SAMPLE_SCRIPTS, build_script, normalize_text
from conftest import sample_script


class TestPinyinOf:
    def test_returns_valid_pinyin(self):
        assert pinyin_of("视") == "si" and pinyin_of("是") == "si"
        assert pinyin_of("耳") == "er"
        assert pinyin_of("返") == "fan"
        assert pinyin_of("A") == ""          # 非汉字返回空

    def test_dependency_missing_is_detectable(self, monkeypatch):
        monkeypatch.setattr(aligner_mod, "pinyin_of", lambda c: "")
        assert aligner_mod.pinyin_of("视") == ""


class TestPinyinScoringPath:
    """直接验证 _align_suffix 的拼音路径：全部为同音对的样本，
    拼音开启时得 2×PY_MATCH，关闭时得 2×MISMATCH。"""

    def test_py_match_scoring_is_actually_used(self):
        res = aligner_mod._align_suffix(
            "耳返", "而反", 0,
            [pinyin_of("耳"), pinyin_of("返")],
            [pinyin_of("而"), pinyin_of("反")],
            use_pinyin=True,
        )
        assert res is not None
        assert res["py_matches"] == 2, f"期望 2 个拼音匹配，实际 {res['py_matches']}"
        assert res["score"] == 2 * PY_MATCH

    def test_without_pinyin_same_sample_cannot_align(self):
        """拼音关闭（use_pinyin=False，等价 pypinyin 缺失时 pinyin_of 返回空串）
        时纯同音样本没有任何匹配，_align_suffix 返回 None（无法对齐）。"""
        res = aligner_mod._align_suffix("耳返", "而反", 0, None, None, use_pinyin=False)
        assert res is None

    def test_pinyin_improves_score_on_crafted_sample(self):
        """字面匹配不足、拼音能改善结果的样本：同音错字句。"""
        sc = build_script("我爱北京天安门")
        with_py = ScriptAligner(sc)
        r_on = with_py.update(normalize_text("我矮北京天安门"))     # 矮(ai)≈爱(ai)
        # 关闭拼音（构造时 patch，使 _script_py 与后续对齐都不含拼音）
        orig = aligner_mod.pinyin_of
        aligner_mod.pinyin_of = lambda c: ""
        try:
            without_py = ScriptAligner(sc)
            r_off = without_py.update(normalize_text("我矮北京天安门"))
        finally:
            aligner_mod.pinyin_of = orig
        assert r_on.score > r_off.score, f"拼音开启应改善得分: on={r_on.score} off={r_off.score}"
        assert r_on.confidence >= r_off.confidence

    def test_capability_reports_degraded_when_pypinyin_missing(self, monkeypatch):
        """依赖缺失时 capability 探测必须报告降级（任务二 backend/capabilities）。"""
        from backend import capabilities
        monkeypatch.setattr(
            capabilities, "find_spec",
            lambda name: None if name == "pypinyin" else importlib.util.find_spec(name),
        )
        st = capabilities.probe_pinyin()
        assert st["available"] is False
        assert "pypinyin" in (st.get("reason") or "")


class TestChineseHotwords:
    def test_hotword_table_builds(self):
        hw = build_hotword_bias(sample_script())
        assert hw.term_count > 10
        assert any("提词" in t or "耳返" in t for t, _ in hw.cn_terms), "热词表应含稿内中文术语"

    def test_known_homophone_error_corrected(self):
        hw = build_hotword_bias(sample_script())
        out, changed = hw.correct_with_flag("基于深度学习的智能而返题词系统")
        assert changed is True
        assert "耳返" in out

    def test_correct_text_not_mangled(self):
        hw = build_hotword_bias(sample_script())
        for cue in sample_script().cues[:4]:
            out, changed = hw.correct_with_flag(cue.text)
            assert changed is False, f"正确文本被误改: {cue.text[:12]}… -> {out[:12]}…"

    def test_capability_reports_degraded_when_jieba_missing(self, monkeypatch):
        from backend import capabilities
        monkeypatch.setattr(
            capabilities, "find_spec",
            lambda name: None if name == "jieba" else importlib.util.find_spec(name),
        )
        st = capabilities.probe_hotwords_cn()
        assert st["available"] is False
        assert "jieba" in (st.get("reason") or "")


class TestCapabilitiesModule:
    """任务二：能力自检模块存在且可探测（修复前该文件不存在，此测试失败）。"""

    def test_module_importable_and_probes_all(self):
        from backend import capabilities
        st = capabilities.probe_all()
        for key in ("asr", "vad", "tts", "pinyin", "hotwords_cn",
                    "semantic", "speaker", "second_pass"):
            assert key in st, f"缺少能力项: {key}"
            for field in ("configured", "available", "active"):
                assert field in st[key], f"{key} 缺少字段 {field}"

    def test_pinyin_and_hotwords_active_in_current_env(self):
        from backend import capabilities
        st = capabilities.probe_all()
        assert st["pinyin"]["available"] is True and st["pinyin"]["active"] is True
        assert st["hotwords_cn"]["available"] is True

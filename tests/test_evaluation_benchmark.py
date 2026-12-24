"""评测基准冒烟测试：不依赖真实麦克风与本地大模型。"""
from __future__ import annotations

from tools.evaluation.benchmark import (
    build_report,
    render_markdown,
    run_alignment_benchmark,
    run_session_benchmark,
)


def test_alignment_benchmark_smoke():
    result = run_alignment_benchmark()
    assert result["scripts"] == 4
    assert result["overall"]["steps"] > 0
    for key in ("cue_accuracy", "pos_accuracy", "pos_mae", "align_ms_p50", "align_ms_p95"):
        assert key in result["overall"]
    # 干净顺读是确定性基线，必须全对
    assert result["by_type"]["clean"]["cue_accuracy"] == 1.0
    assert result["by_type"]["clean"]["pos_accuracy"] == 1.0
    # 跳稿与口头填充当前应保持高准确
    assert result["by_type"]["skip_cue"]["cue_accuracy"] == 1.0
    assert result["by_type"]["filler_repeat"]["cue_accuracy"] == 1.0
    # 回退旧内容不允许误跳（仅保持原位，cue 命中率应全对）
    assert result["by_type"]["backtrack_hold"]["cue_accuracy"] == 1.0


def test_session_benchmark_smoke():
    result = run_session_benchmark()
    overall = result["overall"]
    assert overall["case_count"] >= 20
    assert overall["expected_trigger_cases"] >= 15
    assert overall["stall_trigger_recall"] == 1.0
    assert overall["false_whisper_rate"] == 0.0
    assert overall["target_accuracy"] == 1.0
    assert overall["extra_whisper_cases"] == 0
    # 默认阈值 1.2s，虚拟时钟下触发延迟应落在阈值附近
    assert 1150.0 <= overall["trigger_latency_ms_p50"] <= 1350.0
    cases = {c["id"]: c for c in result["cases"]}
    assert cases["zh_lecture:fluent"]["observed_whispers"] == 0
    assert cases["zh_lecture:stall_mid"]["observed_whispers"] == 1
    assert cases["zh_lecture:repeat_limit"]["observed_whispers"] == 1


def test_markdown_report_renders_sections():
    report = build_report(script_ids=["zh_lecture"], with_llm=False)
    md = render_markdown(report)
    assert "# X EarWhisper 自动化评测基线报告" in md
    assert "## 1. 对齐器离线回放" in md
    assert "## 2. 会话级虚拟时钟仿真" in md
    assert "## 3. LLM 精炼关键词评测" in md
    assert "zh_lecture:stall_mid" in md
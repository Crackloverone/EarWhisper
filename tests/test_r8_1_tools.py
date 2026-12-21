# -*- coding: utf-8 -*-
"""Round 8.1 工具专项单测：标注校验 / 指标口径 / 录音完整性 / 时间线 / 匿名化。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "r8_1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from r8_1_common import (anonymize_record, build_timeline, compute_session_metrics,  # noqa: E402
                         evaluate_bundle, sanitize_metrics_output, validate_annotation,
                         verify_recording_session)
from backend.recorder import SessionRecorder  # noqa: E402


def _ann(events, **kw):
    d = {
        "schema_version": "r8.1", "dataset_type": "human_speech",
        "scenario_id": "p01_s01_A", "participant_id": "p01", "session_id": "sid1",
        "policy": "A", "script_id": "sample-defense", "audio_file": "defense/sid1/recording.wav",
        "consent_confirmed": True, "consent_record_id": "consent_p01_s01",
        "duration_s": 60.0, "annotator": "a01", "gold_version": 1,
        "events": events,
    }
    d.update(kw)
    for ev in events:
        ev.setdefault("event_type", ev.get("kind"))
        ev.setdefault("participant_id", d["participant_id"])
        ev.setdefault("session_id", d["session_id"])
        ev.setdefault("self_report", "演讲者自报/复核说明")
        ev.setdefault("annotator", d.get("annotator"))
        ev.setdefault("gold_version", d.get("gold_version", 1))
    return d


def _ev(eid, kind, start, end, onset, should, reason="人工确认", source="speaker_self_report+annotator_confirm",
        window=None, max_prompts=None, **kw):
    e = {"event_id": eid, "event_type": kind, "kind": kind,
         "start_s": start, "end_s": end, "stall_onset_s": onset,
         "should_prompt": should, "semantic_reason": reason, "source": source,
         "expected_max_prompts": max_prompts if max_prompts is not None else (1 if should else 0)}
    if window is not None:
        e["allowed_prompt_window_s"] = window
    e.update(kw)
    return e


def test_annotation_validation_accepts_human_and_rejects_auto_silence_gold():
    good = _ann([
        _ev("e1", "natural_pause", 3, 5, 3, False, source="speaker_self_report+annotator_confirm"),
        _ev("e2", "true_stall", 10, 15, 11, True, window=[12.5, 14.0]),
    ])
    assert validate_annotation(good)["ok"] is True

    bad_src = _ann([
        _ev("e2", "true_stall", 10, 15, 11, True, window=[12.5, 14.0], source="silence_threshold_auto"),
    ])
    res = validate_annotation(bad_src)
    assert res["ok"] is False
    assert any("禁止" in e or "来源" in e for e in res["errors"])

    no_consent = _ann([_ev("e2", "true_stall", 10, 15, 11, True, window=[12.5, 14.0])], consent_confirmed=False)
    assert validate_annotation(no_consent)["ok"] is False

    no_win = _ann([_ev("e2", "true_stall", 10, 15, 11, True)])
    assert validate_annotation(no_win)["ok"] is False


def test_metrics_core_counts_missed_stalls_and_false_prompts():
    events = [
        _ev("pause1", "natural_pause", 5, 7, 5, False),
        _ev("stall1", "true_stall", 12, 18, 13, True, window=[14.0, 16.0]),
        _ev("stall2", "true_stall", 30, 38, 31, True, window=[32.0, 34.0]),
        _ev("pos_err", "script_position_error", 45, 48, 45, False),
    ]
    ann = _ann(events)
    timeline = {
        "recording": {"duration_ms": 60000},
        "prompts": [
            # 6s 落在正常停顿
            {"prompt_id": "w_pause", "effective_prompt_ms": 6000, "is_repeat": False},
            # 14.5s 落在 stall1 窗口 → TP，延迟 1.5s
            {"prompt_id": "w_tp", "effective_prompt_ms": 14500, "is_repeat": False,
             "play_started_audio_ms": 14500, "resume_audio_ms": 17000, "play_cancelled_audio_ms": 17100},
            # 14.9s 同窗口二次提示 → duplicate（不计 FP）
            {"prompt_id": "w_dup", "effective_prompt_ms": 14900, "is_repeat": True},
            # 46s 落在讲稿定位异常 → FP
            {"prompt_id": "w_pos", "effective_prompt_ms": 46000, "is_repeat": False},
        ],
    }
    m = compute_session_metrics(ann, timeline)
    x = m["metrics"]
    assert x["tp"] == 1 and x["fp"] == 2 and x["fn"] == 1 and x["duplicates"] == 1
    assert x["true_stall_total"] == 2 and x["true_stall_detected"] == 1
    assert x["true_stall_miss_rate"] == 0.5
    assert x["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert x["recall"] == 0.5
    assert x["f1"] == pytest.approx(0.4, abs=1e-4)
    # 漏检 stall2 不得进入延迟分布
    assert x["trigger_delay_n"] == 1
    assert x["trigger_delay_ms_p50"] == 1500.0
    assert x["trigger_delay_ms_p95"] == 1500.0
    assert x["resume_cancel_latency_ms_p50"] == 100.0
    assert x["repeat_prompt_rate"] == pytest.approx(0.25)
    assert x["wrong_prompts_per_min"] == pytest.approx(2.0)
    # 正常/非提示事件共 2 个，且都被误提示
    assert x["normal_pause_event_total"] == 2 and x["normal_pause_events_with_prompt"] == 2
    assert x["normal_pause_false_prompt_rate"] == 1.0
    assert x["script_position_error_robustness"]["fp_prompt_count"] == 1
    assert len(m["failures"]["missed_true_stalls"]) == 1
    assert len(m["failures"]["false_prompts"]) == 2

    # 聚合禁止混合层级；A/E 分组
    ann_e = _ann([
        _ev("stall1", "true_stall", 12, 18, 13, True, window=[14.0, 16.0]),
    ], scenario_id="p02_s01_E", policy="E", session_id="sid2")
    tl_e = {"recording": {"duration_ms": 60000},
            "prompts": [{"prompt_id": "w1", "effective_prompt_ms": 14500}]}
    syn = _ann([_ev("e1", "true_stall", 1, 3, 1.5, True, window=[2.0, 2.5], source="scripted_synthetic")],
               dataset_type="synthetic_audio", scenario_id="syn1", policy="E", session_id="syn1")
    syn_tl = {"recording": {"duration_ms": 10000}, "prompts": [{"prompt_id": "ws", "effective_prompt_ms": 2000}]}
    out = evaluate_bundle([
        {"annotation": ann, "timeline": timeline},
        {"annotation": ann_e, "timeline": tl_e},
        {"annotation": syn, "timeline": syn_tl},
    ])
    assert set(out["layers"].keys()) == {"human_speech", "synthetic_audio"}
    assert out["layers"]["human_speech"]["A"]["sessions"] == 1
    assert out["layers"]["human_speech"]["E"]["sessions"] == 1
    assert out["layers"]["human_speech"]["E"]["f1"] == 1.0
    # 合成层单独报告，不混入真人总体
    assert out["layers"]["synthetic_audio"]["E"]["sessions"] == 1
    assert out["layers"]["human_speech"]["A"]["true_stall_total"] == 2
    # 配对结果包含同一参与者 A/E 两轮记录
    paired = [p for p in out["paired_by_participant"] if p["layer"] == "human_speech"
              and p["participant_id"] == "p01"]
    assert len(paired) == 1 and {r["policy"] for r in paired[0]["rounds"]} == {"A", "E"}


def test_human_event_schema_and_simulated_stall_layer():
    # 真人事件必须携带 per-event 字段（任务书 E）
    base = _ann([_ev("pause1", "natural_pause", 3, 5, 3, False)])
    assert validate_annotation(base)["ok"] is True
    for field in ("participant_id", "session_id", "self_report", "annotator", "gold_version"):
        broken = _ann([_ev("pause1", "natural_pause", 3, 5, 3, False)])
        broken["events"][0].pop(field)
        assert validate_annotation(broken)["ok"] is False, field
    broken_type = _ann([_ev("pause1", "natural_pause", 3, 5, 3, False)])
    broken_type["events"][0].pop("event_type")
    broken_type["events"][0].pop("kind")
    assert validate_annotation(broken_type)["ok"] is False

    events = [
        _ev("pause1", "emphasis_pause", 2, 4, 2, False, source="speaker_self_report+annotator_confirm"),
        _ev("think1", "thinking_pause", 5, 7, 5, False, source="speaker_self_report+annotator_confirm"),
        _ev("nat1", "true_stall", 10, 16, 11, True, window=[12.5, 15.0]),
        _ev("sim1", "simulated_stall", 20, 27, 21, True, window=[22.5, 25.0],
            source="protocol_arranged_simulated"),
    ]
    ann = _ann(events, round_index=1, policy_order="A→E")
    assert validate_annotation(ann)["ok"] is True, validate_annotation(ann)
    # 模拟忘词来源不能是静音自动生成；允许 protocol_arranged_simulated
    bad_sim = _ann([_ev("sim1", "simulated_stall", 20, 27, 21, True, window=[22.5, 25.0],
                        source="silence_threshold_auto")])
    assert validate_annotation(bad_sim)["ok"] is False
    tl = {"recording": {"duration_ms": 40000},
          "prompts": [
              {"prompt_id": "p_nat", "effective_prompt_ms": 13000, "text": "自然忘词提示"},
              {"prompt_id": "p_sim", "effective_prompt_ms": 23000, "text": "模拟忘词提示"},
              {"prompt_id": "p_pause", "effective_prompt_ms": 3000, "text": "误提示"},
          ]}
    full = compute_session_metrics(ann, tl)
    m = full["metrics"]
    # 自然忘词：1 TP、0 FN、1 FP；模拟忘词单独统计且不混入自然指标
    assert m["tp"] == 1 and m["fn"] == 0 and m["fp"] == 1
    assert m["true_stall_total"] == 1 and m["true_stall_detected"] == 1
    assert m["simulated_stall_total"] == 1 and m["simulated_stall_detected"] == 1
    assert m["simulated_stall_miss_rate"] == 0.0
    assert m["simulated_trigger_delay_ms_p50"] == 2000.0
    # 非提示事件只计 emphasis/thinking/natural_pause 类型；模拟忘词不算 normal pause
    assert m["normal_pause_event_total"] == 2
    assert m["normal_events_by_type"]["emphasis_pause"]["total"] == 1
    assert m["normal_events_by_type"]["thinking_pause"]["total"] == 1
    assert m["normal_events_by_type"]["emphasis_pause"]["prompts_fp"] == 1
    assert "simulated_stall" in full["event_type_breakdown"]
    assert full["event_type_breakdown"]["simulated_stall"]["detected"] == 1

    # 只有模拟忘词提示而无自然提示：自然 FN=1，模拟 TP=1，不把模拟窗口内提示误记自然 FP
    tl2 = {"recording": {"duration_ms": 40000},
           "prompts": [{"prompt_id": "p_sim", "effective_prompt_ms": 23000}]}
    m2 = compute_session_metrics(ann, tl2)["metrics"]
    assert m2["tp"] == 0 and m2["fn"] == 1 and m2["fp"] == 0
    assert m2["simulated_stall_detected"] == 1

    # 模拟忘词遗漏也不影响自然 recall/F1
    tl3 = {"recording": {"duration_ms": 40000},
           "prompts": [{"prompt_id": "p_nat", "effective_prompt_ms": 13000}]}
    m3 = compute_session_metrics(ann, tl3)["metrics"]
    assert m3["recall"] == 1.0 and m3["simulated_stall_detected"] == 0
    assert m3["simulated_stall_miss_rate"] == 1.0

    # 脱敏输出：剥离提示文本与语义原因，保留指标
    bundle = evaluate_bundle([{"annotation": ann, "timeline": tl}])
    clean = sanitize_metrics_output(bundle)
    s = json.dumps(clean, ensure_ascii=False)
    assert "自然忘词提示" not in s and "模拟忘词提示" not in s
    assert "人工确认" not in s and "演讲者自报/复核说明" not in s
    assert clean["sanitized_for_sharing"] is True
    assert clean["layers"]["human_speech"]["A"]["simulated_stall_total"] == 1
    assert "simulated_stall" in clean["layers"]["human_speech"]["A"]["event_type_breakdown"]


def test_build_timeline_merges_whisper_play_resume_and_sync():
    ws_events = [
        {"wall_ms": 1000_000, "audio_offset_ms": 5000,
         "payload": {"type": "whisper", "id": "w1", "cue_index": 1, "text": "下一句", "is_repeat": False,
                     "stall_policy": "E", "stall_reasons": ["silence_elapsed"], "audio_offset_ms": 5000}},
        {"wall_ms": 1000_200, "audio_offset_ms": 5200, "payload": {"type": "align", "pos": 4}},
        {"wall_ms": 1001_000, "audio_offset_ms": 6000, "payload": {"type": "asr", "final": "测试"}},
    ]
    defense_events = [
        {"event_type": "play_started", "audio_offset_ms": 5100, "wall_ms": 1000_100,
         "payload": json.dumps({"whisper_id": "w1"})},
        {"event_type": "resume", "audio_offset_ms": 8000, "wall_ms": 1003_000,
         "payload": json.dumps({"whisper_id": "w1", "resumed_after_ms": 2900})},
        {"event_type": "play_cancelled", "audio_offset_ms": 8080, "wall_ms": 1003_080,
         "payload": json.dumps({"whisper_id": "w1"})},
    ]
    manifest = {"started_at": 995.0, "timeline_samples": 160000, "duration_ms": 10000, "wav": "recording.wav"}
    tl = build_timeline("sid1", defense_events, ws_events, manifest=manifest)
    assert len(tl["prompts"]) == 1
    p = tl["prompts"][0]
    assert p["prompt_id"] == "w1"
    assert p["effective_prompt_ms"] == 5100 and p["prompt_time_basis"] == "play_started"
    assert p["stall_policy"] == "E"
    assert p["resume_to_stop_ms"] == 80
    assert tl["sync"]["event_offset_within_recording"] is True
    assert {e["event_type"] for e in tl["events"]} >= {"whisper", "align", "asr", "resume", "play_cancelled"}


def test_verify_recording_integrity_valid_and_tampered(tmp_path):
    rec = SessionRecorder("r81_verify", tmp_path)
    rec.start()
    for seq in range(10):
        pcm = ((seq + 1) & 0x7FFF).to_bytes(2, "little") * 320
        assert len(pcm) == 640
        rec.feed(pcm, seq)
    rec.finalize()
    sdir = tmp_path / "defense" / "r81_verify"
    report = verify_recording_session(sdir)
    assert report["ok"] is True, report["issues"]
    assert report["checks"]["wav"]["nframes"] == 10 * 320
    assert report["checks"]["units_ok"] == report["checks"]["units_total"]
    # 篡改分片 → 必须报 sha 不一致
    unit0 = sorted(sdir.glob("*.pcm"))[0]
    unit0.write_bytes(unit0.read_bytes()[:-2] + b"\x00\x00")
    bad = verify_recording_session(sdir)
    assert bad["ok"] is False
    assert any("sha256" in i or "样本数" in i for i in bad["issues"])


def test_anonymize_redacts_pii_and_strips_free_text():
    ann = _ann([
        _ev("e1", "true_stall", 1, 3, 1.5, True, window=[2, 2.5],
            reason="张三说电话 13812345678 邮箱 zhangsan@example.com 在 D:\\Users\\张三\\录音.wav 忘词"),
    ], participant_id="张三", annotator="李老师", scenario_id="张三_s01")
    tl = {"recording": {"duration_ms": 3000}, "prompts": [{"prompt_id": "w1", "text": "张三的讲稿原文"}],
          "manifest": {"checks": {"wav_sha256": "abc"}}}
    anon = anonymize_record(ann, tl, extra_names=["张三", "李老师"])
    s = json.dumps(anon, ensure_ascii=False)
    assert "13812345678" not in s and "zhangsan@example.com" not in s and "张三" not in s and "李老师" not in s
    assert "D:\\Users" not in s
    assert anon["events"][0]["semantic_reason"].count("<PHONE>") == 1
    assert anon["events"][0]["semantic_reason"].count("<EMAIL>") == 1
    assert anon["prompts"][0]["text"] is None  # 默认剥离讲稿/转写文本
    assert anon["anonymization"]["raw_audio_included"] is False
    assert "consent_record_id" not in anon and anon["consent_record_id_hash"]
    assert anon["participant_id"].startswith("p_")
    assert anon["annotator"].startswith("a_")
    assert "notes" not in anon["events"][0]
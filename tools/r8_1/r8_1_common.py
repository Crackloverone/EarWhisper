# -*- coding: utf-8 -*-
"""Round 8.1 真实语音验证工具公共库（本地、离线、无云端依赖）。

分层约定：
- 仅做时间线导出、录音完整性校验、人工标注校验、A/E 指标计算与匿名化；
- 不修改默认卡壳策略 A / Barge-in 默认策略 / 离线转写等数据语义；
- 真人数据必须由演讲者自报或人工标注确认，禁止由静音时长自动生成金标。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import wave
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Iterable

CST = timezone(timedelta(hours=8))
TOOL_VERSION = "r8.1"
VALID_POLICIES = ("A", "E")
NON_PROMPT_KINDS = {
    "natural_pause", "repeat_speech", "script_position_error",
    "asr_error", "other_speaker_interruption", "overlap",
}
EVENT_KINDS = {"true_stall", "simulated_stall", "natural_pause", "emphasis_pause",
               "thinking_pause", "repeat_speech", "script_position_error",
               "asr_error", "other_speaker_interruption", "overlap"}
POSITIVE_KINDS = {"true_stall", "simulated_stall"}
DATASET_TYPES = ("human_speech", "synthetic_audio", "real_model", "rule_constructed_timeline")


def utc_now() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def iso_from_ms(wall_ms: Any) -> str | None:
    try:
        ms = float(wall_ms)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=CST).isoformat(timespec="milliseconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_json_maybe(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return default
        try:
            return json.loads(s)
        except Exception:
            return default
    return default


# --------------------------------------------------------------------------- 录音完整性
def verify_recording_session(session_dir: str | Path) -> dict:
    """只读校验一个 defense 会话目录：manifest、分片 sha256/连续性、WAV 参数与帧数。"""
    sdir = Path(session_dir)
    report: dict[str, Any] = {
        "session_dir": str(sdir),
        "ok": False,
        "issues": [],
        "checks": {},
        "manifest": {},
    }
    manifest_path = sdir / "manifest.json"
    if not manifest_path.exists():
        report["issues"].append("manifest.json 不存在")
        return report
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        report["issues"].append(f"manifest.json 解析失败：{exc}")
        return report

    units = manifest.get("units") or []
    unit_reports = []
    expected_start = 0
    units_ok = 0
    for u in sorted(units, key=lambda x: x.get("seq", 0)):
        p = sdir / str(u.get("path", ""))
        ur = {"seq": u.get("seq"), "path": u.get("path"), "ok": False, "issues": []}
        if not p.exists():
            ur["issues"].append("分片文件缺失")
        else:
            try:
                data = p.read_bytes()
                sha = hashlib.sha256(data).hexdigest()[:16]
                ur["sha256"] = sha
                ur["expected_sha256"] = u.get("sha256")
                if sha != u.get("sha256"):
                    ur["issues"].append("分片 sha256 不一致")
                if len(data) // 2 != int(u.get("sample_count", -1)):
                    ur["issues"].append("分片样本数与清单不一致")
                if int(u.get("sample_start", -1)) != expected_start:
                    ur["issues"].append(
                        f"sample_start 不连续：期望 {expected_start}，实际 {u.get('sample_start')}")
                expected_start += len(data) // 2
            except Exception as exc:
                ur["issues"].append(f"分片读取失败：{exc}")
        ur["ok"] = not ur["issues"]
        if ur["ok"]:
            units_ok += 1
        else:
            report["issues"].extend([f"unit {u.get('seq')}: {x}" for x in ur["issues"]])
        unit_reports.append(ur)

    checks: dict[str, Any] = {
        "status": manifest.get("status"),
        "channels": manifest.get("channels"),
        "sample_rate": manifest.get("sample_rate"),
        "sampwidth": manifest.get("sampwidth"),
        "units_total": len(units),
        "units_ok": units_ok,
        "manifest_total_samples": manifest.get("total_samples"),
        "manifest_duration_ms": manifest.get("duration_ms"),
        "manifest_received_samples": manifest.get("received_samples"),
        "manifest_missing_samples": manifest.get("missing_samples"),
        "manifest_timeline_samples": manifest.get("timeline_samples"),
        "gaps_count": len(manifest.get("gaps") or []),
        "duplicates": manifest.get("duplicates", 0),
        "dropped_frames": manifest.get("dropped_frames", 0),
        "dropped_samples": manifest.get("dropped_samples", 0),
        "write_errors": manifest.get("write_errors", 0),
        "units_sample_sum": expected_start,
    }
    if checks["status"] != "completed":
        report["issues"].append(f"录音状态不是 completed：{checks['status']}")
    if checks["sample_rate"] != 16000 or checks["channels"] != 1 or checks["sampwidth"] != 2:
        report["issues"].append("录音格式不是 16kHz/单声道/16bit")
    if expected_start != checks["manifest_total_samples"]:
        report["issues"].append(
            f"分片样本累计 {expected_start} != manifest.total_samples {checks['manifest_total_samples']}")
    if checks["gaps_count"] or checks["dropped_frames"] or checks["dropped_samples"] or checks["write_errors"] or checks["duplicates"]:
        report["issues"].append(
            f"存在数据缺口/丢弃/重复/写错误：gaps={checks['gaps_count']} dropped_frames={checks['dropped_frames']} "
            f"dropped_samples={checks['dropped_samples']} write_errors={checks['write_errors']} duplicates={checks['duplicates']}")

    wav_path = sdir / str(manifest.get("wav") or "recording.wav")
    if not wav_path.exists():
        report["issues"].append("recording.wav 不存在")
    else:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                wav_params = {
                    "channels": wf.getnchannels(), "sampwidth": wf.getsampwidth(),
                    "framerate": wf.getframerate(), "nframes": wf.getnframes(),
                    "duration_ms": int(wf.getnframes() / wf.getframerate() * 1000),
                }
            checks["wav"] = wav_params
            checks["wav_sha256"] = sha256_file(wav_path)
            if wav_params["channels"] != 1 or wav_params["sampwidth"] != 2 or wav_params["framerate"] != 16000:
                report["issues"].append("recording.wav 参数不是 16kHz/单声道/16bit")
            if wav_params["nframes"] != checks["manifest_total_samples"]:
                report["issues"].append(
                    f"WAV 帧数 {wav_params['nframes']} != manifest.total_samples {checks['manifest_total_samples']}")
        except Exception as exc:
            report["issues"].append(f"WAV 读取失败：{exc}")

    report["unit_reports"] = unit_reports
    report["checks"] = checks
    report["manifest"] = {
        "session_id": manifest.get("session_id"),
        "status": manifest.get("status"),
        "started_at": manifest.get("started_at"),
        "ended_at": manifest.get("ended_at"),
        "duration_ms": manifest.get("duration_ms"),
        "gaps": manifest.get("gaps") or [],
        "markers": manifest.get("markers") or [],
        "timeline_samples": manifest.get("timeline_samples"),
        "wav": manifest.get("wav"),
    }
    report["ok"] = not report["issues"]
    return report


# --------------------------------------------------------------------------- 时间线
def load_jsonl(path: str | Path) -> list[dict]:
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def build_timeline(session_id: str, defense_events: Iterable[dict],
                   ws_events: Iterable[dict] | None = None,
                   manifest: dict | None = None,
                   session_meta: dict | None = None,
                   phases: Iterable[dict] | None = None,
                   segments: Iterable[dict] | None = None) -> dict:
    """合并 defense DB 事件与可选 ws_events.jsonl，输出统一音频时间轴与耳语提示列表。

    时间轴主定位：audio_offset_ms（16kHz 样本 / 16）。wall_ms 仅作同步校验。
    """
    ws_events = list(ws_events or [])
    defense_events = list(defense_events or [])
    unified: list[dict] = []
    seq = 0
    for e in defense_events:
        payload = parse_json_maybe(e.get("payload"), {}) or {}
        seq += 1
        unified.append({
            "order": seq,
            "source": "defense_db",
            "event_type": e.get("event_type"),
            "audio_offset_ms": int(e.get("audio_offset_ms") or 0),
            "wall_ms": e.get("wall_ms"),
            "wall_iso": iso_from_ms(e.get("wall_ms")),
            "event_id": e.get("event_id"),
            "payload": payload,
        })
    for e in ws_events:
        payload = e.get("payload") if isinstance(e.get("payload"), dict) else {}
        offset = payload.get("audio_offset_ms")
        if offset is None:
            offset = e.get("audio_offset_ms", 0)
        seq += 1
        unified.append({
            "order": seq,
            "source": "ws_event_log",
            "event_type": payload.get("type") or e.get("event_type") or "unknown",
            "audio_offset_ms": int(offset or 0),
            "wall_ms": e.get("wall_ms"),
            "wall_iso": iso_from_ms(e.get("wall_ms")),
            "event_id": None,
            "payload": payload,
        })
    unified.sort(key=lambda x: (x["audio_offset_ms"], 0 if x["source"] == "defense_db" else 1, x["order"]))

    # 耳语与播放生命周期归并（优先以 ws_event_log 中的完整 whisper 字段；DB 事件兜底）
    prompts_by_id: dict[str, dict] = {}
    for ev in unified:
        et = ev["event_type"]
        p = ev["payload"]
        if et == "whisper":
            wid = str(p.get("id") or p.get("whisper_id") or f"w_at_{ev['audio_offset_ms']}")
            rec = prompts_by_id.setdefault(wid, {"prompt_id": wid, "source": ev["source"]})
            rec.update({
                "emitted_audio_ms": ev["audio_offset_ms"],
                "emitted_wall_ms": ev["wall_ms"],
                "cue_index": p.get("cue_index", p.get("cue")),
                "text": p.get("text"),
                "is_repeat": bool(p.get("is_repeat", False)),
                "stall_policy": p.get("stall_policy"),
                "stall_reasons": p.get("stall_reasons") or [],
                "stall_seconds": p.get("stall_seconds"),
                "decision_ms": p.get("decision_ms"),
                "compute_ms": p.get("compute_ms"),
                "audio_url": p.get("audio_url"),
            })
        elif et in ("play_started", "play_done", "play_cancelled", "play_error"):
            wid = str(p.get("whisper_id") or "")
            if not wid:
                continue
            rec = prompts_by_id.setdefault(wid, {"prompt_id": wid, "source": ev["source"]})
            key = et.replace("play_", "")
            rec[f"play_{key}_audio_ms"] = ev["audio_offset_ms"]
            rec[f"play_{key}_wall_ms"] = ev["wall_ms"]
        elif et in ("resume", "whisper_cancel"):
            wid = str(p.get("whisper_id") or "")
            if wid:
                rec = prompts_by_id.setdefault(wid, {"prompt_id": wid, "source": ev["source"]})
                if et == "resume":
                    rec["resume_audio_ms"] = ev["audio_offset_ms"]
                    rec["resume_wall_ms"] = ev["wall_ms"]
                    rec["resumed_after_ms"] = p.get("resumed_after_ms")
                else:
                    rec["cancel_audio_ms"] = ev["audio_offset_ms"]
                    rec["cancel_wall_ms"] = ev["wall_ms"]
                    rec["cancel_reason"] = p.get("reason")

    # 有些实现里 whisper_cancel 不带 whisper_id，取最近一个尚未取消的播放
    for ev in unified:
        if ev["event_type"] == "whisper_cancel" and not ev["payload"].get("whisper_id"):
            open_ids = [pid for pid, r in prompts_by_id.items() if r.get("play_started_audio_ms") is not None]
            if open_ids:
                rec = prompts_by_id[open_ids[-1]]
                rec.setdefault("cancel_audio_ms", ev["audio_offset_ms"])
                rec.setdefault("cancel_wall_ms", ev["wall_ms"])
                rec.setdefault("cancel_reason", ev["payload"].get("reason"))
                rec["cancel_without_id"] = True

    prompts = []
    for rec in prompts_by_id.values():
        rec.setdefault("is_repeat", False)
        rec.setdefault("stall_reasons", [])
        # 实际出声时间优先用前端 play_started 上报；没有则退回 whisper 下发时间
        if rec.get("play_started_audio_ms") is not None:
            rec["effective_prompt_ms"] = rec["play_started_audio_ms"]
            rec["prompt_time_basis"] = "play_started"
        else:
            rec["effective_prompt_ms"] = rec.get("emitted_audio_ms")
            rec["prompt_time_basis"] = "whisper_emitted"
        # 用户恢复讲话后的停止延迟：play_cancelled / whisper_cancel / resume 同一时间轴
        stop_ms = rec.get("play_cancelled_audio_ms")
        if stop_ms is None:
            stop_ms = rec.get("cancel_audio_ms")
        resume_ms = rec.get("resume_audio_ms")
        if resume_ms is not None and stop_ms is not None and stop_ms >= resume_ms:
            rec["resume_to_stop_ms"] = stop_ms - resume_ms
        elif resume_ms is not None and rec.get("cancel_wall_ms") and rec.get("resume_wall_ms"):
            d_wall = rec["cancel_wall_ms"] - rec["resume_wall_ms"]
            if d_wall >= 0:
                rec["resume_to_stop_ms"] = d_wall
        prompts.append(rec)
    prompts.sort(key=lambda r: (r.get("effective_prompt_ms") if r.get("effective_prompt_ms") is not None else 0))

    # 同步检查：音频时长 vs 最后事件偏移；wall 与 audio 偏移的线性一致性
    timeline_samples = int((manifest or {}).get("timeline_samples") or 0)
    duration_ms = int((manifest or {}).get("duration_ms") or (timeline_samples // 16))
    offsets = [e["audio_offset_ms"] for e in unified]
    sync: dict[str, Any] = {
        "recording_duration_ms": duration_ms,
        "timeline_samples": timeline_samples,
        "event_count": len(unified),
        "ws_event_count": len(ws_events),
        "defense_event_count": len(defense_events),
        "max_event_audio_ms": max(offsets) if offsets else None,
        "event_offset_within_recording": (max(offsets) <= duration_ms + 500) if offsets and duration_ms else None,
    }
    # 用 started_at + audio_offset 预测墙钟，与事件 wall_ms 比较（取中位数绝对偏差）
    started = (manifest or {}).get("started_at")
    drift = []
    if started:
        for e in unified:
            if e.get("wall_ms") and e["event_type"] in ("whisper", "play_started", "play_cancelled", "resume", "asr"):
                pred = (float(started) * 1000.0) + e["audio_offset_ms"]
                drift.append(float(e["wall_ms"]) - pred)
    if drift:
        drift_sorted = sorted(drift)
        sync["wall_audio_drift_ms"] = {
            "n": len(drift),
            "median": round(statistics.median(drift_sorted), 1),
            "p95_abs": round(percentile([abs(x) for x in drift], 95), 1),
            "note": "以 manifest.started_at + audio_offset_ms 预测墙钟与事件 wall_ms 的差；首帧到达延迟/处理抖动会带来偏移",
        }
    return {
        "tool_version": TOOL_VERSION,
        "session_id": session_id,
        "exported_at": utc_now(),
        "session_meta": session_meta or {},
        "manifest": manifest or {},
        "recording": {
            "duration_ms": duration_ms,
            "timeline_samples": timeline_samples,
            "wav": (manifest or {}).get("wav"),
        },
        "phases": list(phases or []),
        "segments": list(segments or []),
        "events": unified,
        "prompts": prompts,
        "sync": sync,
    }


def timeline_to_csv_rows(timeline: dict) -> list[dict]:
    rows = []
    for e in timeline.get("events") or []:
        rows.append({
            "session_id": timeline.get("session_id"),
            "audio_offset_ms": e.get("audio_offset_ms"),
            "wall_iso": e.get("wall_iso"),
            "source": e.get("source"),
            "event_type": e.get("event_type"),
            "payload_json": json.dumps(e.get("payload") or {}, ensure_ascii=False),
        })
    return rows


# --------------------------------------------------------------------------- 标注校验
def validate_annotation(record: dict) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(record, dict):
        return {"ok": False, "errors": ["标注记录不是对象"], "warnings": []}
    dataset_type = record.get("dataset_type")
    if dataset_type not in DATASET_TYPES:
        errors.append(f"dataset_type 非法或缺失：{dataset_type!r}")
    for k in ("scenario_id", "session_id", "policy"):
        if not record.get(k):
            errors.append(f"缺少字段 {k}")
    if record.get("policy") and record.get("policy") not in ("A", "B", "C", "D", "E"):
        errors.append(f"policy 非法：{record.get('policy')}")
    if dataset_type == "human_speech":
        if record.get("consent_confirmed") is not True:
            errors.append("真人数据必须显式记录 consent_confirmed=true")
        if not record.get("participant_id"):
            errors.append("真人数据缺少匿名 participant_id")
        if not record.get("audio_file"):
            errors.append("真人数据缺少本地相对 audio_file")
        if not record.get("annotator"):
            errors.append("真人数据缺少 annotator（第二标注者匿名编号）")
        if record.get("gold_version") in (None, ""):
            errors.append("真人数据缺少 gold_version")
    events = record.get("events")
    if not isinstance(events, list) or not events:
        errors.append("events 必须是非空列表")
        events = []
    seen_ids = set()
    for i, ev in enumerate(events):
        tag = f"events[{i}]"
        if not isinstance(ev, dict):
            errors.append(f"{tag} 不是对象")
            continue
        event_type = ev.get("event_type") or ev.get("kind")
        if ev.get("event_type") and ev.get("kind") and ev.get("event_type") != ev.get("kind"):
            errors.append(f"{tag} event_type 与 kind 不一致：{ev.get('event_type')!r} vs {ev.get('kind')!r}")
        for k in ("event_id", "start_s", "end_s", "stall_onset_s",
                  "should_prompt", "semantic_reason", "source"):
            if k not in ev or ev.get(k) in (None, ""):
                errors.append(f"{tag} 缺少字段 {k}")
        if not event_type:
            errors.append(f"{tag} 缺少字段 event_type")
        if dataset_type == "human_speech":
            # 任务书 E：每个事件至少包含 participant_id/session_id/event_type/self_report/annotator/gold_version
            for k in ("participant_id", "session_id", "event_type", "self_report",
                      "annotator", "gold_version"):
                if k not in ev or ev.get(k) in (None, ""):
                    errors.append(f"{tag} 真人事件缺少字段 {k}")
            for k, top in (("participant_id", "participant_id"), ("session_id", "session_id"),
                           ("annotator", "annotator"), ("gold_version", "gold_version")):
                if ev.get(k) not in (None, "") and record.get(top) not in (None, "") \
                        and str(ev.get(k)) != str(record.get(top)):
                    warnings.append(f"{tag} {k}={ev.get(k)!r} 与顶层 {top}={record.get(top)!r} 不一致")
        eid = ev.get("event_id")
        if eid in seen_ids:
            errors.append(f"{tag} event_id 重复：{eid}")
        seen_ids.add(eid)
        kind = event_type
        if kind not in EVENT_KINDS:
            errors.append(f"{tag} event_type/kind 非法：{kind!r}")
        try:
            start_s = float(ev.get("start_s"))
            end_s = float(ev.get("end_s"))
            onset_s = float(ev.get("stall_onset_s"))
            if end_s <= start_s:
                errors.append(f"{tag} end_s 必须大于 start_s")
            if onset_s < start_s - 1e-6 or onset_s > end_s + 1e-6:
                errors.append(f"{tag} stall_onset_s 必须位于 [start_s, end_s]")
        except (TypeError, ValueError):
            errors.append(f"{tag} 时间字段不是数字")
        should = bool(ev.get("should_prompt"))
        if kind in POSITIVE_KINDS:
            if not should:
                errors.append(f"{tag} {kind} 必须 should_prompt=true")
            win = ev.get("allowed_prompt_window_s")
            if not (isinstance(win, list) and len(win) == 2):
                errors.append(f"{tag} {kind} 必须提供 allowed_prompt_window_s=[earliest, latest]")
            else:
                try:
                    a, b = float(win[0]), float(win[1])
                    if b <= a:
                        errors.append(f"{tag} allowed_prompt_window_s 上界必须大于下界")
                    if a < 0:
                        errors.append(f"{tag} allowed_prompt_window_s 不能为负")
                except (TypeError, ValueError):
                    errors.append(f"{tag} allowed_prompt_window_s 不是数字")
            src = str(ev.get("source") or "")
            low = src.lower()
            if dataset_type == "human_speech" and kind == "true_stall":
                if not ("speaker_self_report" in low or "annotator_confirm" in low or "annotator" in low):
                    errors.append(f"{tag} 真人 true_stall 来源必须是演讲者自报或人工标注确认，当前：{src}")
                if any(w in low for w in ("silence_threshold", "auto_stall", "silence_length", "threshold_auto")):
                    errors.append(f"{tag} 禁止由静音时长自动生成真人金标：{src}")
            if dataset_type == "human_speech" and kind == "simulated_stall":
                if not any(w in low for w in ("protocol", "simulated", "arranged", "annotator", "speaker_self_report")):
                    errors.append(f"{tag} 模拟忘词来源应标明 protocol_arranged/simulated/annotator，当前：{src}")
        else:
            if should:
                warnings.append(f"{tag} event_type={kind} 通常 should_prompt=false，请确认人工语义标注")
        if ev.get("should_prompt") is False and ev.get("expected_max_prompts") not in (None, 0):
            warnings.append(f"{tag} should_prompt=false 时 expected_max_prompts 应为 0")
        expected = int(ev.get("expected_max_prompts", 1 if should else 0) or 0)
        if expected < 0:
            errors.append(f"{tag} expected_max_prompts 不能为负")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


# --------------------------------------------------------------------------- 指标计算
def percentile(values: Iterable[float], pct: float) -> float | None:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def _prompt_time_ms(prompt: dict) -> float | None:
    for k in ("effective_prompt_ms", "play_started_audio_ms", "emitted_audio_ms"):
        v = prompt.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


def _ev_kind(ev: dict) -> str | None:
    return ev.get("event_type") or ev.get("kind")


def compute_session_metrics(annotation: dict, timeline: dict) -> dict:
    """把人工金标事件与系统提示对齐，返回单场明细与失败案例。

    判定口径（与 R8.1 标注规范一致）：
    - true_stall（自然忘词）在 allowed_prompt_window_s 内的首个提示记 TP，触发延迟 = 该提示时刻 - stall_onset_s；
    - simulated_stall（人为安排的模拟忘词）单独分层统计，不计入自然 true_stall 的 TP/FP/FN；
    - 没有任何窗口内提示的 true_stall 记 FN（漏检），且其延迟不进入 P50/P95 延迟分布；
    - 提示落在非提示事件上、positive 窗口外或任何标注区间外记 FP；
    - 同一窗口内超过 expected_max_prompts 的额外提示、或系统标记 is_repeat 的提示记重复提示
      （重复提示单独统计，不再重复计入 FP；若重复提示落在窗口外则同时记 FP）。
    """
    events = annotation.get("events") or []
    prompts = list(timeline.get("prompts") or [])
    prompts.sort(key=lambda p: (_prompt_time_ms(p) if _prompt_time_ms(p) is not None else 1e18))

    gold = []
    for ev in events:
        start_ms = float(ev["start_s"]) * 1000.0
        end_ms = float(ev["end_s"]) * 1000.0
        onset_ms = float(ev["stall_onset_s"]) * 1000.0
        kind = _ev_kind(ev)
        should = bool(ev.get("should_prompt"))
        win = ev.get("allowed_prompt_window_s")
        if should and isinstance(win, list) and len(win) == 2:
            w0, w1 = float(win[0]) * 1000.0, float(win[1]) * 1000.0
        else:
            w0, w1 = start_ms, end_ms
        gold.append({
            "event": ev, "kind": kind, "start_ms": start_ms, "end_ms": end_ms, "onset_ms": onset_ms,
            "should_prompt": should and kind in POSITIVE_KINDS, "w0": w0, "w1": w1,
            "expected_max_prompts": int(ev.get("expected_max_prompts", 1 if should else 0) or 0),
            "matched": [],
        })
    gold_by_id = {g["event"]["event_id"]: g for g in gold}

    cases = []
    tp = fp = duplicates = 0
    sim_tp = sim_duplicates = 0
    unmatched_prompts = []
    used_tp: set[str] = set()

    for prompt in prompts:
        t = _prompt_time_ms(prompt)
        pid = prompt.get("prompt_id") or f"p_{len(cases)}"
        item = {"prompt_id": pid, "time_ms": t, "is_repeat_flag": bool(prompt.get("is_repeat")),
                "cue_index": prompt.get("cue_index"), "text": prompt.get("text"),
                "classification": "unmatched"}
        if t is None:
            fp += 1
            item["classification"] = "fp_no_timestamp"
            cases.append(item)
            unmatched_prompts.append(item)
            continue

        # 1) true_stall / simulated_stall 窗口内候选（自然忘词优先；其次未达上限、时间最近）
        in_window = [g for g in gold if g["should_prompt"]
                     and g["w0"] - 1e-6 <= t <= g["w1"] + 1e-6]
        in_window.sort(key=lambda g: (0 if g["kind"] == "true_stall" else 1,
                                      len(g["matched"]) >= g["expected_max_prompts"],
                                      abs(g["onset_ms"] - t)))
        if in_window:
            g = in_window[0]
            eid = g["event"]["event_id"]
            g["matched"].append(t)
            item["matched_event"] = eid
            item["matched_kind"] = g["kind"]
            if eid not in used_tp and len(g["matched"]) == 1:
                used_tp.add(eid)
                delay = t - g["onset_ms"]
                item["trigger_delay_ms"] = round(delay, 1)
                if g["kind"] == "simulated_stall":
                    sim_tp += 1
                    item["classification"] = "simulated_tp"
                else:
                    tp += 1
                    item["classification"] = "tp"
            else:
                duplicates += 1
                if g["kind"] == "simulated_stall":
                    sim_duplicates += 1
                    item["classification"] = "simulated_duplicate"
                else:
                    item["classification"] = "duplicate"
                item["duplicate_of"] = eid
            cases.append(item)
            continue

        # 2) 落在非提示事件区间内 → FP
        non_prompt = [g for g in gold if not g["should_prompt"]
                      and g["start_ms"] - 1e-6 <= t <= g["end_ms"] + 1e-6]
        if non_prompt:
            g = non_prompt[0]
            fp += 1
            item["classification"] = "fp_normal_pause_or_other"
            item["matched_event"] = g["event"]["event_id"]
            item["matched_kind"] = g["kind"]
            item["reason"] = f"prompt_during_{g['kind']}"
            cases.append(item)
            unmatched_prompts.append(item)
            continue

        # 3) 落在 positive 事件区间但在允许窗口外 → FP（过早/过晚）
        stall_interval = [g for g in gold if g["should_prompt"]
                          and g["start_ms"] - 1e-6 <= t <= g["end_ms"] + 1e-6]
        if stall_interval:
            g = stall_interval[0]
            fp += 1
            item["classification"] = "fp_outside_allowed_window"
            item["matched_event"] = g["event"]["event_id"]
            item["matched_kind"] = g["kind"]
            item["reason"] = "too_early" if t < g["w0"] else ("too_late" if t > g["w1"] else "outside")
            cases.append(item)
            unmatched_prompts.append(item)
            continue

        # 4) 无对应金标事件：系统重复提示可记重复（带 is_repeat 且之前有 TP），否则 FP
        if prompt.get("is_repeat") and used_tp:
            duplicates += 1
            item["classification"] = "duplicate_global"
            cases.append(item)
            continue

        fp += 1
        item["classification"] = "fp_unmatched"
        cases.append(item)
        unmatched_prompts.append(item)

    # 逐 positive 事件汇总漏检与延迟（自然/模拟分开）
    true_stall_details = []
    simulated_stall_details = []
    for g in gold:
        if not g["should_prompt"]:
            continue
        ev = g["event"]
        matched = g["matched"]
        detected = len(matched) >= 1
        delay = round(matched[0] - g["onset_ms"], 1) if detected else None
        detail = {
            "event_id": ev["event_id"],
            "event_type": g["kind"],
            "kind": g["kind"],
            "start_s": ev.get("start_s"), "end_s": ev.get("end_s"),
            "stall_onset_s": ev.get("stall_onset_s"),
            "allowed_prompt_window_s": ev.get("allowed_prompt_window_s"),
            "detected": detected,
            "trigger_delay_ms": delay,
            "prompt_count_in_window": len(matched),
            "expected_max_prompts": g["expected_max_prompts"],
            "extra_prompts": max(0, len(matched) - g["expected_max_prompts"]),
            "semantic_reason": ev.get("semantic_reason"),
            "self_report": ev.get("self_report"),
        }
        if g["kind"] == "simulated_stall":
            simulated_stall_details.append(detail)
        else:
            true_stall_details.append(detail)

    normal_events = [g for g in gold if not g["should_prompt"]]
    normal_with_prompt = []
    for g in normal_events:
        eid = g["event"]["event_id"]
        hits = [c for c in cases if c.get("matched_event") == eid
                and c["classification"].startswith("fp")]
        if hits:
            normal_with_prompt.append({"event_id": eid, "kind": g["kind"], "event_type": g["kind"],
                                       "prompt_count": len(hits)})

    # 按事件类型汇总（覆盖自然/模拟/所有正常停顿类型，作为分层结果）
    by_event_type: dict[str, dict] = {}
    for g in gold:
        k = g["kind"] or "unknown"
        slot = by_event_type.setdefault(k, {
            "event_type": k, "total": 0, "should_prompt_total": 0,
            "detected": 0, "missed": 0, "prompts_in_window": 0,
            "prompts_fp": 0, "duplicate_prompts": 0,
        })
        slot["total"] += 1
        if g["should_prompt"]:
            slot["should_prompt_total"] += 1
            slot["detected"] += int(len(g["matched"]) >= 1)
            slot["missed"] += int(len(g["matched"]) == 0)
            slot["prompts_in_window"] += len(g["matched"])
            slot["duplicate_prompts"] += max(0, len(g["matched"]) - g["expected_max_prompts"])
        else:
            hits = [c for c in cases if c.get("matched_event") == g["event"]["event_id"]
                    and c["classification"].startswith("fp")]
            slot["prompts_fp"] += len(hits)

    true_stalls = true_stall_details
    fn = sum(1 for x in true_stalls if not x["detected"])
    detected_n = sum(1 for x in true_stalls if x["detected"])
    delays = [x["trigger_delay_ms"] for x in true_stalls if x["detected"] and x["trigger_delay_ms"] is not None]
    sim_total = len(simulated_stall_details)
    sim_detected = sum(1 for x in simulated_stall_details if x["detected"])
    sim_fn = sim_total - sim_detected
    sim_delays = [x["trigger_delay_ms"] for x in simulated_stall_details
                  if x["detected"] and x["trigger_delay_ms"] is not None]

    # 恢复后停止提示延迟（兼容直接传入原始 resume/play_cancelled 字段的时间线）
    resume_latencies = []
    play_started_n = play_cancelled_on_resume = 0
    for p in prompts:
        if p.get("play_started_audio_ms") is not None:
            play_started_n += 1
        r2s = p.get("resume_to_stop_ms")
        if r2s is None and p.get("resume_audio_ms") is not None and p.get("play_cancelled_audio_ms") is not None:
            if float(p["play_cancelled_audio_ms"]) >= float(p["resume_audio_ms"]):
                r2s = float(p["play_cancelled_audio_ms"]) - float(p["resume_audio_ms"])
        if r2s is None and p.get("resume_wall_ms") and p.get("play_cancelled_wall_ms"):
            if float(p["play_cancelled_wall_ms"]) >= float(p["resume_wall_ms"]):
                r2s = float(p["play_cancelled_wall_ms"]) - float(p["resume_wall_ms"])
        if r2s is not None:
            p["resume_to_stop_ms"] = round(float(r2s), 1)
            resume_latencies.append(float(r2s))
            play_cancelled_on_resume += 1

    precision = tp / (tp + fp) if (tp + fp) else (1.0 if tp == 0 and fp == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if (precision is not None and recall is not None and (precision + recall) > 0) else None
    duration_ms = ((timeline.get("recording") or {}).get("duration_ms")
                   or (timeline.get("manifest") or {}).get("duration_ms")
                   or (float(annotation.get("duration_s") or 0) * 1000.0) or 1.0)
    duration_min = max(float(duration_ms) / 60000.0, 1e-9)
    total_prompts = len(prompts)

    stress = bool(annotation.get("stress_script_position_error")) or any(
        _ev_kind(ev) == "script_position_error" or ev.get("stress_script_position_error")
        for ev in events)
    stress_event_ids = {g["event"]["event_id"] for g in gold
                        if not g["should_prompt"]
                        and (g["kind"] == "script_position_error"
                             or g["event"].get("stress_script_position_error"))}
    stress_prompts = [c for c in cases
                      if c["classification"].startswith("fp")
                      and (c.get("matched_event") in stress_event_ids
                           or (c.get("matched_event") in gold_by_id
                               and gold_by_id[c["matched_event"]]["kind"] == "script_position_error"))]
    stress_detail = None
    if stress:
        # 鲁棒性口径：把标注为讲稿位置异常/低置信度的场景单独看误提示与系统提示数
        stress_detail = {
            "script_position_error_event_count": sum(1 for ev in events if _ev_kind(ev) == "script_position_error"),
            "fp_prompt_count": len(stress_prompts),
            "total_prompt_count": total_prompts,
            "wrong_prompts_per_min": round(len(stress_prompts) / duration_min, 3),
        }

    return {
        "scenario_id": annotation.get("scenario_id"),
        "session_id": annotation.get("session_id"),
        "participant_id": annotation.get("participant_id"),
        "policy": annotation.get("policy"),
        "dataset_type": annotation.get("dataset_type"),
        "round_index": annotation.get("round_index"),
        "policy_order": annotation.get("policy_order"),
        "script_id": annotation.get("script_id"),
        "metrics": {
            "tp": tp, "fp": fp, "fn": fn, "duplicates": duplicates,
            "true_stall_total": len(true_stalls),
            "true_stall_detected": detected_n,
            "precision": round(precision, 4),
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "true_stall_miss_rate": round(fn / len(true_stalls), 4) if true_stalls else None,
            "simulated_stall_total": sim_total,
            "simulated_stall_detected": sim_detected,
            "simulated_stall_tp": sim_tp,
            "simulated_stall_fn": sim_fn,
            "simulated_stall_duplicates": sim_duplicates,
            "simulated_stall_miss_rate": round(sim_fn / sim_total, 4) if sim_total else None,
            "simulated_trigger_delay_ms_p50": round(percentile(sim_delays, 50), 1) if sim_delays else None,
            "simulated_trigger_delay_ms_p95": round(percentile(sim_delays, 95), 1) if sim_delays else None,
            "normal_pause_event_total": len(normal_events),
            "normal_pause_events_with_prompt": len(normal_with_prompt),
            "normal_pause_false_prompt_rate": (round(len(normal_with_prompt) / len(normal_events), 4)
                                               if normal_events else None),
            "trigger_delay_ms_p50": round(percentile(delays, 50), 1) if delays else None,
            "trigger_delay_ms_p95": round(percentile(delays, 95), 1) if delays else None,
            "trigger_delay_n": len(delays),
            "total_prompts": total_prompts,
            "total_repeat_normal_pause_events": len(normal_with_prompt),
            "repeat_prompt_rate": round(duplicates / total_prompts, 4) if total_prompts else 0.0,
            "wrong_prompts_per_min": round(fp / duration_min, 3),
            "prompts_played": play_started_n,
            "resume_stop_count": play_cancelled_on_resume,
            "resume_cancel_latency_ms_p50": round(percentile(resume_latencies, 50), 1) if resume_latencies else None,
            "resume_cancel_latency_ms_p95": round(percentile(resume_latencies, 95), 1) if resume_latencies else None,
            "script_position_error_robustness": stress_detail,
            "subjective_disturbance_1_5": annotation.get("subjective_disturbance_1_5"),
            "subjective_timeliness_1_5": annotation.get("subjective_timeliness_1_5"),
            "normal_events_by_type": {k: v for k, v in by_event_type.items()
                                      if k not in POSITIVE_KINDS},
        },
        "event_type_breakdown": by_event_type,
        "true_stall_details": true_stall_details,
        "simulated_stall_details": simulated_stall_details,
        "normal_pause_failures": normal_with_prompt,
        "prompt_cases": cases,
        "failures": {
            "missed_true_stalls": [x for x in true_stalls if not x["detected"]],
            "missed_simulated_stalls": [x for x in simulated_stall_details if not x["detected"]],
            "false_prompts": [c for c in cases if c["classification"].startswith("fp")],
            "duplicate_prompts": [c for c in cases if c["classification"].startswith("duplicate") or c["classification"] == "simulated_duplicate"],
            "summary": [
                *[f"漏检自然忘词 {x['event_id']}（stall_onset={x['stall_onset_s']}s）" for x in true_stalls if not x["detected"]],
                *[f"漏检模拟忘词 {x['event_id']}（stall_onset={x['stall_onset_s']}s）" for x in simulated_stall_details if not x["detected"]],
                *[f"误提示 {c['prompt_id']} @ {round(c['time_ms'],1) if c['time_ms'] is not None else None}ms: {c.get('reason', c['classification'])}"
                  for c in cases if c["classification"].startswith("fp")],
                *[f"重复提示 {c['prompt_id']} @ {round(c['time_ms'],1) if c['time_ms'] is not None else None}ms"
                  for c in cases if c["classification"].startswith("duplicate") or c["classification"] == "simulated_duplicate"],
            ],
        },
        "_resume_latencies_ms": resume_latencies,
        "_duration_ms": float(duration_ms),
    }


def aggregate_metrics(sessions: list[dict]) -> dict:
    """把多场单场指标合并为策略级指标（不以场均值掩盖漏检）。"""
    tp = sum(s["metrics"]["tp"] for s in sessions)
    fp = sum(s["metrics"]["fp"] for s in sessions)
    fn = sum(s["metrics"]["fn"] for s in sessions)
    duplicates = sum(s["metrics"]["duplicates"] for s in sessions)
    total_prompts = sum(s["metrics"]["total_prompts"] for s in sessions)
    true_total = sum(1 for s in sessions for x in s["true_stall_details"])
    detected_n = sum(1 for s in sessions for x in s["true_stall_details"] if x["detected"])
    delays = [x["trigger_delay_ms"] for s in sessions for x in s["true_stall_details"]
              if x["detected"] and x["trigger_delay_ms"] is not None]
    normal_total = sum(s["metrics"]["normal_pause_event_total"] for s in sessions)
    normal_hit = sum(s["metrics"]["normal_pause_events_with_prompt"] for s in sessions)
    resume_vals = [v for s in sessions for v in s.get("_resume_latencies_ms", [])]
    duration_ms = sum(float(s.get("_duration_ms") or 0) for s in sessions)
    duration_min = max(duration_ms / 60000.0, 1e-9)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if tp == 0 and fp == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if (recall is not None and (precision + recall) > 0) else None
    subjective = [s["metrics"]["subjective_disturbance_1_5"] for s in sessions
                  if s["metrics"].get("subjective_disturbance_1_5") is not None]
    timeliness = [s["metrics"]["subjective_timeliness_1_5"] for s in sessions
                  if s["metrics"].get("subjective_timeliness_1_5") is not None]
    stress_sessions = [s for s in sessions if s["metrics"].get("script_position_error_robustness")]
    sim_details = [x for s in sessions for x in s.get("simulated_stall_details", [])]
    sim_total = len(sim_details)
    sim_detected = sum(1 for x in sim_details if x["detected"])
    sim_delays = [x["trigger_delay_ms"] for x in sim_details
                  if x["detected"] and x["trigger_delay_ms"] is not None]
    by_type: dict[str, dict] = {}
    for s in sessions:
        for k, v in (s.get("event_type_breakdown") or {}).items():
            slot = by_type.setdefault(k, {
                "event_type": k, "total": 0, "should_prompt_total": 0,
                "detected": 0, "missed": 0, "prompts_in_window": 0,
                "prompts_fp": 0, "duplicate_prompts": 0,
            })
            for kk in ("total", "should_prompt_total", "detected", "missed",
                       "prompts_in_window", "prompts_fp", "duplicate_prompts"):
                slot[kk] += int(v.get(kk, 0))
    return {
        "sessions": len(sessions),
        "duration_s": round(duration_ms / 1000.0, 2),
        "tp": tp, "fp": fp, "fn": fn, "duplicates": duplicates,
        "true_stall_total": true_total,
        "true_stall_detected": detected_n,
        "precision": round(precision, 4),
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "true_stall_miss_rate": round(fn / true_total, 4) if true_total else None,
        "simulated_stall_total": sim_total,
        "simulated_stall_detected": sim_detected,
        "simulated_stall_miss_rate": (round((sim_total - sim_detected) / sim_total, 4)
                                      if sim_total else None),
        "simulated_trigger_delay_ms_p50": round(percentile(sim_delays, 50), 1) if sim_delays else None,
        "simulated_trigger_delay_ms_p95": round(percentile(sim_delays, 95), 1) if sim_delays else None,
        "normal_pause_event_total": normal_total,
        "normal_pause_events_with_prompt": normal_hit,
        "normal_pause_false_prompt_rate": round(normal_hit / normal_total, 4) if normal_total else None,
        "trigger_delay_ms_p50": round(percentile(delays, 50), 1) if delays else None,
        "trigger_delay_ms_p95": round(percentile(delays, 95), 1) if delays else None,
        "trigger_delay_n": len(delays),
        "prompt_total": total_prompts,
        "repeat_prompt_rate": round(duplicates / total_prompts, 4) if total_prompts else 0.0,
        "wrong_prompts_per_min": round(fp / duration_min, 3),
        "resume_cancel_latency_ms_p50": round(percentile(resume_vals, 50), 1) if resume_vals else None,
        "resume_cancel_latency_ms_p95": round(percentile(resume_vals, 95), 1) if resume_vals else None,
        "resume_stop_count": len(resume_vals),
        "event_type_breakdown": by_type,
        "script_position_error_sessions": len(stress_sessions),
        "script_position_error_wrong_prompts_per_min": (
            round(sum(s["metrics"]["script_position_error_robustness"]["fp_prompt_count"] for s in stress_sessions)
                  / max(sum(float(s.get("_duration_ms") or 0) for s in stress_sessions) / 60000.0, 1e-9), 3)
            if stress_sessions else None),
        "subjective_disturbance_mean": round(statistics.mean(subjective), 3) if subjective else None,
        "subjective_disturbance_median": round(statistics.median(subjective), 3) if subjective else None,
        "subjective_timeliness_mean": round(statistics.mean(timeliness), 3) if timeliness else None,
        "subjective_timeliness_median": round(statistics.median(timeliness), 3) if timeliness else None,
    }


def evaluate_bundle(records: list[dict]) -> dict:
    """records: [{annotation, timeline}]；按 dataset_type 分层后按 policy 分组计算，禁止混合层级。"""
    layers: dict[str, dict[str, list[dict]]] = {}
    validation: list[dict] = []
    session_results: list[dict] = []
    for rec in records:
        ann = rec.get("annotation") or {}
        tl = rec.get("timeline") or {}
        v = validate_annotation(ann)
        validation.append({"scenario_id": ann.get("scenario_id"), "session_id": ann.get("session_id"),
                           "ok": v["ok"], "errors": v["errors"], "warnings": v["warnings"]})
        if not v["ok"]:
            continue
        m = compute_session_metrics(ann, tl)
        # 补充聚合所需原始列表
        m["_resume_latencies_ms"] = [p["resume_to_stop_ms"] for p in (tl.get("prompts") or [])
                                     if p.get("resume_to_stop_ms") is not None]
        m["_duration_ms"] = ((tl.get("recording") or {}).get("duration_ms")
                             or (float(ann.get("duration_s") or 0) * 1000.0) or 1.0)
        session_results.append(m)
        layer = ann.get("dataset_type") or "unknown"
        policy = ann.get("policy") or "unknown"
        layers.setdefault(layer, {}).setdefault(policy, []).append(m)

    layer_out = {}
    paired_by_participant = []
    for layer, policies in layers.items():
        layer_out[layer] = {}
        for policy, sessions in sorted(policies.items()):
            agg = aggregate_metrics(sessions)
            agg["cases"] = [{
                "scenario_id": s["scenario_id"], "session_id": s["session_id"],
                "metrics": s["metrics"], "failures_summary": s["failures"]["summary"],
            } for s in sessions]
            layer_out[layer][policy] = agg
        # 按参与者配对：同一 participant_id 的 A/E 逐场并排，便于人工对照与小样本逐例解释
        by_part: dict[str, list[dict]] = {}
        for policy, sessions in policies.items():
            for s in sessions:
                pid = s.get("participant_id") or "unknown"
                by_part.setdefault(pid, []).append(s)
        for pid, sessions in sorted(by_part.items()):
            sessions = sorted(sessions, key=lambda s: (s.get("round_index") or 99, s.get("policy") or ""))
            paired_by_participant.append({
                "layer": layer,
                "participant_id": pid,
                "policy_order": next((s.get("policy_order") for s in sessions if s.get("policy_order")), None),
                "rounds": [{
                    "policy": s.get("policy"),
                    "session_id": s.get("session_id"),
                    "round_index": s.get("round_index"),
                    "script_id": s.get("script_id"),
                    "metrics": s["metrics"],
                    "failures_summary": s["failures"]["summary"],
                } for s in sessions],
            })
    return {
        "tool_version": TOOL_VERSION,
        "generated_at": utc_now(),
        "metric_definitions": {
            "precision": "TP/(TP+FP)，TP=落在自然 true_stall 允许提示窗口内的首个提示；窗口外/正常停顿/未匹配提示均计 FP；模拟忘词 simulated_stall 单独统计，不混入自然 TP/FP/FN",
            "recall": "TP/(TP+FN)，没有窗口内提示的自然 true_stall 计 FN；漏检率=FN/true_stall_total",
            "simulated_stall": "人为安排的模拟忘词（simulated_stall）单独分层：首个窗口内提示记 simulated_tp，漏检记 simulated_stall_miss_rate，不混入自然忘词指标",
            "trigger_delay_ms": "允许窗口内首个提示时刻 - 人工 stall_onset_s；仅对已检出 true_stall 统计 P50/P95，未检出计 FN 且不进入延迟分母",
            "resume_cancel_latency_ms": "恢复讲话 resume 事件到 play_cancelled/whisper_cancel 的音频时间轴差（或同源墙钟差）",
            "normal_pause_false_prompt_rate": "至少出现 1 次误提示的正常停顿/非提示事件数 / 全部非提示事件数",
            "wrong_prompts_per_min": "FP 提示总数 / 会话总分钟数",
            "repeat_prompt_rate": "重复提示数 / 总提示数；重复提示=同一窗口超出 expected_max_prompts 或系统 is_repeat 标记",
        },
        "validation": validation,
        "layers": layer_out,
        "paired_by_participant": paired_by_participant,
        "session_count": len(session_results),
        "session_results": session_results,
    }


def sanitize_metrics_output(result: dict) -> dict:
    """输出可分享指标前剥离提示文本、语义原因/自报原文等自由文本，仅保留指标、ID 与时间。"""
    out = json.loads(json.dumps(result, ensure_ascii=False))
    for s in out.get("session_results") or []:
        for c in s.get("prompt_cases") or []:
            c.pop("text", None)
        for x in s.get("true_stall_details") or []:
            x.pop("semantic_reason", None)
            x.pop("self_report", None)
        for x in s.get("simulated_stall_details") or []:
            x.pop("semantic_reason", None)
            x.pop("self_report", None)
        for c in ((s.get("failures") or {}).get("false_prompts") or []):
            c.pop("text", None)
    out["sanitized_for_sharing"] = True
    out["sanitized_removed_fields"] = ["prompt_cases[].text", "true_stall_details[].semantic_reason",
                                        "true_stall_details[].self_report", "simulated_stall_details[].semantic_reason",
                                        "simulated_stall_details[].self_report", "false_prompts[].text"]
    out["sanitization_note"] = "已移除提示文本、语义原因与自报自由文本；音频、原始时间线、自报自由文本不包含在本输出中"
    return out


# --------------------------------------------------------------------------- 匿名化
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_IDCARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_LONGNUM_RE = re.compile(r"(?<!\d)\d{12,}(?!\d)")
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s\"'，。；]+|/(?:home|Users|mnt|data)/[^\s\"'，。；]+)")


def _anon_id(prefix: str, value: Any, keep_pattern: str = r"^(?:p|P|a|A|ann|anon)[_-]?\d+$") -> str | None:
    if value in (None, ""):
        return None
    s = str(value)
    if re.match(keep_pattern, s):
        return s
    return f"{prefix}_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:8]}"


def redact_text(value: Any, extra_names: Iterable[str] | None = None) -> Any:
    if not isinstance(value, str):
        return value
    s = value
    for name in extra_names or []:
        if name and len(name) >= 1:
            s = s.replace(str(name), "<NAME>")
    s = _EMAIL_RE.sub("<EMAIL>", s)
    s = _IDCARD_RE.sub("<ID_NUMBER>", s)
    s = _PHONE_RE.sub("<PHONE>", s)
    s = _LONGNUM_RE.sub("<LONG_NUMBER>", s)
    s = _PATH_RE.sub("<LOCAL_PATH>", s)
    return s


def anonymize_record(annotation: dict, timeline: dict | None = None,
                     extra_names: Iterable[str] | None = None,
                     strip_transcript: bool = True) -> dict:
    """生成可本地归档/分享的匿名记录；默认不含原始音频、不保留转写原文与自由文本备注。"""
    ann = json.loads(json.dumps(annotation, ensure_ascii=False))
    out: dict[str, Any] = {
        "tool_version": TOOL_VERSION,
        "generated_at": utc_now(),
        "dataset_type": ann.get("dataset_type"),
        "scenario_id": _anon_id("sc", ann.get("scenario_id"), r"^(?:sc|p\d+_s\d+)[A-Za-z0-9_-]*$") or "sc_unknown",
        "participant_id": _anon_id("p", ann.get("participant_id")),
        "session_id": _anon_id("s", ann.get("session_id")),
        "policy": ann.get("policy"),
        "script_id": ann.get("script_id"),
        "annotator": _anon_id("a", ann.get("annotator"), r"^(?:a|ann)[_-]?\d+$"),
        "language": ann.get("language"),
        "duration_s": ann.get("duration_s"),
        "speech_rate_chars_per_s": ann.get("speech_rate_chars_per_s"),
        "self_reported_style": redact_text(ann.get("self_reported_style"), extra_names),
        "subjective_disturbance_1_5": ann.get("subjective_disturbance_1_5"),
        "subjective_timeliness_1_5": ann.get("subjective_timeliness_1_5"),
        "round_index": ann.get("round_index"),
        "policy_order": ann.get("policy_order"),
        "consent_confirmed": bool(ann.get("consent_confirmed")),
        "consent_record_id_hash": (hashlib.sha256(str(ann.get("consent_record_id") or "").encode()).hexdigest()[:16]
                                   if ann.get("consent_record_id") else None),
        "gold_version": ann.get("gold_version"),
        "stress_script_position_error": bool(ann.get("stress_script_position_error")),
        "events": [],
    }
    for ev in ann.get("events") or []:
        item = {
            "event_id": ev.get("event_id"),
            "event_type": _ev_kind(ev),
            "kind": _ev_kind(ev),
            "participant_id": _anon_id("p", ev.get("participant_id") or ann.get("participant_id")),
            "session_id": _anon_id("s", ev.get("session_id") or ann.get("session_id")),
            "start_s": ev.get("start_s"), "end_s": ev.get("end_s"),
            "stall_onset_s": ev.get("stall_onset_s"),
            "should_prompt": ev.get("should_prompt"),
            "allowed_prompt_window_s": ev.get("allowed_prompt_window_s"),
            "expected_max_prompts": ev.get("expected_max_prompts"),
            "source": redact_text(ev.get("source"), extra_names),
            "semantic_reason": redact_text(ev.get("semantic_reason"), extra_names),
            "self_report": (None if strip_transcript else redact_text(ev.get("self_report"), extra_names)),
            "annotator": _anon_id("a", ev.get("annotator") or ann.get("annotator"), r"^(?:a|ann)[_-]?\d+$"),
            "gold_version": ev.get("gold_version") or ann.get("gold_version"),
            "overlap_with_other_speaker": ev.get("overlap_with_other_speaker"),
            "stress_script_position_error": ev.get("stress_script_position_error"),
        }
        if not strip_transcript:
            item["notes"] = redact_text(ev.get("notes"), extra_names)
        out["events"].append(item)

    if timeline:
        out["recording"] = {
            "duration_ms": (timeline.get("recording") or {}).get("duration_ms"),
            "wav_sha256": ((timeline.get("manifest") or {}).get("checks") or {}).get("wav_sha256"),
        }
        out["prompts"] = []
        for p in timeline.get("prompts") or []:
            out["prompts"].append({
                "prompt_id": str(p.get("prompt_id") or ""),
                "effective_prompt_ms": p.get("effective_prompt_ms"),
                "play_started_audio_ms": p.get("play_started_audio_ms"),
                "play_cancelled_audio_ms": p.get("play_cancelled_audio_ms"),
                "resume_audio_ms": p.get("resume_audio_ms"),
                "resume_to_stop_ms": p.get("resume_to_stop_ms"),
                "is_repeat": bool(p.get("is_repeat")),
                "stall_policy": p.get("stall_policy"),
                "cue_index": p.get("cue_index"),
                "text": None if strip_transcript else redact_text(p.get("text"), extra_names),
            })
        out["sync"] = {
            "recording_duration_ms": (timeline.get("sync") or {}).get("recording_duration_ms"),
            "event_count": (timeline.get("sync") or {}).get("event_count"),
            "ws_event_count": (timeline.get("sync") or {}).get("ws_event_count"),
            "wall_audio_drift_ms": (timeline.get("sync") or {}).get("wall_audio_drift_ms"),
        }
    out["anonymization"] = {
        "raw_audio_included": False,
        "transcripts_stripped": bool(strip_transcript),
        "free_text_notes_stripped": bool(strip_transcript),
        "pii_redaction": ["email", "phone", "id_card", "long_number", "local_absolute_path", "extra_names"],
    }
    return out
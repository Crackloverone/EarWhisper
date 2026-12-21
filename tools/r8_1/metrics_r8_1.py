# -*- coding: utf-8 -*-
"""A/E 指标计算脚本（Precision/Recall/F1、误提示率、漏检率、延迟、取消延迟、重复提示、每分钟错误打扰）。

输入：
- 人工标注 JSON（每个会话一个文件；字段见 R8.1 标注规范），或包含列表的 JSON；
- 对应会话的统一时间线 JSON（`export_timeline_r8_1.py` 输出；含 prompts 与 events）。
  annotations 里若内嵌 `timeline` 字段，也支持直接读取。

硬约束：
- 按 dataset_type 分层报告，禁止把真人 speech 与合成/规则数据混算成一个总体准确率；
- 真人记录必须 consent_confirmed=true，true_stall 来源必须是演讲者自报或人工标注确认；
- 没有窗口内提示的 true_stall 明确计 FN，其延迟不进入 P50/P95 分母。

用法：
    python metrics_r8_1.py --annotations ann_dir --timelines timeline_dir --out metrics.json --csv metrics.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import evaluate_bundle, sanitize_metrics_output, utc_now  # noqa: E402


def _load_json_files(paths: list[str]) -> list[dict]:
    out = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files = sorted([x for x in p.rglob("*.json") if x.is_file()])
        elif p.exists():
            files = [p]
        else:
            raise SystemExit(f"路径不存在：{p}")
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception as exc:
                raise SystemExit(f"JSON 解析失败 {f}: {exc}")
            if isinstance(data, list):
                out.extend([x for x in data if isinstance(x, dict)])
            elif isinstance(data, dict):
                out.append(data)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", nargs="+", required=True, help="标注 JSON 文件或目录")
    ap.add_argument("--timelines", nargs="*", default=[], help="时间线 JSON 文件或目录")
    ap.add_argument("--out", default="metrics_r8_1.json")
    ap.add_argument("--csv", default="")
    ap.add_argument("--paired-csv", default="", help="按参与者 A/E 配对逐轮明细 CSV（默认与 --out 同目录）")
    ap.add_argument("--sessions-csv", default="", help="逐场指标 CSV（默认与 --out 同目录）")
    ap.add_argument("--sanitize", action="store_true", help="输出前剥离提示文本与语义原因，便于本地归档/分享")
    args = ap.parse_args()

    annotations = _load_json_files(args.annotations)
    timeline_files = _load_json_files(args.timelines) if args.timelines else []
    timelines_by_sid = {}
    for tl in timeline_files:
        if tl.get("prompts") is not None and tl.get("session_id"):
            timelines_by_sid[str(tl["session_id"])] = tl

    records = []
    missing = []
    for ann in annotations:
        # 仅把看起来像标注的记录纳入（有 events 字段）
        if "events" not in ann or "dataset_type" not in ann:
            continue
        tl = ann.get("timeline") if isinstance(ann.get("timeline"), dict) else None
        if tl is None:
            tl = timelines_by_sid.get(str(ann.get("session_id")))
        if tl is None and isinstance(ann.get("prompts"), list):
            tl = {"session_id": ann.get("session_id"), "prompts": ann.get("prompts"),
                  "recording": {"duration_ms": float(ann.get("duration_s") or 0) * 1000}}
        if tl is None:
            missing.append({"scenario_id": ann.get("scenario_id"), "session_id": ann.get("session_id")})
            continue
        records.append({"annotation": ann, "timeline": tl})

    result = evaluate_bundle(records)
    result["input"] = {
        "annotations_loaded": len(annotations),
        "timeline_files_loaded": len(timeline_files),
        "matched_sessions": len(records),
        "missing_timeline": missing,
    }
    if args.sanitize:
        result = sanitize_metrics_output(result)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = Path(args.csv) if args.csv else out.with_suffix(".csv")
    fields = ["layer", "policy", "sessions", "duration_s", "tp", "fp", "fn", "duplicates",
              "true_stall_total", "true_stall_detected", "precision", "recall", "f1",
              "true_stall_miss_rate", "simulated_stall_total", "simulated_stall_detected",
              "simulated_stall_miss_rate", "simulated_trigger_delay_ms_p50", "simulated_trigger_delay_ms_p95",
              "normal_pause_false_prompt_rate", "trigger_delay_ms_p50",
              "trigger_delay_ms_p95", "trigger_delay_n", "resume_cancel_latency_ms_p50",
              "resume_cancel_latency_ms_p95", "repeat_prompt_rate", "wrong_prompts_per_min",
              "script_position_error_wrong_prompts_per_min", "subjective_disturbance_mean",
              "subjective_timeliness_mean"]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for layer, policies in (result.get("layers") or {}).items():
            for policy, agg in policies.items():
                row = {"layer": layer, "policy": policy}
                row.update({k: agg.get(k) for k in fields if k not in ("layer", "policy")})
                w.writerow(row)

    # 按参与者 A/E 配对（逐轮）
    paired_path = Path(args.paired_csv) if args.paired_csv else out.with_name(out.stem + "_paired.csv")
    paired_rows = []
    for item in result.get("paired_by_participant") or []:
        for r in item.get("rounds") or []:
            m = r.get("metrics") or {}
            row = {
                "layer": item.get("layer"), "participant_id": item.get("participant_id"),
                "policy_order": item.get("policy_order"), "round_index": r.get("round_index"),
                "script_id": r.get("script_id"), "policy": r.get("policy"),
                "session_id": r.get("session_id"),
            }
            for k in ("tp", "fp", "fn", "precision", "recall", "f1",
                      "true_stall_total", "true_stall_detected", "true_stall_miss_rate",
                      "simulated_stall_total", "simulated_stall_detected", "simulated_stall_miss_rate",
                      "simulated_trigger_delay_ms_p50", "simulated_trigger_delay_ms_p95",
                      "normal_pause_event_total", "normal_pause_events_with_prompt",
                      "normal_pause_false_prompt_rate", "wrong_prompts_per_min",
                      "trigger_delay_ms_p50", "trigger_delay_ms_p95", "trigger_delay_n",
                      "resume_cancel_latency_ms_p50", "resume_cancel_latency_ms_p95",
                      "repeat_prompt_rate", "subjective_disturbance_1_5", "subjective_timeliness_1_5"):
                row[k] = m.get(k)
            paired_rows.append(row)
    paired_fields = list(paired_rows[0].keys()) if paired_rows else [
        "layer", "participant_id", "policy_order", "round_index", "script_id", "policy", "session_id"]
    with open(paired_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=paired_fields)
        w.writeheader()
        for row in paired_rows:
            w.writerow(row)

    # 逐场明细（含事件类型分层指标的扁平化）
    sessions_path = Path(args.sessions_csv) if args.sessions_csv else out.with_name(out.stem + "_sessions.csv")
    session_rows = []
    for s in result.get("session_results") or []:
        m = s.get("metrics") or {}
        row = {"scenario_id": s.get("scenario_id"), "participant_id": s.get("participant_id"),
               "session_id": s.get("session_id"), "policy": s.get("policy"),
               "dataset_type": s.get("dataset_type"), "round_index": s.get("round_index"),
               "policy_order": s.get("policy_order"), "script_id": s.get("script_id")}
        for k in ("tp", "fp", "fn", "precision", "recall", "f1",
                  "true_stall_total", "true_stall_detected", "true_stall_miss_rate",
                  "simulated_stall_total", "simulated_stall_detected", "simulated_stall_miss_rate",
                  "normal_pause_event_total", "normal_pause_events_with_prompt",
                  "normal_pause_false_prompt_rate", "wrong_prompts_per_min",
                  "trigger_delay_ms_p50", "trigger_delay_ms_p95", "trigger_delay_n",
                  "resume_cancel_latency_ms_p50", "resume_cancel_latency_ms_p95",
                  "repeat_prompt_rate", "subjective_disturbance_1_5", "subjective_timeliness_1_5"):
            row[k] = m.get(k)
        session_rows.append(row)
    session_fields = list(session_rows[0].keys()) if session_rows else [
        "scenario_id", "participant_id", "session_id", "policy", "dataset_type"]
    with open(sessions_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=session_fields)
        w.writeheader()
        for row in session_rows:
            w.writerow(row)

    summary = {}
    for layer, policies in (result.get("layers") or {}).items():
        summary[layer] = {p: {k: v for k, v in agg.items() if k != "cases"}
                          for p, agg in policies.items()}
    print(json.dumps({
        "ok": True, "out": str(out), "csv": str(csv_path),
        "paired_csv": str(paired_path), "sessions_csv": str(sessions_path),
        "sanitized": bool(args.sanitize),
        "matched_sessions": len(records), "missing_timeline": missing,
        "validation_failed": [v for v in result.get("validation", []) if not v["ok"]],
        "summary": summary,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
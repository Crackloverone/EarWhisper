# -*- coding: utf-8 -*-
"""演讲者事后自报与人工标注 CLI 工具（与 annotation_r8_1.html 共用 JSON 格式）。

关键约束：
- 真实忘词（true_stall）只能由演讲者自报或第二标注者人工语义确认；
- true_stall 必须填写 allowed_prompt_window_s，不能由“静音超过 X 秒”自动推导；
- 标注流程建议：先只回放原声、隐藏系统提示，让演讲者自报并保存 self_report；
  再由第二标注者结合系统时间线复核并递增 gold_version。

用法：
    python annotate_r8_1.py init --session-id <sid> --scenario-id p01_s01_A --participant-id p01 \
        --policy A --dataset-type human_speech --audio-file defense/<sid>/recording.wav --out ann.json
    python annotate_r8_1.py add-event --file ann.json --kind true_stall --start-s 12.3 --end-s 16.1 \
        --onset-s 13.2 --window 14.7 15.9 --reason "演讲者自报此处忘词" --source speaker_self_report
    python annotate_r8_1.py validate --file ann.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import EVENT_KINDS, utc_now, validate_annotation  # noqa: E402


def _load(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _save(p: str, data: dict) -> None:
    path = Path(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_init(args) -> int:
    draft = {
        "schema_version": "r8.1",
        "dataset_type": args.dataset_type,
        "scenario_id": args.scenario_id,
        "participant_id": args.participant_id,
        "session_id": args.session_id,
        "policy": args.policy,
        "script_id": args.script_id,
        "audio_file": args.audio_file,
        "consent_confirmed": bool(args.consent_confirmed),
        "consent_record_id": args.consent_record_id,
        "language": "zh-CN",
        "duration_s": args.duration_s,
        "round_index": args.round_index,
        "policy_order": args.policy_order,
        "speech_rate_chars_per_s": None,
        "self_reported_style": "",
        "subjective_disturbance_1_5": None,
        "subjective_timeliness_1_5": None,
        "stress_script_position_error": False,
        "events": [],
        "speaker_self_report": {"annotator": None, "reviewed_at": None, "events": []},
        "annotator": args.annotator,
        "reviewed_at": None,
        "gold_version": 1,
        "created_at": utc_now(),
    }
    _save(args.out, draft)
    print(json.dumps({"ok": True, "out": args.out}, ensure_ascii=False))
    return 0


def cmd_add_event(args) -> int:
    data = _load(args.file)
    evs = data.setdefault("events", [])
    eid = args.event_id or f"ev_{len(evs) + 1:03d}"
    explicit_should = bool(args.should_prompt)
    if not data.get("annotator") and args.annotator:
        data["annotator"] = args.annotator
    annotator = args.annotator or data.get("annotator") or ""
    gold_version = data.get("gold_version") if data.get("gold_version") not in (None, "") else 1
    ev = {
        "event_id": eid,
        "event_type": args.kind, "kind": args.kind,
        "participant_id": args.participant_id or data.get("participant_id") or "",
        "session_id": args.session_id or data.get("session_id") or "",
        "start_s": args.start_s, "end_s": args.end_s, "stall_onset_s": args.onset_s,
        "should_prompt": explicit_should,
        "semantic_reason": args.reason,
        "source": args.source,
        "self_report": args.self_report if args.self_report is not None else args.reason,
        "annotator": annotator,
        "gold_version": gold_version,
        "overlap_with_other_speaker": bool(args.overlap_other),
        "notes": args.notes or "",
        "stress_script_position_error": bool(args.stress_position),
    }
    if args.kind in ("true_stall", "simulated_stall"):
        ev["should_prompt"] = True
        if args.window and len(args.window) == 2:
            ev["allowed_prompt_window_s"] = [args.window[0], args.window[1]]
        ev["expected_max_prompts"] = args.expected_max_prompts if args.expected_max_prompts is not None else 1
    else:
        ev["should_prompt"] = False
        ev["expected_max_prompts"] = 0
    evs.append(ev)
    data["events"] = evs
    _save(args.file, data)
    print(json.dumps({"ok": True, "event": ev}, ensure_ascii=False, indent=2))
    return 0


def cmd_set_meta(args) -> int:
    data = _load(args.file)
    if args.consent_confirmed is not None:
        data["consent_confirmed"] = bool(args.consent_confirmed)
    if args.consent_record_id is not None:
        data["consent_record_id"] = args.consent_record_id
    if args.annotator is not None:
        data["annotator"] = args.annotator
    if args.gold_version is not None:
        data["gold_version"] = args.gold_version
        data["reviewed_at"] = utc_now()
    if args.subjective is not None:
        data["subjective_disturbance_1_5"] = args.subjective
    if args.subjective_timeliness is not None:
        data["subjective_timeliness_1_5"] = args.subjective_timeliness
    if args.round_index is not None:
        data["round_index"] = args.round_index
    if args.policy_order is not None:
        data["policy_order"] = args.policy_order
    if args.style is not None:
        data["self_reported_style"] = args.style
    _save(args.file, data)
    print(json.dumps({"ok": True, "file": args.file}, ensure_ascii=False))
    return 0


def cmd_validate(args) -> int:
    data = _load(args.file)
    res = validate_annotation(data)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("--session-id", required=True)
    p.add_argument("--scenario-id", required=True)
    p.add_argument("--participant-id", default="")
    p.add_argument("--policy", required=True, choices=["A", "B", "C", "D", "E"])
    p.add_argument("--dataset-type", required=True, choices=["human_speech", "synthetic_audio", "real_model"])
    p.add_argument("--script-id", default="sample-defense")
    p.add_argument("--audio-file", default="")
    p.add_argument("--consent-confirmed", action="store_true")
    p.add_argument("--consent-record-id", default="")
    p.add_argument("--duration-s", type=float, default=0.0)
    p.add_argument("--round-index", type=int, default=None)
    p.add_argument("--policy-order", default=None)
    p.add_argument("--annotator", default="")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("add-event")
    p.add_argument("--file", required=True)
    p.add_argument("--event-id", default="")
    p.add_argument("--kind", "--event-type", dest="kind", required=True, choices=sorted(EVENT_KINDS))
    p.add_argument("--start-s", type=float, required=True)
    p.add_argument("--end-s", type=float, required=True)
    p.add_argument("--onset-s", type=float, required=True)
    p.add_argument("--should-prompt", action="store_true")
    p.add_argument("--window", nargs=2, type=float, default=None)
    p.add_argument("--expected-max-prompts", type=int, default=None)
    p.add_argument("--reason", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--self-report", default=None)
    p.add_argument("--participant-id", default="")
    p.add_argument("--session-id", default="")
    p.add_argument("--annotator", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--overlap-other", action="store_true")
    p.add_argument("--stress-position", action="store_true")
    p.set_defaults(func=cmd_add_event)

    p = sub.add_parser("set-meta")
    p.add_argument("--file", required=True)
    p.add_argument("--consent-confirmed", type=int, choices=[0, 1], default=None)
    p.add_argument("--consent-record-id", default=None)
    p.add_argument("--annotator", default=None)
    p.add_argument("--gold-version", type=int, default=None)
    p.add_argument("--subjective", type=int, choices=[1, 2, 3, 4, 5], default=None)
    p.add_argument("--subjective-timeliness", type=int, choices=[1, 2, 3, 4, 5], default=None)
    p.add_argument("--round-index", type=int, default=None)
    p.add_argument("--policy-order", default=None)
    p.add_argument("--style", default=None)
    p.set_defaults(func=cmd_set_meta)

    p = sub.add_parser("validate")
    p.add_argument("--file", required=True)
    p.set_defaults(func=cmd_validate)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
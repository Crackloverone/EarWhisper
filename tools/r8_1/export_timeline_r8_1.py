# -*- coding: utf-8 -*-
"""导出单个 defense 会话的统一时间线（音频 offset / ASR / 对齐 / 策略决策 / 播放事件）。

数据源（本机、只读）：
- defense 会话数据库（events/phases/segments/session 元信息），或运行中服务 REST；
- data/defense/<sid>/manifest.json（音频时间轴与完整性清单）；
- data/defense/<sid>/ws_events.jsonl（仅在服务端开启 EARWHISPER_WS_EVENT_LOG=1 时生成）。

用法：
    python export_timeline_r8_1.py --data-dir ..\\data --session-id <sid> --out timeline.json
    python export_timeline_r8_1.py --server http://127.0.0.1:8010 --session-id <sid> --data-dir ..\\data
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import (build_timeline, load_jsonl, parse_json_maybe,  # noqa: E402
                         timeline_to_csv_rows, utc_now, verify_recording_session)


def load_local(data_dir: Path, session_id: str) -> dict:
    db = data_dir / "defense" / "sessions.db"
    if not db.exists():
        raise FileNotFoundError(f"defense 数据库不存在：{db}")
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM defense_sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            raise KeyError(f"数据库中无会话：{session_id}")
        meta = dict(row)
        events = [dict(r) for r in conn.execute(
            "SELECT * FROM session_events WHERE session_id=? ORDER BY event_id", (session_id,)).fetchall()]
        phases = [dict(r) for r in conn.execute(
            "SELECT * FROM phase_history WHERE session_id=? ORDER BY phase_id", (session_id,)).fetchall()]
        segments = [dict(r) for r in conn.execute(
            "SELECT * FROM transcript_segments WHERE session_id=? ORDER BY segment_id", (session_id,)).fetchall()]
    finally:
        conn.close()
    sdir = data_dir / "defense" / session_id
    manifest_p = sdir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    ws_events = load_jsonl(sdir / "ws_events.jsonl")
    return {"meta": meta, "events": events, "phases": phases, "segments": segments,
            "manifest": manifest, "ws_events": ws_events, "session_dir": sdir}


def load_remote(server: str, session_id: str, data_dir: Path | None) -> dict:
    import httpx
    base = server.rstrip("/")
    with httpx.Client(timeout=15) as c:
        detail = c.get(f"{base}/api/defense/sessions/{session_id}")
        detail.raise_for_status()
        d = detail.json()
        events = c.get(f"{base}/api/defense/sessions/{session_id}/events")
        events.raise_for_status()
        evs = events.json().get("events") or []
    sdir = (data_dir / "defense" / session_id) if data_dir else None
    manifest = {}
    ws_events = []
    if sdir and sdir.exists():
        mp = sdir / "manifest.json"
        manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        ws_events = load_jsonl(sdir / "ws_events.jsonl")
    return {"meta": d.get("session") or {}, "events": evs, "phases": d.get("phases") or [],
            "segments": d.get("segments") or [], "manifest": manifest, "ws_events": ws_events,
            "session_dir": sdir}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--session-dir", default="", help="直接指定 defense/<sid> 目录（本地模式）")
    ap.add_argument("--server", default="", help="运行中服务地址（可选，优先 REST；manifest 仍从 data-dir 读）")
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else None
    if args.session_dir:
        sdir = Path(args.session_dir)
        if data_dir is None:
            data_dir = sdir.parent.parent
    else:
        sdir = None

    if args.server:
        bundle = load_remote(args.server, args.session_id, data_dir)
    else:
        if data_dir is None:
            raise SystemExit("离线模式需要 --data-dir 或 --session-dir")
        bundle = load_local(data_dir, args.session_id)
        if sdir is not None:
            bundle["session_dir"] = sdir
            mp = sdir / "manifest.json"
            if not bundle["manifest"] and mp.exists():
                bundle["manifest"] = json.loads(mp.read_text(encoding="utf-8"))
            if not bundle["ws_events"]:
                bundle["ws_events"] = load_jsonl(sdir / "ws_events.jsonl")

    timeline = build_timeline(
        args.session_id,
        bundle["events"],
        ws_events=bundle["ws_events"],
        manifest=bundle["manifest"],
        session_meta=bundle["meta"],
        phases=bundle["phases"],
        segments=bundle["segments"],
    )
    integrity = None
    if bundle.get("session_dir") and Path(bundle["session_dir"]).exists():
        integrity = verify_recording_session(bundle["session_dir"])
        timeline["recording_integrity"] = {
            "ok": integrity["ok"], "issues": integrity["issues"], "checks": integrity["checks"],
        }
        if integrity.get("checks", {}).get("wav_sha256"):
            timeline["manifest"]["wav_sha256"] = integrity["checks"]["wav_sha256"]
    timeline["export_source"] = {
        "mode": "server_rest" if args.server else "local_db",
        "data_dir": str(data_dir) if data_dir else None,
        "session_dir": str(bundle.get("session_dir")) if bundle.get("session_dir") else None,
        "exported_at": utc_now(),
    }

    outp = Path(args.out) if args.out else Path(f"timeline_{args.session_id}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    csvp = Path(args.csv) if args.csv else outp.with_suffix(".csv")
    rows = timeline_to_csv_rows(timeline)
    with open(csvp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "audio_offset_ms", "wall_iso", "source",
                                          "event_type", "payload_json"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({
        "ok": True, "out": str(outp), "csv": str(csvp),
        "events": len(timeline["events"]), "prompts": len(timeline["prompts"]),
        "recording_integrity_ok": (integrity or {}).get("ok"),
        "sync": timeline["sync"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
# -*- coding: utf-8 -*-
"""Defense 数据完整性验收（Round 4.1 任务六）。

校验：会话/分片唯一性、事件关联、DB 与文件系统一致性、
manifest 与 WAV 帧数一致性、分片 sha256 校验、缺失区间统计。
只读校验，不修改任何数据。

用法: python eval_verify_defense.py
输出: benchmarks/results/defense_verify.json
"""
import hashlib
import json
import os
import sqlite3
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("EAR_WHISPER_ROOT", str(HERE.parents[1])))
sys.path.insert(0, str(ROOT))

from backend.config import settings

OUT = HERE.parents[1] / "benchmarks" / "results" / "defense_verify.json"
DEF_DIR = Path(settings.data_dir) / "defense"


def main():
    db = DEF_DIR / "sessions.db"
    report = {"db_exists": db.exists(), "sessions": []}
    if not db.exists():
        report["note"] = "无 Defense 数据库"
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    sessions = conn.execute("SELECT * FROM defense_sessions ORDER BY created_at").fetchall()
    # 会话 ID 唯一性
    ids = [s["session_id"] for s in sessions]
    report["session_id_unique"] = len(ids) == len(set(ids))
    report["total_sessions"] = len(ids)

    for s in sessions:
        sid = s["session_id"]
        sdir = DEF_DIR / sid
        row = {"session_id": sid, "title": s["title"], "status": s["session_status"],
               "recording_status": s["recording_status"], "checks": {}}
        # 事件/阶段/转写段关联
        row["checks"]["events"] = conn.execute(
            "SELECT COUNT(*) c FROM session_events WHERE session_id=?", (sid,)).fetchone()["c"]
        row["checks"]["phases"] = conn.execute(
            "SELECT COUNT(*) c FROM phase_history WHERE session_id=?", (sid,)).fetchone()["c"]
        row["checks"]["segments"] = conn.execute(
            "SELECT COUNT(*) c FROM transcript_segments WHERE session_id=?", (sid,)).fetchone()["c"]
        # 文件系统
        if not sdir.exists():
            row["checks"]["filesystem"] = "missing"
            report["sessions"].append(row)
            continue
        manifest_p = sdir / "manifest.json"
        if manifest_p.exists():
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            units_ok = 0
            units_bad = 0
            total = 0
            for u in m.get("units", []):
                p = sdir / u["path"]
                if p.exists():
                    sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                    if sha == u["sha256"]:
                        units_ok += 1
                    else:
                        units_bad += 1
                else:
                    units_bad += 1
            wav = sdir / "recording.wav"
            wav_frames = None
            if wav.exists():
                with wave.open(str(wav), "rb") as wf:
                    wav_frames = wf.getnframes()
            row["checks"].update({
                "filesystem": "ok",
                "units_ok": units_ok,
                "units_bad": units_bad,
                "manifest_total_samples": m.get("total_samples"),
                "wav_frames": wav_frames,
                "wav_matches_manifest": wav_frames == m.get("total_samples"),
                "gaps": m.get("gaps", []),
                "duplicates": m.get("duplicates", 0),
                "markers": m.get("markers", []),
            })
        else:
            row["checks"]["filesystem"] = "no_manifest"
        report["sessions"].append(row)
    conn.close()

    # 汇总
    report["summary"] = {
        "sessions_with_fs": sum(1 for s in report["sessions"] if s["checks"].get("filesystem") == "ok"),
        "units_corrupt": sum(s["checks"].get("units_bad", 0) for s in report["sessions"]),
        "wav_mismatch": sum(1 for s in report["sessions"]
                            if s["checks"].get("wav_matches_manifest") is False),
        "sessions_with_gaps": sum(1 for s in report["sessions"] if s["checks"].get("gaps")),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2)[:1500])
    print(f"结果: {OUT}")


if __name__ == "__main__":
    main()

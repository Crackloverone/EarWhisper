# -*- coding: utf-8 -*-
"""原始音频保存与完整性验证（只读）。

校验 manifest 状态、分片 sha256 与样本连续性、WAV 参数/帧数、缺口/丢弃/重复/写错误。
不修改任何录音文件。默认仅校验指定会话；`--all` 仅校验指定 data-dir 下全部 defense 会话。

用法：
    python verify_recording_r8_1.py --data-dir ..\\data --session-id <sid> --out verify.json
    python verify_recording_r8_1.py --session-dir ..\\data\\defense\\<sid>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import utc_now, verify_recording_session  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--session-id", default="")
    ap.add_argument("--session-dir", default="")
    ap.add_argument("--all", action="store_true", help="校验 data-dir/defense 下全部会话（跳过 sessions.db）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    targets: list[Path] = []
    if args.session_dir:
        targets.append(Path(args.session_dir))
    elif args.data_dir:
        dd = Path(args.data_dir) / "defense"
        if args.session_id:
            targets.append(dd / args.session_id)
        elif args.all:
            targets = sorted([p for p in dd.iterdir() if p.is_dir()]) if dd.exists() else []
        else:
            raise SystemExit("需要 --session-id 或 --all")
    else:
        raise SystemExit("需要 --data-dir 或 --session-dir")
    if not targets:
        raise SystemExit("没有找到可校验的会话目录")

    reports = [verify_recording_session(p) for p in targets]
    result = {
        "tool_version": "r8.1",
        "generated_at": utc_now(),
        "all_ok": all(r["ok"] for r in reports),
        "sessions_checked": len(reports),
        "reports": reports,
    }
    out = Path(args.out) if args.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "all_ok": result["all_ok"], "sessions_checked": len(reports),
        "issues": {r["session_dir"]: r["issues"] for r in reports if r["issues"]},
        "out": str(out) if out else None,
    }, ensure_ascii=False, indent=2))
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
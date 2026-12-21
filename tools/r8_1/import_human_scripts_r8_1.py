# -*- coding: utf-8 -*-
"""把正式实验对照稿件导入 A/E 实验服务（POST /api/scripts），并写出 script_id 清单。

用法：
    python import_human_scripts_r8_1.py --server http://127.0.0.1:8010 \
        --scripts-dir <r8_1_human_eval/protocol/scripts> --manifest-out <.../logs/flow_check/scripts_imported.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import httpx

TITLES = {
    "S1": "校园节能与低碳生活",
    "S2": "社区阅读空间建设",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--scripts-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    ap.add_argument("--scene", default="R8.1真人实验稿件")
    args = ap.parse_args()
    server = args.server.rstrip("/")
    scripts_dir = Path(args.scripts_dir).resolve()
    out = {"server": server, "scene": args.scene, "scripts": {}}
    with httpx.Client(timeout=60) as client:
        for key in ("S1", "S2"):
            candidates = sorted(scripts_dir.glob(f"{key}.*"))
            files = [p for p in candidates if p.suffix.lower() in (".md", ".txt")]
            if not files:
                raise SystemExit(f"缺少稿件文件：{scripts_dir / (key + '.md')}")
            p = files[0]
            text = p.read_text(encoding="utf-8").strip()
            title = TITLES.get(key, key)
            r = client.post(f"{server}/api/scripts", json={"text": text, "title": title, "scene": args.scene})
            r.raise_for_status()
            script = r.json()["script"]
            sid = script.get("id")
            check = client.get(f"{server}/api/scripts/{sid}")
            check.raise_for_status()
            got = check.json().get("script", check.json())
            entry = {
                "key": key, "title": title, "script_id": sid,
                "file": str(p), "file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "raw_chars": len(text), "total_chars": script.get("total_chars"),
                "norm_chars": len(script.get("norm") or ""), "cue_count": len(script.get("cues") or []),
                "first_cue": (script.get("cues") or [{}])[0].get("text"),
                "last_cue": (script.get("cues") or [{}])[-1].get("text"),
                "verified_by_get_script": bool(got.get("id") == sid and len(got.get("cues") or []) == len(script.get("cues") or [])),
            }
            out["scripts"][key] = entry
    out["all_ok"] = all(v["verified_by_get_script"] and v["cue_count"] >= 15 for v in out["scripts"].values())
    dst = Path(args.manifest_out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": out["all_ok"], "scripts": out["scripts"], "out": str(dst)}, ensure_ascii=False, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
# -*- coding: utf-8 -*-
"""匿名化导出（本地生成，不上传）。

- 移除直接标识符：姓名(可传 --names)、手机号、邮箱、身份证号、长数字、本地绝对路径；
- 匿名化 participant_id / annotator / 非规范 session_id；
- 默认剥离转写原文、提示文本与自由文本备注，仅保留时间戳、标签与策略事件；
- 默认不打包原始音频（仅在明确传入 --include-audio 且提供 --audio-path 时随包，仍属敏感语音）；
- 输出 zip 与 sha256 清单；同意书原件不进入匿名包，仅保留 consent_confirmed 与哈希。

用法：
    python export_anonymized_r8_1.py --annotation ann.json --timeline timeline.json \
        --out-dir export --names "张三" --include-audio --audio-path data/defense/<sid>/recording.wav
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import anonymize_record, sha256_file, utc_now  # noqa: E402


def _load(p: str) -> dict | None:
    if not p:
        return None
    path = Path(p)
    if not path.exists():
        raise SystemExit(f"文件不存在：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", required=True)
    ap.add_argument("--timeline", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--names", nargs="*", default=[], help="需要脱敏的姓名/昵称等直接标识")
    ap.add_argument("--include-audio", action="store_true", help="显式要求时才打包原始音频（仍含个人语音）")
    ap.add_argument("--audio-path", default="", help="原始音频路径（仅 --include-audio 时使用）")
    ap.add_argument("--strip-transcript", action="store_true", default=True)
    ap.add_argument("--keep-transcript", action="store_true", help="取消剥离转写/备注（不推荐）")
    ap.add_argument("--zip", action="store_true", default=True)
    args = ap.parse_args()

    ann = _load(args.annotation)
    tl = _load(args.timeline)
    anon = anonymize_record(ann, tl, extra_names=args.names,
                            strip_transcript=not args.keep_transcript)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = anon.get("scenario_id") or "anonymous"
    json_path = out_dir / f"anon_{stem}.json"
    json_path.write_text(json.dumps(anon, ensure_ascii=False, indent=2), encoding="utf-8")

    files = [{"path": json_path.name, "sha256": sha256_file(json_path), "bytes": json_path.stat().st_size,
              "kind": "anonymized_metadata"}]
    if args.include_audio:
        if not args.audio_path:
            raise SystemExit("--include-audio 需要同时提供 --audio-path")
        audio = Path(args.audio_path)
        if not audio.exists():
            raise SystemExit(f"音频文件不存在：{audio}")
        files.append({
            "path": "audio/recording.wav", "source_sha256": sha256_file(audio),
            "bytes": audio.stat().st_size, "kind": "sensitive_voice_audio",
            "note": "包含参与者原始语音，仅限本地授权范围保存，不得上传或公开",
            "_source": str(audio),
        })

    manifest = {
        "tool_version": "r8.1",
        "generated_at": utc_now(),
        "dataset_type": anon.get("dataset_type"),
        "policy": anon.get("policy"),
        "anonymization": anon.get("anonymization"),
        "contains_raw_audio": bool(args.include_audio),
        "files": [{k: v for k, v in f.items() if not k.startswith("_")} for f in files],
        "notice": "匿名化包仅保存于本地授权目录；未上传任何云端服务。",
    }
    manifest_path = out_dir / f"anon_{stem}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_path = out_dir / f"anon_{stem}.zip"
    if args.zip:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                src = Path(f["_source"]) if "_source" in f else out_dir / f["path"]
                zf.write(src, arcname=f["path"])
            zf.write(manifest_path, arcname="manifest.json")
        zip_sha = sha256_file(zip_path)
    else:
        zip_sha = None
    print(json.dumps({
        "ok": True, "json": str(json_path), "manifest": str(manifest_path),
        "zip": str(zip_path) if args.zip else None, "zip_sha256": zip_sha,
        "contains_raw_audio": bool(args.include_audio),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
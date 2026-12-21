# -*- coding: utf-8 -*-
"""实验前设备与配置检查（本地服务 /api/health、/api/stall/status、TTS 合成、写权限）。

检查项：
- 真实 ASR/VAD/TTS 是否加载成功（不使用 DummyEngine）；
- 当前进程实际生效的卡壳策略是否与实验组一致（A/E），Barge-in 是否仍为 r53_b_vad_confirm；
- 真实本地 TTS 能否合成可播放 WAV；
- 数据目录是否可写；
- 列出未启用的可选模型（不阻断，但必须显式记录降级）；
- 浏览器端麦克风电平自检需在页面「设置 → 麦克风自检」人工确认（本脚本记录为待人工项）。

用法：
    python preflight_r8_1.py --server http://127.0.0.1:8010 --expect-policy A \
        --data-dir ..\\data --out device_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import utc_now, verify_recording_session  # noqa: E402


def _wav_check(data: bytes) -> dict:
    return {
        "bytes": len(data),
        "is_riff_wave": len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--expect-policy", default="", choices=["", "A", "B", "C", "D", "E"])
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--session-id", default="", help="可选：顺带校验该会话录音完整性")
    ap.add_argument("--skip-tts", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = args.server.rstrip("/")

    issues: list[str] = []
    warnings: list[str] = []
    report: dict = {"tool_version": "r8.1", "checked_at": utc_now(), "server": base,
                    "expected_policy": args.expect_policy or None, "issues": issues,
                    "warnings": warnings}
    try:
        with httpx.Client(timeout=30) as c:
            h = c.get(f"{base}/api/health")
            h.raise_for_status()
            health = h.json()
            st = c.get(f"{base}/api/stall/status")
            st.raise_for_status()
            stall = st.json()
            tts_check = None
            if not args.skip_tts:
                r = c.get(f"{base}/api/tts/preview")
                r.raise_for_status()
                preview = r.json()
                tts_check = {"ok": bool(preview.get("ok")), "audio_url": preview.get("audio_url")}
                if preview.get("ok") and preview.get("audio_url"):
                    a = c.get(f"{base}{preview['audio_url']}")
                    a.raise_for_status()
                    tts_check.update(_wav_check(a.content))
                    if not tts_check["is_riff_wave"]:
                        issues.append("TTS 预览返回的不是有效 WAV")
                        tts_check["ok"] = False
                else:
                    issues.append("本地 TTS 预览合成失败")
    except Exception as exc:
        report["issues"].append(f"服务检查失败：{exc}")
        if args.out:
            Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    models = health.get("models") or {}
    asr = models.get("asr") or {}
    vad_info = models.get("vad") or {}
    tts = models.get("tts") or {}
    caps = (models.get("capabilities") or {})
    active_policy = (health.get("stall_policy") or {}).get("name") or stall.get("name")
    barge = (health.get("barge_policy") or {}).get("name")
    report["health_snapshot"] = {
        "version": health.get("version"),
        "asr": asr,
        "vad": vad_info,
        "tts": {"available": tts.get("available"), "engine": tts.get("engine"),
                "voices": tts.get("voices"), "error": tts.get("error")},
        "llm": {"available": (models.get("llm") or {}).get("available")},
        "semantic": {k: (models.get("semantic") or {}).get(k) for k in ("available", "model", "error")},
        "speaker": {k: (models.get("speaker") or {}).get(k) for k in ("available", "model", "error")},
        "capabilities": {k: {"active": v.get("active"), "reason": v.get("reason")}
                         for k, v in caps.items() if isinstance(v, dict)},
        "stall_policy": health.get("stall_policy"),
        "barge_policy": health.get("barge_policy"),
        "defaults": health.get("defaults"),
    }
    report["stall_status"] = stall
    report["tts_preview_check"] = tts_check

    if not asr.get("asr_ready"):
        issues.append("流式 ASR 未就绪")
    if not (asr.get("vad_ready") or vad_info.get("ready")):
        issues.append("VAD 未就绪")
    if not tts.get("available"):
        issues.append("本地神经 TTS 未就绪")
    if "dummy" in json.dumps(asr, ensure_ascii=False).lower():
        issues.append("检测到 Dummy/测试替身引擎标识，禁止用于真实链路实验")
    if args.expect_policy and active_policy != args.expect_policy:
        issues.append(f"生效卡壳策略 {active_policy} 与实验组 {args.expect_policy} 不一致")
    if args.expect_policy == "A" and stall.get("default_unchanged") is not True:
        issues.append("默认策略 A 状态异常（default_unchanged 不是 true）")
    if args.expect_policy and args.expect_policy != "A" and stall.get("source") != "env":
        warnings.append(f"策略 {active_policy} 非环境变量显式启用（source={stall.get('source')}）")
    if barge != "r53_b_vad_confirm":
        issues.append(f"Barge-in 策略偏离默认 r53_b_vad_confirm：{barge}")
    if not asr.get("final_ready"):
        warnings.append("第二遍离线 Paraformer 当前未启用（模型缺失或关闭；本机不下载新模型）")
    if not (models.get("speaker") or {}).get("available"):
        warnings.append("声纹门控模型未启用（不影响基础 ASR/VAD/对齐/录音链路，需在报告中注明）")
    if not (models.get("semantic") or {}).get("available"):
        warnings.append("语义兜底未启用（不影响基础链路，需在报告中注明）")

    # 数据目录写权限
    if args.data_dir:
        dd = Path(args.data_dir)
        try:
            dd.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".r81_write_probe_", dir=str(dd))
            os.close(fd)
            Path(tmp).unlink(missing_ok=True)
            report["data_dir_writable"] = {"path": str(dd), "ok": True}
        except Exception as exc:
            report["data_dir_writable"] = {"path": str(dd), "ok": False, "error": str(exc)}
            issues.append(f"数据目录不可写：{exc}")

    # 可选：既有会话录音完整性
    if args.session_id and args.data_dir:
        rec = verify_recording_session(Path(args.data_dir) / "defense" / args.session_id)
        report["recording_check"] = {"session_id": args.session_id, "ok": rec["ok"],
                                     "issues": rec["issues"], "checks": rec["checks"]}
        if not rec["ok"]:
            issues.append(f"录音完整性校验失败：{rec['issues']}")

    report["microphone_check_required_manual"] = True
    report["microphone_check_note"] = "浏览器麦克风权限与输入电平请在页面「设置 → 麦克风自检」确认（2 秒本地测试，不上传、不保存）。"
    report["ok"] = not issues
    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": report["ok"], "active_policy": active_policy, "barge_policy": barge,
        "issues": issues, "warnings": warnings, "tts_preview_check": tts_check,
        "out": args.out or None,
    }, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
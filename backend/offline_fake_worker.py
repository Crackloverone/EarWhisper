#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""仅用于自动化测试的显式替身 worker：必须设置 EARWHISPER_OFFLINE_TEST_FAKE=1 才允许运行。

输出固定标记 engine.fake_adapter=true；真实运行路径永远不使用本文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import wave
from pathlib import Path

TEXTS = [
    "各位老师好，我的毕业设计题目是复杂噪声环境下的语音增强方法研究。",
    "下面介绍实验设置，数据集划分为训练集、验证集和测试集。",
    "实验结果表明，改进模型在低信噪比条件下具有更好的清晰度与可懂度。",
    "谢谢各位老师，请批评指正。",
]


def write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    Path(tmp).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def checkpoint(control: str, progress: str, stage: str, p: float, delay: float) -> bool:
    """返回 False 表示被取消。"""
    end = time.time() + delay
    while time.time() < end:
        try:
            ctl = json.loads(Path(control).read_text(encoding="utf-8"))
        except Exception:
            ctl = {}
        if ctl.get("cancel"):
            return False
        if ctl.get("pause"):
            time.sleep(0.15)
            end = time.time() + 0.15
            continue
        time.sleep(min(0.12, max(0.02, end - time.time())))
    try:
        ctl = json.loads(Path(control).read_text(encoding="utf-8"))
    except Exception:
        ctl = {}
    if ctl.get("cancel"):
        return False
    while ctl.get("pause"):
        time.sleep(0.15)
        try:
            ctl = json.loads(Path(control).read_text(encoding="utf-8"))
        except Exception:
            ctl = {}
        if ctl.get("cancel"):
            return False
    write_json(progress, {"stage": stage, "progress": p, "message": "fake", "updated_at": time.time()})
    return True


def main() -> int:
    if os.getenv("EARWHISPER_OFFLINE_TEST_FAKE", "") != "1":
        print("refusing: test fake adapter requires EARWHISPER_OFFLINE_TEST_FAKE=1", file=sys.stderr)
        return 9
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--control", default="")
    ap.add_argument("--progress", default="")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    delay = float(cfg.get("fake_delay_s", 0.0))
    fail = str(cfg.get("fake_fail") or "")
    with wave.open(args.wav, "rb") as wf:
        n = wf.getnframes()
        sr = wf.getframerate()
    dur_ms = int(round(n * 1000.0 / sr))
    if not checkpoint(args.control, args.progress, "loading", 0.05, delay):
        return 5
    if fail == "crash":
        print("fake worker crash requested", file=sys.stderr)
        return 2
    if fail == "exception":
        write_json(args.output, {"status": "error", "error_code": "worker_exception",
                                 "error_message": "fake exception requested"})
        return 1
    # 生成覆盖音频的若干分段（每段约 6 秒，交替两个说话人簇）
    segs = []
    cursor = 0
    idx = 0
    speech_ms = max(300, int(dur_ms * 0.8))
    per = max(600, min(6000, speech_ms // 2 or 600))
    while cursor < speech_ms:
        end = min(speech_ms, cursor + per)
        if end - cursor < 150:
            break
        text = TEXTS[idx % len(TEXTS)]
        segs.append({
            "index": idx, "vad_index": idx,
            "wav_start_ms": cursor, "wav_end_ms": end,
            "wav_start_sample": int(cursor * sr / 1000), "wav_end_sample": int(end * sr / 1000),
            "time_source": "fake_adapter",
            "asr_text": text, "raw_text": text, "text": text,
            "token_timestamp_count": len(text),
            "quality_flags": [],
            "speaker_cluster": f"spk_{idx % 2}", "speaker_score": 0.91,
        })
        cursor = end
        idx += 1
        if not checkpoint(args.control, args.progress, "asr", min(0.85, 0.15 + 0.6 * idx / max(1, len(TEXTS))), delay):
            return 5
    if not segs:
        segs.append({
            "index": 0, "vad_index": 0, "wav_start_ms": 0, "wav_end_ms": dur_ms,
            "wav_start_sample": 0, "wav_end_sample": n, "time_source": "fake_adapter",
            "asr_text": TEXTS[0], "raw_text": TEXTS[0], "text": TEXTS[0], "token_timestamp_count": 0,
            "quality_flags": ["short_segment"], "speaker_cluster": "spk_0", "speaker_score": 0.9,
        })
    if not checkpoint(args.control, args.progress, "speaker", 0.92, delay):
        return 5
    spans = []
    for cid in ("spk_0", "spk_1"):
        members = [i for i, s in enumerate(segs) if s["speaker_cluster"] == cid]
        if not members:
            continue
        dur = sum(segs[i]["wav_end_ms"] - segs[i]["wav_start_ms"] for i in members)
        spans.append({"cluster_id": cid, "members": members, "centroid": [0.0] * 4, "duration_ms": dur})
    write_json(args.output, {
        "schema_version": 1, "status": "ok",
        "engine": {"python": sys.version.split()[0], "funasr": "fake", "torch": "fake",
                   "device": "cpu", "num_threads": 1, "fake_adapter": True},
        "models": {"paraformer": "FAKE", "vad": "FAKE", "punc": "FAKE", "campplus": "FAKE"},
        "model_revision": cfg.get("model_revision", ""),
        "audio": {"sample_rate": sr, "samples": n, "duration_ms": dur_ms},
        "vad": {"engine": "fake-vad", "segment_count": len(segs), "segments_ms": []},
        "punctuation": {"engine": "fake", "enabled": False, "applied_segments": 0, "error": ""},
        "speaker": {"engine": "fake-cam++", "model_file": "FAKE", "status": "completed", "threshold": 0.7,
                    "max_speakers": 8, "clusters": spans, "error": "", "embedding_count": len(segs)},
        "segments": segs,
        "timings": {"load_s": 0.0, "vad_s": 0.0, "asr_s": 0.0, "punc_s": 0.0, "speaker_s": 0.0,
                    "total_s": 0.0, "rtf": 0.0, "rtf_excluding_load": 0.0},
        "peak_memory_mb": 0,
        "notes": "TEST FAKE ADAPTER - 仅测试用替身，不是真实模型推理结果",
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
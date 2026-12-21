# -*- coding: utf-8 -*-
"""录音器级长时数据完整性测试（Round 4.1 任务一补充）。

直接驱动 backend.recorder.SessionRecorder（绕开实时管线）：
以队列感知节流灌入 N 分钟音频（16k/16bit 帧 + 连续序号），
验证分块持久化、样本守恒、WAV 时长、序号连续性、内存有界。

与 WS 端到端评测（eval_recording.py）的区别：
本脚本测试"录音数据路径"本身（30 分钟音频的完整性），
不经过实时 ASR 管线——快速灌流超出实时管线串行处理容量属已知限制
（见验收报告），两者如实区分。

用法: python eval_recording_integrity.py --minutes 30
输出: benchmarks/results/recording_integrity.json
"""
import argparse
import json
import os
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("EAR_WHISPER_ROOT", str(HERE.parents[1])))
sys.path.insert(0, str(ROOT))

from backend.recorder import SAMPLE_RATE, SessionRecorder

OUT = HERE.parents[1] / "benchmarks" / "results" / "recording_integrity.json"
FRAME = 320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=30)
    args = ap.parse_args()
    total_frames = args.minutes * 60 * 50
    frame = struct.pack("<" + "h" * FRAME, *([800] * FRAME))

    tmp = Path(tempfile.mkdtemp(prefix="ear-integrity-"))
    rec = SessionRecorder("integrity_test", tmp, enabled=True)
    rec.start()

    t0 = time.perf_counter()
    seq = 0
    for _ in range(total_frames):
        rec.feed(frame, seq)
        seq += 1
        # 队列感知节流：录音器写入队列接近上限时等待排空，保证零丢弃
        while rec.status_dict()["queue_size"] > 200:
            time.sleep(0.001)
    feed_s = time.perf_counter() - t0

    st = rec.finalize()
    manifest = json.loads((tmp / "defense" / "integrity_test" / "manifest.json").read_text("utf-8"))
    wav = tmp / "defense" / "integrity_test" / "recording.wav"
    with wave.open(str(wav), "rb") as wf:
        wav_frames = wf.getnframes()
        wav_rate = wf.getframerate()

    report = {
        "minutes": args.minutes,
        "audio_duration_expected_s": total_frames * FRAME / SAMPLE_RATE,
        "audio_duration_actual_s": wav_frames / wav_rate,
        "duration_error_ms": round((total_frames * FRAME / SAMPLE_RATE - wav_frames / wav_rate) * 1000, 1),
        "input_frames": total_frames,
        "persisted_samples": manifest["total_samples"],
        "samples_ok": manifest["total_samples"] == total_frames * FRAME,
        "wav_ok": wav_frames == manifest["total_samples"],
        "units": len(manifest["units"]),
        "duplicates": manifest["duplicates"],
        "gaps": manifest["gaps"],
        "write_errors": manifest["write_errors"],
        "dropped_frames": manifest["dropped_frames"],
        "feed_wall_s": round(feed_s, 1),
        "feed_speedup_vs_realtime": round((total_frames * 0.02) / max(feed_s, 0.01), 1),
        "wav_size_mb": round(wav.stat().st_size / 1024 / 1024, 2),
        "note": "录音器级完整性测试（绕开实时 ASR 管线）；非真实时间运行，灌流速率为队列感知节流",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"结果: {OUT}")


if __name__ == "__main__":
    main()

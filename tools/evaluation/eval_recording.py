# -*- coding: utf-8 -*-
"""全程录音评测（Round 4 Phase 6/15）：合成音频灌流，验证分块持久化与完整性。

模式：
- --fast：不按真实时间节奏灌流（数据路径压力测试，如 30 分钟音频快速灌入）；
- 默认：按 20ms 帧真实节奏（真实时间行为测试，如 10 分钟实测）。
验证：样本数守恒、分片清单、缺口/重复、WAV 帧数、阶段/暂停期间录音不中断、
音频时间轴偏移与事件关联。

用法:
    python eval_recording.py --seconds 600          # 10 分钟真实节奏
    python eval_recording.py --seconds 1800 --fast  # 30 分钟快速灌流
输出: benchmarks/results/recording_eval.json
"""
import argparse
import asyncio
import json
import struct
import time
import wave
from pathlib import Path

import httpx
import websockets

HERE = Path(__file__).resolve().parent
ROOT = Path(__import__("os").environ.get("EAR_WHISPER_ROOT", str(HERE.parents[1])))
OUT = HERE.parents[1] / "benchmarks" / "results" / "recording_eval.json"
FRAME = 320          # 20ms @16k
SCRIPT = "sample-defense"


async def _sleep_until(deadline: float) -> None:
    """睡到 perf_counter() 的绝对截止时刻。

    Windows 上 asyncio.sleep 的定时器粒度约 15.6ms，单独 sleep(0.02) 实际约 31ms
    （0.64× 实时，Round 4 统计口径审计发现）。此处先让出事件循环（排水/心跳），
    最后 ~12ms 用忙等补齐，使 20ms 帧节拍误差稳定在 ±2ms 量级。
    """
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > 0.014:
            await asyncio.sleep(remaining - 0.012)
        else:
            while time.perf_counter() < deadline:
                pass
            return


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--fast", action="store_true", help="不按真实时间节奏灌流")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="", help="输出 JSON（默认按 时长_模式 命名，避免互相覆盖）")
    args = ap.parse_args()
    server = args.server.rstrip("/")
    ws_url = server.replace("http://", "ws://").replace("https://", "wss://") + f"/ws/session?script_id={SCRIPT}"
    mode = "fast" if args.fast else "realtime"
    out_path = Path(args.out) if args.out else (
        OUT.parent / f"recording_eval_{args.seconds}s_{mode}.json")

    total_frames = int(args.seconds * 50)
    frame = struct.pack("<" + "h" * FRAME, *([800] * FRAME))
    report = {"mode": "fast" if args.fast else "realtime", "seconds": args.seconds,
              "frames_sent": 0, "started_wall": time.time()}

    async with httpx.AsyncClient() as client:
        h = (await client.get(f"{server}/api/health", timeout=10)).json()
        report["asr_ready"] = h["models"]["asr"]["asr_ready"]

    recv_types = []
    async with websockets.connect(ws_url, max_size=2 ** 24) as ws:
        await ws.recv()                                     # 初始 session_state
        await ws.send(json.dumps({"type": "config", "config": {"threshold": 2.0, "llm_mode": "script"}}))
        await ws.send(json.dumps({"type": "start"}))
        await ws.send(json.dumps({"type": "defense_session", "action": "start",
                                  "recording_enabled": True, "consent_ok": True,
                                  "title": f"录音评测-{args.seconds}s"}))
        ds = None
        while ds is None:
            msg = json.loads(await asyncio.wait_for(ws.recv(), 5))
            recv_types.append(msg.get("type"))
            if msg.get("type") == "defense_state":
                ds = msg
        sid = ds["session_id"]

        # 排水监听：持续消费服务端事件（tick 等），避免出站队列堆积导致心跳超时
        end_holder = {}

        async def _drain():
            while True:
                try:
                    msg = await asyncio.wait_for(ws.recv(), 1.0)
                    if isinstance(msg, bytes):
                        continue
                    data = json.loads(msg)
                    recv_types.append(data.get("type"))
                    if data.get("type") == "defense_state" and data.get("ended"):
                        end_holder["msg"] = data
                        return
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    return
        drain_task = asyncio.create_task(_drain())

        frame_target_s = 0.020
        t0 = time.perf_counter()
        next_deadline = t0 + frame_target_s
        seq = 0

        def framed(s):
            nonlocal seq
            out = struct.pack(">I", seq) + s
            seq += 1
            return out

        for i in range(total_frames):
            await ws.send(framed(frame))
            report["frames_sent"] = i + 1
            if args.fast:
                # 快速模式也做温和节流（约 50× 实时速度）：避免洪泛压垮实时管线，
                # 同时保证录音队列不溢出（数据完整性测试要求零缺口）
                await asyncio.sleep(0.0005)
            else:
                # 绝对截止时刻节拍（不累积 ws.send 耗时），先睡后忙等补齐
                await _sleep_until(next_deadline)
                next_deadline += frame_target_s
        report["feed_wall_s"] = round(time.perf_counter() - t0, 1)
        audio_fed_s = total_frames * frame_target_s
        actual_rate = report["feed_wall_s"] / audio_fed_s if audio_fed_s else None
        report["pacing"] = {
            "target_frame_interval_ms": frame_target_s * 1000,
            "audio_fed_s": round(audio_fed_s, 1),
            "achieved_wall_s_per_audio_s": round(actual_rate, 3) if actual_rate else None,
            "achieved_speed_vs_realtime": round(1 / actual_rate, 3) if actual_rate else None,
            # 口径：真实节奏 = 实际墙钟 / 音频时长 在 1±0.05 内
            "realtime_valid": (abs(actual_rate - 1.0) <= 0.05) if (actual_rate and not args.fast) else False,
        }

        # 阶段切换与暂停期间继续灌流（录音不得中断）
        await ws.send(json.dumps({"type": "phase", "phase": "qa"}))
        await ws.send(json.dumps({"type": "pause"}))
        for _ in range(50):
            await ws.send(framed(frame))
            report["frames_sent"] += 1
        await ws.send(json.dumps({"type": "resume"}))
        await ws.send(json.dumps({"type": "phase", "phase": "presentation"}))
        await ws.send(json.dumps({"type": "defense_session", "action": "end"}))

        end = None
        for _ in range(100):                       # 最多等 10s
            if "msg" in end_holder:
                end = end_holder["msg"]
                break
            await asyncio.sleep(0.1)
    if end is None:
        raise RuntimeError("等待 defense_state(ended) 超时")

    report["recording_status"] = end["recording_status"]
    report["duration_ms"] = end["duration_ms"]
    report["recv_event_types"] = list(dict.fromkeys(recv_types))

    # 完整性校验
    audio_dir = ROOT / "data" / "defense" / sid
    manifest = json.loads((audio_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_samples = report["frames_sent"] * FRAME
    report["manifest"] = {
        "status": manifest["status"],
        "total_samples": manifest["total_samples"],
        "expected_samples": expected_samples,
        "samples_ok": manifest["total_samples"] == expected_samples,
        "gaps": len(manifest["gaps"]),
        "units": len(manifest["units"]),
        "write_errors": manifest["write_errors"],
        "dropped_frames": manifest["dropped_frames"],
        "markers": manifest.get("markers", []),
    }
    wav = audio_dir / "recording.wav"
    if wav.exists():
        with wave.open(str(wav), "rb") as wf:
            report["wav_frames"] = wf.getnframes()
            report["wav_ok"] = wf.getnframes() == manifest["total_samples"]
        report["wav_size_mb"] = round(wav.stat().st_size / 1024 / 1024, 2)
    report["ended_wall"] = time.time()
    report["elapsed_wall_s"] = round(report["ended_wall"] - report["started_wall"], 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"结果: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())

# -*- coding: utf-8 -*-
"""Barge-in 打断延迟评测（Round 4.1 任务四）。

性质：合成音频 + 真实服务端管线（VAD→ASR→播放状态→打断决策）。
客户端模拟浏览器行为：收到 whisper 后上报 play_started，随后按真实节奏
回放"用户语音"，测量从用户语音起始到 whisper_cancel(barge) 事件的服务端延迟
（软件停止口径：barge_ms 为首次 VAD 活动→取消事件；扬声器物理停止不在本评测范围）。

场景：每轮 = 讲句 0 → 卡壳触发耳语 → play_started → 等待 Δt → 回放句 1 音频
（与耳语文本不同的真实内容）→ 期望收到 barge 取消。
Δt 取 [100, 300, 600, 1000] ms 各 N 轮，统计打断成功率与延迟分布。

用法: python eval_barge_in.py --rounds 8
输出: benchmarks/results/barge_in_eval.json
"""
import argparse
import asyncio
import io
import json
import struct
import time
import wave
from math import gcd
from pathlib import Path

import httpx
import numpy as np
import websockets

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "benchmarks" / "results" / "barge_in_eval.json"
SERVER = "http://127.0.0.1:8000"
SCRIPT = "sample-defense"


def wav_bytes_to_16k(data):
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if sr != 16000:
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return (np.clip(x, -1, 1) * 32767).astype("<i2")


async def play_with_seq(ws, pcm, pace=0.02, start_delay=0.0):
    """带帧序号回放；返回首帧发送前的 wall 时间。"""
    if start_delay:
        await asyncio.sleep(start_delay)
    t0 = time.perf_counter()
    seq = 0
    n = 320
    for off in range(0, len(pcm), n):
        chunk = pcm[off:off + n].tobytes()
        await ws.send(seq.to_bytes(4, "big") + chunk)
        seq += 1
        await asyncio.sleep(pace)
    return t0, seq


async def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()
    deltas = [100, 300, 600, 1000]
    report = {"rounds_per_delta": args.rounds, "deltas": {}}

    async with httpx.AsyncClient() as client:
        cue0 = wav_bytes_to_16k((await client.get(f"{SERVER}/api/tts/cue/{SCRIPT}/0", timeout=60)).content)
        # 耳语内容 = 句 1 文本；用户开口内容必须不同 → 用句 2 音频（真实用户语音证据）
        cue2 = wav_bytes_to_16k((await client.get(f"{SERVER}/api/tts/cue/{SCRIPT}/2", timeout=60)).content)

    ws_url = SERVER.replace("http://", "ws://") + f"/ws/session?script_id={SCRIPT}"
    for delta in deltas:
        results = []
        for rnd in range(args.rounds):
            events = []
            async with websockets.connect(ws_url, max_size=2 ** 24) as ws:
                await ws.recv()
                await ws.send(json.dumps({"type": "config", "config": {
                    "threshold": 2.0, "llm_mode": "script", "voice": "xiaoya",
                    "whisper_enabled": True, "repeat_limit": 2}}))
                await ws.send(json.dumps({"type": "start"}))

                async def listener():
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), 0.5)
                            if isinstance(raw, bytes):
                                continue
                            msg = json.loads(raw)
                            events.append(msg)
                            if msg.get("type") == "whisper":
                                await ws.send(json.dumps(
                                    {"type": "play_started", "whisper_id": msg["id"]}))
                        except asyncio.TimeoutError:
                            continue
                        except Exception:
                            return
                listen = asyncio.create_task(listener())

                # 回放句 0（触发对齐进度）
                t0, _ = await play_with_seq(ws, cue0)
                # 等待耳语（卡壳）
                whisper = None
                deadline = time.monotonic() + 8
                while whisper is None and time.monotonic() < deadline:
                    for e in events:
                        if e.get("type") == "whisper":
                            whisper = e
                            break
                    if whisper:
                        break
                    await asyncio.sleep(0.05)
                if whisper is None:
                    results.append({"rnd": rnd, "whisper": False})
                    listen.cancel()
                    continue
                # 播放开始后 delta 毫秒，用户开口说"不同的内容"（cue2 音频，
                # 与耳语文本不同 → 真实用户证据 → 应触发打断）
                user_t0, n_sent = await play_with_seq(ws, cue2, start_delay=delta / 1000.0)
                # 等待 barge 取消或超时
                barge = None
                deadline = time.monotonic() + 5
                while barge is None and time.monotonic() < deadline:
                    for e in events:
                        if e.get("type") == "whisper_cancel" and e.get("reason") == "barge":
                            barge = e
                            break
                    if barge:
                        break
                    await asyncio.sleep(0.05)
                results.append({
                    "rnd": rnd, "whisper": True, "barge": barge is not None,
                    "barge_ms": barge.get("barge_ms") if barge else None,
                    "user_audio_started_s": round(user_t0 - t0, 2),
                })
                listen.cancel()
        ok = [r for r in results if r.get("barge")]
        barge_ms = [r["barge_ms"] for r in ok if r.get("barge_ms") is not None]
        barge_ms.sort()
        report["deltas"][str(delta)] = {
            "success": f"{len(ok)}/{len(results)}",
            "success_rate": round(len(ok) / len(results), 3),
            "barge_ms_mean": round(sum(barge_ms) / len(barge_ms), 1) if barge_ms else None,
            "barge_ms_p50": barge_ms[len(barge_ms) // 2] if barge_ms else None,
            "barge_ms_p95": barge_ms[int(len(barge_ms) * 0.95) - 1] if barge_ms else None,
            "barge_ms_max": barge_ms[-1] if barge_ms else None,
            "rows": results,
        }
        print(f"delta={delta}ms: 打断 {len(ok)}/{len(results)}  "
              f"barge_ms mean={report['deltas'][str(delta)]['barge_ms_mean']} "
              f"p50={report['deltas'][str(delta)]['barge_ms_p50']} "
              f"p95={report['deltas'][str(delta)]['barge_ms_p95']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果: {OUT}")


if __name__ == "__main__":
    asyncio.run(run())

# -*- coding: utf-8 -*-
"""WS 端到端基线：真实音频管线回放（合成语音驱动完整 VAD→ASR→对齐→卡顿→耳语 链路）。

模式 A（默认，合成回放）：取示例稿前 N 句的小雅合成音频，按 20ms 真实节奏通过
WebSocket 回放，中间插入"卡壳停顿"，度量：decision_ms（判定→出声，服务端）、
TTS 耗时/缓存命中、恢复延迟（重新开口→resume 事件）、对齐是否跟上。

模式 B（真人录音回放，采集方案配套）：--wav 录音.wav 整体回放。

用法:
    python eval_ws_e2e.py                 # 合成模式：前 3 句 + 2 次卡壳
    python eval_ws_e2e.py --cues 3 --threshold 2.0
    python eval_ws_e2e.py --wav 录音16k.wav
依赖: 后端已运行于 127.0.0.1:8000（启动时设置 EAR_MODELS_DIR 为 ASCII 路径）
输出: eval_out/ws_e2e.jsonl + 控制台摘要
"""
import argparse
import asyncio
import io
import json
import sys
import time
import wave
from math import gcd
from pathlib import Path

import httpx
import numpy as np
import websockets

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "benchmarks" / "results" / "ws_e2e.jsonl"
BASE = "http://127.0.0.1:8000"
WS = "ws://127.0.0.1:8000/ws/session"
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


class Recorder:
    """WS 事件收集器：全部落 JSONL，按类型索引。"""

    def __init__(self, path):
        self.path = path
        self.events = []
        self.by_type = {}

    def add(self, msg):
        self.events.append(msg)
        self.by_type.setdefault(msg.get("type"), []).append(msg)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")

    def last(self, kind, where=None):
        lst = self.by_type.get(kind, [])
        if where is None:
            return lst[-1] if lst else None
        for m in reversed(lst):
            if where(m):
                return m
        return None


async def play_pcm(ws, pcm, pace=0.02, on_chunk=None):
    n = 320
    seq = 0
    silence = np.zeros(n, dtype=pcm.dtype)
    for off in range(0, len(pcm), n):
        chunk_arr = pcm[off:off + n]
        if len(chunk_arr) < n:                     # 尾帧补零，保持帧协议长度恒定
            chunk_arr = np.pad(chunk_arr, (0, n - len(chunk_arr))).astype(chunk_arr.dtype)
        await ws.send((seq).to_bytes(4, "big") + chunk_arr.tobytes())   # 帧协议：序号 + PCM16
        seq += 1
        await asyncio.sleep(pace)
    # 句末自然收尾：追加 300ms 静音，让解码器吐出最后一个字
    for _ in range(15):
        await ws.send((seq).to_bytes(4, "big") + silence.tobytes())
        seq += 1
        await asyncio.sleep(pace)
    return len(pcm) / 16000.0  # 音频时长（秒）


async def wait_event(rec, kind, timeout, where=None):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        m = rec.last(kind, where)
        if m is not None:
            return m
        await asyncio.sleep(0.05)
    return None


async def synth_mode(ws, client, args, rec, out_f, server):
    """合成回放：讲句 0 → 卡壳 → 耳语；接句 1 → 恢复；再卡壳 → 耳语 2；接句 2；结束。"""
    # 预取句 0..N-1 的合成音频
    cues = []
    for i in range(args.cues):
        r = await client.get(f"{server}/api/tts/cue/{SCRIPT}/{i}", timeout=60)
        r.raise_for_status()
        cues.append(wav_bytes_to_16k(r.content))
    out_f.write(f"# synth mode, cues={args.cues}, threshold={args.threshold}\n")
    n_wait = args.cues * 10 + 40

    async def speak(i, tag):
        t0 = time.perf_counter()
        await play_pcm(ws, cues[i])
        return tag, round((time.perf_counter() - t0) * 1000, 1)

    summary = {"mode": "synth", "cues": args.cues, "threshold": args.threshold, "steps": []}
    # 讲第 0 句 → 等耳语
    await speak(0, "speak0")
    w1 = await wait_event(rec, "whisper", timeout=args.threshold + 4.0)
    summary["steps"].append({
        "step": "whisper1", "found": w1 is not None,
        "target_cue": w1.get("cue_index") if w1 else None,
        "decision_ms": w1.get("decision_ms") if w1 else None,
        "tts_ms": w1.get("tts_ms") if w1 else None,
        "tts_cached": w1.get("tts_cached") if w1 else None,
        "compute_ms": w1.get("compute_ms") if w1 else None,
        "fallback": (w1 or {}).get("fallback"),
        "text": (w1.get("text") or "")[:18] if w1 else None,
    })
    # 模拟浏览器播放时序：收到耳语 → play_started → 播完 → play_done → 用户再开口
    est_s = max(1.0, (w1.get("compute_ms") or 0) / 1000 + len((w1.get("text") or "")) / 4.5 + 0.3)
    await ws.send(json.dumps({"type": "play_started", "whisper_id": w1["id"]}))
    await asyncio.sleep(min(est_s, 2.0))   # 封顶 2s：低于重复提醒冷却，避免触发 repeat 耳语
    await ws.send(json.dumps({"type": "play_done", "whisper_id": w1["id"]}))
    # 接第 1 句 → 边回放边等 resume（从第一个音频块起算：开口→resume 事件，含必要语音时长）
    t0 = time.perf_counter()
    play_task = asyncio.create_task(play_pcm(ws, cues[1]))
    r1 = await wait_event(rec, "resume", timeout=10.0)
    await play_task
    resume_ms = int((time.perf_counter() - t0) * 1000)
    summary["steps"].append({
        "step": "resume1", "found": r1 is not None,
        "resume_wall_ms": resume_ms,
        "resumed_after_ms": r1.get("resumed_after_ms") if r1 else None,
    })
    # 再次卡壳 → 耳语 2（应为新句、is_repeat=False）
    w2 = await wait_event(rec, "whisper", timeout=args.threshold + 4.0,
                          where=lambda m: (w1 or {}).get("id") != m.get("id"))
    summary["steps"].append({
        "step": "whisper2", "found": w2 is not None,
        "target_cue": w2.get("cue_index") if w2 else None,
        "is_repeat": bool(w2 and w2.get("is_repeat")),
        "decision_ms": w2.get("decision_ms") if w2 else None,
    })
    # 接第 2 句（若存在）：同样先模拟耳语播放完成
    if args.cues >= 3:
        if w2:
            est2_s = max(1.0, len((w2.get("text") or "")) / 4.5 + 0.3)
            await ws.send(json.dumps({"type": "play_started", "whisper_id": w2["id"]}))
            await asyncio.sleep(min(est2_s, 2.0))
            await ws.send(json.dumps({"type": "play_done", "whisper_id": w2["id"]}))
        await speak(2, "speak2")
        r2 = await wait_event(rec, "resume", timeout=3.0)
        summary["steps"].append({"step": "resume2", "found": r2 is not None})
    # 对齐进度核验
    aligns = rec.by_type.get("align", [])
    summary["align"] = {
        "n": len(aligns), "max_pos": max((a.get("pos", 0) for a in aligns), default=0),
        "final_cue": aligns[-1].get("cue_index") if aligns else None,
    }
    return summary


async def wav_mode(ws, rec, args, out_f):
    data = Path(args.wav).read_bytes()
    pcm = wav_bytes_to_16k(data)
    out_f.write(f"# wav mode, file={args.wav}, threshold={args.threshold}\n")
    await play_pcm(ws, pcm)
    w = await wait_event(rec, "whisper", timeout=args.threshold + 5.0)
    return {"mode": "wav", "whisper_found": w is not None,
            "decision_ms": w.get("decision_ms") if w else None,
            "target_cue": w.get("cue_index") if w else None}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--wav", default="")
    ap.add_argument("--server", default=BASE, help="后端地址（默认 http://127.0.0.1:8000）")
    args = ap.parse_args()
    server = args.server.rstrip("/")
    ws_url = (server.replace("http://", "ws://").replace("https://", "wss://")
              + f"/ws/session?script_id={SCRIPT}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    out_f = open(OUT, "a", encoding="utf-8")

    async with httpx.AsyncClient() as client:
        h = await client.get(f"{server}/api/health", timeout=10)
        h.raise_for_status()
        health = h.json()
        print(f"服务就绪: ASR={health['models']['asr']['asr_ready']} "
              f"TTS={health['models']['tts']['available']} LLM={health['models']['llm']['available']}")

    rec = Recorder(OUT)
    async with websockets.connect(ws_url, max_size=2 ** 24) as ws:
        hello = await asyncio.wait_for(ws.recv(), 5)
        rec.add(json.loads(hello))
        await ws.send(json.dumps({"type": "config", "config": {
            "threshold": args.threshold, "llm_mode": "script",
            "voice": "xiaoya", "whisper_enabled": True, "repeat_limit": 2}}))
        await ws.send(json.dumps({"type": "start"}))

        listener = None

        async def _listen():
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), 0.5)
                    if isinstance(raw, bytes):
                        continue
                    rec.add(json.loads(raw))
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    return

        listener = asyncio.create_task(_listen())

        async with httpx.AsyncClient() as client:
            if args.wav:
                summary = await wav_mode(ws, rec, args, out_f)
            else:
                summary = await synth_mode(ws, client, args, rec, out_f, server)

        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.sleep(0.5)
        listener.cancel()

    out_f.write("# SUMMARY\n" + json.dumps(summary, ensure_ascii=False) + "\n")
    out_f.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"事件明细: {OUT}")


if __name__ == "__main__":
    asyncio.run(main())

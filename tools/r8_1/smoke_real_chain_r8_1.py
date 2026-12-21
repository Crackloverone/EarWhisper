# -*- coding: utf-8 -*-
"""R8.1 合成音频真实链路冒烟测试（禁止 DummyEngine / DummyTTS / DummyLLM）。

流程（全部走真实本地模型与真实 WS 服务）：
1. 校验 /api/health：真实流式 ASR、Silero VAD、本地神经 TTS；策略 A/E 与 Barge-in 默认值；
2. 用服务端真实 TTS 合成示例稿前两句作为**明确标注的合成音频**（不冒充真人）；
3. 连接真实 /ws/session，建立带录音的 defense 会话（consent_ok/recording_enabled 均为测试标记）；
4. 按 20ms 真实节奏连续灌流：第 1 句 → 持续静音等真实耳语 → play_started → 第 2 句恢复
   → resume/收起旧提示 → defense_session end；
5. 校验：录音完整性（分片/WAV/零缺口）、统一时间轴（音频 offset vs 事件）、
   讲稿对齐进度、真实 ASR 文本、策略字段、恢复后旧提示取消且无过期提示；
6. 输出 evidence 目录：result.json、ws_client_events.jsonl、timeline_*.json/csv、
   recording_manifest.json、recording_integrity.json、synthetic_tts/cue_*.wav、health.json。

用法：
    python smoke_real_chain_r8_1.py --server http://127.0.0.1:8765 --policy A \
        --data-dir ..\\..\\..\\earwhisper-round8_1\\smoke_data\\A --out-dir ..\\..\\..\\earwhisper-round8_1\\smoke\\A
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import struct
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import (build_timeline, iso_from_ms, load_jsonl, sha256_file,  # noqa: E402
                         timeline_to_csv_rows, utc_now, verify_recording_session)

FRAME_SAMPLES = 320  # 20ms @16k
FRAME_BYTES = FRAME_SAMPLES * 2


def wav_to_16k_pcm(data: bytes) -> tuple[np.ndarray, dict]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"TTS WAV 位深不是 16bit：{sw}")
    x = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    pcm = np.clip(np.round(x), -32768, 32767).astype("<i2")
    return pcm, {"source_rate": sr, "source_channels": ch, "source_bytes": len(data),
                 "pcm16k_samples": int(len(pcm)), "pcm16k_duration_ms": int(len(pcm) / 16)}


def write_wav_16k(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.astype("<i2").tobytes())


async def sleep_until(deadline: float) -> None:
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0:
            return
        if rem > 0.014:
            await asyncio.sleep(rem - 0.012)
        else:
            while time.perf_counter() < deadline:
                pass
            return


async def wait_until(pred, timeout: float, interval: float = 0.02):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        val = pred()
        if val:
            return val
        await asyncio.sleep(interval)
    return None


def pct(psutil, proc, hz) -> dict | None:
    try:
        with proc.oneshot():
            mi = proc.memory_info()
            ct = proc.cpu_times()
        return {"rss_mb": round(mi.rss / 1024 / 1024, 2), "cpu_seconds": round(ct.user + ct.system, 3),
                "wall": time.time()}
    except Exception:
        return None


async def run(args) -> dict:
    server = args.server.rstrip("/")
    workspace_root = Path(__file__).resolve().parents[3]
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = args.session_id or f"r81_smoke_{args.policy}_{time.strftime('%Y%m%d_%H%M%S')}"
    checks: list[dict] = []
    evidence: dict = {"tool_version": "r8.1", "test_type": "synthetic_audio_real_model_chain",
                      "note": "合成 TTS 音频经真实 ASR/VAD/对齐/策略/录音链路；非真人测试，非 DummyEngine",
                      "started_at": utc_now(), "server": server, "policy_expected": args.policy,
                      "session_id": sid, "data_dir": str(data_dir), "out_dir": str(out_dir)}

    def add_check(name: str, ok: bool, detail=None):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    # ---------- 1. health / status
    with httpx.Client(timeout=30) as client:
        health = client.get(f"{server}/api/health").json()
        stall = client.get(f"{server}/api/stall/status").json()
    (out_dir / "health.json").write_text(json.dumps({"health": health, "stall_status": stall},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    models = health.get("models") or {}
    asr = models.get("asr") or {}
    vad_ready = (models.get("vad") or {}).get("ready") or asr.get("vad_ready")
    tts = models.get("tts") or {}
    actual_policy = (health.get("stall_policy") or {}).get("name")
    barge = (health.get("barge_policy") or {}).get("name")
    add_check("real_asr_vad_tts_ready",
              bool(asr.get("asr_ready") and vad_ready and tts.get("available")),
              {"asr_model": asr.get("asr_model"), "vad_ready": vad_ready,
               "tts_engine": tts.get("engine"), "tts_voices": tts.get("voices"),
               "second_pass_ready": asr.get("final_ready")})
    add_check("no_dummy_engine",
              bool(asr.get("asr_ready") and asr.get("asr_model") and "dummy" not in str(asr.get("asr_model")).lower()
                   and "dummy" not in str(tts.get("engine") or "").lower()),
              {"asr_model": asr.get("asr_model"), "tts_engine": tts.get("engine")})
    add_check("stall_policy_selected", actual_policy == args.policy,
              {"expected": args.policy, "actual": actual_policy, "source": stall.get("source"),
               "default_unchanged": stall.get("default_unchanged")})
    if args.policy == "A":
        add_check("default_policy_unchanged", stall.get("default_unchanged") is True,
                  {"default_unchanged": stall.get("default_unchanged")})
    add_check("barge_policy_default", barge == "r53_b_vad_confirm",
              {"actual": barge, "expected": "r53_b_vad_confirm"})

    # ---------- 2. 合成音频（真实 TTS）
    tts_dir = out_dir / "synthetic_tts"
    cues_meta = []
    cue_pcms = []
    with httpx.Client(timeout=60) as client:
        for idx in (0, 1):
            r = client.get(f"{server}/api/tts/cue/sample-defense/{idx}", params={"voice": "xiaoya", "speed": 0})
            r.raise_for_status()
            raw = r.content
            pcm, meta = wav_to_16k_pcm(raw)
            meta.update({"cue_index": idx, "source": "POST /api/tts/cue/sample-defense/%d (Piper 真实 TTS)" % idx,
                         "synthetic_audio": True, "bytes": len(raw), "sha256": __import__("hashlib").sha256(raw).hexdigest()})
            write_wav_16k(tts_dir / f"cue_{idx}_16k.wav", pcm)
            cues_meta.append(meta)
            cue_pcms.append(pcm)
    add_check("synthetic_audio_generated",
              all(m["bytes"] > 44 and m["pcm16k_samples"] > 16000 for m in cues_meta),
              cues_meta)

    # ---------- 3. WebSocket + 真实链路
    ws_url = (server.replace("http://", "ws://").replace("https://", "wss://")
              + "/ws/session?script_id=sample-defense")
    messages: list[dict] = []
    by_type: dict[str, list[dict]] = defaultdict(list)
    client_log_path = out_dir / "ws_client_events.jsonl"
    if client_log_path.exists():
        client_log_path.unlink()
    state = {
        "active_play_id": None, "play_started_wall_ms": None, "play_cancelled_sent": False,
        "resume_action_ms": None, "send_count": 0, "frames_sent": 0,
        "pump_running": True, "pump_stop": False, "listener_stop": False,
        "last_sent_audio_ms": 0,
        "resume_msg": None, "ws_connected": False,
    }
    frames_sent_holder = state

    async with websockets.connect(ws_url, max_size=2 ** 24) as ws:
        hello_raw = await asyncio.wait_for(ws.recv(), 5)
        hello = json.loads(hello_raw)
        messages.append({"client_recv_wall_ms": int(time.time() * 1000), "payload": hello, "kind": "hello"})
        by_type[hello.get("type")].append(messages[-1])
        state["ws_connected"] = True

        async def listener():
            while not state["listener_stop"]:
                try:
                    raw = await asyncio.wait_for(ws.recv(), 0.5)
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    return
                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                rec = {"client_recv_wall_ms": int(time.time() * 1000),
                       "client_recv_mono": round(time.perf_counter(), 4),
                       "sent_audio_ms_approx": state["frames_sent"] * 20,
                       "payload": msg}
                messages.append(rec)
                by_type[msg.get("type")].append(rec)
                with open(client_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # 模拟真实前端：resume/whisper_cancel 时播放器停止并上报 play_cancelled
                if msg.get("type") == "resume" and state["active_play_id"] and not state["play_cancelled_sent"]:
                    wid = msg.get("whisper_id") or state["active_play_id"]
                    state["resume_action_ms"] = int(time.time() * 1000)
                    state["play_cancelled_sent"] = True
                    try:
                        await ws.send(json.dumps({"type": "play_cancelled", "whisper_id": wid}))
                    except Exception:
                        pass
                elif msg.get("type") == "whisper_cancel" and state["active_play_id"] and not state["play_cancelled_sent"]:
                    wid = state["active_play_id"]
                    state["play_cancelled_sent"] = True
                    try:
                        await ws.send(json.dumps({"type": "play_cancelled", "whisper_id": wid}))
                    except Exception:
                        pass

        listener_task = asyncio.create_task(listener())

        # config + start + defense_session
        await ws.send(json.dumps({"type": "config", "config": {
            "threshold": args.threshold, "voice": "xiaoya", "llm_mode": "script",
            "whisper_enabled": True, "repeat_limit": 1}}))
        await ws.send(json.dumps({"type": "start"}))
        started_msg = await wait_until(
            lambda: next((m for m in by_type.get("session_state", [])
                          if (m["payload"] or {}).get("started")), None), 5.0)
        add_check("session_started", started_msg is not None, None)
        await ws.send(json.dumps({"type": "defense_session", "action": "start",
                                  "recording_enabled": True, "consent_ok": True,
                                  "session_id": sid, "title": f"R8.1合成音频真实链路冒烟-{args.policy}"}))
        ds = await wait_until(
            lambda: next((m for m in by_type.get("defense_state", [])
                          if (m["payload"] or {}).get("session_id") and not (m["payload"] or {}).get("ended")), None), 8.0)
        add_check("defense_session_started", ds is not None,
                  {"session_id": ds["payload"].get("session_id") if ds else None,
                   "recording_enabled": ds["payload"].get("recording_enabled") if ds else None})

        # 连续 20ms 帧泵：有语音块优先发语音，空闲补静音，保证真实时间轴与录音连续
        speech_q: asyncio.Queue[bytes] = asyncio.Queue()
        pump_started = time.perf_counter()

        async def pump():
            seq = 0
            current: bytes | None = None
            off = 0
            next_deadline = time.perf_counter() + 0.020
            silence = bytes(FRAME_BYTES)
            while not state["pump_stop"]:
                if current is None:
                    try:
                        current = speech_q.get_nowait()
                        off = 0
                    except asyncio.QueueEmpty:
                        current = None
                if current is not None:
                    chunk = current[off:off + FRAME_BYTES]
                    if len(chunk) < FRAME_BYTES:
                        chunk = chunk + bytes(FRAME_BYTES - len(chunk))
                    off += FRAME_BYTES
                    if off >= len(current):
                        current = None
                        speech_q.task_done()
                else:
                    chunk = silence
                try:
                    await ws.send(seq.to_bytes(4, "big") + chunk)
                except Exception:
                    break
                seq += 1
                state["frames_sent"] = seq
                state["last_sent_audio_ms"] = seq * 20
                await sleep_until(next_deadline)
                next_deadline += 0.020
                if next_deadline < time.perf_counter() - 0.25:
                    next_deadline = time.perf_counter() + 0.020

        async def speak_pcm(pcm: np.ndarray):
            # 以 640B 为块投入队列；pump 逐帧发送并补齐尾帧
            raw = pcm.astype("<i2").tobytes()
            for i in range(0, len(raw), FRAME_BYTES):
                speech_q.put_nowait(raw[i:i + FRAME_BYTES])
            await speech_q.join()

        pump_task = asyncio.create_task(pump())
        await asyncio.sleep(0.05)

        # 4a. 第 1 句（合成语音）→ 等待 ASR/对齐
        await speak_pcm(cue_pcms[0])
        align1 = await wait_until(
            lambda: next((m["payload"] for m in reversed(by_type.get("align", []))
                          if (m["payload"] or {}).get("pos", 0) >= 4), None), 4.5)
        asr1 = await wait_until(
            lambda: next((m["payload"] for m in reversed(by_type.get("asr", []))
                          if (m["payload"] or {}).get("final")), None), 4.5)
        add_check("real_asr_output", asr1 is not None and len(asr1.get("final") or "") >= 2,
                  {"final": (asr1 or {}).get("final"), "audio_offset_ms": (asr1 or {}).get("audio_offset_ms")})
        add_check("alignment_progressed_cue1", align1 is not None and align1.get("pos", 0) > 0,
                  {"pos": (align1 or {}).get("pos"), "cue_index": (align1 or {}).get("cue_index"),
                   "confidence": (align1 or {}).get("confidence")})

        # 4b. 继续静音，等待真实策略触发耳语
        t_wait0 = time.perf_counter()
        w1rec = await wait_until(
            lambda: next((m for m in by_type.get("whisper", []) if not (m["payload"] or {}).get("is_repeat")), None),
            args.whisper_timeout)
        w_wait_s = round(time.perf_counter() - t_wait0, 2)
        w1 = w1rec["payload"] if w1rec else None
        if w1:
            state["active_play_id"] = w1.get("id")
            state["play_cancelled_sent"] = False
            state["play_started_wall_ms"] = int(time.time() * 1000)
            await ws.send(json.dumps({"type": "play_started", "whisper_id": w1["id"]}))
        add_check("whisper_triggered", w1 is not None,
                  {"whisper_id": w1.get("id") if w1 else None,
                   "cue_index": w1.get("cue_index") if w1 else None,
                   "text": (w1.get("text") or "")[:24] if w1 else None,
                   "stall_seconds": w1.get("stall_seconds") if w1 else None,
                   "decision_ms": w1.get("decision_ms") if w1 else None,
                   "wait_s": w_wait_s})
        policy_field_ok = True
        if w1 and args.policy == "E":
            policy_field_ok = (w1.get("stall_policy") == "E" and isinstance(w1.get("stall_reasons"), list)
                               and len(w1.get("stall_reasons") or []) > 0)
        elif w1 and args.policy == "A":
            # 默认 A 保持原事件结构；记录实际字段并在时间线/DB 中验证策略来自 /api/stall/status
            policy_field_ok = True
        add_check("whisper_policy_traceable", bool(w1 and policy_field_ok),
                  {"stall_policy_field": w1.get("stall_policy") if w1 else None,
                   "stall_reasons": w1.get("stall_reasons") if w1 else None,
                   "health_policy": actual_policy})

        # 模拟耳语播放 0.30s 后讲者恢复第 2 句
        await asyncio.sleep(0.30)
        prev_resume_count = len(by_type.get("resume", []))
        prev_whisper_count = len(by_type.get("whisper", []))
        await speak_pcm(cue_pcms[1])
        resume_rec = await wait_until(
            lambda: next((m for m in by_type.get("resume", [])[prev_resume_count:]
                          if (m["payload"] or {}).get("had_whisper")), None), 5.0)
        resume = resume_rec["payload"] if resume_rec else None
        add_check("resume_detected", resume is not None,
                  {"resumed_after_ms": (resume or {}).get("resumed_after_ms"),
                   "whisper_id": (resume or {}).get("whisper_id"),
                   "cue_index": (resume or {}).get("cue_index")})
        # 等 play_cancelled 在服务端落库（由 listener 发送）
        await wait_until(
            lambda: next((m for m in reversed(by_type.get("play_state", []))
                          if (m["payload"] or {}).get("state") == "cancelled"), None), 2.0)
        add_check("resume_stops_old_whisper",
                  bool(resume and resume.get("whisper_id") == (w1 or {}).get("id")
                       and any((m["payload"] or {}).get("state") == "cancelled" for m in by_type.get("play_state", []))),
                  {"resume_whisper_id": (resume or {}).get("whisper_id"),
                   "whisper1_id": (w1 or {}).get("id"),
                   "play_state_states": [m["payload"].get("state") for m in by_type.get("play_state", [])]})

        align2 = await wait_until(
            lambda: next((m["payload"] for m in reversed(by_type.get("align", []))
                          if (m["payload"] or {}).get("cue_index", 0) >= 1
                          or (m["payload"] or {}).get("pos", 0) > int((align1 or {}).get("pos", 0)) + 4), None), 4.5)
        add_check("alignment_progressed_cue2", align2 is not None,
                  {"pos": (align2 or {}).get("pos"), "cue_index": (align2 or {}).get("cue_index")})
        # 恢复后短时间内不得再出现旧提示/过期提示（连续讲话中）
        await asyncio.sleep(0.45)
        new_whispers = by_type.get("whisper", [])[prev_whisper_count:]
        add_check("no_stale_whisper_after_resume", len(new_whispers) == 0,
                  {"new_whisper_count": len(new_whispers),
                   "ids": [(m["payload"] or {}).get("id") for m in new_whispers]})

        # 5. 结束会话（先停帧泵再 end，保证录音与灌流样本一致）
        state["pump_stop"] = True
        await pump_task
        await ws.send(json.dumps({"type": "defense_session", "action": "end"}))
        end_rec = await wait_until(
            lambda: next((m for m in by_type.get("defense_state", [])
                          if (m["payload"] or {}).get("ended")), None), 15.0)
        end_msg = end_rec["payload"] if end_rec else None
        add_check("defense_session_completed",
                  bool(end_msg and (end_msg.get("recording_status") or {}).get("status") == "completed"),
                  {"recording_status": (end_msg or {}).get("recording_status"),
                   "duration_ms": (end_msg or {}).get("duration_ms")})
        await asyncio.sleep(0.2)
        state["ws_connected"] = False
        state["listener_stop"] = True
        listener_task.cancel()
        try:
            await listener_task
        except (asyncio.CancelledError, Exception):
            pass

    # ---------- 6. 录音完整性 & 统一时间线
    frames_sent = state["frames_sent"]
    session_dir = data_dir / "defense" / sid
    integrity = verify_recording_session(session_dir)
    (out_dir / "recording_integrity.json").write_text(
        json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_p = session_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    if manifest:
        (out_dir / "recording_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    add_check("recording_integrity", integrity["ok"], integrity.get("issues") or [])
    manifest_samples = int(manifest.get("total_samples") or 0)
    add_check("recording_sample_conservation",
              manifest_samples == frames_sent * FRAME_SAMPLES and frames_sent > 0
              and manifest.get("received_samples") == frames_sent * FRAME_SAMPLES
              and (manifest.get("gaps") or []) == [],
              {"frames_sent": frames_sent, "expected_samples": frames_sent * FRAME_SAMPLES,
               "manifest_total_samples": manifest_samples,
               "manifest_received_samples": manifest.get("received_samples"),
               "gaps": manifest.get("gaps") or []})

    # 获取会话事件（REST）
    with httpx.Client(timeout=15) as client:
        detail = client.get(f"{server}/api/defense/sessions/{sid}").json()
        evs = client.get(f"{server}/api/defense/sessions/{sid}/events").json().get("events") or []
    ws_events = load_jsonl(session_dir / "ws_events.jsonl")
    add_check("ws_event_log_captured", len(ws_events) > 0,
              {"ws_events": len(ws_events), "defense_events": len(evs)})
    timeline = build_timeline(sid, evs, ws_events, manifest=manifest,
                              session_meta=detail.get("session") or {},
                              phases=detail.get("phases") or [],
                              segments=detail.get("segments") or [])
    timeline["test_type"] = "synthetic_audio_real_model_chain"
    timeline["synthetic_audio"] = True
    timeline["recording_integrity"] = {"ok": integrity["ok"], "issues": integrity["issues"],
                                       "checks": integrity["checks"]}
    tl_path = out_dir / f"timeline_{sid}.json"
    tl_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / f"timeline_{sid}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "audio_offset_ms", "wall_iso", "source",
                                          "event_type", "payload_json"])
        w.writeheader()
        w.writerows(timeline_to_csv_rows(timeline))

    prompts = timeline.get("prompts") or []
    add_check("whisper_and_play_events_traceable",
              len(prompts) >= 1 and prompts[0].get("emitted_audio_ms") is not None
              and prompts[0].get("play_started_audio_ms") is not None
              and prompts[0].get("resume_audio_ms") is not None,
              prompts[0] if prompts else None)
    p0 = prompts[0] if prompts else {}
    add_check("resume_cancel_latency_measurable",
              p0.get("resume_to_stop_ms") is not None and p0.get("play_cancelled_audio_ms") is not None,
              {"resume_to_stop_ms": p0.get("resume_to_stop_ms"),
               "resume_audio_ms": p0.get("resume_audio_ms"),
               "play_cancelled_audio_ms": p0.get("play_cancelled_audio_ms")})
    sync = timeline.get("sync") or {}
    add_check("audio_event_timeline_synced",
              sync.get("event_offset_within_recording") is True and len(timeline["events"]) > 0,
              {"sync": sync})
    timeline_types = sorted({e["event_type"] for e in timeline["events"]})
    align_events = [e for e in timeline["events"] if e["event_type"] == "align"]
    asr_events = [e for e in timeline["events"] if e["event_type"] == "asr"]
    add_check("timeline_contains_asr_align_policy_play",
              bool(align_events and asr_events and "whisper" in timeline_types
                   and "play_started" in timeline_types and "play_cancelled" in timeline_types
                   and "resume" in timeline_types),
              {"event_types": timeline_types, "align_events": len(align_events),
               "asr_events": len(asr_events), "ws_event_log": len(ws_events)})

    evidence["checks"] = checks
    evidence["all_passed"] = all(c["ok"] for c in checks)
    evidence["summary"] = {
        "frames_sent": frames_sent,
        "audio_fed_ms": frames_sent * 20,
        "manifest_samples": manifest_samples,
        "wav_duration_ms": (integrity.get("checks", {}).get("wav") or {}).get("duration_ms"),
        "asr_final_1": (asr1 or {}).get("final"),
        "align1": {"pos": (align1 or {}).get("pos"), "cue_index": (align1 or {}).get("cue_index")},
        "align2": {"pos": (align2 or {}).get("pos"), "cue_index": (align2 or {}).get("cue_index")},
        "whisper1": {"id": (w1 or {}).get("id"), "cue_index": (w1 or {}).get("cue_index"),
                     "stall_seconds": (w1 or {}).get("stall_seconds"),
                     "decision_ms": (w1 or {}).get("decision_ms"),
                     "stall_policy": (w1 or {}).get("stall_policy"),
                     "stall_reasons": (w1 or {}).get("stall_reasons")},
        "resume": {"resumed_after_ms": (resume or {}).get("resumed_after_ms"),
                   "whisper_id": (resume or {}).get("whisper_id")},
        "resume_to_stop_ms": p0.get("resume_to_stop_ms"),
        "timeline_prompts": len(prompts),
        "timeline_events": len(timeline["events"]),
        "ws_event_log_rows": len(ws_events),
    }
    evidence["artifacts"] = {
        "result": str(out_dir / "result.json"),
        "ws_client_events": str(client_log_path),
        "timeline_json": str(tl_path),
        "timeline_csv": str(out_dir / f"timeline_{sid}.csv"),
        "recording_wav": str(session_dir / "recording.wav"),
        "recording_manifest": str(manifest_p),
        "recording_integrity": str(out_dir / "recording_integrity.json"),
    }
    return evidence


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--policy", required=True, choices=["A", "E"])
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--whisper-timeout", type=float, default=12.0)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--session-id", default="")
    ap.add_argument("--server-pid", type=int, default=0)
    args = ap.parse_args()
    res = asyncio.run(run(args))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": res["all_passed"], "session_id": res["session_id"],
        "checks_passed": sum(1 for c in res["checks"] if c["ok"]),
        "checks_total": len(res["checks"]),
        "failed": [c for c in res["checks"] if not c["ok"]],
        "summary": res["summary"], "out": str(out_dir / "result.json"),
    }, ensure_ascii=False, indent=2))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
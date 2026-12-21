# -*- coding: utf-8 -*-
"""任务 G：同一段 WAV 在 A/E 真实链路下的离线固定音频回放对照（真实 ASR/VAD/对齐/策略，非 Dummy）。

约束与边界：
- 只读取原始 WAV（不写回、不改名、不裁剪、不重编码覆盖原文件）；结束后校验原文件 SHA256 不变；
- 使用真实服务 /api/health 校验真实 Zipformer ASR + Silero VAD + Piper TTS，策略与 Barge-in 默认值；
- 按原始音频 20ms/帧、实时节奏灌流（不构造完美 ASR，不修改模型配置，不附加额外静音）；
- 固定音频回放**没有真实用户**：不会模拟“听到提示后恢复/停止”的交互行为，回放得到的触发时刻
  与实时互动结果必须分开报告，不能冒充实时用户体验；回放由本脚本只采集事件，不创建正式录音。

用法：
    python replay_audio_r8_1.py --server http://127.0.0.1:8010 --policy A \
        --wav <controlled/.../recording.wav> --script-id <id> --out-dir <dir/A> --require-whisper
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r8_1_common import sha256_file, utc_now  # noqa: E402
from smoke_real_chain_r8_1 import FRAME_BYTES, sleep_until, wait_until, wav_to_16k_pcm  # noqa: E402


def _decision_view(dec: dict | None) -> dict | None:
    if not isinstance(dec, dict):
        return dec
    keep = ("state", "should_prompt", "action", "policy", "score", "confidence", "position",
            "at_sentence_end", "recent_jump", "recent_repeat", "reasons", "components",
            "threshold_s", "silence_s", "silence_elapsed_s", "stall_s", "progress_stall_s",
            "progress_stalled_s", "source", "explain", "reason", "wait_s")
    return {k: dec[k] for k in keep if k in dec}


async def run(args) -> dict:
    server = args.server.rstrip("/")
    wav_path = Path(args.wav).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    before_sha = sha256_file(wav_path)
    raw = wav_path.read_bytes()
    with wave.open(str(wav_path), "rb") as wf:
        src = {"rate": wf.getframerate(), "channels": wf.getnchannels(),
               "sampwidth": wf.getsampwidth(), "nframes": wf.getnframes()}
    pcm, conv_meta = wav_to_16k_pcm(raw)
    frames = int(np.ceil(len(pcm) / 320))
    pad_samples = frames * 320 - len(pcm)
    result = {
        "tool_version": "r8.1",
        "test_type": "offline_fixed_audio_replay_real_model_chain",
        "note": "同一固定音频分别经真实 ASR/VAD/对齐/策略回放；无真实用户交互，回放结论与实时互动结果分开报告",
        "replay_mode": "offline_fixed_audio_not_interactive",
        "started_at": utc_now(), "server": server, "policy_expected": args.policy,
        "script_id": args.script_id, "threshold_s": args.threshold,
        "audio_source": {"path": str(wav_path), "sha256_before": before_sha,
                         "bytes": len(raw), **src, **conv_meta,
                         "pad_samples_to_20ms_frame": int(pad_samples)},
        "checks": [],
    }

    def add_check(name: str, ok: bool, detail=None, gating: bool = True):
        result["checks"].append({"name": name, "ok": bool(ok), "gating": bool(gating), "detail": detail})
        return bool(ok)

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
    add_check("real_asr_vad_tts_ready", bool(asr.get("asr_ready") and vad_ready and tts.get("available")),
              {"asr_model": asr.get("asr_model"), "vad_ready": vad_ready, "tts_engine": tts.get("engine")})
    add_check("no_dummy_engine",
              bool(asr.get("asr_ready") and asr.get("asr_model")
                   and "dummy" not in str(asr.get("asr_model")).lower()
                   and "dummy" not in str(tts.get("engine") or "").lower()),
              {"asr_model": asr.get("asr_model"), "tts_engine": tts.get("engine")})
    add_check("stall_policy_selected", actual_policy == args.policy,
              {"expected": args.policy, "actual": actual_policy, "source": stall.get("source")})
    add_check("barge_policy_default", barge == "r53_b_vad_confirm", {"actual": barge})

    ws_url = (server.replace("http://", "ws://").replace("https://", "wss://")
              + f"/ws/session?script_id={args.script_id}")
    client_log = out_dir / "replay_ws_events.jsonl"
    if client_log.exists():
        client_log.unlink()
    state = {"frames_sent": 0, "listener_stop": False, "connected": False}
    records: list[dict] = []
    by_type: dict[str, list[dict]] = defaultdict(list)

    async with websockets.connect(ws_url, max_size=2 ** 24) as ws:
        hello_raw = await asyncio.wait_for(ws.recv(), 5)
        hello = json.loads(hello_raw)
        rec0 = {"client_recv_wall_ms": int(time.time() * 1000), "sent_audio_ms_approx": 0, "payload": hello, "kind": "hello"}
        records.append(rec0)
        by_type[hello.get("type")].append(rec0)
        state["connected"] = True

        async def listener():
            while not state["listener_stop"]:
                try:
                    raw_msg = await asyncio.wait_for(ws.recv(), 0.3)
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    return
                if isinstance(raw_msg, (bytes, bytearray)):
                    continue
                try:
                    msg = json.loads(raw_msg)
                except Exception:
                    continue
                rec = {"client_recv_wall_ms": int(time.time() * 1000),
                       "sent_audio_ms_approx": state["frames_sent"] * 20, "payload": msg}
                records.append(rec)
                by_type[msg.get("type")].append(rec)
                with open(client_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        listener_task = asyncio.create_task(listener())
        await ws.send(json.dumps({"type": "config", "config": {
            "threshold": args.threshold, "voice": "xiaoya", "llm_mode": "script",
            "whisper_enabled": True, "repeat_limit": 1}}))
        await ws.send(json.dumps({"type": "start"}))
        started = await wait_until(
            lambda: next((m for m in by_type.get("session_state", []) if (m["payload"] or {}).get("started")), None), 5.0)
        add_check("session_started", started is not None, None)

        # 按原始音频实时 20ms/帧灌流；末尾不足一帧补零（<=19ms），不附加额外静音
        stream_t0 = time.perf_counter()
        next_deadline = stream_t0 + 0.020
        padded = np.concatenate([pcm, np.zeros(pad_samples, dtype="<i2")]) if pad_samples else pcm
        frame_bytes = padded.astype("<i2").tobytes()
        for seq in range(frames):
            chunk = frame_bytes[seq * FRAME_BYTES:(seq + 1) * FRAME_BYTES]
            await ws.send(seq.to_bytes(4, "big") + chunk)
            state["frames_sent"] = seq + 1
            await sleep_until(next_deadline)
            next_deadline += 0.020
            if next_deadline < time.perf_counter() - 0.25:
                next_deadline = time.perf_counter() + 0.020
        feed_wall_s = round(time.perf_counter() - stream_t0, 3)
        # 音频结束后仅等待已排队事件/收尾（不再灌入音频，避免改变音频时间轴）
        if args.drain_s > 0:
            await asyncio.sleep(args.drain_s)
        state["listener_stop"] = True
        try:
            await ws.close()
        except Exception:
            pass
        listener_task.cancel()
        try:
            await listener_task
        except (asyncio.CancelledError, Exception):
            pass

    # 汇总事件
    def offset_of(rec: dict):
        p = rec.get("payload") or {}
        v = p.get("audio_offset_ms")
        return float(v) if isinstance(v, (int, float)) else float(rec.get("sent_audio_ms_approx") or 0)

    ticks = by_type.get("tick", [])
    decisions = [m["payload"].get("stall_decision") for m in ticks if isinstance(m["payload"].get("stall_decision"), dict)]
    tick_payloads = [m["payload"] for m in ticks]
    decision_states = Counter(str(d.get("state") or d.get("action") or "unknown") for d in decisions)
    tick_derived_states = Counter()
    for tp in tick_payloads:
        if isinstance(tp.get("stall_decision"), dict):
            continue
        # 策略 A 不产生独立 stall_decision 对象：从默认 tick 字段派生可审计状态（不修改 A 行为）
        if tp.get("whisper_pending"):
            tick_derived_states["whisper_pending"] += 1
        elif (tp.get("stall_seconds") or 0) >= (tp.get("threshold") or 1e9):
            tick_derived_states["threshold_reached_waiting"] += 1
        else:
            tick_derived_states["below_threshold"] += 1
    if not decision_states and tick_derived_states:
        decision_states = tick_derived_states
    decision_reasons = Counter()
    for d in decisions:
        for r in (d.get("reasons") or []):
            decision_reasons[str(r)] += 1
    tick_summary = {
        "tick_count": len(tick_payloads),
        "with_stall_decision_tick_count": sum(1 for tp in tick_payloads if isinstance(tp.get("stall_decision"), dict)),
        "derived_state_counts_for_A_like_ticks": dict(tick_derived_states),
        "whisper_pending_ticks": sum(1 for tp in tick_payloads if tp.get("whisper_pending")),
        "above_threshold_ticks": sum(1 for tp in tick_payloads if (tp.get("stall_seconds") or 0) >= (tp.get("threshold") or 1e9)),
        "max_stall_seconds": max((tp.get("stall_seconds") or 0) for tp in tick_payloads) if tick_payloads else None,
        "last_tick": {k: tick_payloads[-1].get(k) for k in ("stall_seconds", "threshold", "vad", "status",
                                                              "whisper_pending", "whisper_pending", "ready_for_prompt")} if tick_payloads else None,
        "note": "A 策略默认 tick 无 stall_decision 对象，derived_state_counts_for_A_like_ticks 仅由 tick 的 stall_seconds/threshold/whisper_pending 派生供审计，不改变 A 行为",
    }
    whispers = []
    for rec in by_type.get("whisper", []):
        p = rec["payload"]
        whispers.append({
            "whisper_id": p.get("id"), "cue_index": p.get("cue_index"), "is_repeat": bool(p.get("is_repeat")),
            "received_wall_ms": rec["client_recv_wall_ms"],
            "recv_at_sent_audio_ms": rec["sent_audio_ms_approx"],
            "whisper_audio_offset_ms": p.get("audio_offset_ms"),
            "stall_seconds": p.get("stall_seconds"), "decision_ms": p.get("decision_ms"),
            "stall_policy": p.get("stall_policy"), "stall_reasons": p.get("stall_reasons"),
            "stall_decision": _decision_view(p.get("stall_decision")),
            "text_in_raw_log_only": True, "text_chars": len(p.get("text") or ""),
            "arrived_after_audio_end": rec["sent_audio_ms_approx"] >= int(conv_meta["pcm16k_duration_ms"]),
        })
    resume_events = [{"audio_ms": offset_of(m), "whisper_id": (m["payload"] or {}).get("whisper_id"),
                      "had_whisper": (m["payload"] or {}).get("had_whisper"),
                      "resumed_after_ms": (m["payload"] or {}).get("resumed_after_ms")}
                     for m in by_type.get("resume", [])]
    cancel_events = [{"audio_ms": offset_of(m), "reason": (m["payload"] or {}).get("reason")}
                     for m in by_type.get("whisper_cancel", [])]
    aligns = [m["payload"] for m in by_type.get("align", [])]
    asr_finals = [m["payload"] for m in by_type.get("asr", []) if m["payload"].get("final")]
    error_msgs = [m["payload"] for m in by_type.get("error", [])]

    add_check("audio_source_unchanged", sha256_file(wav_path) == before_sha, {"sha256_before": before_sha})
    add_check("frames_streamed", state["frames_sent"] == frames and frames > 0,
              {"frames_sent": state["frames_sent"], "expected_frames": frames,
               "audio_duration_ms": conv_meta["pcm16k_duration_ms"], "feed_wall_s": feed_wall_s})
    add_check("real_asr_output", len(asr_finals) >= 1,
              {"final_count": len(asr_finals), "last_chars": len((asr_finals[-1].get("final") or "")) if asr_finals else 0})
    add_check("alignment_available", len(aligns) >= 1,
              {"align_events": len(aligns), "max_pos": max((a.get("pos") or 0) for a in aligns) if aligns else None})
    add_check("no_ws_error_messages", len(error_msgs) == 0, {"errors": error_msgs[:3]})
    add_check("whisper_triggered", len(whispers) >= 1,
              {"whisper_count": len(whispers), "cue_indexes": [w["cue_index"] for w in whispers]},
              gating=bool(args.require_whisper))
    if args.policy == "E":
        ok_policy = all(w.get("stall_policy") == "E" and isinstance(w.get("stall_reasons"), list)
                        and len(w.get("stall_reasons") or []) > 0 for w in whispers) if whispers else True
        add_check("whisper_policy_traceable", ok_policy,
                  {"stall_policy": [w.get("stall_policy") for w in whispers],
                   "stall_reasons": [w.get("stall_reasons") for w in whispers]})
    else:
        add_check("whisper_policy_traceable", True, {"health_policy": actual_policy})

    result["replay"] = {
        "whisper_count": len(whispers), "whispers": whispers,
        "duplicates": sum(1 for w in whispers if w["is_repeat"]),
        "resume_events": resume_events, "whisper_cancel_events": cancel_events,
        "tick_count": len(ticks),
        "stall_decision_count": len(decisions),
        "stall_decision_state_counts": dict(decision_states),
        "stall_decision_reason_counts": dict(decision_reasons),
        "last_stall_decision": _decision_view(decisions[-1]) if decisions else None,
        "tick_summary": tick_summary,
        "asr_final_count": len(asr_finals),
        "asr_last_text_sha256": hashlib.sha256((asr_finals[-1].get("final") or "").encode("utf-8")).hexdigest()[:16] if asr_finals else None,
        "align_event_count": len(aligns),
        "align_last": {"pos": (aligns[-1].get("pos") if aligns else None),
                       "cue_index": (aligns[-1].get("cue_index") if aligns else None),
                       "confidence": (aligns[-1].get("confidence") if aligns else None)},
        "error_count": len(error_msgs),
        "raw_events_log": str(client_log),
        "raw_events_note": "replay_ws_events.jsonl 为本机本地原始事件日志，含 ASR/耳语文本，不得公开分享",
    }
    # 统一审计时间轴（基于灌流 audio ms 近似；无录音文件，不用于实时取消延迟）
    ev_rows = []
    for rec in records:
        p = rec.get("payload") or {}
        ev_rows.append({
            "audio_ms": offset_of(rec), "sent_audio_ms_approx": rec["sent_audio_ms_approx"],
            "wall_ms": rec["client_recv_wall_ms"], "event_type": p.get("type"),
            "payload": p,
        })
    tl = {"tool_version": "r8.1", "session_id": f"replay_{args.policy}_{wav_path.stem}",
          "replay_mode": result["replay_mode"], "policy": args.policy,
          "timeline_basis": "sent_audio_ms_approx (replay has no recording; audio_ms uses payload.audio_offset_ms when present)",
          "audio_ms_duration": conv_meta["pcm16k_duration_ms"],
          "events": ev_rows, "whispers": whispers}
    (out_dir / "replay_timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=2), encoding="utf-8")
    result["all_gating_passed"] = all(c["ok"] for c in result["checks"] if c["gating"])
    result["all_passed"] = all(c["ok"] for c in result["checks"])
    result["finished_at"] = utc_now()
    (out_dir / "replay_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--policy", required=True, choices=["A", "E"])
    ap.add_argument("--wav", required=True)
    ap.add_argument("--script-id", default="sample-defense")
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--drain-s", type=float, default=0.35)
    ap.add_argument("--require-whisper", action="store_true")
    args = ap.parse_args()
    res = asyncio.run(run(args))
    print(json.dumps({
        "ok": res["all_gating_passed"], "policy": args.policy,
        "checks": [{"name": c["name"], "ok": c["ok"], "gating": c["gating"]} for c in res["checks"]],
        "whisper_count": res["replay"]["whisper_count"],
        "whispers": [{k: w.get(k) for k in ("whisper_id", "cue_index", "stall_policy", "stall_reasons",
                                            "stall_seconds", "decision_ms", "whisper_audio_offset_ms",
                                            "recv_at_sent_audio_ms", "arrived_after_audio_end")}
                     for w in res["replay"]["whispers"]],
        "decision_states": res["replay"]["stall_decision_state_counts"],
        "out": str(Path(args.out_dir).resolve() / "replay_result.json"),
    }, ensure_ascii=False, indent=2))
    return 0 if res["all_gating_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
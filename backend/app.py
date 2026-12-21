"""耳语提词 FastAPI 后端：稿本 API、音频缓存、WebSocket 实时提词会话、静态前端。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .asr import get_engine
from .capabilities import probe_all, summary_lines
from .config import VOICE_PROFILES, settings
from .correction import correction_env_config
from .defense import get_defense_manager, new_session_id
from .offline import OfflineError, OfflineManager
from .recorder import SessionRecorder
from .hotwords import build_hotword_bias
from .llm import get_llm
from .script_model import SAMPLE_SCRIPTS, build_script
from .semantic import get_semantic
from .speaker import get_speaker
from .session import CoachSession, barge_policy_info
from .stall_policy import stall_policy_info
from .storage import ScriptStore, sample_list
from .tts import get_tts

_log = logging.getLogger("earwhisper")
if not _log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s earwhisper: %(message)s"))
    _log.addHandler(_handler)
_log.setLevel(logging.INFO)

AUDIO_KEY_RE = re.compile(r"^[a-f0-9]{8,40}$")


class ScriptCreateBody(BaseModel):
    title: str = Field(default="", max_length=120)
    text: str = Field(min_length=1, max_length=20000)
    scene: str = Field(default="自定义", max_length=20)


class ScriptUpdateBody(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)
    text: Optional[str] = Field(default=None, max_length=20000)
    scene: Optional[str] = Field(default=None, max_length=20)


class PrewarmBody(BaseModel):
    script_id: str
    voice: Optional[str] = None
    speed: int = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = ScriptStore()
    app.state.engine = get_engine()
    app.state.tts = get_tts()
    app.state.llm = get_llm()
    app.state.semantic = get_semantic() if settings.semantic_enabled else None
    app.state.speaker = get_speaker() if settings.speaker_enabled else None
    app.state.started_at = time.time()
    # Barge-in 策略在启动时解析一次并输出日志，供 /api/health 与启动日志观测实际生效值
    app.state.barge_policy = barge_policy_info()
    _log.info("Barge-in 策略：%s（来源：%s）", app.state.barge_policy["name"], app.state.barge_policy["source"])
    # Round 4：Defense Session 管理器与录音器注册表
    app.state.defense_mgr = get_defense_manager()
    app.state.recorders = {}

    # Round 5：离线转写任务管理器（独立子进程 worker；实时答辩优先）
    def _offline_realtime_active() -> bool:
        for rec in (getattr(app.state, "recorders", {}) or {}).values():
            if getattr(rec, "status", "") in ("recording", "finalizing"):
                return True
        return False

    app.state.offline = OfflineManager(app.state.defense_mgr, realtime_active_fn=_offline_realtime_active)
    try:
        app.state.offline.start()
    except Exception as exc:
        _log.warning("离线转写调度器启动失败：%s", exc)

    # 启动即输出核心能力状态与降级警告（禁止静默降级）
    try:
        caps = probe_all(app.state.engine, app.state.tts, app.state.semantic, app.state.speaker)
        _log.info("核心能力状态：")
        for line in summary_lines(caps):
            _log.info(line)
    except Exception as exc:  # 自检本身绝不能阻断启动
        _log.warning("能力自检失败：%s", exc)
    try:
        await app.state.llm.startup()
    except Exception:
        pass
    if app.state.semantic is not None:
        try:
            threading.Thread(target=app.state.semantic.ensure_loaded, daemon=True, name="semantic-load").start()
        except Exception:
            pass

    # 预热 TTS 工作进程（主声道 + 并行保底声道各自独立预热一条，不阻塞启动）
    def _warm_tts():
        voice = settings.default_voice
        try:
            app.state.tts.ensure("耳语提词，准备就绪。", voice, 0, timeout=30.0, lane="main")
        except Exception:
            pass
        try:
            if getattr(app.state.tts, "supports_speculative", lambda v: False)(voice):
                app.state.tts.ensure("备用声道已就绪。", voice, 0, timeout=30.0, lane="spec")
        except Exception:
            pass

    threading.Thread(target=_warm_tts, daemon=True, name="tts-warmup").start()

    # 后台预热 jieba + 已有稿本热词表，避免首次连接会话时阻塞 3–5 秒
    def _warm_hotwords():
        try:
            import jieba
            jieba.setLogLevel(30)
            list(jieba.cut("预热热词"))
            if settings.hotwords_enabled:
                for meta in app.state.store.list_meta():
                    sc = app.state.store.get(meta.get("id", ""))
                    if sc is not None:
                        build_hotword_bias(sc)
        except Exception:
            pass

    threading.Thread(target=_warm_hotwords, daemon=True, name="hotword-warmup").start()
    yield
    try:
        app.state.offline.stop(timeout=3.0)
    except Exception:
        pass
    try:
        await app.state.llm.close()
    except Exception:
        pass
    try:
        app.state.tts.close()
    except Exception:
        pass


app = FastAPI(title="耳语提词 EarWhisper", version=settings.version, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ 工具
def resolve_script(script_id: str):
    store: ScriptStore = app.state.store
    script = store.get(script_id)
    if script is not None:
        return script
    for s in SAMPLE_SCRIPTS:
        if s["id"] == script_id:
            return build_script(s["text"], title=s["title"], scene=s["scene"], source="sample", script_id=s["id"])
    return None


def prewarm_script_audio(script, voice: str, speed: int = 0, limit: Optional[int] = None) -> None:
    tts = app.state.tts
    if not tts.available:
        return
    texts = [c.text for c in script.cues]
    if limit:
        texts = texts[:limit]

    def run():
        for text in texts:
            try:
                tts.ensure(text, voice, speed, timeout=15.0, priority=1)
            except Exception:
                pass

    threading.Thread(target=run, daemon=True, name=f"prewarm-{script.id}").start()


# ------------------------------------------------------------------ 基础 API
@app.get("/api/health")
async def health():
    engine = app.state.engine
    tts = app.state.tts
    llm = app.state.llm
    return {
        "ok": True,
        "version": settings.version,
        "uptime_seconds": round(time.time() - app.state.started_at, 1),
        "barge_policy": getattr(app.state, "barge_policy", None) or barge_policy_info(),
        "stall_policy": stall_policy_info(),
        "correction": correction_env_config(),
        "review": {
            "enabled": True, "algorithm": "deterministic_rules_v1", "llm_used": False,
            "note": "R7 答辩复盘默认本地确定性规则；不调用 LLM、不上传资料",
        },
        "models": {
            "asr": engine.info.to_dict(),
            "vad": {"ready": engine.info.vad_ready},
            "tts": {
                "available": tts.available,
                "voices": [
                    {"id": v["id"], "name": v["name"], "style": v["style"]}
                    for v in VOICE_PROFILES.values()
                ],
                "engine": tts.engine_label if tts.available else "browser-fallback",
                "model": "vits-piper-zh_CN-xiao_ya-medium + vits-melo-tts-zh_en",
                "error": tts.error,
                "speculative_lane": bool(getattr(tts, "supports_speculative", lambda v: False)(settings.default_voice)),
                "cache": tts.cache_stats() if hasattr(tts, "cache_stats") else None,
            },
            "llm": llm.status(),
            "semantic": (app.state.semantic.status() if getattr(app.state, "semantic", None) is not None else {"enabled": False}),
            "speaker": (app.state.speaker.status() if getattr(app.state, "speaker", None) is not None else {"enabled": False, "available": False}),
            "features": {
                "second_pass_asr": bool(settings.asr_second_pass),
                "hotwords": bool(settings.hotwords_enabled),
                "semantic_fallback": bool(settings.semantic_enabled),
                "speaker_gate": bool(settings.speaker_enabled),
                "speaker_script_guard": bool(settings.speaker_require_script_match),
                "parallel_llm_tts": bool(settings.llm_parallel and settings.tts_speculative_lane),
                "tts_lookahead_cues": int(settings.tts_lookahead_cues),
                "partial_stability_frames": settings.asr_stable_frames,
            },
            "capabilities": probe_all(
                app.state.engine, app.state.tts,
                getattr(app.state, "semantic", None), getattr(app.state, "speaker", None),
            ),
        },
        "defaults": {
            "threshold": settings.default_threshold,
            "voice": settings.default_voice,
            "llm_mode": settings.default_llm_mode,
            "llm_timeout_ms": settings.ollama_timeout_ms,
            "speaker_enabled": bool(settings.speaker_enabled),
            "speaker_threshold": float(settings.speaker_threshold),
            "latency_budget_ms": 1500,
        },
        "commands": [
            {"id": "skip", "label": "跳过", "phrases": ["跳过", "下一段", "下一句"]},
            {"id": "restart", "label": "重来", "phrases": ["重来", "重讲", "重新开始"]},
            {"id": "stop", "label": "停", "phrases": ["停", "停下", "暂停"]},
        ],
    }


@app.get("/api/samples")
async def samples():
    return {"samples": sample_list()}


@app.post("/api/llm/refresh")
async def llm_refresh():
    await app.state.llm.refresh_status()
    if app.state.llm.ollama_ok and settings.llm_prewarm:
        asyncio.create_task(app.state.llm._prewarm())
    return {"llm": app.state.llm.status()}


# ------------------------------------------------------------------ 稿本 API
@app.get("/api/scripts")
async def list_scripts():
    return {"scripts": app.state.store.list_meta()}


@app.post("/api/scripts")
async def create_script(body: ScriptCreateBody):
    raw = (body.text or "").strip()
    title = (body.title or "").strip()
    scene = (body.scene or "自定义").strip() or "自定义"
    if not raw:
        raise HTTPException(status_code=400, detail="稿子内容不能为空")
    script = build_script(raw, title=title, scene=scene, source="custom")
    if not script.cues:
        raise HTTPException(status_code=400, detail="没有识别到可朗读的正文，请检查稿子内容")
    app.state.store.save(script)
    return {"script": script.to_dict()}


@app.get("/api/scripts/{script_id}")
async def get_script(script_id: str):
    script = resolve_script(script_id)
    if script is None:
        raise HTTPException(status_code=404, detail="稿子不存在")
    return {"script": script.to_dict()}


@app.put("/api/scripts/{script_id}")
async def update_script(script_id: str, body: ScriptUpdateBody):
    existing = app.state.store.get(script_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="稿子不存在或为内置示例，请另存为新稿")
    raw = body.text.strip() if body.text is not None else existing.raw_text
    title = body.title.strip() if body.title is not None else existing.title
    scene = body.scene.strip() if body.scene is not None else existing.scene
    if not raw:
        raise HTTPException(status_code=400, detail="稿子内容不能为空")
    script = build_script(raw, title=title or "未命名稿件", scene=scene or "自定义",
                          source=existing.source, script_id=script_id)
    if not script.cues:
        raise HTTPException(status_code=400, detail="没有识别到可朗读的正文")
    script.created_at = existing.created_at
    app.state.store.save(script)
    return {"script": script.to_dict()}


@app.delete("/api/scripts/{script_id}")
async def delete_script(script_id: str):
    ok = app.state.store.delete(script_id)
    if not ok:
        raise HTTPException(status_code=404, detail="稿子不存在或为内置示例")
    return {"ok": True}


# ------------------------------------------------------------------ 语音与音频
@app.post("/api/tts/prewarm")
async def tts_prewarm(body: PrewarmBody):
    script = resolve_script(body.script_id)
    if script is None:
        raise HTTPException(status_code=404, detail="稿子不存在")
    voice = body.voice if body.voice in VOICE_PROFILES else settings.default_voice
    prewarm_script_audio(script, voice, int(body.speed), limit=None)
    return {"ok": True, "queued": len(script.cues), "voice": voice}


@app.get("/api/tts/cue/{script_id}/{cue_index}")
async def tts_cue(script_id: str, cue_index: int, voice: Optional[str] = None, speed: int = 0):
    script = resolve_script(script_id)
    if script is None:
        raise HTTPException(status_code=404, detail="稿子不存在")
    if cue_index < 0 or cue_index >= len(script.cues):
        raise HTTPException(status_code=404, detail="句子不存在")
    v = voice if voice in VOICE_PROFILES else settings.default_voice
    text = script.cues[cue_index].text
    path = await app.state.tts.ensure_async(text, v, max(-1, min(1, int(speed))))
    if path is None or not Path(path).exists():
        raise HTTPException(status_code=503, detail="本地语音合成不可用，请使用浏览器语音兜底")
    return FileResponse(str(path), media_type="audio/wav", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/tts/preview")
async def tts_preview(voice: Optional[str] = None, speed: int = 0):
    v = voice if voice in VOICE_PROFILES else settings.default_voice
    text = "别紧张，下一句是：下面我将从研究背景开始汇报。"
    path = await app.state.tts.ensure_async(text, v, max(-1, min(1, int(speed))))
    if path is None:
        return {"ok": False, "audio_url": None, "error": "本地语音合成不可用"}
    return {"ok": True, "audio_url": app.state.tts.url_for(text, v, max(-1, min(1, int(speed)))), "text": text}


@app.get("/api/tts/cache")
async def tts_cache_stats():
    tts = app.state.tts
    stats = tts.cache_stats() if hasattr(tts, "cache_stats") else {"files": 0, "total_bytes": 0, "total_mb": 0.0, "max_files": 0, "max_mb": 0.0}
    return {"ok": True, "cache": stats}


@app.delete("/api/tts/cache")
@app.post("/api/tts/cache/clear")
async def tts_cache_clear():
    tts = app.state.tts
    if not hasattr(tts, "clear_cache"):
        return {"ok": True, "removed_files": 0, "freed_bytes": 0, "freed_mb": 0.0, "cache": {"files": 0, "total_bytes": 0, "total_mb": 0.0}}
    res = await asyncio.to_thread(tts.clear_cache)
    return {"ok": True, **res}


# ------------------------------------------------------------------ 声纹档案 API
@app.get("/api/speaker/profile")
async def speaker_profile_get():
    sp = getattr(app.state, "speaker", None)
    if sp is None:
        return {"ok": True, "available": False, "profile": {"has_profile": False, "updated_at": None, "duration_seconds": 0.0}}
    return {"ok": True, "available": bool(sp.available), "profile": sp.profile_info(), "speaker": sp.status()}


@app.post("/api/speaker/enroll")
async def speaker_profile_enroll(request: Request):
    sp = getattr(app.state, "speaker", None)
    if sp is None or not getattr(sp, "available", False):
        raise HTTPException(status_code=503, detail="本地声纹模型未就绪")
    body = await request.body()
    if not body or len(body) < 16000 * 2 * 0.8:
        raise HTTPException(status_code=400, detail="录制语音过短，请清晰朗读约 2–3 秒")
    if len(body) > 16000 * 2 * 12:
        body = body[: 16000 * 2 * 12]
    if len(body) % 2 == 1:
        body = body[:-1]
    samples = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0
    try:
        info = await asyncio.to_thread(sp.enroll_profile, samples)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"声纹提取失败：{exc}")
    return {"ok": True, "profile": info, "speaker": sp.status()}


@app.delete("/api/speaker/profile")
async def speaker_profile_clear():
    sp = getattr(app.state, "speaker", None)
    if sp is None:
        return {"ok": True, "profile": {"has_profile": False, "updated_at": None, "duration_seconds": 0.0}}
    info = await asyncio.to_thread(sp.clear_profile)
    return {"ok": True, "profile": info, "speaker": sp.status()}


@app.get("/api/audio/{key}.wav")
async def get_audio(key: str):
    if not AUDIO_KEY_RE.match(key):
        raise HTTPException(status_code=400, detail="非法音频标识")
    path = settings.data_dir / "audio" / f"{key}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="音频尚未生成")
    return FileResponse(str(path), media_type="audio/wav", headers={"Cache-Control": "public, max-age=86400"})


# ------------------------------------------------------------------ WebSocket 实时会话
@app.websocket("/ws/session")
async def ws_session(websocket: WebSocket, script_id: str = ""):
    script = resolve_script(script_id)
    if script is None:
        await websocket.close(code=4404, reason="script_not_found")
        return
    await websocket.accept()
    send_lock = asyncio.Lock()
    closed = {"v": False}

    async def send_json(payload: dict) -> None:
        if closed["v"]:
            raise RuntimeError("websocket closed")
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        async with send_lock:
            await websocket.send_text(text)

    session = CoachSession(
        script=script,
        send=send_json,
        engine=app.state.engine,
        tts=app.state.tts,
        llm=app.state.llm,
        semantic=getattr(app.state, "semantic", None),
        speaker=getattr(app.state, "speaker", None),
    )
    session.defense_mgr = getattr(app.state, "defense_mgr", None)
    session.start_ticker()
    session._schedule_lookahead(cue_index=0, force=True)
    try:
        await send_json(session.initial_state())
        while True:
            message = await websocket.receive()
            mtype = message.get("type")
            if mtype == "websocket.disconnect":
                break
            if mtype != "websocket.receive":
                continue
            if message.get("bytes") is not None:
                data = message["bytes"]
                if len(data) > 256 * 1024:
                    continue
                # 帧协议：4 字节大端序号 + PCM16（旧版 320 字节裸帧仍兼容，无序号跟踪）
                seq = None
                pcm = data
                if len(data) != 320:
                    try:
                        seq = int.from_bytes(data[:4], "big")
                        pcm = data[4:]
                    except Exception:
                        seq = None
                        pcm = data
                # 录音旁路：先于一切实时过滤（VAD/声纹/对齐/阶段）落盘
                recorder = getattr(session, "recorder", None)
                if recorder is not None:
                    try:
                        recorder.feed(pcm, seq)
                    except Exception:
                        pass
                await session.feed_audio(pcm)
                continue
            raw_text = message.get("text")
            if not raw_text:
                continue
            if len(raw_text) > 16384:
                continue
            try:
                data = json.loads(raw_text)
            except Exception:
                await send_json({"type": "error", "message": "消息格式错误"})
                continue
            if not isinstance(data, dict):
                continue
            await _dispatch_ws_message(session, data, send_json)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await send_json({"type": "error", "message": f"会话异常：{exc}"})
        except Exception:
            pass
    finally:
        # WS 断开：录音器保留已写数据并打时间轴标记（重连可续录）
        if session.defense_id:
            rec = app.state.recorders.get(session.defense_id)
            if rec is not None:
                try:
                    rec.mark_disconnect()
                except Exception:
                    pass
        closed["v"] = True
        session.close()


async def _handle_defense_session(session: CoachSession, data: dict, send_json) -> None:
    """defense_session{action:start|end, recording_enabled, consent_ok, session_id, title}"""
    action = data.get("action", "")
    mgr = app.state.defense_mgr
    if action == "start":
        # 隐私与授权：录音默认关闭，须 consent_ok + recording_enabled 才开启
        recording = bool(data.get("recording_enabled")) and bool(data.get("consent_ok"))
        sid = str(data.get("session_id") or new_session_id())
        existing = app.state.recorders.get(sid)
        if existing is not None:
            # 断线重连：复用录音器，续录；时间轴按已接收样本数续接
            session.defense_id = sid
            session.recorder = existing
            session.attach_defense(sid, mgr)
            rec_status = existing.status_dict()
            # 时间轴续接按"时间轴样本"（含缺号占位），不能按实际收到样本（会被缺号压缩）
            session.audio_offset_samples = rec_status.get("timeline_samples",
                                                          rec_status["received_samples"])
            existing.mark_reconnect()
            if session.phase not in ("presentation", "qa", "feedback"):
                await session.set_phase("presentation")
            await send_json({"type": "defense_state", "session_id": sid, "reconnected": True,
                             "recording_enabled": existing.enabled})
            return
        caps = probe_all(app.state.engine, app.state.tts,
                         getattr(app.state, "semantic", None), getattr(app.state, "speaker", None))
        mgr.create_session(
            sid,
            title=str(data.get("title") or session.script.title),
            script_id=session.script.id,
            script_version=str(getattr(session.script, "source", "")),
            script_hash=hashlib.sha1(session.script.raw_text.encode("utf-8")).hexdigest()[:16],
            model_config={"threshold": session.config.get("threshold"),
                          "voice": session.config.get("voice"),
                          "llm_mode": session.config.get("llm_mode")},
            capability_snapshot={k: v for k, v in caps.items() if k != "models"},
            recording_enabled=recording,
        )
        rec = SessionRecorder(sid, app.state.defense_mgr.data_root, enabled=recording)
        rec.start()
        app.state.recorders[sid] = rec
        session.defense_id = sid
        session.recorder = rec
        session.attach_defense(sid, mgr)
        session.phase = "preparation"          # Defense 流程的初始阶段
        await session.set_phase("presentation")
        await send_json({"type": "defense_state", "session_id": sid,
                         "recording_enabled": recording,
                         "recording_status": rec.status_dict()})
        return
    if action == "end":
        sid = session.defense_id
        if not sid:
            await send_json({"type": "defense_state", "ended": False, "error": "无进行中的答辩会话"})
            return
        await _end_defense(session, send_json)
        return
    await send_json({"type": "error", "message": f"未知 defense_session 动作：{action}"})


async def _end_defense(session: CoachSession, send_json) -> None:
    sid = session.defense_id
    mgr = app.state.defense_mgr
    if session.phase != "finished":
        await session.set_phase("finished")
    session._cancel_pending(emit=False)
    session._defense_event("defense_end", {"session_id": sid})
    rec = app.state.recorders.pop(sid, None)
    if rec is not None:
        rec_status = rec.finalize()
    else:
        rec_status = {"enabled": False, "status": "disabled"}
    duration_ms = session._audio_offset_ms()
    mgr.update_session(
        sid, ended_at=time.time(), duration_ms=duration_ms,
        session_status="completed" if rec_status.get("status") in ("completed", "disabled") else "interrupted",
        recording_status=str(rec_status.get("status", "disabled")),
        audio_manifest=json.dumps(rec_status, ensure_ascii=False))
    session.defense_id = None
    session.recorder = None
    await send_json({"type": "defense_state", "session_id": sid, "ended": True,
                     "duration_ms": duration_ms, "recording_status": rec_status,
                     "stats": session._stats_snapshot(session._now())})


# ------------------------------------------------------------------ Defense Session REST
@app.get("/api/defense/sessions")
async def defense_sessions():
    return {"sessions": app.state.defense_mgr.list_sessions()}


@app.get("/api/defense/sessions/{session_id}")
async def defense_session_detail(session_id: str):
    s = app.state.defense_mgr.get_session(session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"session": s,
            "phases": app.state.defense_mgr.list_phases(session_id),
            "segments": app.state.defense_mgr.list_segments(session_id)}


@app.get("/api/defense/sessions/{session_id}/events")
async def defense_session_events(session_id: str):
    if app.state.defense_mgr.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"events": app.state.defense_mgr.list_events(session_id)}


@app.get("/api/defense/sessions/{session_id}/audio")
async def defense_session_audio(session_id: str):
    rec = app.state.recorders.get(session_id)
    path = rec.wav_path() if rec is not None else None
    if path is None:
        p = app.state.defense_mgr.data_root / "defense" / session_id / "recording.wav"
        if p.exists():
            path = p
    if path is None:
        raise HTTPException(status_code=404, detail="录音不存在或尚未结束封尾")
    return FileResponse(str(path), media_type="audio/wav",
                        filename=f"{session_id}.wav")


@app.delete("/api/defense/sessions/{session_id}")
async def defense_session_delete(session_id: str, delete_audio: bool = False):
    rec = app.state.recorders.pop(session_id, None)
    if rec is not None:
        try:
            rec.abort()
        except Exception:
            pass
    try:
        app.state.offline.cancel_for_session(session_id)
    except Exception:
        pass
    ok = app.state.defense_mgr.delete_session(session_id, delete_audio=delete_audio)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True, "delete_audio": delete_audio}


# ------------------------------------------------------------------ Round 5 离线转写 REST
def _offline_http(exc: OfflineError) -> HTTPException:
    return HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message})


@app.get("/api/offline/capability")
async def offline_capability():
    return app.state.offline.capability()


@app.post("/api/offline/sessions/{session_id}/transcribe")
async def offline_transcribe(session_id: str, payload: dict = Body(default={})):
    try:
        return app.state.offline.start_transcribe(session_id, force_rerun=bool(payload.get("force_rerun")))
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/offline/sessions/{session_id}/jobs")
async def offline_session_jobs(session_id: str):
    if app.state.defense_mgr.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "会话不存在"})
    return {"session_id": session_id, "jobs": app.state.offline.list_jobs(session_id)}


@app.get("/api/offline/jobs/{job_id}")
async def offline_job_detail(job_id: str):
    job = app.state.offline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"code": "job_not_found", "message": "离线任务不存在"})
    return job


@app.post("/api/offline/jobs/{job_id}/cancel")
async def offline_job_cancel(job_id: str):
    try:
        return app.state.offline.cancel_job(job_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/jobs/{job_id}/retry")
async def offline_job_retry(job_id: str):
    try:
        return app.state.offline.retry_job(job_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/offline/sessions/{session_id}/transcript")
async def offline_session_transcript(session_id: str, run_id: str | None = None):
    try:
        return app.state.offline.get_session_transcript(session_id, run_id=run_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.patch("/api/offline/runs/{run_id}/segments/{segment_id}")
async def offline_edit_segment(run_id: str, segment_id: str, payload: dict = Body(...)):
    text = payload["text"] if "text" in payload else None
    cluster = payload["speaker_cluster"] if "speaker_cluster" in payload else None
    role = payload["role"] if "role" in payload else None
    try:
        return app.state.offline.edit_segment(run_id, segment_id, text=text, speaker_cluster=cluster, role=role)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/runs/{run_id}/segments/{segment_id}/undo")
async def offline_undo_segment(run_id: str, segment_id: str):
    try:
        return app.state.offline.undo_segment(run_id, segment_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.patch("/api/offline/runs/{run_id}/speakers/{cluster_id}")
async def offline_edit_speaker(run_id: str, cluster_id: str, payload: dict = Body(...)):
    name = payload["display_name"] if "display_name" in payload else None
    role = payload["role"] if "role" in payload else None
    merged = payload["merged_into"] if "merged_into" in payload else None
    try:
        return app.state.offline.update_speaker(run_id, cluster_id, display_name=name, role=role, merged_into=merged)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/runs/{run_id}/speakers/{cluster_id}/undo")
async def offline_undo_speaker(run_id: str, cluster_id: str):
    try:
        return app.state.offline.undo_speaker(run_id, cluster_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/offline/runs/{run_id}/export")
async def offline_export_run(run_id: str, format: str = "json"):
    try:
        name, mime, data = app.state.offline.export_run(run_id, format)
    except OfflineError as exc:
        raise _offline_http(exc)
    return Response(content=data, media_type=mime,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ------------------------------------------------------------------ Round 6 术语库与纠错建议 REST
@app.get("/api/stall/status")
async def stall_status():
    """Round 8 卡壳检测策略状态（默认 A 固定策略；B-E 需显式环境变量，可回滚）。"""
    info = stall_policy_info()
    info["experimental_switch"] = "EARWHISPER_STALL_POLICY"
    info["default_unchanged"] = info["name"] == "A"
    info["note"] = "默认保持现有固定阈值策略；自适应候选仅作实验选项，不自动切换默认。"
    return info


@app.get("/api/correction/status")
async def correction_status():
    off = getattr(app.state, "offline", None)
    if off is not None:
        return off.correction_status()
    return correction_env_config()


@app.get("/api/terms")
async def terms_list(include_disabled: bool = True):
    try:
        return app.state.offline.list_terms(include_disabled=include_disabled)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/terms/import")
async def terms_import(payload: dict = Body(...)):
    try:
        return app.state.offline.import_terms(payload)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/terms")
async def terms_add_manual(payload: dict = Body(...)):
    try:
        return app.state.offline.add_manual_term(payload)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.patch("/api/terms/{term_id}")
async def terms_update(term_id: str, payload: dict = Body(...)):
    try:
        return app.state.offline.update_term(term_id, payload)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.delete("/api/terms/{term_id}")
async def terms_delete(term_id: str):
    try:
        return app.state.offline.delete_term(term_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/runs/{run_id}/suggestions")
async def offline_generate_suggestions(run_id: str, payload: dict = Body(default={})):
    try:
        return app.state.offline.generate_suggestions(
            run_id, segment_id=payload.get("segment_id"), mode=payload.get("mode"))
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/offline/runs/{run_id}/suggestions")
async def offline_list_suggestions(run_id: str, segment_id: str | None = None):
    try:
        return app.state.offline.list_suggestions(run_id, segment_id=segment_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/suggestions/{suggestion_id}/accept")
async def offline_accept_suggestion(suggestion_id: str, payload: dict = Body(default={})):
    try:
        return app.state.offline.accept_suggestion(
            suggestion_id, confirm_fact_change=bool((payload or {}).get("confirm_fact_change")))
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/suggestions/{suggestion_id}/reject")
async def offline_reject_suggestion(suggestion_id: str):
    try:
        return app.state.offline.reject_suggestion(suggestion_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/offline/suggestions/{suggestion_id}/undo")
async def offline_undo_suggestion(suggestion_id: str):
    try:
        return app.state.offline.undo_suggestion(suggestion_id)
    except OfflineError as exc:
        raise _offline_http(exc)


# ------------------------------------------------------------------ Round 7 答辩复盘 REST
@app.get("/api/review/status")
async def review_status():
    off = getattr(app.state, "offline", None)
    if off is not None and hasattr(off, "review_status"):
        return off.review_status()
    return {"enabled": False, "algorithm": "deterministic_rules_v1", "llm_used": False}


@app.post("/api/offline/runs/{run_id}/review")
async def offline_generate_review(run_id: str, payload: dict = Body(default={})):
    try:
        return app.state.offline.generate_review(run_id, force_rerun=bool((payload or {}).get("force_rerun")))
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/offline/runs/{run_id}/review")
async def offline_get_review(run_id: str, review_run_id: str | None = None):
    try:
        return app.state.offline.get_review(run_id, review_run_id=review_run_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/offline/runs/{run_id}/reviews")
async def offline_list_reviews(run_id: str):
    try:
        return app.state.offline.list_reviews(run_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/review/runs/{review_run_id}")
async def review_get_by_id(review_run_id: str):
    try:
        return app.state.offline.get_review_by_id(review_run_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.patch("/api/review/runs/{review_run_id}/items/{item_id}")
async def review_update_item(review_run_id: str, item_id: str, payload: dict = Body(...)):
    try:
        return app.state.offline.update_review_item(item_id, payload, review_run_id=review_run_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.post("/api/review/runs/{review_run_id}/items/{item_id}/undo")
async def review_undo_item(review_run_id: str, item_id: str):
    try:
        return app.state.offline.undo_review_item(item_id, review_run_id=review_run_id)
    except OfflineError as exc:
        raise _offline_http(exc)


@app.get("/api/review/runs/{review_run_id}/export")
async def review_export(review_run_id: str, format: str = "json"):
    try:
        name, mime, data = app.state.offline.export_review(review_run_id, format)
    except OfflineError as exc:
        raise _offline_http(exc)
    return Response(content=data, media_type=mime,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


async def _dispatch_ws_message(session: CoachSession, data: dict, send_json) -> None:
    mtype = data.get("type")
    if mtype == "debug_barge_trace":
        action = str(data.get("action", "get"))
        if action == "start":
            session._barge_trace.clear()
            session._barge_trace_enabled = True
            await send_json({"type": "barge_trace", "ok": True, "action": "start"})
        elif action == "stop":
            trace = list(session._barge_trace)
            session._barge_trace_enabled = False
            await send_json({"type": "barge_trace", "ok": True, "action": "stop", "trace": trace})
        else:
            await send_json({"type": "barge_trace", "ok": True, "action": "get",
                             "trace": list(session._barge_trace)})
        return
    if mtype == "ping":
        await send_json({"type": "pong", "t": int(time.time() * 1000),
                         "stats": session._stats_snapshot(session._now())})
        return
    if mtype == "defense_session":
        await _handle_defense_session(session, data, send_json)
        return
    if mtype == "phase":
        await session.set_phase(str(data.get("phase", "")))
        return
    if mtype in ("play_started", "play_done", "play_cancelled", "play_error"):
        await session.on_play_event(mtype, str(data.get("whisper_id", "")))
        return
    if mtype == "recording_toggle":
        rec = getattr(session, "recorder", None)
        enabled = bool(data.get("enabled"))
        if rec is not None:
            rec.enabled = enabled
        if session.defense_id:
            app.state.defense_mgr.update_session(
                session.defense_id,
                recording_status="recording" if enabled else "disabled")
        await send_json({"type": "defense_state", "recording_enabled": enabled})
        return
    if mtype == "start":
        if data.get("config"):
            session._merge_config(data["config"])
        await session.start()
        return
    if mtype == "pause":
        await session.pause()
        return
    if mtype == "resume":
        await session.resume()
        return
    if mtype == "stop":
        await session.stop()
        return
    if mtype == "config":
        await session.set_config(data.get("config") if isinstance(data.get("config"), dict) else data)
        return
    if mtype == "hold":
        await session.set_hold(bool(data.get("on")))
        return
    if mtype == "speaker_reset":
        await session.reset_speaker(use_saved_profile=bool(data.get("use_saved_profile", True)))
        return
    if mtype == "sim":
        await session.sim_text(str(data.get("text", "")), bool(data.get("final", True)))
        if data.get("settle"):
            session.sim_settle()
        return
    if mtype == "settle":
        session.sim_settle()
        return
    if mtype in ("skip", "restart", "prev", "next", "seek", "control"):
        action = data.get("action") if mtype == "control" else mtype
        if action == "skip":
            await session.skip_cue()
        elif action == "restart":
            await session.restart_cue()
        elif action == "prev":
            await session.step_cue(-1)
        elif action == "next":
            await session.step_cue(1)
        elif action == "seek":
            await session.seek_cue(int(data.get("cue", 0)), int(data.get("offset", 0)))
        elif action == "pause":
            await session.pause()
        elif action == "resume":
            await session.resume()
        elif action == "stop":
            await session.stop()
        elif action == "start":
            await session.start()
        else:
            await send_json({"type": "error", "message": f"未知控制指令：{action}"})
        return
    await send_json({"type": "error", "message": f"未知消息类型：{mtype}"})


# ------------------------------------------------------------------ 静态资源
_DIST = settings.frontend_dist
if (_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str, request: Request):
    if full_path.startswith("api/") or full_path.startswith("ws/"):
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    dist = settings.frontend_dist
    if full_path:
        candidate = (dist / full_path).resolve()
        try:
            candidate.relative_to(dist.resolve())
        except ValueError:
            candidate = None
        if candidate and candidate.is_file():
            return FileResponse(str(candidate))
    index = dist / "index.html"
    if index.exists():
        return FileResponse(str(index), media_type="text/html", headers={"Cache-Control": "no-cache"})
    return JSONResponse(
        {
            "ok": True,
            "message": "前端尚未构建：请在 frontend/ 执行 npm install && npm run build，或访问 Vite 开发端口。",
        },
        status_code=200,
    )
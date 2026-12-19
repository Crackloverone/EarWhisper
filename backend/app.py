"""耳语提词 FastAPI 后端：稿本 API、音频缓存、WebSocket 实时提词会话、静态前端。"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .asr import get_engine
from .config import VOICE_PROFILES, settings
from .hotwords import build_hotword_bias
from .lang import is_english_dominant
from .llm import get_llm
from .nli import get_nli
from .script_model import SAMPLE_SCRIPTS, build_script
from .semantic import get_semantic
from .speaker import get_speaker
from .session import CoachSession
from .storage import ScriptStore, sample_list
from .tts import get_tts

AUDIO_KEY_RE = re.compile(r"^[a-f0-9]{8,40}$")


class ScriptCreateBody(BaseModel):
    title: str = Field(default="", max_length=120)
    text: str = Field(min_length=1, max_length=20000)
    scene: str = Field(default="自定义", max_length=20)
    cue_segments: Optional[list[str]] = Field(default=None, max_length=500)


class ScriptUpdateBody(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)
    text: Optional[str] = Field(default=None, max_length=20000)
    scene: Optional[str] = Field(default=None, max_length=20)


class PrewarmBody(BaseModel):
    script_id: str
    voice: Optional[str] = None
    speed: int = 0


class SemanticLabBody(BaseModel):
    current_sentence: str = Field(min_length=2, max_length=500)
    spoken_text: str = Field(min_length=2, max_length=500)
    next_sentences: list[str] = Field(default_factory=list, max_length=3)


class SemanticLabJudgeBody(BaseModel):
    current_sentence: str = Field(min_length=2, max_length=500)
    spoken_text: str = Field(min_length=2, max_length=500)
    provider: str = Field(default="auto", pattern="^(auto|ollama|api)$")
    timeout_ms: int = Field(default=5000, ge=500, le=30000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = ScriptStore()
    app.state.engine = get_engine()
    app.state.tts = get_tts()
    app.state.llm = get_llm()
    app.state.semantic = get_semantic() if settings.semantic_enabled else None
    app.state.nli = get_nli()
    app.state.speaker = get_speaker() if settings.speaker_enabled else None
    app.state.started_at = time.time()
    try:
        await app.state.llm.startup()
    except Exception:
        pass
    def _warm_text_models():
        if app.state.semantic is not None:
            try:
                app.state.semantic.ensure_loaded()
            except Exception:
                pass
        try:
            app.state.nli.ensure_loaded()
        except Exception:
            pass

    threading.Thread(target=_warm_text_models, daemon=True, name="text-models-load").start()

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
        # 英文音色预热：英文稿/双语稿首句提词也能直接命中缓存
        try:
            if "en_lessac" in (app.state.tts.voices or []):
                app.state.tts.ensure("Good morning everyone.", "en_lessac", 0, timeout=30.0, lane="main")
        except Exception:
            pass

    threading.Thread(target=_warm_tts, daemon=True, name="tts-warmup").start()

    # 后台预加载双语流式 ASR（仅当本地模型存在；约 1.8s，不阻塞启动）
    def _warm_bilingual_asr():
        eng = app.state.engine
        try:
            if not getattr(eng, "_bilingual_checked", True):
                eng._load_bilingual_recognizer()
        except Exception:
            pass

    if settings.asr_bilingual_enabled and Path(settings.asr_bilingual_dir).exists():
        threading.Thread(target=_warm_bilingual_asr, daemon=True, name="bilingual-asr-warmup").start()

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


def cue_voice(tts, text: str, base_voice: str) -> str:
    """双语稿本按句选音色：英文句优先 en_lessac，其次 MeloTTS xiaoyu，中文句沿用所选音色。"""
    if not settings.bilingual_auto_voice:
        return base_voice
    if not is_english_dominant(text or ""):
        return base_voice
    available = list(getattr(tts, "voices", []) or [])
    en_voice = next((v for v in available if str(v).startswith("en_")), None)
    if en_voice:
        return en_voice
    if "xiaoyu" in available:
        return "xiaoyu"
    return base_voice


def prewarm_script_audio(script, voice: str, speed: int = 0, limit: Optional[int] = None) -> None:
    tts = app.state.tts
    if not tts.available:
        return
    jobs = [(c.text, cue_voice(tts, c.text, voice)) for c in script.cues]
    if limit:
        jobs = jobs[:limit]

    def run():
        for text, v in jobs:
            try:
                tts.ensure(text, v, speed, timeout=15.0, priority=1)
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
        "models": {
            "asr": engine.info.to_dict(),
            "vad": {"ready": engine.info.vad_ready},
            "tts": {
                "available": tts.available,
                "voices": [
                    {"id": v["id"], "name": v["name"], "style": v["style"]}
                    for v in VOICE_PROFILES.values()
                    if (not tts.available) or (v["id"] in (tts.voices or []))
                ],
                "bilingual_auto_voice": bool(settings.bilingual_auto_voice),
                "engine": tts.engine_label if tts.available else "browser-fallback",
                "model": "vits-piper-zh_CN-xiao_ya-medium + vits-melo-tts-zh_en + vits-piper-en_US-lessac-medium",
                "error": tts.error,
                "speculative_lane": bool(getattr(tts, "supports_speculative", lambda v: False)(settings.default_voice)),
                "cache": tts.cache_stats() if hasattr(tts, "cache_stats") else None,
            },
            "llm": llm.status(),
            "semantic": (app.state.semantic.status() if getattr(app.state, "semantic", None) is not None else {"enabled": False}),
            "nli": (app.state.nli.status() if getattr(app.state, "nli", None) is not None else {"available": False}),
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
                "bilingual_script": bool(settings.asr_bilingual_enabled),
                "bilingual_ensemble": bool(settings.asr_ensemble_enabled),
                "bilingual_auto_voice": bool(settings.bilingual_auto_voice),
                "hint_mode": "resume_stop|fixed",
                "fixed_hint_chars": True,
            },
        },
        "defaults": {
            "threshold": settings.default_threshold,
            "voice": settings.default_voice,
            "llm_mode": settings.default_llm_mode,
            "hint_mode": settings.default_hint_mode if settings.default_hint_mode in ("resume_stop", "fixed") else "resume_stop",
            "hint_chars": max(4, min(30, int(settings.default_hint_chars))),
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


@app.post("/api/semantic-lab/score")
async def semantic_lab_score(body: SemanticLabBody):
    matcher = getattr(app.state, "semantic", None)
    if matcher is None or not settings.semantic_enabled:
        raise HTTPException(status_code=503, detail="语义判断功能未启用")
    candidates = [body.current_sentence.strip(), *(text.strip() for text in body.next_sentences if text.strip())]
    if any(len(text) < 2 for text in candidates):
        raise HTTPException(status_code=400, detail="每个候选句至少需要 2 个字符")
    started = time.perf_counter()
    try:
        scores = await asyncio.to_thread(matcher.score_texts, body.spoken_text.strip(), candidates)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"语义模型计算失败：{exc}") from exc
    if len(scores) != len(candidates):
        status = matcher.status() if hasattr(matcher, "status") else {}
        raise HTTPException(status_code=503, detail=status.get("error") or "语义模型尚未就绪")
    nli = getattr(app.state, "nli", None)
    nli_result = None
    nli_error = ""
    if nli is not None:
        try:
            nli_result = await asyncio.to_thread(
                nli.score_pair, body.current_sentence.strip(), body.spoken_text.strip()
            )
        except Exception as exc:
            nli_error = str(exc)
    return {
        "scores": [{"role": "current" if index == 0 else "next", "text": text, "score": round(float(scores[index]), 4)}
                   for index, text in enumerate(candidates)],
        "nli": nli_result,
        "nli_error": nli_error,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "model": matcher.status().get("model", "local semantic model") if hasattr(matcher, "status") else "local semantic model",
    }


@app.post("/api/semantic-lab/judge")
async def semantic_lab_judge(body: SemanticLabJudgeBody):
    llm = getattr(app.state, "llm", None)
    if llm is None:
        raise HTTPException(status_code=503, detail="LLM 服务不可用")
    try:
        return await llm.judge_cue_completion(
            body.current_sentence, body.spoken_text, body.provider, body.timeout_ms
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="LLM 判断超时，请提高超时预算或使用更快的模型") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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
    try:
        script = build_script(raw, title=title, scene=scene, source="custom",
                              cue_segments=body.cue_segments)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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
    if not voice:
        v = cue_voice(app.state.tts, text, v)
    path = await app.state.tts.ensure_async(text, v, max(-1, min(1, int(speed))))
    if path is None or not Path(path).exists():
        raise HTTPException(status_code=503, detail="本地语音合成不可用，请使用浏览器语音兜底")
    return FileResponse(str(path), media_type="audio/wav", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/tts/preview")
async def tts_preview(voice: Optional[str] = None, speed: int = 0):
    v = voice if voice in VOICE_PROFILES else settings.default_voice
    text = "别紧张，下一句是：下面我将从研究背景开始汇报。"
    if v == "en_lessac":
        text = "Take a breath. Next sentence: our system listens to the speaker and whispers only when they pause."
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
    # 双语/英文稿：确保双语流式模型已加载（通常启动后台预热已完成）
    if getattr(script, "language", "zh") != "zh":
        eng = app.state.engine
        if not getattr(eng, "_bilingual_checked", True) and hasattr(eng, "_load_bilingual_recognizer"):
            try:
                await asyncio.to_thread(eng._load_bilingual_recognizer)
            except Exception:
                pass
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
        nli=getattr(app.state, "nli", None),
        speaker=getattr(app.state, "speaker", None),
    )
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
                await session.feed_audio(data)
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
        closed["v"] = True
        session.close()


async def _dispatch_ws_message(session: CoachSession, data: dict, send_json) -> None:
    mtype = data.get("type")
    if mtype == "ping":
        await send_json({"type": "pong", "t": int(time.time() * 1000)})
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

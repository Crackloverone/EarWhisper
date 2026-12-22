"""耳语提词 FastAPI 后端：稿本 API、音频缓存、WebSocket 实时提词会话、静态前端。"""
from __future__ import annotations

import asyncio
import hashlib
import json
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
from .config import VOICE_PROFILES, settings
from .defense import get_defense_manager, new_session_id
from .defense_flow import detect_auto_qa
from .defense_minutes import generate_minutes, load_minutes
from .hotwords import build_hotword_bias
from .lang import is_english_dominant
from .llm import get_llm
from .offline import OfflineError, OfflineManager
from .qa_assist import QAAssistant
from .recorder import SessionRecorder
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = ScriptStore()
    app.state.engine = get_engine()
    app.state.tts = get_tts()
    app.state.llm = get_llm()
    app.state.semantic = get_semantic() if settings.semantic_enabled else None
    app.state.speaker = get_speaker() if settings.speaker_enabled else None
    app.state.started_at = time.time()
    # 答辩模式：本地 SQLite 答辩会话 + 录音器注册表 + 离线转写/复盘任务队列
    app.state.defense_mgr = get_defense_manager()
    app.state.recorders = {}

    def _offline_realtime_active() -> bool:
        for rec in (getattr(app.state, "recorders", {}) or {}).values():
            if getattr(rec, "status", "") in ("recording", "finalizing"):
                return True
        return False

    app.state.offline = OfflineManager(
        app.state.defense_mgr, realtime_active_fn=_offline_realtime_active,
        speaker_threshold=0.55,
    )
    try:
        app.state.offline.start()
    except Exception:
        pass
    try:
        await app.state.llm.startup()
    except Exception:
        pass
    if app.state.semantic is not None:
        try:
            threading.Thread(target=app.state.semantic.ensure_loaded, daemon=True, name="semantic-load").start()

            def _warm_multilingual():
                warm = getattr(app.state.semantic, "warm_multilingual", None)
                if callable(warm):
                    try:
                        warm()
                    except Exception:
                        pass

            threading.Thread(target=_warm_multilingual, daemon=True, name="semantic-multi-load").start()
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
        # 英文音色预热：英文稿/双语稿首句提词也能直接命中缓存
        try:
            if "en_lessac" in (app.state.tts.voices or []):
                app.state.tts.ensure("Good morning everyone.", "en_lessac", 0, timeout=30.0, lane="main")
                # 倒计时播报预热：英文数字与 Start 使用低优先级，避免抢占实时耳语
                for num in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "Start"]:
                    try:
                        app.state.tts.ensure(num, "en_lessac", 0, timeout=30.0, lane="main", priority=3)
                    except Exception:
                        pass
        except Exception:
            pass
        # 中文倒计时数字与“开始”预热，避免首次倒计时逐字现合成造成延迟或错位
        try:
            if voice != "en_lessac":
                zh_cues = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "开始"]
                for cue in zh_cues:
                    try:
                        app.state.tts.ensure(cue, voice, 0, timeout=30.0, lane="main", priority=3)
                    except Exception:
                        pass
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
        off = getattr(app.state, "offline", None)
        if off is not None:
            off.stop(timeout=3.0)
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
                "phonetic_match": True,
                "asr_hotwords_decode": bool(settings.asr_hotwords_decode),
                "semantic_multilingual": bool(settings.semantic_enabled),
                "speaker_lang_adapt": True,
                "intra_sentence_bilingual_tts": True,
                "audio_chunk_ms": 40,
                "alt_engine_on_demand": bool(settings.asr_ensemble_enabled),
                "latency_dashboard": True,
                "hint_mode": "resume_stop|fixed|next_words|word_by_word|adaptive",
                "fixed_hint_chars": True,
                "keyboard_shortcuts": True,
                "recite_mode": True,
                "recite_hint_stages": "first_3|more_8|full_sentence",
                "voice_assistant": True,
                "wake_word": "小爱同学",
                "assistant_commands": "restart_all|restart_cue|seek_from|skip|prev|hint|pause|resume",
                "defense_mode": True,
                "defense_recording": True,
                "offline_review": True,
                "defense_minutes_llm": True,
                "defense_minutes_llm_available": bool(getattr(llm, "ollama_ok", False) or getattr(llm, "api_ok", False)),
                "qa_assist": bool(settings.qa_assist_enabled),
                "qa_assist_llm": bool(settings.qa_assist_llm),
                "qa_assist_llm_fallback": bool(getattr(settings, "qa_assist_llm_fallback", True)),
                "qa_assist_question_types": "stress|experiment|innovation|concept|method|workload|limitation|general",
            },
        },
        "defaults": {
            "threshold": settings.default_threshold,
            "voice": settings.default_voice,
            "llm_mode": settings.default_llm_mode,
            "hint_mode": settings.default_hint_mode if settings.default_hint_mode in (
                "resume_stop", "fixed", "next_words", "word_by_word", "adaptive") else "resume_stop",
            "hint_chars": max(4, min(30, int(settings.default_hint_chars))),
            "scene_mode": settings.default_scene_mode if settings.default_scene_mode in ("speech", "defense", "recite") else "speech",
            "llm_timeout_ms": settings.ollama_timeout_ms,
            "speaker_enabled": bool(settings.speaker_enabled),
            "speaker_threshold": float(settings.speaker_threshold),
            "speaker_threshold_en": float(settings.speaker_threshold_en),
            "latency_budget_ms": 1500,
        },
        "commands": [
            {"id": "skip", "label": "跳过", "phrases": ["跳过", "下一段", "下一句"]},
            {"id": "restart", "label": "重来", "phrases": ["重来", "重讲", "重新开始"]},
            {"id": "stop", "label": "停", "phrases": ["停", "停下", "暂停"]},
            {"id": "wake_restart_all", "label": "小爱同学，重新开始", "phrases": ["小爱同学，重新开始", "小爱同学，从头开始", "小爱同学，回到开头"]},
            {"id": "wake_seek", "label": "小爱同学，从XXX开始", "phrases": ["小爱同学，从第二段开始", "小爱同学，从春天来了开始"]},
            {"id": "wake_skip", "label": "小爱同学，下一句", "phrases": ["小爱同学，跳过", "小爱同学，下一句", "小爱同学，上一句"]},
            {"id": "wake_hint", "label": "小爱同学，提示一下", "phrases": ["小爱同学，提示一下", "小爱同学，提醒我"]},
            {"id": "wake_pause", "label": "小爱同学，暂停", "phrases": ["小爱同学，暂停", "小爱同学，停"]},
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


@app.get("/api/tts/say")
async def tts_say(text: str = "", voice: Optional[str] = None, speed: int = 0, priority: int = 0):
    """通用短句合成（倒计时数字播报等），复用本地 TTS 缓存；倒计时当前拍可传低数值高优先级。"""
    clean = " ".join(str(text or "").split())[:80]
    if not clean:
        raise HTTPException(status_code=400, detail="text 不能为空")
    v = voice if voice in VOICE_PROFILES else settings.default_voice
    spd = max(-1, min(1, int(speed)))
    prio = max(-5, min(3, int(priority)))
    path = await app.state.tts.ensure_async(clean, v, spd, priority=prio)
    if path is None:
        return {"ok": False, "audio_url": None, "error": "本地语音合成不可用"}
    return {"ok": True, "audio_url": app.state.tts.url_for(clean, v, spd), "text": clean}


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
def _parse_pcm_frame(data: bytes):
    """兼容裸 PCM 与 4 字节序号帧；40ms 裸 PCM=1280 字节，旧 20ms=320 字节。"""
    if len(data) == 320 or len(data) == 1280:
        return data, None
    if len(data) > 4 and (len(data) - 4) % 2 == 0:
        return data[4:], int.from_bytes(data[:4], "big")
    return data, None


PRESENTER_VOICEPRINT_MIN_SAMPLES = int(16000 * 1.2)
PRESENTER_VOICEPRINT_STEP_SAMPLES = int(16000 * 2.0)
PRESENTER_VOICEPRINT_PRE_SAMPLES = int(16000 * 4.0)
PRESENTER_VOICEPRINT_TOTAL_MS_BASE = 1000.0 / 16000.0


def _presenter_voiceprint_payload(dim: int, samples_ms: int, updates: int = 1) -> dict:
    return {"locked": True, "source": "presentation_voiceprint", "dim": int(dim),
            "samples_ms": int(samples_ms), "label": "主讲人", "role": "student",
            "progressive": True, "updates": int(updates)}


def _normalize_embedding(vec):
    try:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8 or arr.size < 32:
            return None
        return arr / norm
    except Exception:
        return None


def _blend_presenter_embedding(old_vec, old_samples: int, new_vec, new_samples: int):
    """逐步建模：把新一段汇报语音的声纹按样本权重平滑并入已有主讲人声纹。"""
    old = _normalize_embedding(old_vec) if old_vec is not None else None
    new = _normalize_embedding(new_vec)
    if new is None:
        return old
    if old is None:
        return new
    total = max(1, int(old_samples) + int(new_samples))
    w = float(new_samples) / float(total)
    w = max(0.10, min(0.35, w))
    merged = old * (1.0 - w) + new * w
    norm = float(np.linalg.norm(merged))
    return merged / norm if norm > 1e-8 else new


async def _store_presenter_embedding(defense_ctx: dict, emb, samples_count: int, send_json, *,
                                     incremental: bool = False, notify: bool = True) -> bool:
    """保存/渐进更新汇报阶段采集到的主讲人声纹（内存 + 会话 model_config 持久化）。"""
    new_norm = _normalize_embedding(emb)
    if new_norm is None:
        return False
    old_vec = defense_ctx.get("presenter_embedding") if incremental else None
    old_samples = int(defense_ctx.get("presenter_total_samples") or 0) if old_vec is not None else 0
    if old_vec is not None:
        merged = _blend_presenter_embedding(old_vec, old_samples, new_norm, int(samples_count))
        if merged is None:
            return False
        total_samples = old_samples + int(samples_count)
        updates = int((defense_ctx.get("presenter_meta") or {}).get("updates") or 1) + 1
    else:
        merged = new_norm
        total_samples = int(samples_count)
        updates = 1
    vec = [round(float(x), 6) for x in merged.tolist()]
    samples_ms = int(round(float(total_samples) * PRESENTER_VOICEPRINT_TOTAL_MS_BASE))
    meta = _presenter_voiceprint_payload(merged.size, samples_ms, updates)
    defense_ctx["presenter_embedding"] = vec
    defense_ctx["presenter_meta"] = meta
    qa = defense_ctx.get("qa_assist")
    if qa is not None:
        try:
            qa.set_presenter_embedding(vec)
        except Exception:
            pass
    defense_ctx["presenter_total_samples"] = total_samples
    defense_ctx["presenter_updates"] = updates
    defense_ctx["presenter_chunks"] = []
    defense_ctx["presenter_window_n"] = 0
    defense_ctx["presenter_samples_n"] = 0
    defense_ctx["pre_chunks"] = []
    defense_ctx["pre_samples_n"] = 0
    sid = defense_ctx.get("sid")
    if sid:
        try:
            app.state.defense_mgr.update_model_config(
                sid, {"presenter_embedding": vec, "presenter_threshold": 0.42,
                      "presenter": meta, "presenter_progressive": True})
        except Exception:
            pass
    if notify:
        try:
            await send_json({"type": "defense_state", "session_id": sid,
                             "phase": defense_ctx.get("phase") or "presentation",
                             "active": True, "presenter_voiceprint": meta,
                             "message": "已开始建立汇报主讲人声纹，答辩环节将自动确认主讲人为学生并区分评委"})
        except Exception:
            pass
    return True


async def _lock_presenter_embedding(defense_ctx: dict, samples: np.ndarray, send_json, *,
                                    incremental: bool = False, notify: bool = True) -> bool:
    if defense_ctx.get("presenter_locking"):
        return False
    sp = getattr(app.state, "speaker", None)
    if sp is None or not getattr(sp, "available", False):
        return False
    defense_ctx["presenter_locking"] = True
    try:
        emb = await asyncio.to_thread(sp.embed, np.asarray(samples, dtype=np.float32).reshape(-1))
    except Exception:
        emb = None
    finally:
        defense_ctx["presenter_locking"] = False
    if emb is None:
        defense_ctx["presenter_chunks"] = []
        defense_ctx["presenter_window_n"] = 0
        defense_ctx["presenter_samples_n"] = 0
        if defense_ctx.get("presenter_embedding") is None:
            defense_ctx["pre_chunks"] = []
            defense_ctx["pre_samples_n"] = 0
        return False
    use_incremental = bool(incremental and defense_ctx.get("presenter_embedding") is not None)
    return await _store_presenter_embedding(
        defense_ctx, emb, int(np.asarray(samples).size), send_json,
        incremental=use_incremental, notify=bool(notify and not use_incremental))


def _collect_presenter_audio(defense_ctx: dict, pcm: bytes, session) -> Optional[np.ndarray]:
    """汇报阶段持续采集主讲人语音：先建立声纹，之后每积累一段语音就渐进更新。"""
    if defense_ctx.get("presenter_locking"):
        return None
    sp = getattr(app.state, "speaker", None)
    if sp is None or not getattr(sp, "available", False):
        return None
    if not pcm:
        return None
    if len(pcm) % 2:
        pcm = pcm[:-1]
    try:
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    except Exception:
        return None
    if arr.size < 160:
        return None
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < 0.006:
        return None
    aligned = False
    try:
        aligned = session is not None and int(getattr(session.aligner, "pos", 0)) >= 4
    except Exception:
        aligned = False
    cap = int(16000 * 3.2)
    has_embedding = defense_ctx.get("presenter_embedding") is not None
    if aligned and not defense_ctx.get("align_seen"):
        defense_ctx["align_seen"] = True
        defense_ctx["presenter_chunks"] = []
        defense_ctx["presenter_window_n"] = 0
        defense_ctx["presenter_samples_n"] = 0
    if aligned or defense_ctx.get("align_seen"):
        chunks = defense_ctx.setdefault("presenter_chunks", [])
        chunks.append(arr.copy())
        total = int(defense_ctx.get("presenter_window_n") or 0) + int(arr.size)
        while len(chunks) > 1 and total > cap:
            total -= int(chunks.pop(0).size)
        defense_ctx["presenter_window_n"] = total
        defense_ctx["presenter_samples_n"] = total
        target = PRESENTER_VOICEPRINT_STEP_SAMPLES if has_embedding else PRESENTER_VOICEPRINT_MIN_SAMPLES
        if total >= target:
            return np.concatenate(chunks)
        return None
    # 兜底：若一直未对齐（例如未启用声纹门控/稿本为空），积累 4 秒有声帧后先建立主讲人声纹
    pre = defense_ctx.setdefault("pre_chunks", [])
    pre.append(arr.copy())
    total = int(defense_ctx.get("pre_samples_n") or 0) + int(arr.size)
    while len(pre) > 1 and total > int(16000 * 4.5):
        total -= int(pre.pop(0).size)
    defense_ctx["pre_samples_n"] = total
    if total >= PRESENTER_VOICEPRINT_PRE_SAMPLES:
        return np.concatenate(pre)
    return None


def _defense_offset_ms(defense_ctx: dict) -> int:
    rec = defense_ctx.get("recorder")
    if rec is None:
        return 0
    try:
        return int(round(rec.timeline_samples() * 1000.0 / 16000))
    except Exception:
        return 0


async def _apply_defense_phase(defense_ctx: dict, phase: str, send_json, *,
                                auto: bool = False, reason: str = "", detail: str = "") -> None:
    """切换答辩阶段（汇报/提问/点评/结束）；自动切换时暂停提词耳语并通知前端。"""
    if not defense_ctx.get("active"):
        return
    prev = defense_ctx.get("phase") or "presentation"
    defense_ctx["phase"] = phase
    sid = defense_ctx.get("sid")
    rec = defense_ctx.get("recorder")
    offset_ms = _defense_offset_ms(defense_ctx)
    if sid and (auto or prev != phase):
        try:
            app.state.defense_mgr.record_phase(sid, phase, offset_ms)
            app.state.defense_mgr.record_event(
                sid, "phase_auto" if auto else "phase_change", offset_ms,
                source="auto" if auto else "client",
                payload={"phase": phase, "previous": prev, "auto": bool(auto),
                         "reason": reason, "detail": detail})
        except Exception:
            pass
    sess = defense_ctx.get("session")
    if sess is not None and phase != "presentation":
        try:
            if not getattr(sess, "finished", False) and not getattr(sess, "paused", False):
                await sess.pause()
        except Exception:
            pass
    # 答辩问答助听只在 qa 阶段激活；其他阶段立即关闭并清空未完成转写
    qa = defense_ctx.get("qa_assist")
    if qa is not None:
        try:
            if phase == "qa" and bool(getattr(settings, "qa_assist_enabled", True)):
                qa.set_presenter_embedding(defense_ctx.get("presenter_embedding"))
                qa.set_active(True)
            else:
                qa.set_active(False)
        except Exception:
            pass
    msg = {"type": "defense_state", "session_id": sid, "phase": phase, "active": True,
           "previous_phase": prev, "auto": bool(auto), "reason": reason}
    if auto:
        if reason == "end_phrase":
            phrase = detail or "汇报结束"
            msg["message"] = f"识别到结束语「{phrase}」，已自动进入答辩提问环节"
            defense_ctx["last_auto_reason"] = f"end_phrase:{phrase}"
        else:
            msg["message"] = "演讲稿已讲到结尾，已自动进入答辩提问环节"
            defense_ctx["last_auto_reason"] = "script_finished"
        if defense_ctx.get("presenter_meta"):
            msg["presenter_voiceprint"] = defense_ctx["presenter_meta"]
    try:
        await send_json(msg)
    except Exception:
        pass


async def _defense_auto_advance(defense_ctx: dict, payload: dict, send_json) -> None:
    if not defense_ctx.get("active") or defense_ctx.get("phase") != "presentation":
        return
    if defense_ctx.get("auto_phase_lock"):
        return
    info = detect_auto_qa(payload)
    if not info:
        return
    defense_ctx["auto_phase_lock"] = True
    try:
        # 离开汇报前把缓冲中剩余的主讲人语音并入声纹模型（渐进建模的最后一段）
        chunks = defense_ctx.get("presenter_chunks") or defense_ctx.get("pre_chunks") or []
        total = sum(int(c.size) for c in chunks)
        if total >= int(16000 * 0.4):
            has_emb = defense_ctx.get("presenter_embedding") is not None
            await _lock_presenter_embedding(defense_ctx, np.concatenate(chunks), send_json,
                                            incremental=has_emb, notify=False)
        # 仍未建立时退回会话声纹门控里已积累的本人声纹
        if defense_ctx.get("presenter_embedding") is None:
            sess = defense_ctx.get("session")
            gate = getattr(sess, "speaker_gate", None) if sess is not None else None
            vp = getattr(gate, "voiceprint", None) if gate is not None else None
            if vp is not None:
                await _store_presenter_embedding(defense_ctx, vp, 16000, send_json, notify=False)
        await _apply_defense_phase(defense_ctx, "qa", send_json, auto=True,
                                   reason=str(info.get("reason") or ""),
                                   detail=str(info.get("phrase") or info.get("text") or ""))
    finally:
        defense_ctx["auto_phase_lock"] = False


async def _handle_defense_session(script, ctx: dict, data: dict, send_json) -> None:
    action = str(data.get("action") or "")
    mgr = app.state.defense_mgr
    if action == "start":
        sid = str(data.get("session_id") or new_session_id())
        existing = app.state.recorders.get(sid)
        recording = bool(data.get("recording_enabled", True)) and bool(data.get("consent_ok", True))
        sess = ctx.get("session")
        if existing is not None:
            ctx.update({"sid": sid, "recorder": existing, "active": True,
                        "phase": ctx.get("phase") or "presentation"})
            ctx.setdefault("presenter_chunks", [])
            ctx.setdefault("presenter_window_n", 0)
            ctx.setdefault("presenter_samples_n", 0)
            ctx.setdefault("pre_chunks", [])
            ctx.setdefault("pre_samples_n", 0)
            ctx.setdefault("presenter_total_samples", 0)
            ctx.setdefault("align_seen", False)
            existing.mark_reconnect()
            # 重连时恢复已持久化的主讲人声纹
            try:
                old = mgr.get_session(sid) or {}
                old_cfg = json.loads(old.get("model_config") or "{}")
                if isinstance(old_cfg.get("presenter_embedding"), list) and not ctx.get("presenter_embedding"):
                    ctx["presenter_embedding"] = old_cfg["presenter_embedding"]
                    ctx["presenter_meta"] = old_cfg.get("presenter") or _presenter_voiceprint_payload(
                        len(old_cfg["presenter_embedding"]), int(16000 * 1.8))
                    ctx["presenter_total_samples"] = int(
                        round(float((ctx.get("presenter_meta") or {}).get("samples_ms") or 1800) * 16.0))
                    ctx["presenter_updates"] = int((ctx.get("presenter_meta") or {}).get("updates") or 1)
            except Exception:
                pass
            qa = ctx.get("qa_assist")
            if qa is not None:
                qa.set_presenter_embedding(ctx.get("presenter_embedding"))
                qa.set_active(ctx.get("phase") == "qa" and bool(getattr(settings, "qa_assist_enabled", True)))
            if sess is not None and not getattr(sess, "started", False):
                try:
                    sess._merge_config({"scene_mode": "defense",
                                        "whisper_enabled": bool(data.get("whisper_enabled", True))})
                    await sess.start()
                except Exception:
                    pass
            await send_json({"type": "defense_state", "session_id": sid, "reconnected": True,
                             "recording_enabled": bool(existing.enabled),
                             "recording_status": existing.status_dict(), "phase": ctx["phase"],
                             "presenter_voiceprint": ctx.get("presenter_meta")})
            return
        mgr.create_session(
            sid,
            title=str(data.get("title") or script.title),
            script_id=script.id,
            script_version=str(getattr(script, "source", "")),
            script_hash=hashlib.sha1((getattr(script, "raw_text", "") or "").encode("utf-8")).hexdigest()[:16],
            model_config={"scene_mode": "defense"},
            capability_snapshot={"offline": app.state.offline.capability()},
            recording_enabled=recording,
        )
        rec = SessionRecorder(sid, mgr.data_root, enabled=recording)
        rec.start()
        app.state.recorders[sid] = rec
        now = time.time()
        mgr.update_session(sid, started_at=now, session_status="active",
                           recording_status="recording" if recording else "disabled")
        mgr.record_phase(sid, "presentation", 0)
        mgr.record_event(sid, "defense_start", 0, source="client", payload={"recording_enabled": recording})
        ctx.update({"sid": sid, "recorder": rec, "active": True, "phase": "presentation",
                    "presenter_embedding": None, "presenter_meta": None, "presenter_chunks": [],
                    "presenter_window_n": 0, "presenter_total_samples": 0, "presenter_updates": 0,
                    "presenter_samples_n": 0, "pre_chunks": [], "pre_samples_n": 0,
                    "align_seen": False, "auto_phase_lock": False, "last_auto_reason": ""})
        qa = ctx.get("qa_assist")
        if qa is not None:
            qa.set_presenter_embedding(None)
            qa.set_active(False)
            qa.reset()
        # 汇报阶段与演讲模式一致：启动 CoachSession 稿本对齐与耳语提词（音频由下方二进制分支同时送入）
        if sess is not None:
            try:
                sess._merge_config({"scene_mode": "defense",
                                    "whisper_enabled": bool(data.get("whisper_enabled", True))})
                await sess.start()
            except Exception:
                pass
        await send_json({"type": "defense_state", "session_id": sid, "reconnected": False,
                         "recording_enabled": recording, "recording_status": rec.status_dict(),
                         "phase": "presentation"})
        return
    if action == "phase":
        phase = str(data.get("phase") or "presentation")
        if phase not in ("presentation", "qa", "feedback", "finished"):
            phase = "presentation"
        await _apply_defense_phase(ctx, phase, send_json, auto=False, reason="manual")
        return
    if action == "end":
        sid = ctx.get("sid")
        if not sid:
            await send_json({"type": "defense_state", "ended": False, "error": "无进行中的答辩会话"})
            return
        sess = ctx.get("session")
        if sess is not None:
            try:
                if not getattr(sess, "finished", False) and not getattr(sess, "paused", False):
                    await sess.pause()
            except Exception:
                pass
        rec = app.state.recorders.pop(sid, None)
        if rec is not None:
            rec_status = rec.finalize()
        else:
            rec_status = {"enabled": False, "status": "disabled"}
        timeline = rec_status.get("timeline_samples") or rec_status.get("received_samples") or 0
        duration_ms = int(round(float(timeline) * 1000.0 / 16000.0))
        final_status = "completed" if rec_status.get("status") in ("completed", "disabled") else "interrupted"
        mgr.update_session(
            sid, ended_at=time.time(), duration_ms=duration_ms, session_status=final_status,
            recording_status=str(rec_status.get("status", "disabled")),
            audio_manifest=json.dumps(rec_status, ensure_ascii=False))
        mgr.record_event(sid, "defense_end", duration_ms, source="client",
                         payload={"recording_status": rec_status.get("status")})
        ctx.update({"sid": None, "recorder": None, "active": False, "phase": "presentation",
                    "presenter_embedding": None, "presenter_meta": None, "presenter_chunks": [],
                    "presenter_window_n": 0, "presenter_total_samples": 0, "presenter_updates": 0,
                    "presenter_samples_n": 0, "pre_chunks": [], "pre_samples_n": 0,
                    "align_seen": False, "auto_phase_lock": False, "last_auto_reason": ""})
        qa = ctx.get("qa_assist")
        if qa is not None:
            qa.set_presenter_embedding(None)
            qa.set_active(False)
            qa.reset()
        await send_json({"type": "defense_state", "session_id": sid, "ended": True,
                         "duration_ms": duration_ms, "recording_status": rec_status})
        return
    await send_json({"type": "error", "message": f"未知 defense_session 动作：{action}"})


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
    defense_ctx = {"sid": None, "recorder": None, "active": False, "phase": "presentation"}

    async def send_json(payload: dict) -> None:
        if closed["v"]:
            raise RuntimeError("websocket closed")
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        async with send_lock:
            await websocket.send_text(text)

    async def session_send(payload: dict) -> None:
        # 答辩汇报阶段：提词器输出照常转发给前端，同时检测稿本结束/收束语以自动进入答辩提问
        await send_json(payload)
        if defense_ctx.get("active"):
            await _defense_auto_advance(defense_ctx, payload, send_json)

    session = CoachSession(
        script=script,
        send=session_send,
        engine=app.state.engine,
        tts=app.state.tts,
        llm=app.state.llm,
        semantic=getattr(app.state, "semantic", None),
        speaker=getattr(app.state, "speaker", None),
    )
    defense_ctx["session"] = session

    async def _qa_event(ev: dict) -> None:
        sid = defense_ctx.get("sid")
        if ev.get("type") in ("qa_hint", "qa_hint_update") and sid:
            try:
                app.state.defense_mgr.record_event(
                    sid, str(ev["type"]), _defense_offset_ms(defense_ctx),
                    source="qa_assist", payload=ev)
            except Exception:
                pass
        await send_json(ev)

    qa_assist = None
    if bool(getattr(settings, "qa_assist_enabled", True)):
        qa_assist = QAAssistant(
            engine=app.state.engine,
            script=script,
            tts=app.state.tts,
            llm=app.state.llm,
            speaker=getattr(app.state, "speaker", None),
            voice=settings.default_voice,
            on_event=_qa_event,
            presenter_threshold=float(getattr(settings, "qa_assist_presenter_threshold", 0.36)),
        )
        defense_ctx["qa_assist"] = qa_assist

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
                rec = defense_ctx.get("recorder") if defense_ctx.get("active") else None
                if rec is not None:
                    pcm, seq = _parse_pcm_frame(data)
                    try:
                        rec.feed(pcm, seq)
                    except Exception:
                        pass
                    if defense_ctx.get("phase") == "presentation":
                        # 汇报阶段与演讲模式一致：同一路音频送去稿本对齐与耳语提词
                        try:
                            await session.feed_audio(pcm)
                        except Exception:
                            pass
                        samples = _collect_presenter_audio(defense_ctx, pcm, session)
                        if samples is not None:
                            has_emb = defense_ctx.get("presenter_embedding") is not None
                            await _lock_presenter_embedding(defense_ctx, samples, send_json,
                                                            incremental=has_emb, notify=not has_emb)
                    elif defense_ctx.get("phase") == "qa" and qa_assist is not None:
                        # 答辩提问阶段：同一路麦克风音频送入独立的问答助听 ASR 流
                        try:
                            await qa_assist.feed_audio(pcm)
                        except Exception:
                            pass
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
            if data.get("type") == "defense_session":
                await _handle_defense_session(script, defense_ctx, data, send_json)
                continue
            if defense_ctx.get("active") and data.get("type") in ("start", "feed", "pause", "resume", "stop", "config"):
                # 答辩录音期间忽略提词器实时控制，避免误启动另一套识别链路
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
        if qa_assist is not None:
            try:
                await qa_assist.close()
            except Exception:
                pass
        rec = defense_ctx.get("recorder")
        if rec is not None:
            try:
                rec.mark_disconnect()
            except Exception:
                pass
        closed["v"] = True
        session.close()


# ------------------------------------------------------------------ 答辩模式 REST（移植自 feat/defense-minutes）
def _offline_http(exc: OfflineError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})


@app.get("/api/defense/sessions")
async def defense_sessions_list():
    return {"sessions": app.state.defense_mgr.list_sessions()}


@app.get("/api/defense/sessions/{session_id}")
async def defense_session_detail(session_id: str):
    session = app.state.defense_mgr.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "会话不存在"})
    return {"session": session, "events": app.state.defense_mgr.list_events(session_id, limit=2000),
            "phases": app.state.defense_mgr.list_phases(session_id)}


@app.delete("/api/defense/sessions/{session_id}")
async def defense_session_delete(session_id: str, delete_audio: bool = False):
    if app.state.defense_mgr.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "会话不存在"})
    try:
        app.state.offline.cancel_for_session(session_id)
    except Exception:
        pass
    ok = app.state.defense_mgr.delete_session(session_id, delete_audio=delete_audio)
    rec = app.state.recorders.pop(session_id, None) if delete_audio else None
    if rec is not None:
        try:
            rec.abort()
        except Exception:
            pass
    return {"ok": ok, "session_id": session_id, "delete_audio": bool(delete_audio)}


@app.get("/api/defense/sessions/{session_id}/events")
async def defense_session_events(session_id: str, limit: int = 10000):
    if app.state.defense_mgr.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "会话不存在"})
    return {"session_id": session_id, "events": app.state.defense_mgr.list_events(session_id, limit=limit),
            "phases": app.state.defense_mgr.list_phases(session_id)}


@app.get("/api/defense/sessions/{session_id}/audio")
async def defense_session_audio(session_id: str):
    wav = settings.data_dir / "defense" / session_id / "recording.wav"
    if not wav.exists():
        raise HTTPException(status_code=404, detail={"code": "audio_not_found", "message": "录音文件不存在"})
    return FileResponse(str(wav), media_type="audio/wav", filename=f"{session_id}.wav")


@app.get("/api/defense/sessions/{session_id}/qa")
async def defense_session_qa(session_id: str):
    """返回该场答辩持久化的问答提示卡（按 qa_hint_update 合并为最新版本）。"""
    if app.state.defense_mgr.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "会话不存在"})
    cards: dict[str, dict] = {}
    order: list[str] = []
    for ev in app.state.defense_mgr.list_events(session_id, limit=10000):
        if ev.get("event_type") not in ("qa_hint", "qa_hint_update"):
            continue
        payload = ev.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                continue
        if not isinstance(payload, dict):
            continue
        cid = str(payload.get("id") or "")
        if not cid:
            continue
        if cid not in cards:
            order.append(cid)
        meta = {"audio_offset_ms": ev.get("audio_offset_ms", 0), "wall_ms": ev.get("wall_ms")}
        cards[cid] = {**payload, **meta}
    return {"session_id": session_id, "cards": [cards[cid] for cid in order]}


@app.get("/api/offline/capability")
async def offline_capability():
    return app.state.offline.capability()


@app.post("/api/offline/sessions/{session_id}/transcribe")
async def offline_transcribe(session_id: str, payload: dict = Body(default={})):
    try:
        return app.state.offline.start_transcribe(
            session_id, force_rerun=bool((payload or {}).get("force_rerun")))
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
    try:
        return app.state.offline.edit_segment(
            run_id, segment_id,
            text=payload["text"] if "text" in payload else None,
            speaker_cluster=payload["speaker_cluster"] if "speaker_cluster" in payload else None,
            role=payload["role"] if "role" in payload else None)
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
    try:
        return app.state.offline.update_speaker(
            run_id, cluster_id,
            display_name=payload["display_name"] if "display_name" in payload else None,
            role=payload["role"] if "role" in payload else None,
            merged_into=payload["merged_into"] if "merged_into" in payload else None)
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


@app.get("/api/correction/status")
async def correction_status():
    return app.state.offline.correction_status()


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
            run_id, segment_id=(payload or {}).get("segment_id"), mode=(payload or {}).get("mode"))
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


@app.get("/api/review/status")
async def review_status():
    out = app.state.offline.review_status()
    out["llm_available"] = bool(getattr(app.state.llm, "ollama_ok", False) or getattr(app.state.llm, "api_ok", False))
    return out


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


@app.get("/api/offline/runs/{run_id}/minutes")
async def offline_get_minutes(run_id: str):
    data = load_minutes(run_id)
    if data is None:
        return {"status": "not_generated", "run_id": run_id,
                "llm_available": bool(getattr(app.state.llm, "ollama_ok", False) or getattr(app.state.llm, "api_ok", False))}
    return data


@app.post("/api/offline/runs/{run_id}/minutes")
async def offline_generate_minutes(run_id: str, payload: dict = Body(default={})):
    try:
        detail = app.state.offline.get_run(run_id)
    except OfflineError as exc:
        raise _offline_http(exc)
    script_text = ""
    try:
        sid = (detail.get("run") or {}).get("session_id")
        ds = app.state.defense_mgr.get_session(sid) if sid else None
        script_model = app.state.store.get((ds or {}).get("script_id") or "") if ds else None
        if script_model is not None:
            script_text = getattr(script_model, "text", "") or ""
    except Exception:
        script_text = ""
    llm = app.state.llm if (getattr(app.state.llm, "ollama_ok", False) or getattr(app.state.llm, "api_ok", False)) else None
    try:
        return await generate_minutes(app.state.offline, llm, run_id, script_text=script_text,
                                      force=bool((payload or {}).get("force")))
    except OfflineError as exc:
        raise _offline_http(exc)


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
    if mtype == "speaker_remember":
        await session.remember_speaker()
        return
    if mtype == "playback":
        await session.record_playback(
            str(data.get("whisper_id") or "") or None,
            data.get("client_ms") if isinstance(data.get("client_ms"), (int, float)) else None,
        )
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
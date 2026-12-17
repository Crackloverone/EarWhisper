"""本地神经语音合成：sherpa-onnx + Piper / MeloTTS 中文自然女声（离线 CPU 推理）
+ WAV 缓存 + 耳语化处理。单工作线程串行合成，避免 ONNX 会话并发；同一文本去重缓存。
若模型缺失则 available=False，由前端 Web Speech API 兜底。
"""
from __future__ import annotations

import asyncio
import hashlib
import heapq
import itertools
import os
import re
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .config import DEFAULT_VOICE, VOICE_PROFILES, settings

ENGINE_LABELS = {
    "piper": "Piper 神经语音",
    "melo": "MeloTTS 神经语音",
}

_SPEED_FACTORS = {-1: -0.08, 0: 0.0, 1: 0.08}

_TO_PUNCT = str.maketrans({
    "?": "？", "!": "！", ",": "，", ";": "，", "；": "，", "：": "，", ":": "，",
    "—": "，", "…": "，", "·": "，", "、": "，",
})
_BRACKETS_RE = re.compile(r"[「」『』“”\"'‘’《》〈〉【】\[\]()（）]")
_TRIM_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9，。！？.!?% ]")


def sanitize_tts_text(text: str) -> str:
    """把稿件里的符号整理成 MeloTTS 词典与规则更稳的写法（不改变朗读内容）。"""
    raw = (text or "").strip()
    t = _BRACKETS_RE.sub("", raw)
    t = t.translate(_TO_PUNCT)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[，]{2,}", "，", t)
    t = _TRIM_RE.sub("", t).strip(" ，,")
    if not t:
        t = raw
    if t and t[-1] not in "。！？.!?":
        t += "。"
    return t


def _apply_whisper_tone(raw: Path, out: Path) -> bool:
    """把神经语音处理成贴近耳返的轻声版本：轻微低通、压峰、去爆音、统一到 24k。"""
    try:
        with wave.open(str(raw), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if width != 2 or not frames:
            return False
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            x = x.reshape(-1, channels).mean(axis=1)
        # 统一到 24k（播放端完全兼容，体积更小）
        if sr > 32000:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(sr, 24000)
            x = resample_poly(x, 24000 // g, sr // g).astype(np.float32)
            sr = 24000
        # 2 阶低通：保留自然人声的清晰度，只削掉一点刺耳高频
        try:
            from scipy.signal import butter, sosfilt
            cutoff = min(6800.0, sr * 0.42)
            sos = butter(2, cutoff, btype="low", fs=sr, output="sos")
            filtered = sosfilt(sos, x).astype(np.float32)
            x = 0.80 * filtered + 0.20 * x
        except Exception:
            pass
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 1e-4:
            x = x * (0.86 / peak)
        # 首尾 8ms 淡入淡出
        fade = min(int(sr * 0.008), len(x) // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            x[:fade] *= ramp
            x[-fade:] *= ramp[::-1]
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
        tmp_out = out.with_suffix(".mix.wav")
        with wave.open(str(tmp_out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_out, out)
        return True
    except Exception:
        return False


@dataclass
class _Job:
    key: str
    text: str
    tts_text: str
    path: Path
    voice: str
    engine_key: str
    speed: int
    speed_factor: float
    priority: int
    seq: int
    lane: str = "main"       # main=实时改写句 / spec=并行原句保底声道
    event: threading.Event = field(default_factory=threading.Event)
    state: str = "pending"      # pending / running / done / failed
    result: Optional[Path] = None
    error: str = ""


class TTSService:
    def __init__(self, audio_dir: Optional[Path] = None):
        self.audio_dir = audio_dir or (settings.data_dir / "audio")
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.available = False
        self.error: Optional[str] = None
        self.voices: list[str] = []
        self.engine_label = "browser-fallback"
        self._engines: dict[str, dict] = {}
        self._sample_rate = 24000
        self._cond = threading.Condition()
        self._heap: list[tuple[int, int, _Job]] = []
        self._heap_spec: list[tuple[int, int, _Job]] = []
        self._jobs: dict[str, _Job] = {}
        self._seq = itertools.count(1)
        self._closed = False
        self._worker: Optional[threading.Thread] = None
        self._worker_spec: Optional[threading.Thread] = None
        self._load_engines()

    # ---------- 模型加载 ----------
    def _root_for(self, prof: dict) -> Path:
        if prof["engine"] == "piper":
            return Path(settings.tts_piper_dir)
        return Path(settings.tts_model_dir)

    def _load_engines(self) -> None:
        try:
            import sherpa_onnx
        except Exception as exc:
            self.error = f"未安装 sherpa-onnx：{exc}"
            return
        errors: list[str] = []
        labels: list[str] = []
        for prof in VOICE_PROFILES.values():
            engine_key = prof["engine"]
            if engine_key in self._engines:
                continue
            root = self._root_for(prof)
            model = root / prof["model_file"]
            required = [model, root / "lexicon.txt", root / "tokens.txt"]
            if prof["engine"] == "melo":
                required.append(root / "dict")
            missing = [p.name for p in required if not p.exists()]
            if missing:
                errors.append(f"{prof['name']}：缺少 {', '.join(missing)}（目录 {root}）")
                continue
            try:
                rules = [root / name for name in ("date.fst", "phone.fst", "number.fst", "new_heteronym.fst")]
                rules = [str(p) for p in rules if p.exists()]
                threads = max(1, min(16, min(int(prof.get("threads", 8)), int(settings.tts_num_threads))))
                vits_kwargs = {
                    "model": str(model),
                    "lexicon": str(root / "lexicon.txt"),
                    "tokens": str(root / "tokens.txt"),
                }
                if prof["engine"] == "melo":
                    vits_kwargs["dict_dir"] = str(root / "dict")
                cfg = sherpa_onnx.OfflineTtsConfig(
                    model=sherpa_onnx.OfflineTtsModelConfig(
                        vits=sherpa_onnx.OfflineTtsVitsModelConfig(**vits_kwargs),
                        num_threads=threads,
                        provider="cpu",
                        debug=False,
                    ),
                    rule_fsts=",".join(rules) if rules else "",
                    max_num_sentences=1,
                )
                t0 = time.perf_counter()
                tts = sherpa_onnx.OfflineTts(cfg)
                # 并行保底声道：仅为 Piper 克隆一份轻量引擎（约 60MB），
                # 卡顿时一边用 spec 声道合成原句、一边等 LLM 改写，互不阻塞。
                tts_spec = None
                if engine_key == "piper" and settings.tts_speculative_lane:
                    try:
                        spec_cfg = sherpa_onnx.OfflineTtsConfig(
                            model=sherpa_onnx.OfflineTtsModelConfig(
                                vits=sherpa_onnx.OfflineTtsVitsModelConfig(**vits_kwargs),
                                num_threads=max(2, threads // 2),
                                provider="cpu",
                                debug=False,
                            ),
                            rule_fsts=",".join(rules) if rules else "",
                            max_num_sentences=1,
                        )
                        tts_spec = sherpa_onnx.OfflineTts(spec_cfg)
                    except Exception:
                        tts_spec = None
                self._engines[engine_key] = {
                    "tts": tts,
                    "tts_spec": tts_spec,
                    "sample_rate": int(tts.sample_rate),
                    "label": ENGINE_LABELS.get(engine_key, engine_key),
                    "load_ms": int((time.perf_counter() - t0) * 1000),
                }
                labels.append(ENGINE_LABELS.get(engine_key, engine_key))
            except Exception as exc:
                errors.append(f"{prof['name']}：加载失败 {exc}")
        if self._engines:
            self.available = True
            self.error = None
            self.voices = [pid for pid, p in VOICE_PROFILES.items() if p["engine"] in self._engines]
            self.engine_label = " + ".join(labels) + " · 本地离线"
            self._worker = threading.Thread(target=self._worker_loop, args=("main",), daemon=True, name="tts-worker")
            self._worker.start()
            if any(e.get("tts_spec") is not None for e in self._engines.values()):
                self._worker_spec = threading.Thread(target=self._worker_loop, args=("spec",), daemon=True, name="tts-spec-worker")
                self._worker_spec.start()
        else:
            self.available = False
            self.error = "；".join(errors) if errors else "未找到可用的中文神经语音模型"
            self.voices = []

    # ---------- 配置解析与缓存 ----------
    def _profile(self, voice: str) -> dict:
        prof = VOICE_PROFILES.get(voice)
        if prof is not None and prof["engine"] in self._engines:
            return prof
        default = VOICE_PROFILES.get(DEFAULT_VOICE)
        if default is not None and default["engine"] in self._engines:
            return default
        for p in VOICE_PROFILES.values():
            if p["engine"] in self._engines:
                return p
        return prof or default or next(iter(VOICE_PROFILES.values()))

    def _speed_factor(self, prof: dict, speed: int) -> float:
        delta = _SPEED_FACTORS.get(max(-1, min(1, int(speed))), 0.0)
        return round(max(0.8, min(1.25, float(prof.get("base_speed", 1.0)) + delta)), 2)

    def cache_key(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0) -> str:
        prof = self._profile(voice)
        factor = self._speed_factor(prof, speed)
        raw = (f"whisper-neural-v2|{prof['engine']}|{prof['subdir']}|{prof.get('speaker_id', 0)}|"
               f"{factor:.2f}|{prof['id']}|{text.strip()}")
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]

    def path_for(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0) -> Path:
        return self.audio_dir / f"{self.cache_key(text, voice, speed)}.wav"

    def url_for(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0) -> Optional[str]:
        if not text.strip():
            return None
        return f"/api/audio/{self.cache_key(text, voice, speed)}.wav"

    @staticmethod
    def _cached(path: Path) -> bool:
        try:
            return path.exists() and path.stat().st_size > 44
        except Exception:
            return False

    def supports_speculative(self, voice: str) -> bool:
        prof = self._profile(voice)
        eng = self._engines.get(prof["engine"]) if prof else None
        return bool(self.available and eng is not None and eng.get("tts_spec") is not None)

    # ---------- 对外合成入口 ----------
    def ensure(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0,
               timeout: float = 8.0, priority: int = 0, lane: str = "main") -> Optional[Path]:
        raw = (text or "").strip()
        if not raw:
            return None
        if not self.available or not self._engines or self._closed:
            return None
        prof = self._profile(voice)
        if self._engines.get(prof["engine"]) is None:
            return None
        if lane == "spec" and self._engines[prof["engine"]].get("tts_spec") is None:
            lane = "main"
        voice = prof["id"]
        speed = max(-1, min(1, int(speed)))
        path = self.path_for(raw, voice, speed)
        if self._cached(path):
            return path
        factor = self._speed_factor(prof, speed)
        key = f"{lane}:{path}"
        with self._cond:
            if self._cached(path):
                return path
            job = self._jobs.get(key)
            if job is not None and job.state in ("pending", "running"):
                if job.state == "pending" and priority < job.priority:
                    job.priority = priority
                    target_heap = self._heap_spec if job.lane == "spec" else self._heap
                    heapq.heappush(target_heap, (priority, job.seq, job))
                    self._cond.notify_all()
            else:
                job = _Job(
                    key=key, text=raw, tts_text=sanitize_tts_text(raw), path=path,
                    voice=voice, engine_key=prof["engine"], speed=speed, speed_factor=factor,
                    priority=priority, seq=next(self._seq), lane=lane,
                )
                self._jobs[key] = job
                target_heap = self._heap_spec if lane == "spec" else self._heap
                heapq.heappush(target_heap, (priority, job.seq, job))
                self._cond.notify_all()
        if not job.event.wait(timeout):
            return None
        return job.result if (job.result is not None and job.result.exists()) else None

    async def ensure_async(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0,
                           timeout: float = 8.0, priority: int = 0, lane: str = "main") -> Optional[Path]:
        if not (text or "").strip():
            return None
        path = self.path_for(text, voice, speed)
        if self._cached(path):
            return path
        if not self.available:
            return None
        return await asyncio.to_thread(self.ensure, text, voice, speed, timeout, priority, lane)

    # ---------- 单线程工作循环 ----------
    @staticmethod
    def _pop_next_locked(heap: list[tuple[int, int, _Job]]) -> Optional[_Job]:
        while heap:
            prio, _seq, job = heapq.heappop(heap)
            if job.state != "pending":
                continue
            if job.priority != prio:
                continue  # 已被提升优先级，队列里还有新的条目
            return job
        return None

    def _worker_loop(self, lane: str = "main") -> None:
        while True:
            with self._cond:
                heap = self._heap_spec if lane == "spec" else self._heap
                while not self._closed and not heap:
                    self._cond.wait(timeout=1.0)
                if self._closed and not heap:
                    return
                job = self._pop_next_locked(heap)
                if job is None:
                    continue
                job.state = "running"
            ok = False
            err = ""
            try:
                ok = self._generate(job)
            except Exception as exc:
                err = str(exc)
                self.error = f"语音合成失败：{exc}"
            with self._cond:
                job.state = "done" if ok and job.path.exists() else "failed"
                job.result = job.path if job.state == "done" else None
                job.error = err
                if self._jobs.get(job.key) is job:
                    self._jobs.pop(job.key, None)
                job.event.set()

    def _generate(self, job: _Job) -> bool:
        prof = self._profile(job.voice)
        engine = self._engines.get(prof["engine"])
        if engine is None:
            raise RuntimeError("语音引擎不可用")
        sid = int(prof.get("speaker_id", 0))
        generator = engine.get("tts_spec") if (job.lane == "spec" and engine.get("tts_spec") is not None) else engine["tts"]
        audio = generator.generate(job.tts_text, sid=sid, speed=job.speed_factor)
        samples = np.asarray(audio.samples, dtype=np.float32)
        sr = int(audio.sample_rate or engine.get("sample_rate") or self._sample_rate or 44100)
        if samples.size == 0:
            raise RuntimeError("合成结果为空")
        peak = float(np.max(np.abs(samples))) or 1.0
        if peak > 0.999:
            samples = samples / peak
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        raw_tmp = job.path.with_name(f"{job.path.stem}.raw.{job.seq}.wav")
        out_tmp = job.path.with_name(f"{job.path.stem}.out.{job.seq}.wav")
        try:
            with wave.open(str(raw_tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            if _apply_whisper_tone(raw_tmp, out_tmp):
                os.replace(out_tmp, job.path)
                return True
            os.replace(raw_tmp, job.path)
            raw_tmp = None  # 已移走
            return True
        finally:
            for p in (raw_tmp, out_tmp):
                if p is None:
                    continue
                for f in (p, p.with_suffix(".mix.wav")):
                    try:
                        if f.exists():
                            f.unlink()
                    except Exception:
                        pass

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        if self._worker_spec is not None and self._worker_spec.is_alive():
            self._worker_spec.join(timeout=1.5)


_tts_singleton: Optional[TTSService] = None
_tts_lock = threading.Lock()


def get_tts() -> TTSService:
    global _tts_singleton
    with _tts_lock:
        if _tts_singleton is None:
            _tts_singleton = TTSService()
        return _tts_singleton
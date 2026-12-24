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
from .lang import expand_english_spoken, is_english_dominant

ENGINE_LABELS = {
    "piper": "Piper 神经语音",
    "piper_en": "English Piper",
    "melo": "MeloTTS 神经语音",
    "kokoro": "Kokoro-82M 神经语音",
}

_SPEED_FACTORS = {-1: -0.08, 0: 0.0, 1: 0.08}

_TO_PUNCT = str.maketrans({
    "?": "？", "!": "！", ",": "，", ";": "，", "；": "，", "：": "，", ":": "，",
    "—": "，", "…": "，", "·": "，", "、": "，",
})
_BRACKETS_RE = re.compile(r"[「」『』“”\"'‘’《》〈〉【】\[\]()（）]")
_TRIM_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9，。！？.!?% ]")


def sanitize_tts_text(text: str) -> str:
    """把稿件里的符号整理成 TTS 词典与规则更稳的写法（不改变朗读内容）。"""
    raw = (text or "").strip()
    if is_english_dominant(raw):
        # 英文句子保留单词间空格和英文标点，避免合成器把多个单词粘在一起或读中文全角符号
        t = _BRACKETS_RE.sub("", raw)
        t = re.sub(r"[^\x20-\x7E]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        t = re.sub(r"\s+([,.!?;:])", r"\1", t)
        t = re.sub(r"[.]{2,}", ".", t)
        t = t.strip(" ,")
        if t and t[-1] not in ".!?":
            t += "."
        return t or raw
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


_EN_LEXICON: Optional[set[str]] = None
_EN_LEXICON_FAILED = False
_EN_LEXICON_LOCK = threading.Lock()
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _english_lexicon() -> Optional[set[str]]:
    """加载英文 Piper 共用的 lexicon-en-us.txt 词表，用于识别 OOV 词并按词根拆分。"""
    global _EN_LEXICON, _EN_LEXICON_FAILED
    if _EN_LEXICON is not None or _EN_LEXICON_FAILED:
        return _EN_LEXICON
    with _EN_LEXICON_LOCK:
        if _EN_LEXICON is not None or _EN_LEXICON_FAILED:
            return _EN_LEXICON
        try:
            path = Path(settings.models_dir) / "vits-piper-en_US-lessac-medium" / "lexicon.txt"
            words: set[str] = set()
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line or line.startswith("#") or " " not in line:
                        continue
                    w = line.split(" ", 2)[0].strip().lower()
                    if w and " " not in w:
                        words.add(w)
            _EN_LEXICON = words
        except Exception:
            _EN_LEXICON_FAILED = True
            _EN_LEXICON = None
    return _EN_LEXICON


def _split_oov_word(word: str, lexicon: set[str]) -> Optional[list[str]]:
    """把词典里没有的英文长词拆成若干词典内短词（如 teleprompting → tele prompting）。"""
    low = word.lower()
    memo: dict[int, Optional[list[str]]] = {}

    def solve(i: int) -> Optional[list[str]]:
        if i >= len(low):
            return []
        if i in memo:
            return memo[i]
        # 优先尝试更长的词根，减少拆分片段
        for j in range(len(low), i + 1, -1):
            part = low[i:j]
            if len(part) >= 2 and part in lexicon:
                rest = solve(j)
                if rest is not None:
                    memo[i] = [part] + rest
                    return memo[i]
        memo[i] = None
        return None

    parts = solve(0)
    if parts and len(parts) >= 2:
        return parts
    return None


def prepare_english_tts_text(text: str) -> str:
    """英文 Piper（sherpa-onnx 2.x 纯词典前端）遇到数字/符号/生词会直接跳过：
    合成前先把 $500、20%、C++ 等展开为口播词（five hundred dollars / twenty percent / C plus plus），
    再把未收录的英文词拆成词典内的已知词根，或把短全大写缩写拆成字母，减少漏读。"""
    text = expand_english_spoken(text or "")
    lexicon = _english_lexicon()
    if not lexicon or not text:
        return text

    def repl(match: re.Match) -> str:
        token = match.group(0)
        low = token.lower()
        if low in lexicon:
            return token
        if low.endswith("'s") and low[:-2] in lexicon:
            return token
        parts = _split_oov_word(low, lexicon)
        if parts:
            return " ".join(parts)
        # 全大写技术缩写：A S R → 逐个字母读
        if token.isupper() and 2 <= len(token) <= 5 and all(ch.lower() in lexicon for ch in token):
            return " ".join(token)
        return token

    return _EN_WORD_RE.sub(repl, text)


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


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ZH_PUNCT = "，。！？；：、（）【】《》“”‘’"


def split_bilingual_segments(text: str) -> Optional[list[tuple[str, str]]]:
    """把句内中英混合文本切成 (语言, 片段) 列表（如“我的课题是 MediaPipe 系统。”），
    句内只含单一语言时返回 None，走原来的整句合成路径。"""
    raw = (text or "").strip()
    if not raw or not _CJK_CHAR_RE.search(raw) or not re.search(r"[A-Za-z]", raw):
        return None
    runs: list[tuple[str, str]] = []
    cur = ""
    cur_lang: Optional[str] = None

    def flush() -> None:
        nonlocal cur, cur_lang
        if cur.strip() and cur_lang is not None:
            runs.append((cur_lang, cur))
        cur = ""
        cur_lang = None

    for ch in raw:
        if "\u4e00" <= ch <= "\u9fff":
            lang = "zh"
        elif ch in _ZH_PUNCT:
            lang = cur_lang or "zh"
        elif ch.isascii():
            if cur_lang is None:
                lang = "en" if (ch.isalpha() or ch.isdigit()) else None
            elif cur_lang == "zh":
                lang = "en" if (ch.isalpha() or ch.isdigit()) else None
            else:
                lang = "en"
        else:
            lang = None
        if lang is None:
            # 空格/中性符号：优先并入当前片段，避免把“用 AI 辅助”切得太碎
            if cur:
                cur += ch
            continue
        if cur_lang is None:
            cur_lang = lang
            cur = ch
        elif lang == cur_lang:
            cur += ch
        else:
            flush()
            cur_lang = lang
            cur = ch
    flush()
    merged: list[tuple[str, str]] = []
    for _lang, seg in runs:
        seg_s = seg.strip()
        if not seg_s:
            continue
        if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", seg_s):
            if merged:
                merged[-1] = (merged[-1][0], merged[-1][1] + seg_s)
            continue
        lang = "zh" if _CJK_CHAR_RE.search(seg_s) else "en"
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, merged[-1][1] + seg_s)
        else:
            merged.append((lang, seg_s))
    if len(merged) < 2:
        return None
    out: list[tuple[str, str]] = []
    for lang, seg in merged:
        if lang == "zh":
            s = seg.strip()
        else:
            s = seg.strip(" " + _ZH_PUNCT)
            s = re.sub(r"[\u4e00-\u9fff" + re.escape(_ZH_PUNCT) + r"]", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
        if re.search(r"[A-Za-z0-9\u4e00-\u9fff]", s):
            out.append((lang, s))
    if len(out) < 2 or not any(l == "zh" for l, _ in out) or not any(l == "en" for l, _ in out):
        return None
    return out


def _resample_pcm(samples: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), int(target_sr))
        out = resample_poly(samples, target_sr // g, sr // g)
        return np.asarray(out, dtype=np.float32)
    except Exception:
        n_out = max(1, int(round(samples.size * target_sr / float(sr))))
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)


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
    def __init__(
        self,
        audio_dir: Optional[Path] = None,
        max_cache_files: Optional[int] = None,
        max_cache_mb: Optional[int] = None,
        load_engines: bool = True,
    ):
        self.audio_dir = audio_dir or (settings.data_dir / "audio")
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_files = max(1, int(max_cache_files if max_cache_files is not None else settings.tts_cache_max_files))
        self.max_cache_bytes = max(1, int(max_cache_mb if max_cache_mb is not None else settings.tts_cache_max_mb)) * 1024 * 1024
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
        self._last_evict_at = 0.0
        if load_engines:
            self._load_engines()
            try:
                self.evict_cache(force=True)
            except Exception:
                pass

    # ---------- 模型加载 ----------
    def _root_for(self, prof: dict) -> Path:
        if prof["engine"] == "piper":
            return Path(settings.tts_piper_dir)
        if prof["engine"] == "piper_en":
            return Path(settings.models_dir) / prof["subdir"]
        if prof["engine"] == "kokoro":
            return Path(settings.tts_kokoro_dir)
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
            is_melo = prof["engine"] == "melo"
            is_kokoro = engine_key == "kokoro"
            if is_kokoro:
                lex_zh = root / "lexicon-zh.txt"
                lex_en = root / "lexicon-us-en.txt"
                required = [model, root / "voices.bin", root / "tokens.txt", lex_zh, root / "dict", root / "espeak-ng-data"]
                missing = [p.name for p in required if not p.exists()]
                if missing:
                    errors.append(f"{prof['name']}：缺少 {', '.join(missing)}（目录 {root}）")
                    continue
                try:
                    kokoro_rules = [root / n for n in ("date-zh.fst", "number-zh.fst", "phone-zh.fst")]
                    kokoro_rules = [str(p) for p in kokoro_rules if p.exists()]
                    threads = max(1, min(16, min(int(prof.get("threads", 8)), int(settings.tts_num_threads))))
                    lex_parts = [str(lex_zh)] + ([str(lex_en)] if lex_en.exists() else [])
                    cfg = sherpa_onnx.OfflineTtsConfig(
                        model=sherpa_onnx.OfflineTtsModelConfig(
                            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                                model=str(model),
                                voices=str(root / "voices.bin"),
                                tokens=str(root / "tokens.txt"),
                                lexicon=",".join(lex_parts),
                                data_dir=str(root / "espeak-ng-data"),
                                dict_dir=str(root / "dict"),
                            ),
                            num_threads=threads,
                            provider="cpu",
                            debug=False,
                        ),
                        rule_fsts=",".join(kokoro_rules) if kokoro_rules else "",
                        max_num_sentences=1,
                    )
                    t0 = time.perf_counter()
                    tts = sherpa_onnx.OfflineTts(cfg)
                    self._engines[engine_key] = {
                        "tts": tts,
                        "tts_spec": None,  # Kokoro 合成较重，走主声道 + 前瞻低优先级队列，不额外复制模型占内存
                        "sample_rate": int(tts.sample_rate),
                        "label": ENGINE_LABELS.get(engine_key, engine_key),
                        "load_ms": int((time.perf_counter() - t0) * 1000),
                    }
                    labels.append(ENGINE_LABELS.get(engine_key, engine_key))
                except Exception as exc:
                    errors.append(f"{prof['name']}：Kokoro 加载失败 {exc}")
                continue
            # sherpa-onnx 2.x 已移除内置 espeak 前端，Piper（中文/英文）统一走 lexicon.txt
            # （英文模型使用 lexicon-en-us.txt，保存为 lexicon.txt）
            required = [model, root / "lexicon.txt", root / "tokens.txt"]
            if is_melo:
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
                if is_melo:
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
                if engine_key.startswith("piper") and settings.tts_speculative_lane:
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
        ver = ("whisper-kokoro-v1" if prof["engine"] == "kokoro"
               else ("whisper-neural-v3" if prof["engine"] == "piper_en" else "whisper-neural-v2"))
        raw = (f"{ver}|{prof['engine']}|{prof['subdir']}|{prof.get('speaker_id', 0)}|"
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

    @staticmethod
    def _touch_cache(path: Path) -> None:
        """LRU 命中刷新 mtime（超过 60 秒才写一次，避免高频磁盘元数据写入）。"""
        try:
            now = time.time()
            st = path.stat()
            if now - st.st_mtime >= 60.0:
                os.utime(path, (now, now))
        except Exception:
            pass

    def is_cached(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0) -> bool:
        raw = (text or "").strip()
        if not raw:
            return False
        prof = self._profile(voice)
        path = self.path_for(raw, prof["id"], max(-1, min(1, int(speed))))
        return self._cached(path)

    def _active_paths(self) -> set[Path]:
        with self._cond:
            return {job.path for job in self._jobs.values() if job.state == "running"}

    def _list_cache_wavs(self) -> list[tuple[float, int, Path]]:
        entries: list[tuple[float, int, Path]] = []
        try:
            for p in self.audio_dir.glob("*.wav"):
                name = p.name
                # 跳过正在合成的临时文件
                if ".raw." in name or ".out." in name or name.endswith(".mix.wav"):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                entries.append((st.st_mtime, st.st_size, p))
        except Exception:
            return []
        return entries

    def cache_stats(self) -> dict:
        entries = self._list_cache_wavs()
        total_bytes = sum(sz for _, sz, _ in entries)
        return {
            "files": len(entries),
            "total_bytes": int(total_bytes),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "max_files": int(self.max_cache_files),
            "max_mb": round(self.max_cache_bytes / (1024 * 1024), 1),
        }

    def evict_cache(self, force: bool = False) -> dict:
        """按 LRU（最久未命中优先）淘汰超限的磁盘 WAV 缓存。"""
        now = time.monotonic()
        if not force and (now - self._last_evict_at) < 2.0:
            return {"removed_files": 0, "freed_bytes": 0}
        self._last_evict_at = now
        entries = self._list_cache_wavs()
        total_files = len(entries)
        total_bytes = sum(sz for _, sz, _ in entries)
        if total_files <= self.max_cache_files and total_bytes <= self.max_cache_bytes:
            return {"removed_files": 0, "freed_bytes": 0}
        active = self._active_paths()
        entries.sort(key=lambda item: item[0])  # mtime 升序：最旧先删
        removed = 0
        freed = 0
        for _mtime, sz, p in entries:
            if total_files <= self.max_cache_files and total_bytes <= self.max_cache_bytes:
                break
            if p in active:
                continue
            try:
                p.unlink()
                total_files -= 1
                total_bytes -= sz
                removed += 1
                freed += sz
            except OSError:
                continue
        return {"removed_files": removed, "freed_bytes": freed}

    def clear_cache(self) -> dict:
        """手动清空全部非占用磁盘 WAV 缓存。"""
        active = self._active_paths()
        entries = self._list_cache_wavs()
        removed = 0
        freed = 0
        for _mtime, sz, p in entries:
            if p in active:
                continue
            try:
                p.unlink()
                removed += 1
                freed += sz
            except OSError:
                continue
        return {
            "removed_files": removed,
            "freed_bytes": freed,
            "freed_mb": round(freed / (1024 * 1024), 2),
            "cache": self.cache_stats(),
        }

    def supports_speculative(self, voice: str) -> bool:
        prof = self._profile(voice)
        eng = self._engines.get(prof["engine"]) if prof else None
        return bool(self.available and eng is not None and eng.get("tts_spec") is not None)

    def enqueue_lookahead(self, texts: list[str], voice: str = DEFAULT_VOICE, speed: int = 0,
                          voices: Optional[list[str]] = None) -> int:
        """非阻塞滑动前瞻预合成：把即将讲到的 1–2 句压入低优先级队列，同时丢弃过期的旧前瞻任务。

        voices 可选：与 texts 一一对应，用于中英双语稿本里逐句切换中/英文音色。
        """
        if not texts or not self.available or not self._engines or self._closed:
            return 0
        speed = max(-1, min(1, int(speed)))
        desired: list[tuple[str, Path, dict, str, str, float]] = []
        seen_paths: set[Path] = set()
        for idx, raw_text in enumerate(texts):
            raw = (raw_text or "").strip()
            if not raw:
                continue
            wanted = voices[idx] if voices and idx < len(voices) and voices[idx] else voice
            prof = self._profile(wanted)
            eng = self._engines.get(prof["engine"]) if prof else None
            if eng is None:
                continue
            voice_id = prof["id"]
            factor = self._speed_factor(prof, speed)
            path = self.path_for(raw, voice_id, speed)
            if path in seen_paths:
                continue
            seen_paths.add(path)
            if self._cached(path):
                self._touch_cache(path)
                continue
            # Piper 有独立 spec 声道，前瞻走 spec 声道完全不占主声道；MeloTTS 走主声道低优先级 (priority=2)
            lane = "spec" if eng.get("tts_spec") is not None else "main"
            desired.append((raw, path, prof, voice_id, lane, factor))

        enqueued = 0
        with self._cond:
            # 取消已经不在当前前瞻窗口里的旧低优先级任务，避免跳稿后队列堆积
            for k, existing in list(self._jobs.items()):
                if existing.state == "pending" and existing.priority >= 2 and existing.path not in seen_paths:
                    existing.state = "cancelled"
                    existing.event.set()
                    self._jobs.pop(k, None)
            for raw, path, prof, voice_id, lane, factor in desired:
                if self._cached(path):
                    continue
                key = f"{lane}:{path}"
                # 如果另一条声道已经在合成同一个文件，就不重复入队
                other_key = f"{'main' if lane == 'spec' else 'spec'}:{path}"
                if other_key in self._jobs and self._jobs[other_key].state in ("pending", "running"):
                    continue
                job = self._jobs.get(key)
                if job is not None and job.state in ("pending", "running"):
                    continue
                job = _Job(
                    key=key, text=raw, tts_text=sanitize_tts_text(raw), path=path,
                    voice=voice_id, engine_key=prof["engine"], speed=speed, speed_factor=factor,
                    priority=2, seq=next(self._seq), lane=lane,
                )
                self._jobs[key] = job
                target_heap = self._heap_spec if lane == "spec" else self._heap
                heapq.heappush(target_heap, (2, job.seq, job))
                enqueued += 1
            if enqueued > 0:
                self._cond.notify_all()
        return enqueued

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
            self._touch_cache(path)
            return path
        factor = self._speed_factor(prof, speed)
        key = f"{lane}:{path}"
        with self._cond:
            if self._cached(path):
                self._touch_cache(path)
                return path
            job = self._jobs.get(key)
            if job is not None and job.state in ("pending", "running"):
                if job.state == "pending" and priority < job.priority:
                    job.priority = priority
                    target_heap = self._heap_spec if job.lane == "spec" else self._heap
                    heapq.heappush(target_heap, (priority, job.seq, job))
                    self._cond.notify_all()
            else:
                # 若另一条声道正在合成同一个文件，且当前请求并非紧急抢占，可直接复用其事件
                other_key = f"{'main' if lane == 'spec' else 'spec'}:{path}"
                other = self._jobs.get(other_key)
                if other is not None and other.state == "running":
                    job = other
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
        if job.result is not None and job.result.exists():
            self._touch_cache(job.result)
            return job.result
        return None

    async def ensure_async(self, text: str, voice: str = DEFAULT_VOICE, speed: int = 0,
                           timeout: float = 8.0, priority: int = 0, lane: str = "main") -> Optional[Path]:
        if not (text or "").strip():
            return None
        path = self.path_for(text, voice, speed)
        if self._cached(path):
            self._touch_cache(path)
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
                if self._cached(job.path):
                    self._touch_cache(job.path)
                    ok = True
                else:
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
            if ok:
                try:
                    self.evict_cache()
                except Exception:
                    pass

    # ---------- 句内中英混读：按片段选择中/英音色再拼接为一条耳语音频 ----------
    def _segment_profile(self, lang: str, base_prof: dict) -> Optional[dict]:
        if lang == "zh":
            if base_prof.get("engine") in ("piper", "melo") and base_prof.get("engine") in self._engines:
                return base_prof
            for cand in (DEFAULT_VOICE, "xiaoya", "xiaoyu"):
                p = VOICE_PROFILES.get(cand)
                if p and p["engine"] in self._engines:
                    return p
            for p in VOICE_PROFILES.values():
                if p["engine"] in ("piper", "melo") and p["engine"] in self._engines:
                    return p
            return None
        # 英文片段：优先英文 Piper（lessac），其次自带英文能力的 MeloTTS
        if base_prof.get("engine") in ("piper_en", "melo") and base_prof.get("engine") in self._engines:
            return base_prof
        for p in VOICE_PROFILES.values():
            if p["engine"] == "piper_en" and p["engine"] in self._engines:
                return p
        for p in VOICE_PROFILES.values():
            if p["engine"] == "melo" and p["engine"] in self._engines:
                return p
        return None

    def _generate_mixed(self, job: _Job, base_prof: dict,
                        segments: list[tuple[str, str]]) -> Optional[bool]:
        parts: list[np.ndarray] = []
        target_sr = 24000
        for lang, seg_text in segments:
            prof = self._segment_profile(lang, base_prof)
            if prof is None:
                return None
            eng = self._engines.get(prof["engine"])
            if eng is None:
                return None
            tts_text = sanitize_tts_text(seg_text)
            if prof["engine"] == "piper_en":
                try:
                    tts_text = prepare_english_tts_text(tts_text)
                except Exception:
                    pass
            if not tts_text.strip():
                continue
            sid = int(prof.get("speaker_id", 0))
            factor = self._speed_factor(prof, job.speed)
            generator = eng.get("tts_spec") if (job.lane == "spec" and eng.get("tts_spec") is not None) else eng["tts"]
            audio = generator.generate(tts_text, sid=sid, speed=factor)
            s = np.asarray(audio.samples, dtype=np.float32)
            sr = int(audio.sample_rate or eng.get("sample_rate") or self._sample_rate or 44100)
            if s.size == 0:
                continue
            if parts:
                # 片段之间留 60ms 自然停顿，避免中英音色切换处发黏
                parts.append(np.zeros(int(target_sr * 0.06), dtype=np.float32))
            parts.append(_resample_pcm(s, sr, target_sr))
        if not parts:
            return False
        samples = np.concatenate(parts).astype(np.float32)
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
                wf.setframerate(target_sr)
                wf.writeframes(pcm.tobytes())
            if _apply_whisper_tone(raw_tmp, out_tmp):
                os.replace(out_tmp, job.path)
                return True
            os.replace(raw_tmp, job.path)
            raw_tmp = None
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

    def _generate(self, job: _Job) -> bool:
        prof = self._profile(job.voice)
        engine = self._engines.get(prof["engine"])
        if engine is None:
            raise RuntimeError("语音引擎不可用")
        # 句内中英混读：按片段分别用中文/英文音色合成，再拼成同一条耳语音频
        segments = split_bilingual_segments(job.text)
        if segments:
            mixed = self._generate_mixed(job, prof, segments)
            if mixed is not None:
                return bool(mixed)
        sid = int(prof.get("speaker_id", 0))
        generator = engine.get("tts_spec") if (job.lane == "spec" and engine.get("tts_spec") is not None) else engine["tts"]
        tts_text = job.tts_text
        if job.engine_key == "piper_en":
            try:
                tts_text = prepare_english_tts_text(tts_text)
            except Exception:
                tts_text = job.tts_text
        audio = generator.generate(tts_text, sid=sid, speed=job.speed_factor)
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
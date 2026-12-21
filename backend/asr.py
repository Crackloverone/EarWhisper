"""本地语音引擎：sherpa-onnx 流式 Zipformer 中文识别 + Silero VAD。
模型全部从 models/ 本地加载，不访问网络。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import Settings, settings


_VOCAB_CACHE: dict[str, tuple[set[str], set[str]]] = {}


def _load_token_vocab(tokens_path: str) -> tuple[set[str], set[str]]:
    """读取模型 tokens.txt，返回 (全部 token 集合, 可用于热词串的 ASCII 子词集合)。

    热词串里 ASCII 词必须用 tokens.txt 中不带 ▁ 前缀的子词拼出来（sherpa-onnx 的
    EncodeBase 会把 ▁ 当分隔符处理）；中文按单字（modeling unit）用空格分隔。
    """
    cached = _VOCAB_CACHE.get(tokens_path)
    if cached is not None:
        return cached
    all_tokens: set[str] = set()
    plain_ascii: set[str] = set()
    try:
        p = Path(tokens_path)
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                tok = line.rsplit(" ", 1)[0]
                if not tok:
                    continue
                all_tokens.add(tok)
                if not tok.startswith("▁") and tok and tok.isascii() and tok.isalnum() and len(tok) <= 10:
                    plain_ascii.add(tok)
    except Exception:
        pass
    _VOCAB_CACHE[tokens_path] = (all_tokens, plain_ascii)
    return all_tokens, plain_ascii


def _tokenize_ascii_word(word: str, plain_ascii: set[str]) -> Optional[list[str]]:
    s = "".join(ch for ch in word.upper() if ch.isalnum())
    if not s or not plain_ascii:
        return None
    n = len(s)
    memo: dict[int, Optional[list[str]]] = {}

    def solve(i: int) -> Optional[list[str]]:
        if i >= n:
            return []
        if i in memo:
            return memo[i]
        best: Optional[list[str]] = None
        for j in range(min(n, i + 10), i, -1):
            piece = s[i:j]
            if piece in plain_ascii:
                rest = solve(j)
                if rest is not None and (best is None or len(rest) + 1 < len(best)):
                    best = [piece] + rest
        memo[i] = best
        return best

    res = solve(0)
    if res is None and all(ch in plain_ascii for ch in s):
        res = list(s)
    return res


def encode_hotwords(phrases: list[str], tokens_path: str, max_phrases: int = 48) -> str:
    """把原词表编码为 sherpa-onnx create_stream(hotwords=...) 字符串。"""
    all_tokens, plain_ascii = _load_token_vocab(tokens_path)
    if not all_tokens:
        return ""
    out: list[str] = []
    used: set[str] = set()
    for raw in phrases or []:
        term = (raw or "").strip()
        if not term or len(term) > 16 or term.lower() in used:
            continue
        pieces: list[str] = []
        ok = True
        i = 0
        while i < len(term):
            ch = term[i]
            if "\u4e00" <= ch <= "\u9fff":
                if ch in all_tokens:
                    pieces.append(ch)
                else:
                    ok = False
                    break
                i += 1
            elif ch.isalnum() and ch.isascii():
                j = i
                while j < len(term) and term[j].isascii() and term[j].isalnum():
                    j += 1
                sub = _tokenize_ascii_word(term[i:j], plain_ascii)
                if not sub:
                    ok = False
                    break
                pieces.extend(sub)
                i = j
            else:
                i += 1
        if not ok or not pieces or len(pieces) > 18:
            continue
        used.add(term.lower())
        out.append(" ".join(pieces))
        if len(out) >= max_phrases:
            break
    return " / ".join(out)


@dataclass
class EngineInfo:
    asr_ready: bool = False
    asr_model: str = ""
    asr_type: str = ""
    asr_load_ms: int = 0
    vad_ready: bool = False
    vad_load_ms: int = 0
    final_ready: bool = False
    final_model: str = ""
    final_load_ms: int = 0
    final_en_ready: bool = False
    final_en_model: str = ""
    final_en_load_ms: int = 0
    bilingual_ready: bool = False
    bilingual_model: str = ""
    bilingual_type: str = ""
    bilingual_load_ms: int = 0
    bilingual_alt_ready: bool = False
    bilingual_alt_model: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "asr_ready": self.asr_ready,
            "asr_model": self.asr_model,
            "asr_type": self.asr_type,
            "asr_load_ms": self.asr_load_ms,
            "vad_ready": self.vad_ready,
            "vad_load_ms": self.vad_load_ms,
            "final_ready": self.final_ready,
            "final_model": self.final_model,
            "final_load_ms": self.final_load_ms,
            "final_en_ready": self.final_en_ready,
            "final_en_model": self.final_en_model,
            "final_en_load_ms": self.final_en_load_ms,
            "bilingual_ready": self.bilingual_ready,
            "bilingual_model": self.bilingual_model,
            "bilingual_type": self.bilingual_type,
            "bilingual_load_ms": self.bilingual_load_ms,
            "bilingual_alt_ready": self.bilingual_alt_ready,
            "bilingual_alt_model": self.bilingual_alt_model,
            "error": self.error,
        }


class SileroVAD:
    """Silero VAD v5 ONNX 的直接推理封装（16k 采样，512 样本/帧）。"""

    def __init__(self, model_path: Optional[Path] = None, session=None):
        self.frame_size = 512
        self.available = False
        self.error = ""
        self._session = session
        if session is not None:
            self.available = True
            return
        if model_path and model_path.exists():
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 1
                opts.log_severity_level = 3
                self._session = ort.InferenceSession(
                    str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.available = True
            except Exception as exc:
                self.error = f"VAD 加载失败：{exc}"

    def new_state(self):
        if not self.available:
            return None
        return (
            np.zeros((2, 1, 64), dtype=np.float32),
            np.zeros((2, 1, 64), dtype=np.float32),
        )

    def prob(self, frame: np.ndarray, state) -> tuple[float, object]:
        """输入一帧 512 个 float32 采样，返回语音概率。"""
        if not self.available or state is None or len(frame) < self.frame_size:
            # 能量兜底
            rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))) if len(frame) else 0.0
            return (1.0 if rms > 0.02 else 0.0), state
        h, c = state
        x = np.ascontiguousarray(frame[: self.frame_size].reshape(1, -1), dtype=np.float32)
        try:
            out = self._session.run(None, {"x": x, "h": h, "c": c})
            p = float(out[0].reshape(-1)[0])
            return max(0.0, min(1.0, p)), (out[1], out[2])
        except Exception:
            rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            return (1.0 if rms > 0.02 else 0.0), state


def _find_transducer_files(d: Path) -> Optional[tuple[Path, Path, Path, Path]]:
    """兼容标准 encoder.onnx 命名与 sherpa 发布包里的 epoch 命名。"""
    for stem in ("", "encoder-epoch-99-avg-1", "encoder-zh-en-epoch-99-avg-1"):
        if stem == "":
            enc, dec, joi = d / "encoder.onnx", d / "decoder.onnx", d / "joiner.onnx"
        else:
            enc = d / f"{stem}.int8.onnx"
            if not enc.exists():
                enc = d / f"{stem}.onnx"
            dec = d / f"{stem.replace('encoder', 'decoder')}.int8.onnx"
            if not dec.exists():
                dec = d / f"{stem.replace('encoder', 'decoder')}.onnx"
            joi = d / f"{stem.replace('encoder', 'joiner')}.int8.onnx"
            if not joi.exists():
                joi = d / f"{stem.replace('encoder', 'joiner')}.onnx"
        tok = d / "tokens.txt"
        if all(p.exists() for p in (enc, dec, joi, tok)):
            return enc, dec, joi, tok
    return None


class SpeechEngine:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg
        self.info = EngineInfo()
        self.online = None
        self.online_bilingual = None
        self.online_bilingual_alt = None
        self._bilingual_checked = False
        self._bilingual_lock = __import__("threading").Lock()
        self._tokens_paths: dict[str, str] = {}
        self._tokens_kind: dict[str, str] = {}
        self._hotword_encode_cache: dict[tuple, str] = {}
        self.offline = None
        self._offline_lock = None
        self.offline_en = None
        self._offline_en_lock = None
        self.vad: Optional[SileroVAD] = None
        self._load()

    def _load_bilingual_recognizer(self) -> bool:
        """按需加载英文/中英双语流式模型。

        主引擎：双语 Zipformer（干净环境准确率更高）；
        融合引擎：双语流式 Paraformer（嘈杂环境/口音下更稳）。
        两者同时流式解码，按与演讲稿的贴合度择优。
        """
        if not self.cfg.asr_bilingual_enabled:
            self._bilingual_checked = True
            return False
        with self._bilingual_lock:
            if self._bilingual_checked:
                return self.online_bilingual is not None
            self._bilingual_checked = True
            t0 = time.perf_counter()
            try:
                import sherpa_onnx
            except Exception as exc:
                self.info.error = (self.info.error + "；" if self.info.error else "") + f"双语 ASR 不可用：{exc}"
                return False
            d = Path(self.cfg.asr_bilingual_dir)
            files = _find_transducer_files(d) if d.exists() else None
            if files:
                try:
                    enc, dec, joi, tok = files
                    self.online_bilingual = self._from_transducer(enc, dec, joi, tok, int(self.cfg.asr_bilingual_threads))
                    self._tokens_paths["bilingual"] = str(tok)
                    self._tokens_kind["bilingual"] = "transducer"
                    self.info.bilingual_ready = True
                    self.info.bilingual_model = "zipformer-bilingual-zh-en-int8"
                    self.info.bilingual_type = "transducer"
                    self.info.bilingual_load_ms = int((time.perf_counter() - t0) * 1000)
                except Exception as exc:
                    self.info.error = (self.info.error + "；" if self.info.error else "") + f"双语 Zipformer 加载失败：{exc}"
            # 回退 / 融合引擎：流式 Paraformer 双语模型
            fb = Path(self.cfg.asr_bilingual_fallback_dir)
            if fb.exists() and hasattr(sherpa_onnx.OnlineRecognizer, "from_paraformer"):
                try:
                    enc, dec, tok = fb / "encoder.int8.onnx", fb / "decoder.int8.onnx", fb / "tokens.txt"
                    if all(p.exists() for p in (enc, dec, tok)):
                        para = sherpa_onnx.OnlineRecognizer.from_paraformer(
                            tokens=str(tok),
                            encoder=str(enc),
                            decoder=str(dec),
                            num_threads=max(1, int(self.cfg.asr_bilingual_threads)),
                            sample_rate=16000,
                            feature_dim=80,
                            enable_endpoint_detection=True,
                            rule1_min_trailing_silence=self.cfg.asr_rule1_silence,
                            rule2_min_trailing_silence=self.cfg.asr_rule2_silence,
                            rule3_min_utterance_length=9.0,
                            provider="cpu",
                        )
                        if self.online_bilingual is None:
                            self.online_bilingual = para
                            self.info.bilingual_ready = True
                            self.info.bilingual_model = "streaming-paraformer-bilingual"
                            self.info.bilingual_type = "paraformer"
                            self.info.bilingual_load_ms = int((time.perf_counter() - t0) * 1000)
                        elif self.cfg.asr_ensemble_enabled:
                            self.online_bilingual_alt = para
                            self.info.bilingual_alt_ready = True
                            self.info.bilingual_alt_model = "streaming-paraformer-bilingual"
                except Exception as exc:
                    if self.online_bilingual is None:
                        self.info.error = (self.info.error + "；" if self.info.error else "") + f"双语 Paraformer 加载失败：{exc}"
            self.info.bilingual_load_ms = int((time.perf_counter() - t0) * 1000)
            if not self.info.bilingual_ready:
                self.info.error = (self.info.error + "；" if self.info.error else "") + "双语模型均未加载成功"
            return bool(self.online_bilingual is not None)

    def _from_transducer(self, enc, dec, joi, tok, num_threads: int):
        """主引擎统一用 modified_beam_search + 热词分数（支持 per-stream hotwords 偏置）。"""
        kw = dict(
            tokens=str(tok),
            encoder=str(enc),
            decoder=str(dec),
            joiner=str(joi),
            num_threads=max(1, int(num_threads)),
            sample_rate=16000,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=self.cfg.asr_rule1_silence,
            rule2_min_trailing_silence=self.cfg.asr_rule2_silence,
            rule3_min_utterance_length=9.0,
            provider="cpu",
        )
        if getattr(self.cfg, "asr_hotwords_decode", True):
            try:
                return self._sherpa.OnlineRecognizer.from_transducer(
                    decoding_method="modified_beam_search",
                    max_active_paths=max(1, int(getattr(self.cfg, "asr_beam_size", 4))),
                    hotwords_score=float(getattr(self.cfg, "asr_hotwords_score", 1.2)),
                    **kw,
                )
            except Exception:
                pass
        return self._sherpa.OnlineRecognizer.from_transducer(**kw)

    def _load_final_recognizer(self) -> None:
        """加载第二遍离线复核模型（Paraformer-small）。模型缺失时静默跳过。"""
        if not self.cfg.asr_second_pass:
            return
        t0 = time.perf_counter()
        try:
            d = Path(self.cfg.asr_final_dir)
            model = d / "model.int8.onnx"
            tokens = d / "tokens.txt"
            if not model.exists():
                model = d / "model.onnx"
            if not (model.exists() and tokens.exists()):
                return
            import threading
            self.offline = self._sherpa.OfflineRecognizer.from_paraformer(
                paraformer=str(model),
                tokens=str(tokens),
                num_threads=max(1, int(self.cfg.asr_final_threads)),
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self._offline_lock = threading.Lock()
            self.info.final_ready = True
            self.info.final_model = "paraformer-zh-small-int8"
        except Exception as exc:
            self.offline = None
            self.info.final_ready = False
            self.info.error = (self.info.error + "；" if self.info.error else "") + f"二次识别模型不可用：{exc}"
        finally:
            self.info.final_load_ms = int((time.perf_counter() - t0) * 1000)

    def _load_final_en_recognizer(self) -> None:
        """加载英文第二遍离线复核模型（Whisper-tiny.en，可选）。目录/文件缺失时静默跳过。"""
        if not self.cfg.asr_second_pass or not getattr(self.cfg, "asr_final_en_dir", None):
            return
        t0 = time.perf_counter()
        try:
            d = Path(self.cfg.asr_final_en_dir)
            if not d.is_dir():
                return
            files = [p for p in d.iterdir() if p.is_file() and p.suffix == ".onnx"]
            enc = next((p for p in files if "encoder" in p.name.lower()), None)
            dec = next((p for p in files if "decoder" in p.name.lower()), None)
            tokens = next((p for p in d.iterdir() if p.is_file() and p.name.endswith("tokens.txt")), None)
            if not (enc and dec and tokens):
                return
            from_whisper = getattr(self._sherpa.OfflineRecognizer, "from_whisper", None)
            if from_whisper is None:
                return
            import threading
            self.offline_en = from_whisper(
                encoder=str(enc),
                decoder=str(dec),
                tokens=str(tokens),
                language="en",
                task="transcribe",
                num_threads=max(1, int(getattr(self.cfg, "asr_final_en_threads", 2))),
                decoding_method="greedy_search",
                provider="cpu",
            )
            self._offline_en_lock = threading.Lock()
            self.info.final_en_ready = True
            self.info.final_en_model = f"whisper-en ({enc.name}/{dec.name})"
        except Exception as exc:
            self.offline_en = None
            self._offline_en_lock = None
            self.info.final_en_ready = False
            self.info.error = (self.info.error + "；" if self.info.error else "") + f"英文二次识别模型不可用：{exc}"
        finally:
            self.info.final_en_load_ms = int((time.perf_counter() - t0) * 1000)

    def _load(self) -> None:
        models_dir = Path(self.cfg.models_dir)
        t0 = time.perf_counter()
        try:
            import sherpa_onnx
            self._sherpa = sherpa_onnx
        except Exception as exc:
            self.info.error = f"sherpa-onnx 未安装或加载失败：{exc}"
            return

        candidates = [
            ("zipformer-zh-14M", "transducer", models_dir / "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"),
        ]
        loaded = False
        last_err = ""
        for name, kind, d in candidates:
            if not d.exists():
                continue
            try:
                if kind == "transducer":
                    enc = d / "encoder.onnx"
                    dec = d / "decoder.onnx"
                    joi = d / "joiner.onnx"
                    tok = d / "tokens.txt"
                    if not all(p.exists() for p in (enc, dec, joi, tok)):
                        last_err = f"{name} 模型文件不完整"
                        continue
                    self.online = self._from_transducer(enc, dec, joi, tok, self.cfg.asr_num_threads)
                    self._tokens_paths["zh"] = str(tok)
                    self._tokens_kind["zh"] = "transducer"
                    self.info.asr_model = name
                    self.info.asr_type = kind
                    loaded = True
                    break
            except Exception as exc:
                last_err = f"{name} 加载失败：{exc}"

        # 备用：流式 Paraformer 双语模型
        if not loaded:
            d = models_dir / "sherpa-onnx-streaming-paraformer-bilingual-zh-en"
            try:
                if d.exists() and hasattr(sherpa_onnx.OnlineRecognizer, "from_paraformer"):
                    enc = d / "encoder.int8.onnx"
                    dec = d / "decoder.int8.onnx"
                    tok = d / "tokens.txt"
                    if all(p.exists() for p in (enc, dec, tok)):
                        self.online = sherpa_onnx.OnlineRecognizer.from_paraformer(
                            tokens=str(tok),
                            encoder=str(enc),
                            decoder=str(dec),
                            num_threads=self.cfg.asr_num_threads,
                            sample_rate=16000,
                            feature_dim=80,
                            enable_endpoint_detection=True,
                            rule1_min_trailing_silence=self.cfg.asr_rule1_silence,
                            rule2_min_trailing_silence=self.cfg.asr_rule2_silence,
                            rule3_min_utterance_length=9.0,
                            provider="cpu",
                        )
                        self.info.asr_model = "streaming-paraformer-bilingual"
                        self.info.asr_type = "paraformer"
                        self._tokens_kind["zh"] = "paraformer"
                        loaded = True
            except Exception as exc:
                last_err = f"paraformer 加载失败：{exc}"

        self.info.asr_ready = bool(loaded and self.online is not None)
        self.info.asr_load_ms = int((time.perf_counter() - t0) * 1000)
        if not self.info.asr_ready:
            self.info.error = last_err or "未在 models/ 中找到可用的流式识别模型"

        # 第二遍：离线 Paraformer（端点/静音后只重解当前句，约 60–120 ms）
        self._load_final_recognizer()
        # 第二遍（英文，可选）：离线 Whisper-tiny.en，提升英文句子收句准确率
        self._load_final_en_recognizer()

        # VAD
        tv = time.perf_counter()
        vad_path = models_dir / "silero_vad.onnx"
        if vad_path.exists():
            self.vad = SileroVAD(vad_path)
            self.info.vad_ready = bool(self.vad.available)
            if not self.vad.available:
                self.info.error = (self.info.error + "；" if self.info.error else "") + self.vad.error
        else:
            self.vad = SileroVAD(None, session=None)
        self.info.vad_load_ms = int((time.perf_counter() - tv) * 1000)

    # ---------- 流式识别接口 ----------
    def _rec_for(self, lang: str = "zh"):
        if lang == "bilingual":
            if not self._bilingual_checked:
                self._load_bilingual_recognizer()
            if self.online_bilingual is not None:
                return self.online_bilingual
        return self.online

    def encode_hotwords(self, phrases: list[str], lang: str = "zh") -> str:
        """把稿本热词原词表编码成模型可直接使用的 hotwords 字符串（缓存）。"""
        if not phrases or not getattr(self.cfg, "asr_hotwords_decode", True):
            return ""
        key_lang = "bilingual" if lang == "bilingual" else "zh"
        tok_path = self._tokens_paths.get(key_lang, "")
        if not tok_path or self._tokens_kind.get(key_lang) != "transducer":
            return ""
        cache_key = (tok_path, tuple(phrases))
        cached = self._hotword_encode_cache.get(cache_key)
        if cached is not None:
            return cached
        encoded = encode_hotwords(phrases, tok_path)
        if len(self._hotword_encode_cache) > 24:
            self._hotword_encode_cache.clear()
        self._hotword_encode_cache[cache_key] = encoded
        return encoded

    def new_stream(self, hotwords: Optional[str] = None, lang: str = "zh"):
        rec = self._rec_for(lang)
        if rec is None:
            return None
        if hotwords and getattr(self.cfg, "asr_hotwords_decode", True):
            # 仅主引擎（transducer + modified_beam_search）支持解码期热词偏置
            kind = "bilingual" if lang == "bilingual" else "zh"
            if self._tokens_kind.get(kind) == "transducer" and rec is self._rec_for(lang):
                try:
                    return rec.create_stream(hotwords=hotwords)
                except Exception:
                    pass
        return rec.create_stream()

    def new_alt_stream(self):
        """双语稿第二路流式引擎（Paraformer），用于和主引擎并行识别择优。"""
        if self.online_bilingual_alt is None:
            return None
        return self.online_bilingual_alt.create_stream()

    def accept_alt_waveform(self, stream, samples: np.ndarray) -> None:
        """只把音频塞进备路缓冲，不解码（双引擎按需解码，省 CPU）。"""
        if self.online_bilingual_alt is None or stream is None:
            return
        if len(samples) > 0:
            stream.accept_waveform(16000, samples.astype(np.float32, copy=False))

    def decode_alt_stream(self, stream) -> Optional[str]:
        """把备路已缓冲但未解码的帧解码完并返回当前结果。"""
        if self.online_bilingual_alt is None or stream is None:
            return None
        try:
            while self.online_bilingual_alt.is_ready(stream):
                self.online_bilingual_alt.decode_stream(stream)
            return self.online_bilingual_alt.get_result(stream) or ""
        except Exception:
            return ""

    def accept_and_decode_alt(self, stream, samples: np.ndarray) -> Optional[str]:
        if self.online_bilingual_alt is None or stream is None:
            return None
        self.accept_alt_waveform(stream, samples)
        return self.decode_alt_stream(stream)

    def reset_stream_alt(self, stream) -> None:
        if self.online_bilingual_alt is None or stream is None:
            return
        try:
            self.online_bilingual_alt.reset(stream)
        except Exception:
            pass

    def refine(self, audio: np.ndarray, fallback: str = "", lang: str = "zh") -> str:
        """第二遍离线复核：用更稳的离线模型重解当前整句；失败返回流式结果。

        中文句子用中文离线 Paraformer 复核；英文句子（或双语稿里的英文句）
        在已下载可选的 Whisper-tiny.en 时用它复核，否则保持流式结果不变。
        """
        use_en = lang == "en"
        if lang == "bilingual":
            from .lang import detect_script_language
            det = detect_script_language(fallback or "")
            if det == "zh":
                use_en = False
            elif det == "en":
                use_en = True
            else:
                return fallback
        rec = self.offline_en if use_en else self.offline
        lock = self._offline_en_lock if use_en else self._offline_lock
        if rec is None or lock is None or audio is None:
            return fallback
        try:
            x = np.asarray(audio, dtype=np.float32).reshape(-1)
            if x.size < 3200:  # < 0.2s 不值得复核
                return fallback
            max_samples = 16000 * 20
            if x.size > max_samples:
                x = x[-max_samples:]
            with lock:
                stream = rec.create_stream()
                stream.accept_waveform(16000, np.ascontiguousarray(x))
                rec.decode_stream(stream)
                text = (stream.result.text or "").strip()
            return text or fallback
        except Exception:
            return fallback

    def accept_and_decode(self, stream, samples: np.ndarray, lang: str = "zh") -> tuple[str, bool]:
        rec = self._rec_for(lang)
        if stream is None or rec is None:
            return "", False
        if len(samples) > 0:
            stream.accept_waveform(16000, samples.astype(np.float32, copy=False))
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        try:
            text = rec.get_result(stream) or ""
        except Exception:
            text = ""
        try:
            endpoint = bool(rec.is_endpoint(stream))
        except Exception:
            endpoint = False
        return text, endpoint

    def reset_stream(self, stream, lang: str = "zh") -> None:
        rec = self._rec_for(lang)
        if stream is not None and rec is not None:
            try:
                rec.reset(stream)
            except Exception:
                pass

    def status(self) -> dict:
        return self.info.to_dict()


_engine_singleton: Optional[SpeechEngine] = None


def get_engine() -> SpeechEngine:
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = SpeechEngine(settings)
    return _engine_singleton
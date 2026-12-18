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
        self.offline = None
        self._offline_lock = None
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
                    self.online_bilingual = sherpa_onnx.OnlineRecognizer.from_transducer(
                        tokens=str(tok),
                        encoder=str(enc),
                        decoder=str(dec),
                        joiner=str(joi),
                        num_threads=max(1, int(self.cfg.asr_bilingual_threads)),
                        sample_rate=16000,
                        feature_dim=80,
                        enable_endpoint_detection=True,
                        rule1_min_trailing_silence=self.cfg.asr_rule1_silence,
                        rule2_min_trailing_silence=self.cfg.asr_rule2_silence,
                        rule3_min_utterance_length=9.0,
                        provider="cpu",
                    )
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
                    self.online = sherpa_onnx.OnlineRecognizer.from_transducer(
                        tokens=str(tok),
                        encoder=str(enc),
                        decoder=str(dec),
                        joiner=str(joi),
                        num_threads=self.cfg.asr_num_threads,
                        sample_rate=16000,
                        feature_dim=80,
                        enable_endpoint_detection=True,
                        rule1_min_trailing_silence=self.cfg.asr_rule1_silence,
                        rule2_min_trailing_silence=self.cfg.asr_rule2_silence,
                        rule3_min_utterance_length=9.0,
                        provider="cpu",
                    )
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
                        loaded = True
            except Exception as exc:
                last_err = f"paraformer 加载失败：{exc}"

        self.info.asr_ready = bool(loaded and self.online is not None)
        self.info.asr_load_ms = int((time.perf_counter() - t0) * 1000)
        if not self.info.asr_ready:
            self.info.error = last_err or "未在 models/ 中找到可用的流式识别模型"

        # 第二遍：离线 Paraformer（端点/静音后只重解当前句，约 60–120 ms）
        self._load_final_recognizer()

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

    def new_stream(self, hotwords: Optional[str] = None, lang: str = "zh"):
        rec = self._rec_for(lang)
        if rec is None:
            return None
        # 注：贪心解码的流式模型对 hotwords 参数要求 modified_beam_search，容易报错；
        # 会话级热词由 backend/hotwords.py 在转写后按稿本纠错，效果等价且零额外延迟。
        return rec.create_stream()

    def new_alt_stream(self):
        """双语稿第二路流式引擎（Paraformer），用于和主引擎并行识别择优。"""
        if self.online_bilingual_alt is None:
            return None
        return self.online_bilingual_alt.create_stream()

    def accept_and_decode_alt(self, stream, samples: np.ndarray) -> Optional[str]:
        if self.online_bilingual_alt is None or stream is None:
            return None
        if len(samples) > 0:
            stream.accept_waveform(16000, samples.astype(np.float32, copy=False))
        while self.online_bilingual_alt.is_ready(stream):
            self.online_bilingual_alt.decode_stream(stream)
        try:
            return self.online_bilingual_alt.get_result(stream) or ""
        except Exception:
            return ""

    def reset_stream_alt(self, stream) -> None:
        if self.online_bilingual_alt is None or stream is None:
            return
        try:
            self.online_bilingual_alt.reset(stream)
        except Exception:
            pass

    def refine(self, audio: np.ndarray, fallback: str = "", lang: str = "zh") -> str:
        """第二遍离线复核：用更稳的离线模型重解当前整句；失败返回流式结果。

        中文稿与双语稿里的中文句子使用中文离线 Paraformer 复核；
        英文句子没有对应离线模型时直接返回双语流式结果，避免被中文模型误改。
        """
        if self.offline is None or self._offline_lock is None or audio is None:
            return fallback
        if lang == "bilingual":
            from .lang import detect_script_language
            # 仅当流式结果明显是中文句子时才用中文离线模型复核
            if detect_script_language(fallback or "") != "zh":
                return fallback
        try:
            x = np.asarray(audio, dtype=np.float32).reshape(-1)
            if x.size < 3200:  # < 0.2s 不值得复核
                return fallback
            max_samples = 16000 * 20
            if x.size > max_samples:
                x = x[-max_samples:]
            with self._offline_lock:
                stream = self.offline.create_stream()
                stream.accept_waveform(16000, np.ascontiguousarray(x))
                self.offline.decode_stream(stream)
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
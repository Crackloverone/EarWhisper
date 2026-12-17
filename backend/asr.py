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


class SpeechEngine:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg
        self.info = EngineInfo()
        self.online = None
        self.offline = None
        self._offline_lock = None
        self.vad: Optional[SileroVAD] = None
        self._load()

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
    def new_stream(self, hotwords: Optional[str] = None):
        if not self.info.asr_ready or self.online is None:
            return None
        # 注：贪心解码的流式模型对 hotwords 参数要求 modified_beam_search，容易报错；
        # 会话级热词由 backend/hotwords.py 在转写后按稿本纠错，效果等价且零额外延迟。
        return self.online.create_stream()

    def refine(self, audio: np.ndarray, fallback: str = "") -> str:
        """第二遍离线复核：用更稳的离线模型重解当前整句；失败返回流式结果。"""
        if self.offline is None or self._offline_lock is None or audio is None:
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

    def accept_and_decode(self, stream, samples: np.ndarray) -> tuple[str, bool]:
        if stream is None or self.online is None:
            return "", False
        if len(samples) > 0:
            stream.accept_waveform(16000, samples.astype(np.float32, copy=False))
        while self.online.is_ready(stream):
            self.online.decode_stream(stream)
        try:
            text = self.online.get_result(stream) or ""
        except Exception:
            text = ""
        try:
            endpoint = bool(self.online.is_endpoint(stream))
        except Exception:
            endpoint = False
        return text, endpoint

    def reset_stream(self, stream) -> None:
        if stream is not None and self.online is not None:
            try:
                self.online.reset(stream)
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
"""声纹识别门控：开局默默记录讲者声纹，之后只把讲者本人的声音送入 ASR/对齐。

模型：3dspeaker ERes2Net-base SV zh-cn 16k（sherpa-onnx SpeakerEmbeddingExtractor）。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import settings

SAMPLE_RATE = 16000


class SpeakerVerifier:
    """共享的声纹向量提取器（512 维余弦相似度）。"""

    def __init__(self, model_path: Optional[Path] = None, num_threads: int = 2, enabled: bool = True):
        self.enabled = bool(enabled)
        self.available = False
        self.model_path = str(model_path or settings.speaker_model)
        self.dim = 512
        self.error = ""
        self.load_ms = 0
        self._extractor = None
        self._lock = threading.Lock()
        self._load(num_threads)

    def _load(self, num_threads: int) -> None:
        if not self.enabled:
            self.error = "声纹识别已关闭"
            return
        t0 = time.perf_counter()
        try:
            if not Path(self.model_path).exists():
                self.error = f"声纹模型不存在：{self.model_path}"
                return
            import sherpa_onnx
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=self.model_path,
                num_threads=max(1, int(num_threads)),
                debug=False,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            self.dim = int(self._extractor.dim)
            self.available = self._extractor is not None and self.dim > 0
            if not self.available:
                self.error = "声纹模型未就绪"
        except Exception as exc:
            self._extractor = None
            self.available = False
            self.error = f"声纹模型加载失败：{exc}"
        finally:
            self.load_ms = int((time.perf_counter() - t0) * 1000)

    def embed(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """输入 16k 单声道 float32 语音，返回 L2 归一化的 512 维声纹向量。"""
        if not self.available or self._extractor is None:
            return None
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size < int(SAMPLE_RATE * 0.35):
            return None
        # 最多取 3 秒，避免长句拖慢实时链路
        max_n = int(SAMPLE_RATE * 3.0)
        if x.size > max_n:
            x = x[-max_n:]
        try:
            with self._lock:
                stream = self._extractor.create_stream()
                stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(x))
                stream.input_finished()
                emb = np.asarray(self._extractor.compute(stream), dtype=np.float32).reshape(-1)
        except Exception as exc:
            self.error = f"声纹提取失败：{exc}"
            return None
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8:
            return None
        return emb / norm

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None:
            return 0.0
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return 0.0
        return max(-1.0, min(1.0, float(np.dot(a, b) / denom)))

    def status(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "available": bool(self.available),
            "model": "3dspeaker_eres2net_base_sv_zh_cn_16k",
            "dim": int(self.dim),
            "threshold": float(settings.speaker_threshold),
            "load_ms": int(self.load_ms),
            "error": self.error,
        }


class SpeakerGate:
    """单会话声纹门控状态机。

    - 开头累计讲者约 2 秒语音，静默提取声纹（enrolled）。
    - 之后每 0.7 秒做一次余弦相似度校验：
      * 相似度 >= 阈值：送入 ASR；rejected 状态下重新通过时返回 replay，把这一小段补送 ASR。
      * 相似度 < 阈值：返回 reject（首次）/ drop，绝不把这段声音送进识别与对齐。
    """

    def __init__(
        self,
        verifier: Optional[SpeakerVerifier],
        threshold: Optional[float] = None,
        enroll_seconds: Optional[float] = None,
        probe_seconds: Optional[float] = None,
    ):
        self.verifier = verifier if (verifier is not None and getattr(verifier, "available", False)) else None
        self.enabled = self.verifier is not None
        self.threshold = float(threshold if threshold is not None else settings.speaker_threshold)
        self.enroll_seconds = float(enroll_seconds if enroll_seconds is not None else settings.speaker_enroll_seconds)
        self.probe_seconds = float(probe_seconds if probe_seconds is not None else settings.speaker_probe_seconds)
        self.enroll_target = max(int(SAMPLE_RATE * 0.5), int(SAMPLE_RATE * self.enroll_seconds))
        self.probe_target = max(int(SAMPLE_RATE * 0.35), int(SAMPLE_RATE * self.probe_seconds))
        self.reset()

    def reset(self) -> None:
        self.enrolled = False
        self.voiceprint: Optional[np.ndarray] = None
        self.status = "enrolling" if self.enabled else "disabled"
        self.last_similarity: Optional[float] = None
        self.enroll_buf: list[np.ndarray] = []
        self.enroll_len = 0
        self.probe_buf: list[np.ndarray] = []
        self.probe_len = 0
        self.silence_samples = 0
        self.rejected_count = 0

    def clear_probe(self) -> None:
        """暂停/手动跳转后清空当前校验窗口，但保留已记住的声纹。"""
        self.probe_buf = []
        self.probe_len = 0
        self.silence_samples = 0

    def _embed(self, chunks: list[np.ndarray]) -> Optional[np.ndarray]:
        if not chunks or self.verifier is None:
            return None
        try:
            x = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        except Exception:
            return None
        return self.verifier.embed(x)

    def feed(self, samples: np.ndarray, voiced: bool) -> dict:
        """处理一个音频块。

        返回 action:
          - pass: 正常送入 ASR（附 samples=当前块）
          - replay: 从 rejected 恢复为讲者本人，把缓冲的这一小段补送 ASR（附 samples=缓冲音频）
          - reject: 首次判定为非讲者，调用方需回滚本轮暂存进度并重置 ASR
          - drop: 仍为非讲者，直接丢弃
        """
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not self.enabled:
            return {"action": "pass", "samples": x, "event": None, "similarity": None}

        if not voiced:
            self.silence_samples += int(x.size)
            if self.silence_samples >= int(SAMPLE_RATE * 0.45):
                # 说话人切换通常发生在停顿之后：清空窗口，避免把两个人的声音混在一个向量里
                self.clear_probe()
            if self.enrolled and self.status == "rejected":
                return {"action": "drop", "samples": np.zeros(0, dtype=np.float32), "event": None, "similarity": self.last_similarity}
            return {"action": "pass", "samples": x, "event": None, "similarity": self.last_similarity}

        self.silence_samples = 0

        if not self.enrolled:
            self.enroll_buf.append(x)
            self.enroll_len += int(x.size)
            if self.enroll_len >= self.enroll_target:
                emb = self._embed(self.enroll_buf)
                if emb is not None:
                    self.voiceprint = emb
                    self.enrolled = True
                    self.status = "verified"
                    self.last_similarity = 1.0
                    self.enroll_buf = []
                    self.enroll_len = 0
                    return {"action": "pass", "samples": x, "event": "enrolled", "similarity": 1.0}
                # 提取失败：继续累计，最多 6 秒，避免无限缓存
                if self.enroll_len > int(SAMPLE_RATE * 6):
                    self.enroll_buf = self.enroll_buf[-int(SAMPLE_RATE * 3):]
                    self.enroll_len = sum(int(c.size) for c in self.enroll_buf)
            return {"action": "pass", "samples": x, "event": None, "similarity": None}

        self.probe_buf.append(x)
        self.probe_len += int(x.size)
        if self.probe_len < self.probe_target:
            if self.status == "rejected":
                return {"action": "drop", "samples": np.zeros(0, dtype=np.float32), "event": None, "similarity": self.last_similarity}
            return {"action": "pass", "samples": x, "event": None, "similarity": self.last_similarity}

        window = self.probe_buf[0] if len(self.probe_buf) == 1 else np.concatenate(self.probe_buf)
        self.probe_buf = []
        self.probe_len = 0
        emb = self.verifier.embed(window) if self.verifier is not None else None
        sim = SpeakerVerifier.similarity(self.voiceprint, emb) if emb is not None else 0.0
        self.last_similarity = round(float(sim), 3)
        if sim >= self.threshold:
            if self.status == "rejected":
                self.status = "verified"
                return {"action": "replay", "samples": window, "event": "accepted", "similarity": self.last_similarity}
            self.status = "verified"
            return {"action": "pass", "samples": x, "event": "window_ok", "similarity": self.last_similarity}

        if self.status == "rejected":
            return {"action": "drop", "samples": np.zeros(0, dtype=np.float32), "event": None, "similarity": self.last_similarity}
        self.status = "rejected"
        self.rejected_count += 1
        return {"action": "reject", "samples": np.zeros(0, dtype=np.float32), "event": "rejected", "similarity": self.last_similarity}

    def state_dict(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "status": self.status,
            "enrolled": bool(self.enrolled),
            "threshold": round(self.threshold, 3),
            "last_similarity": self.last_similarity,
            "rejected_count": int(self.rejected_count),
            "enroll_seconds": round(self.enroll_seconds, 2),
            "probe_seconds": round(self.probe_seconds, 2),
        }


_speaker_singleton: Optional[SpeakerVerifier] = None
_speaker_lock = threading.Lock()


def get_speaker() -> SpeakerVerifier:
    global _speaker_singleton
    with _speaker_lock:
        if _speaker_singleton is None:
            _speaker_singleton = SpeakerVerifier(
                model_path=settings.speaker_model,
                num_threads=settings.speaker_num_threads,
                enabled=settings.speaker_enabled,
            )
        return _speaker_singleton
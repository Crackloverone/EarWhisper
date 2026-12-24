"""声纹识别门控：开局默默记录讲者声纹，之后只把讲者本人的声音送入 ASR/对齐。

模型：3dspeaker ERes2Net-base SV zh-cn 16k（sherpa-onnx SpeakerEmbeddingExtractor）。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import settings

SAMPLE_RATE = 16000


class SpeakerVerifier:
    """共享的声纹向量提取器（512 维余弦相似度）+ 本机预录声纹档案管理。"""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        num_threads: int = 2,
        enabled: bool = True,
        profile_path: Optional[Path] = None,
    ):
        self.enabled = bool(enabled)
        self.available = False
        self.model_path = str(model_path or settings.speaker_model)
        self.profile_path = Path(profile_path or (settings.data_dir / "speaker_profile.json"))
        self.dim = 512
        self.error = ""
        self.load_ms = 0
        self._extractor = None
        self._lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._saved_profile: Optional[dict] = None
        self._load(num_threads)
        self._load_saved_profile()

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

    # ---------- 预录声纹档案（持久化到 data/speaker_profile.json） ----------
    def _load_saved_profile(self) -> None:
        with self._profile_lock:
            self._saved_profile = None
            if not self.profile_path.exists():
                return
            try:
                data = json.loads(self.profile_path.read_text(encoding="utf-8"))
                vec = data.get("embedding")
                if not isinstance(vec, list) or not vec:
                    return
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(arr))
                if norm <= 1e-8 or (self.dim > 0 and arr.size != self.dim):
                    return
                self._saved_profile = {
                    "embedding": arr / norm,
                    "updated_at": float(data.get("updated_at") or 0.0),
                    "duration_seconds": float(data.get("duration_seconds") or 0.0),
                    "dim": int(arr.size),
                }
            except Exception:
                self._saved_profile = None

    def get_saved_voiceprint(self) -> Optional[np.ndarray]:
        with self._profile_lock:
            if not self._saved_profile:
                return None
            return self._saved_profile["embedding"].copy()

    def profile_info(self) -> dict:
        with self._profile_lock:
            if not self._saved_profile:
                return {"has_profile": False, "updated_at": None, "duration_seconds": 0.0}
            return {
                "has_profile": True,
                "updated_at": self._saved_profile["updated_at"],
                "duration_seconds": round(float(self._saved_profile["duration_seconds"]), 2),
            }

    def enroll_profile(self, samples: np.ndarray) -> dict:
        """用上台前录制的 2–4 秒本人语音提取并持久化声纹档案。"""
        if not self.available or self._extractor is None:
            raise RuntimeError(self.error or "声纹模型未就绪")
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        duration = float(x.size) / float(SAMPLE_RATE)
        if x.size < int(SAMPLE_RATE * 0.8):
            raise ValueError("录制语音过短，请清晰朗读 2–3 秒")
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        if rms < 0.005:
            raise ValueError("没有检测到清晰人声，请靠近麦克风重试")
        emb = self.embed(x)
        if emb is None:
            raise RuntimeError(self.error or "声纹提取失败，请重新录制")
        now = time.time()
        payload = {
            "version": 1,
            "model": "3dspeaker_eres2net_base_sv_zh_cn_16k",
            "dim": int(emb.size),
            "duration_seconds": round(duration, 2),
            "updated_at": now,
            "embedding": [round(float(v), 6) for v in emb.tolist()],
        }
        with self._profile_lock:
            self.profile_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.profile_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.profile_path)
            self._saved_profile = {
                "embedding": emb.copy(),
                "updated_at": now,
                "duration_seconds": duration,
                "dim": int(emb.size),
            }
        return self.profile_info()

    def clear_profile(self) -> dict:
        with self._profile_lock:
            self._saved_profile = None
            try:
                if self.profile_path.exists():
                    self.profile_path.unlink()
            except OSError:
                pass
        return self.profile_info()

    def status(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "available": bool(self.available),
            "model": "3dspeaker_eres2net_base_sv_zh_cn_16k",
            "dim": int(self.dim),
            "threshold": float(settings.speaker_threshold),
            "load_ms": int(self.load_ms),
            "error": self.error,
            "profile": self.profile_info(),
        }


class SpeakerGate:
    """单会话声纹门控状态机。

    防开场误录机制：
    - 若用户已提前预录个人声纹档案，开局直接进入 verified 状态，绝不误录主持人/评委；
    - 否则在静默自动注册模式下，若开启 require_script_match，仅当语音已匹配到稿件内容后
      才锁定讲者声纹（未匹配稿件前只保留极短滚动尾窗，避免把开场报幕人录成讲者）。
    - 锁定后每 0.7 秒做一次余弦相似度校验：
      * 相似度 >= 阈值：送入 ASR；rejected 状态下重新通过时返回 replay，把这一小段补送 ASR。
      * 相似度 < 阈值：返回 reject（首次）/ drop，绝不把这段声音送进识别与对齐。
    """

    def __init__(
        self,
        verifier: Optional[SpeakerVerifier],
        threshold: Optional[float] = None,
        enroll_seconds: Optional[float] = None,
        probe_seconds: Optional[float] = None,
        enabled: bool = True,
        require_script_match: bool = False,
        use_saved_profile: bool = True,
    ):
        self.verifier = verifier if (verifier is not None and getattr(verifier, "available", False)) else None
        self.available = self.verifier is not None
        self.enabled = bool(enabled and self.available)
        self.base_threshold = max(0.15, min(0.75, float(threshold if threshold is not None else settings.speaker_threshold)))
        self.lang_factor = 1.0
        self.language = "zh"
        self.adaptive = False
        self.soft_ratio = max(0.5, min(0.98, float(getattr(settings, "speaker_soft_ratio", 0.78))))
        self.threshold = self._compute_threshold()
        self.enroll_seconds = float(enroll_seconds if enroll_seconds is not None else settings.speaker_enroll_seconds)
        self.probe_seconds = float(probe_seconds if probe_seconds is not None else settings.speaker_probe_seconds)
        self.require_script_match = bool(require_script_match)
        self.use_saved_profile = bool(use_saved_profile)
        self.enroll_target = max(int(SAMPLE_RATE * 0.5), int(SAMPLE_RATE * self.enroll_seconds))
        self.probe_target = max(int(SAMPLE_RATE * 0.35), int(SAMPLE_RATE * self.probe_seconds))
        self._pre_match_cap = int(SAMPLE_RATE * 0.45)
        self.relative_margin: float = 0.0          # >0 时开启相对裕量：与旁人参照质心比较，防“像本人的旁人”混入
        self.progress_gated_update: bool = False   # True 时仅在对齐推进信任窗内做高置信质心 EMA
        self.progress_trust_until: float = 0.0
        self.other_centroids: list[np.ndarray] = []
        self.margin_rejects: int = 0
        self.blocked_ema_updates: int = 0
        self._reset_other_centroids()
        self.reset()

    def set_enabled(self, enabled: bool) -> None:
        want = bool(enabled and self.available)
        if want == self.enabled:
            return
        self.enabled = want
        if not self.enabled:
            self.status = "disabled"
            self.clear_probe()
        else:
            if self.enrolled and self.voiceprint is not None:
                self.status = "verified"
            else:
                self.status = "waiting_script" if self.require_script_match and not self.script_matched else "enrolling"

    def set_require_script_match(self, required: bool) -> None:
        """切换“是否必须等稿件对齐后才锁定讲者声纹”。

        背诵模式在演讲稿阶段就允许自动采集本人声纹：开口背诵即开始累计，
        约 2 秒完成锁定；锁定后相似度不足的他人声音会被拒绝，不再送入识别。
        """
        required = bool(required)
        if required == self.require_script_match:
            return
        self.require_script_match = required
        if required:
            if not self.enrolled:
                self.script_matched = False
                self.enroll_buf = []
                self.enroll_len = 0
                if self.enabled:
                    self.status = "waiting_script"
        else:
            self.script_matched = True
            if self.enabled and not self.enrolled and self.status == "waiting_script":
                self.status = "enrolling"

    def _compute_threshold(self) -> float:
        return max(0.15, min(0.75, round(float(self.base_threshold) * float(self.lang_factor), 3)))

    def set_threshold(self, threshold: float) -> None:
        try:
            self.base_threshold = max(0.15, min(0.75, round(float(threshold), 3)))
            self.threshold = self._compute_threshold()
        except (TypeError, ValueError):
            pass

    def set_language(self, lang: str) -> None:
        """按稿本语言自适应调整阈值：英文/双语稿用中文声纹模型时适当放宽，减轻口音/语调波动误拒。"""
        self.language = lang or "zh"
        if self.language == "zh":
            self.lang_factor = 1.0
            self.adaptive = False
        else:
            self.lang_factor = max(0.6, min(1.0, float(getattr(settings, "speaker_lang_factor_en", 0.86))))
            self.adaptive = True
        self.threshold = self._compute_threshold()

    def remember(self) -> None:
        """重新记住当前讲者的声音：丢弃旧档案引用，立即从接下来的语音重新自动注册。"""
        self.reset(use_saved_profile=False)
        self.script_matched = True
        self.enroll_buf = []
        self.enroll_len = 0
        self.enroll_source = None
        if self.enabled:
            self.status = "enrolling"

    def mark_script_matched(self) -> None:
        """由会话对齐器通知：已识别到讲者正在读稿本，允许完成自动声纹锁定。"""
        if self.script_matched:
            return
        self.script_matched = True
        if self.enabled and not self.enrolled and self.status == "waiting_script":
            self.status = "enrolling"

    def reset(self, use_saved_profile: Optional[bool] = None) -> None:
        allow_saved = self.use_saved_profile if use_saved_profile is None else bool(use_saved_profile)
        self.enrolled = False
        self.enroll_source: Optional[str] = None
        self.voiceprint: Optional[np.ndarray] = None
        self.script_matched = not self.require_script_match
        self.last_similarity: Optional[float] = None
        self.enroll_buf: list[np.ndarray] = []
        self.enroll_len = 0
        self.probe_buf: list[np.ndarray] = []
        self.probe_len = 0
        self.silence_samples = 0
        self.rejected_count = 0

        saved = None
        if allow_saved and self.verifier is not None:
            getter = getattr(self.verifier, "get_saved_voiceprint", None)
            if callable(getter):
                try:
                    saved = getter()
                except Exception:
                    saved = None

        if saved is not None:
            self.voiceprint = saved
            self.enrolled = True
            self.enroll_source = "profile"
            self.last_similarity = 1.0
            self.status = "verified" if self.enabled else "disabled"
        elif not self.enabled:
            self.status = "disabled"
        else:
            self.status = "waiting_script" if self.require_script_match else "enrolling"

    def _reset_other_centroids(self) -> None:
        self.other_centroids = []

    def set_relative_margin(self, margin: float) -> None:
        self.relative_margin = max(0.0, min(0.35, float(margin)))

    def set_progress_gated_update(self, enabled: bool) -> None:
        self.progress_gated_update = bool(enabled)
        if not enabled:
            self.progress_trust_until = 0.0

    def note_progress(self) -> None:
        """对齐游标真实推进：证明当前说话的正是讲者本人在讲稿，打开 4 秒质心更新信任窗。"""
        self.progress_trust_until = __import__("time").monotonic() + 4.0

    def note_playback(self) -> None:
        """耳语/TTS 播报期间关闭质心更新信任窗，防止耳语残余回声或学生接话污染模型。"""
        self.progress_trust_until = 0.0

    def _record_other_centroid(self, emb: Optional[np.ndarray]) -> None:
        if emb is None:
            return
        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        nrm = float(np.linalg.norm(arr))
        if nrm < 1e-8:
            return
        arr = arr / nrm
        for i, old in enumerate(self.other_centroids):
            if SpeakerVerifier.similarity(old, arr) >= 0.72:
                merged = 0.8 * old + 0.2 * arr
                m = float(np.linalg.norm(merged))
                if m > 1e-8:
                    self.other_centroids[i] = merged / m
                return
        self.other_centroids.append(arr)
        if len(self.other_centroids) > 6:
            self.other_centroids.pop(0)

    def clear_probe(self) -> None:
        """暂停/手动跳转后清空当前校验窗口，但保留已记住的声纹。"""
        self.probe_buf = []
        self.probe_len = 0
        self.silence_samples = 0

    def _trim_enroll_buf(self, max_samples: int) -> None:
        while self.enroll_buf and self.enroll_len > max_samples:
            old = self.enroll_buf.pop(0)
            self.enroll_len -= int(old.size)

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
                # 尚未匹配稿本前的停顿（例如主持人报幕结束后的静音）直接丢弃缓冲，避免污染讲者声纹
                if not self.enrolled and not self.script_matched:
                    self.enroll_buf = []
                    self.enroll_len = 0
            if self.enrolled and self.status == "rejected":
                return {"action": "drop", "samples": np.zeros(0, dtype=np.float32), "event": None, "similarity": self.last_similarity}
            return {"action": "pass", "samples": x, "event": None, "similarity": self.last_similarity}

        self.silence_samples = 0

        if not self.enrolled:
            self.enroll_buf.append(x)
            self.enroll_len += int(x.size)
            if not self.script_matched:
                # 还没对齐到稿件内容：只保留极短滚动尾窗，绝不锁定非讲者声纹
                self.status = "waiting_script"
                self._trim_enroll_buf(self._pre_match_cap)
                return {"action": "pass", "samples": x, "event": None, "similarity": None}
            self.status = "enrolling"
            if self.enroll_len >= self.enroll_target:
                emb = self._embed(self.enroll_buf)
                if emb is not None:
                    self.voiceprint = emb
                    self.enrolled = True
                    self.enroll_source = "auto"
                    self.status = "verified"
                    self.last_similarity = 1.0
                    self.enroll_buf = []
                    self.enroll_len = 0
                    return {"action": "pass", "samples": x, "event": "enrolled", "similarity": 1.0}
                # 提取失败：继续累计，最多 6 秒，避免无限缓存
                if self.enroll_len > int(SAMPLE_RATE * 6):
                    self._trim_enroll_buf(int(SAMPLE_RATE * 3))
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
        other_sim = 0.0
        if self.relative_margin > 0 and self.other_centroids and emb is not None:
            other_sim = max(SpeakerVerifier.similarity(c, emb) for c in self.other_centroids)
        # 相对裕量判定：若存在声纹与“旁人参照”更接近且本人匹配并非铁证（< threshold+0.12），判为旁人
        margin_fail = (
            self.relative_margin > 0
            and bool(self.other_centroids)
            and (sim - other_sim) < self.relative_margin
            and sim < self.threshold + 0.12
        )
        if sim >= self.threshold and not margin_fail:
            # 高置信度命中本人时做轻微 EMA 自适应；开启 progress_gated_update 时须处于对齐推进信任窗且相对裕量合格
            trust_ok = (
                not self.progress_gated_update
                or (
                    __import__("time").monotonic() < self.progress_trust_until
                    and (not self.other_centroids or (sim - other_sim) >= max(self.relative_margin, 0.08))
                )
            )
            if not trust_ok:
                self.blocked_ema_updates += 1
            if trust_ok and emb is not None and sim >= max(0.62, self.threshold + 0.18) and self.voiceprint is not None:
                blended = 0.94 * self.voiceprint + 0.06 * emb
                nrm = float(np.linalg.norm(blended))
                if nrm > 1e-8:
                    self.voiceprint = blended / nrm
            if self.status == "rejected":
                self.status = "verified"
                return {"action": "replay", "samples": window, "event": "accepted", "similarity": self.last_similarity}
            self.status = "verified"
            return {"action": "pass", "samples": x, "event": "window_ok", "similarity": self.last_similarity}

        # 相对裕量不达标（虽过原阈值但更像旁人参照）：必须在 soft_cut 放行之前拦截，不能落入 uncertain
        if margin_fail and sim >= self.threshold:
            self.margin_rejects += 1
            self._record_other_centroid(emb)
            if self.status == "rejected":
                return {"action": "drop", "samples": np.zeros(0, dtype=np.float32), "event": None, "similarity": self.last_similarity}
            self.status = "rejected"
            self.rejected_count += 1
            return {"action": "reject", "samples": np.zeros(0, dtype=np.float32), "event": "rejected", "similarity": self.last_similarity}

        # 擦边相似（阈值*soft_ratio 以上但未达阈值）：不判成别人、不回滚已读进度，只当当前半句不确定
        soft_cut = self.threshold * self.soft_ratio
        if sim >= soft_cut and self.status != "rejected":
            self.status = "verified"
            return {"action": "pass", "samples": x, "event": "uncertain", "similarity": self.last_similarity}

        if margin_fail and sim >= self.threshold:
            self.margin_rejects += 1
        self._record_other_centroid(emb)
        if self.status == "rejected":
            return {"action": "drop", "samples": np.zeros(0, dtype=np.float32), "event": None, "similarity": self.last_similarity}
        self.status = "rejected"
        self.rejected_count += 1
        return {"action": "reject", "samples": np.zeros(0, dtype=np.float32), "event": "rejected", "similarity": self.last_similarity}

    def state_dict(self) -> dict:
        has_saved = False
        if self.verifier is not None:
            info_fn = getattr(self.verifier, "profile_info", None)
            if callable(info_fn):
                try:
                    has_saved = bool(info_fn().get("has_profile"))
                except Exception:
                    has_saved = False
        return {
            "enabled": bool(self.enabled),
            "available": bool(self.available),
            "status": self.status,
            "enrolled": bool(self.enrolled),
            "enroll_source": self.enroll_source,
            "script_matched": bool(self.script_matched),
            "has_saved_profile": has_saved,
            "threshold": round(self.threshold, 3),
            "base_threshold": round(self.base_threshold, 3),
            "lang_factor": round(self.lang_factor, 3),
            "adaptive": bool(self.adaptive),
            "language": self.language,
            "last_similarity": self.last_similarity,
            "rejected_count": int(self.rejected_count),
            "relative_margin": round(float(self.relative_margin), 3),
            "margin_rejects": int(self.margin_rejects),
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
"""基于 pyannote segmentation 3.0 的重叠语音检测与时频软掩码说话人分离/抑制。

Powerset 7 类顺序（pyannote/segmentation-3.0 固定定义）：
  0 = 非语音, 1 = 说话人1, 2 = 说话人2, 3 = 说话人3,
  4 = 1+2 重叠, 5 = 1+3 重叠, 6 = 2+3 重叠。
重叠概率 = p4 + p5 + p6；每位说话人后验：
  S1 = p1+p4+p5, S2 = p2+p4+p6, S3 = p3+p5+p6。
说明：单麦克风软掩码分离属于“抑制非目标说话人主导时频区”的增强手段，不等同于完全盲源分离。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

# 主线程模块导入阶段预加载 onnxruntime：避免运行期在音频观察线程里首次加载原生 DLL
# （同时避开 pytest faulthandler 将 ORT 内部 CPU 探测首捕异常误报为崩溃堆栈）。
try:  # pragma: no cover - 环境无 onnxruntime 时回退 available=False
    import onnxruntime as _ort_preload  # noqa: F401
except Exception:
    _ort_preload = None

from .config import settings

SPEECH_FRAMES_SEC = 10.0  # pyannote 3.0 标准窗为 10s（160000 样本，输出 589 帧）


def resolve_pyannote_model() -> Optional[Path]:
    p = Path(settings.pyannote_model_path)
    if p.is_file():
        return p
    alt = p.with_name("model.int8.onnx")
    if alt.is_file():
        return alt
    d = Path(settings.models_dir) / "pyannote-segmentation-3-0"
    for name in ("model.int8.onnx", "model.onnx"):
        cand = d / name
        if cand.is_file():
            return cand
    return None


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    sr = int(sr)
    if sr == 16000 or arr.size == 0:
        return arr
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(sr, 16000)
    return resample_poly(arr, 16000 // g, sr // g).astype(np.float32)


class OverlapSpeechAnalyzer:
    """单例 pyannote 推理器：重叠比例计算、说话人后验曲线与目标说话人软掩码增强。"""

    _instance: Optional["OverlapSpeechAnalyzer"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "OverlapSpeechAnalyzer":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        self.available = False
        self.error: Optional[str] = None
        self._session = None
        self._input_name = "x"
        self._lock = threading.Lock()
        self._loaded = False
        self.load_ms = 0
        self.last_infer_ms = 0.0

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self.available
        self._loaded = True
        model_path = resolve_pyannote_model()
        if model_path is None:
            self.error = f"pyannote 分割模型不存在：{settings.pyannote_model_path}"
            return False
        t0 = time.perf_counter()
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
            self.available = True
            self.load_ms = int((time.perf_counter() - t0) * 1000)
            return True
        except Exception as exc:
            self.available = False
            self.error = f"pyannote 模型加载失败：{exc}"
            return False

    def posteriors(self, samples: np.ndarray, sample_rate: int = 16000) -> Optional[dict[str, np.ndarray]]:
        """对一段音频（内部截取最后 10 秒窗）返回非语音/三说话人/重叠后验矩阵。"""
        with self._lock:
            if not self._ensure_loaded() or self._session is None:
                return None
            x = resample_to_16k(samples, sample_rate)
            n_win = 160000
            if x.size < n_win:
                x = np.pad(x, (n_win - x.size, 0))
            else:
                x = x[-n_win:]
            t0 = time.perf_counter()
            try:
                out = self._session.run(None, {self._input_name: x[None, None, :].astype(np.float32)})[0][0]
            except Exception as exc:
                self.error = str(exc)
                return None
            self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        # 若输出为 logits 则做 softmax；已是概率则按行归一
        row_sum = np.sum(out, axis=-1, keepdims=True)
        if np.all(out >= 0) and np.all((row_sum > 0.95) & (row_sum < 1.05)):
            probs = out / row_sum
        else:
            e = np.exp(out - np.max(out, axis=-1, keepdims=True))
            probs = e / np.sum(e, axis=-1, keepdims=True)
        non_speech = probs[:, 0]
        overlap = np.clip(probs[:, 4] + probs[:, 5] + probs[:, 6], 0.0, 1.0)
        s1 = np.clip(probs[:, 1] + probs[:, 4] + probs[:, 5], 0.0, 1.0)
        s2 = np.clip(probs[:, 2] + probs[:, 4] + probs[:, 6], 0.0, 1.0)
        s3 = np.clip(probs[:, 3] + probs[:, 5] + probs[:, 6], 0.0, 1.0)
        return {
            "non_speech": non_speech,
            "overlap": overlap,
            "s1": s1, "s2": s2, "s3": s3,
            "frame_step_s": SPEECH_FRAMES_SEC / float(probs.shape[0]),
            "padded": x.size != np.asarray(samples).size,
        }

    def analyze(self, samples: np.ndarray, sample_rate: int = 16000, overlap_threshold: Optional[float] = None) -> dict[str, Any]:
        thr = float(settings.overlap_threshold if overlap_threshold is None else overlap_threshold)
        post = self.posteriors(samples, sample_rate)
        if post is None:
            return {"available": False, "error": self.error, "overlap_ratio": 0.0, "overlap_active": False}
        ov = post["overlap"]
        non_sp = post["non_speech"]
        speech_frames = non_sp < 0.5
        # 用原始输入真实时长截取有效帧（短于 10s 的输入左侧为零填充）
        orig_s = min(10.0, float(len(np.asarray(samples).reshape(-1))) / max(1, int(sample_rate)))
        n_frames = post["overlap"].shape[0]
        start_frac = max(0.0, 1.0 - orig_s / SPEECH_FRAMES_SEC)
        start_idx = int(n_frames * start_frac)
        ov_valid = ov[start_idx:] if start_idx < n_frames else ov
        sp_valid = speech_frames[start_idx:] if start_idx < len(speech_frames) else speech_frames
        overlap_mean = float(np.mean(ov_valid)) if ov_valid.size else 0.0
        ov_frames = (ov_valid >= 0.5) & (sp_valid if np.any(sp_valid) else True)
        overlap_frame_ratio = float(np.mean(ov_frames)) if ov_frames.size else 0.0
        # 最长约 1 秒窗口内的平均重叠后验峰值（捕捉短暂但高强度的多人同时说话片段）
        n_frames_valid = max(1, int(round(1.0 / max(1e-4, post["frame_step_s"]))))
        if ov_valid.size >= n_frames_valid:
            cs = np.concatenate([[0.0], np.cumsum(ov_valid)])
            win_means = (cs[n_frames_valid:] - cs[:-n_frames_valid]) / n_frames_valid
            overlap_1s_max = float(np.max(win_means))
        else:
            overlap_1s_max = overlap_mean
        # 组合判定：平均重叠后验超阈值、超过 25% 片段重叠，或 1s 峰值超高分位（短暂抢话也能抓到）
        active = bool(
            overlap_mean >= thr
            or overlap_frame_ratio >= max(0.25, thr * 0.7)
            or overlap_1s_max >= max(0.65, thr + 0.2)
        )
        s1 = float(np.mean(post["s1"][start_idx:]))
        s2 = float(np.mean(post["s2"][start_idx:]))
        s3 = float(np.mean(post["s3"][start_idx:]))
        dom = int(np.argmax([s1, s2, s3]))
        return {
            "available": True,
            "overlap_ratio": round(overlap_mean, 4),
            "overlap_frame_ratio": round(overlap_frame_ratio, 4),
            "overlap_1s_max": round(overlap_1s_max, 4),
            "overlap_active": active,
            "speech_ratio": round(float(np.mean(sp_valid)) if sp_valid.size else 0.0, 4),
            "dominant_speaker": dom,
            "speaker_probs": [round(s1, 3), round(s2, 3), round(s3, 3)],
            "threshold": thr,
            "infer_ms": round(self.last_infer_ms, 1),
        }

    def separate_target_speaker(
        self,
        samples: np.ndarray,
        speaker_index: int = -1,
        sample_rate: int = 16000,
        overlap_suppress: float = 0.65,
    ) -> np.ndarray:
        """用 pyannote 说话人后验构建 STFT 时频软掩码，突出目标说话人并抑制重叠/旁人频段。

        speaker_index=-1（默认）选择当前片段后验均值最高的主导说话人；显式传 0/1/2 则选对应后验槽位。
        pyannote 的说话人编号按窗置换，因此调用方默认走主导槽位，避免把无关槽位的零后验当成目标。
        """
        from scipy import ndimage, signal

        x = resample_to_16k(samples, sample_rate)
        post = self.posteriors(x, 16000)
        if post is None or x.size < 512:
            return x.copy()
        n_frames = post["s1"].shape[0]
        dur_in = len(x) / 16000.0
        start_frac = max(0.0, 1.0 - dur_in / SPEECH_FRAMES_SEC)
        start_idx = min(n_frames - 1, int(n_frames * start_frac))
        s_means = [float(np.mean(post[k][start_idx:])) for k in ("s1", "s2", "s3")]
        idx_sp = int(np.argmax(s_means)) if speaker_index < 0 else max(0, min(2, int(speaker_index)))
        key = ("s1", "s2", "s3")[idx_sp]
        t_post = (np.arange(n_frames, dtype=np.float64) + 0.5) * post["frame_step_s"] - (SPEECH_FRAMES_SEC - dur_in)
        t_post = np.clip(t_post, 0.0, max(0.0, dur_in))
        nperseg = 400
        noverlap = 280
        _f, t_stft, Z = signal.stft(x, fs=16000, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
        p_t = np.interp(t_stft, t_post, post[key])
        p_s1 = np.interp(t_stft, t_post, post["s1"])
        p_s2 = np.interp(t_stft, t_post, post["s2"])
        p_s3 = np.interp(t_stft, t_post, post["s3"])
        other = np.maximum(0.0, (p_s1 + p_s2 + p_s3) - p_t)
        # 目标主导帧保留；旁人主导或明显重叠时按压重叠强度抑制（保留地板避免语音完全掏空）
        w = 0.08 + 0.92 * np.clip((p_t - 0.20) / 0.55, 0.0, 1.0)
        ov = np.interp(t_stft, t_post, post["overlap"])
        w = w * (1.0 - overlap_suppress * ov * np.clip(other / (p_t + 0.05), 0.0, 1.0))
        mask = ndimage.uniform_filter1d(w[None, :], size=5, axis=1)
        _, rec = signal.istft(Z * mask, fs=16000, nperseg=nperseg, noverlap=noverlap, boundary=True)
        out = np.asarray(rec, dtype=np.float32).reshape(-1)
        if out.size < x.size:
            out = np.pad(out, (0, x.size - out.size))
        out = out[:x.size]
        # 安全兜底：分离结果能量异常坍缩时退回原始混合音频
        if float(np.sqrt(np.mean(out ** 2))) < float(np.sqrt(np.mean(x ** 2))) * 0.02:
            return x.copy()
        return out

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(settings.overlap_guard_enabled),
            "available": bool(self.available),
            "loaded": self._loaded,
            "load_ms": self.load_ms,
            "last_infer_ms": round(self.last_infer_ms, 1),
            "model_path": str(resolve_pyannote_model()) if resolve_pyannote_model() else None,
            "error": self.error,
        }

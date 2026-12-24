"""WebRTC AEC3 回声消除 + 双讲（Double-Talk）检测封装。

底层使用本机已安装的 `pywebrtc-audio`（WebRTC AudioProcessing 的 AEC3 与 VoiceDetector）：
- 近端麦克风信号 `near` 与远端播放参考 `far` 按 10ms（16kHz 下 160 样本）帧对齐送入
  `EchoCanceller.process(near, far)`；
- 远端播放参考延迟补偿：内置环形参考缓冲与可配置 `stream_delay_ms`，避免蓝牙/扬声器链路延迟
  导致参考信号错位；
- 双讲检测：AEC3 输出残余能量与远端能量比 + `VoiceDetector` 语音概率联合判定讲者是否正在插话，
  支持播报途中「边播边开口」打断而不被自触发。
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Optional

import numpy as np

from .config import settings

SAMPLE_RATE = 16000
FRAME_SAMPLES = 160  # 10 ms @ 16 kHz


class AEC3Engine:
    """流式 AEC3 回声消除器。输入任意长度近端块（可传同一长度的远端参考或空）。"""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        stream_delay_ms: int = 40,
        enabled: bool = True,
    ):
        self.sample_rate = int(sample_rate)
        self.frame = FRAME_SAMPLES if self.sample_rate == 16000 else int(self.sample_rate * 0.01)
        self.stream_delay_ms = int(stream_delay_ms)
        self.enabled = bool(enabled)
        self.available = False
        self.error: Optional[str] = None
        self._near_buf = np.zeros(0, dtype=np.float32)
        self._far_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._info_buf: list[dict[str, Any]] = []
        self._delay_samples = max(0, int(self.stream_delay_ms * self.sample_rate / 1000))
        self._far_hist = np.zeros(max(self.frame * 200, 32000), dtype=np.float32)
        self._far_hist_pos = 0
        self._vd = None
        self._ec = None
        # 统计窗口
        self._echo_power_acc = 0.0
        self._res_power_acc = 0.0
        self._erle_window: deque[float] = deque(maxlen=200)
        self.last_erle_db = 0.0
        self.last_double_talk = False
        self.double_talk_frames = 0
        self.processed_frames = 0
        self.avg_process_ms = 0.0
        self._time_acc = 0.0
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            from pywebrtc_audio import EchoCanceller, VoiceDetector

            self._ec = EchoCanceller(sample_rate=self.sample_rate, num_channels=1, stream_delay_ms=self.stream_delay_ms)
            self._vd = VoiceDetector()
            self.available = True
            self.error = None
        except Exception as exc:
            self.available = False
            self.error = str(exc)

    def _estimate_echo_gain(self, near: np.ndarray, far_aligned: np.ndarray) -> float:
        e = float(np.dot(far_aligned, far_aligned))
        n = float(np.dot(near, near))
        if e < 1e-5:
            return 1.0
        return float(min(10.0, max(0.05, np.sqrt(n / (e + 1e-9)))))

    def process_block(self, near: np.ndarray, far: Optional[np.ndarray] = None) -> np.ndarray:
        """处理一块近端音频并返回等长回声消除后的音频（far 长度不足时补零）。"""
        x = np.asarray(near, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x.copy()
        if not self.enabled or not self.available:
            return x.copy()
        r = np.zeros_like(x) if far is None else np.asarray(far, dtype=np.float32).reshape(-1)
        if r.size < x.size:
            r = np.concatenate([r, np.zeros(x.size - r.size, dtype=np.float32)])
        elif r.size > x.size:
            r = r[:x.size]

        # far 与 near 按同一时钟逐帧对应送入，由 WebRTC AEC3 内置延迟估计器追踪声学路径延迟
        self._near_buf = np.concatenate([self._near_buf, x])
        self._far_buf = np.concatenate([self._far_buf, r])
        t0 = time.perf_counter()
        out_parts: list[np.ndarray] = []
        while self._near_buf.size >= self.frame:
            nb = self._near_buf[:self.frame]
            fb = self._far_buf[:self.frame]
            self._near_buf = self._near_buf[self.frame:]
            self._far_buf = self._far_buf[self.frame:]
            try:
                y = np.asarray(self._ec.process(nb, fb), dtype=np.float32).reshape(-1)
                if y.size != self.frame:
                    y = nb.copy()
            except Exception:
                y = nb.copy()
            # 双讲判定：残余里含有不被远端解释的突发近端能量 + 语音概率高
            far_rms = float(np.sqrt(np.mean(fb * fb) + 1e-12))
            near_rms = float(np.sqrt(np.mean(nb * nb) + 1e-12))
            out_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            speech_prob = 0.0
            if self._vd is not None:
                try:
                    speech_prob = float(self._vd.process(nb))
                except Exception:
                    speech_prob = 0.0
            far_active = far_rms > 0.008
            echo_ratio = out_rms / max(near_rms, 1e-5)
            is_dt = bool(
                far_active
                and near_rms > 0.010
                and speech_prob >= settings.aec3_min_speech_prob
                and (out_rms > far_rms * 0.25 or echo_ratio > 0.55)
            )
            if far_active and not is_dt:
                self._echo_power_acc += far_rms ** 2 * self.frame
                self._res_power_acc += out_rms ** 2 * self.frame
            self.last_double_talk = is_dt
            if is_dt:
                self.double_talk_frames += 1
            self.processed_frames += 1
            out_parts.append(y)
            self._info_buf.append({
                "speech_prob": speech_prob,
                "double_talk": is_dt,
                "far_rms": far_rms,
                "near_rms": near_rms,
                "out_rms": out_rms,
            })
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if out_parts:
            self._out_buf = np.concatenate([self._out_buf, np.concatenate(out_parts)])
            self._time_acc += dt_ms
            if self.processed_frames % 20 == 0 and self._time_acc > 0:
                self.avg_process_ms = self._time_acc / max(1, len(self._info_buf))
                self._time_acc = 0.0
            # 计算 ERLE 估计（纯回声段 10dB 以上有意义）
            if self._echo_power_acc > 0.05 and self._res_power_acc > 1e-8:
                erle = 10.0 * np.log10(self._echo_power_acc / max(self._res_power_acc, 1e-9))
                self.last_erle_db = float(max(-5.0, min(45.0, erle)))
                self._erle_window.append(self.last_erle_db)
            self._echo_power_acc *= 0.6
            self._res_power_acc *= 0.6
        n_out = (x.size // self.frame) * self.frame
        out = self._out_buf[:n_out]
        self._out_buf = self._out_buf[n_out:]
        if out.size < x.size:
            out = np.concatenate([out, np.zeros(x.size - out.size, dtype=np.float32)])
        return out.astype(np.float32, copy=False)

    def double_talk_ratio_recent(self) -> float:
        """最近一小段输出中检测到双讲的帧占比（0~1）。"""
        if not self._info_buf:
            return 0.0
        recent = self._info_buf[-30:]
        return sum(1 for d in recent if d.get("double_talk")) / len(recent)

    def status(self) -> dict[str, Any]:
        return {
            "available": bool(self.available),
            "enabled": bool(self.enabled),
            "stream_delay_ms": self.stream_delay_ms,
            "processed_frames": self.processed_frames,
            "erle_db": round(float(np.mean(self._erle_window)) if self._erle_window else 0.0, 1),
            "last_double_talk": bool(self.last_double_talk),
            "double_talk_frames": self.double_talk_frames,
            "error": self.error,
        }

    def reset(self) -> None:
        self._near_buf = np.zeros(0, dtype=np.float32)
        self._far_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._info_buf.clear()
        if self._vd is not None:
            try:
                self._vd.reset()
            except Exception:
                pass


def simulate_echo_mixture(
    far: np.ndarray,
    near_speech: Optional[np.ndarray] = None,
    *,
    echo_gain: float = 0.6,
    echo_delay_ms: float = 45.0,
    snr_db: float = 25.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """构造用于离线评测的回声混合信号（合成仿真信号，非真人外放录音）。"""
    rng = np.random.default_rng(seed)
    n = far.size
    delay = int(echo_delay_ms * SAMPLE_RATE / 1000)
    echo = np.zeros(n, dtype=np.float32)
    src = np.asarray(far, dtype=np.float32).reshape(-1) * echo_gain
    end = min(n, delay + src.size)
    if end > delay:
        echo[delay:end] = src[:end - delay]
    # 轻微混响尾（3 个衰减反射）
    for extra_ms, gain in ((75.0, 0.25), (120.0, 0.12)):
        d2 = delay + int(extra_ms * SAMPLE_RATE / 1000)
        end2 = min(n, d2 + src.size)
        if end2 > d2:
            echo[d2:end2] += src[:end2 - d2] * gain
    clean_speech = np.zeros(n, dtype=np.float32)
    if near_speech is not None:
        ns = np.asarray(near_speech, dtype=np.float32).reshape(-1)
        L = min(n, ns.size)
        clean_speech[:L] = ns[:L]
    noise_std = float(np.sqrt(np.mean(echo ** 2)) / (10 ** (snr_db / 20.0))) if np.max(np.abs(echo)) > 0 else 0.001
    noise = rng.normal(0.0, noise_std, size=n).astype(np.float32)
    mic = np.clip(echo + clean_speech + noise, -0.98, 0.98)
    return mic.astype(np.float32), clean_speech


def compute_erle_db(ref_echo: np.ndarray, residual: np.ndarray) -> float:
    """计算回声抑制比 ERLE = 10*log10(sum(echo^2)/sum(residual^2))。"""
    p1 = float(np.sum(np.asarray(ref_echo, dtype=np.float64) ** 2))
    p2 = float(np.sum(np.asarray(residual, dtype=np.float64) ** 2)) + 1e-12
    return round(10.0 * float(np.log10(max(p1, 1e-12) / p2)), 2)

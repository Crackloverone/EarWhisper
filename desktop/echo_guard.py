"""桌面端免静音回声抑制：播报期间继续采集，同时抵消耳返回声。

浏览器端可依赖 WebRTC AEC；PyQt 原生客户端没有浏览器回声消除能力。
旧方案在耳返播放期间直接向识别后端发送静音帧，虽然避免了自触发，
但也会把讲者同时说出的内容全部吞掉，导致“随讲停止 / 随讲随听”失效。

本模块只依赖 numpy，在桌面客户端本地完成两件事：
1. 用正在播放的耳语波形做参考，对 40ms 麦克风块做归一化互相关定位回声延迟；
2. 检测到回声时，用块归一化 LMS 自适应滤波器从麦克风信号中减去回声估计；
   没有检测到回声（例如使用耳机、环境安静）时原样透传麦克风 PCM，不增加失真。
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 640          # 40ms @ 16k
_FILTER_TAPS = 512           # 32ms 声学回声尾
_BLOCK = 64                  # 块 LMS 子块
_SEARCH_STEP = 4             # 4k 粗搜索延迟
_MIN_DELAY_S = -0.02         # 允许播放起点计时误差（真实回声只会滞后）
_MAX_DELAY_S = 0.45          # 输出/采集缓冲 + 声学路径延迟上限
_ECHO_LOCK_CORR = 0.55       # 首次锁定回声延迟所需的归一化相关强度
_ECHO_ADAPT_CORR = 0.72      # 锁定后回声占绝对主导时才更新滤波器，双讲时冻结
_ECHO_KEEP_CORR = 0.08       # 锁定后仍沿用冻结滤波器消除残余回声的最低强度
_HOLD_SECONDS = 0.9          # 相关下降后仍沿用已收敛滤波器的保护时长
_LOCK_MISS_LIMIT = 8         # 连续失锁多少次后重新搜索延迟
_LOCK_CONFIRM_CHUNKS = 2     # 连续多少块同延迟强相关才正式锁定，避免噪声误锁


def _pcm_to_float(pcm: bytes) -> np.ndarray:
    raw = pcm[: len(pcm) - (len(pcm) % 2)]
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _float_to_pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class DesktopEchoSuppressor:
    """轻量级参考回声抑制器，供 MainWindow 在每次麦克风回调中调用。"""

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = int(sample_rate)
        self._taps = _FILTER_TAPS
        self._reset()

    def _reset(self) -> None:
        self._h = np.zeros(self._taps, dtype=np.float32)
        self._ref_hist = np.zeros(self._taps - 1, dtype=np.float32)
        self._delay_samples: Optional[int] = None
        self._pending_delay: Optional[int] = None
        self._pending_hits = 0
        self._lock_miss = 0
        self._item_id = ""
        self._last_echo_at = -1e9
        self._last_ref_energy = 0.0
        self.last_corr = 0.0
        self.last_reduction_db = 0.0
        self.echo_detected = False

    def reset(self) -> None:
        self._reset()

    # ------------------------------------------------------------------ 主入口
    def process(self, pcm: bytes, now: float, reference: Optional[tuple[Any, ...]]) -> bytes:
        """返回送往识别后端的 PCM16 字节串。

        reference 约定为 (mono_16k, started_at, playing, item_id)：
        - mono_16k: 当前正在播放的耳语单声道 float32 波形（16kHz，已含音量缩放），没有则为 None；
        - started_at: 播放开始时的 time.monotonic() 时间戳（<=0 表示尚未真正出声）；
        - playing: 播放器当前是否仍处于播放状态；
        - item_id: 当前播放条目的唯一标识，用于切换条目时重置滤波器。
        """
        if not pcm or len(pcm) < 2:
            return pcm
        mono = _pcm_to_float(pcm)
        if mono.size == 0:
            return pcm
        mono_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        if mono_rms < 0.0015:
            # 近似静音：无需搜索延迟，直接透传（等价于无声帧）
            self.echo_detected = False
            self.last_corr = 0.0
            self.last_reduction_db = 0.0
            return pcm
        ref = self._normalize_reference(reference)
        if ref is None:
            # 没有可用参考（例如刚发起播放、测试替身或关闭参考通道）：不吞麦克风
            self.echo_detected = False
            self.last_corr = 0.0
            self.last_reduction_db = 0.0
            return pcm
        ref_mono, started_at, playing, item_id = ref
        if started_at <= 0.0 or ref_mono.size < CHUNK_SAMPLES:
            self.echo_detected = False
            self.last_corr = 0.0
            self.last_reduction_db = 0.0
            return pcm
        if item_id != self._item_id:
            # 切换耳语条目：清空旧滤波器和历史，避免把上一条的声学路径带过来
            self._reset()
            self._item_id = item_id

        chunk_start_t = now - (CHUNK_SAMPLES / float(self.sample_rate))
        nominal = int(round((chunk_start_t - started_at) * self.sample_rate))
        # 播放结束后的尾音窗口里，若参考索引已经超出当前音频，直接用真实麦克风
        if nominal >= ref_mono.size + 2:
            self.echo_detected = False
            self.last_corr = 0.0
            self.last_reduction_db = 0.0
            return pcm

        matched = self._find_alignment(mono, ref_mono, nominal)
        if matched is None:
            # 正在播放但没有有效相关（例如戴耳机无回声，或此时讲者声音占主导）
            if (now - self._last_echo_at) > _HOLD_SECONDS or not playing:
                self.echo_detected = False
                self.last_corr = 0.0
                self.last_reduction_db = 0.0
                return pcm
            # 保留最近学到的延迟/滤波器，用冻结的滤波器尝试减去残余回声
            idx = self._aligned_index(ref_mono.size, nominal, self._delay_samples or 0)
            if idx is None:
                self.echo_detected = False
                return pcm
            r = self._ref_slice(ref_mono, idx, CHUNK_SAMPLES)
            return self._apply_filter(mono, r, pcm, adapt=False)

        idx, corr = matched
        self.last_corr = float(corr)
        abs_corr = abs(float(corr))

        if self._delay_samples is None:
            # 首次锁定需要连续两块同延迟强相关，避免在噪声/人声上误锁
            if abs_corr < _ECHO_LOCK_CORR:
                self._pending_delay = None
                self._pending_hits = 0
                self.echo_detected = False
                self.last_reduction_db = 0.0
                return pcm
            cand = int(nominal - idx)
            if self._pending_delay is not None and abs(cand - self._pending_delay) <= 32:
                self._pending_hits += 1
            else:
                self._pending_delay = cand
                self._pending_hits = 1
            if self._pending_hits < _LOCK_CONFIRM_CHUNKS:
                self.echo_detected = False
                self.last_reduction_db = 0.0
                return pcm
            self._delay_samples = cand

        if abs_corr < _ECHO_KEEP_CORR:
            if (now - self._last_echo_at) <= _HOLD_SECONDS and playing:
                use_idx = self._aligned_index(ref_mono.size, nominal, self._delay_samples)
                if use_idx is not None:
                    r = self._ref_slice(ref_mono, use_idx, CHUNK_SAMPLES)
                    return self._apply_filter(mono, r, pcm, adapt=False)
            self.echo_detected = False
            self.last_corr = 0.0
            self.last_reduction_db = 0.0
            return pcm

        self._last_echo_at = now
        self.echo_detected = True
        # 锁定后始终用统一延迟切片；只有强相关才允许微调，避免逐块抖动打断滤波历史
        if abs_corr >= _ECHO_LOCK_CORR:
            new_delay = int(nominal - idx)
            if abs(new_delay - self._delay_samples) <= 16:
                self._delay_samples = new_delay
        use_idx = self._aligned_index(ref_mono.size, nominal, self._delay_samples)
        if use_idx is None:
            self.echo_detected = False
            return pcm
        r = self._ref_slice(ref_mono, use_idx, CHUNK_SAMPLES)
        adapt = abs_corr >= _ECHO_ADAPT_CORR
        return self._apply_filter(mono, r, pcm, adapt=adapt)

    # ------------------------------------------------------------------ 对齐与滤波
    @staticmethod
    def _normalize_reference(reference: Optional[tuple[Any, ...]]) -> Optional[tuple[np.ndarray, float, bool, str]]:
        if not isinstance(reference, tuple) or len(reference) < 3:
            return None
        mono, started_at, playing = reference[0], reference[1], bool(reference[2])
        item_id = str(reference[3]) if len(reference) > 3 else ""
        if not isinstance(mono, np.ndarray) or mono.size == 0:
            return None
        try:
            started = float(started_at or 0.0)
        except (TypeError, ValueError):
            started = 0.0
        return mono.astype(np.float32, copy=False).reshape(-1), started, playing, item_id

    def _aligned_index(self, ref_len: int, nominal: int, delay_samples: int) -> Optional[int]:
        idx = int(nominal - delay_samples)
        if idx < -(self._taps - 1) or idx >= ref_len:
            return None
        return idx

    @staticmethod
    def _ref_slice(ref: np.ndarray, idx: int, count: int) -> np.ndarray:
        out = np.zeros(count, dtype=np.float32)
        src_start = max(0, idx)
        src_end = min(ref.size, idx + count)
        if src_end > src_start:
            out[src_start - idx: src_end - idx] = ref[src_start:src_end]
        return out

    def _find_alignment(self, mono: np.ndarray, ref: np.ndarray, nominal: int) -> Optional[tuple[int, float]]:
        """在 nominal 附近搜索使互相关最大的参考偏移（以参考样本索引返回）。"""
        n = mono.size
        if n < 64:
            return None
        if self._delay_samples is not None:
            # 已经锁定延迟：只校验当前对齐位置，保持滤波器的参考相位连续稳定
            idx = int(nominal - self._delay_samples)
            if idx < -(self._taps - 1) or idx >= ref.size:
                return None
            r = self._ref_slice(ref, idx, n).astype(np.float64)
            x = mono.astype(np.float64)
            e = float(np.dot(r, r))
            xe = float(np.dot(x, x))
            if xe <= 1e-8 or e <= 1e-8:
                return None
            corr = float(np.dot(x, r)) / float(np.sqrt(e * xe))
            if abs(corr) >= _ECHO_KEEP_CORR:
                self._lock_miss = 0
                return idx, corr
            self._lock_miss += 1
            if self._lock_miss < _LOCK_MISS_LIMIT:
                return None
            # 连续多块对不上，可能切换了输出设备或延迟变化：解除锁定重新搜索
            self._delay_samples = None
            self._lock_miss = 0

        min_delay = int(_MIN_DELAY_S * self.sample_rate)
        max_delay = int(_MAX_DELAY_S * self.sample_rate)
        min_start = max(0, nominal - max_delay)
        max_start = min(ref.size - n, nominal - min_delay)
        if max_start < min_start:
            return None

        step = _SEARCH_STEP
        # 粗搜索：降采样到 4k，用 numpy 的相关实现一次算完整个窗口
        x_ds = np.asarray(mono[::step], dtype=np.float32)
        span = int(max_start - min_start) // step * step
        ref_region = ref[min_start: min_start + span + n: step].astype(np.float32, copy=False)
        if ref_region.size < x_ds.size or x_ds.size == 0:
            return None
        corr = np.correlate(ref_region, x_ds, mode="valid")
        win_len = int(x_ds.size)
        energy = np.concatenate(([0.0], np.cumsum(ref_region.astype(np.float64) ** 2)))
        ref_energy = np.maximum(energy[win_len:] - energy[:-win_len], 0.0)
        x_energy = float(np.dot(x_ds.astype(np.float64), x_ds.astype(np.float64)))
        if x_energy <= 1e-8:
            return None
        denom = np.sqrt(ref_energy * x_energy) + 1e-9
        norm = corr / denom
        if norm.size == 0:
            return None
        best = int(np.argmax(np.abs(norm)))
        best_corr = float(norm[best])
        min_corr = 0.02
        if abs(best_corr) < min_corr:
            return None
        # 细化：在原采样率上对 ±6 个样本验证，避免降采样造成半毫秒级偏移
        coarse_idx = min_start + best * step
        fine_min = max(0, coarse_idx - 8)
        fine_max = min(ref.size - n, coarse_idx + 8)
        best_idx = coarse_idx
        best_val = best_corr
        x64 = mono.astype(np.float64)
        xe = float(np.dot(x64, x64)) + 1e-9
        for idx in range(fine_min, fine_max + 1):
            r = ref[idx: idx + n]
            if r.size != n:
                continue
            rv = r.astype(np.float64)
            e = float(np.dot(rv, rv))
            if e <= 1e-8:
                continue
            c = float(np.dot(x64, rv)) / float(np.sqrt(e * xe))
            if abs(c) > abs(best_val):
                best_val = c
                best_idx = idx
        return best_idx, best_val

    def _apply_filter(self, mono: np.ndarray, r: np.ndarray, original_pcm: bytes, adapt: bool) -> bytes:
        x = mono.astype(np.float32, copy=False)
        n = x.size
        if n < _BLOCK:
            return original_pcm
        r_ext = np.concatenate((self._ref_hist, r.astype(np.float32, copy=False)))
        out = np.empty(n, dtype=np.float32)
        h = self._h
        mu = 0.10
        # 每块单独更新，控制数值稳定性；只在检测到回声时更新，避免把讲者人声学进滤波器
        for start in range(0, n, _BLOCK):
            end = min(n, start + _BLOCK)
            blk_len = end - start
            xs = r_ext[start: start + blk_len + self._taps - 1]
            if xs.size < self._taps:
                out[start:end] = x[start:end]
                continue
            # np.correlate(xs, h, 'valid') 等价于用 h 表示的反向 FIR 预测回声
            pred = np.correlate(xs, h, mode="valid").astype(np.float32, copy=False)
            if pred.size != blk_len:
                out[start:end] = x[start:end]
                continue
            err = x[start:end] - pred
            if adapt:
                g = np.correlate(xs, err, mode="valid").astype(np.float32, copy=False)
                # 归一化步长：按 xs 能量与滤波器长度缩放，防止 TTS 较大时发散
                power = float(np.dot(xs, xs))
                denom = max(1e-6, power * self._taps / max(1, xs.size))
                step = (mu * g / denom).astype(np.float32, copy=False)
                if not np.all(np.isfinite(step)):
                    self._reset_filter_keep_delay()
                    return original_pcm
                h = h + step
                # 限制系数幅度，极端情况下宁可少消一点回声也不要啸叫/失真
                np.clip(h, -2.0, 2.0, out=h)
                if float(np.dot(h, h)) > 256.0:
                    self._reset_filter_keep_delay()
                    return original_pcm
            out[start:end] = err
        self._h = h
        self._ref_hist = r_ext[-(self._taps - 1):].copy()
        in_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
        out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) + 1e-9
        if not np.all(np.isfinite(out)) or out_rms > in_rms * 1.6:
            self._reset_filter_keep_delay()
            return original_pcm
        self.last_reduction_db = float(20.0 * np.log10(max(in_rms, 1e-9) / max(out_rms, 1e-9)))
        # 残余非常小说明麦克风里几乎全是耳返：允许近似静音，避免后端被自身的 TTS 触发
        if self.echo_detected and out_rms < in_rms * 0.06:
            out = np.zeros_like(out)
        return _float_to_pcm16(out)

    def _reset_filter_keep_delay(self) -> None:
        self._h = np.zeros(self._taps, dtype=np.float32)
        self._ref_hist = np.zeros(self._taps - 1, dtype=np.float32)


class DesktopAEC3Suppressor(DesktopEchoSuppressor):
    """WebRTC AEC3 回声消除 + 双讲（Double-Talk）检测版桌面防回声。

    与旧 NLMS 的区别：
    - 使用 pywebrtc-audio 的 AEC3 非线性回声模型，在 10ms 粒度上消除非线性扬声器回声；
    - 用 VoiceDetector 语音概率联合判断双讲，插话时**绝不把麦克风硬清零**；
    - 未锁定参考或未开启时原样透传，缺失 pywebrtc-audio 时 available=False 自动回退 NLMS。
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self.available = False
        self._ec = None
        self._vd = None
        self._default_delay = int(0.04 * sample_rate)
        self._dt_hold = 0
        self.last_double_talk = False
        self.last_speech_prob = 0.0
        self.erle_db = 0.0
        super().__init__(sample_rate)
        try:
            from pywebrtc_audio import EchoCanceller, VoiceDetector

            self._ec = EchoCanceller(sample_rate=self.sample_rate, num_channels=1, stream_delay_ms=0)
            self._vd = VoiceDetector()
            self.available = True
        except Exception:
            self.available = False

    def _reset(self) -> None:
        super()._reset()
        self.last_double_talk = False
        self.last_speech_prob = 0.0
        self.erle_db = 0.0

    def process(self, pcm: bytes, now: float, reference: Optional[tuple[Any, ...]]) -> bytes:
        if not self.available or not pcm or len(pcm) < 2:
            return pcm
        mono = _pcm_to_float(pcm)
        if mono.size == 0:
            return pcm
        in_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        ref = self._normalize_reference(reference)
        if ref is None or in_rms < 0.0012:
            return pcm
        ref_mono, started_at, playing, item_id = ref
        if started_at <= 0.0 or ref_mono.size < CHUNK_SAMPLES or item_id != self._item_id:
            self._reset()
            self._item_id = item_id
            if started_at <= 0.0 or ref_mono.size < CHUNK_SAMPLES:
                return pcm

        chunk_start_t = now - (mono.size / float(self.sample_rate))
        nominal = int(round((chunk_start_t - started_at) * self.sample_rate))
        if nominal >= ref_mono.size + 2:
            return pcm

        # 延迟粗锁定：利用互相关找到真实扬声器到麦克风的声学延迟（含设备输出缓冲）
        matched = self._find_alignment(mono, ref_mono, nominal)
        delay = self._delay_samples if self._delay_samples is not None else self._default_delay
        if matched is not None:
            idx_m, corr = matched
            if abs(corr) >= 0.40:
                cand_delay = nominal - idx_m
                if self._delay_samples is None or abs(cand_delay - delay) <= 240:
                    delay = cand_delay
                    self._delay_samples = delay
        use_idx = nominal - delay
        r = self._ref_slice(ref_mono, use_idx, mono.size)
        far_rms = float(np.sqrt(np.mean(r.astype(np.float64) ** 2)))

        # 10ms（160 样本）分帧调用 AEC3
        out = np.empty_like(mono)
        frame = 160
        sp_probs: list[float] = []
        for s in range(0, mono.size, frame):
            e = min(mono.size, s + frame)
            nb = mono[s:e]
            fb = r[s:e]
            if nb.size < frame:
                nb = np.pad(nb, (0, frame - nb.size))
                fb = np.pad(fb, (0, frame - fb.size))
            try:
                yb = np.asarray(self._ec.process(nb.astype(np.float32), fb.astype(np.float32)), dtype=np.float32)[:e - s]
            except Exception:
                yb = mono[s:e].copy()
            out[s:e] = yb
            if self._vd is not None:
                try:
                    sp_probs.append(float(self._vd.process(nb.astype(np.float32))))
                except Exception:
                    pass
        speech_prob = max(sp_probs) if sp_probs else 0.0
        self.last_speech_prob = speech_prob
        out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        # 双讲判定：播报（far_rms 明显）时，残余里仍有明显不被播放信号解释的人声能量
        double_talk = bool(
            far_rms > 0.006 and in_rms > 0.012 and speech_prob >= 0.42
            and (out_rms > far_rms * 0.30 or out_rms > in_rms * 0.38)
        )
        if double_talk:
            self._dt_hold = 5  # 保持 5 个块（200ms）防吞字保护
        elif self._dt_hold > 0:
            self._dt_hold -= 1
        self.last_double_talk = double_talk or self._dt_hold > 0

        if self.last_double_talk:
            # 双讲保护：AEC3 若把近端人声过度压掉，掺入受限的原始近端分量，保证指令可识别
            y_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
            if y_rms < in_rms * 0.20:
                out = np.clip(out * 0.5 + mono * 0.45, -1.0, 1.0).astype(np.float32)
                out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        elif far_rms > 0.006 and in_rms > 0.004:
            erle = 20.0 * np.log10(max(in_rms, 1e-9) / max(out_rms, 1e-9))
            self.erle_db = 0.85 * self.erle_db + 0.15 * max(0.0, min(45.0, erle))

        self.echo_detected = bool(far_rms > 0.006 and abs(self.last_corr) >= 0.15 or far_rms > 0.015)
        if matched is not None:
            self.last_corr = float(matched[1])
        self.last_reduction_db = float(20.0 * np.log10(max(in_rms, 1e-9) / max(out_rms, 1e-9))) if in_rms > 0.004 else 0.0
        # 关键：AEC3 模式永不硬清零麦克风输出（不再出现 out=np.zeros 吞掉“我的演讲到此结束”）
        return _float_to_pcm16(out)
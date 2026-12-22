"""EarWhisper 原生桌面客户端音频层。

- 麦克风采集：sounddevice 以设备原生采样率打开，重采样为 16kHz 单声道 PCM16，
  每 40ms（640 样本）回调一块，与后端 WebSocket 约定一致。
- 耳语播放：读取本地 TTS WAV，按音量与左/右/双耳设置混成双声道播放，可随时打断。
- 设备枚举与声纹录入片段录制。
"""
from __future__ import annotations

import io
import math
import threading
import time
from typing import Any, Optional

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - 无音频后端时由界面给出错误提示
    sd = None  # type: ignore

TARGET_SAMPLE_RATE = 16000
CHUNK_SAMPLES = 640          # 40ms @ 16kHz
CHUNK_BYTES = CHUNK_SAMPLES * 2


def audio_backend_available() -> bool:
    return sd is not None


def _resample_to_16k(samples: np.ndarray, source_rate: int) -> np.ndarray:
    """把单声道 float32 波形重采样到 16kHz；优先 scipy，缺失时线性插值。"""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == TARGET_SAMPLE_RATE or x.size == 0:
        return x
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(TARGET_SAMPLE_RATE, int(source_rate))
        return np.asarray(
            resample_poly(x, TARGET_SAMPLE_RATE // g, int(source_rate) // g), dtype=np.float32
        ).reshape(-1)
    except Exception:
        n_out = max(1, int(round(x.size * TARGET_SAMPLE_RATE / float(source_rate))))
        src_x = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
        dst_x = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(dst_x, src_x, x).astype(np.float32)


def _fit_chunk(samples: np.ndarray, target: int = CHUNK_SAMPLES) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size < target:
        return np.pad(x, (0, target - x.size))
    if x.size > target:
        return x[:target]
    return x


def _to_pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


_NON_MIC_KEYWORDS = (
    "映射器", "主声音捕获", "主声音驱动", "立体声混音", "sound mapper",
    "primary sound capture", "primary sound driver", "stereo mix", "loopback", "what u hear",
)
_VIRTUAL_MIC_KEYWORDS = (
    "virtual", "todesk", "gvaudio", "nahimic", "remote sound",
    "虚拟", "远程音频",
)
_UNSET = object()


def _looks_non_mic(name: str) -> bool:
    low = str(name or "").lower()
    return any(k in low for k in _NON_MIC_KEYWORDS)


def _looks_virtual(name: str) -> bool:
    low = str(name or "").lower()
    return any(k in low for k in _VIRTUAL_MIC_KEYWORDS)


def _input_entries(devices: Any) -> list[dict[str, Any]]:
    """整理可用输入设备：过滤声音映射器/混音等占位设备，按名称去重并标注虚拟设备。"""
    entries: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels") or 0) <= 0:
            continue
        name = str(dev.get("name") or f"设备 {idx}")
        entries.append({
            "index": idx,
            "name": name,
            "channels": int(dev.get("max_input_channels") or 0),
            "samplerate": int(round(float(dev.get("default_samplerate") or 48000))),
            "virtual": _looks_virtual(name),
            "usable": not _looks_non_mic(name),
        })
    usable = [e for e in entries if e["usable"]] or entries
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for e in usable:
        key = " ".join(e["name"].split()).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(e)
    return deduped


def _preferred_input_index(devices: Any = None) -> Optional[int]:
    """选择实际可用的默认输入：系统默认若是虚拟声卡/静音设备，优先挑物理麦克风。"""
    if sd is None:
        return None
    try:
        raw = devices if devices is not None else sd.query_devices()
        entries = _input_entries(raw)
        if not entries:
            return None
        try:
            default_in = int(sd.default.device[0])
        except Exception:
            default_in = None
        if default_in is not None:
            for e in entries:
                if e["index"] == default_in and not e["virtual"]:
                    return int(default_in)
        for e in entries:
            if not e["virtual"]:
                return int(e["index"])
        if default_in is not None:
            for e in entries:
                if e["index"] == default_in:
                    return int(default_in)
        return int(entries[0]["index"])
    except Exception:
        return None


def _input_candidates(device_index: Optional[int]) -> list[int]:
    """本次打开麦克风按顺序尝试的设备：用户所选（若有效）→ 智能默认 → 其余物理/输入设备。"""
    if sd is None:
        return []
    try:
        raw = sd.query_devices()
    except Exception:
        return []
    entries = _input_entries(raw)
    valid = {int(e["index"]) for e in entries}
    all_inputs = [int(i) for i, d in enumerate(raw) if int(d.get("max_input_channels") or 0) > 0]
    order: list[int] = []
    has_physical = any(not e["virtual"] for e in entries)
    req_valid = False
    if device_index is not None:
        try:
            req = int(device_index)
        except (TypeError, ValueError):
            req = None
        if req is not None and req in valid:
            req_valid = True
            req_entry = next(e for e in entries if e["index"] == req)
            # 保存的若是 GVAUDIO / ToDesk 之类虚拟声卡，自动让位给物理麦克风（后续仍可作为兜底尝试）
            if not (req_entry["virtual"] and has_physical):
                order.append(req)
    default_in = None
    try:
        default_in = int(sd.default.device[0])
    except Exception:
        default_in = None
    if default_in is not None and default_in in all_inputs and default_in not in order and device_index is None:
        # 仅当用户没指定设备时，默认若为虚拟设备要排到物理麦克风后面
        default_entry = next((e for e in entries if e["index"] == default_in), None)
        if default_entry is not None and not default_entry["virtual"]:
            order.append(default_in)
    preferred = _preferred_input_index(raw)
    if preferred is not None and preferred not in order:
        order.append(preferred)
    for e in entries:
        if int(e["index"]) not in order:
            order.append(int(e["index"]))
    if req_valid:
        try:
            req = int(device_index)  # type: ignore[arg-type]
            if req not in order:
                order.append(req)
        except (TypeError, ValueError):
            pass
    if default_in is not None and default_in in all_inputs and default_in not in order:
        order.append(default_in)
    for idx in all_inputs:
        if idx not in order:
            order.append(idx)
    return order


def _output_entries(devices: Any) -> list[dict[str, Any]]:
    """整理可用输出设备：过滤声音映射器/主声音驱动等占位设备，按名称去重并标注虚拟声卡。"""
    entries: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_output_channels") or 0) <= 0:
            continue
        name = str(dev.get("name") or f"设备 {idx}")
        entries.append({
            "index": idx,
            "name": name,
            "channels": int(dev.get("max_output_channels") or 0),
            "samplerate": int(round(float(dev.get("default_samplerate") or 48000))),
            "virtual": _looks_virtual(name),
            "usable": not _looks_non_mic(name),
        })
    usable = [e for e in entries if e["usable"]] or entries
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for e in usable:
        key = " ".join(e["name"].split()).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(e)
    return deduped


def _preferred_output_index(devices: Any = None) -> Optional[int]:
    """选择实际可用的默认输出：系统默认若是 GVAUDIO / ToDesk 等虚拟声卡，优先挑物理耳机或扬声器。"""
    if sd is None:
        return None
    try:
        raw = devices if devices is not None else sd.query_devices()
        entries = _output_entries(raw)
        if not entries:
            return None
        try:
            default_out = int(sd.default.device[1])
        except Exception:
            default_out = None
        if default_out is not None:
            for e in entries:
                if e["index"] == default_out and not e["virtual"]:
                    return int(default_out)
        for e in entries:
            if not e["virtual"]:
                return int(e["index"])
        if default_out is not None:
            for e in entries:
                if e["index"] == default_out:
                    return int(default_out)
        return int(entries[0]["index"])
    except Exception:
        return None


def _output_candidates(device_index: Optional[int]) -> list[int]:
    """本次播放耳语按顺序尝试的输出设备：用户所选（若有效）→ 智能默认（避开虚拟声卡）→ 其余输出设备。"""
    if sd is None:
        return []
    try:
        raw = sd.query_devices()
    except Exception:
        return []
    entries = _output_entries(raw)
    valid = {int(e["index"]) for e in entries}
    all_outputs = [int(i) for i, d in enumerate(raw) if int(d.get("max_output_channels") or 0) > 0]
    order: list[int] = []
    if device_index is not None:
        try:
            req = int(device_index)
        except (TypeError, ValueError):
            req = None
        if req is not None and req in all_outputs:
            order.append(req)
    preferred = _preferred_output_index(raw)
    if preferred is not None and preferred not in order:
        order.append(preferred)
    for e in entries:
        if not e["virtual"] and int(e["index"]) not in order:
            order.append(int(e["index"]))
    for e in entries:
        if int(e["index"]) not in order:
            order.append(int(e["index"]))
    for idx in all_outputs:
        if idx not in order:
            order.append(idx)
    return order


def list_audio_devices() -> dict[str, Any]:
    """返回原生客户端可选的输入/输出设备列表。"""
    result: dict[str, Any] = {
        "inputs": [],
        "outputs": [],
        "default_input": None,
        "default_output": None,
        "error": "",
    }
    if sd is None:
        result["error"] = "未安装 sounddevice"
        return result
    try:
        devices = sd.query_devices()
        for e in _input_entries(devices):
            result["inputs"].append({
                "index": int(e["index"]),
                "name": str(e["name"]),
                "channels": int(e["channels"]),
                "samplerate": int(e["samplerate"]),
                "virtual": bool(e["virtual"]),
            })
        result["default_input"] = _preferred_input_index(devices)
        for e in _output_entries(devices):
            result["outputs"].append({
                "index": int(e["index"]),
                "name": str(e["name"]),
                "channels": int(e["channels"]),
                "samplerate": int(e["samplerate"]),
                "virtual": bool(e["virtual"]),
            })
        result["default_output"] = _preferred_output_index(devices)
    except Exception as exc:
        result["error"] = f"读取音频设备失败：{exc}"
    return result


def record_pcm_clip(device_index: Optional[int] = None, seconds: float = 3.0) -> bytes:
    """录制一段麦克风语音并转成 16kHz 单声道 PCM16，用于声纹预录（阻塞函数，放工作线程调用）。"""
    if sd is None:
        raise RuntimeError("未安装 sounddevice，无法录音")
    try:
        req = int(device_index) if device_index is not None else None
    except (TypeError, ValueError):
        req = None
    cands = _input_candidates(req)
    dev = cands[0] if cands else None
    info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
    sr = max(8000, min(96000, int(round(float(info.get("default_samplerate") or 48000)))))
    frames = max(1, int(sr * seconds))
    data = sd.rec(frames, samplerate=sr, channels=1, dtype="float32", device=dev)
    sd.wait()
    mono = np.asarray(data, dtype=np.float32).reshape(-1)
    out = _fit_to_length(_resample_to_16k(mono, sr), int(TARGET_SAMPLE_RATE * seconds))
    return _to_pcm16(out)


def _fit_to_length(samples: np.ndarray, target: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size >= target:
        return x[:target]
    return np.pad(x, (0, target - x.size))


class MicCapture(QObject):
    """麦克风采集器：把任意设备采样率统一成 40ms / 16kHz PCM16 数据块。"""

    chunk = pyqtSignal(bytes)
    level = pyqtSignal(float)
    error = pyqtSignal(str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._stream = None
        self._running = False
        self._device_sr = TARGET_SAMPLE_RATE
        self._lock = threading.Lock()
        self.device_index: Optional[int] = None
        self.device_name: str = ""
        self.requested_device: Optional[int] = None
        self.used_fallback: bool = False

    @property
    def running(self) -> bool:
        return bool(self._running)

    def start(self, device_index: Optional[int] = None) -> bool:
        self.stop()
        if sd is None:
            self.error.emit("未安装 sounddevice，无法使用麦克风；可先用演示模式体验。")
            return False
        try:
            req = int(device_index) if device_index not in (None, "", -1) else None
        except (TypeError, ValueError):
            req = None
        self.requested_device = req
        self.used_fallback = False
        candidates = _input_candidates(req)
        if not candidates:
            # 极端情况下枚举失败，退回系统默认
            candidates = [None]  # type: ignore[list-item]
        errors: list[str] = []
        for dev in candidates:
            try:
                if dev is not None:
                    info = sd.query_devices(dev, "input")
                else:
                    info = sd.query_devices(kind="input")
                if dev is None:
                    # 无索引时明确取首选输入，避免落到虚拟默认设备
                    pref = _preferred_input_index()
                    if pref is not None:
                        dev = pref
                        info = sd.query_devices(dev, "input")
                sr = max(8000, min(96000, int(round(float(info.get("default_samplerate") or 48000)))))
                blocksize = max(128, int(round(sr * 0.04)))
                stream = sd.InputStream(
                    device=dev,
                    channels=1,
                    samplerate=sr,
                    dtype="float32",
                    blocksize=blocksize,
                    callback=self._callback,
                )
                self._device_sr = sr
                self._stream = stream
                self._running = True
                stream.start()
                self.device_index = int(dev) if dev is not None else None
                self.device_name = str(info.get("name") or "")
                self.used_fallback = bool(req is not None and self.device_index != req)
                return True
            except Exception as exc:
                errors.append(str(exc))
                self._running = False
                self._stream = None
                continue
        detail = errors[-1] if errors else "没有可用的录音设备"
        self.device_index = None
        self.device_name = ""
        self.error.emit(f"无法打开麦克风：{detail}。请在设置中重新选择「收音麦克风」，或检查系统麦克风权限。")
        return False

    def stop(self) -> None:
        self._running = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if not self._running:
            return
        try:
            audio = np.asarray(indata, dtype=np.float32).reshape(-1).copy()
            rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
            self.level.emit(min(1.0, rms * 6.0))
            resampled = _resample_to_16k(audio, self._device_sr)
            pcm = _to_pcm16(_fit_chunk(resampled))
            self.chunk.emit(pcm)
        except Exception:
            # PortAudio 回调内绝不向外抛异常
            return


class SoundPlayer(QObject):
    """WAV 耳语播放器：支持音量、左/右/双耳与随时打断。"""

    started = pyqtSignal(str)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.volume = 0.85
        self.pan = "both"
        self.device: Optional[int] = None
        self._token = 0
        self._stop_event = threading.Event()
        self._playing = False
        self._current_id = ""
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        # 当前耳语/倒计时音频的 16k 单声道参考波形，供桌面端本地回声抑制使用
        self._ref_mono: Optional[np.ndarray] = None
        self._ref_started_at = 0.0
        self._ref_playing = False
        self._ref_item_id = ""

    @property
    def playing(self) -> bool:
        return bool(self._playing)

    @property
    def current_id(self) -> str:
        return self._current_id

    def playback_reference(self) -> Optional[tuple[np.ndarray, float, bool, str]]:
        """返回 (参考波形@16k, 播放开始时间, 是否仍在播放, 条目 id)。"""
        with self._lock:
            if self._ref_mono is None or self._ref_mono.size == 0:
                return None
            return (
                self._ref_mono,
                float(self._ref_started_at),
                bool(self._ref_playing),
                str(self._ref_item_id),
            )

    def set_options(self, volume: Optional[float] = None, pan: Optional[str] = None,
                    device: Any = _UNSET) -> None:
        if volume is not None:
            self.volume = max(0.0, min(1.0, float(volume)))
        if pan in ("left", "right", "both"):
            self.pan = str(pan)
        if device is not _UNSET:
            if device in (None, "", -1):
                self.device = None
            else:
                try:
                    self.device = int(device) if int(device) >= 0 else None
                except (TypeError, ValueError):
                    self.device = None

    def stop(self) -> None:
        with self._lock:
            self._token += 1
            self._stop_event.set()
            self._playing = False
            self._current_id = ""
            self._ref_playing = False
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def play_wav_bytes(self, data: bytes, item_id: str) -> bool:
        if not data:
            self.error.emit("音频内容为空")
            return False
        if sd is None:
            self.error.emit("未安装 sounddevice，无法播放耳语")
            return False
        decoded = _decode_wav(data)
        if decoded is None:
            self.error.emit("耳语音频解码失败")
            return False
        sr, mono = decoded
        if mono.size == 0:
            self.error.emit("耳语音频为空")
            return False
        stereo = self._build_stereo(mono)
        # 提前准备 16k 参考波形（含当前音量），用于播放期间本地回声抑制
        try:
            ref16 = _resample_to_16k(mono, sr) * max(0.0, min(1.0, float(self.volume)))
            ref16 = np.clip(ref16, -1.0, 1.0).astype(np.float32)
        except Exception:
            ref16 = None
        self.stop()
        with self._lock:
            self._token += 1
            token = self._token
            self._stop_event = threading.Event()
            self._current_id = item_id
            self._playing = True
            self._ref_mono = ref16 if (ref16 is not None and ref16.size > 0) else None
            self._ref_started_at = 0.0
            self._ref_playing = False
            self._ref_item_id = str(item_id)
        thread = threading.Thread(
            target=self._run,
            args=(token, sr, stereo, item_id, self._stop_event),
            name="earwhisper-whisper-audio",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return True

    def _build_stereo(self, mono: np.ndarray) -> np.ndarray:
        vol = max(0.0, min(1.0, float(self.volume)))
        pan = self.pan if self.pan in ("left", "right", "both") else "both"
        if pan == "left":
            left, right = vol, 0.0
        elif pan == "right":
            left, right = 0.0, vol
        else:
            left, right = vol, vol
        stereo = np.zeros((mono.size, 2), dtype=np.float32)
        stereo[:, 0] = mono * left
        stereo[:, 1] = mono * right
        return stereo

    def _run(self, token: int, sr: int, stereo: np.ndarray, item_id: str,
             stop_event: threading.Event) -> None:
        try:
            candidates = _output_candidates(self.device)
            if not candidates:
                candidates = [self.device]  # type: ignore[list-item]
            last_exc: Optional[Exception] = None
            played = False
            for dev in candidates:
                try:
                    sd.play(stereo, int(sr), device=dev)
                    played = True
                    break
                except Exception as exc:
                    last_exc = exc
                    continue
            if not played:
                raise last_exc or RuntimeError("没有可用的音频输出设备")
            if token != self._token:
                sd.stop()
                return
            # sd.play 返回后再记播放起点，此时实际出声还包含输出设备缓冲延迟，
            # 由回声对齐搜索在 0~450ms 范围内自动找到真实声学延迟。
            with self._lock:
                if token == self._token:
                    self._ref_started_at = time.monotonic()
                    self._ref_playing = True
            self.started.emit(item_id)
            while not stop_event.wait(0.04):
                stream = sd.get_stream() if sd is not None else None
                if stream is None or not getattr(stream, "active", False):
                    break
            try:
                sd.stop()
            except Exception:
                pass
        except Exception as exc:
            if token == self._token:
                self._playing = False
                self._current_id = ""
                with self._lock:
                    self._ref_playing = False
                self.error.emit(f"播放耳语失败：{exc}")
            return
        if token == self._token:
            self._playing = False
            self._current_id = ""
            with self._lock:
                self._ref_playing = False
            self.finished.emit(item_id)


def _wav_to_mono_float(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float32)
    if x.dtype == np.int16:
        return x.astype(np.float32) / 32768.0
    if x.dtype == np.int32:
        return x.astype(np.float32) / 2147483648.0
    if x.dtype == np.uint8:
        return (x.astype(np.float32) - 128.0) / 128.0
    return x.astype(np.float32)


def _decode_wav(data: bytes) -> Optional[tuple[int, np.ndarray]]:
    """解码 WAV，返回 (采样率, 单声道 float32 波形)。"""
    try:
        from scipy.io import wavfile

        sr, arr = wavfile.read(io.BytesIO(data))
        mono = _wav_to_mono_float(arr)
        if mono.size > 0 and int(sr) > 0:
            return int(sr), mono
    except Exception:
        pass
    try:
        import wave

        with wave.open(io.BytesIO(data), "rb") as wf:
            sr = int(wf.getframerate())
            frames = wf.readframes(wf.getnframes())
            width = wf.getsampwidth()
            channels = int(wf.getnchannels())
        if width == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        return sr, arr.astype(np.float32)
    except Exception:
        return None
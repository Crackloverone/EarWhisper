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
        try:
            default_in, default_out = sd.default.device
        except Exception:
            default_in, default_out = None, None
        for idx, dev in enumerate(devices):
            name = str(dev.get("name") or f"设备 {idx}")
            sr = int(round(float(dev.get("default_samplerate") or 48000)))
            if int(dev.get("max_input_channels") or 0) > 0:
                result["inputs"].append({
                    "index": idx,
                    "name": name,
                    "channels": int(dev.get("max_input_channels") or 0),
                    "samplerate": sr,
                })
                if default_in is not None and int(default_in) == idx:
                    result["default_input"] = idx
            if int(dev.get("max_output_channels") or 0) > 0:
                result["outputs"].append({
                    "index": idx,
                    "name": name,
                    "channels": int(dev.get("max_output_channels") or 0),
                    "samplerate": sr,
                })
                if default_out is not None and int(default_out) == idx:
                    result["default_output"] = idx
    except Exception as exc:
        result["error"] = f"读取音频设备失败：{exc}"
    return result


def record_pcm_clip(device_index: Optional[int] = None, seconds: float = 3.0) -> bytes:
    """录制一段麦克风语音并转成 16kHz 单声道 PCM16，用于声纹预录（阻塞函数，放工作线程调用）。"""
    if sd is None:
        raise RuntimeError("未安装 sounddevice，无法录音")
    dev = device_index if device_index is not None else None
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

    @property
    def running(self) -> bool:
        return bool(self._running)

    def start(self, device_index: Optional[int] = None) -> bool:
        self.stop()
        if sd is None:
            self.error.emit("未安装 sounddevice，无法使用麦克风；可先用演示模式体验。")
            return False
        try:
            if device_index is not None and int(device_index) >= 0:
                dev = int(device_index)
                info = sd.query_devices(dev, "input")
            else:
                dev = None
                info = sd.query_devices(kind="input")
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
            return True
        except Exception as exc:
            self._running = False
            self._stream = None
            self.error.emit(f"无法打开麦克风：{exc}")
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

    @property
    def playing(self) -> bool:
        return bool(self._playing)

    @property
    def current_id(self) -> str:
        return self._current_id

    def set_options(self, volume: Optional[float] = None, pan: Optional[str] = None,
                    device: Any = None) -> None:
        if volume is not None:
            self.volume = max(0.0, min(1.0, float(volume)))
        if pan in ("left", "right", "both"):
            self.pan = str(pan)
        if device is not None:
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
        self.stop()
        with self._lock:
            self._token += 1
            token = self._token
            self._stop_event = threading.Event()
            self._current_id = item_id
            self._playing = True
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
            sd.play(stereo, int(sr), device=self.device)
            if token != self._token:
                sd.stop()
                return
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
                self.error.emit(f"播放耳语失败：{exc}")
            return
        if token == self._token:
            self._playing = False
            self._current_id = ""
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
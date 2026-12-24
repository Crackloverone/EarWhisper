"""SenseVoice 声学情绪与语音事件标签封装（仅作粗粒度参考与软提示权重，不作卡壳硬触发）。"""
from __future__ import annotations

import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import settings

EMOTION_LABELS_ZH: dict[str, str] = {
    "HAPPY": "积极/轻快",
    "NEUTRAL": "平稳",
    "SAD": "低落/迟缓",
    "ANGRY": "激动/紧绷",
    "FEARFUL": "紧张",
    "FEAR": "紧张",
    "DISGUSTED": "不适/排斥",
    "SURPRISED": "惊讶",
    "EMO_UNKNOWN": "未标注",
}

EVENT_LABELS_ZH: dict[str, str] = {
    "Speech": "语音",
    "SPEECH": "语音",
    "Laughter": "笑声",
    "LAUGHTER": "笑声",
    "Applause": "掌声",
    "APPLAUSE": "掌声",
    "BGM": "背景音乐",
    "Noise": "环境噪声",
    "Cough": "咳嗽",
    "Sigh": "叹气",
    "Cry": "哭声",
}

_TAG_RE = re.compile(r"<\|([^|>]+)\|>")


def _clean_tag(raw: Any) -> str:
    s = str(raw or "").strip()
    m = _TAG_RE.fullmatch(s)
    return m.group(1) if m else s


def _strip_tags(text: Any) -> str:
    return _TAG_RE.sub("", str(text or "")).strip()


def resolve_sensevoice_files() -> Optional[tuple[Path, Path]]:
    d = Path(settings.sensevoice_model_dir)
    tokens = d / "tokens.txt"
    model = d / "model.int8.onnx"
    if not model.is_file():
        model = d / "model.onnx"
    if model.is_file() and tokens.is_file():
        return model, tokens
    return None


class SenseVoiceEmotionAnalyzer:
    """懒加载单例，线程内串行解码，结果带明确“粗粒度声学参考”标识。"""

    _instance: Optional["SenseVoiceEmotionAnalyzer"] = None
    _inst_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "SenseVoiceEmotionAnalyzer":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        self.available = False
        self.error: Optional[str] = None
        self.load_ms = 0
        self.infer_ms_list: list[float] = []
        self.calls = 0
        self._rec = None
        self._lock = threading.Lock()
        self._loaded = False

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self.available
        self._loaded = True
        files = resolve_sensevoice_files()
        if files is None:
            self.error = f"SenseVoice 模型未就绪：{settings.sensevoice_model_dir}"
            return False
        t0 = time.perf_counter()
        try:
            from sherpa_onnx.offline_recognizer import OfflineRecognizer

            model, tokens = files
            self._rec = OfflineRecognizer.from_sense_voice(
                model=str(model), tokens=str(tokens),
                num_threads=int(settings.sensevoice_num_threads),
                language="zh", use_itn=True,
            )
            self.available = True
            self.load_ms = int((time.perf_counter() - t0) * 1000)
            return True
        except Exception as exc:
            self.available = False
            self.error = f"SenseVoice 加载失败：{exc}"
            return False

    def analyze(self, samples: np.ndarray, sample_rate: int = 16000) -> dict[str, Any]:
        if not bool(settings.sensevoice_enabled):
            return {"enabled": False, "available": False, "emotion_label_zh": "未开启"}
        with self._lock:
            if not self._ensure_loaded() or self._rec is None:
                return {"enabled": True, "available": False, "error": self.error}
            x = np.asarray(samples, dtype=np.float32).reshape(-1)
            if x.size < int(0.4 * sample_rate):
                return {"enabled": True, "available": True, "skipped": "音频过短(<0.4s)"}
            if int(sample_rate) != 16000:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(int(sample_rate), 16000)
                x = resample_poly(x, 16000 // g, int(sample_rate) // g).astype(np.float32)
            # 截取前 12 秒以内避免长段过慢
            x = x[:16000 * 12]
            t0 = time.perf_counter()
            s = self._rec.create_stream()
            s.accept_waveform(16000, x)
            self._rec.decode_stream(s)
            r = s.result
            ms = (time.perf_counter() - t0) * 1000.0
            self.calls += 1
            self.infer_ms_list.append(ms)
            if len(self.infer_ms_list) > 50:
                self.infer_ms_list = self.infer_ms_list[-50:]
        emo_raw = _clean_tag(getattr(r, "emotion", ""))
        ev_raw = _clean_tag(getattr(r, "event", ""))
        lang_raw = _clean_tag(getattr(r, "lang", ""))
        emo_zh = EMOTION_LABELS_ZH.get(emo_raw.upper(), emo_raw or "未知")
        ev_zh = EVENT_LABELS_ZH.get(ev_raw, EVENT_LABELS_ZH.get(ev_raw.upper(), ev_raw or "未知"))
        return {
            "enabled": True,
            "available": True,
            "emotion": emo_raw,
            "emotion_label_zh": emo_zh,
            "event": ev_raw,
            "event_label_zh": ev_zh,
            "lang": lang_raw,
            "text": _strip_tags(getattr(r, "text", "")),
            "infer_ms": round(ms, 1),
            "is_reference_only": True,
            "note": "SenseVoice 情绪/事件标签为粗粒度声学参考，不作卡壳硬触发依据",
        }

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(settings.sensevoice_enabled),
            "available": bool(self.available),
            "loaded": self._loaded,
            "load_ms": self.load_ms,
            "calls": self.calls,
            "avg_infer_ms": round(float(np.mean(self.infer_ms_list)), 1) if self.infer_ms_list else 0.0,
            "error": self.error,
        }


def soft_pace_factor(emotion_code: str, p_hesitate: float = 0.0) -> float:
    """由情绪参考与声学犹豫概率计算柔性语速参考系数（范围 [0.92, 1.06]，1.0 为不变）。"""
    code = (emotion_code or "").upper()
    base = 1.0
    if code in ("SAD", "FEARFUL", "FEAR"):
        base = 0.95
    elif code in ("HAPPY", "ANGRY"):
        base = 1.03
    if p_hesitate >= 0.6:
        base -= 0.02
    return round(max(0.92, min(1.06, base)), 2)

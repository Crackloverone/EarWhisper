"""声学-文本多模态卡壳融合（F0/能量/谱特征 + 容错水词/重复度 + 游标停滞信号）。

融合公式：
    S_stall = w1 * P_hesitate + w2 * rho_filler + w3 * I(cursor_stalled and VAD_active)

其中 P_hesitate 由小型 sklearn 梯度提升分类器在声学特征上预测（模型文件缺失时使用线性回退）；
rho_filler 由容错水词规则与局部 N-gram 重复度计算。所有接口纯函数化/轻状态，方便单测与离线评测。
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import settings

FEATURE_NAMES: tuple[str, ...] = (
    "rms_mean",
    "rms_std",
    "rms_cv",
    "zcr_mean",
    "f0_mean",
    "f0_std",
    "f0_slope",
    "spectral_centroid",
    "spectral_flux",
    "syllable_rate",
    "pause_ratio",
    "speech_ratio",
)

# 核心犹豫语气词：强信号
_CORE_FILLERS = ("嗯", "呃", "额", "唔", "呣", "嗯哼")
# 语境填充词：中等信号，单独一个也可能是正常句式，权重较低
_CONTEXT_FILLERS = ("那个", "就是", "然后")
# ASR 常把轻声“嗯/那个”错识为“噔/哟/比如”等：只在极短句或紧邻语气词时容错采纳，避免误伤正文用词
_SUSPECT_FILLERS = ("噔", "哟", "嗯咯")

_TAG_NORM = re.compile(r"[\s，。！？、；：,.!?;:…~～\"'“”‘’（）()【】\[\]<>《》\-—_/\\]+")


def _normalize_cn(text: str) -> str:
    return _TAG_NORM.sub("", str(text or ""))


def extract_acoustic_features(audio: np.ndarray, sample_rate: int = 16000, max_seconds: float = 4.0) -> dict[str, float]:
    """从一段音频提取 12 维可解释声学特征（F0、RMS、ZCR、谱质心/通量、音节速率、停顿比）。"""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    sr = int(sample_rate)
    if x.size == 0 or sr <= 0:
        return {k: 0.0 for k in FEATURE_NAMES}
    max_n = int(max_seconds * sr)
    if x.size > max_n:
        x = x[-max_n:]
    peak = float(np.max(np.abs(x))) or 1.0
    if peak > 1.0:
        x = x / peak

    win = max(160, int(0.025 * sr))
    hop = max(80, int(0.01 * sr))
    n_frames = max(1, (x.size - win) // hop + 1)
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, win), strides=(x.strides[0] * hop, x.strides[0]))
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    rms_cv = float(rms_std / (rms_mean + 1e-6))
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    zcr_mean = float(np.mean(zcr))

    # 自适应停顿阈值（不低于绝对底噪门限）
    pause_thr = max(0.006, rms_mean * 0.35)
    active = rms >= pause_thr
    pause_ratio = float(1.0 - np.mean(active))
    speech_ratio = float(np.mean(active))

    # F0 自相关基频估计（每 40ms 一帧，75–450Hz）
    f0_win = int(0.04 * sr)
    f0_hop = int(0.04 * sr)
    f0s: list[float] = []
    min_lag = max(1, int(sr / 450.0))
    max_lag = min(f0_win - 2, int(sr / 75.0))
    for start in range(0, max(0, x.size - f0_win + 1), f0_hop):
        seg = x[start:start + f0_win].astype(np.float64)
        if float(np.sqrt(np.mean(seg ** 2))) < pause_thr:
            continue
        seg = seg - np.mean(seg)
        n_fft = 1 << int(math.ceil(math.log2(2 * f0_win)))
        spec = np.fft.rfft(seg, n=n_fft)
        ac = np.fft.irfft(np.abs(spec) ** 2, n=n_fft)[:f0_win]
        if ac[0] <= 1e-9:
            continue
        ac = ac / ac[0]
        region = ac[min_lag:max_lag + 1]
        if region.size == 0:
            continue
        lag = int(np.argmax(region)) + min_lag
        strength = float(ac[lag])
        if strength >= 0.35:
            f0s.append(sr / lag)
    if len(f0s) >= 3:
        f0_arr = np.asarray(f0s, dtype=np.float64)
        f0_mean = float(np.median(f0_arr))
        f0_std = float(np.std(f0_arr) / max(f0_mean, 1.0))  # 相对音高波动系数
        xs = np.arange(len(f0_arr), dtype=np.float64)
        f0_slope = float(np.polyfit(xs, f0_arr, 1)[0] / max(f0_mean, 1.0))
    else:
        f0_mean, f0_std, f0_slope = 0.0, 0.0, 0.0

    # 谱质心与谱通量
    sp = np.abs(np.fft.rfft(frames * np.hanning(win)[None, :], axis=1))
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    denom = np.sum(sp, axis=1) + 1e-9
    cent = np.sum(sp * freqs[None, :], axis=1) / denom
    spectral_centroid = float(np.mean(cent) / 1000.0)  # kHz 便于数值尺度接近
    if sp.shape[0] > 1:
        norm_sp = sp / (np.linalg.norm(sp, axis=1, keepdims=True) + 1e-9)
        flux = np.sqrt(np.sum(np.diff(norm_sp, axis=0) ** 2, axis=1))
        spectral_flux = float(np.mean(flux))
    else:
        spectral_flux = 0.0

    # 音节速率：短时能量包络峰值数 / 有声时长
    env = rms[active] if np.any(active) else rms
    syl_rate = 0.0
    if env.size >= 5:
        min_dist = max(1, int(0.14 * sr / hop))
        peaks = []
        last_p = -min_dist * 2
        thr_env = float(np.mean(env) * 0.85)
        for i in range(1, env.size - 1):
            if env[i] >= thr_env and env[i] >= env[i - 1] and env[i] >= env[i + 1]:
                if i - last_p >= min_dist:
                    peaks.append(i)
                    last_p = i
                elif peaks and env[i] > env[peaks[-1]]:
                    peaks[-1] = i
        dur_speech = max(0.2, float(np.sum(active)) * hop / sr)
        syl_rate = float(len(peaks) / dur_speech)

    vals = {
        "rms_mean": min(1.0, rms_mean * 5.0),
        "rms_std": min(1.0, rms_std * 10.0),
        "rms_cv": min(3.0, rms_cv),
        "zcr_mean": min(1.0, zcr_mean),
        "f0_mean": min(450.0, f0_mean) / 100.0,
        "f0_std": min(1.0, f0_std),
        "f0_slope": max(-1.0, min(1.0, f0_slope)),
        "spectral_centroid": min(5.0, spectral_centroid),
        "spectral_flux": min(3.0, spectral_flux),
        "syllable_rate": min(12.0, syl_rate) / 10.0,
        "pause_ratio": pause_ratio,
        "speech_ratio": speech_ratio,
    }
    return {k: round(float(vals[k]), 5) for k in FEATURE_NAMES}


def feature_vector(feats: dict[str, float]) -> np.ndarray:
    return np.array([[float(feats.get(k, 0.0)) for k in FEATURE_NAMES]], dtype=np.float32)


def heuristic_hesitation_prob(feats: dict[str, float]) -> float:
    """无训练模型文件时的可解释回退概率（sigmoid 线性组合）。"""
    z = (
        -1.6
        + 2.4 * float(feats.get("pause_ratio", 0.0))
        - 2.2 * float(feats.get("syllable_rate", 0.0)) / 1.0
        + 0.9 * min(2.0, float(feats.get("rms_cv", 0.0)))
        + 1.4 * float(feats.get("f0_std", 0.0))
        - 0.4 * float(feats.get("zcr_mean", 0.0))
    )
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z)))))


class StallFusionAnalyzer:
    """声学犹豫分类器 + 容错水词/N-gram 分析 + 三信号融合。"""

    def __init__(self, model_path: Optional[Path] = None, load_model: bool = True):
        self.model_path = Path(model_path) if model_path is not None else Path(settings.stall_fusion_model_path)
        self.model = None
        self.model_kind = "heuristic_fallback"
        self.weights = (0.50, 0.30, 0.20)
        if load_model:
            self.load()

    def load(self) -> bool:
        try:
            if self.model_path.is_file():
                import joblib

                obj = joblib.load(self.model_path)
                if isinstance(obj, dict) and "model" in obj:
                    self.model = obj["model"]
                    self.weights = tuple(obj.get("weights", self.weights))  # type: ignore[assignment]
                else:
                    self.model = obj
                self.model_kind = type(self.model).__name__
                return True
        except Exception:
            self.model = None
        self.model_kind = "heuristic_fallback"
        return False

    def predict_hesitation(self, feats: dict[str, float]) -> float:
        if self.model is not None:
            try:
                p = self.model.predict_proba(feature_vector(feats))[0][1]
                return float(max(0.0, min(1.0, p)))
            except Exception:
                pass
        return heuristic_hesitation_prob(feats)

    @staticmethod
    def text_filler_score(text: str) -> dict[str, float]:
        norm = _normalize_cn(text)
        n_chars = len(norm)
        core_hits = sum(norm.count(w) for w in _CORE_FILLERS)
        ctx_hits = sum(norm.count(w) for w in _CONTEXT_FILLERS)
        # “嗯哼”里包含“嗯”，去重避免重复计数
        overlap = norm.count("嗯哼")
        core_hits = max(0, core_hits - overlap)
        suspect_hits = 0
        for w in _SUSPECT_FILLERS:
            if w in norm and (n_chars <= 6 or re.search(rf"[嗯呃额啊]{w}|{w}[嗯呃额啊]", norm)):
                suspect_hits += norm.count(w)

        # 局部 2~4 字 N-gram 紧相邻重复度（如“那个那个”“我们我们”）
        tail = norm[-32:]
        rep_chars = 0
        for n in (2, 3, 4):
            i = 0
            while i + 2 * n <= len(tail):
                if tail[i:i + n] == tail[i + n:i + 2 * n]:
                    rep_chars = max(rep_chars, 2 * n)
                    i += 2 * n
                else:
                    i += 1
        rep_ratio = (rep_chars / max(8.0, float(min(n_chars, 32)))) if n_chars else 0.0
        weighted = core_hits * 1.0 + suspect_hits * 0.8 + ctx_hits * 0.28
        rho = min(1.0, 0.45 * weighted + 2.5 * rep_ratio)
        return {
            "rho_filler": round(rho, 4),
            "core_filler_hits": core_hits,
            "context_filler_hits": ctx_hits,
            "suspect_filler_hits": suspect_hits,
            "repeat_ratio": round(rep_ratio, 4),
        }

    def analyze(
        self,
        audio: Optional[np.ndarray],
        text: str,
        *,
        cursor_stalled: bool = False,
        vad_active: bool = False,
        sample_rate: int = 16000,
        no_progress_s: float = 0.0,
    ) -> dict[str, Any]:
        feats = extract_acoustic_features(audio, sample_rate) if audio is not None and len(audio) else {k: 0.0 for k in FEATURE_NAMES}
        p_hes = self.predict_hesitation(feats) if (audio is not None and len(audio)) else 0.0
        f = self.text_filler_score(text)
        rho = float(f["rho_filler"])
        ind = 1.0 if (cursor_stalled and vad_active) else 0.0
        w1, w2, w3 = self.weights
        s = w1 * p_hes + w2 * rho + w3 * ind
        # 长句内明确水词连发时给予轻微加成，不单独硬触发
        if f["core_filler_hits"] >= 2:
            s = min(1.0, s + 0.08)
        return {
            "p_hesitate": round(p_hes, 4),
            "rho_filler": round(rho, 4),
            "cursor_stalled_vad": int(ind),
            "s_stall": round(float(s), 4),
            "no_progress_s": round(float(no_progress_s), 2),
            "filler_detail": f,
            "acoustic_features": feats,
            "model_kind": self.model_kind,
            "fused_hit": bool(s >= settings.stall_fusion_threshold),
        }


def train_fusion_model(X: np.ndarray, y: np.ndarray, out_path: Optional[Path] = None) -> dict[str, Any]:
    """训练 sklearn 小型梯度提升分类器并持久化。"""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold

    clf = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    metrics: dict[str, Any] = {}
    if len(np.unique(y)) >= 2 and len(y) >= 10:
        n_splits = min(5, int(np.min(np.bincount(y))))
        if n_splits >= 2:
            from sklearn.metrics import roc_auc_score, f1_score

            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
            pred = (proba >= 0.5).astype(int)
            metrics = {
                "cv_auc": round(float(roc_auc_score(y, proba)), 4),
                "cv_f1": round(float(f1_score(y, pred)), 4),
            }
    clf.fit(X, y)
    path = Path(out_path) if out_path is not None else Path(settings.stall_fusion_model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump({"model": clf, "weights": (0.50, 0.30, 0.20), "features": list(FEATURE_NAMES)}, path)
    return {"model_path": str(path), "samples": int(len(y)), "pos": int(np.sum(y)), **metrics}

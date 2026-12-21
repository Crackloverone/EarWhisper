# -*- coding: utf-8 -*-
"""Round 5 离线转写基础：异常、配置、WAV/清单校验与时间轴映射。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import wave
from pathlib import Path

from .config import ROOT_DIR, settings

SAMPLE_RATE = 16000
ROLES = ("unknown", "student", "teacher", "other")
DEFAULT_MODELS_ROOT = Path(os.getenv("EARWHISPER_MODELS_DIR", str(settings.models_dir)))
DEFAULT_WORKER_PYTHON = os.getenv("EARWHISPER_OFFLINE_PYTHON", sys.executable)
OFFLINE_WORKER = ROOT_DIR / "backend" / "offline_worker.py"
OFFLINE_FAKE_WORKER = ROOT_DIR / "backend" / "offline_fake_worker.py"
WORKER_TIMEOUT_S = float(os.getenv("EARWHISPER_OFFLINE_TIMEOUT", "5400"))


class OfflineError(Exception):
    def __init__(self, code: str, message: str, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


def now_ts() -> float:
    return time.time()


def iso_ts(ts: float | None) -> str | None:
    if not ts:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class TimelineMap:
    """WAV 实际样本坐标 <-> 采集时间轴坐标。

    缺口（缺号/丢帧）只存在于时间轴上，不进入 WAV；WAV 内样本连续。
    片段 [a,b) 映射后起点为 wav_to_timeline(a)，长度仍为 b-a，因此绝不会跨过缺口。
    """

    def __init__(self, manifest: dict):
        self.manifest = manifest or {}
        units = sorted(self.manifest.get("units") or [], key=lambda u: int(u.get("seq", 0)))
        self.units = []
        cursor = 0
        self.normalized = False
        for u in units:
            count = max(0, int(u.get("sample_count") or 0))
            recorded = u.get("sample_start")
            if recorded is not None and int(recorded) != cursor:
                self.normalized = True
            self.units.append({**u, "wav_start_sample": cursor, "sample_count": count})
            cursor += count
        self.wav_total_samples = cursor
        declared = self.manifest.get("timeline_samples")
        try:
            declared = int(declared) if declared is not None else None
        except Exception:
            declared = None
        self.legacy = declared is None
        gaps = []
        for g in self.manifest.get("gaps") or []:
            try:
                s, e = int(g.get("start_sample")), int(g.get("end_sample"))
            except Exception:
                continue
            if e > s >= 0:
                gaps.append({"start_sample": s, "end_sample": e, "reason": str(g.get("reason") or "")})
        gaps.sort(key=lambda g: g["start_sample"])
        clean = []
        for g in gaps:
            if clean and g["start_sample"] < clean[-1]["end_sample"]:
                clean[-1]["end_sample"] = max(clean[-1]["end_sample"], g["end_sample"])
            else:
                clean.append(dict(g))
        self.gaps = clean
        self.gap_total = sum(g["end_sample"] - g["start_sample"] for g in self.gaps)
        self.timeline_total_samples = self.wav_total_samples + self.gap_total
        if declared is not None and declared != self.timeline_total_samples:
            self.normalized = True
        self.declared_timeline_samples = declared
        self._thresholds = []
        acc = 0
        for g in self.gaps:
            self._thresholds.append((g["start_sample"] - acc, g["end_sample"] - g["start_sample"]))
            acc += g["end_sample"] - g["start_sample"]

    def wav_to_timeline(self, wav_pos: int) -> int:
        t = int(wav_pos)
        for threshold_wav, gap_len in self._thresholds:
            if t >= threshold_wav:
                t += gap_len
            else:
                break
        return t

    def timeline_to_wav(self, timeline_pos: int) -> int | None:
        t = int(timeline_pos)
        removed = 0
        for g in self.gaps:
            s, e = g["start_sample"], g["end_sample"]
            if t < s:
                break
            if s <= t < e:
                return None
            removed += e - s
        return t - removed

    def map_segment(self, wav_start: int, wav_end: int) -> tuple[int, int]:
        ws = max(0, min(int(wav_start), self.wav_total_samples))
        we = max(ws, min(int(wav_end), self.wav_total_samples))
        ts = self.wav_to_timeline(ws)
        return ts, ts + (we - ws)

    def to_dict(self) -> dict:
        return {
            "wav_total_samples": self.wav_total_samples,
            "timeline_total_samples": self.timeline_total_samples,
            "declared_timeline_samples": self.declared_timeline_samples,
            "gaps": self.gaps, "gap_total_samples": self.gap_total,
            "legacy_manifest": self.legacy, "normalized_unit_starts": self.normalized,
        }


def _asr_model_files(root: Path) -> tuple[Path, Path]:
    d = root / "sherpa-onnx-paraformer-zh-small-2024-03-09"
    model = d / "model.int8.onnx"
    # 下载清单默认提供 int8 权重；仅当 int8 不存在而仓库式 fp32 权重存在时才回退 fp32
    if not model.exists() and (d / "model.onnx").exists():
        model = d / "model.onnx"
    return model, d / "tokens.txt"


def build_offline_config(models_root: Path | None = None, *, num_threads: int = 4,
                         speaker_enabled: bool = True, punc_enabled: bool = False,
                         speaker_threshold: float = 0.70) -> dict:
    """当前项目统一使用本地 sherpa-onnx 模型（离线 Paraformer + Silero VAD + ERes2Net 声纹）。

    不再依赖 FunASR / torch / conda 环境；punc 模型当前项目未提供，默认关闭，
    标点与错字润色在后续本地大模型校正阶段完成。
    """
    root = Path(models_root) if models_root else DEFAULT_MODELS_ROOT
    asr_model, tokens = _asr_model_files(root)
    return {
        "engine": "sherpa-onnx",
        "asr_model": str(asr_model),
        "tokens": str(tokens),
        "vad_model": str(root / "silero_vad.onnx"),
        "speaker_model": str(root / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"),
        "punc_enabled": False,
        "speaker_enabled": bool(speaker_enabled),
        "num_threads": int(num_threads), "max_chunk_ms": 12000, "pad_ms": 120,
        "vad_threshold": float(getattr(settings, "vad_threshold", 0.45)),
        "speaker_threshold": float(speaker_threshold), "mixed_threshold": 0.50,
        "speaker_split_enabled": True, "speaker_split_threshold": 0.58,
        "split_prefilter_threshold": 0.65, "split_window_ms": 1200,
        "split_min_side_ms": 1000, "split_min_margin": 0.05, "max_speakers": 8, "allow_network": False,
    }


def model_revision_for(config: dict) -> str:
    parts = []
    for key in ("asr_model", "tokens", "vad_model", "speaker_model"):
        try:
            p = Path(config.get(key) or "")
            st = p.stat()
            parts.append(f"{key}:{st.st_size}:{int(st.st_mtime)}")
        except Exception:
            parts.append(f"{key}:missing")
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"earwhisper-sherpa-onnx-offline-{digest}"


def config_digest(config: dict) -> str:
    basis = {k: v for k, v in config.items() if k != "model_revision"}
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_recording(audio_dir: Path) -> dict:
    """校验录音可转写；损坏分片/帧数不一致明确报错，旧 manifest 兼容重算。"""
    audio_dir = Path(audio_dir)
    manifest_path = audio_dir / "manifest.json"
    if not manifest_path.exists():
        raise OfflineError("no_recording", "该会话没有录音清单，可能录音已关闭或尚未开始", 409)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise OfflineError("audio_manifest_corrupt", f"录音清单无法解析：{exc}", 422)
    if not isinstance(manifest, dict):
        raise OfflineError("audio_manifest_corrupt", "录音清单格式错误", 422)
    status = str(manifest.get("status") or "")
    if status in ("disabled", "created"):
        raise OfflineError("recording_disabled", "该会话未录音（录音已关闭）", 409)
    if status == "failed":
        raise OfflineError("recording_failed", "录音过程失败，磁盘上没有可用完整录音", 422)
    wav_name = manifest.get("wav") or ""
    wav_path = audio_dir / wav_name if wav_name else None
    if wav_path is None or not wav_path.exists():
        cands = sorted(audio_dir.glob("*.wav"))
        wav_path = cands[0] if cands else None
    if wav_path is None or not wav_path.exists():
        raise OfflineError("audio_missing", "未找到可回听的 WAV 录音文件", 422)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            ch, width, sr, nframes = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
    except Exception as exc:
        raise OfflineError("audio_corrupt", f"WAV 文件损坏无法读取：{exc}", 422)
    if ch != 1 or width != 2 or sr != SAMPLE_RATE:
        raise OfflineError("audio_format_unsupported",
                           f"录音格式不支持：{sr}Hz/{ch}ch/{width * 8}bit（需要 16000Hz/单声道/16bit）", 422)
    if nframes <= 0:
        raise OfflineError("audio_empty", "录音为空（0 帧）", 422)
    tm = TimelineMap(manifest)
    units = manifest.get("units") or []
    if not units:
        raise OfflineError("audio_manifest_corrupt", "录音清单缺少分片记录", 422)
    unit_sum = sum(int(u.get("sample_count") or 0) for u in units)
    if unit_sum != nframes:
        raise OfflineError("audio_frames_mismatch",
                           f"录音分片总样本数({unit_sum})与 WAV 帧数({nframes})不一致", 422)
    declared_total = manifest.get("total_samples")
    if declared_total is not None and int(declared_total) != nframes:
        raise OfflineError("audio_frames_mismatch",
                           f"清单 total_samples({declared_total}) 与 WAV 帧数({nframes})不一致", 422)
    for u in units:
        rel = Path(str(u.get("path") or ""))
        if rel.is_absolute() or ".." in rel.parts:
            raise OfflineError("audio_manifest_corrupt", "录音清单包含非法分片路径", 422)
        part = audio_dir / rel
        if not part.exists():
            raise OfflineError("audio_unit_missing", f"录音分片缺失：{rel.name}", 422)
        expect = str(u.get("sha256") or "").lower()
        actual = sha256_file(part)
        # 录音器在 manifest 中记录 16 位 SHA256 摘要；同时兼容旧版完整 64 位摘要。
        if expect and actual != expect and not (len(expect) == 16 and actual.startswith(expect)):
            raise OfflineError("audio_corrupt", f"录音分片校验失败（SHA256 不匹配）：{rel.name}", 422)
    global_flags: list[str] = []
    warnings: list[str] = []
    if status == "interrupted":
        global_flags.append("recording_interrupted")
    if tm.legacy:
        global_flags.append("legacy_manifest_normalized")
        warnings.append("旧版 manifest 无 timeline_samples，已按分片样本数与缺口重建时间轴")
    elif tm.normalized:
        warnings.append("manifest 的 unit sample_start 漂移或 timeline_samples 与缺口不一致，已按实际样本重算")
    if tm.gaps:
        global_flags.append("timeline_gaps")
        warnings.append(f"时间轴存在 {len(tm.gaps)} 处缺口，共 {tm.gap_total} 样本（不进入 WAV，映射时跳过）")
    if manifest.get("write_errors"):
        global_flags.append("write_errors_recorded")
    if manifest.get("dropped_frames"):
        global_flags.append("dropped_frames_recorded")
    return {
        "wav_path": wav_path, "manifest": manifest, "manifest_status": status,
        "audio_digest": sha256_file(wav_path), "wav_samples": nframes,
        "wav_duration_ms": int(round(nframes * 1000.0 / SAMPLE_RATE)),
        "timeline_samples": tm.timeline_total_samples,
        "timeline_duration_ms": int(round(tm.timeline_total_samples * 1000.0 / SAMPLE_RATE)),
        "timeline_map": tm, "global_flags": global_flags, "warnings": warnings,
        "unmapped_tail_samples": (tm.declared_timeline_samples - tm.timeline_total_samples)
        if tm.declared_timeline_samples is not None and tm.declared_timeline_samples > tm.timeline_total_samples else 0,
        "audio_url": f"/api/defense/sessions/{manifest.get('session_id') or audio_dir.name}/audio",
    }
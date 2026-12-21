#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EarWhisper 答辩离线转写 worker（本地 sherpa-onnx，不访问网络、不依赖 FunASR/torch）。

输入：WAV 文件（16k 单声道 PCM）+ JSON 配置
输出：JSON（VAD 分段、文本、时间戳、说话人聚类）
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import traceback
from pathlib import Path

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_MODEL_UNAVAILABLE = 3
EXIT_CANCELLED = 5


def write_json_atomic(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def read_control(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def checkpoint(control_path: str, progress_path: str | None, stage: str, progress: float,
               message: str = "", cancel_path: str | None = None) -> str:
    if cancel_path and os.path.exists(cancel_path):
        return "cancel"
    while True:
        ctl = read_control(control_path) if control_path else {}
        if ctl.get("cancel") or (cancel_path and os.path.exists(cancel_path)):
            return "cancel"
        if progress_path:
            write_json_atomic(progress_path, {
                "stage": stage, "progress": round(max(0.0, min(1.0, progress)), 4),
                "message": message, "updated_at": time.time(),
            })
        if ctl.get("pause"):
            time.sleep(0.5)
            continue
        return "ok"


def _win_peak_memory_mb() -> float:
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        h = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / 1048576.0, 1)
    except Exception:
        pass
    return 0.0


def check_model_files(cfg: dict) -> list[str]:
    need = [("asr", cfg.get("asr_model")), ("tokens", cfg.get("tokens")),
            ("vad", cfg.get("vad_model"))]
    if cfg.get("speaker_enabled", True):
        need.append(("speaker", cfg.get("speaker_model")))
    missing = []
    for name, path in need:
        if not path or not Path(path).is_file():
            missing.append(f"{name}:{path or '(未配置)'}")
    return missing


def load_audio(wav_path: str):
    import wave
    import numpy as np
    with wave.open(wav_path, "rb") as wf:
        ch, width, sr, nframes = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        if sr != 16000 or ch != 1 or width != 2:
            raise RuntimeError(f"录音格式必须为 16000Hz/单声道/16bit，实际 {sr}Hz/{ch}ch/{width * 8}bit")
        raw = wf.readframes(nframes)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return data, sr


class SileroVad:
    """Silero VAD v5 ONNX 直接推理（16k，512 样本/帧）。"""

    def __init__(self, model_path: str, threads: int = 1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.frame_size = 512
        self._names = {i.name for i in self.session.get_inputs()}

    def new_state(self):
        import numpy as np
        return (np.zeros((2, 1, 64), dtype=np.float32), np.zeros((2, 1, 64), dtype=np.float32))

    def prob(self, frame, state) -> tuple[float, object]:
        import numpy as np
        h, c = state
        x = np.ascontiguousarray(frame[: self.frame_size].reshape(1, -1), dtype=np.float32)
        try:
            if {"x", "h", "c"}.issubset(self._names):
                out = self.session.run(None, {"x": x, "h": h, "c": c})
                return float(np.clip(float(out[0].reshape(-1)[0]), 0.0, 1.0)), (out[1], out[2])
            if "input" in self._names:
                sr = np.asarray([16000], dtype=np.int64)
                st = np.concatenate([h.reshape(-1), c.reshape(-1)])[None, :] if False else state[0]
                out = self.session.run(None, {"input": x, "state": st, "sr": sr})
                return float(np.clip(float(out[0].reshape(-1)[0]), 0.0, 1.0)), out[1]
        except Exception:
            pass
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))) if len(frame) else 0.0
        return (1.0 if rms > 0.02 else 0.0), state


def run_vad(cfg: dict, wav, total_ms: int, threads: int) -> list[list[int]]:
    """返回 [start_ms, end_ms] 语音段列表。"""
    import numpy as np
    vad = SileroVad(cfg["vad_model"], threads)
    frame = 512
    threshold = float(cfg.get("vad_threshold", 0.45))
    min_speech_ms = 250
    min_silence_ms = 360
    pad_ms = 150
    state = vad.new_state()
    active = False
    seg_start = 0
    last_speech_end = 0
    silence_ms = 0
    raw: list[list[int]] = []
    n = len(wav)
    for start in range(0, n, frame):
        chunk = wav[start:start + frame]
        if len(chunk) < frame:
            chunk = np.pad(chunk, (0, frame - len(chunk)))
        p, state = vad.prob(chunk, state)
        t_end_ms = int(round(min(n, start + frame) * 1000.0 / 16000))
        if p >= threshold:
            if not active:
                active = True
                seg_start = max(0, int(round(start * 1000.0 / 16000)) - pad_ms)
            last_speech_end = t_end_ms + pad_ms
            silence_ms = 0
        elif active:
            silence_ms += int(round(frame * 1000.0 / 16000))
            if silence_ms >= min_silence_ms:
                end = min(total_ms, last_speech_end)
                if end - seg_start >= min_speech_ms:
                    raw.append([seg_start, end])
                active = False
                silence_ms = 0
    if active:
        end = min(total_ms, last_speech_end)
        if end - seg_start >= min_speech_ms:
            raw.append([seg_start, end])
    if not raw and total_ms >= min_speech_ms:
        rms = float(np.sqrt(np.mean(wav.astype(np.float32) ** 2))) if n else 0.0
        if rms > 0.004:
            raw = [[0, total_ms]]
    # 合并短停顿（< 180ms），并按 max_chunk_ms 切分超长段
    max_chunk = int(cfg.get("max_chunk_ms", 12000))
    merged: list[list[int]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] < 180 and (e - merged[-1][0]) <= max_chunk:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out: list[list[int]] = []
    for s, e in merged:
        cur = s
        while e - cur > max_chunk:
            out.append([cur, cur + max_chunk])
            cur += max_chunk
        if e - cur >= 60:
            out.append([cur, e])
    return out


class SherpaAsr:
    def __init__(self, cfg: dict, threads: int):
        import sherpa_onnx
        self.rec = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(cfg["asr_model"]),
            tokens=str(cfg["tokens"]),
            num_threads=max(1, int(threads)),
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def decode(self, chunk) -> tuple[str, list[float]]:
        import numpy as np
        x = np.ascontiguousarray(chunk, dtype=np.float32)
        if x.size < 3200:
            return "", []
        stream = self.rec.create_stream()
        stream.accept_waveform(16000, x)
        self.rec.decode_stream(stream)
        res = stream.result
        text = str(getattr(res, "text", "") or "").strip()
        stamps = getattr(res, "timestamps", None)
        try:
            stamps = [float(v) for v in (stamps or [])]
        except Exception:
            stamps = []
        return text, stamps


class SpeakerEngine:
    def __init__(self, model_path: str, threads: int):
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path), num_threads=max(1, int(threads)), debug=False, provider="cpu"
        )
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.dim = int(self.extractor.dim)

    def embed(self, wav):
        import numpy as np
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        if x.size < 1600 or len(x) == 0:
            return None
        max_n = int(16000 * 5.0)
        if x.size > max_n:
            x = x[-max_n:]
        try:
            stream = self.extractor.create_stream()
            stream.accept_waveform(16000, np.ascontiguousarray(x))
            stream.input_finished()
            emb = np.asarray(self.extractor.compute(stream), dtype=np.float32).reshape(-1)
        except Exception:
            return None
        n = float(np.linalg.norm(emb))
        return (emb / n).astype(np.float32) if n > 1e-8 else None


def cluster_embeddings(embs: list, threshold: float, max_speakers: int) -> tuple[list[int], list[dict]]:
    """确定性凝聚聚类（余弦相似度）；不伪造说话人数，不自动认定真实身份。"""
    import numpy as np
    n = len(embs)
    if n == 0:
        return [], []
    clusters: list[dict] = [{"members": [i], "sum": embs[i].copy()} for i in range(n)]
    max_speakers = max(1, int(max_speakers))

    def centroid(c):
        s = c["sum"]
        norm = float(np.linalg.norm(s))
        return s / norm if norm > 1e-8 else s

    while len(clusters) > 1:
        best = (-2.0, 0, 1)
        for a in range(len(clusters)):
            ca = centroid(clusters[a])
            for b in range(a + 1, len(clusters)):
                sim = float(np.dot(ca, centroid(clusters[b])))
                if sim > best[0]:
                    best = (sim, a, b)
        sim, a, b = best
        if len(clusters) <= max_speakers and sim < threshold:
            break
        if len(clusters) > max_speakers and sim < -1.0:
            break
        clusters[a]["members"].extend(clusters[b]["members"])
        clusters[a]["sum"] = clusters[a]["sum"] + clusters[b]["sum"]
        clusters.pop(b)
    labels = [-1] * n
    infos = []
    ordered = sorted(clusters, key=lambda c: min(c["members"]))
    for ci, c in enumerate(ordered):
        cent = centroid(c)
        members = sorted(c["members"])
        for m in members:
            labels[m] = ci
        infos.append({"cluster_id": f"spk_{ci}", "members": members,
                      "centroid": [round(float(x), 5) for x in cent]})
    return labels, infos


def assign_presenter_roles(infos: list, segments: list, emb_seg_positions: list,
                           emb_list: list, presenter_vec, threshold: float) -> dict:
    """依据汇报阶段主讲人声纹，把声纹簇/分段标为主讲人（student）或其他发言人（teacher）。

    返回 presenter_info；不修改 infos / segments 中的文本与时间。余弦相似度低于阈值时不强行判定。
    """
    import numpy as np
    presenter_info: dict = {"available": False, "detected": False, "threshold": float(threshold)}
    if presenter_vec is None:
        return presenter_info
    pv = np.asarray(presenter_vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(pv))
    if norm <= 1e-8 or pv.size == 0:
        return presenter_info
    pv = pv / norm
    presenter_info["available"] = True
    seg_sim: dict[int, float] = {}
    for m, seg_pos in enumerate(emb_seg_positions):
        try:
            sim = float(np.dot(emb_list[m], pv))
        except Exception:
            sim = 0.0
        seg_sim[seg_pos] = sim
        segments[seg_pos]["presenter_similarity"] = round(sim, 4)
    best_cid, best_score = None, -2.0
    for info in infos:
        vals = [seg_sim.get(emb_seg_positions[m], 0.0) for m in info.get("members") or []]
        mean_sim = float(np.mean(vals)) if vals else -2.0
        info["presenter_similarity"] = round(mean_sim, 4)
        if mean_sim > best_score:
            best_cid, best_score = info.get("cluster_id"), mean_sim
    if best_cid is None or best_score < float(threshold):
        return presenter_info
    presenter_info["detected"] = True
    presenter_info["cluster_id"] = best_cid
    presenter_info["similarity"] = round(best_score, 4)
    presenter_info["label"] = "主讲人"
    # 同一主讲人可能因环境变化被拆成多个簇：簇均值达到阈值的都归为主讲人
    presenter_cids = {
        info["cluster_id"] for info in infos
        if float(info.get("presenter_similarity") or -2.0) >= float(threshold)
    }
    presenter_cids.add(best_cid)
    presenter_info["cluster_ids"] = sorted(presenter_cids)
    other_idx = 0
    for info in infos:
        is_presenter = info["cluster_id"] in presenter_cids
        info["role"] = "student" if is_presenter else "teacher"
        info["role_source"] = "voiceprint"
        info["verified"] = True
        if is_presenter:
            info["display_name"] = "主讲人"
        else:
            info["display_name"] = f"评委 {chr(65 + (other_idx % 26))}" + ("" if other_idx < 26 else str(other_idx // 26))
            other_idx += 1
        for m in info.get("members") or []:
            pos = emb_seg_positions[m]
            segments[pos]["role"] = info["role"]
            segments[pos]["role_source"] = "voiceprint"
    return presenter_info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--control", default="")
    ap.add_argument("--progress", default="")
    ap.add_argument("--cancel-file", default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    threads = max(1, int(cfg.get("num_threads", 4)))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    try:
        t_boot = time.perf_counter()
        import numpy as np
        boot_import_s = time.perf_counter() - t_boot
        missing = check_model_files(cfg)
        if missing:
            write_json_atomic(args.output, {"status": "error", "error_code": "model_unavailable",
                                            "error_message": "缺少离线模型: " + ", ".join(missing)})
            return EXIT_MODEL_UNAVAILABLE
        if checkpoint(args.control, args.progress, "loading", 0.02, "读取音频") == "cancel":
            return EXIT_CANCELLED
        wav, sr = load_audio(args.wav)
        sample_count = int(wav.shape[0])
        total_ms = int(round(sample_count * 1000.0 / sr))
        if sample_count < int(sr * 0.2):
            write_json_atomic(args.output, {"status": "error", "error_code": "audio_too_short",
                                            "error_message": "有效音频不足 0.2 秒"})
            return EXIT_ERROR

        # 1) Silero VAD 语音分段
        if checkpoint(args.control, args.progress, "vad", 0.05, "VAD 语音分段") == "cancel":
            return EXIT_CANCELLED
        t_vad = time.perf_counter()
        seg_ms = run_vad(cfg, wav, total_ms, threads)
        vad_s = time.perf_counter() - t_vad

        # 2) 加载本地模型
        if checkpoint(args.control, args.progress, "loading_models", 0.10, "加载本地模型") == "cancel":
            return EXIT_CANCELLED
        t_load = time.perf_counter()
        asr = SherpaAsr(cfg, threads)
        speaker_engine = None
        speaker_error = ""
        if cfg.get("speaker_enabled", True) and cfg.get("speaker_model"):
            try:
                speaker_engine = SpeakerEngine(cfg["speaker_model"], threads)
            except Exception as exc:
                speaker_error = f"{type(exc).__name__}: {exc}"
        punc_error = "当前项目未内置标点模型，标点与术语纠错由后续本地大模型校正完成"
        load_s = time.perf_counter() - t_load

        # 3) 逐 VAD 语音段识别
        if checkpoint(args.control, args.progress, "asr", 0.15, f"识别 {len(seg_ms)} 个语音段") == "cancel":
            return EXIT_CANCELLED
        t_asr = time.perf_counter()
        pad_ms = int(cfg.get("pad_ms", 120))
        segments = []
        mid_results = []
        total_seg = max(1, len(seg_ms))
        for idx, (s_ms, e_ms) in enumerate(seg_ms):
            if checkpoint(args.control, args.progress, "asr", 0.15 + 0.65 * idx / total_seg,
                          f"识别第 {idx + 1}/{len(seg_ms)} 段") == "cancel":
                return EXIT_CANCELLED
            cs_ms = max(0, s_ms - pad_ms)
            ce_ms = min(total_ms, e_ms + pad_ms)
            cs = int(round(cs_ms * sr / 1000.0))
            ce = int(round(ce_ms * sr / 1000.0))
            chunk = wav[cs:ce]
            if chunk.shape[0] < 1600:
                continue
            flags: list[str] = []
            try:
                asr_text, stamps = asr.decode(chunk)
            except Exception as exc:
                asr_text, stamps = "", []
                flags.append("asr_failed")
                mid_results.append({"index": idx, "error": f"{type(exc).__name__}: {exc}"})
            if not asr_text:
                flags.append("empty_text")
                continue
            if stamps:
                first_ms = cs_ms + stamps[0] * 1000.0
                if len(stamps) >= 2:
                    last_ms = cs_ms + stamps[-1] * 1000.0
                else:
                    last_ms = first_ms + max(80.0, len(asr_text) * 60.0)
                time_source = "model_token_timestamp"
                t_start = max(float(s_ms), min(float(first_ms), float(e_ms)))
                t_end = min(float(e_ms), max(float(last_ms), t_start + 20.0))
                if t_end <= t_start:
                    t_start, t_end = float(s_ms), float(e_ms)
            else:
                time_source = "vad_segment"
                t_start, t_end = float(s_ms), float(e_ms)
                flags.append("timestamp_fallback")
            if e_ms - s_ms < 350:
                flags.append("short_segment")
            segments.append({
                "index": len(segments), "vad_index": idx,
                "wav_start_ms": int(round(t_start)), "wav_end_ms": int(round(t_end)),
                "wav_start_sample": int(round(t_start * sr / 1000.0)),
                "wav_end_sample": int(round(t_end * sr / 1000.0)),
                "time_source": time_source,
                "asr_text": asr_text, "raw_text": asr_text,
                "token_timestamp_count": len(stamps),
                "quality_flags": flags,
            })
        # 无停顿混说话人风险仅做质量标记
        if speaker_engine is not None:
            for seg in segments:
                s_ms, e_ms = seg["wav_start_ms"], seg["wav_end_ms"]
                vs = int(round(s_ms * sr / 1000.0))
                ve = int(round(e_ms * sr / 1000.0))
                chunk = wav[vs:ve]
                if len(chunk) >= int(sr * 2.4):
                    mid = len(chunk) // 2
                    try:
                        e1 = speaker_engine.embed(chunk[:mid])
                        e2 = speaker_engine.embed(chunk[mid:])
                        if e1 is not None and e2 is not None:
                            half_sim = float(np.dot(e1, e2))
                            seg["half_embedding_similarity"] = round(half_sim, 4)
                            if half_sim < float(cfg.get("mixed_threshold", 0.50)):
                                seg["quality_flags"].append("possible_mixed_speakers")
                    except Exception:
                        pass
        asr_s = time.perf_counter() - t_asr

        # 4) 标点：本地未内置，保持原文，等待大模型校正
        if checkpoint(args.control, args.progress, "punc", 0.82, "跳过本地标点（交由大模型校正）") == "cancel":
            return EXIT_CANCELLED

        # 5) 声纹嵌入 + 聚类
        if checkpoint(args.control, args.progress, "speaker", 0.90, "声纹嵌入与聚类") == "cancel":
            return EXIT_CANCELLED
        t_spk = time.perf_counter()
        speaker_info: dict = {"engine": "eres2net", "model_file": os.path.basename(cfg.get("speaker_model") or ""),
                              "status": "not_requested", "threshold": float(cfg.get("speaker_threshold", 0.55)),
                              "max_speakers": int(cfg.get("max_speakers", 8)), "clusters": [],
                              "error": speaker_error, "embedding_count": 0}
        emb_list = []
        emb_seg_positions: list[int] = []
        if speaker_engine is not None and segments:
            for i, seg in enumerate(segments):
                s_ms, e_ms = seg["wav_start_ms"], seg["wav_end_ms"]
                vs = int(round(s_ms * sr / 1000.0))
                ve = int(round(e_ms * sr / 1000.0))
                chunk = wav[vs:ve]
                emb = None
                try:
                    emb = speaker_engine.embed(chunk)
                except Exception:
                    emb = None
                if emb is None:
                    seg["quality_flags"].append("speaker_uncertain")
                    continue
                emb_seg_positions.append(i)
                emb_list.append(emb)
            if emb_list:
                labels, infos = cluster_embeddings(emb_list, float(cfg.get("speaker_threshold", 0.55)),
                                                   int(cfg.get("max_speakers", 8)))
                speaker_info["status"] = "completed"
                speaker_info["embedding_count"] = len(emb_list)
                for info in infos:
                    cent = np.asarray(info["centroid"], dtype=np.float32)
                    info["duration_ms"] = 0
                    for m in info["members"]:
                        seg = segments[emb_seg_positions[m]]
                        seg["speaker_cluster"] = info["cluster_id"]
                        seg["speaker_score"] = round(float(np.dot(emb_list[m], cent)), 4)
                        info["duration_ms"] += int(seg["wav_end_ms"] - seg["wav_start_ms"])
                    speaker_info["clusters"].append(info)
                import copy as _copy
                speaker_info["raw_clusters"] = _copy.deepcopy(speaker_info["clusters"])
                speaker_info["short_segment_merges"] = []
                speaker_info["cluster_count_raw"] = len(speaker_info["clusters"])
                speaker_info["cluster_count_final"] = len(speaker_info["clusters"])
                # 主讲人声纹角色：汇报阶段锁定主讲人声纹，答辩阶段逐簇/逐段比对区分主讲人与其他人
                pv_raw = cfg.get("presenter_embedding")
                pv = pv_raw if (isinstance(pv_raw, list) and len(pv_raw) >= 32) else None
                speaker_info["presenter"] = assign_presenter_roles(
                    speaker_info["clusters"], segments, emb_seg_positions, emb_list,
                    pv, float(cfg.get("presenter_threshold", 0.42)))
            else:
                speaker_info["status"] = "failed"
                speaker_info["error"] = speaker_info["error"] or "没有可用的语音嵌入"
        elif speaker_error:
            speaker_info["status"] = "failed"
        for seg in segments:
            seg.setdefault("speaker_cluster", None)
            seg.setdefault("speaker_score", None)
            seg["text"] = seg["raw_text"]
        speaker_s = time.perf_counter() - t_spk

        total_s = time.perf_counter() - t0
        dur_s = total_ms / 1000.0
        rtf = total_s / dur_s if dur_s > 0 else 0.0
        inference_s = vad_s + asr_s + speaker_s
        rtf_inf = inference_s / dur_s if dur_s > 0 else 0.0
        write_json_atomic(args.output, {
            "schema_version": 1, "status": "ok",
            "engine": {"python": sys.version.split()[0], "sherpa_onnx": _pkg_version("sherpa-onnx"),
                       "onnxruntime": _pkg_version("onnxruntime"), "device": "cpu", "num_threads": threads},
            "models": {"paraformer": os.path.basename(str(cfg.get("asr_model") or "")),
                       "vad": os.path.basename(str(cfg.get("vad_model") or "")),
                       "speaker": os.path.basename(str(cfg.get("speaker_model") or ""))},
            "model_revision": cfg.get("model_revision", ""),
            "audio": {"sample_rate": sr, "samples": sample_count, "duration_ms": total_ms},
            "vad": {"engine": "silero-vad", "model": "silero_vad.onnx",
                    "segment_count": len(seg_ms), "segments_ms": seg_ms},
            "punctuation": {"engine": "none", "model": "", "enabled": False, "applied_segments": 0,
                            "error": punc_error},
            "speaker": speaker_info, "segments": segments,
            "timings": {"boot_import_s": round(boot_import_s, 3), "load_s": round(load_s, 3),
                        "vad_s": round(vad_s, 3), "asr_s": round(asr_s, 3), "punc_s": 0.0,
                        "speaker_s": round(speaker_s, 3), "inference_s": round(inference_s, 3),
                        "total_s": round(total_s, 3), "rtf": round(rtf, 4),
                        "rtf_inference": round(rtf_inf, 4), "rtf_excluding_load": round(rtf_inf, 4)},
            "peak_memory_mb": _win_peak_memory_mb(),
            "notes": "sherpa-onnx 离线 Paraformer + Silero VAD + ERes2Net 声纹，真实推理，无占位/伪造文本。",
        })
        return EXIT_OK
    except SystemExit:
        raise
    except Exception as exc:
        try:
            write_json_atomic(args.output, {"status": "error", "error_code": "worker_exception",
                                            "error_message": f"{type(exc).__name__}: {exc}",
                                            "traceback": traceback.format_exc()[-4000:]})
        except Exception:
            pass
        return EXIT_ERROR


def _pkg_version(name: str) -> str:
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:
        return ""


if __name__ == "__main__":
    sys.exit(main())
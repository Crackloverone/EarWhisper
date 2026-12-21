#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EarWhisper Round 5 离线转写子进程（在独立 conda 环境运行，不导入主应用/实时依赖）。

输入：WAV 文件（16k 单声道 PCM）+ JSON 配置（全部模型为本地目录/文件，disallow 任何隐式联网）
输出：JSON（分段时间戳、原文、标点文本、说话人聚类），由主进程做时间轴映射并事务写库。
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
    """在安全分片边界检查取消/让出；返回 'ok' | 'cancel'。"""
    if cancel_path and os.path.exists(cancel_path):
        return "cancel"
    while True:
        ctl = read_control(control_path)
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


def peak_memory_mb() -> float:
    try:
        import torch  # noqa: F401
        return 0.0  # 由下方进程 API 覆盖
    except Exception:
        pass
    return 0.0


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
    need = [("paraformer", cfg.get("paraformer_model"), "model.pt"),
            ("fsmn_vad", cfg.get("vad_model"), "model.pt"),
            ("ct_punc", cfg.get("punc_model"), "model.pt")]
    missing = []
    for name, path, fname in need:
        if not path or not os.path.exists(os.path.join(path, fname)):
            missing.append(f"{name}:{path or '(未配置)'}")
    cpm = cfg.get("campplus_model") or ""
    if cfg.get("speaker_enabled", True) and cpm and not os.path.exists(cpm):
        missing.append(f"cam++:{cpm}")
    return missing


def load_audio(wav_path: str):
    import soundfile as sf
    import numpy as np
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise RuntimeError(f"采样率必须为 16000Hz，实际 {sr}")
    mono = data[:, 0].astype(np.float32, copy=False)
    return mono, sr


_MODEL_REFS: list = []  # 保持模型引用到进程结束：避免 FunASR 模型在函数内销毁时产生 10s+ 析构停顿


def run_vad(cfg: dict, wav_path: str, total_ms: int, threads: int, auto_model_cls=None) -> list[list[int]]:
    AutoModel = auto_model_cls
    if AutoModel is None:
        from funasr import AutoModel
    _t0 = time.perf_counter()
    vad = AutoModel(model=cfg["vad_model"], disable_update=True, device="cpu",
                    ncpu=threads, log_level="ERROR", disable_pbar=True)
    _t1 = time.perf_counter()
    _MODEL_REFS.append(vad)
    res = vad.generate(input=wav_path, max_single_segment_time=int(cfg.get("max_chunk_ms", 15000)), cache={})
    if os.getenv("EARWHISPER_OFFLINE_DEBUG_TIMING"):
        print(f"[timing] vad_init={_t1 - _t0:.3f}s vad_generate={time.perf_counter() - _t1:.3f}s",
              file=sys.stderr, flush=True)
    raw = []
    if res and isinstance(res[0], dict):
        val = res[0].get("value") or []
        for pair in val:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                s = max(0, int(pair[0]))
                e = min(total_ms, int(pair[1]))
                if e - s >= 60:
                    raw.append([s, e])
    # 仅合并间隔极短的 VAD 片段（<120ms，通常为同句停顿），不做跨说话人臆断
    merged: list[list[int]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] < 120 and (e - merged[-1][0]) <= int(cfg.get("max_chunk_ms", 15000)):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    if os.getenv("EARWHISPER_OFFLINE_DEBUG_TIMING"):
        print(f"[timing] vad_post={time.perf_counter() - _t1:.3f}s merged={len(merged)}", file=sys.stderr, flush=True)
    return merged


class SpeakerEngine:
    def __init__(self, model_path: str, threads: int):
        import torch
        from funasr.models.campplus.model import CAMPPlus
        torch.set_num_threads(max(1, threads))
        sd = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        self.model = CAMPPlus(feat_dim=80, embedding_size=192, output_level="segment")
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if unexpected:
            # 允许少量非推理缓冲差异，但权重主体必须匹配
            bad = [k for k in unexpected if "num_batches_tracked" not in k]
            if bad:
                raise RuntimeError(f"CAM++ 权重不匹配: {bad[:3]}")
        self.model.eval()
        self.torch = torch

    def embed(self, wav):
        import numpy as np
        from torchaudio.compliance import kaldi
        if wav is None or len(wav) < 1600:
            return None
        t = self.torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        feat = kaldi.fbank(t.unsqueeze(0), num_mel_bins=80)
        feat = feat - feat.mean(dim=0, keepdim=True)
        with self.torch.no_grad():
            emb = self.model(feat.unsqueeze(0)).squeeze(0).cpu().numpy()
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


def _normalize_vec(vec):
    import numpy as np
    v = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def apply_conservative_short_segment_merges(segments: list[dict], emb_list: list, emb_seg_positions: list[int],
                                            clusters: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    """Round 7.1 任务B：短片段声纹聚类的保守归并/建议策略。

    原则：
    - 不以固定说话人数为目标，不为了减少簇数而合并；
    - 只评估“单成员短簇”（有效语音 <= short_segment_max_ms）；
    - 证据必须同时满足：与稳定大簇质心余弦相似度足够高、明显高于其他候选簇、
      相邻发言均指向同一候选簇、短片段来自无停顿换人变点切分且与邻居共享 split parent；
    - 证据不足不自动改簇，只记录 suggested_only 供人工确认；无证据保持 kept。
    返回 (events, final_clusters)。final_clusters 为策略应用后的簇列表；events 保留原始簇归属和阈值。
    """
    import copy
    import numpy as np

    short_max = int(cfg.get("short_segment_max_ms", 2500))
    stable_min_ms = int(cfg.get("short_merge_stable_cluster_min_ms", 8000))
    min_auto_cos = float(cfg.get("short_merge_auto_cosine", 0.55))
    min_auto_cos_no_split = float(cfg.get("short_merge_auto_cosine_no_split", 0.72))
    min_gap = float(cfg.get("short_merge_min_gap", 0.15))
    min_suggest_cos = float(cfg.get("short_merge_suggest_cosine", 0.45))
    max_competitor = float(cfg.get("short_merge_max_competitor_cosine", 0.45))

    events: list[dict] = []
    if not segments or not clusters or not emb_list:
        return events, copy.deepcopy(clusters)

    seg_by_idx = {int(s.get("index", i)): s for i, s in enumerate(segments)}
    ordered_segments = sorted(segments, key=lambda s: (int(s.get("wav_start_ms") or 0), int(s.get("index", 0))))
    pos_of = {}
    for p, s in enumerate(ordered_segments):
        pos_of[int(s.get("index", p))] = p
    emb_by_seg = {emb_seg_positions[m]: m for m in range(len(emb_seg_positions))}
    cluster_map = {str(c["cluster_id"]): {
        "cluster_id": str(c["cluster_id"]),
        "members": list(c.get("members") or []),
        "centroid": _normalize_vec(c.get("centroid") or [0.0] * len(emb_list[0])),
        "duration_ms": int(c.get("duration_ms") or 0),
    } for c in clusters}

    # 稳定簇：>=2 段、总时长 >= stable_min_ms
    stable_ids = [cid for cid, c in cluster_map.items()
                  if len(c["members"]) >= 2 and c["duration_ms"] >= stable_min_ms]

    for cid, c in sorted(cluster_map.items(), key=lambda kv: kv[0]):
        if len(c["members"]) != 1:
            continue
        emb_idx = int(c["members"][0])
        seg_idx = int(emb_seg_positions[emb_idx]) if emb_idx < len(emb_seg_positions) else None
        if seg_idx is None or seg_idx not in seg_by_idx:
            continue
        seg = seg_by_idx[seg_idx]
        dur = int(seg.get("wav_end_ms") or 0) - int(seg.get("wav_start_ms") or 0)
        flags = list(seg.get("quality_flags") or [])
        if dur > short_max or dur <= 0:
            continue
        if "possible_mixed_speakers" in flags or "speaker_uncertain" in flags:
            events.append({"cluster_id": cid, "segment_index": seg.get("index"), "duration_ms": dur,
                           "action": "kept", "reason": "mixed_or_uncertain_segment"})
            continue
        candidates = [sid for sid in stable_ids if sid != cid]
        if not candidates:
            events.append({"cluster_id": cid, "segment_index": seg.get("index"), "duration_ms": dur,
                           "action": "kept", "reason": "no_stable_candidate_cluster"})
            continue
        sims = {sid: round(float(np.dot(emb_list[emb_idx], cluster_map[sid]["centroid"])), 4) for sid in candidates}
        ranked = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
        top_id, top_sim = ranked[0]
        second_id, second_sim = ranked[1] if len(ranked) > 1 else (None, -1.0)
        gap = round(top_sim - second_sim, 4) if second_id is not None else None
        competitor_max = round(max([v for k, v in sims.items() if k != top_id] or [-1.0]), 4)

        p = pos_of.get(int(seg.get("index", seg_idx)))
        prev_seg = ordered_segments[p - 1] if p is not None and p > 0 else None
        next_seg = ordered_segments[p + 1] if p is not None and p + 1 < len(ordered_segments) else None
        neighbor_clusters = []
        if prev_seg and prev_seg.get("speaker_cluster"):
            neighbor_clusters.append(str(prev_seg["speaker_cluster"]))
        if next_seg and next_seg.get("speaker_cluster"):
            neighbor_clusters.append(str(next_seg["speaker_cluster"]))
        neighbors_match = bool(neighbor_clusters) and all(x == top_id for x in neighbor_clusters)
        own_parent = seg.get("split_parent_vad_index")
        neighbor_same_parent = False
        if own_parent is not None:
            for nb in (prev_seg, next_seg):
                if nb is not None and nb.get("split_parent_vad_index") == own_parent:
                    neighbor_same_parent = True
                    break
        split_related = bool({"speaker_change_split", "change_point_estimated"} & set(flags)) and neighbor_same_parent

        base_event = {
            "cluster_id": cid, "raw_cluster_id": cid, "segment_index": seg.get("index"),
            "duration_ms": dur, "candidate_cluster_id": top_id,
            "cosine_to_candidate": top_sim, "second_best_cluster_id": second_id,
            "second_best_cosine": second_sim, "candidate_gap": gap,
            "competitor_max_cosine": competitor_max,
            "neighbor_clusters": neighbor_clusters, "neighbors_match_candidate": neighbors_match,
            "split_related": split_related,
            "thresholds": {
                "short_segment_max_ms": short_max, "stable_cluster_min_ms": stable_min_ms,
                "min_auto_cosine": min_auto_cos, "min_auto_cosine_no_split": min_auto_cos_no_split,
                "min_gap": min_gap, "min_suggest_cosine": min_suggest_cos,
                "max_competitor_cosine": max_competitor,
            },
            "scores": sims,
        }
        auto_ok = (
            neighbors_match and top_sim >= min_auto_cos
            and (gap is None or gap >= min_gap)
            and competitor_max < max_competitor
            and (split_related or top_sim >= min_auto_cos_no_split)
        )
        if auto_ok:
            seg["raw_speaker_cluster"] = cid
            seg["speaker_cluster"] = top_id
            seg["speaker_score"] = round(top_sim, 4)
            seg["quality_flags"] = list(dict.fromkeys(flags + ["short_segment_auto_merged"]))
            ev = dict(base_event, action="auto_merged", target_cluster_id=top_id,
                      reason=("change_point_split_short_segment" if split_related else "high_similarity_short_segment"))
            seg.setdefault("short_segment_merge", ev)
            events.append(ev)
            # 把该成员并入目标簇，更新成员/时长/质心（供后续 speaker_score 与统计使用）
            target = cluster_map[top_id]
            target["members"] = sorted(set(target["members"] + [emb_idx]))
            target["duration_ms"] += dur
            vecs = [emb_list[m] for m in target["members"] if 0 <= m < len(emb_list)]
            target["centroid"] = _normalize_vec(np.sum(vecs, axis=0))
        else:
            suggest_ok = (
                neighbors_match and top_sim >= min_suggest_cos
                and competitor_max < max_competitor + 0.05
                and (gap is None or gap >= 0.10)
            )
            action = "suggested_only" if suggest_ok else "kept"
            reason = "conservative_suggestion_requires_human_confirmation" if suggest_ok else "insufficient_evidence"
            events.append(dict(base_event, action=action, reason=reason))

    merged_ids = {e["cluster_id"] for e in events if e.get("action") == "auto_merged"}
    final_clusters = []
    for cid in sorted(cluster_map):
        if cid in merged_ids:
            continue
        c = cluster_map[cid]
        if not c["members"]:
            continue
        final_clusters.append({
            "cluster_id": cid,
            "members": sorted(c["members"]),
            "centroid": [round(float(x), 5) for x in c["centroid"]],
            "duration_ms": int(c["duration_ms"]),
        })
    return events, final_clusters


def _rms_valley_ms(wav, sr, center_ms: float, lo_ms: float, hi_ms: float, np,
                   search_ms: float = 480.0, win_ms: float = 24.0, hop_ms: float = 8.0) -> float:
    """在估计变点附近寻找短时能量谷底（无停顿交接时两段 TTS 边界仍有极短能量凹陷），返回 WAV ms。"""
    a = max(lo_ms, center_ms - search_ms)
    b = min(hi_ms, center_ms + search_ms)
    best_rms = None
    best_t = center_ms
    t = a
    while t <= b:
        s0 = max(0, int(round((t - win_ms / 2.0) * sr / 1000.0)))
        s1 = min(int(len(wav)), int(round((t + win_ms / 2.0) * sr / 1000.0)))
        if s1 > s0:
            rms = float(np.sqrt(np.mean(np.square(wav[s0:s1].astype(np.float32)))))
            if best_rms is None or rms < best_rms:
                best_rms, best_t = rms, t
        t += hop_ms
    return float(best_t)


def _asr_subchunk(asr, wav, sr, a_ms: float, b_ms: float) -> tuple[str, list]:
    s0 = max(0, int(round(a_ms * sr / 1000.0)))
    s1 = min(int(len(wav)), int(round(b_ms * sr / 1000.0)))
    if s1 - s0 < int(sr * 0.2):
        return "", []
    res = asr.generate(input=wav[s0:s1], fs=sr, pred_timestamp=True)
    item = res[0] if res else {}
    return str(item.get("text") or "").strip(), list(item.get("timestamp") or [])


def split_mixed_speaker_segments(segments: list, wav, sr: int, asr, speaker_engine, cfg: dict, np):
    """对疑似“无停顿换人”的 VAD 段做变点检测并拆段（单段最多拆 1 次）。

    - 先用整段前/后两半的 CAM++ 嵌入做便宜预筛（同一说话人长段两半高度相似，不进入搜索）。
    - 对通过预筛的长段，按固定时长切成若干连续块并逐块提取一次 CAM++ 嵌入；
      对每个块边界比较“左侧全部块质心”与“右侧全部块质心”的余弦相似度，取最低者为变点候选。
      这样每个长段只需约 N 次嵌入（9.3s 段 N=8），避免逐 token 滑窗造成的高耗时。
    - 仅当最低相似度 < split_threshold（默认 0.58）且与候选中位相似度间隔 >= min_margin 时才拆分；
      再用 token 时间戳边界候选附近的短时能量谷底细化到 WAV ms 位置。
    - 拆分后对左右音频分别重跑 Paraformer（带原有两侧 pad），两侧都识别出非空文本才提交拆分；
      否则保留原段并标 mixed_split_failed，由后续 possible_mixed_speakers 标记提示人工确认。
    - 不根据说话人数先验强行定人数，也不编造文本；单个 VAD 段最多拆一次，更多人次交接留待后续轮次。
    """
    if float(cfg.get("speaker_split_enabled", 1)) == 0 or not segments:
        return segments, []
    split_thr = float(cfg.get("speaker_split_threshold", 0.58))
    prefilter_thr = float(cfg.get("split_prefilter_threshold", 0.65))
    block_ms = float(cfg.get("split_window_ms", 1200))
    min_side_ms = float(cfg.get("split_min_side_ms", 1000))
    events: list[dict] = []
    out: list[dict] = []
    attempted = 0
    skipped_prefilter = 0
    for seg in segments:
        seg_start = float(seg["wav_start_ms"])
        seg_end = float(seg["wav_end_ms"])
        dur = seg_end - seg_start
        cands = []
        half_sim = None
        block_count = 0
        if dur >= 3500 and speaker_engine is not None:
            # 预筛：整段前后两半嵌入。同一说话人长段实测约 0.82–0.90；无停顿混合段约 0.50。
            x = wav[int(seg_start * sr / 1000): int(seg_end * sr / 1000)]
            mid = len(x) // 2
            if mid >= int(sr * 0.5):
                eh1 = speaker_engine.embed(x[:mid])
                eh2 = speaker_engine.embed(x[mid:])
                if eh1 is not None and eh2 is not None:
                    half_sim = round(float(np.dot(eh1, eh2)), 4)
            if half_sim is not None and half_sim < prefilter_thr:
                attempted += 1
                block_count = max(2, int(round(dur / block_ms)))
                block_len = dur / block_count
                blk_embs = []
                for k in range(block_count):
                    b0 = seg_start + k * block_len
                    b1 = seg_start + (k + 1) * block_len
                    e = speaker_engine.embed(wav[int(b0 * sr / 1000): int(b1 * sr / 1000)])
                    blk_embs.append(e)
                if all(e is not None for e in blk_embs):
                    prefix = np.zeros_like(blk_embs[0])
                    total = np.zeros_like(blk_embs[0])
                    for e in blk_embs:
                        total = total + e
                    for k in range(block_count - 1):
                        prefix = prefix + blk_embs[k]
                        cut = seg_start + (k + 1) * block_len
                        if cut - seg_start < min_side_ms or seg_end - cut < min_side_ms:
                            continue
                        suffix = total - prefix
                        nl = float(np.linalg.norm(prefix)); nr = float(np.linalg.norm(suffix))
                        if nl < 1e-8 or nr < 1e-8:
                            continue
                        cands.append((round(float(np.dot(prefix / nl, suffix / nr)), 4), round(cut, 1)))
            elif half_sim is not None:
                skipped_prefilter += 1
        if len(cands) >= 2:
            sims = sorted(c[0] for c in cands)
            median_sim = sims[len(sims) // 2]
            best_sim, best_cut = min(cands, key=lambda c: c[0])
            if best_sim < split_thr and (median_sim - best_sim) >= float(cfg.get("split_min_margin", 0.05)):
                cut2 = float(round(_rms_valley_ms(wav, sr, best_cut, seg_start + min_side_ms, seg_end - min_side_ms, np)))
                cs_ms = float(seg.get("_cs_ms", max(0.0, seg_start - 120)))
                ce_ms = float(seg.get("_ce_ms", seg_end + 120))
                left_text, left_ts = _asr_subchunk(asr, wav, sr, cs_ms, cut2)
                right_text, right_ts = _asr_subchunk(asr, wav, sr, cut2, ce_ms)
                event = {"vad_index": seg.get("vad_index"), "wav_start_ms": seg_start, "wav_end_ms": seg_end,
                         "estimated_cut_ms": round(best_cut, 1), "refined_cut_ms": round(cut2, 1),
                         "min_similarity": best_sim, "median_similarity": round(median_sim, 4),
                         "half_similarity_prefilter": half_sim, "block_count": block_count,
                         "boundary_similarities": cands,
                         "accepted": bool(left_text and right_text)}
                if left_text and right_text:
                    left = dict(seg)
                    left.update({
                        "wav_start_ms": int(round(seg_start)), "wav_end_ms": int(round(cut2)),
                        "wav_start_sample": int(round(seg_start * sr / 1000.0)),
                        "wav_end_sample": int(round(cut2 * sr / 1000.0)),
                        "asr_text": left_text, "raw_text": left_text,
                        "token_timestamp_count": len(left_ts), "time_source": "model_token_timestamp",
                        "quality_flags": list(seg.get("quality_flags") or []) + ["speaker_change_split", "change_point_estimated"],
                        "split_parent_vad_index": seg.get("vad_index"), "split_similarity": best_sim,
                        "split_boundary_source": "sliding_campplus+energy_valley",
                    })
                    right = dict(seg)
                    right.update({
                        "wav_start_ms": int(round(cut2)), "wav_end_ms": int(round(seg_end)),
                        "wav_start_sample": int(round(cut2 * sr / 1000.0)),
                        "wav_end_sample": int(round(seg_end * sr / 1000.0)),
                        "asr_text": right_text, "raw_text": right_text,
                        "token_timestamp_count": len(right_ts), "time_source": "model_token_timestamp",
                        "quality_flags": list(seg.get("quality_flags") or []) + ["speaker_change_split", "change_point_estimated"],
                        "split_parent_vad_index": seg.get("vad_index"), "split_similarity": best_sim,
                        "split_boundary_source": "sliding_campplus+energy_valley",
                    })
                    out.extend([left, right])
                    events.append(event)
                    continue
                else:
                    seg.setdefault("quality_flags", []).append("mixed_split_failed")
                events.append(event)
        out.append(seg)
    for i, s in enumerate(out):
        s["index"] = i
    if skipped_prefilter:
        events.append({"skipped_by_half_prefilter": skipped_prefilter,
                       "prefilter_threshold": prefilter_thr, "candidates_searched_segments": attempted})
    return out, events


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
        import torch
        torch.set_num_threads(threads)
        from funasr import AutoModel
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

        # 1) VAD（真实 FSMN-VAD，本地权重）
        if checkpoint(args.control, args.progress, "vad", 0.05, "VAD 语音分段") == "cancel":
            return EXIT_CANCELLED
        t_vad = time.perf_counter()
        seg_ms = run_vad(cfg, args.wav, total_ms, threads, AutoModel)
        vad_s = time.perf_counter() - t_vad

        # 2) 加载 ASR / 标点 / 声纹模型
        if checkpoint(args.control, args.progress, "loading_models", 0.10, "加载本地模型") == "cancel":
            return EXIT_CANCELLED
        t_load = time.perf_counter()
        asr = AutoModel(model=cfg["paraformer_model"], disable_update=True, device="cpu",
                        ncpu=threads, log_level="ERROR", disable_pbar=True)
        punc = None
        punc_error = ""
        if cfg.get("punc_enabled", True) and cfg.get("punc_model"):
            try:
                punc = AutoModel(model=cfg["punc_model"], disable_update=True, device="cpu",
                                 ncpu=threads, log_level="ERROR", disable_pbar=True)
            except Exception as exc:
                punc_error = f"{type(exc).__name__}: {exc}"
        speaker_engine = None
        speaker_error = ""
        cpm = cfg.get("campplus_model") or ""
        if cfg.get("speaker_enabled", True) and cpm:
            try:
                speaker_engine = SpeakerEngine(cpm, threads)
            except Exception as exc:
                speaker_error = f"{type(exc).__name__}: {exc}"
        load_s = time.perf_counter() - t_load

        # 3) 逐 VAD 语音段 ASR（带 token 时间戳），安全分片边界可取消/让出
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
                res = asr.generate(input=chunk, fs=sr, pred_timestamp=True)
                item = res[0] if res else {}
                asr_text = str(item.get("text") or "").strip()
                ts_pairs = item.get("timestamp") or []
            except Exception as exc:
                asr_text = ""
                ts_pairs = []
                flags.append("asr_failed")
                mid_results.append({"index": idx, "error": f"{type(exc).__name__}: {exc}"})
            if not asr_text:
                flags.append("empty_text")
                continue
            # 时间戳：Paraformer token 时间戳（相对裁剪后片段）→ 绝对 WAV ms
            first_ms = last_ms = None
            abs_pairs = []
            for pair in ts_pairs:
                try:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        a, b = float(pair[0]), float(pair[1])
                    elif isinstance(pair, dict):
                        a, b = float(pair.get("start", 0)), float(pair.get("end", 0))
                    else:
                        continue
                except Exception:
                    continue
                a += cs_ms
                b += cs_ms
                abs_pairs.append((a, b))
                first_ms = a if first_ms is None else min(first_ms, a)
                last_ms = b if last_ms is None else max(last_ms, b)
            if first_ms is None or last_ms is None or last_ms <= first_ms:
                time_source = "vad_segment"
                t_start, t_end = float(s_ms), float(e_ms)
                flags.append("timestamp_fallback")
            else:
                time_source = "model_token_timestamp"
                if first_ms < s_ms - 300 or last_ms > e_ms + 300:
                    flags.append("timestamp_outside_vad")
                t_start = max(float(s_ms), min(float(first_ms), float(e_ms)))
                t_end = min(float(e_ms), max(float(last_ms), t_start + 20.0))
                if t_end <= t_start:
                    t_start, t_end = float(s_ms), float(e_ms)
            if e_ms - s_ms < 350:
                flags.append("short_segment")
            segments.append({
                "index": len(segments),
                "vad_index": idx,
                "wav_start_ms": int(round(t_start)),
                "wav_end_ms": int(round(t_end)),
                "wav_start_sample": int(round(t_start * sr / 1000.0)),
                "wav_end_sample": int(round(t_end * sr / 1000.0)),
                "time_source": time_source,
                "asr_text": asr_text,
                "raw_text": asr_text,  # 标点阶段后更新；保留 asr_text 原始识别
                "token_timestamp_count": len(ts_pairs),
                "quality_flags": flags,
                "_cs_ms": cs_ms, "_ce_ms": ce_ms, "_ts_pairs_abs": abs_pairs,
            })
        # 3b) 无停顿换人：对疑似混有两位说话人的长 VAD 段做滑窗嵌入变点检测 + 能量谷底细化 + 两侧重识别
        split_events: list[dict] = []
        if speaker_engine is not None and segments:
            try:
                segments, split_events = split_mixed_speaker_segments(segments, wav, sr, asr, speaker_engine, cfg, np)
            except Exception as exc:
                split_events = [{"error": f"{type(exc).__name__}: {exc}"}]
        asr_s = time.perf_counter() - t_asr

        # 4) 标点恢复（CT-Transformer，本地权重）；逐段标点，保持时间戳不漂移
        if checkpoint(args.control, args.progress, "punc", 0.82, "标点恢复") == "cancel":
            return EXIT_CANCELLED
        t_punc = time.perf_counter()
        punc_applied = 0
        if punc is not None:
            for i, seg in enumerate(segments):
                if checkpoint(args.control, args.progress, "punc", 0.82 + 0.06 * i / max(1, len(segments)), "标点恢复") == "cancel":
                    return EXIT_CANCELLED
                try:
                    pr = punc.generate(input=seg["asr_text"])
                    ptxt = str((pr[0] or {}).get("text") or "").strip() if pr else ""
                    if ptxt:
                        seg["raw_text"] = ptxt
                        punc_applied += 1
                    else:
                        seg["quality_flags"].append("punc_empty")
                except Exception:
                    seg["quality_flags"].append("punc_failed")
        elif cfg.get("punc_enabled", True):
            for seg in segments:
                seg["quality_flags"].append("punc_unavailable")
        punc_s = time.perf_counter() - t_punc

        # 5) 说话人嵌入（CAM++ 真实权重）+ 聚类；不自动认定真实身份
        if checkpoint(args.control, args.progress, "speaker", 0.90, "声纹嵌入与聚类") == "cancel":
            return EXIT_CANCELLED
        t_spk = time.perf_counter()
        speaker_info: dict = {"engine": "cam++", "model_file": os.path.basename(cpm), "status": "not_requested",
                              "threshold": float(cfg.get("speaker_threshold", 0.70)),
                              "max_speakers": int(cfg.get("max_speakers", 8)), "clusters": [],
                              "change_point_splits": split_events,
                              "split_threshold": float(cfg.get("speaker_split_threshold", 0.58)),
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
                seg["_emb_idx"] = None
                if emb is None:
                    seg["quality_flags"].append("speaker_uncertain")
                    continue
                # 混说话人可疑：长片段前后两半嵌入一致性低（仅作质量标记，不是确定性分离）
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
                emb_seg_positions.append(i)
                emb_list.append(emb)
            if emb_list:
                labels, infos = cluster_embeddings(emb_list, float(cfg.get("speaker_threshold", 0.70)),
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
                if speaker_info["clusters"]:
                    import copy as _copy
                    raw_clusters = _copy.deepcopy(speaker_info["clusters"])
                    events, final_clusters = apply_conservative_short_segment_merges(
                        segments, emb_list, emb_seg_positions, raw_clusters, cfg)
                    speaker_info["raw_clusters"] = raw_clusters
                    speaker_info["short_segment_merges"] = events
                    speaker_info["clusters"] = final_clusters
                    speaker_info["cluster_count_raw"] = len(raw_clusters)
                    speaker_info["cluster_count_final"] = len(final_clusters)
                if not speaker_info["clusters"]:
                    speaker_info["status"] = "failed"
            else:
                speaker_info["status"] = "failed"
                speaker_info["error"] = speaker_info["error"] or "没有可用的语音嵌入"
        elif speaker_error:
            speaker_info["status"] = "failed"
        for seg in segments:
            seg.pop("_emb_idx", None)
            seg.pop("_cs_ms", None)
            seg.pop("_ce_ms", None)
            seg.pop("_ts_pairs_abs", None)
            seg.setdefault("speaker_cluster", None)
            seg.setdefault("speaker_score", None)
        speaker_s = time.perf_counter() - t_spk

        for seg in segments:
            seg["text"] = seg["raw_text"]
        total_s = time.perf_counter() - t0
        dur_s = total_ms / 1000.0
        rtf = total_s / dur_s if dur_s > 0 else 0.0
        inference_s = vad_s + asr_s + punc_s + speaker_s
        rtf_inf = inference_s / dur_s if dur_s > 0 else 0.0
        write_json_atomic(args.output, {
            "schema_version": 1,
            "status": "ok",
            "engine": {
                "python": sys.version.split()[0],
                "funasr": _pkg_version("funasr"),
                "torch": _pkg_version("torch"),
                "device": "cpu",
                "num_threads": threads,
            },
            "models": {
                "paraformer": os.path.basename(os.path.normpath(cfg["paraformer_model"])),
                "vad": os.path.basename(os.path.normpath(cfg["vad_model"])),
                "punc": os.path.basename(os.path.normpath(cfg.get("punc_model") or "")),
                "campplus": os.path.basename(cpm) if cpm else "",
            },
            "model_revision": cfg.get("model_revision", ""),
            "audio": {"sample_rate": sr, "samples": sample_count, "duration_ms": total_ms},
            "vad": {"engine": "fsmn-vad", "model": "speech_fsmn_vad_zh-cn-16k-common-pytorch",
                    "segment_count": len(seg_ms), "segments_ms": seg_ms},
            "punctuation": {"engine": "ct-transformer", "model": "punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
                            "enabled": bool(cfg.get("punc_enabled", True)), "applied_segments": punc_applied,
                            "error": punc_error},
            "speaker": speaker_info,
            "segments": segments,
            "timings": {"boot_import_s": round(boot_import_s, 3),
                        "load_s": round(load_s, 3), "vad_s": round(vad_s, 3), "asr_s": round(asr_s, 3),
                        "punc_s": round(punc_s, 3), "speaker_s": round(speaker_s, 3),
                        "inference_s": round(inference_s, 3),
                        "total_s": round(total_s, 3), "rtf": round(rtf, 4),
                        "rtf_inference": round(rtf_inf, 4), "rtf_excluding_load": round(rtf_inf, 4)},
            "peak_memory_mb": _win_peak_memory_mb(),
            "notes": "时间戳由 Paraformer token 时间戳回溯到 WAV 坐标；真实推理，无占位/伪造文本。",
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
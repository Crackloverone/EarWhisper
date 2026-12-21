#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EarWhisper Round 5 真实离线离线链路纵向评测（离线、可复现）。

输入目录（默认 earwhisper-round5/r5a_eval）：
  ground_truth.json          60–90s 双说话人合成样本的参考稿本/精确时间轴
  api_v1_transcript.json     真实 worker（v1）转写结果
  api_v1_job_final.json      v1 任务耗时（含 wall_s）
  api_v2_transcript.json     强制重跑（v2）结果，用于一致性核对
  api_v2_job_final.json
输出：
  round5_metrics.json
"""
from __future__ import annotations
import argparse, difflib, json, re
from collections import Counter
from pathlib import Path

PUNCT_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")

def norm(s: str) -> str:
    return PUNCT_RE.sub("", s or "").lower()

def edit_ops(ref: str, hyp: str) -> tuple[int, list[dict]]:
    """字符级 Levenshtein 编辑距离及差异片段（与 CER 定义一致）。"""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    # 回溯得到 edits
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                ops.append({"type": "sub", "ref": ref[i - 1], "hyp": hyp[j - 1], "pos": i - 1})
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append({"type": "del", "ref": ref[i - 1], "hyp": "", "pos": i - 1}); i -= 1
        else:
            ops.append({"type": "ins", "ref": "", "hyp": hyp[j - 1], "pos": i}); j -= 1
    ops.reverse()
    return dp[n][m], ops

def match_segments(gt_turns, segments):
    """每个系统分段匹配与其重叠最多的参考话轮（一对一优先，贪心）。"""
    pairs = []
    for seg in segments:
        for t in gt_turns:
            ov = max(0, min(seg["end_ms"], t["end_ms"]) - max(seg["start_ms"], t["start_ms"]))
            if ov > 0:
                pairs.append((ov, seg["seg_index"], t["index"]))
    pairs.sort(reverse=True)
    used_s, used_t, matched = set(), set(), {}
    for ov, si, ti in pairs:
        if si in used_s or ti in used_t:
            continue
        used_s.add(si); used_t.add(ti); matched[si] = ti
    return matched

def frame_labels(turns, segments, cluster_map, step_ms=10, total_ms=None):
    """10ms 帧网格上的参考/系统说话人标签（仅语音帧）。"""
    total_ms = total_ms or max(t["end_ms"] for t in turns)
    n = int(total_ms // step_ms) + 1
    ref = [None] * n
    for t in turns:
        for k in range(t["start_ms"] // step_ms, min(n, t["end_ms"] // step_ms)):
            ref[k] = t["speaker"]
    hyp = [None] * n
    for s in segments:
        lab = cluster_map.get(s["speaker_cluster"])
        for k in range(max(0, s["start_ms"] // step_ms), min(n, s["end_ms"] // step_ms)):
            hyp[k] = lab
    return ref, hyp, step_ms

def diarization_metrics(ref, hyp, step_ms=10, collar_ms=250):
    total_ref = sum(1 for x in ref if x)
    miss = sum(1 for r, h in zip(ref, hyp) if r and not h)
    fa = sum(1 for r, h in zip(ref, hyp) if not r and h)
    wrong = sum(1 for r, h in zip(ref, hyp) if r and h and r != h)
    overlap = sum(1 for r, h in zip(ref, hyp) if r and h)
    n = len(ref)
    c = max(0, collar_ms // step_ms)
    # collar：参考话轮边界 ±collar 帧不计入 DER
    keep = [True] * n
    for k in range(n):
        pass
    # 用边界列表掩码
    bounds = set()
    return {
        "step_ms": step_ms, "total_ref_speech_s": round(total_ref * step_ms / 1000, 3),
        "system_speech_s": round(sum(1 for x in hyp if x) * step_ms / 1000, 3),
        "overlap_speech_s": round(overlap * step_ms / 1000, 3),
        "miss_s": round(miss * step_ms / 1000, 3), "false_alarm_s": round(fa * step_ms / 1000, 3),
        "speaker_error_s": round(wrong * step_ms / 1000, 3),
        "der": round((miss + fa + wrong) / total_ref, 4) if total_ref else None,
        "miss_rate": round(miss / total_ref, 4) if total_ref else None,
        "false_alarm_rate": round(fa / total_ref, 4) if total_ref else None,
        "speaker_error_rate_overall": round(wrong / total_ref, 4) if total_ref else None,
        "speaker_confusion_on_overlap": round(wrong / overlap, 4) if overlap else None,
    }

def diarization_metrics_collar(ref, hyp, turns, step_ms=10, collar_ms=250):
    total_ref = sum(1 for x in ref if x)
    c = max(0, collar_ms // step_ms)
    miss = fa = wrong = overlap = 0
    max_k = len(ref)
    for k in range(max_k):
        t = k * step_ms
        if any(abs(t - b) <= collar_ms for turn in turns for b in (turn["start_ms"], turn["end_ms"])):
            continue
        r, h = ref[k], hyp[k]
        if r and not h: miss += 1
        elif not r and h: fa += 1
        elif r and h:
            overlap += 1
            if r != h: wrong += 1
    denom = total_ref - sum(1 for k in range(max_k) if ref[k] and any(abs(k * step_ms - b) <= collar_ms for turn in turns for b in (turn["start_ms"], turn["end_ms"])))
    return {"collar_ms": collar_ms, "der_collar": round((miss + fa + wrong) / denom, 4) if denom else None,
            "miss_s": round(miss * step_ms / 1000, 3), "false_alarm_s": round(fa * step_ms / 1000, 3),
            "speaker_error_s": round(wrong * step_ms / 1000, 3), "ref_scored_s": round(denom * step_ms / 1000, 3),
            "speaker_confusion_on_overlap": round(wrong / overlap, 4) if overlap else None}

def evaluate(eval_dir: Path) -> dict:
    gt = json.loads((eval_dir / "ground_truth.json").read_text(encoding="utf-8"))
    turns = gt["turns"]
    tr1 = json.loads((eval_dir / "api_v1_transcript.json").read_text(encoding="utf-8"))
    tr2 = json.loads((eval_dir / "api_v2_transcript.json").read_text(encoding="utf-8"))
    jf1 = json.loads((eval_dir / "api_v1_job_final.json").read_text(encoding="utf-8"))
    jf2 = json.loads((eval_dir / "api_v2_job_final.json").read_text(encoding="utf-8"))
    rr1, rr2 = tr1["run"], tr2["run"]
    segs1, segs2 = rr1["segments"], rr2["segments"]
    matched = match_segments(turns, segs1)

    # ---- 1. ASR CER ----
    per_turn = []
    total_ref = total_ed = exact = 0
    for t in turns:
        si = next((k for k, ti in matched.items() if ti == t["index"]), None)
        hyp = segs1[si]["raw_text"] if si is not None else ""
        r, h = norm(t["text"]), norm(hyp)
        ed, ops = edit_ops(r, h)
        total_ref += len(r); total_ed += ed; exact += int(r == h)
        per_turn.append({"turn": t["index"], "seg_index": si, "gt_speaker": t["speaker"], "ref": t["text"], "hyp": hyp,
                         "ref_chars": len(r), "edits": ed, "cer": round(ed / len(r), 4) if r else None,
                         "exact": r == h, "ops": ops})
    asr = {"normalization": "去除标点与空白后按字符计算 Levenshtein 编辑距离；CER=编辑数/参考字符数",
           "ref_chars": total_ref, "edit_chars": total_ed, "cer_overall": round(total_ed / total_ref, 4),
           "exact_turns": exact, "turn_count": len(turns), "per_turn_cer": round(sum(x["cer"] for x in per_turn) / len(per_turn), 4),
           "turns": per_turn}

    # ---- 2. 分段边界 ----
    matched_turns = []
    for si, ti in sorted(matched.items()):
        s, t = segs1[si], turns[ti]
        matched_turns.append({"seg_index": si, "turn": ti, "start_ms": s["start_ms"], "end_ms": s["end_ms"],
                              "gt_start_ms": t["start_ms"], "gt_end_ms": t["end_ms"],
                              "start_err_ms": s["start_ms"] - t["start_ms"], "end_err_ms": s["end_ms"] - t["end_ms"],
                              "overlap_ms": max(0, min(s["end_ms"], t["end_ms"]) - max(s["start_ms"], t["start_ms"])),
                              "gt_dur_ms": t["end_ms"] - t["start_ms"]})
    abs_start = [abs(x["start_err_ms"]) for x in matched_turns]
    abs_end = [abs(x["end_err_ms"]) for x in matched_turns]
    starts_out = sum(1 for x in matched_turns if x["start_ms"] < x["gt_start_ms"] - 250 or x["start_ms"] > x["gt_start_ms"] + 1000)
    ends_out = sum(1 for x in matched_turns if x["end_err_ms"] > 250 or x["end_err_ms"] < -1000)
    seg_metrics = {
        "gt_turn_count": len(turns), "system_segment_count": len(segs1), "matched_pairs": len(matched),
        "unmatched_segments": [s["seg_index"] for s in segs1 if s["seg_index"] not in matched],
        "unmatched_turns": [t["index"] for t in turns if t["index"] not in set(matched.values())],
        "over_segmentation": max(0, len(segs1) - len(turns)), "under_segmentation": max(0, len(turns) - len(segs1)),
        "start_err_ms_abs_mean": round(sum(abs_start) / len(abs_start), 1), "start_err_ms_abs_median": round(sorted(abs_start)[len(abs_start)//2], 1),
        "start_err_ms_abs_max": max(abs_start), "end_err_ms_abs_mean": round(sum(abs_end) / len(abs_end), 1),
        "end_err_ms_abs_median": round(sorted(abs_end)[len(abs_end)//2], 1), "end_err_ms_abs_max": max(abs_end),
        "boundary_within_250ms_ctrl": sum(1 for x in matched_turns if abs(x["start_err_ms"]) <= 250) + sum(1 for x in matched_turns if abs(x["end_err_ms"]) <= 250),
        "boundary_total": 2 * len(matched_turns), "note": "参考区间为整段 TTS 话轮（含句首句尾静音），VAD 会裁掉静音故边界误差多为负/正偏置；不以 250ms 作为硬通过线，另报告重叠与 DER。",
        "pairs": matched_turns,
    }

    # ---- 3. 说话人聚类与 DER ----
    # 多数投票映射：clusters -> GT speakers
    cmap, seen_clusters = {}, []
    for s in segs1:
        cmap.setdefault(s["speaker_cluster"], Counter())[turns[matched[s["seg_index"]]]["speaker"]] += 1
        if s["speaker_cluster"] not in seen_clusters: seen_clusters.append(s["speaker_cluster"])
    cluster_map = {c: cmap[c].most_common(1)[0][0] for c in seen_clusters}
    correct_segs = sum(1 for s in segs1 if cluster_map.get(s["speaker_cluster"]) == turns[matched[s["seg_index"]]]["speaker"])
    # 聚类纯度：每个 GT speaker 中占多数的聚类人数占比
    by_gt = {}
    for si, ti in matched.items():
        by_gt.setdefault(turns[ti]["speaker"], Counter())[segs1[si]["speaker_cluster"]] += 1
    purity = sum(c.most_common(1)[0][1] for c in by_gt.values()) / len(matched)
    ref_f, hyp_f, step = frame_labels(turns, segs1, cluster_map, total_ms=gt["turns"][-1]["end_ms"] + 1000)
    der_all = diarization_metrics(ref_f, hyp_f, step)
    der_collar = diarization_metrics_collar(ref_f, hyp_f, turns, step, collar_ms=250)
    speaker_metrics = {
        "raw_cluster_count": len(seen_clusters), "gt_speaker_count": len(gt["speakers"]),
        "cluster_to_gt_majority_map": cluster_map,
        "cluster_purity": round(purity, 4), "segment_speaker_accuracy": round(correct_segs / len(matched), 4),
        "segment_speaker_correct": correct_segs, "segment_total": len(matched),
        "cluster_members": {c: [s["seg_index"] for s in segs1 if s["speaker_cluster"] == c] for c in seen_clusters},
        "gt_turns_by_speaker": {sp: [t["index"] for t in turns if t["speaker"] == sp] for sp in gt["speakers"]},
        "der_raw_10ms_no_overlap_handling": der_all,
        "der_collar_250ms": der_collar,
        "note": "仅 1 个系统簇时 cluster_map 映射为多数说话人，DER 的 speaker_error 反映跨说话人错误；无重叠语音参考，未做重叠语音检测。",
    }

    # ---- 4. 回听/点击定位一致性 ----
    click_issues = []
    within_turn = 0
    for si, ti in matched.items():
        s, t = segs1[si], turns[ti]
        if not (0 <= s["wav_start_ms"] < s["wav_end_ms"] <= gt["duration_s"] * 1000 + 0.5):
            click_issues.append({"seg_index": si, "issue": "wav_range_out_of_bounds", "range": [s["wav_start_ms"], s["wav_end_ms"]]})
        if s["wav_start_ms"] != s["start_ms"] or s["wav_end_ms"] != s["end_ms"]:
            click_issues.append({"seg_index": si, "issue": "wav_range_ne_timeline_range"})
        if int(s["wav_start_sample"]) != int(round(s["wav_start_ms"] * 16)) or int(s["wav_end_sample"]) != int(round(s["wav_end_ms"] * 16)):
            click_issues.append({"seg_index": si, "issue": "sample_ms_mismatch"})
        if t["start_ms"] - 50 <= s["wav_start_ms"] and s["wav_end_ms"] <= t["end_ms"] + 50:
            within_turn += 1
        if not (t["start_ms"] - 200 <= s["start_ms"] and s["end_ms"] <= t["end_ms"] + 200):
            click_issues.append({"seg_index": si, "issue": "range_exceeds_matched_turn", "seg": [s["start_ms"], s["end_ms"]], "turn": [t["start_ms"], t["end_ms"]]})
    click_metrics = {"segments_checked": len(segs1), "issues": click_issues,
                     "wav_range_within_matched_turn": within_turn, "wav_range_total": len(matched),
                     "cross_run_mapping_identical": all(
                         (s1["seg_index"], s1["wav_start_ms"], s1["wav_end_ms"]) == (s2["seg_index"], s2["wav_start_ms"], s2["wav_end_ms"])
                         for s1, s2 in zip(segs1, segs2)) and len(segs1) == len(segs2),
                     "all_ranges_monotonic_non_overlapping": all(segs1[i]["end_ms"] <= segs1[i+1]["start_ms"] for i in range(len(segs1)-1))}

    # ---- 5. 性能与资源 ----
    def perf(tr, jf):
        meta = tr["run"]["run"]
        sm = meta["summary"]
        tm = sm.get("timings", {})
        dur = sm["audio"]["wav_duration_ms"] / 1000.0
        wall = jf.get("wall_s")
        job = jf.get("job", {})
        return {"run_id": meta["run_id"], "version_no": meta["version_no"], "job_id": meta["job_id"],
                "status": job.get("status"), "audio_duration_s": round(dur, 3), "wall_s_incl_poll": wall,
                "wall_rtf": round(wall / dur, 4) if wall else None,
                "worker_pid": meta["summary"].get("worker", {}).get("pid"),
                "engine": sm.get("engine"), "models": sm.get("models"), "fake_adapter": meta.get("fake_adapter"),
                "timings": tm, "peak_memory_mb": sm.get("peak_memory_mb"),
                "rtf_inference": tm.get("rtf_inference"), "rtf_total_worker": tm.get("rtf"),
                "vad_segment_count": sm.get("vad", {}).get("segment_count") if isinstance(sm.get("vad"), dict) else sm.get("vad_segment_count"),
                "quality": sm.get("quality"), "speaker_status": meta.get("speaker_status")}
    perf1, perf2 = perf(tr1, jf1), perf(tr2, jf2)
    perf_metrics = {"v1": perf1, "v2": perf2,
        "pass_rtf_inference_both_lt_0_5": all(x["rtf_inference"] is not None and x["rtf_inference"] < 0.5 for x in (perf1, perf2)),
        "cold_start_note": "每个离线任务在独立子进程中冷启动：boot_import≈20–27s + load≈5–7s；短音频（6.6s）纯推理 RTF=0.3175 但总 RTF 受冷启动影响显著，本样本 73.9s 摊薄后 wall RTF≈0.66–0.71。"}

    # ---- 6. 重跑一致性 ----
    text_same = len(segs1) == len(segs2) and all(a["raw_text"] == b["raw_text"] for a, b in zip(segs1, segs2))
    part_same = len(segs1) == len(segs2) and all(
        (a["speaker_cluster"] == b["speaker_cluster"]) for a, b in zip(segs1, segs2))
    repro = {"rerun_text_identical": text_same, "rerun_cluster_partition_identical": part_same,
             "v1_segment_count": len(segs1), "v2_segment_count": len(segs2),
             "v1_threshold": rr1["run"]["summary"].get("speaker", {}).get("threshold"),
             "v2_threshold": rr2["run"]["summary"].get("speaker", {}).get("threshold")}

    return {"sample": {"duration_s": gt["duration_s"], "synthetic": True, "description": gt.get("description"),
                       "speakers": gt["speakers"], "turns": len(turns)},
            "run_ids": {"v1": rr1["run"]["run_id"], "v2": rr2["run"]["run_id"]},
            "asr": asr, "segmentation": seg_metrics, "speaker_diarization": speaker_metrics,
            "click_mapping": click_metrics, "performance": perf_metrics, "reproducibility": repro}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(Path(__file__).resolve().parents[3] / "earwhisper-round5" / "r5a_eval"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ed = Path(args.eval_dir)
    res = evaluate(ed)
    out = Path(args.out) if args.out else ed / "round5_metrics.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cer_overall": res["asr"]["cer_overall"], "exact_turns": f"{res['asr']['exact_turns']}/{res['asr']['turn_count']}",
                      "speaker_purity": res["speaker_diarization"]["cluster_purity"],
                      "segment_speaker_accuracy": res["speaker_diarization"]["segment_speaker_accuracy"],
                      "der_raw": res["speaker_diarization"]["der_raw_10ms_no_overlap_handling"]["der"],
                      "der_collar": res["speaker_diarization"]["der_collar_250ms"]["der_collar"],
                      "click_issues": len(res["click_mapping"]["issues"]),
                      "rtf_v1": res["performance"]["v1"]["rtf_inference"], "rtf_v2": res["performance"]["v2"]["rtf_inference"],
                      "peak_mb_v1": res["performance"]["v1"]["peak_memory_mb"],
                      "rerun_text_identical": res["reproducibility"]["rerun_text_identical"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
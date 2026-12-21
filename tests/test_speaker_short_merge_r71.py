# -*- coding: utf-8 -*-
"""Round 7.1 任务B：短片段声纹保守归并/建议策略单元测试（合成嵌入，不是真人音频）。"""
from __future__ import annotations

import numpy as np

from backend.offline_worker import apply_conservative_short_segment_merges


CFG = {"short_merge_stable_cluster_min_ms": 3000}


def _norm(v):
    a = np.asarray(v, dtype=np.float32)
    return (a / np.linalg.norm(a)).astype(np.float32)


def _seg(i, cid, duration_ms=1500, flags=None, parent=None):
    st = i * 2000
    return {"index": i, "wav_start_ms": st, "wav_end_ms": st + duration_ms,
            "speaker_cluster": cid, "quality_flags": list(flags or []),
            "split_parent_vad_index": parent}


def _cluster(cid, members, embs, durations):
    vecs = [embs[m] for m in members]
    return {"cluster_id": cid, "members": list(members),
            "centroid": _norm(np.sum(vecs, axis=0)).tolist(),
            "duration_ms": int(sum(durations[m] for m in members))}


def test_short_change_point_fragment_recovers_two_clusters_conservatively():
    a = _norm([1, 0, 0, 0])
    b = _norm([0, 1, 0, 0])
    # 与真实 s003 声纹相似度同量级：与 spk_0 约 0.57、与 spk_2 约 0.064
    short = _norm([0.57, 0.0641, 0.82, 0.0])
    embs = [a, a, short, a, a, b, b]
    segs = [
        _seg(0, "spk_0", 4000), _seg(1, "spk_0", 4000),
        _seg(2, "spk_1", 1592, ["short_segment", "speaker_change_split", "change_point_estimated"], parent=3),
        _seg(3, "spk_0", 4000, ["speaker_change_split", "change_point_estimated"], parent=3),
        _seg(4, "spk_0", 4000), _seg(5, "spk_2", 4000), _seg(6, "spk_2", 4000),
    ]
    positions = list(range(7))
    durs = [s["wav_end_ms"] - s["wav_start_ms"] for s in segs]
    clusters = [_cluster("spk_0", [0, 1, 3, 4], embs, durs),
                _cluster("spk_1", [2], embs, durs),
                _cluster("spk_2", [5, 6], embs, durs)]
    events, final = apply_conservative_short_segment_merges(segs, embs, positions, clusters, CFG)
    auto = [e for e in events if e["action"] == "auto_merged"]
    assert len(auto) == 1 and auto[0]["cluster_id"] == "spk_1" and auto[0]["target_cluster_id"] == "spk_0"
    assert auto[0]["cosine_to_candidate"] >= 0.55 and auto[0]["candidate_gap"] > 0.4
    assert auto[0]["split_related"] is True and auto[0]["neighbors_match_candidate"] is True
    assert [c["cluster_id"] for c in final] == ["spk_0", "spk_2"]
    assert segs[2]["speaker_cluster"] == "spk_0" and segs[2]["raw_speaker_cluster"] == "spk_1"
    assert "short_segment_auto_merged" in segs[2]["quality_flags"]


def test_different_speaker_short_interjection_is_not_merged():
    a = _norm([1, 0, 0, 0])
    b = _norm([0, 1, 0, 0])
    other = _norm([0, 0, 0, 1])
    embs = [a, a, a, other, a, b, b]
    segs = [_seg(0, "spk_0"), _seg(1, "spk_0"), _seg(2, "spk_0"), _seg(3, "spk_1", 1200),
            _seg(4, "spk_0"), _seg(5, "spk_2"), _seg(6, "spk_2")]
    durs = [s["wav_end_ms"] - s["wav_start_ms"] for s in segs]
    clusters = [_cluster("spk_0", [0, 1, 2, 4], embs, durs), _cluster("spk_1", [3], embs, durs),
                _cluster("spk_2", [5, 6], embs, durs)]
    events, final = apply_conservative_short_segment_merges(segs, embs, list(range(7)), clusters, CFG)
    assert not [e for e in events if e["action"] == "auto_merged"]
    ev = next(e for e in events if e["cluster_id"] == "spk_1")
    assert ev["action"] == "kept" and ev["reason"] == "insufficient_evidence"
    assert segs[3]["speaker_cluster"] == "spk_1" and len(final) == 3


def test_mixed_neighbor_speakers_blocks_auto_merge():
    a = _norm([1, 0, 0, 0])
    b = _norm([0, 1, 0, 0])
    short = _norm([0.90, 0.05, 0.43, 0.0])  # 与 spk_0 高相似，但邻居一边是 spk_2
    embs = [a, a, short, b, b, a, a]
    segs = [_seg(0, "spk_0"), _seg(1, "spk_0"), _seg(2, "spk_1", 1400), _seg(3, "spk_2"),
            _seg(4, "spk_2"), _seg(5, "spk_0"), _seg(6, "spk_0")]
    durs = [s["wav_end_ms"] - s["wav_start_ms"] for s in segs]
    clusters = [_cluster("spk_0", [0, 1, 5, 6], embs, durs), _cluster("spk_1", [2], embs, durs),
                _cluster("spk_2", [3, 4], embs, durs)]
    events, final = apply_conservative_short_segment_merges(segs, embs, list(range(7)), clusters, CFG)
    ev = next(e for e in events if e["cluster_id"] == "spk_1")
    assert ev["neighbors_match_candidate"] is False and ev["action"] != "auto_merged"
    assert segs[2]["speaker_cluster"] == "spk_1"


def test_close_competing_candidates_insufficient_gap_not_merged():
    a = _norm([1, 0, 0, 0])
    b = _norm([0, 1, 0, 0])
    # 与 A 余弦 0.58、与 B 余弦 0.52，候选差距仅 0.06
    short = _norm([0.58, 0.52, 0.30, 0.0])
    embs = [a, a, short, a, a, b, b]
    segs = [_seg(0, "spk_0"), _seg(1, "spk_0"),
            _seg(2, "spk_1", 1500, ["short_segment", "speaker_change_split", "change_point_estimated"], parent=3),
            _seg(3, "spk_0", 4000, ["speaker_change_split", "change_point_estimated"], parent=3),
            _seg(4, "spk_0"), _seg(5, "spk_2"), _seg(6, "spk_2")]
    durs = [s["wav_end_ms"] - s["wav_start_ms"] for s in segs]
    clusters = [_cluster("spk_0", [0, 1, 3, 4], embs, durs), _cluster("spk_1", [2], embs, durs),
                _cluster("spk_2", [5, 6], embs, durs)]
    events, final = apply_conservative_short_segment_merges(segs, embs, list(range(7)), clusters, CFG)
    ev = next(e for e in events if e["cluster_id"] == "spk_1")
    assert ev["action"] != "auto_merged" and (ev["candidate_gap"] or 0) < 0.15
    assert ev["competitor_max_cosine"] >= 0.45
    assert segs[2]["speaker_cluster"] == "spk_1" and len(final) == 3


def test_high_similarity_short_same_speaker_without_split_flag_and_low_similarity_suggestion():
    a = _norm([1, 0, 0, 0])
    b = _norm([0, 1, 0, 0])
    high = _norm([0.80, 0.05, 0.55, 0.0])   # 无分裂标记但余弦>=0.72，邻居一致 -> 保守自动归并
    mid = _norm([0.60, 0.05, 0.79, 0.0])    # 0.45<=余弦<0.72 且无分裂标记 -> 只给人工建议
    embs = [a, a, high, a, b, b, a, mid, a]
    segs = [_seg(0, "spk_0"), _seg(1, "spk_0"), _seg(2, "spk_1", 1300), _seg(3, "spk_0"),
            _seg(4, "spk_2"), _seg(5, "spk_2"), _seg(6, "spk_0"), _seg(7, "spk_3", 1300), _seg(8, "spk_0")]
    durs = [s["wav_end_ms"] - s["wav_start_ms"] for s in segs]
    clusters = [_cluster("spk_0", [0, 1, 3, 6, 8], embs, durs), _cluster("spk_1", [2], embs, durs),
                _cluster("spk_2", [4, 5], embs, durs), _cluster("spk_3", [7], embs, durs)]
    events, final = apply_conservative_short_segment_merges(segs, embs, list(range(9)), clusters, CFG)
    e1 = next(e for e in events if e["cluster_id"] == "spk_1")
    e3 = next(e for e in events if e["cluster_id"] == "spk_3")
    assert e1["action"] == "auto_merged" and e1["split_related"] is False
    assert e3["action"] == "suggested_only" and e3["reason"] == "conservative_suggestion_requires_human_confirmation"
    assert segs[7]["speaker_cluster"] == "spk_3"
    assert [c["cluster_id"] for c in final] == ["spk_0", "spk_2", "spk_3"]


def test_three_speaker_does_not_force_two_clusters_and_multi_member_short_cluster_untouched():
    a = _norm([1, 0, 0, 0])
    b = _norm([0, 1, 0, 0])
    c = _norm([0, 0, 1, 0])
    short = _norm([0.10, 0.88, 0.22, 0.0])  # 短片段属于 spk_2
    embs = [a, a, c, c, b, b, short, b, b]  # 前两段 spk_3 是两个短成员，位于 spk_0 与 spk_2 之间
    segs = [_seg(0, "spk_0", 4000), _seg(1, "spk_0", 4000),
            _seg(2, "spk_3", 1000), _seg(3, "spk_3", 1000),
            _seg(4, "spk_2", 4000), _seg(5, "spk_2", 4000),
            _seg(6, "spk_1", 1400, ["short_segment", "speaker_change_split", "change_point_estimated"], parent=7),
            _seg(7, "spk_2", 4000, ["speaker_change_split", "change_point_estimated"], parent=7),
            _seg(8, "spk_2", 4000)]
    durs = [s["wav_end_ms"] - s["wav_start_ms"] for s in segs]
    clusters = [_cluster("spk_0", [0, 1], embs, durs), _cluster("spk_1", [6], embs, durs),
                _cluster("spk_2", [4, 5, 7, 8], embs, durs), _cluster("spk_3", [2, 3], embs, durs)]
    events, final = apply_conservative_short_segment_merges(segs, embs, list(range(9)), clusters, CFG)
    e1 = next(e for e in events if e["cluster_id"] == "spk_1")
    assert e1["action"] == "auto_merged" and e1["target_cluster_id"] == "spk_2"
    # spk_3 是两个短成员组成的簇，不在“单成员短簇”策略内，不动；三次人 (spk0/spk2/spk3) 保留 3 簇
    assert [c["cluster_id"] for c in final] == ["spk_0", "spk_2", "spk_3"]
    assert not [e for e in events if e["cluster_id"] == "spk_3"]
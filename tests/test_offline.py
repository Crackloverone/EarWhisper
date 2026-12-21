# -*- coding: utf-8 -*-
"""Round 5 离线转写：时间轴映射、校验、任务生命周期、幂等/取消/重试、人工修订、导出与迁移测试。

全部使用显式测试替身适配器（fake=True），不加载真实模型，不访问网络，不触碰真实数据目录。
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
import wave
from pathlib import Path

import pytest

from backend.defense import DefenseSessionManager
from backend.offline import OfflineError, OfflineManager, TimelineMap, validate_recording


def make_wav(path: Path, seconds: float = 12.0, sr: int = 16000) -> bytes:
    n = int(seconds * sr)
    pcm = b"\x00\x00" * n
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return pcm


def make_session(data_dir: Path, sid: str = "ds_test", *, seconds: float = 12.0,
                 session_status: str = "completed", recording_status: str = "completed",
                 manifest_status: str | None = None, gaps: list | None = None,
                 gap_samples: int = 0, legacy: bool = False, unit_drift: int = 0,
                 corrupt_unit: bool = False, omit_manifest: bool = False,
                 wav_frames_delta: int = 0, timeline_declared: int | None = None):
    mgr = DefenseSessionManager(data_dir)
    mgr.create_session(sid, "测试答辩", recording_enabled=(recording_status != "disabled"))
    mgr.update_session(sid, session_status=session_status, recording_status=recording_status)
    if omit_manifest:
        return mgr
    adir = data_dir / "defense" / sid
    adir.mkdir(parents=True, exist_ok=True)
    n = int(seconds * 16000)
    base_pcm = b"\x00\x00" * n
    with wave.open(str(adir / "recording.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(base_pcm + b"\x00\x00" * wav_frames_delta)
    # 两个分片，只覆盖基础样本（wav_frames_delta 用于构造清单/分片与 WAV 帧数不一致）
    half = n // 2
    parts = [base_pcm[: half * 2], base_pcm[half * 2:]]
    units = []
    for i, part in enumerate(parts):
        name = f"{i:06d}.pcm"
        data = part
        if corrupt_unit and i == 1:
            data = bytes([data[0] ^ 0xFF]) + data[1:] if data else b"\x01\x02"
        (adir / name).write_bytes(data)
        units.append({"seq": i, "path": name, "sample_start": sum(len(p) // 2 for p in parts[:i]) + (unit_drift if i else 0),
                      "sample_count": len(part) // 2, "sha256": hashlib.sha256(part).hexdigest()})
    manifest = {
        "session_id": sid, "status": manifest_status or ("completed" if recording_status == "completed" else recording_status),
        "sample_rate": 16000, "channels": 1, "sampwidth": 2,
        "received_samples": n, "missing_samples": gap_samples if legacy else 0,
        "total_samples": n, "duration_ms": int(n / 16), "wav": "recording.wav",
        "started_at": time.time() - 60, "ended_at": time.time(), "error": "",
        "gaps": gaps or [], "markers": [], "duplicates": 0, "write_errors": 0,
        "dropped_frames": 0, "dropped_samples": 0, "units": units,
    }
    if timeline_declared is not None:
        manifest["timeline_samples"] = timeline_declared
    elif not legacy:
        manifest["timeline_samples"] = n + gap_samples
    if legacy:
        manifest.pop("timeline_samples", None)
        manifest.pop("missing_samples", None)
    (adir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return mgr


def wait_job(om: OfflineManager, job_id: str, timeout: float = 15.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = om.get_job(job_id)
        if j and j["status"] in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} timeout, last={om.get_job(job_id)}")


@pytest.fixture
def env(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    mgr = make_session(data_dir)
    om = OfflineManager(mgr, fake=True, auto_start=False)
    yield data_dir, mgr, om
    om.stop(timeout=2.0)


def test_timeline_map_with_gaps_never_crosses_gap():
    tm2 = TimelineMap({"timeline_samples": 180, "gaps": [{"start_sample": 100, "end_sample": 120}],
                       "units": [{"seq": 0, "sample_count": 160, "sample_start": 0}]})
    # wav 160 + gap 20 = 180
    assert tm2.wav_total_samples == 160 and tm2.timeline_total_samples == 180
    assert tm2.wav_to_timeline(0) == 0
    assert tm2.wav_to_timeline(99) == 99
    assert tm2.wav_to_timeline(100) == 120
    assert tm2.wav_to_timeline(159) == 179
    assert tm2.timeline_to_wav(120) == 100
    assert tm2.timeline_to_wav(119) is None  # 缺口内部没有 WAV 样本
    s, e = tm2.map_segment(90, 130)
    assert (s, e) == (90, 130) and e - s == 40  # WAV 内连续片段长度不变（映射区间可覆盖缺口空缺）
    s2, e2 = tm2.map_segment(100, 160)
    assert (s2, e2) == (120, 180)


def test_validation_rejects_bad_states_and_normalizes_legacy(tmp_path):
    d1 = tmp_path / "a"; d1.mkdir()
    mgr = make_session(d1, session_status="active")
    with pytest.raises(OfflineError) as ei:
        OfflineManager(mgr, fake=True).start_transcribe("ds_test")
    assert ei.value.code == "session_active"

    d2 = tmp_path / "b"; d2.mkdir()
    mgr2 = make_session(d2, recording_status="disabled", omit_manifest=True)
    om2 = OfflineManager(mgr2, fake=True)
    with pytest.raises(OfflineError) as ei2:
        om2.start_transcribe("ds_test")
    assert ei2.value.code == "recording_disabled"

    d3 = tmp_path / "c"; d3.mkdir()
    mgr3 = make_session(d3, corrupt_unit=True)
    om3 = OfflineManager(mgr3, fake=True)
    with pytest.raises(OfflineError) as ei3:
        om3.start_transcribe("ds_test")
    assert ei3.value.code == "audio_corrupt"

    d4 = tmp_path / "d"; d4.mkdir()
    mgr4 = make_session(d4, wav_frames_delta=1600)
    om4 = OfflineManager(mgr4, fake=True)
    with pytest.raises(OfflineError) as ei4:
        om4.start_transcribe("ds_test")
    assert ei4.value.code == "audio_frames_mismatch"

    d5 = tmp_path / "e"; d5.mkdir()
    mgr5 = make_session(d5, legacy=True, unit_drift=192)
    info = validate_recording(d5 / "defense" / "ds_test")
    assert "legacy_manifest_normalized" in info["global_flags"]
    assert info["timeline_samples"] == info["wav_samples"]
    assert info["timeline_map"].units[1]["wav_start_sample"] == info["timeline_map"].units[0]["sample_count"]


def test_fake_transcribe_idempotent_version_and_segment_mapping(env):
    data_dir, mgr, om = env
    om.start()
    first = om.start_transcribe("ds_test")
    assert first["deduplicated"] is False
    again = om.start_transcribe("ds_test")
    assert again["deduplicated"] is True and again["job_id"] == first["job_id"]
    job = wait_job(om, first["job_id"])
    assert job["status"] == "completed", job
    assert job["progress"] == 1.0
    tr = om.get_session_transcript("ds_test")
    assert tr["run"] is not None and len(tr["runs"]) == 1
    run = tr["run"]
    assert run["run"]["fake_adapter"] is True
    segs = run["segments"]
    assert len(segs) >= 2
    assert all(s["source_track"] == "offline" for s in segs)
    assert all(s["time_source"] == "fake_adapter" for s in segs)
    assert all(0 <= s["start_ms"] < s["end_ms"] <= 12000 for s in segs)
    assert all(s["start_sample"] == s["start_ms"] * 16 for s in segs)
    assert {sp["cluster_id"] for sp in run["speakers"]} == {"spk_0", "spk_1"}
    assert all(sp["role"] == "unknown" and sp["role_source"] == "none" for sp in run["speakers"])
    # 不同音频摘要或显式重跑 → 新版本，旧版本保留
    second = om.start_transcribe("ds_test", force_rerun=True)
    assert second["deduplicated"] is False and second["run_id"] != first["run_id"]
    job2 = wait_job(om, second["job_id"])
    assert job2["status"] == "completed"
    tr2 = om.get_session_transcript("ds_test")
    assert len(tr2["runs"]) == 2 and tr2["runs"][0]["version_no"] == 2
    assert tr2["run"]["run"]["run_id"] == second["run_id"]
    old = om.get_run(first["run_id"])
    assert old["run"]["version_no"] == 1 and len(old["segments"]) == len(segs)


def test_gap_recording_maps_timeline_without_fabricating(env, tmp_path):
    # 新建带缺口录音（时间轴 12s + 0.25s 缺口）
    d = tmp_path / "gap"; d.mkdir()
    mgr = make_session(d, seconds=6.0, gap_samples=4000, gaps=[{"start_sample": 48000, "end_sample": 52000, "reason": "missing_seq"}])
    om = OfflineManager(mgr, fake=True)
    try:
        om.start()
        j = wait_job(om, om.start_transcribe("ds_test")["job_id"])
        assert j["status"] == "completed", j
        run = om.get_run(j["run_id"])
        assert "timeline_gaps" in run["run"]["summary"]["audio"]["global_flags"]
        assert run["run"]["summary"]["audio"]["timeline"]["gap_total_samples"] == 4000
        saw_gap_flag = False
        for s in run["segments"]:
            # WAV 片段与时间轴片段样本长度一致（不捏造样本，时间轴包含缺口时以质量标记披露）
            assert s["end_sample"] - s["start_sample"] == s["wav_end_sample"] - s["wav_start_sample"]
            assert s["start_ms"] == round(s["start_sample"] / 16)
            crosses = s["start_sample"] < 52000 and s["end_sample"] > 48000
            assert ("spans_timeline_gap" in s["quality_flags"]) == crosses
            saw_gap_flag = saw_gap_flag or crosses
        assert saw_gap_flag, "6 秒测试音频应至少有一段跨越 3s 处缺口"
        # 严格位于缺口一侧的分段，时间轴偏移 4000 样本
        after = [s for s in run["segments"] if s["start_sample"] >= 52000]
        if after:
            assert all(s["start_sample"] - s["wav_start_sample"] == 4000 for s in after)
        # WAV 片段可回听：最大 wav_end_ms 不超过 WAV 时长
        assert max(s["wav_end_ms"] for s in run["segments"]) <= 6000
    finally:
        om.stop(timeout=2.0)


def test_manual_edits_speaker_merge_undo_and_export(env):
    _, _, om = env
    om.start()
    job = wait_job(om, om.start_transcribe("ds_test")["job_id"])
    run_id = job["run_id"]
    run = om.get_run(run_id)
    seg = run["segments"][0]
    seg_id = seg["segment_id"]
    raw_text = seg["raw_text"]
    raw_cluster = seg["speaker_cluster"]
    # 文本修改 + 撤销
    om.edit_segment(run_id, seg_id, text="人工修订后的文本")
    assert om.get_run(run_id)["segments"][0]["text"] == "人工修订后的文本"
    assert om.get_run(run_id)["segments"][0]["edited_fields"] == ["text"]
    om.undo_segment(run_id, seg_id)
    assert om.get_run(run_id)["segments"][0]["text"] == raw_text
    with pytest.raises(OfflineError) as ei:
        om.undo_segment(run_id, seg_id)
    assert ei.value.code == "nothing_to_undo"
    # 非法说话人/角色
    with pytest.raises(OfflineError) as ei2:
        om.edit_segment(run_id, seg_id, speaker_cluster="spk_x")
    assert ei2.value.code == "speaker_not_found"
    with pytest.raises(OfflineError) as ei3:
        om.edit_segment(run_id, seg_id, role="admin")
    assert ei3.value.code == "invalid_role"
    # 学生角色确认 + 重命名（人工确认，不是身份猜测）
    om.update_speaker(run_id, "spk_0", display_name="张同学", role="student")
    sp0 = {s["cluster_id"]: s for s in om.get_run(run_id)["speakers"]}["spk_0"]
    assert sp0["display_name"] == "张同学" and sp0["role"] == "student"
    assert sp0["role_source"] == "manual" and sp0["verified"] is True
    # 分段改归属
    other = "spk_1" if raw_cluster == "spk_0" else "spk_0"
    om.edit_segment(run_id, seg_id, speaker_cluster=other)
    after = om.get_run(run_id)["segments"][0]
    assert after["speaker_cluster"] == other and after["original_speaker_cluster"] == raw_cluster
    # 合并 spk_1 -> spk_0（若 other 是 spk_1 则合并到 spk_0）
    om.update_speaker(run_id, "spk_1", merged_into="spk_0")
    merged = om.get_run(run_id)
    by_id = {s["cluster_id"]: s for s in merged["speakers"]}
    assert by_id["spk_1"]["is_merged"] is True and by_id["spk_1"]["merged_into"] == "spk_0"
    assert by_id["spk_0"]["merged_from"] == ["spk_1"]
    assert all(s["speaker_cluster"] in (None, "spk_0") for s in merged["segments"])
    # 成环合并被拒绝
    with pytest.raises(OfflineError) as ei4:
        om.update_speaker(run_id, "spk_0", merged_into="spk_1")
    assert ei4.value.code == "merge_cycle"
    # 撤销合并与角色：历史保留，可继续撤销
    om.undo_speaker(run_id, "spk_1")
    assert {s["cluster_id"]: s for s in om.get_run(run_id)["speakers"]}["spk_1"]["is_merged"] is False
    om.undo_speaker(run_id, "spk_0")
    sp0_after = {s["cluster_id"]: s for s in om.get_run(run_id)["speakers"]}["spk_0"]
    assert sp0_after["role"] == "unknown" and sp0_after["verified"] is False
    # 导出
    name, mime, data = om.export_run(run_id, "json")
    payload = json.loads(data.decode("utf-8"))
    assert name.endswith(".json") and payload["session_id"] == "ds_test"
    assert any(s["edited_fields"] == ["speaker_cluster"] for s in payload["segments"])
    assert payload["history"]["segment_edits"] and payload["history"]["speaker_edits"]
    mname, mmime, mdata = om.export_run(run_id, "md")
    md = mdata.decode("utf-8")
    assert mname.endswith(".md") and "离线转写" in md and "张同学" in md and "模型原文" in md
    assert "人工修订" in md


def test_cancel_running_retry_and_crash(env):
    _, _, om = env
    om.start()
    job = om.start_transcribe("ds_test", fake_delay_s=0.35)
    # 等进入 processing
    end = time.time() + 8
    while time.time() < end:
        cur = om.get_job(job["job_id"])
        if cur and cur["status"] == "processing":
            break
        time.sleep(0.05)
    cancelled = om.cancel_job(job["job_id"])
    assert cancelled["status"] == "cancelled"
    assert om.list_jobs("ds_test")[0]["status"] == "cancelled"
    tr = om.get_session_transcript("ds_test")
    assert tr["runs"] == []  # 取消不产生半成品版本
    # 重新提交（同 key）生成 attempt=2 并成功
    retry = om.start_transcribe("ds_test")
    assert retry["attempt"] == 2 and retry["deduplicated"] is False
    done = wait_job(om, retry["job_id"])
    assert done["status"] == "completed", done
    # worker 崩溃 → failed，不产生 run；重试成功
    failed = om.start_transcribe("ds_test", force_rerun=True, fake_fail="crash")
    fj = wait_job(om, failed["job_id"])
    assert fj["status"] == "failed" and fj["error_code"] == "worker_failed"
    assert len(om.get_session_transcript("ds_test")["runs"]) == 1
    ok = om.retry_job(failed["job_id"])
    assert ok["job_id"] != failed["job_id"]
    assert wait_job(om, ok["job_id"])["status"] == "completed"


def test_realtime_priority_defers_then_completes(env):
    _, _, om = env
    flag = {"active": True}
    om.realtime_active_fn = lambda: flag["active"]
    om.start()
    job = om.start_transcribe("ds_test")
    end = time.time() + 3
    while time.time() < end:
        cur = om.get_job(job["job_id"])
        if cur["stage"] == "waiting_realtime":
            break
        time.sleep(0.05)
    cur = om.get_job(job["job_id"])
    assert cur["status"] == "queued" and cur["stage"] == "waiting_realtime"
    flag["active"] = False
    done = wait_job(om, job["job_id"])
    assert done["status"] == "completed", done


def test_restart_recovery_and_model_unavailable(tmp_path):
    d = tmp_path / "r"; d.mkdir()
    mgr = make_session(d)
    om = OfflineManager(mgr, fake=True, auto_start=False)
    job = om.start_transcribe("ds_test")
    # 模拟服务崩溃后重启：queued 保留，随后 start() 正常处理
    om._recover_on_startup()
    assert om.get_job(job["job_id"])["status"] == "queued"
    # 把任务伪造为 processing 再恢复 → failed interrupted_restart
    with om._lock():
        om._conn().execute("UPDATE offline_jobs SET status='processing' WHERE job_id=?", (job["job_id"],))
        om._conn().commit()
    om._recover_on_startup()
    rec = om.get_job(job["job_id"])
    assert rec["status"] == "failed" and rec["error_code"] == "interrupted_restart"
    assert om.get_session_transcript("ds_test")["runs"] == []
    # 模型缺失 → capability 不可用，提交报 503 model_unavailable
    om2 = OfflineManager(mgr, fake=False, models_root=tmp_path / "no_models", worker_python=str(Path(__import__("sys").executable)))
    cap = om2.capability()
    assert cap["available"] is False and cap["code"] == "model_unavailable"
    with pytest.raises(OfflineError) as ei:
        om2.start_transcribe("ds_test")
    assert ei.value.code == "model_unavailable" and ei.value.http_status == 503


def test_delete_session_cleans_offline_rows(tmp_path):
    d = tmp_path / "del"; d.mkdir()
    mgr = make_session(d)
    om = OfflineManager(mgr, fake=True)
    om.start()
    try:
        job = wait_job(om, om.start_transcribe("ds_test")["job_id"])
        assert job["status"] == "completed"
        om.cancel_for_session("ds_test")
        assert mgr.delete_session("ds_test", delete_audio=False) is True
        with om._lock():
            for table in ("offline_jobs", "offline_runs", "offline_segments", "offline_speakers"):
                n = om._conn().execute(f"SELECT COUNT(*) AS c FROM {table} WHERE session_id='ds_test'").fetchone()["c"]
                assert n == 0, table
        assert (d / "defense" / "ds_test" / "recording.wav").exists()  # 未要求删除音频时不删录音
    finally:
        om.stop(timeout=2.0)


def test_old_database_migration_preserves_sessions(tmp_path):
    import sqlite3
    d = tmp_path / "old"; d.mkdir()
    mgr = make_session(d, sid="ds_old")
    with mgr._lock:
        for t in ("offline_jobs", "offline_runs", "offline_segments", "offline_segment_edits",
                  "offline_speakers", "offline_speaker_edits"):
            mgr._conn.execute(f"DROP TABLE IF EXISTS {t}")
        mgr._conn.commit()
    mgr2 = DefenseSessionManager(d)
    om = OfflineManager(mgr2, fake=True)
    assert mgr2.get_session("ds_old")["title"] == "测试答辩"
    with om._lock():
        tables = {r[0] for r in om._conn().execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"offline_jobs", "offline_runs", "offline_segments", "offline_speakers"} <= tables
    # 旧库迁移后能直接转写
    om.start()
    try:
        j = wait_job(om, om.start_transcribe("ds_old")["job_id"])
        assert j["status"] == "completed"
    finally:
        om.stop(timeout=2.0)


def test_offline_rest_api_flow(tmp_path):
    from fastapi.testclient import TestClient
    from backend import app as app_module

    d = tmp_path / "api"; d.mkdir()
    mgr = make_session(d)
    om = OfflineManager(mgr, fake=True)
    om.start()
    old_offline = getattr(app_module.app.state, "offline", None)
    old_mgr = getattr(app_module.app.state, "defense_mgr", None)
    old_recorders = getattr(app_module.app.state, "recorders", None)
    app_module.app.state.offline = om
    app_module.app.state.defense_mgr = mgr
    app_module.app.state.recorders = {}
    try:
        client = TestClient(app_module.app)
        cap = client.get("/api/offline/capability").json()
        assert cap["available"] is True and cap["fake_adapter"] is True
        r = client.post("/api/offline/sessions/ds_test/transcribe", json={})
        assert r.status_code == 200, r.text
        job = r.json()
        end = time.time() + 10
        cur = job
        while time.time() < end:
            cur = client.get(f"/api/offline/jobs/{job['job_id']}").json()
            if cur["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)
        assert cur["status"] == "completed", cur
        tr = client.get("/api/offline/sessions/ds_test/transcript").json()
        assert tr["run"]["run"]["run_id"] == job["run_id"]
        seg = tr["run"]["segments"][0]
        run_id = job["run_id"]
        p = client.patch(f"/api/offline/runs/{run_id}/segments/{seg['segment_id']}", json={"text": "API 修订"})
        assert p.status_code == 200, p.text
        sp = client.patch(f"/api/offline/runs/{run_id}/speakers/spk_0", json={"display_name": "答辩学生", "role": "student"})
        assert sp.status_code == 200, sp.text
        tr2 = client.get("/api/offline/sessions/ds_test/transcript").json()
        assert tr2["run"]["segments"][0]["text"] == "API 修订"
        assert {s["cluster_id"]: s for s in tr2["run"]["speakers"]}["spk_0"]["role"] == "student"
        ex = client.get(f"/api/offline/runs/{run_id}/export?format=md")
        assert ex.status_code == 200 and "API 修订" in ex.text
        bad = client.patch(f"/api/offline/runs/{run_id}/segments/{seg['segment_id']}", json={"role": "boss"})
        assert bad.status_code == 400 and bad.json()["detail"]["code"] == "invalid_role"
        dl = client.delete("/api/defense/sessions/ds_test")
        assert dl.status_code == 200
        assert client.get("/api/offline/sessions/ds_test/transcript").status_code == 404
    finally:
        om.stop(timeout=2.0)
        app_module.app.state.offline = old_offline
        app_module.app.state.defense_mgr = old_mgr
        app_module.app.state.recorders = old_recorders if old_recorders is not None else {}


def test_campplus_cluster_threshold_and_default_config():
    """验证默认聚类阈值 0.70：同簇高相似样本合并、跨簇低相似样本不合并；不伪造说话人数。"""
    import numpy as np
    from backend.offline_core import build_offline_config
    from backend.offline_worker import cluster_embeddings

    assert build_offline_config()["speaker_threshold"] == 0.70
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    # 同一说话人：余弦约 0.99；不同说话人：余弦 0（远低于 0.70）
    same = np.array([0.98, 0.199, 0.0, 0.0], dtype=np.float32)
    same = same / np.linalg.norm(same)
    labels, infos = cluster_embeddings([e1, same, e2], 0.70, 8)
    assert labels == [0, 0, 1], labels
    assert len(infos) == 2 and infos[0]["members"] == [0, 1] and infos[1]["members"] == [2]
    # max_speakers=1 时强制合并，且不编造超过上限的簇
    labels_one, infos_one = cluster_embeddings([e1, same, e2], 0.70, 1)
    assert labels_one == [0, 0, 0] and len(infos_one) == 1
    # 阈值 0.70 下跨说话人余弦 0.60 不应合并
    mid = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    labels_mid, _ = cluster_embeddings([e1, mid], 0.70, 8)
    assert labels_mid == [0, 1], labels_mid
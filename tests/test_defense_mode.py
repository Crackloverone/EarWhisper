"""答辩模式（v1.5.0）核心链路测试：会话管理、录音器、离线配置、智能纪要生成。"""
from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from backend import defense_minutes
from backend.defense import DefenseSessionManager, new_session_id
from backend.offline_core import build_offline_config, model_revision_for
from backend.recorder import SessionRecorder


def test_defense_session_lifecycle(tmp_path):
    mgr = DefenseSessionManager(tmp_path)
    sid = new_session_id()
    mgr.create_session(sid, title="测试答辩", script_id="s1", recording_enabled=True)
    s = mgr.get_session(sid)
    assert s and s["title"] == "测试答辩" and s["session_status"] == "created"
    mgr.update_session(sid, started_at=1.0, session_status="active", recording_status="recording")
    mgr.record_phase(sid, "presentation", 0)
    mgr.record_event(sid, "defense_start", 0, payload={"recording_enabled": True})
    mgr.update_session(sid, ended_at=2.0, duration_ms=1000, session_status="completed",
                       recording_status="completed", audio_manifest="{}")
    detail = mgr.get_session(sid)
    assert detail["session_status"] == "completed" and detail["duration_ms"] == 1000
    assert any(p["phase"] == "presentation" for p in mgr.list_phases(sid))
    assert any(e["event_type"] == "defense_start" for e in mgr.list_events(sid))
    assert len(mgr.list_sessions()) == 1
    assert mgr.delete_session(sid, delete_audio=False) is True
    assert mgr.get_session(sid) is None


def test_recorder_writes_16k_wav(tmp_path):
    sid = "ds_test_rec"
    rec = SessionRecorder(sid, tmp_path, enabled=True)
    rec.start()
    pcm = (np.sin(np.linspace(0, 300, 1600)) * 6000).astype("<i2").tobytes()
    for i in range(3):
        rec.feed(pcm, i)
    status = rec.finalize()
    assert status["status"] == "completed"
    wav = tmp_path / "defense" / sid / "recording.wav"
    assert wav.exists()
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == 1600 * 3
    assert (tmp_path / "defense" / sid / "manifest.json").exists()


def test_offline_config_uses_local_sherpa_models():
    cfg = build_offline_config()
    assert cfg["engine"] == "sherpa-onnx"
    assert cfg["asr_model"].endswith("sherpa-onnx-paraformer-zh-small-2024-03-09\\model.int8.onnx") or \
        cfg["asr_model"].endswith("sherpa-onnx-paraformer-zh-small-2024-03-09/model.int8.onnx")
    assert cfg["vad_model"].endswith("silero_vad.onnx")
    assert cfg["speaker_model"].endswith("3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
    assert "paraformer_model" not in cfg and "campplus_model" not in cfg
    assert cfg["allow_network"] is False
    assert model_revision_for(cfg).startswith("earwhisper-sherpa-onnx-offline-")


def test_minutes_fallback_and_llm_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(defense_minutes, "MINUTES_DIR", tmp_path)
    detail = {
        "run": {"run_id": "run_test", "session_id": "ds_test"},
        "session": {"title": "测试答辩"},
        "segments": [
            {"start_ms": 0, "end_ms": 1500, "text": "各位老师好，我汇报智能健身系统", "role": "student", "speaker_label": "学生"},
            {"start_ms": 1500, "end_ms": 3000, "text": "为什么选择这个题目？", "role": "teacher", "speaker_label": "评委1"},
            {"start_ms": 3000, "end_ms": 4200, "text": "建议补充消融实验，术语 teleprompting 要念清楚", "role": "teacher", "speaker_label": "评委1"},
        ],
    }

    class StubOffline:
        def get_run(self, run_id):
            return detail

        def list_terms(self, include_disabled=True):
            return {"terms": [{"term": "teleprompting"}, {"term": "声纹门控"}]}

    class StubLLM:
        def __init__(self):
            self.prompts = []

        async def complete(self, system_prompt, user_prompt, **kwargs):
            self.prompts.append((system_prompt, user_prompt))
            return json.dumps({
                "summary": "学生汇报了智能健身系统，老师追问选题并建议补充消融实验。",
                "corrections": [{"before": "telepromting", "after": "teleprompting", "reason": "专业术语"}],
                "presentation": ["汇报智能健身系统"],
                "questions": [{"question": "为什么选择这个题目？", "answer": "结合课程实践", "speaker": "评委1"}],
                "suggestions": ["建议补充消融实验"],
                "todos": ["补充消融实验数据"],
            }, ensure_ascii=False), "qwen-test", "ollama"

    # 1) 无大模型：确定性规则兜底
    out = asyncio.run(defense_minutes.generate_minutes(StubOffline(), None, "run_test", script_text="答辩稿"))
    assert out["llm_used"] is False
    assert out["algorithm"] == "deterministic_fallback"
    assert any("智能健身系统" in x for x in out["presentation"])
    assert any("为什么" in q["question"] for q in out["questions"])
    assert any("消融实验" in x for x in out["suggestions"])

    # 2) 有大模型：传入原始转写 + 答辩稿 + 术语库，返回结构化纪要并持久化
    llm = StubLLM()
    out2 = asyncio.run(defense_minutes.generate_minutes(StubOffline(), llm, "run_test",
                                                        script_text="智能健身辅助系统答辩稿", force=True))
    assert out2["llm_used"] is True and out2["model"] == "qwen-test"
    assert out2["corrections"][0]["after"] == "teleprompting"
    assert out2["todos"] == ["补充消融实验数据"]
    assert "智能健身辅助系统答辩稿" in llm.prompts[0][1]
    assert "teleprompting" in llm.prompts[0][1]
    assert "为什么选择这个题目" in llm.prompts[0][1]
    saved = defense_minutes.load_minutes("run_test")
    assert saved and saved["llm_used"] is True


def test_minutes_keeps_qa_student_answers_out_of_presentation(tmp_path, monkeypatch):
    monkeypatch.setattr(defense_minutes, "MINUTES_DIR", tmp_path)
    detail = {
        "run": {"run_id": "run_qa", "session_id": "sid_qa"},
        "session": {"title": "答辩"},
        "segments": [
            {"start_ms": 0, "text": "下面汇报系统设计", "role": "student", "speaker_label": "学生"},
            {"start_ms": 1000, "text": "你的系统如何降噪？", "role": "teacher", "speaker_label": "评委"},
            {"start_ms": 2000, "text": "我们使用深度神经网络进行降噪", "role": "student", "speaker_label": "学生"},
            {"start_ms": 3000, "text": "聚类怎么区分你和老师？", "role": "teacher", "speaker_label": "评委"},
            {"start_ms": 4000, "text": "根据汇报阶段建立的主讲人声纹区分", "role": "student", "speaker_label": "学生"},
        ],
    }

    class StubMgr:
        def list_phases(self, session_id):
            return [
                {"phase": "presentation", "audio_offset_ms": 0},
                {"phase": "qa", "audio_offset_ms": 1000},
                {"phase": "feedback", "audio_offset_ms": 5000},
            ]

    class StubOffline:
        mgr = StubMgr()
        def get_run(self, run_id):
            return detail
        def list_terms(self, include_disabled=True):
            return {"terms": []}

    out = asyncio.run(defense_minutes.generate_minutes(StubOffline(), None, "run_qa", script_text="答辩稿"))
    assert out["presentation"] == ["下面汇报系统设计"]
    assert len(out["questions"]) == 2
    assert out["questions"][0]["answer"] == "我们使用深度神经网络进行降噪"
    assert out["questions"][1]["answer"] == "根据汇报阶段建立的主讲人声纹区分"


def test_minutes_infers_qa_boundary_when_phase_offsets_are_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(defense_minutes, "MINUTES_DIR", tmp_path)
    detail = {
        "run": {"run_id": "run_zero", "session_id": "sid_zero"},
        "session": {"title": "答辩"},
        "segments": [
            {"start_ms": 1000, "text": "各位老师好，下面介绍系统", "role": "unknown"},
            {"start_ms": 5000, "text": "你这个系统效果怎么样", "role": "unknown"},
            {"start_ms": 7000, "text": "我们使用深度神经网络降噪", "role": "unknown"},
        ],
    }

    class StubMgr:
        def list_phases(self, session_id):
            return [{"phase": "presentation", "audio_offset_ms": 0}, {"phase": "qa", "audio_offset_ms": 0}]

    class StubOffline:
        mgr = StubMgr()
        def get_run(self, run_id):
            return detail
        def list_terms(self, include_disabled=True):
            return {"terms": []}

    out = asyncio.run(defense_minutes.generate_minutes(StubOffline(), None, "run_zero"))
    assert out["presentation"] == ["各位老师好，下面介绍系统"]
    assert out["questions"][0]["question"] == "你这个系统效果怎么样"
    assert out["questions"][0]["answer"] == "我们使用深度神经网络降噪"

def test_defense_auto_flow_detects_end_phrase_and_script_finished():
    from backend.defense_flow import detect_auto_qa, detect_end_phrase

    assert detect_end_phrase("各位老师，我的汇报到此结束，谢谢！") == "我的汇报到此结束"
    assert detect_end_phrase("以上就是我的答辩，感谢各位老师") == "感谢各位老师"
    assert detect_end_phrase("今天主要讲系统整体架构") == ""
    assert detect_auto_qa({"type": "align", "finished": True})["reason"] == "script_finished"
    hit = detect_auto_qa({"type": "asr", "final": "我的汇报到此结束", "partial": ""})
    assert hit and hit["reason"] == "end_phrase" and "我的汇报到此结束" in hit["phrase"]
    assert detect_end_phrase("各位老师，我的演讲到此结束，谢谢！") == "我的演讲到此结束"
    assert detect_end_phrase("我讲完了，请各位老师提问") == "我讲完了"
    assert detect_end_phrase("我的分享到此结束") == "我的分享到此结束"
    assert detect_auto_qa({"type": "asr", "final": "我的演讲到此结束", "partial": ""})["reason"] == "end_phrase"
    assert detect_auto_qa({"type": "asr", "partial": "接下来介绍"}) is None
    assert detect_auto_qa({"type": "session_state", "finished": True}) is None
    # 实时事件也可能只有 heard / partial 字段，不能漏判
    assert detect_auto_qa({"type": "asr", "heard": "今天汇报到这里，我的演讲到此结束", "partial": ""})["reason"] == "end_phrase"
    assert detect_auto_qa({"type": "asr", "partial": "以上是我的汇报，请老师批评指正"})["reason"] == "end_phrase"
    assert detect_auto_qa({"type": "heard", "text": "汇报到此结束"})["reason"] == "end_phrase"
    assert detect_end_phrase("我的报告到此结束") == "我的报告到此结束"


def test_real_asr_partial_emits_event_for_defense_end_phrase():
    """真实音频识别路径的 partial 也必须上报，提词播报期间无需等静音收句即可判断结束语。"""
    from backend.defense_flow import detect_auto_qa
    from conftest import make_harness

    async def scene():
        h = make_harness(config={"scene_mode": "defense", "threshold": 2.0})
        s = h.session
        try:
            await s.start()
            # 模拟正在播放提词/耳语：会话尚未收句，也没有 final 事件
            s.whispered_in_excursion = True
            s.last_whisper = {"text": "下一句提示", "cue_index": 1}
            await s._on_asr_update("我的演讲到此结束", False, s._now())
            partials = [
                m for m in h.of("asr")
                if m.get("partial") and not m.get("final")
            ]
            assert partials, "真实 ASR partial 应发送 asr 事件"
            assert partials[-1]["partial"] == "我的演讲到此结束"
            hit = detect_auto_qa(partials[-1])
            assert hit and hit["reason"] == "end_phrase"
            assert "我的演讲到此结束" in hit["phrase"]
        finally:
            s.close()

    asyncio.run(scene())


def test_defense_whisper_window_does_not_drop_audio_by_speaker_gate():
    """答辩提词播报期间不因残余回声触发声纹拒绝而丢弃用户结束语；播报窗后恢复门控。"""
    from conftest import make_harness

    async def scene():
        h = make_harness(config={"scene_mode": "defense"})
        s = h.session
        calls = []

        class _RejectingGate:
            def feed(self, samples, voiced):
                calls.append(bool(voiced))
                return {
                    "action": "reject",
                    "samples": np.zeros(0, dtype=np.float32),
                    "event": "rejected",
                    "similarity": 0.12,
                }

        try:
            s.speaker_gate = _RejectingGate()
            s.whispered_in_excursion = True
            s.last_whisper = {"text": "下一句提示", "cue_index": 1}
            now = s._now()
            s.last_whisper_time = now
            pcm = np.full(640, 0.05, dtype=np.float32)
            during = s._process_audio_sync(pcm, now)
            assert during["action"] == "pass"
            assert calls == [], "提词播报窗口内不应走声纹拒绝"
            after = s._process_audio_sync(pcm, now + 20.0)
            assert after["action"] == "reject"
            assert calls, "播报窗口结束后应恢复声纹门控"
        finally:
            s.close()

    asyncio.run(scene())


def test_defense_session_update_model_config(tmp_path):
    mgr = DefenseSessionManager(tmp_path)
    sid = "ds_cfg_test"
    mgr.create_session(sid, title="声纹配置", model_config={"scene_mode": "defense"})
    mgr.update_model_config(sid, {"presenter_embedding": [0.1, 0.2], "presenter_threshold": 0.42})
    cfg = json.loads(mgr.get_session(sid)["model_config"])
    assert cfg["scene_mode"] == "defense"
    assert cfg["presenter_embedding"] == [0.1, 0.2] and cfg["presenter_threshold"] == 0.42


def test_assign_presenter_roles_voiceprint():
    from backend.offline_worker import assign_presenter_roles

    # 三个说话人簇：0=主讲人（与主讲人声纹高度相似），1/2=评委（相似度低）
    presenter = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    embs = [
        np.array([0.98, 0.2, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.9, 0.35, 0.1, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    ]
    embs = [e / np.linalg.norm(e) for e in embs]
    infos = [
        {"cluster_id": "spk_0", "members": [0, 2]},
        {"cluster_id": "spk_1", "members": [1]},
        {"cluster_id": "spk_2", "members": [3]},
    ]
    segments = [{"index": i} for i in range(4)]
    positions = [0, 1, 2, 3]
    info = assign_presenter_roles(infos, segments, positions, embs, presenter.tolist(), 0.42)
    assert info["detected"] is True and info["cluster_id"] == "spk_0"
    by_cid = {x["cluster_id"]: x for x in infos}
    assert by_cid["spk_0"]["role"] == "student" and by_cid["spk_0"]["display_name"] == "主讲人"
    assert by_cid["spk_0"]["role_source"] == "voiceprint" and by_cid["spk_0"]["verified"] is True
    assert by_cid["spk_1"]["role"] == "teacher" and by_cid["spk_1"]["role_source"] == "voiceprint"
    assert by_cid["spk_1"]["verified"] is True
    assert by_cid["spk_2"]["role"] == "teacher" and by_cid["spk_2"]["display_name"].startswith("评委")
    assert segments[0]["role"] == "student" and segments[2]["role"] == "student"
    assert segments[1]["role"] == "teacher" and segments[3]["role"] == "teacher"


def test_assign_presenter_roles_requires_confident_match():
    from backend.offline_worker import assign_presenter_roles

    presenter = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    embs = [np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)]
    infos = [{"cluster_id": "spk_0", "members": [0]}]
    segments = [{"index": 0}]
    info = assign_presenter_roles(infos, segments, [0], embs, presenter.tolist(), 0.42)
    assert info["available"] is True and info["detected"] is False
    assert "role" not in segments[0]
    assert "role" not in infos[0]


def test_presenter_voiceprint_progressive_modeling():
    """汇报阶段持续采集并渐进更新主讲人声纹；首个模型建立后继续按步长融合。"""
    from backend import app as app_mod

    class _Align:
        pos = 12

    class _Sess:
        aligner = _Align()

    class _Sp:
        available = True

    had_speaker = hasattr(app_mod.app.state, "speaker")
    old_speaker = getattr(app_mod.app.state, "speaker", None)
    app_mod.app.state.speaker = _Sp()
    try:
        # 20ms 有声帧
        tone = np.sin(np.linspace(0, 220 * np.pi, 320)).astype(np.float32) * 0.25
        pcm = (tone * 32767).astype("<i2").tobytes()
        ctx = {
            "phase": "presentation", "presenter_embedding": None, "presenter_meta": None,
            "presenter_chunks": [], "presenter_window_n": 0, "presenter_samples_n": 0,
            "presenter_total_samples": 0, "pre_chunks": [], "pre_samples_n": 0,
            "align_seen": False, "presenter_locking": False,
        }
        first = None
        for _ in range(120):
            first = app_mod._collect_presenter_audio(ctx, pcm, _Sess())
            if first is not None:
                break
        assert first is not None and len(first) >= app_mod.PRESENTER_VOICEPRINT_MIN_SAMPLES

        async def _send(_payload):
            return None

        emb1 = np.zeros(32, dtype=np.float32)
        emb1[0] = 1.0
        assert asyncio.run(app_mod._store_presenter_embedding(
            ctx, emb1, len(first), _send, incremental=False, notify=False)) is True
        assert ctx["presenter_meta"]["progressive"] is True and ctx["presenter_meta"]["updates"] == 1
        assert ctx["presenter_chunks"] == [] and ctx["presenter_window_n"] == 0

        second = None
        for _ in range(220):
            second = app_mod._collect_presenter_audio(ctx, pcm, _Sess())
            if second is not None:
                break
        assert second is not None and len(second) >= app_mod.PRESENTER_VOICEPRINT_STEP_SAMPLES

        emb2 = np.zeros(32, dtype=np.float32)
        emb2[0], emb2[1] = 0.8, 0.6
        old_vec = ctx["presenter_embedding"]
        assert asyncio.run(app_mod._store_presenter_embedding(
            ctx, emb2, len(second), _send, incremental=True, notify=False)) is True
        assert ctx["presenter_meta"]["updates"] == 2
        assert ctx["presenter_total_samples"] > len(first)
        assert ctx["presenter_meta"]["samples_ms"] > int(len(first) * 1000 / 16000)
        new_vec = np.asarray(ctx["presenter_embedding"], dtype=np.float32)
        assert abs(float(np.linalg.norm(new_vec)) - 1.0) < 1e-4
        # 渐进融合：既保留旧模型，又向新样本偏移
        assert new_vec[0] < old_vec[0] and new_vec[1] > abs(old_vec[1])
    finally:
        if had_speaker:
            app_mod.app.state.speaker = old_speaker
        elif hasattr(app_mod.app.state, "speaker"):
            delattr(app_mod.app.state, "speaker")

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
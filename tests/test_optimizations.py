"""本地优化项回归测试：内置英文词表兜底、英文离线二遍复核、闲时预取提词、长答辩分块纪要。"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import DummyLLM, make_harness, run, sample_script, cue_norm
from backend import defense_minutes
from backend.asr import EngineInfo, SpeechEngine
from backend.offline_core import _asr_model_files


# ------------------------------------------------------------------ ① 内置英文词表兜底
def test_bundled_lexicon_works_without_models(tmp_path, monkeypatch):
    from backend import phonetics, tts, hotwords

    assert phonetics.bundled_lexicon_words()
    assert "lines" in phonetics.bundled_lexicon_words()
    assert "teleprompting" not in phonetics.bundled_lexicon_words()
    assert "asr" not in phonetics.bundled_lexicon_words()
    # 即使模型词典文件不存在，也应能保护常用英文词、拆分生词、逐字母读缩写
    assert tts.prepare_english_tts_text("Today I will present real-time teleprompting.") == (
        "Today I will present real-time tele prompting."
    )
    assert tts.prepare_english_tts_text("Our ASR pipeline.") == "Our A S R pipeline."
    assert tts.prepare_english_tts_text("The model runs at 30 FPS on a $200 GPU.") == (
        "The model runs at thirty F P S on a two hundred dollars G P U."
    )
    assert len(hotwords._english_lexicon()) > 1000


def test_asr_model_files_prefers_int8_path(tmp_path):
    model, tokens = _asr_model_files(tmp_path)
    assert model.name == "model.int8.onnx"
    assert tokens.name == "tokens.txt"
    # 只有 fp32 权重时才回退 model.onnx
    d = tmp_path / "sherpa-onnx-paraformer-zh-small-2024-03-09"
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"x")
    model2, _ = _asr_model_files(tmp_path)
    assert model2.name == "model.onnx"


# ------------------------------------------------------------------ ④ 英文离线二遍复核（Whisper-tiny.en）
class _FakeStream:
    def __init__(self):
        self.result = SimpleNamespace(text="")
        self.samples = None

    def accept_waveform(self, sr, samples):
        self.samples = (sr, samples)


class _FakeOfflineRecognizer:
    last_kwargs = None

    def __init__(self, text="Today I will present teleprompting."):
        self.text = text
        self.streams = []

    @classmethod
    def from_whisper(cls, **kwargs):
        cls.last_kwargs = kwargs
        return cls()

    def create_stream(self):
        stream = _FakeStream()
        self.streams.append(stream)
        return stream

    def decode_stream(self, stream):
        stream.result.text = self.text


def _bare_engine():
    eng = SpeechEngine.__new__(SpeechEngine)
    eng.info = EngineInfo()
    eng.offline = None
    eng._offline_lock = None
    eng.offline_en = None
    eng._offline_en_lock = None
    return eng


def test_english_offline_refine_loads_and_uses_whisper(tmp_path):
    model_dir = tmp_path / "sherpa-onnx-whisper-tiny.en"
    model_dir.mkdir()
    (model_dir / "tiny.en-encoder.int8.onnx").write_bytes(b"enc")
    (model_dir / "tiny.en-decoder.int8.onnx").write_bytes(b"dec")
    (model_dir / "tiny.en-tokens.txt").write_text("tokens", encoding="utf-8")

    eng = _bare_engine()
    eng.cfg = SimpleNamespace(asr_second_pass=True, asr_final_en_dir=model_dir, asr_final_en_threads=2)
    eng._sherpa = SimpleNamespace(OfflineRecognizer=_FakeOfflineRecognizer)
    eng._load_final_en_recognizer()

    assert eng.info.final_en_ready is True
    assert "whisper-en" in eng.info.final_en_model
    kwargs = _FakeOfflineRecognizer.last_kwargs
    assert kwargs["language"] == "en" and kwargs["task"] == "transcribe"
    assert kwargs["encoder"].endswith("tiny.en-encoder.int8.onnx")
    assert kwargs["decoder"].endswith("tiny.en-decoder.int8.onnx")
    assert kwargs["tokens"].endswith("tiny.en-tokens.txt")
    # health 字典带上新增字段
    assert eng.info.to_dict()["final_en_ready"] is True

    audio = np.zeros(16000, dtype=np.float32)
    assert eng.refine(audio, "today i will present telepromting", lang="en") == "Today I will present teleprompting."
    # 中文没有离线模型时保持原样，不会被英文模型误改
    assert eng.refine(audio, "今天我汇报的内容", lang="zh") == "今天我汇报的内容"
    # 音频过短跳过复核
    assert eng.refine(np.zeros(100, dtype=np.float32), "short", lang="en") == "short"


def test_english_refine_missing_model_is_silent(tmp_path):
    eng = _bare_engine()
    eng.cfg = SimpleNamespace(asr_second_pass=True, asr_final_en_dir=tmp_path / "missing", asr_final_en_threads=2)
    eng._sherpa = SimpleNamespace(OfflineRecognizer=_FakeOfflineRecognizer)
    eng._load_final_en_recognizer()
    assert eng.info.final_en_ready is False
    assert eng.offline_en is None
    assert eng.refine(np.zeros(16000, dtype=np.float32), "hello world", lang="en") == "hello world"


def test_refine_utterance_accepts_final_en_ready(monkeypatch):
    """只有英文复核模型就绪（无中文 Paraformer）时，_refine_utterance 也应走复核。"""
    from backend.session import CoachSession

    class Eng:
        info = SimpleNamespace(final_ready=False, final_en_ready=True)
        vad = None

        def refine(self, audio, fallback="", lang="zh"):
            return "Today I will present teleprompting."

    async def scene():
        script = sample_script()
        events = []

        async def send(m):
            events.append(m)

        from conftest import DummyTTS
        s = CoachSession(script, send, Eng(), DummyTTS(), DummyLLM(), {"voice": "xiaoyu", "llm_mode": "script"})
        s._utt_audio = [np.zeros(1600, dtype=np.float32)] * 4
        # 模拟离线复核结果更贴合稿本：应被择优采用（说明门控已放行 final_en_ready）
        s.aligner.score_text = lambda text, use_pinyin=False: (
            (90, 0.95, 0) if "teleprompting." in text else (10, 0.30, 0)
        )
        out = await s._refine_utterance("today i will present telepromting")
        s.close()
        return out

    assert run(scene()) == "Today I will present teleprompting."


# ------------------------------------------------------------------ ⑥ 闲时预取 LLM 提词
class PrefetchLLM(DummyLLM):
    def __init__(self):
        super().__init__(delay=0.03, provider="llm")

    def status(self):
        d = super().status()
        d["available"] = True
        return d


def test_hint_prefetch_hits_whisper_without_waiting_llm(harness_factory):
    async def scene():
        llm = PrefetchLLM()
        h = harness_factory(
            config={"threshold": 1.2, "repeat_limit": 1, "llm_mode": "auto", "hint_mode": "resume_stop"},
            llm=llm,
        )
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        # 给闲时预取留出 debounce(0.3s) + LLM(0.03s) 的时间
        await asyncio.sleep(0.6)
        assert s.stats["hint_prefetch_count"] == 1
        assert len(llm.calls) == 1, "预取应只调用一次 LLM"
        w = await h.wait_type("whisper", timeout=3.5)
        assert w is not None
        assert w["prefetched"] is True
        assert w["provider"] == "llm"
        assert w["text"] == script.cues[1].text
        assert w["llm_ms"] == 5, "应直接复用预取 Hint 的延迟记录"
        assert s.stats["hint_prefetch_hits"] == 1
        assert len(llm.calls) == 1, "卡壳时命中预取，不应再调用 LLM"
        assert w["decision_ms"] < 800
        await s.stop()

    run(scene())


def test_hint_prefetch_skipped_when_llm_unavailable_or_script_mode(harness_factory):
    async def scene():
        # LLM 不可用（DummyLLM.status.available=False）且脚本模式：不预取
        llm = DummyLLM(delay=0.02, provider="script")
        h = harness_factory(
            config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "auto", "hint_mode": "resume_stop"},
            llm=llm,
        )
        s = h.session
        script = sample_script()
        await s.start()
        await s.sim_text(cue_norm(script, 0))
        await asyncio.sleep(0.5)
        assert s.stats["hint_prefetch_count"] == 0
        assert llm.calls == []
        await s.stop()

        # 预取后暂停/改配置应清空缓存，不命中过期提词
        llm2 = PrefetchLLM()
        h2 = harness_factory(
            config={"threshold": 1.2, "repeat_limit": 1, "llm_mode": "auto", "hint_mode": "resume_stop"},
            llm=llm2,
        )
        s2 = h2.session
        await s2.start()
        await s2.sim_text(cue_norm(script, 0))
        await asyncio.sleep(0.6)
        assert s2._hint_prefetch is not None
        await s2.set_config({"hint_mode": "fixed"})
        assert s2._hint_prefetch is None
        await s2.stop()

    run(scene())


# ------------------------------------------------------------------ ⑤ 长答辩分块纪要
def test_defense_minutes_chunked_for_long_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(defense_minutes, "MINUTES_DIR", tmp_path)
    segments = []
    for i in range(24):
        segments.append({
            "start_ms": i * 5000,
            "end_ms": i * 5000 + 4500,
            "text": f"第{i + 1}段：" + "这是答辩现场的一段较长的转写内容，包含研究背景、系统设计与实验分析。" * 10,
            "role": "student" if i % 2 == 0 else "teacher",
            "speaker_label": "学生" if i % 2 == 0 else "评委1",
        })
    detail = {"run": {"run_id": "run_long", "session_id": "ds_long"}, "session": {"title": "长答辩"}, "segments": segments}

    class StubOffline:
        def get_run(self, run_id):
            return detail

        def list_terms(self, include_disabled=True):
            return {"terms": [{"term": "teleprompting"}]}

    class ChunkLLM:
        def __init__(self):
            self.prompts = []

        async def complete(self, system_prompt, user_prompt, **kwargs):
            idx = len(self.prompts) + 1
            self.prompts.append(user_prompt)
            return json.dumps({
                "summary": f"第{idx}块摘要",
                "corrections": [{"before": "matter", "after": "matcher", "reason": f"块{idx}"}],
                "presentation": [f"汇报要点{idx}"],
                "questions": [{"question": f"评委问题{idx}", "answer": "", "speaker": "评委1"}],
                "suggestions": [f"建议{idx}"],
                "todos": [f"待办{idx}"],
            }, ensure_ascii=False), "qwen-test", "ollama"

    llm = ChunkLLM()
    out = asyncio.run(defense_minutes.generate_minutes(StubOffline(), llm, "run_long", script_text="答辩稿", force=True))
    assert len(llm.prompts) >= 2, "长转写应拆成多块分别请大模型整理"
    assert out["llm_used"] is True
    assert out["chunks"] == len(llm.prompts)
    assert out["algorithm"] == "llm_chunked_correction_with_script_and_terms"
    assert len(out["questions"]) == len(llm.prompts)
    assert len(out["presentation"]) == len(llm.prompts)
    assert "第1块摘要" in out["summary"]
    # 再次生成（非 force）直接复用缓存，不再调用大模型
    again = asyncio.run(defense_minutes.generate_minutes(StubOffline(), llm, "run_long", force=False))
    assert again.get("reused") is True
    assert len(llm.prompts) == out["chunks"]


def test_defense_minutes_split_segments_helper():
    segs = [{"text": "字" * 100} for _ in range(30)]
    chunks = defense_minutes.split_segments_for_chunks(segs, limit=500)
    assert len(chunks) >= 2
    assert sum(len(c) for c in chunks) == 30
    assert defense_minutes.split_segments_for_chunks(segs[:1], limit=500) == [segs[:1]]
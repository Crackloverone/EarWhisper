"""v1.1.0 优化项回归测试：音素匹配、热词编码、多语分段、声纹自适应、提示模式与延迟指标。"""
import time

import numpy as np

from backend.aligner import ScriptAligner
from backend.asr import encode_hotwords
from backend.phonetics import lexicon_size, phoneme_similarity, word_phonemes, word_similarity
from backend.script_model import build_script
from backend.session import CoachSession
from backend.speaker import SpeakerGate
from backend.tts import split_bilingual_segments
from conftest import DummyEngine, DummyLLM, DummyTTS, cue_norm, make_harness, run


# ------------------------------------------------------------------ 音素匹配
def test_english_phoneme_lexicon_and_similarity():
    assert lexicon_size() > 1000
    assert word_phonemes("teleprompting")
    assert word_similarity("teleprompting", "teleprompting") == 1.0
    # 拼写不同但音近的 ASR 误识别，音素相似度应明显高于纯拼写
    assert word_similarity("alignment", "alignmint") >= 0.8
    assert phoneme_similarity(word_phonemes("system"), word_phonemes("sistem")) >= 0.6


def test_aligner_phonetic_fallback_advances_local_english():
    script = build_script(
        "Good morning everyone. Today I will present my teleprompting system. "
        "It aligns speech in real time and keeps latency low."
    )
    aligner = ScriptAligner(script)
    aligner.update("good morning everyone")
    pos = aligner.pos
    assert pos > 0
    # 模拟 ASR 音近但拼写变形的转写，字面匹配失败时由词级音素兜底推进
    res = aligner._phonetic_fallback("today i will present my teleprompting sistem", pos)
    assert res is not None
    assert res["method"] == "phonetic"
    assert res["new_pos"] > pos


# ------------------------------------------------------------------ 热词解码编码
def test_encode_hotwords_uses_plain_ascii_subwords(tmp_path):
    tok = tmp_path / "tokens.txt"
    lines = ["TE 1", "LE 2", "P 3", "ROMPT 4", "ING 5", "中 6", "文 7", "▁THE 8"]
    tok.write_text("\n".join(lines), encoding="utf-8")
    out = encode_hotwords(["teleprompting", "中文", "THE"], str(tok))
    assert "TE LE" in out and "P ROMPT ING" in out
    assert "中 文" in out
    # ▁ 前缀的子词不得进入 hotwords，否则 sherpa-onnx 会整条跳过
    assert "▁" not in out
    assert " / " in out


# ------------------------------------------------------------------ 句内中英混读分段
def test_split_bilingual_segments():
    segs = split_bilingual_segments("我的课题是 MediaPipe 姿态识别系统。")
    assert segs is not None
    assert [lang for lang, _ in segs] == ["zh", "en", "zh"]
    assert "MediaPipe" in segs[1][1]
    assert split_bilingual_segments("这是一句纯中文演讲。") is None
    assert split_bilingual_segments("This is a pure English sentence.") is None


# ------------------------------------------------------------------ 声纹语言自适应与重新记忆
class _Embedder:
    available = True

    def embed(self, samples):
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return None
        return np.array([1.0, 0.0], dtype=np.float32)

    def status(self):
        return {"enabled": True, "available": True}


def test_speaker_language_adaptive_and_remember():
    gate = SpeakerGate(_Embedder(), threshold=0.36, enroll_seconds=0.4, probe_seconds=0.3)
    assert abs(gate.threshold - 0.36) < 1e-6
    gate.set_language("en")
    assert gate.adaptive is True
    assert abs(gate.threshold - 0.36 * 0.86) < 1e-3
    gate.set_language("zh")
    assert gate.adaptive is False
    assert abs(gate.threshold - 0.36) < 1e-6

    user = np.full(800, 0.05, dtype=np.float32)
    for _ in range(10):
        gate.feed(user, True)
    assert gate.enrolled
    gate.remember()
    assert gate.enrolled is False
    assert gate.status == "enrolling"
    st = gate.state_dict()
    assert "adaptive" in st and "base_threshold" in st and "language" in st


# ------------------------------------------------------------------ 提示模式与延迟指标
def test_hint_modes_word_by_word_and_adaptive(harness_factory):
    async def scene():
        h = harness_factory(config={"threshold": 1.2, "repeat_limit": 2, "hint_mode": "word_by_word",
                                    "whisper_enabled": True})
        s = h.session
        await s.start()
        gen = s.whisper_generation
        anchor_t = s.last_progress_at
        before = len(h.of("whisper"))
        await s._generate_whisper(gen, 0, anchor_t, 1.2, 0, time.monotonic(), 0)
        ws = h.of("whisper")[before:]
        assert ws, "应生成一条耳语"
        w = ws[-1]
        assert w["hint_mode"] == "word_by_word"
        assert w["hint_units"] == 2
        assert w["provider"] == "script"

        s.config["hint_mode"] = "adaptive"
        s._speech_rate_ema = 20.0  # 快语速 -> 提示更长
        fast = s._adaptive_hint_units(10)
        s._speech_rate_ema = 1.5   # 慢语速 -> 提示更短
        slow = s._adaptive_hint_units(10)
        assert 4 <= slow < fast <= 30

        s.config["hint_mode"] = "next_words"
        s.config["hint_chars"] = 3
        before = len(h.of("whisper"))
        await s._generate_whisper(s.whisper_generation, 0, s.last_progress_at, 1.2, 0, time.monotonic(), 0)
        w2 = h.of("whisper")[before:][-1]
        assert w2["hint_mode"] == "next_words"
        assert w2["provider"] == "script"

    run(scene())


def test_latency_stats_snapshot_and_remember_speaker():
    async def scene():
        h = make_harness(config={"threshold": 1.2})
        try:
            s = h.session
            snap = s._stats_snapshot(time.monotonic())
            for key in ("last_asr_ms", "avg_align_ms", "last_e2e_ms", "last_play_ms",
                        "cpu_percent", "alt_decodes", "phonetic_matches", "speaker_borderline"):
                assert key in snap
            s.last_whisper = {"id": "w-1", "emitted_at": int(time.time() * 1000)}
            await s.record_playback("w-1", 123)
            assert s.stats["play_ms"][-1] == 123
            assert s.last_whisper["played_ms"] == 123
            assert s._stats_snapshot(time.monotonic())["last_play_ms"] == 123
        finally:
            h.session.close()

    run(scene())
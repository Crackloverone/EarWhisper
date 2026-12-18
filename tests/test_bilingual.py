"""中英双语演讲稿支持：语言检测、切句、对齐、提示词、TTS 清理与会话路由。"""
from __future__ import annotations

from backend.aligner import ScriptAligner
from backend.lang import (
    char_count_equal_weight,
    detect_script_language,
    detect_text_language,
    is_english_dominant,
)
from backend.llm import clean_raw_hint, is_grounded
from backend.script_model import SAMPLE_SCRIPTS, build_script
from backend.session import CoachSession
from backend.tts import sanitize_tts_text, prepare_english_tts_text


ENGLISH_TEXT = (
    "Good morning everyone.\n\n"
    "Today I will present our project on real-time teleprompting.\n\n"
    "Our system listens to the speaker and only whispers the next sentence when they pause.\n\n"
    "It aligns the transcript with the script in real time.\n\n"
    "Thank you for listening."
)


def _english_script(text: str = ENGLISH_TEXT):
    return build_script(text, title="English Test", scene="答辩")


def test_language_detection_zh_en_mixed():
    assert detect_script_language("各位老师好，我是今天的答辩人。") == "zh"
    assert detect_script_language("Good morning everyone. Today I will present our project.") == "en"
    assert detect_script_language(
        "各位老师好。Good morning professors, and thank you for being here today."
    ) == "mixed"
    assert detect_text_language("我们使用 AI 辅助提词。") == "zh"
    assert detect_text_language("Our system aligns the transcript in real time.") == "en"
    assert is_english_dominant("Our system listens to the speaker.")
    assert not is_english_dominant("我们的 system 在后台运行")
    assert char_count_equal_weight("中文") == 2.0
    assert char_count_equal_weight("hello") == 1.6


def test_bilingual_sample_builds_both_languages():
    item = next(s for s in SAMPLE_SCRIPTS if s["id"] == "sample-bilingual")
    script = build_script(item["text"], title=item["title"], scene=item["scene"], script_id=item["id"])
    assert script.language == "mixed"
    assert script.language == "mixed" and script.meta_dict()["language"] == "mixed"
    langs = {detect_text_language(c.text) for c in script.cues}
    assert "zh" in langs and "en" in langs
    # 每一句都不应该超过英文 96 字符上限（按等权归一长度）
    assert all(len(c.norm) <= 96 for c in script.cues)
    assert script.estimated_seconds > 0


def test_english_sentence_split_handles_abbreviations_and_decimals():
    text = "Dr. Smith paid 3.14 dollars for the tool. It works well, e.g. on a laptop! Really?"
    script = build_script(text, title="Abbrev", scene="自定义")
    texts = [c.text for c in script.cues]
    assert texts[0].startswith("Dr. Smith paid 3.14 dollars")
    assert any("e.g." in t for t in texts)
    assert len(texts) == 3
    assert script.language == "en"


def test_english_long_sentence_splits_within_limit():
    long_en = (
        "Our system continuously listens to the speaker, aligns the transcript with the script in real time, "
        "and whispers only the next short sentence when the speaker pauses for more than two seconds."
    )
    script = build_script(long_en, title="Long", scene="自定义")
    assert script.language == "en"
    assert len(script.cues) >= 2
    assert all(len(c.norm) <= 96 for c in script.cues)


def test_english_stage_direction_is_removed():
    script = build_script("Hello everyone (pause) and welcome. Thank you.", title="Stage", scene="自定义")
    assert "(pause)" not in " ".join(c.text for c in script.cues)
    assert "pause" not in script.norm


def test_english_aligner_progress_and_skip_confirmation():
    s = _english_script()
    a = ScriptAligner(s)
    r = a.update("Good morning everyone")
    assert r.cue_index == 1 and r.pos == 19
    r = a.update("Today I will present our project on real time telepromting")  # 空格/拼写误差
    assert r.cue_index == 2 and r.pos >= 65
    r = a.update("Our system listens to the speaker and only whispers the next sentence when they pause")
    assert r.cue_index == 3 and r.pos == 140


def test_english_far_jump_from_similar_phrase_requires_confirmation():
    text = (
        "Good morning everyone and welcome to our final presentation.\n"
        "First I will introduce the background of this project.\n"
        "The system is designed for speakers who need gentle prompts.\n"
        "It runs fully offline and keeps every audio sample on this machine.\n"
        "We evaluated latency and accuracy under realistic classroom noise.\n"
        "Next we compare the baseline method with our improved pipeline.\n"
        "Then we show the live demo on a regular laptop.\n"
        "The system listens to the speaker and only whispers when they pause.\n"
        "The system also ignores other voices with speaker verification.\n"
        "Finally we summarize the results and future work."
    )
    s = build_script(text, title="Far Jump", scene="自定义")
    a = ScriptAligner(s)
    a.update("Good morning everyone and welcome to our final presentation")
    a.update("First I will introduce the background of this project")
    # 只说了一次与 70% 处相似的短语：不能立刻跳过 20%–70% 的未读内容
    r = a.update("The system listens to the speaker")
    assert r.cue_index == 2
    assert r.pending_jump or r.pos < 200
    # 讲者回到当前句继续正确念：仍在当前段附近，没有被拉去 70% 处
    r = a.update("The system is designed for speakers who need gentle prompts")
    assert r.cue_index == 3 and r.pos < 200


def test_english_llm_clean_and_grounding():
    source = "Our system listens to the speaker and only whispers the next sentence when they pause."
    hint = clean_raw_hint(
        "Hint: Our system listens to the speaker and only whispers the next sentence. Extra explanation.",
        english=True,
    )
    assert hint == "Our system listens to the speaker and only whispers the next sentence."
    assert is_grounded(hint, source)
    assert not is_grounded("listens to the speaker and only whispers the next sentence.", source)
    # 以 Next 开头的原稿不能被前缀清理误删
    assert clean_raw_hint("Next generation models are fast.", english=True) == "Next generation models are fast."
    assert is_grounded("Next generation models are fast.", "Next generation models are fast and local.")
    long_hint = clean_raw_hint(
        "This is a deliberately long English prompt that should be truncated at a word boundary before it becomes too long for the earpiece.",
        english=True,
    )
    assert len(long_hint) <= 84 and not long_hint.endswith(" ")


def test_tts_sanitize_preserves_english_spacing_and_punctuation():
    assert sanitize_tts_text("Good morning everyone.") == "Good morning everyone."
    assert sanitize_tts_text("Hello, world! How are you?") == "Hello, world! How are you?"
    assert sanitize_tts_text("Today I will present our project") == "Today I will present our project."
    assert sanitize_tts_text("你好，世界") == "你好，世界。"
    # OOV 长词与全大写缩写走词典拆分，避免 sherpa-onnx 2.x 直接跳过
    assert prepare_english_tts_text("Today I will present real-time teleprompting.") == (
        "Today I will present real-time tele prompting."
    )
    assert prepare_english_tts_text("Our ASR pipeline.") == "Our A S R pipeline."
    # 数字/货币/百分比/符号展开成口播词，TTS 与对齐器共用
    assert prepare_english_tts_text("The project costs $500 and improves accuracy by 20%.") == (
        "The project costs five hundred dollars and improves accuracy by twenty percent."
    )
    assert prepare_english_tts_text("The model uses C++ and runs at 30 FPS on a $200 GPU.") == (
        "The model uses C plus plus and runs at thirty F P S on a two hundred dollars G P U."
    )
    assert prepare_english_tts_text("Profit rose from $1,200 to $3,500, up 15%.") == (
        "Profit rose from one thousand two hundred dollars to three thousand five hundred dollars, up fifteen percent."
    )


def test_english_symbols_and_numbers_align_with_spoken_words():
    text = (
        "The project costs $500 and improves accuracy by 20%.\n\n"
        "The model uses C++ and runs at 30 FPS on a $200 GPU.\n\n"
        "Profit rose from $1,200 to $3,500, up 15%."
    )
    script = build_script(text, title="Numbers", scene="自定义")
    assert script.language == "en"
    assert "fivehundreddollars" in script.norm
    assert "twentypercent" in script.norm
    assert "cplusplus" in script.norm
    assert "thirtyfps" in script.norm
    # 符号展开后仍能把已讲进度映射回原文（剩余提示里还应包含 $500）
    from backend.script_model import normalize_for_script
    consumed = len(normalize_for_script("The project costs ", "en")) + 2
    assert "$500" in script.remaining_text(0, consumed)
    a = ScriptAligner(script)
    r = a.update("The project costs five hundred dollars and improves accuracy by twenty percent")
    assert r.cue_index == 1 and r.pos >= 45
    r = a.update(
        "The project costs five hundred dollars and improves accuracy by twenty percent "
        "The model uses C plus plus and runs at thirty FPS on a two hundred dollars GPU"
    )
    assert r.cue_index == 2 and r.pos >= 100
    r = a.update(
        "The model uses C plus plus and runs at thirty FPS on a two hundred dollars GPU "
        "Profit rose from one thousand two hundred dollars to three thousand five hundred dollars up fifteen percent"
    )
    assert r.pos >= 180


def test_english_far_jump_blocked_when_local_and_far_sections_are_similar():
    """20% 处内容与 70% 处相似时，实时连续 partial 不能把光标拉到 70%。"""
    filler = " ".join(
        f"Section {i} describes a unique implementation detail for module number {i}." for i in range(1, 18)
    )
    shared = "Our system listens to the speaker and only whispers the next sentence when they pause."
    text = (
        "Good morning everyone and welcome to the final project presentation.\n\n"
        f"{shared}\n\n"
        f"{filler}\n\n"
        f"{shared}\n\n"
        "Thank you for listening and I am happy to answer your questions."
    )
    s = build_script(text, title="Similar Sections", scene="自定义")
    early_cues = [c for c in s.cues if "whispers the next sentence" in c.text]
    assert len(early_cues) >= 2
    early_idx, late_idx = early_cues[0].index, early_cues[-1].index
    assert late_idx > early_idx + 4
    a = ScriptAligner(s)
    a.seek_cue(early_idx)
    start_pos = a.pos
    # 模拟演讲时 partial 逐词增长（包括 ASR 小误差）
    words = shared.split()
    partials = []
    for i in range(3, len(words) + 1):
        partials.append(" ".join(words[:i]))
    partials += [shared, shared]  # 同一 partial 即使重复刷新也不能当作第二次远跳确认
    for p in partials:
        r = a.update(p)
        assert r.cue_index <= early_idx + 1
        assert r.pos < start_pos + 220
    assert r.cue_index <= early_idx + 1


class _LangEngine:
    class _Info:
        asr_ready = True
        asr_model = "dummy"
        asr_type = "none"
        vad_ready = False
        final_ready = False
        error = ""

        def to_dict(self):
            return {"asr_ready": True, "asr_model": "dummy", "asr_type": "none", "vad_ready": False,
                    "bilingual_ready": True, "bilingual_model": "dummy", "bilingual_type": "transducer",
                    "error": ""}

    vad = None
    info = _Info()

    def __init__(self):
        self.langs: list[str] = []

    def new_stream(self, lang="zh"):
        self.langs.append(lang)
        return object()

    def reset_stream(self, stream, lang="zh"):
        self.langs.append(lang)

    def accept_and_decode(self, stream, samples, lang="zh"):
        self.langs.append(lang)
        return "", False

    def refine(self, audio, fallback="", lang="zh"):
        self.langs.append(lang)
        return fallback


class _VoiceTTS:
    available = True
    voices = ["xiaoya", "xiaoyu", "en_lessac"]

    def path_for(self, text, voice="xiaoya", speed=0):
        return None

    def cache_key(self, text, voice="xiaoya", speed=0):
        return "k"

    def url_for(self, text, voice="xiaoya", speed=0):
        return None

    def supports_speculative(self, voice):
        return voice in ("xiaoya", "en_lessac")


class _DummyLLM:
    def status(self):
        return {}


def test_session_routes_english_script_to_bilingual_asr_and_voice():
    from backend.lang import detect_script_language
    assert detect_script_language(ENGLISH_TEXT) == "en"
    script = _english_script()
    eng = _LangEngine()
    tts = _VoiceTTS()
    session = CoachSession(script, lambda m: None, eng, tts, _DummyLLM(), config={"voice": "xiaoya"})
    try:
        assert session.script_language == "en"
        assert session.asr_lang == "bilingual"
        stream = session._new_engine_stream()
        assert stream is not None
        session._engine_accept(b"x")
        session._engine_reset_stream()
        assert "bilingual" in eng.langs and "zh" not in eng.langs
        assert session._voice_for_text("Good morning everyone.") == "en_lessac"
        assert session._voice_for_text("各位老师好，今天汇报。") == "xiaoya"
    finally:
        session.close()


def test_session_keeps_chinese_script_on_zh_asr():
    chinese = build_script("各位老师好，我是今天的答辩人。下面开始汇报。", title="中文", scene="答辩")
    eng = _LangEngine()
    session = CoachSession(chinese, lambda m: None, eng, _VoiceTTS(), _DummyLLM(), config={"voice": "xiaoya"})
    try:
        assert session.script_language == "zh"
        assert session.asr_lang == "zh"
        session._new_engine_stream()
        assert eng.langs == ["zh"]
        assert session._voice_for_text("各位老师好。") == "xiaoya"
    finally:
        session.close()
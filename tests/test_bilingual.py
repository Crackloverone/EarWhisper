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


def test_english_reads_third_part_after_skipping_rest_of_second_part():
    """真实场景：系统停在第二部分，用户已经读到第三部分，要尽快跟随到第三部分。"""
    part1 = "Good morning professors and welcome to my presentation."
    part2 = [
        "In the background section we explain why online presentations are now a daily routine for students and engineers.",
        "Many speakers still watch a screen instead of looking at the audience during the whole talk.",
        "This makes the presentation feel distant and unnatural, so we decided to build a better tool.",
        "Existing teleprompters also require special hardware and careful scrolling by an assistant.",
        "Some mobile applications use voice recognition but they often confuse similar words and lose track of the current sentence.",
        "Therefore the second part of this talk describes the system design in detail and explains each module.",
        "Our system captures audio from a microphone continuously and transcribes it in real time on a laptop.",
        "It then aligns the recognized text with the script using a robust fuzzy matcher that tolerates small errors.",
        "When the speaker stops speaking for a moment, the system reads a short prompt into the earphone.",
        "The prompt is synthesized offline and stays under one second so that the speaker can continue naturally.",
    ]
    part3 = [
        "The third part presents our evaluation results and the lessons we learned from the study.",
        "We tested the prototype on twenty volunteers in a quiet classroom at our university.",
        "The average response latency was around one second across all participants and all scripts.",
        "The alignment accuracy remained stable even when the speaker made small mistakes or repeated a phrase.",
    ]
    script = build_script(
        part1 + "\n\n" + " ".join(part2) + "\n\n" + " ".join(part3),
        title="Three Parts", scene="答辩",
    )
    third_start_cue = next(c.index for c in script.cues if c.text.startswith("The third part"))
    assert script.cues[third_start_cue].char_start - script.cue_end(1) > 400
    a = ScriptAligner(script)
    a.update(part1)
    a.update(part2[0])
    stuck_pos = a.pos
    assert script.cue_index_at(stuck_pos) < third_start_cue
    # 用户直接开始念第三部分，逐词增长的 partial 应在第一句内就跟到第三部分
    words = part3[0].split()
    for i in range(1, len(words) + 1):
        r = a.update(" ".join(words[:i]))
    assert r.cue_index >= third_start_cue, f"读到第三部分仍停留在第 {r.cue_index} 句 (pos={r.pos})"
    assert r.pos > script.cues[third_start_cue].char_start
    # 后续第三部分各句持续正常前进，不再退回第二部分
    for sent in part3[1:]:
        for i in range(1, len(sent.split()) + 1):
            r = a.update(" ".join(sent.split()[:i]))
        assert r.cue_index >= third_start_cue + 1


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

def test_english_hotwords_context_correction_keeps_common_words():
    from backend.hotwords import HotwordBias
    text = (
        "Good morning professors and welcome to my presentation. "
        "Today I will introduce our real time teleprompting system. "
        "The system listens to the speaker continuously and aligns the transcript with the script using a robust fuzzy matcher. "
        "When the speaker pauses for more than two seconds, it whispers a short prompt through the earpiece."
    )
    bias = HotwordBias(build_script(text, title="Hotwords", scene="答辩"))
    cases = [
        ("good morning professors and welcome to my preentation",
         "good morning professors and welcome to my presentation"),
        ("the system listens to the speaker continuously and lines the transcript with the script using a robust fuzzy matter",
         "the system listens to the speaker continuously and lines the transcript with the script using a robust fuzzy matcher"),
        ("when the speaker pases for more than two seconds it whisper is a short promp through the eairpiece",
         "when the speaker pauses for more than two seconds it whispers a short prompt through the earpiece"),
        ("welcome to my presentation and one second", "welcome to my presentation and one second"),
        ("today i will introduce our real time teleprompting system", "today i will introduce our real time teleprompting system"),
    ]
    for raw, expected in cases:
        out = bias.correct(raw, pos=0)
        assert out.lower() == expected.lower(), f"{raw!r} -> {out!r}"


def test_session_ensemble_picks_candidate_closer_to_script():
    script = _english_script()
    eng = _LangEngine()
    session = CoachSession(script, lambda m: None, eng, _VoiceTTS(), _DummyLLM(), config={"voice": "xiaoya"})
    try:
        session.aligner.pos = 0
        session._ensemble_source = "primary"
        # 主引擎听到错误词，第二路更贴近稿本时应选第二路
        primary = "good morning everyone today I will present our project"
        alt = "good morning everyone today I will present our project on real time teleprompting"
        chosen = session._select_ensemble(primary, alt)
        assert "teleprompting" in chosen
        assert session._ensemble_source == "alt"
        # 第二路突然变差时能切回主引擎（不会卡死在某一路）
        session.aligner.pos = 0
        chosen2 = session._select_ensemble(
            "good morning everyone today I will present our project",
            "good marning nonsense words that do not match",
        )
        assert "present our project" in chosen2
        assert session._ensemble_source == "primary"
    finally:
        session.close()


def test_session_accepts_alt_engine_stream_without_breaking():
    class _AltEngine(_LangEngine):
        def __init__(self):
            super().__init__()
            self.alt_calls = 0

        def new_alt_stream(self):
            return object()

        def accept_and_decode_alt(self, stream, samples):
            self.alt_calls += 1
            return "good morning everyone"

        def reset_stream_alt(self, stream):
            self.alt_calls += 10

    eng = _AltEngine()
    session = CoachSession(_english_script(), lambda m: None, eng, _VoiceTTS(), _DummyLLM(), config={"voice": "xiaoya"})
    try:
        session.asr_stream_alt = session._new_alt_engine_stream()
        assert session.asr_stream_alt is not None
        assert session._engine_accept_alt(None) == "good morning everyone"
        session._engine_reset_stream()
        assert eng.alt_calls >= 11
    finally:
        session.close()


def test_english_progress_never_moves_backward_on_noise_or_repeated_old_cue():
    """英文稿读到 25% 后，ASR partial 改写/旧句残留/噪声都不能把进度拉回 20%。"""
    cues = [
        "Good morning professors and welcome to my presentation.",
        "Today I will introduce our real time teleprompting system for speakers.",
        "The system listens to the speaker and aligns every sentence with the script.",
        "Existing teleprompters require special hardware and constant manual scrolling.",
        "Some mobile applications use speech recognition but often lose the current sentence.",
        "Our project is designed to run fully offline on an ordinary laptop.",
        "We capture audio from a microphone and transcribe it continuously in real time.",
        "The transcript is compared with the script using a fuzzy word matcher.",
        "When the speaker pauses for more than two seconds the system gives a short hint.",
        "The hint is played through an earpiece and stays below one second.",
        "In the second part we explain the system architecture and each module.",
        "The front end displays the current sentence and highlights the next words.",
        "The back end receives audio chunks and performs alignment in a worker thread.",
        "Speaker verification ignores other voices that appear during the talk.",
        "Hotword correction restores technical terms that are common in academic talks.",
        "The third part presents the evaluation results from twenty volunteers.",
        "We tested the prototype in a quiet classroom at the university.",
        "The average response latency was around one second for every participant.",
        "Alignment accuracy remained stable when the speaker repeated a phrase.",
        "Finally we summarize the results and discuss future improvements.",
    ]
    script = build_script("\n\n".join(cues), title="Monotonic", scene="答辩")
    a = ScriptAligner(script)
    committed = ""
    for c in script.cues[:6]:
        words = c.text.split()
        for k in range(1, len(words) + 1):
            a.update((committed + " " + " ".join(words[:k])).strip())
        committed = (committed + " " + c.text).strip()
    peak = a.pos
    assert peak / script.total_chars >= 0.20
    old_tail = script.cues[4].text + " " + script.cues[5].text
    probes = [
        committed + " we capture audio from a microphone",
        committed + " we capture audio from a mike and transcribe it continuous in real time",
        committed + " we capture audio from a microphone and transcribe it continuously in real time and the the",
        old_tail,
        script.cues[5].text,
        "we capture audio " + old_tail + " the the the",
    ]
    for probe in probes:
        r = a.update(probe)
        assert r.pos >= peak, f"read progress went backwards: {peak} -> {r.pos} on {probe[-60:]!r}"
        assert r.delta >= 0


def test_english_speaker_reject_keeps_aligned_progress():
    import asyncio
    eng = _LangEngine()
    session = CoachSession(_english_script(), lambda m: None, eng, _VoiceTTS(), _DummyLLM(), config={"voice": "xiaoya"})
    try:
        session.aligner.seek_cue(3)
        peak = session.aligner.pos
        session.partial = "our system listens"
        asyncio.run(session._handle_speaker_rejected(0.12))
        assert session.aligner.pos == peak
        assert session.partial == ""
    finally:
        session.close()


def test_english_phonetic_fallback_triggers_when_literal_candidates_empty():
    """英文 ASR 重度拼写偏差导致字面候选为空时，词级音素兜底应能保守推进。"""
    script = build_script(
        "Cough rough tough knight write phone research.",
        title="PhoneticFallback",
        scene="答辩",
    )
    a = ScriptAligner(script)
    # 逐词高度同音但字面拼写偏差极大（字符 DP 无候选），必须靠词级音素兜底推进
    r = a.update("koff ruff tuff nite")
    assert r.changed is True
    assert r.pos > 0
    assert r.method == "phonetic"

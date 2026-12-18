"""语言检测：区分中文稿、英文稿和中英双语稿。

用于：
- 选择中文流式 ASR 或中英双语流式 ASR；
- 决定 cue 长度（英文按字符更长，需要更宽的软切分上限）；
- 决定英文提词是否保留空格、TTS 音色和 LLM 提示词语言。
"""
from __future__ import annotations

import re

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def language_stats(text: str) -> dict:
    raw = text or ""
    cjk = len(_CJK_RE.findall(raw))
    latin = len(_LATIN_RE.findall(raw))
    words = len(_LATIN_WORD_RE.findall(raw))
    return {"cjk": cjk, "latin": latin, "words": words, "total": cjk + latin}


def detect_script_language(text: str) -> str:
    """稿本级语言检测，返回 zh / en / mixed。

    中文稿里夹几个英文术语（MediaPipe、BGR）仍判为 zh；
    只有英文内容达到一定比例才算 mixed 或 en。
    """
    st = language_stats(text)
    cjk, latin = st["cjk"], st["latin"]
    if cjk == 0 and latin == 0:
        return "zh"
    if cjk == 0:
        return "en"
    if latin == 0:
        return "zh"
    total = cjk + latin
    latin_ratio = latin / total
    if latin_ratio < 0.08 or latin < 24:
        return "zh"
    if cjk / total < 0.08:
        return "en"
    return "mixed"


def detect_text_language(text: str) -> str:
    """句/短文本级语言检测，用于逐句选择 TTS 音色、提示词和清理规则。"""
    st = language_stats(text)
    cjk, latin = st["cjk"], st["latin"]
    if cjk == 0 and latin == 0:
        return "zh"
    if cjk == 0:
        return "en"
    if latin == 0:
        return "zh"
    # 一个英文单词大致对应 2–3 个汉字的信息量
    en_equiv = st["words"] * 2.5
    total = cjk + en_equiv
    # 中文句子里夹一个英文术语（如“使用 AI 辅助”）仍按中文句处理
    if en_equiv / total < 0.35:
        return "zh"
    if cjk / total < 0.18:
        return "en"
    return "mixed"


def is_english_dominant(text: str) -> bool:
    """句级判断是否应以英文方式处理（保留空格、英文音色/提示词）。"""
    st = language_stats(text)
    cjk, latin = st["cjk"], st["latin"]
    if latin == 0:
        return False
    if cjk == 0:
        return True
    return latin >= cjk * 1.6 and latin >= 8


def char_count_equal_weight(text: str) -> float:
    """按口播时长估算用的等权字符数：中文 1 字，英文约 0.32 字/字母。"""
    st = language_stats(text)
    return st["cjk"] + st["latin"] * 0.32
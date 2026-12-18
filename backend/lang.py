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


# ------------------------------------------------------------------ 英文口语化展开
# 英文 ASR 听到的是 "five hundred dollars / twenty percent / c plus plus"，
# 而稿本里写的是 "$500 / 20% / C++"；TTS 的英文 Piper 词典同样不收录数字与符号。
# 下面这组函数把稿本/转写双方统一展开为英文口播词，供对齐与 TTS 共用。
_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = ["", "thousand", "million", "billion", "trillion"]
_CURRENCY_WORDS = {
    "$": ("dollar", "dollars"),
    "€": ("euro", "euros"),
    "£": ("pound", "pounds"),
    "¥": ("yuan", "yuan"),
    "￥": ("yuan", "yuan"),
}


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rest = divmod(n, 10)
        return _TENS[tens] + ((" " + _ONES[rest]) if rest else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + ((" " + _int_to_words(rest)) if rest else "")
    parts: list[str] = []
    group = 0
    while n > 0 and group < len(_SCALES):
        n, rest = divmod(n, 1000)
        if rest:
            parts.append(_int_to_words(rest) + ((" " + _SCALES[group]) if _SCALES[group] else ""))
        group += 1
    if n > 0:
        parts.append(_int_to_words(n))
    return " ".join(reversed(parts))


def _number_to_words(token: str) -> str:
    token = token.replace(",", "").strip()
    if not token:
        return ""
    try:
        if "." in token:
            whole, frac = token.split(".", 1)
            whole_words = _int_to_words(int(whole)) if whole else "zero"
            frac_words = " ".join(_ONES[int(ch)] if ch.isdigit() else "zero" for ch in frac)
            return f"{whole_words} point {frac_words}"
        return _int_to_words(int(token))
    except Exception:
        return token


def _ordinal_words(token: str) -> str:
    token = token.replace(",", "").strip()
    try:
        n = int(token)
    except Exception:
        return token
    words = _int_to_words(n).split()
    if not words:
        return token
    irregular = {
        "one": "first", "two": "second", "three": "third", "five": "fifth",
        "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
    }
    last = words[-1]
    if last in irregular:
        words[-1] = irregular[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_CURRENCY_RE = re.compile(r"([$€£¥￥])\s*(" + _NUM + r")(?![\d.])")
_PERCENT_RE = re.compile(r"(" + _NUM + r")\s*(?:%|％|percent\b|per\s+cent\b)", re.IGNORECASE)
_ORDINAL_RE = re.compile(r"(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(_NUM)
_HASH_NUM_RE = re.compile(r"#\s*(?=\d)")
_CJK_SPLIT_RE = re.compile(r"([\u4e00-\u9fff]+)")


def expand_english_spoken(text: str) -> str:
    """把英文中的货币、百分比、数字、常见符号展开为口播词（保持已是英文词的内容不变）。"""
    if not text:
        return ""
    s = text

    def _currency(match: re.Match) -> str:
        sym, num = match.group(1), match.group(2)
        words = _number_to_words(num)
        sing, plur = _CURRENCY_WORDS.get(sym, ("", ""))
        if not sing:
            return words
        try:
            is_one = abs(float(num.replace(",", "")) - 1.0) < 1e-9
        except Exception:
            is_one = False
        return f"{words} {sing if is_one else plur}"

    s = _CURRENCY_RE.sub(_currency, s)
    s = _PERCENT_RE.sub(lambda m: _number_to_words(m.group(1)) + " percent", s)
    s = _ORDINAL_RE.sub(lambda m: _ordinal_words(m.group(1)), s)
    s = _HASH_NUM_RE.sub("number ", s)
    s = _NUMBER_RE.sub(lambda m: _number_to_words(m.group(0)), s)
    # 常见符号/运算符（C++ → C plus plus）
    s = s.replace("++", " plus plus ").replace("+", " plus ")
    s = s.replace("&", " and ")
    s = s.replace("→", " to ").replace("->", " to ")
    s = s.replace("=", " equals ")
    s = s.replace("@", " at ")
    s = s.replace("×", " times ").replace("°", " degrees ")
    s = s.replace("#", " hash ")
    for sym, (sing, plur) in _CURRENCY_WORDS.items():
        if sym in s:
            s = s.replace(sym, f" {plur} ")
    s = s.replace("%", " percent ").replace("％", " percent ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def expand_english_segments(text: str) -> str:
    """中英混合文本只展开含英文字母的片段，避免把中文里的数字/百分比误展开成英文词。"""
    if not text:
        return ""
    parts = _CJK_SPLIT_RE.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        if part[0] and "\u4e00" <= part[0] <= "\u9fff":
            out.append(part)
        elif re.search(r"[A-Za-z]", part):
            out.append(expand_english_spoken(part))
        else:
            out.append(part)
    return "".join(out)
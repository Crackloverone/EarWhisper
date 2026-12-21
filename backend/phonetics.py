"""英文词级音素编码与音似度：用本地 Piper 英文发音词典（lexicon.txt）做模糊匹配。

用途：
- 纠错（hotwords）：ASR 把技术术语按发音拼错（teleprompting → tele prompting / telepromter）时按音素拉回稿本写法；
- 对齐（aligner）：英文词级音素兜底，改述/听错个别词时仍能局部推进，且严格限制在当前位置附近、只前进不回退。
"""
from __future__ import annotations

import difflib
import threading
from pathlib import Path
from typing import Optional

from .config import settings

_STRESS_MARKS = "ˈˌːˑ"
_LEXICON: Optional[dict[str, str]] = None
_LEXICON_FAILED = False
_LOCK = threading.Lock()


def _normalize_phones(raw: str) -> str:
    s = raw or ""
    for ch in _STRESS_MARKS:
        s = s.replace(ch, "")
    s = s.replace(" ", "")
    # 合并常见等价 IPA 符号，降低方言/音标细微差异带来的噪声
    s = (s.replace("ɹ", "r").replace("ɾ", "r").replace("ɚ", "ə").replace("ɝ", "ə")
         .replace("ᵻ", "i").replace("ɪ", "i").replace("ɡ", "g"))
    return s


def _lexicon_path() -> Path:
    return Path(settings.models_dir) / "vits-piper-en_US-lessac-medium" / "lexicon.txt"


_BUNDLED_WORDS_PATH = Path(__file__).resolve().parent / "resources" / "en_common_words.txt"
_BUNDLED_WORDS: Optional[frozenset[str]] = None
_BUNDLED_LOCK = threading.Lock()


def bundled_lexicon_words() -> frozenset[str]:
    """内置的常用英文词表（无需下载模型）：用于热词纠错保护与 TTS 生词拆分兜底。"""
    global _BUNDLED_WORDS
    if _BUNDLED_WORDS is not None:
        return _BUNDLED_WORDS
    with _BUNDLED_LOCK:
        if _BUNDLED_WORDS is not None:
            return _BUNDLED_WORDS
        words: set[str] = set()
        try:
            with _BUNDLED_WORDS_PATH.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    w = line.strip().lower()
                    if not w or w.startswith("#") or not w.isalpha():
                        continue
                    words.add(w)
        except Exception:
            words = set()
        _BUNDLED_WORDS = frozenset(words)
        return _BUNDLED_WORDS


def _load_lexicon() -> dict[str, str]:
    global _LEXICON, _LEXICON_FAILED
    if _LEXICON is not None or _LEXICON_FAILED:
        return _LEXICON or {}
    with _LOCK:
        if _LEXICON is not None or _LEXICON_FAILED:
            return _LEXICON or {}
        table: dict[str, str] = {}
        try:
            path = _lexicon_path()
            if path.exists():
                with path.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if not line or line.startswith("#") or "||" not in line:
                            continue
                        left, right = line.split("||", 1)
                        word = left.strip().lower()
                        if "(" in word:
                            word = word.split("(", 1)[0].strip()
                        if not word or " " in word:
                            continue
                        phones = _normalize_phones(right)
                        if phones:
                            table[word] = phones
        except Exception:
            table = {}
        # 没下载模型词典时退回内置常用词表（用保守发音骨架补音素），保证音素匹配/热词保护仍可用
        if len(table) < 1000:
            for word in bundled_lexicon_words():
                if word not in table:
                    code = _heuristic_code(word)
                    if code:
                        table[word] = code
        _LEXICON = table
        _PHONE_CACHE.clear()
        if not table:
            _LEXICON_FAILED = True
    return _LEXICON or {}


def _heuristic_code(word: str) -> str:
    """未收录词的保守发音骨架：常见字母组合归一后去掉非首元音，保留辅音骨架。"""
    w = "".join(ch for ch in (word or "").lower() if ch.isalpha())
    if not w:
        return ""
    for a, b in (("ph", "f"), ("kn", "n"), ("wr", "r"), ("tion", "shn"), ("sion", "shn"),
                 ("ck", "k"), ("qu", "kw"), ("th", "0"), ("sh", "s"), ("ch", "c")):
        w = w.replace(a, b)
    out: list[str] = []
    vowels = set("aeiouy")
    for i, ch in enumerate(w):
        if ch in vowels and i > 0 and out and out[-1] not in ("0",):
            continue
        out.append(ch)
    return "".join(out)


_PHONE_CACHE: dict[str, str] = {}


def word_phonemes(word: str) -> str:
    """返回英文词的归一化音素串；词典未收录时退回发音骨架（不返回空串）。"""
    w = "".join(ch for ch in (word or "").lower() if ch.isalpha() or ch == "'")
    w = w.strip("'")
    if not w:
        return ""
    cached = _PHONE_CACHE.get(w)
    if cached is not None:
        return cached
    lex = _load_lexicon()
    code = lex.get(w)
    if code is None and w.endswith("'s"):
        code = lex.get(w[:-2])
    if code is None:
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) > len(suf) + 2 and w[:-len(suf)] in lex:
                code = lex[w[:-len(suf)]]
                break
    if not code:
        code = _heuristic_code(w)
    if len(_PHONE_CACHE) < 20000:
        _PHONE_CACHE[w] = code
    return code


def phoneme_similarity(a: str, b: str) -> float:
    pa, pb = word_phonemes(a), word_phonemes(b)
    if not pa or not pb:
        return 0.0
    if pa == pb:
        return 1.0
    return float(difflib.SequenceMatcher(None, pa, pb).ratio())


def word_similarity(a: str, b: str) -> float:
    """英文词相似度：拼写相似度与音素相似度取较大值（并保留拼写接近度作为参考）。"""
    la, lb = (a or "").lower(), (b or "").lower()
    if not la or not lb:
        return 0.0
    if la == lb:
        return 1.0
    char_ratio = float(difflib.SequenceMatcher(None, la, lb).ratio())
    ph_ratio = phoneme_similarity(la, lb)
    # 音素相同/极近时允许高于拼写相似度，但避免短词仅靠 1–2 个音素碰巧相似
    if min(len(la), len(lb)) <= 3:
        return max(char_ratio, ph_ratio * 0.9)
    return max(char_ratio, ph_ratio)


def lexicon_size() -> int:
    return len(_load_lexicon())
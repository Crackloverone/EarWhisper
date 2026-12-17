"""稿本热词偏置与同音纠错。

不重新训练模型，直接把当前演讲稿里的专业名词（英文术语 + 中文关键词）
作为会话级热词表：
- 英文术语：ASR 拼错/大小写不一致时按编辑距离拉回稿本写法；
- 中文术语：按拼音序列匹配，把同音/近音错字替换成稿本里的词。
识别器仍保持轻量贪心解码，不增加音频链路延迟。
"""
from __future__ import annotations

import difflib
import re
from collections import OrderedDict
from typing import Iterable

from .aligner import pinyin_of
from .script_model import ScriptModel

_EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#./-]{1,}")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOP_EN = {
    "the", "and", "for", "with", "from", "that", "this", "use", "using", "into",
    "are", "was", "were", "has", "have", "its", "not", "but", "can", "our", "you",
}


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


class HotwordBias:
    def __init__(self, script: ScriptModel, max_terms: int = 120):
        raw = script.raw_text or ""
        en_map: dict[str, str] = {}
        for tok in _EN_RE.findall(raw):
            t = tok.strip("./-")
            if len(t) < 2 or t.lower() in _STOP_EN:
                continue
            en_map.setdefault(t.lower(), t)
        # 稿本里出现过的英文术语全部保留（不受 topK 限制）
        self.en_map = en_map

        cn_terms: set[str] = set()
        cut_freq: dict[str, int] = {}
        try:
            import jieba
            jieba.setLogLevel(30)
            try:
                import jieba.analyse
                tags = jieba.analyse.extract_tags(
                    raw, topK=max_terms,
                    allowPOS=("n", "nr", "ns", "nt", "nz", "nw", "vn", "an", "eng", "l", "i", "j"),
                )
                for t in tags:
                    t = re.sub(r"[^\u4e00-\u9fff]", "", t or "")
                    if 2 <= len(t) <= 6:
                        cn_terms.add(t)
            except Exception:
                pass
            # 再补通用中文词（jieba 分词）并按出现频次保留，避免“阈值/滞回”这类
            # 短专业词被纯按长度排序挤掉
            for w in jieba.cut(raw):
                if 2 <= len(w) <= 5 and all(_is_cjk(c) for c in w):
                    cut_freq[w] = cut_freq.get(w, 0) + 1
            ranked = sorted(cut_freq.items(), key=lambda kv: (-kv[1], -len(kv[0])))
            # 按频次保留 jieba 分词得到的常用/专业词，保证“阈值、滞回”这类低频短词也在词表里
            for w, _f in ranked:
                if len(cn_terms) >= max(180, max_terms * 3):
                    break
                cn_terms.add(w)
        except Exception:
            pass
        # 过短的词容易误纠；保留 2-6 字
        self.cn_terms: list[tuple[str, tuple[str, ...]]] = []
        self._exact_terms: set[str] = set(cn_terms)
        for term in sorted(cn_terms, key=len, reverse=True):
            py = tuple(pinyin_of(c) for c in term)
            if all(py) and len(py) == len(term):
                self.cn_terms.append((term, py))
        self._by_len: dict[int, list[tuple[str, tuple[str, ...]]]] = {}
        for term, py in self.cn_terms:
            self._by_len.setdefault(len(term), []).append((term, py))
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._changed_cache: dict[str, tuple[str, bool]] = {}

    @property
    def term_count(self) -> int:
        return len(self.en_map) + len(self.cn_terms)

    def preview(self, limit: int = 12) -> list[str]:
        return [v for v in list(self.en_map.values())[:limit // 2]] + [t for t, _ in self.cn_terms[:limit // 2]]

    def correct(self, text: str) -> str:
        """返回偏置纠错后的文本；变化不大时保留原标点与空白。"""
        if not text:
            return text
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached
        out = self._correct_english(text)
        out = self._correct_chinese(out)
        self._cache[text] = out
        if len(self._cache) > 512:
            self._cache.popitem(last=False)
        return out

    def correct_with_flag(self, text: str) -> tuple[str, bool]:
        res = self.correct(text)
        return res, res != text

    # ---------- 英文术语纠错 ----------
    def _correct_english(self, text: str) -> str:
        if not self.en_map or not re.search(r"[A-Za-z]", text):
            return text
        keys = list(self.en_map.keys())

        # 先把被空格拆开的英文（如 “media pipe”，即使紧挨中文）合并回稿本写法
        spaced_re = re.compile(r"[A-Za-z][A-Za-z0-9+#./-]*(?:\s+[A-Za-z][A-Za-z0-9+#./-]*)+")

        def merge_spaced(m: re.Match) -> str:
            tok = m.group(0)
            low = re.sub(r"[\s./-]+", "", tok).lower()
            if low in self.en_map:
                return self.en_map[low]
            return tok

        out = spaced_re.sub(merge_spaced, text)

        def repl(m: re.Match) -> str:
            tok = m.group(0)
            low = tok.lower()
            if low in self.en_map:
                return self.en_map[low]
            if len(low) < 3:
                return tok
            cutoff = 0.86 if len(low) <= 5 else 0.78
            hit = difflib.get_close_matches(low, keys, n=1, cutoff=cutoff)
            if hit:
                return self.en_map[hit[0]]
            return tok

        return _EN_RE.sub(repl, out)

    # ---------- 中文同音术语纠错 ----------
    def _correct_chinese(self, text: str) -> str:
        if not self._by_len or not _CJK_RE.search(text):
            return text

        def repl_run(m: re.Match) -> str:
            run = m.group(0)
            chars = list(run)
            pys = [pinyin_of(c) for c in chars]
            n = len(chars)
            i = 0
            while i < n:
                matched = False
                for L in sorted(self._by_len.keys(), reverse=True):
                    if i + L > n:
                        continue
                    win_chars = chars[i:i + L]
                    win_py = pys[i:i + L]
                    if any(p == "" for p in win_py):
                        continue
                    for term, term_py in self._by_len[L]:
                        if tuple(win_py) != term_py:
                            continue
                        if "".join(win_chars) == term:
                            i += L
                            matched = True
                            break
                        # 至少有一个字完全一致，或长度 >= 3 的同音串，才替换；
                        # 不做两字纯同音替换，避免把“四十/实时”这类常见词误改
                        same = sum(1 for a, b in zip(win_chars, term) if a == b)
                        if same >= 1 or L >= 3:
                            chars[i:i + L] = list(term)
                            i += L
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    i += 1
            return "".join(chars)

        return _CJK_RE.sub(repl_run, text)


_BIAS_CACHE: dict[tuple, HotwordBias] = {}


def build_hotword_bias(script: ScriptModel) -> HotwordBias:
    key = (getattr(script, "id", ""), getattr(script, "updated_at", 0), getattr(script, "total_chars", 0))
    cached = _BIAS_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        bias = HotwordBias(script)
    except Exception:
        bias = HotwordBias(script, max_terms=0)
    if len(_BIAS_CACHE) > 8:
        _BIAS_CACHE.clear()
    _BIAS_CACHE[key] = bias
    return bias
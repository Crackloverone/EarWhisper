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
from typing import Iterable, Optional

from .aligner import pinyin_of
from .phonetics import phoneme_similarity
from .script_model import ScriptModel

_EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#./-]{1,}")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#]*(?:[-'][A-Za-z0-9]+)*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOP_EN = {
    "the", "and", "for", "with", "from", "that", "this", "use", "using", "into",
    "are", "was", "were", "has", "have", "its", "not", "but", "can", "our", "you",
}


_EN_LEXICON_WORDS: Optional[set[str]] = None


def _english_lexicon() -> set[str]:
    """用本地英文 Piper 发音词典做常用词判定：真实英文词不轻易改，只纠正非词/技术术语。"""
    global _EN_LEXICON_WORDS
    if _EN_LEXICON_WORDS is not None:
        return _EN_LEXICON_WORDS
    words: set[str] = set()
    try:
        from .config import ROOT_DIR
        path = ROOT_DIR / "models" / "vits-piper-en_US-lessac-medium" / "lexicon.txt"
        if path.exists():
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line or line.startswith("#") or "||" not in line:
                        continue
                    w = line.split("||", 1)[0].strip().lower()
                    if not w or " " in w:
                        continue
                    if "(" in w:
                        w = w.split("(", 1)[0]
                    if w:
                        words.add(w)
    except Exception:
        pass
    _EN_LEXICON_WORDS = words
    return words


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


class HotwordBias:
    def __init__(self, script: ScriptModel, max_terms: int = 120):
        self.script = script
        raw = script.raw_text or ""
        en_map: dict[str, str] = {}
        for tok in _EN_RE.findall(raw):
            t = tok.strip("./-")
            if len(t) < 2 or t.lower() in _STOP_EN:
                continue
            en_map.setdefault(t.lower(), t)
        # 稿本里出现过的英文术语全部保留（不受 topK 限制）
        self.en_map = en_map

        # 完整英文词表（含 the/our 等常见词）：用于区分“稿本里本来就有这个词”
        # 和“听错了/拼错了但稿本里根本没有”，避免把正确口语词乱改。
        self.en_all_map: dict[str, str] = {}
        for tok in _WORD_RE.findall(raw):
            low = tok.lower()
            if len(low) >= 2:
                self.en_all_map.setdefault(low, tok)
        self.en_all_set = set(self.en_all_map.keys())
        # 技术术语/长词作为跨句候选，防止术语在本句附近没出现时漏纠
        self.en_rare: dict[str, str] = {
            low: canon for low, canon in self.en_all_map.items()
            if len(low) >= 7 or any(ch.isupper() for ch in canon) or any(ch in "+#-" for ch in canon)
        }
        # 按句保存词表，用于“只在本句前后几句的稿本词里纠错”
        self._cue_words: list[dict[str, str]] = []
        for cue in (getattr(script, "cues", None) or []):
            m: dict[str, str] = {}
            for tok in _WORD_RE.findall(getattr(cue, "text", "") or ""):
                low = tok.lower()
                if len(low) >= 2:
                    m.setdefault(low, tok)
            self._cue_words.append(m)
        self._local_vocab_cache: dict[int, dict[str, str]] = {}
        self.custom_corrections: dict[str, str] = {}
        self._custom_boost_terms: list[str] = []
        self._en_lexicon = _english_lexicon()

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

    def decoder_terms(self, max_terms: int = 56) -> list[str]:
        """给 ASR 解码期热词偏置用的原词表：优先技术术语/英文专有词 + 稿本中文关键词。"""
        terms: list[str] = []
        seen: set[str] = set()

        def add(t: str) -> None:
            t = (t or "").strip()
            key = t.lower()
            if not t or key in seen or len(t) > 14:
                return
            seen.add(key)
            terms.append(t)

        # 英文：不在词典里、带大小写/符号、或较长的词优先（更可能是技术术语/专有名词）
        en_ranked: list[tuple[int, str]] = []
        for low, canon in self.en_rare.items():
            score = 0
            if low not in self._en_lexicon:
                score += 4
            if any(ch.isupper() for ch in canon[1:]) or any(ch in "+#." for ch in canon):
                score += 3
            score += min(len(low), 14)
            en_ranked.append((score, canon))
        en_ranked.sort(key=lambda x: (-x[0], -len(x[1])))
        en_budget = max(12, max_terms // 2) if self.cn_terms else max_terms
        for _score, canon in en_ranked:
            if sum(1 for t in terms if re.search(r"[A-Za-z]", t)) >= en_budget:
                break
            # 至少 3 个字母，避免把常用短词塞进热词表导致解码偏置过强
            if len(re.sub(r"[^A-Za-z]", "", canon)) >= 3:
                add(canon)
        for term, _py in self.cn_terms:
            if len(terms) >= max_terms:
                break
            if all(_is_cjk(c) for c in term) and 2 <= len(term) <= 6:
                add(term)
        return terms[:max_terms]

    def set_custom_corrections(self, pairs: Iterable[tuple[str, str]]) -> None:
        """注入人工确认过的术语纠错对（right 为高优先级热词），反哺实时后处理与热词表。"""
        mapping: dict[str, str] = {}
        boosts: list[str] = []
        for wrong, right in pairs or []:
            w = (wrong or "").strip()
            r = (right or "").strip()
            if not w or not r or w == r or len(w) < 2 or len(r) < 2:
                continue
            mapping[w] = r
            if r not in boosts:
                boosts.append(r)
        self.custom_corrections = mapping
        self._custom_boost_terms = boosts[:20]
        self._cache.clear()

    def local_decoder_terms(self, pos: Optional[int], max_terms: int = 48,
                            before: int = 2, after: int = 4) -> list[str]:
        """游标局部滑动窗口热词：优先当前句前后 [idx-before, idx+after] 句的稿本术语 + 人工纠错高优先词，
        名额不足时才补全局高频词，减少远处无关热词对 beam 的抢占。"""
        budget = max(8, int(max_terms or 48))
        cues = getattr(self.script, "cues", None) or []
        if not cues or self._pos_bucket(pos) < 0:
            return self.decoder_terms(budget)
        try:
            idx = int(self.script.cue_index_at(int(pos)))
        except Exception:
            idx = 0
        lo = max(0, idx - max(0, int(before)))
        hi = min(len(cues), idx + max(1, int(after)) + 1)
        window_text = "".join((getattr(cues[i], "text", "") or "") for i in range(lo, hi))

        # 中文候选词按窗口出现频次 + 是否贴当前句距离加权
        cn_pool: dict[str, tuple[int, int]] = {}
        for term, _py in self.cn_terms:
            cnt = window_text.count(term)
            if cnt <= 0:
                continue
            cur_has = term in (getattr(cues[idx], "text", "") or "")
            dist_bonus = 0
            for i in range(lo, hi):
                if term in (getattr(cues[i], "text", "") or ""):
                    dist_bonus += max(1, 6 - abs(i - idx))
            score = cnt * 8 + dist_bonus * 3 + (12 if cur_has else 0) + min(len(term), 6)
            prev = cn_pool.get(term)
            if prev is None or score > prev[0]:
                cn_pool[term] = (score, cnt)

        en_candidates: list[tuple[int, str]] = []
        for low, canon in self.en_rare.items():
            if not canon or window_text.lower().count(low) <= 0:
                continue
            score = window_text.lower().count(low) * 10
            if low not in self._en_lexicon:
                score += 5
            if any(ch.isupper() for ch in canon[1:]) or any(ch in "+#." for ch in canon):
                score += 4
            en_candidates.append((score, canon))
        en_candidates.sort(key=lambda x: (-x[0], -len(x[1])))

        out: list[str] = []
        seen: set[str] = set()

        def add(t: str) -> None:
            t = (t or "").strip()
            if not t or t.lower() in seen or len(out) >= budget or len(t) > 14:
                return
            seen.add(t.lower())
            out.append(t)

        # 1) 人工确认纠正后的正确术语权重最高
        for t in self._custom_boost_terms:
            add(t)
        # 2) 当前局部窗口英文专名（半预算内）
        en_cap = max(6, budget // 2)
        for _sc, canon in en_candidates:
            if sum(1 for t in out if re.search(r"[A-Za-z]", t)) >= en_cap:
                break
            if len(re.sub(r"[^A-Za-z]", "", canon)) >= 3:
                add(canon)
        # 3) 局部窗口中文术语（按局部得分排序）
        for term, _pair in sorted(cn_pool.items(), key=lambda kv: (-kv[1][0], kv[0])):
            if len(term) >= 2:
                add(term)
            if len(out) >= budget - 6:
                break
        # 4) 全局优先词只补少量剩余名额，保证局部聚焦
        for term in self.decoder_terms(budget):
            if len(out) >= budget:
                break
            add(term)
        return out[:budget]

    def correct(self, text: str, pos: Optional[int] = None) -> str:
        """返回偏置纠错后的文本；给出 pos 时英文只参考当前句前后几句的稿本词表。"""
        if not text:
            return text
        key = (text, self._pos_bucket(pos))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        out = self._correct_english(text, pos)
        out = self._correct_chinese(out)
        if self.custom_corrections:
            for w, r in self.custom_corrections.items():
                if w.isascii():
                    out = re.sub(r"(?i)\b" + re.escape(w) + r"\b", lambda _m, _r=r: _r, out)
                elif w in out:
                    out = out.replace(w, r)
        self._cache[key] = out
        if len(self._cache) > 512:
            self._cache.popitem(last=False)
        return out

    def correct_with_flag(self, text: str, pos: Optional[int] = None) -> tuple[str, bool]:
        res = self.correct(text, pos)
        return res, res != text

    def _pos_bucket(self, pos: Optional[int]) -> int:
        if pos is None:
            return -1
        try:
            cues = getattr(self.script, "cues", None) or []
            if not cues:
                return 0
            idx = self.script.cue_index_at(int(pos))
            return max(0, min(len(cues) - 1, int(idx)))
        except Exception:
            return -1

    def _local_vocab(self, pos: Optional[int]) -> dict[str, str]:
        if pos is None or not self._cue_words:
            return {}
        try:
            n = len(self._cue_words)
            idx = max(0, min(n - 1, self.script.cue_index_at(int(pos))))
        except Exception:
            return {}
        cached = self._local_vocab_cache.get(idx)
        if cached is not None:
            return cached
        lo = max(0, idx - 2)
        hi = min(n, idx + 4)
        vocab: dict[str, str] = {}
        for m in self._cue_words[lo:hi]:
            for low, canon in m.items():
                vocab.setdefault(low, canon)
        if len(self._local_vocab_cache) > 96:
            self._local_vocab_cache.clear()
        self._local_vocab_cache[idx] = vocab
        return vocab

    # ---------- 英文术语纠错 ----------
    def _correct_english(self, text: str, pos: Optional[int] = None) -> str:
        if not re.search(r"[A-Za-z]", text):
            return text
        if not self.en_all_map and not self.en_map:
            return text
        local = self._local_vocab(pos)
        # 候选词表：当前句前后的稿本词 + 稿本中的技术术语/长词（用于跨句术语）
        candidate_vocab: dict[str, str] = dict(self.en_rare)
        candidate_vocab.update(self.en_map)
        candidate_vocab.update(local)
        # 所有稿本词（含常见词）：只用于“原词已正确”与合并被拆开的词
        all_vocab: dict[str, str] = dict(self.en_all_map)
        all_vocab.update(local)

        toks = list(_WORD_RE.finditer(text))
        if not toks:
            return text
        out_parts: list[str] = []
        cursor = 0
        i = 0
        n = len(toks)

        def canonical(low: str, default: str) -> str:
            c = all_vocab.get(low) or self.en_map.get(low) or default
            if c == default:
                return default
            # 只保留有信息量的写法（MediaPipe / ASR / C++），普通句子首字母大写不回填到句中
            if any(ch.isupper() for ch in c[1:]) or (len(c) >= 2 and c.isupper()):
                return c
            return default

        def similar(low: str, vocab: dict[str, str], base_cut: float) -> Optional[tuple[str, str, float]]:
            if len(low) < 4:
                return None
            best: Optional[tuple[str, str, float]] = None
            max_diff = max(2, len(low) // 3)
            for key, canon in vocab.items():
                if len(key) < 4 or abs(len(key) - len(low)) > max_diff:
                    continue
                if key == low:
                    continue
                char_ratio = difflib.SequenceMatcher(None, low, key).ratio()
                ratio = char_ratio
                # 英文词级音素匹配：按发音拼错的词（tele prompting / telepromter / mater→matcher）
                # 即使拼写差异较大，只要发音一致也拉回稿本写法
                if len(low) >= 5 and abs(len(key) - len(low)) <= max(4, max_diff + 1):
                    ph_ratio = phoneme_similarity(low, key)
                    if ph_ratio >= max(base_cut, 0.78) and (low[0] == key[0] or ph_ratio >= 0.92):
                        ratio = max(ratio, ph_ratio * 0.97)
                if ratio < base_cut:
                    continue
                if best is None or ratio > best[2]:
                    best = (key, canon, ratio)
            return best

        while i < n:
            m = toks[i]
            tok = m.group(0)
            low = tok.lower()
            # 1) 被识别成多个词的技术词/复合词：whisper is → whispers、tele prompting → teleprompting
            merged_done = False
            if len(tok) >= 3:
                max_j = min(n, i + 4)
                for j in range(i + 1, max_j):
                    prev, nxt = toks[j - 1], toks[j]
                    gap = text[prev.end():nxt.start()]
                    if gap.strip() or len(gap) > 3:
                        break
                    parts = [toks[k].group(0).lower() for k in range(i, j + 1)]
                    # 单字母/两字母虚词不参与合并，避免 welcome to → welcome、using a → using
                    if any(len(p) < 2 for p in parts):
                        continue
                    joined = "".join(parts)
                    if len(joined) < 6:
                        continue
                    canon = all_vocab.get(joined)
                    if canon is not None:
                        out_parts.append(text[cursor:m.start()])
                        out_parts.append(canon)
                        cursor = toks[j].end()
                        i = j + 1
                        merged_done = True
                        break
                    if joined in self._en_lexicon:
                        continue  # 合并后本身是正常英文词，不强行并成别的词
                    hit = similar(joined, all_vocab, 0.84 if len(joined) <= 8 else 0.80)
                    if hit is not None:
                        key, c2, _ratio = hit
                        # 合并后必须仍像同一个词：首字符相同、长度只差 1 以内
                        if key[0] == joined[0] and len(key) >= len(joined) - 1:
                            out_parts.append(text[cursor:m.start()])
                            out_parts.append(c2)
                            cursor = toks[j].end()
                            i = j + 1
                            merged_done = True
                            break
            if merged_done:
                continue

            # 2) 单词纠错：稿本里本来就有的词直接保留/统一大小写；正常英文词不轻易改
            replacement = tok
            if low in all_vocab or low in self.en_map:
                replacement = canonical(low, tok)
            else:
                valid_word = low in self._en_lexicon
                cutoff = 0.82 if len(low) <= 4 else (0.72 if len(low) <= 6 else 0.68)
                hit = similar(low, candidate_vocab, cutoff)
                if hit is not None:
                    key, canon, _ratio = hit
                    # 正常英文词只允许被纠成稿本里的技术词/专有词，避免 second→seconds 之类误改；
                    # 非词（ASR 拼错/听错）可按相似度拉回本地稿本词。
                    if not valid_word or key not in self._en_lexicon:
                        replacement = canon
            if replacement != tok:
                out_parts.append(text[cursor:m.start()])
                out_parts.append(replacement)
                cursor = m.end()
            i += 1

        out_parts.append(text[cursor:])
        return "".join(out_parts)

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
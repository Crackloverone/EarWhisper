"""关键词窗口 + 编辑距离的流式模糊对齐。

设计目标：
- 不要求逐字一致：ASR 错字、口语改口、虚词增删都能继续前进；
- 允许跳稿：当前方出现强匹配时，自动跳到新的位置；
- 允许重来：检测到讲者回到当前句开头时，回退到句首；
- 防抖：小噪声不会推动进度，远距离跳转需要中等以上证据（或两次确认）。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from typing import Optional

from .lang import expand_english_segments, expand_english_spoken
from .phonetics import word_similarity
from .script_model import ScriptModel, normalize_text

# 分值统一乘 10，使用整数 DP
MATCH = 20
PY_MATCH = 14       # 同音/近音字（拼音归一后相同），不再当成错字重罚
MISMATCH = -9
EXTRA_SPOKEN = -10   # 说了稿子里没有的字（语气词、改口插入）
SKIP_SCRIPT = -7     # 稿子里有但没说的字（跳词、概括）
NEG = -10 ** 9

_PINYIN_CACHE: dict[str, str] = {}
_PY_INIT_MAP = (("zh", "z"), ("ch", "c"), ("sh", "s"))
_PY_FINAL_MAP = (("iang", "ian"), ("uang", "uan"), ("ang", "an"), ("eng", "en"), ("ing", "in"))


def _norm_pinyin(py: str) -> str:
    p = (py or "").lower().replace("ü", "v").replace("u:", "v")
    if not p:
        return ""
    for a, b in _PY_INIT_MAP:
        if p.startswith(a):
            p = b + p[len(a):]
            break
    for a, b in _PY_FINAL_MAP:
        if p.endswith(a):
            p = p[:-len(a)] + b
            break
    return p


def pinyin_of(ch: str) -> str:
    """单字拼音（去声调、做前后鼻音/平翘舌归并）；非汉字返回空串。"""
    if not ch or not ("\u4e00" <= ch <= "\u9fff"):
        return ""
    cached = _PINYIN_CACHE.get(ch)
    if cached is not None:
        return cached
    py = ""
    try:
        from pypinyin import Style, lazy_pinyin
        arr = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
        if arr:
            py = _norm_pinyin(arr[0])
    except Exception:
        py = ""
    _PINYIN_CACHE[ch] = py
    return py

# 触发条件（阈值均以整数分计）
NORMAL_MIN_SCORE = 30
NORMAL_MIN_FUZZY = 0.45
JUMP_MIN_SCORE = 55
JUMP_MIN_FUZZY = 0.50
JUMP_MIN_MATCHES = 4
JUMP_MIN_DENSITY = 0.45
JUMP_INSTANT_SCORE = 85
JUMP_INSTANT_MATCHES = 5
JUMP_INSTANT_FUZZY = 0.54
JUMP_INSTANT_DENSITY = 0.50
RESTART_MIN_SCORE = 75
RESTART_MIN_FUZZY = 0.70
RESTART_MIN_MATCHES = 4

# 英文是连续字母串（normalize 后无空格），字符级编辑距离很容易在无关英文里
# 靠零散字母碰出“低分自然前进/回退”，既会让光标在第二段里乱跳，又会挡住真正
# 读到第三部分的远跳。对纯英文稿额外要求更长的连续证据与更高的匹配密度。
EN_MIN_SUFFIX = 10
EN_FWD_MIN_MATCHES = 6
EN_FWD_MIN_NEW_MATCHES = 4
EN_FWD_MIN_FUZZY = 0.62
EN_FWD_MIN_DENSITY = 0.50
EN_FWD_MIN_SCORE = 70
EN_JUMP_MIN_MATCHES = 8
EN_JUMP_MIN_FUZZY = 0.60
EN_JUMP_MIN_DENSITY = 0.50
EN_JUMP_MIN_SCORE = 90
EN_RESTART_MIN_MATCHES = 6
EN_RESTART_MIN_FUZZY = 0.74
EN_RESTART_MIN_SCORE = 105

# 局部搜索窗口（字符数）；更远处依靠关键词（二元组）锚点定位
LOCAL_LOOKBACK = 28
LOCAL_LOOKAHEAD = 260
ANCHOR_REGIONS = 3
ANCHOR_CLUSTER_GAP = 16
ANCHOR_WINDOW_PAD = 40


@dataclass
class AlignResult:
    pos: int
    cue_index: int
    cue_offset: int
    cue_progress: float
    overall_progress: float
    delta: int
    changed: bool
    jump: Optional[str] = None          # forward / skip / restart / None
    matched_text: str = ""
    aligned_script: str = ""
    aligned_start: int = 0
    aligned_end: int = 0
    confidence: float = 0.0
    score: int = 0
    pending_jump: bool = False
    margin: float = 1.0                # 最佳与次优候选的分差置信裕量（0~1）
    finished: bool = False
    method: str = "char"          # char / phonetic

    def to_dict(self) -> dict:
        return asdict(self)


def _align_suffix(t: str, s: str, offset: int,
                  t_py: Optional[list[str]] = None,
                  s_py: Optional[list[str]] = None,
                  use_pinyin: bool = True) -> Optional[dict]:
    """把 t 整体半全局对齐到 s 的某个子串（字符 + 拼音混合编辑距离）。

    - t 的开头可以落在 s 的任意位置（行 0 全为 0）；
    - 结尾允许少量多说的尾字，但绝不白送稿子末尾没说的字；
    - 同音/近音字（平翘舌、前后鼻音归并）给 PY_MATCH 分而不是错字罚分。
    """
    L, M = len(t), len(s)
    if L == 0 or M == 0:
        return None
    if use_pinyin:
        if t_py is None:
            t_py = [pinyin_of(c) for c in t]
        if s_py is None:
            s_py = [pinyin_of(c) for c in s]
    else:
        t_py = [""] * L
        s_py = [""] * M
    D = [[NEG] * (M + 1) for _ in range(L + 1)]
    P = [[0] * (M + 1) for _ in range(L + 1)]
    for j in range(M + 1):
        D[0][j] = 0
        P[0][j] = 4  # 自由起点

    for i in range(1, L + 1):
        row, prow = D[i], D[i - 1]
        rowp, prowp = P[i], P[i - 1]
        ti = t[i - 1]
        ti_py = t_py[i - 1]
        row[0] = prow[0] + EXTRA_SPOKEN
        rowp[0] = 2
        for j in range(1, M + 1):
            sj = s[j - 1]
            if ti == sj:
                sub = MATCH
            elif ti_py and ti_py == s_py[j - 1]:
                sub = PY_MATCH
            else:
                sub = MISMATCH
            diag = prow[j - 1] + sub
            up = prow[j] + EXTRA_SPOKEN
            left = row[j - 1] + SKIP_SCRIPT
            if diag >= up and diag >= left:
                row[j] = diag
                rowp[j] = 1
            elif up >= left:
                row[j] = up
                rowp[j] = 2
            else:
                row[j] = left
                rowp[j] = 3

    # 结尾允许少量“多说的字”（语气词、改口拖尾），但绝不白送稿子末尾没说的字：
    # 只考虑最后一个操作是 diag（对上稿子）或 up（多说的尾字）的终点，
    # 这样“……失准了”不会硬把“了”错配到下一句开头的“整”。
    best_val = NEG
    best_j = 0
    for j in range(1, M + 1):
        if P[L][j] == 3:
            continue
        val = D[L][j]
        if val > best_val:
            best_val = val
            best_j = j
    if best_j == 0 or best_val <= NEG // 2:
        return None

    # 回溯
    i, j = L, best_j
    matches = 0
    exact_matches = 0
    py_matches = 0
    mismatches = 0
    extra_spoken = 0
    skipped_script = 0
    matched_positions: list[int] = []
    matched_cols: list[int] = []
    while i > 0:
        op = P[i][j]
        if op == 1:
            i -= 1
            j -= 1
            if t[i] == s[j]:
                matches += 1
                exact_matches += 1
                matched_positions.append(offset + j)
                matched_cols.append(j)
            elif t_py[i] and t_py[i] == s_py[j]:
                matches += 1
                py_matches += 1
                matched_positions.append(offset + j)
                matched_cols.append(j)
            else:
                mismatches += 1
        elif op == 2:
            i -= 1
            extra_spoken += 1
        elif op == 3:
            j -= 1
            skipped_script += 1
        else:
            break
    if not matched_positions:
        return None
    matched_positions.reverse()
    matched_cols.reverse()
    last_matched_col = max(matched_cols)
    start_global = offset + j
    end_global = offset + last_matched_col
    spoken_cols = matches + mismatches + extra_spoken
    # 同音字给 0.65 的置信权重，避免靠一堆近音字制造虚假的高匹配率
    fuzzy = (exact_matches + 0.65 * py_matches) / spoken_cols if spoken_cols else 0.0
    return {
        "score": best_val,
        "matches": matches,
        "exact_matches": exact_matches,
        "py_matches": py_matches,
        "mismatches": mismatches,
        "extra": extra_spoken,
        "skipped": skipped_script,
        "fuzzy": fuzzy,
        "start": start_global,
        "end": end_global,
        "new_pos": end_global + 1,
        "aligned_script": s[min(matched_cols):last_matched_col + 1],
        "matched_positions": matched_positions,
        "suffix": t,
    }


class ScriptAligner:
    def __init__(self, script: ScriptModel):
        self.script = script
        self._lang = getattr(script, "language", "zh") or "zh"
        self._strict_far = self._lang != "zh"
        self._word_strict = self._lang == "en"
        self.recite_strict: bool = False
        self.confirm_all_jumps: bool = False  # 自测开启：所有跨句跳（含 instant）都需含新语音的二次确认
        self.pos: int = 0
        self.pending_target: Optional[int] = None
        self.pending_streak: int = 0
        self.pending_signature: str = ""
        self.pending_full_len: int = 0
        self._last_matched_key: tuple[int, int] = (0, -1)
        self.last_result: Optional[AlignResult] = None
        # 稿子全文的二元组倒排表：用于在整篇稿子里快速找到局部窗口之外的讲稿位置
        norm = script.norm
        index: dict[str, list[int]] = {}
        for i in range(max(0, len(norm) - 1)):
            index.setdefault(norm[i:i + 2], []).append(i)
        self._bigram_index = index
        self._script_py = [pinyin_of(c) for c in norm]
        # 英文词级音素索引（仅英文/双语稿）：[(word, char_start, char_end)]，位置对应 script.norm
        self._en_words: list[tuple[str, int, int]] = (
            self._build_en_words(script) if self._lang in ("en", "mixed") else []
        )

    def _build_en_words(self, script: ScriptModel) -> list[tuple[str, int, int]]:
        words: list[tuple[str, int, int]] = []
        norm = script.norm
        for cue in script.cues:
            raw = getattr(cue, "text", "") or ""
            if self._lang == "en":
                expanded = expand_english_spoken(raw)
            else:
                expanded = expand_english_segments(raw)
            # 与 normalize_for_script 保持同样的小写字母数字流，并记录每个英文词的位置
            from .script_model import normalize_text as _nt
            compact = _nt(expanded)
            expect = norm[cue.char_start:cue.char_end]
            if compact != expect:
                # 极少数不一致时跳过该句的音素索引，不影响主对齐
                continue
            offset = 0
            for m in re.finditer(r"[a-z]+(?:'[a-z]+)?", expanded.lower()):
                # 统计 match 之前有多少个字母数字字符
                before = len(_nt(expanded[:m.start()]))
                w = m.group(0)
                start = cue.char_start + before
                end = start + len(w)
                if end <= len(norm) and norm[start:end] == w:
                    words.append((w, start, end))
                offset = end
        return words

    # ---------- 英文词级音素兜底（局部前进、绝不回退/远跳） ----------
    def _phonetic_fallback(self, T_full: str, pos: int) -> Optional[dict]:
        if not self._en_words:
            return None
        if self._lang == "mixed":
            latin = sum(1 for c in T_full if "a" <= c <= "z")
            cjk = sum(1 for c in T_full if "\u4e00" <= c <= "\u9fff")
            if latin < 8 or latin < cjk:
                return None
        q_words = re.findall(r"[a-z]+(?:'[a-z]+)?", T_full.lower())[-10:]
        if len(q_words) < 3:
            return None
        # 候选只取当前位置附近未来窗口（最多 300 字符 / 48 个词），避免远距离误跳
        lo_char = max(0, pos - 24)
        hi_char = min(self.script.total_chars, pos + 300)
        cands = [(w, s, e) for (w, s, e) in self._en_words if e > lo_char and s < hi_char]
        if len(cands) < 3:
            return None
        M, N = len(q_words), len(cands)
        D = [[NEG] * (N + 1) for _ in range(M + 1)]
        P = [[0] * (N + 1) for _ in range(M + 1)]
        for j in range(N + 1):
            D[0][j] = 0.0
            P[0][j] = 4
        sims_cache: dict[tuple[str, str], float] = {}
        for i in range(1, M + 1):
            qw = q_words[i - 1]
            row, prow = D[i], D[i - 1]
            rowp = P[i]
            row[0] = prow[0] - 10.0
            rowp[0] = 2
            for j in range(1, N + 1):
                sw = cands[j - 1][0]
                key = (qw, sw)
                sim = sims_cache.get(key)
                if sim is None:
                    sim = word_similarity(qw, sw)
                    sims_cache[key] = sim
                if qw == sw:
                    sub = 20.0
                elif sim >= 0.62:
                    sub = sim * 18.0
                else:
                    sub = -9.0
                diag = prow[j - 1] + sub
                up = prow[j] - 10.0
                left = row[j - 1] - 7.0
                if diag >= up and diag >= left:
                    row[j] = diag
                    rowp[j] = 1
                elif up >= left:
                    row[j] = up
                    rowp[j] = 2
                else:
                    row[j] = left
                    rowp[j] = 3
        best_val = NEG
        best_j = 0
        for j in range(1, N + 1):
            if P[M][j] == 3:
                continue
            if D[M][j] > best_val:
                best_val = D[M][j]
                best_j = j
        if best_j == 0 or best_val <= NEG // 2:
            return None
        i, j = M, best_j
        matched: list[tuple[str, str, float, int, int]] = []
        mismatches = 0
        extra = 0
        while i > 0:
            op = P[i][j]
            if op == 1:
                qw = q_words[i - 1]
                sw, s, e = cands[j - 1]
                sim = 1.0 if qw == sw else sims_cache.get((qw, sw), 0.0)
                if qw == sw or sim >= 0.62:
                    matched.append((qw, sw, sim, s, e))
                else:
                    mismatches += 1
                i -= 1
                j -= 1
            elif op == 2:
                extra += 1
                i -= 1
            elif op == 3:
                j -= 1
            else:
                break
        if len(matched) < 3:
            return None
        matched.reverse()
        last_s, last_e = matched[-1][3], matched[-1][4]
        new_pos = self._clamp(last_e)
        if new_pos <= pos:
            return None
        # 必须有至少 2 个匹配词落在当前位置之后，确保是“新说出的内容”在推进
        new_matches = sum(1 for (_, _, _, _s, e) in matched if e > pos)
        if new_matches < 2:
            return None
        spoken_cols = len(matched) + mismatches + extra
        fuzzy = sum(sim for (_, _, sim, _s, _e) in matched) / max(1, spoken_cols)
        if fuzzy < 0.72:
            return None
        if last_e - pos > 300 or last_s > pos + 280:
            return None
        first_s = matched[0][3]
        exact = sum(1 for (qw, sw, _sim, _s, _e) in matched if qw == sw)
        return {
            "kind": "forward",
            "instant": True,
            "new_pos": new_pos,
            "start": first_s,
            "end": last_e - 1,
            "matches": len(matched),
            "exact_matches": exact,
            "fuzzy": fuzzy,
            "score": int(round(best_val)),
            "density": len(matched) / max(1, len(matched) + mismatches + extra),
            "aligned_script": self.script.norm[first_s:last_e],
            "suffix": " ".join(q_words),
            "method": "phonetic",
            "new_matches": new_matches,
        }

    def set_recite_strict(self, enabled: bool) -> None:
        """背诵模式启用顺序严格跟读：禁止跨多句自动远跳，仅允许当前句与紧邻下一句顺读；跨段跳转由手动点击或小爱指令触发。"""
        self.recite_strict = bool(enabled)

    # ---------- 手动控制 ----------
    def reset(self, pos: int = 0) -> AlignResult:
        self.pos = self._clamp(pos)
        self.pending_target = None
        self.pending_streak = 0
        self.pending_signature = ""
        self.pending_full_len = 0
        self._last_matched_key = (self.pos, -1)
        self.last_result = self._snapshot(0, None, "", "", self.pos, self.pos, 0.0, 0)
        return self.last_result

    def seek(self, pos: int) -> AlignResult:
        return self.reset(pos)

    def seek_cue(self, cue_index: int, offset: int = 0) -> AlignResult:
        cues = self.script.cues
        if not cues:
            return self.reset(0)
        ci = max(0, min(len(cues) - 1, int(cue_index)))
        c = cues[ci]
        return self.reset(c.char_start + max(0, min(c.char_count, int(offset))))

    def skip_cue(self) -> AlignResult:
        """跳到下一句。当前句尚未讲完时，从下一句句首开始。"""
        cues = self.script.cues
        if not cues:
            return self.reset(0)
        ci = self.script.cue_index_at(self.pos)
        cur = cues[ci]
        if self.pos >= self.script.total_chars:
            return self.reset(self.script.total_chars)
        # 如果光标正好在句首，跳过整句；否则也跳到下一句句首
        nxt = min(len(cues) - 1, ci + 1)
        if ci >= len(cues) - 1:
            return self.reset(self.script.total_chars)
        return self.reset(cues[nxt].char_start)

    def restart_cue(self) -> AlignResult:
        cues = self.script.cues
        if not cues:
            return self.reset(0)
        ci = self.script.cue_index_at(self.pos)
        return self.reset(cues[ci].char_start)

    def advance_cue(self, delta: int = 1) -> AlignResult:
        cues = self.script.cues
        if not cues:
            return self.reset(0)
        ci = max(0, min(len(cues) - 1, self.script.cue_index_at(self.pos) + delta))
        return self.seek_cue(ci)

    def _expand_transcript(self, transcript: str) -> str:
        """保留词边界的口播展开文本，供英文词级音素兜底按词切分。"""
        if self._lang == "en":
            return expand_english_spoken(transcript or "")
        if self._lang == "mixed":
            return expand_english_segments(transcript or "")
        return transcript or ""

    def _normalize_transcript(self, transcript: str) -> str:
        """与稿本使用同一套口播词规范化；英文数字/符号（$500、20%、C++）才能和 ASR 对上。"""
        return normalize_text(self._expand_transcript(transcript))

    def _local_duplicate_of_far(self, pos: int, matched_script: str, far_start: int,
                                cur_start: Optional[int] = None) -> bool:
        """判断远处候选匹配到的稿子片段，是否在当前句或当前位置紧邻前文/后文中已有相同或相近副本。"""
        norm = self.script.norm
        snippet = matched_script or ""
        cjk_count = sum(1 for ch in snippet if "\u4e00" <= ch <= "\u9fff")
        min_len = 4 if cjk_count >= 3 else 6
        if len(snippet) < min_len:
            return False
        local_lo = max(0, cur_start if cur_start is not None else pos)
        local_hi = min(len(norm), max(0, far_start), pos + 180)
        if local_hi <= local_lo:
            return False
        local = norm[local_lo:local_hi]
        if len(local) < min_len:
            return False
        if snippet in local:
            return True
        english_like = self._word_strict or (self._lang == "mixed" and cjk_count <= max(1, len(snippet) // 8))
        if english_like:
            # 英文不能按 2 元字母组判断“相似段落”：任意两段英文都会共享大量 th/in/er/on
            # 之类高频字母对，会把几乎所有远跳都误杀，导致讲者读到下一部分系统还停在上一部分。
            # 改用 4 元组，只有真正重复的句子/近似副本才会高覆盖。
            n = 4
            grams = {local[i:i + n] for i in range(max(0, len(local) - n + 1))}
            if not grams:
                return False
            hit = sum(1 for i in range(max(0, len(snippet) - n + 1)) if snippet[i:i + n] in grams)
            return (hit / max(1, len(snippet) - n + 1)) >= 0.50
        grams = {local[i:i + 2] for i in range(max(0, len(local) - 1))}
        if not grams:
            return False
        hit = sum(1 for i in range(len(snippet) - 1) if snippet[i:i + 2] in grams)
        coverage = hit / max(1, len(snippet) - 1)
        return coverage >= 0.55

    # ---------- 判定“只是重复刚说过的内容”，不是跳稿证据 ----------
    def _covered_ratio(self, snippet: str, region: str) -> float:
        """snippet 的字符 n-gram 有多大比例出现在 region 中。"""
        s = snippet or ""
        r = region or ""
        if len(s) < 4 or len(r) < 4:
            return 0.0
        cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
        n = 2 if cjk >= max(2, int(len(s) * 0.3)) else 4
        if len(s) < n or len(r) < n:
            return 0.0
        grams = {r[i:i + n] for i in range(len(r) - n + 1)}
        total = len(s) - n + 1
        hit = sum(1 for i in range(total) if s[i:i + n] in grams)
        return hit / max(1, total)

    def recent_echo_ratio(self, text: str, pos: Optional[int] = None, lookback: int = 180) -> float:
        """text 与当前位置之前已读区域的重复程度；用于识别“把刚说过的话又说了一遍”。"""
        base = self.pos if pos is None else int(pos)
        if base <= 0:
            return 0.0
        recent = self.script.norm[max(0, base - max(24, int(lookback))):base]
        return self._covered_ratio(text or "", recent)

    # ---------- 核心：喂入一段转写文本 ----------
    def update(self, transcript: str) -> AlignResult:
        script = self.script
        total = script.total_chars
        if total == 0 or not script.cues:
            return self.reset(0)

        T_expanded = self._expand_transcript(transcript)
        T_full = normalize_text(T_expanded)
        if len(T_full) < 2:
            return self._no_change()

        T = T_full[-72:]
        pos = self.pos
        cur_idx = script.cue_index_at(pos)
        cur = script.cues[cur_idx]
        finished = pos >= total

        # 搜索窗口：
        # - 背诵模式（recite_strict）：只看当前句与紧邻下一句，禁止全文锚点远跳，避免前后重复词句导致跳段；
        # - 演讲/答辩模式：当前位置附近 + 全文关键词锚点区域（支持跨大段跳稿）。
        win_start = min(max(0, pos - LOCAL_LOOKBACK), cur.char_start)
        if self.recite_strict:
            next_cue = script.cues[min(cur_idx + 1, len(script.cues) - 1)]
            win_end = min(total, max(pos + 64, next_cue.char_end + 16), pos + 140)
        else:
            win_end = min(total, max(pos + LOCAL_LOOKAHEAD, cur.char_end + 120))
        if finished:
            win_start = max(0, win_end - 380)
        windows: list[tuple[int, int]] = []
        if win_end > win_start:
            windows.append((win_start, win_end))
        if not self.recite_strict:
            for lo, hi in self._anchor_windows(T, pos, win_start, win_end):
                if hi > lo and not any(lo >= a and hi <= b for a, b in windows):
                    windows.append((lo, hi))

        # 选取若干尾缀长度（短尾缀反应快，长尾缀更稳）
        lens = {4, 7, 10, 14, 18, 23, 28, 36}
        suffixes: list[str] = []
        nT = len(T)
        if nT <= 3:
            suffixes.append(T)
        else:
            for L in sorted(lens):
                if L <= nT:
                    suffixes.append(T[-L:])
            if nT not in lens and nT <= 40:
                suffixes.append(T)
        # 去重并保留较短后缀优先（短后缀失败时再试长后缀）
        seen: set[str] = set()
        uniq_suffixes: list[str] = []
        for suf in suffixes:
            if suf not in seen:
                seen.add(suf)
                uniq_suffixes.append(suf)

        candidates: list[dict] = []
        cur_end = cur.char_end
        for w_start, w_end in windows:
            s_win = script.norm[w_start:w_end]
            if not s_win:
                continue
            s_win_py = self._script_py[w_start:w_end]
            for suf in uniq_suffixes:
                res = _align_suffix(suf, s_win, w_start,
                                    [pinyin_of(c) for c in suf], s_win_py)
                if not res:
                    continue
                res["suffix_len"] = len(suf)
                new_pos = self._clamp(res["new_pos"])
                res["new_pos"] = new_pos
                ahead = new_pos - pos
                matches = res["matches"]
                fuzzy = res["fuzzy"]
                score = res["score"]

                if matches < 2 or fuzzy < NORMAL_MIN_FUZZY:
                    continue
                if res["suffix_len"] <= 3:
                    # 极短尾缀只接受完全命中，避免“今天”“我们”等常见词乱跳
                    if matches != res["suffix_len"] or res["mismatches"] or res["extra"]:
                        continue
                    if ahead > 12 or new_pos < pos:
                        continue

                is_back = new_pos < pos
                # “跳”的判定：对齐从当前位置明显之后开始，并落到当前句之后。
                # 如果只是改口漏说了几个字（start 紧贴 pos），仍按自然前进处理，
                # 否则会被过严的跳稿阈值卡住，导致进度停在上一段。
                is_jump = (
                    (not is_back)
                    and res["start"] > pos + 8
                    and (ahead > 15 or new_pos > cur_end + 6)
                )

                if is_back:
                    # 无论中文还是英文稿，进度一律单向推进：读过的部分绝不因 partial 改写、
                    # 旧句文本残留、近音相似句或噪声自动回跳。需要回到上一句/重来时，
                    # 由用户手动点选、点“重来”或说“重来”指令触发 reset。
                    continue

                if ahead <= 0:
                    continue

                if is_jump and self.recite_strict:
                    # 背诵模式不允许自动跳过整句/跨大段：最多允许顺读到紧邻下一句，且不能跳过长段内容
                    if script.cue_index_at(new_pos) > cur_idx + 1 or ahead > 80:
                        continue

                if is_jump and self.recent_echo_ratio(res.get("aligned_script", ""), pos) >= 0.62:
                    # 稿子后文有同词/同句时，讲者重复刚说过的话不能当成“跳到后文”的证据。
                    # 只有继续说出了独特的新内容（整段重复率降下来）才允许自动跳转。
                    continue

                if is_jump:
                    # 跳转时整段对齐都应来自尚未讲到的部分，按稿子侧密度再筛一次
                    span = res["end"] - res["start"] + 1
                    density = matches / max(1, span)
                    if density < JUMP_MIN_DENSITY:
                        continue
                    medium = (
                        matches >= JUMP_MIN_MATCHES
                        and fuzzy >= JUMP_MIN_FUZZY
                        and score >= JUMP_MIN_SCORE
                        and density >= JUMP_MIN_DENSITY
                    )
                    instant = (
                        matches >= JUMP_INSTANT_MATCHES
                        and fuzzy >= JUMP_INSTANT_FUZZY
                        and score >= JUMP_INSTANT_SCORE
                        and density >= JUMP_INSTANT_DENSITY
                    )
                    if not medium:
                        continue
                    if self._word_strict:
                        if res["suffix_len"] < EN_MIN_SUFFIX:
                            continue
                        if not (
                            matches >= EN_JUMP_MIN_MATCHES
                            and fuzzy >= EN_JUMP_MIN_FUZZY
                            and score >= EN_JUMP_MIN_SCORE
                            and density >= EN_JUMP_MIN_DENSITY
                        ):
                            continue
                        instant = (
                            matches >= 12
                            and fuzzy >= 0.68
                            and score >= 180
                            and density >= 0.55
                        )
                    res["kind"] = "jump"
                    res["instant"] = instant
                    res["adj"] = score - 4  # 比同分自然前进略保守
                    res["density"] = density
                    candidates.append(res)
                else:
                    # 自然前进：只统计“尚未讲到的稿子部分”，已讲过的旧前缀不能给噪声凑分
                    end_global = res["end"]
                    if end_global < pos:
                        continue
                    new_span = end_global - pos + 1
                    new_matches = sum(1 for p in res["matched_positions"] if p >= pos)
                    density = new_matches / max(1, new_span)
                    # 跨句边界时，如果整段匹配从很早开始但新部分很短，至少要有 2 个新匹配
                    if self._word_strict:
                        if res["suffix_len"] < EN_MIN_SUFFIX:
                            continue
                        if (
                            new_matches < EN_FWD_MIN_NEW_MATCHES
                            or matches < EN_FWD_MIN_MATCHES
                            or density < EN_FWD_MIN_DENSITY
                            or fuzzy < EN_FWD_MIN_FUZZY
                            or score < EN_FWD_MIN_SCORE
                        ):
                            continue
                    else:
                        if new_matches < 2 or new_matches < min(2, ahead):
                            continue
                        if density < 0.35:
                            continue
                        if score < NORMAL_MIN_SCORE:
                            continue
                    res["kind"] = "forward"
                    res["instant"] = True
                    res["new_matches"] = new_matches
                    res["density"] = density
                    # 按真实匹配证据排序，仅给贴近当前进度的候选一点小幅偏好
                    res["adj"] = score + 10 + int(density * 8)
                    candidates.append(res)

        chosen: Optional[dict] = None
        if not candidates:
            self.pending_target = None
            self.pending_streak = 0
            self.pending_signature = ""
            self.pending_full_len = 0
            fb = self._phonetic_fallback(T_expanded, self.pos)
            if fb is None:
                return self._no_change()
            chosen = fb
        else:
            # 不再无条件让“局部自然前进”压过远处强匹配：按对齐证据（得分/匹配率）统一比较。
            # 只有强跳候选明显优于局部候选时才跳，避免被当前段落的偶发碰字拖住。
            natural = [c for c in candidates if c["kind"] in ("forward", "restart")]
            jumps = [c for c in candidates if c["kind"] == "jump"]
            natural.sort(key=lambda c: (c["adj"], c["matches"], c["score"]), reverse=True)
            jumps.sort(key=lambda c: (c["adj"], c["matches"], c["score"]), reverse=True)

            pending_jump = False
            top_nat = natural[0] if natural else None
            top_jump = jumps[0] if jumps else None
            top_fwd = next((c for c in natural if c["kind"] == "forward"), None)
            take_jump = False
            far_jump = False
            if top_jump is not None:
                jump_cue = script.cue_index_at(top_jump["new_pos"])
                far_jump = (
                    top_jump["new_pos"] - pos > 160
                    or jump_cue > cur_idx + 4
                )
                dup_local = jump_cue > cur_idx and self._local_duplicate_of_far(
                    pos, top_jump.get("aligned_script", ""), top_jump.get("start", total), cur_start=cur.char_start
                )
                if dup_local:
                    take_jump = False
                elif far_jump:
                    # 稿子里存在前后相似/重复段落时，远处候选可能只因“说法像”而得分更高。
                    # 中文稿：需要证据足够长（≥8 匹配字）、匹配率与密度够高且本地无自然候选；
                    # 英文/双语稿更严格：数字/句子相似度高，必须连续读到较长且唯一的片段，
                    # 并且本地仍能自然对上、或远处片段在当前位置附近有相似副本时绝不自动远跳。
                    if self._strict_far:
                        min_matches = 24 if self._lang == "en" else 12
                        min_fuzzy = 0.78 if self._lang == "en" else 0.72
                        min_density = 0.62 if self._lang == "en" else 0.58
                        far_ok = (
                            top_jump["matches"] >= min_matches
                            and top_jump["fuzzy"] >= min_fuzzy
                            and top_jump.get("density", 0.0) >= min_density
                        )
                        # 本地自然前进仍能对上当前句/下一句时，优先相信本地进度。
                        # 英文必须要求足够强的整词级连续匹配，不能靠零散字母碰字挡住真正的远跳。
                        if far_ok and top_fwd is not None:
                            if self._word_strict:
                                local_strong = (
                                    top_fwd["matches"] >= EN_FWD_MIN_MATCHES
                                    and top_fwd["fuzzy"] >= EN_FWD_MIN_FUZZY
                                    and top_fwd.get("density", 0.0) >= EN_FWD_MIN_DENSITY
                                    and top_fwd.get("new_matches", 0) >= EN_FWD_MIN_NEW_MATCHES
                                )
                            else:
                                local_strong = top_fwd["matches"] >= 3 and top_fwd["fuzzy"] >= 0.40
                            if local_strong:
                                far_ok = False
                        if far_ok and self._local_duplicate_of_far(pos, top_jump.get("aligned_script", ""), top_jump.get("start", total)):
                            far_ok = False
                    else:
                        far_ok = (
                            top_jump["matches"] >= 8
                            and top_jump["fuzzy"] >= 0.66
                            and top_jump.get("density", 0.0) >= 0.55
                        )
                    if not far_ok:
                        take_jump = False
                    elif top_fwd is not None and top_fwd["fuzzy"] >= 0.56 and top_fwd["matches"] >= 4:
                        take_jump = (
                            top_jump["fuzzy"] >= 0.88
                            and top_jump["score"] >= top_fwd["score"] + 60
                            and top_fwd["fuzzy"] <= 0.68
                        )
                    elif top_nat is None:
                        take_jump = True
                    else:
                        compare = top_fwd or top_nat
                        take_jump = (
                            top_jump["fuzzy"] >= compare["fuzzy"] + 0.08
                            and top_jump["adj"] > compare["adj"] + 12
                        )
                elif top_nat is None:
                    take_jump = True
                elif top_jump["adj"] > top_nat["adj"] + 8:
                    take_jump = True
            if take_jump:
                # 英文/双语稿的远距离跳转：即使单次证据很强，也至少两次“包含新语音内容”的
                # 连续更新都指向同一目标才确认；同一段 partial 重复刷屏不算第二次证据，
                # 避免读到相似句时一眨眼就把中间整段默认成已读。
                need_confirm = (far_jump and self._strict_far) or bool(self.confirm_all_jumps)
                if top_jump.get("instant") and not need_confirm:
                    chosen = top_jump
                else:
                    target = top_jump["new_pos"]
                    same_target = self.pending_target is not None and abs(target - self.pending_target) <= 20
                    if self._strict_far:
                        sig = T_full[-40:]
                        same_sig = sig == self.pending_signature
                        grew = len(T_full) > self.pending_full_len + 8
                        overlaps = bool(self.pending_signature and self.pending_signature[-16:] in sig)
                        continued = bool(
                            same_target
                            and self.pending_signature
                            and not same_sig
                            and len(T_full) >= min(self.pending_full_len, 260)
                            and (overlaps or grew)
                        )
                        if same_target and continued:
                            self.pending_streak += 1
                            self.pending_signature = sig
                            self.pending_full_len = len(T_full)
                        elif not same_target:
                            self.pending_target = target
                            self.pending_streak = 1
                            self.pending_signature = sig
                            self.pending_full_len = len(T_full)
                        # 同一目标但内容没有继续增长：保持原状态等待下一次新语音，不加确认计数
                    elif self.confirm_all_jumps:
                        sig = T_full[-40:]
                        grew = len(T_full) > (self.pending_full_len or 0)
                        overlaps = bool(self.pending_signature and self.pending_signature[-12:] in sig)
                        target_reachable = (
                            self.pending_target is not None
                            and -25 <= (target - self.pending_target) <= 120
                        )
                        new_evidence = bool(
                            self.pending_signature
                            and sig != self.pending_signature
                            and (overlaps or grew)
                        )
                        if target_reachable and new_evidence:
                            self.pending_streak += 1
                        elif not target_reachable or self.pending_target is None:
                            self.pending_target = target
                            self.pending_streak = 1
                        self.pending_signature = sig
                        self.pending_full_len = len(T_full)
                    else:
                        if same_target:
                            self.pending_streak += 1
                        else:
                            self.pending_target = target
                            self.pending_streak = 1
                    if self.pending_streak >= 2:
                        chosen = top_jump
                    else:
                        pending_jump = True
                        self.pending_target = target
                        return self._no_change(pending_jump=True, target=target)
            else:
                chosen = top_nat

            self.pending_target = None
            self.pending_streak = 0
            self.pending_signature = ""
            self.pending_full_len = 0
            if chosen is None:
                # 英文/双语稿：字面/锚点都没找到推进时，用词级音素相似做保守的局部兜底
                fb = self._phonetic_fallback(T_expanded, self.pos)
                if fb is not None:
                    chosen = fb
        if chosen is None:
            return self._no_change()

        new_pos = self._clamp(chosen["new_pos"])
        old_pos = self.pos
        self.pos = new_pos
        kind = chosen["kind"]
        jump_label = "skip" if kind == "jump" else ("restart" if kind == "restart" else "forward")
        if new_pos == old_pos:
            jump_label = None
        self._last_matched_key = (new_pos, chosen["start"])
        result = self._snapshot(
            delta=new_pos - old_pos,
            jump=jump_label,
            matched_text=chosen["suffix"],
            aligned_script=chosen["aligned_script"],
            aligned_start=chosen["start"],
            aligned_end=chosen["end"],
            confidence=round(float(chosen["fuzzy"]), 3),
            score=int(chosen["score"]),
            method=chosen.get("method", "char"),
        )
        result.margin = self._candidate_margin(chosen, candidates, natural if 'natural' in locals() else [], jumps if 'jumps' in locals() else [])
        self.last_result = result
        return result

    @staticmethod
    def _candidate_margin(chosen: dict, candidates: list, natural: list, jumps: list) -> float:
        """最佳候选相对次优竞争候选的归一化优势（0~1，越大越不容易误跳）。"""
        try:
            adj = float(chosen.get("adj", chosen.get("score", 0)))
            others = [c for c in (candidates or []) if c is not chosen]
            if not others:
                return 1.0
            rival = max(float(c.get("adj", c.get("score", 0))) for c in others)
            gap = adj - rival
            # 自然前进时若有远处强跳竞争，分差敏感区间更窄
            scale = 36.0 if chosen.get("kind") != "jump" else 48.0
            return round(max(0.0, min(1.0, 0.5 + gap / scale)), 3)
        except Exception:
            return 1.0

    # ---------- 辅助：对候选识别文本按稿本打分（两遍识别择优 / 语义兜底校验） ----------
    def score_text(self, text: str, around: Optional[int] = None,
                   use_pinyin: bool = True, ahead: int = 220) -> tuple[int, float, int]:
        """返回 (匹配得分, 字符级匹配率, 结束位置)，用于比较两段候选转写谁更贴合稿本。"""
        norm = self._normalize_transcript(text)[-60:]
        if not norm:
            return -10 ** 9, 0.0, self.pos
        base = self.pos if around is None else self._clamp(around)
        lo = max(0, base - 24)
        hi = min(self.script.total_chars, base + ahead)
        s_win = self.script.norm[lo:hi]
        if not s_win:
            return -10 ** 9, 0.0, base
        res = _align_suffix(
            norm, s_win, lo,
            [pinyin_of(c) for c in norm] if use_pinyin else [""] * len(norm),
            self._script_py[lo:hi] if use_pinyin else [""] * len(s_win),
            use_pinyin=use_pinyin,
        )
        if not res:
            return -10 ** 9, 0.0, base
        return int(res["score"]), float(res["fuzzy"]), int(res["new_pos"])

    # ---------- 内部工具 ----------
    def _anchor_windows(self, T: str, pos: int, local_lo: int, local_hi: int) -> list[tuple[int, int]]:
        """用最近语音的二元组在整篇稿子里定位候选区域，支持跨大段跳稿。"""
        norm = self.script.norm
        total = len(norm)
        tail = T[-60:]
        if len(tail) < 2:
            return []
        hits: list[int] = []
        for i in range(len(tail) - 1):
            plist = self._bigram_index.get(tail[i:i + 2])
            if plist:
                # 常见二元组可能命中很多位置，限制单次贡献
                hits.extend(plist[:24])
        if not hits:
            return []
        hits = sorted(set(hits))
        clusters: list[list[int]] = []
        cur = [hits[0]]
        for p in hits[1:]:
            if p - cur[-1] <= ANCHOR_CLUSTER_GAP:
                cur.append(p)
            else:
                clusters.append(cur)
                cur = [p]
        clusters.append(cur)
        # 命中越密、跨度越像一段话的簇优先
        clusters.sort(key=lambda c: (len(c), c[-1] - c[0]), reverse=True)
        out: list[tuple[int, int]] = []
        for cl in clusters:
            if len(cl) < 2:
                continue
            lo = max(0, cl[0] - ANCHOR_WINDOW_PAD)
            hi = min(total, cl[-1] + len(tail) + ANCHOR_WINDOW_PAD)
            # 完全被局部窗口覆盖就不重复跑
            if lo >= local_lo and hi <= local_hi:
                continue
            out.append((lo, hi))
            if len(out) >= ANCHOR_REGIONS:
                break
        return out

    def _clamp(self, pos: int) -> int:
        return max(0, min(self.script.total_chars, int(pos)))

    def _snapshot(self, delta: int, jump: Optional[str], matched_text: str,
                  aligned_script: str, aligned_start: int, aligned_end: int,
                  confidence: float, score: int, method: str = "char") -> AlignResult:
        script = self.script
        total = script.total_chars
        pos = self._clamp(self.pos)
        ci = script.cue_index_at(pos)
        c = script.cues[ci] if script.cues else None
        cue_offset = max(0, pos - c.char_start) if c else 0
        cue_progress = script.cue_progress_at(pos)
        overall = script.overall_progress_at(pos)
        return AlignResult(
            pos=pos,
            cue_index=ci,
            cue_offset=cue_offset,
            cue_progress=round(cue_progress, 4),
            overall_progress=round(overall, 4),
            delta=delta,
            changed=(delta != 0),
            jump=jump,
            matched_text=matched_text,
            aligned_script=aligned_script,
            aligned_start=aligned_start,
            aligned_end=aligned_end,
            confidence=confidence,
            score=score,
            pending_jump=False,
            finished=pos >= total,
            method=method,
        )

    def _no_change(self, pending_jump: bool = False, target: Optional[int] = None) -> AlignResult:
        res = self._snapshot(0, None, "", "", self.pos, self.pos, 0.0, 0)
        res.pending_jump = pending_jump
        self.last_result = res
        return res
# -*- coding: utf-8 -*-
"""Round 6 术语库、拼音/字形候选召回、本地检索与安全约束。

设计边界：
- 只对原始文本中的明确片段提出替换，不补句、不改说话人、不改数字/否定词事实含义；
- confidence_score 在未校准前只用于排序，不代表统计正确概率；
- 不自动覆盖 raw_text，所有建议默认需要人工确认；
- 无 pypinyin 时显式降级：关闭拼音候选并返回 degradation 说明，其余规则可用。
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

from .aligner import pinyin_of

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_ENABLED = "EARWHISPER_CORRECTION_ENABLED"
ENV_MODE = "EARWHISPER_CORRECTION_MODE"
ENV_LLM = "EARWHISPER_CORRECTION_LLM"
DEFAULT_MODE = "retrieval"
CALIBRATION_STATUS = "uncalibrated_ranking_only"
SOURCE_TYPES = ("defense_script", "project_name", "term_list", "project_description", "manual")
MODES = {
    "baseline": {"dictionary": False, "pinyin": False, "retrieval": False},
    "dictionary": {"dictionary": True, "pinyin": False, "retrieval": False},
    "pinyin": {"dictionary": False, "pinyin": True, "retrieval": False},
    "dict_pinyin": {"dictionary": True, "pinyin": True, "retrieval": False},
    "retrieval": {"dictionary": True, "pinyin": True, "retrieval": True},
}
MODE_ALIASES = {
    "a": "baseline", "A": "baseline", "off": "baseline",
    "b": "dictionary", "B": "dictionary",
    "c": "pinyin", "C": "pinyin",
    "d": "dict_pinyin", "D": "dict_pinyin",
    "e": "retrieval", "E": "retrieval", "full": "retrieval",
}
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#./_-]{1,}")
PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】《》<>…—\-_/·]+")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|ms|s|db|hz|khz|mhz|kb|mb|gb|个|次|年|月|日|天|小时|分钟|秒|倍|组|项|套)?")
CN_NUM_UNIT_RE = re.compile(r"[一二三四五六七八九十百千万亿两]+(?:个|次|年|月|日|天|小时|分钟|秒|%|％|倍|组|项|套)")
NEGATIONS = ("没有", "不", "未", "无", "不能")
QUANTIFIERS = ("只", "仅", "至少", "至多")
QUESTION_WORDS = ("为什么", "怎么", "如何", "是否", "能否", "什么", "哪个", "哪里", "多少", "吗", "呢")
PROTECTED_DOMAINS = {"person_name", "person", "project_name", "project"}
FACT_CHANGE_FLAGS = {"large_edit", "sentence_level_edit_forbidden", "protected_entity_requires_review"}
FACT_CHANGE_WARNING = "该建议可能改变数字、否定词、限定词、项目名或人名等事实含义，确认前请核对原始录音；系统不会自动应用。"


def classify_risk(risk_flags: list[str] | None) -> dict:
    """R7-0 风险分级：高风险（可能改变事实含义）默认折叠展示，但保留在数据与审计中。"""
    flags = list(dict.fromkeys(str(f) for f in (risk_flags or []) if str(f)))
    high = any(f.startswith("protected_") or f in FACT_CHANGE_FLAGS for f in flags)
    fact_change = any(f.startswith("protected_") or f in FACT_CHANGE_FLAGS for f in flags)
    if high:
        level, collapsed = "high", True
    elif flags:
        level, collapsed = "medium", False
    else:
        level, collapsed = "low", False
    return {
        "risk_level": level,
        "default_collapsed": collapsed,
        "ui_section": "risk_folded" if collapsed else "primary",
        "requires_fact_change_confirmation": fact_change,
        "fact_change_warning": (FACT_CHANGE_WARNING if fact_change else
                                ("该建议有提示性风险标记，请核对原声后再决定。" if flags else "")),
        # R7-0 新增展示策略不改变自动应用边界：任何建议都不得自动应用
        "auto_apply_allowed": False,
    }


def pinyin_dependency_available() -> bool:
    """检查 pypinyin 是否可导入；仅检查依赖，不下载/访问网络。"""
    try:
        import pypinyin  # noqa: F401
        return True
    except Exception:
        return False


def normalize_term(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def term_key(text: str) -> str:
    return normalize_term(text).lower()


def pinyin_sequence(text: str) -> list[str]:
    """CJK 字符序列的归一化拼音；非汉字字符保留小写字符占位。"""
    out = []
    for ch in normalize_term(text):
        if CJK_RE.match(ch):
            py = pinyin_of(ch)
            if not py:
                return []
            out.append(py)
        elif ch.isalnum():
            out.append(ch.lower())
    return out


def dump_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def parse_json(raw, default):
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw or "")
    except Exception:
        return default


def correction_env_config(env: dict | None = None) -> dict:
    env = os.environ if env is None else env
    raw_enabled = str(env.get(ENV_ENABLED, "1")).strip().lower()
    enabled = raw_enabled not in ("0", "false", "off", "no", "disabled")
    requested = str(env.get(ENV_MODE, DEFAULT_MODE) or DEFAULT_MODE).strip()
    canonical = MODE_ALIASES.get(requested, MODE_ALIASES.get(requested.lower(), requested))
    invalid_fallback = canonical not in MODES
    mode = DEFAULT_MODE if invalid_fallback else canonical
    flags = dict(MODES[mode])
    py_ok = pinyin_dependency_available()
    degraded = False
    degradation_notes: list[str] = []
    if invalid_fallback:
        degraded = True
        degradation_notes.append(f"invalid_mode_fallback:{requested}->{mode}")
    if flags["pinyin"] and not py_ok:
        flags["pinyin"] = False
        degraded = True
        degradation_notes.append("pinyin_dependency_unavailable")
    if not enabled:
        flags = {"dictionary": False, "pinyin": False, "retrieval": False}
        degradation_notes.append("correction_disabled")
    return {
        "enabled": enabled, "mode": mode, "requested_mode": requested,
        "mode_source": "env" if ENV_MODE in env else "default",
        "env_var": ENV_MODE, "flags": flags,
        "pinyin_available": py_ok, "degraded": degraded,
        "degradation_notes": degradation_notes,
        "confidence_calibration_status": CALIBRATION_STATUS,
        "llm_enabled": str(env.get(ENV_LLM, "0")).strip().lower() in ("1", "true", "on", "yes"),
        "llm_note": "可选 LLM 仅在隔离实验中启用；本轮默认纯本地确定性方案",
    }


# ---------------------------------------------------------------- 本地轻量检索（BM25，零新依赖）
def bm25_tokens(text: str) -> list[str]:
    s = normalize_term(text).lower()
    toks: list[str] = []
    toks.extend(EN_TOKEN_RE.findall(s))
    cjk = "".join(CJK_RE.findall(s))
    if len(cjk) == 1:
        toks.append(cjk)
    else:
        toks.extend(cjk[i:i + 2] for i in range(max(0, len(cjk) - 1)))
    return [t for t in toks if t]


class LocalBM25Index:
    """术语来源/项目说明的轻量本地倒排 + BM25 检索。"""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = []
        self.df: Counter = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for raw in docs:
            text = str(raw.get("text") or "")
            if not text.strip():
                continue
            toks = bm25_tokens(text)
            if not toks:
                continue
            idx = len(self.docs)
            tf = Counter(toks)
            self.docs.append({**raw, "_tf": tf, "_len": len(toks)})
            for tok, cnt in tf.items():
                self.df[tok] += 1
                self.postings.setdefault(tok, []).append((idx, cnt))
        self.n = len(self.docs)
        self.avgdl = (sum(d["_len"] for d in self.docs) / self.n) if self.n else 0.0

    def search(self, query: str, limit: int = 3) -> list[dict]:
        if not self.n:
            return []
        qtoks = list(dict.fromkeys(bm25_tokens(query)))
        if not qtoks:
            return []
        scores: Counter = Counter()
        matched: dict[int, set[str]] = {}
        for tok in qtoks:
            plist = self.postings.get(tok)
            if not plist:
                continue
            df = self.df[tok]
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for idx, tf in plist:
                d = self.docs[idx]
                dl = d["_len"] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[idx] += idf * (tf * (self.k1 + 1)) / denom
                matched.setdefault(idx, set()).add(tok)
        out = []
        for idx, score in scores.most_common(limit):
            d = self.docs[idx]
            out.append({
                "chunk_id": d.get("chunk_id") or d.get("doc_id") or "",
                "source_id": d.get("source_id") or "",
                "source_name": d.get("source_name") or "",
                "source_type": d.get("source_type") or "",
                "source_location": d.get("source_location") or d.get("location") or "",
                "text": d.get("text") or "",
                "score": round(float(score), 4),
                "matched_tokens": sorted(matched.get(idx, set()))[:12],
                "match_reason": "bm25_lexical_match",
            })
        return out


def build_retrieval_docs(term_rows: list[dict], chunk_rows: list[dict]) -> list[dict]:
    docs: list[dict] = []
    for row in chunk_rows:
        docs.append({
            "chunk_id": row.get("chunk_id") or "", "source_id": row.get("source_id") or "",
            "source_name": row.get("source_name") or "", "source_type": row.get("source_type") or "",
            "source_location": row.get("location") or row.get("source_location") or "",
            "text": row.get("text") or "", "kind": "source_chunk",
        })
    for row in term_rows:
        aliases = parse_json(row.get("aliases"), [])
        alias_text = " ".join(str(a) for a in aliases if isinstance(a, str))
        docs.append({
            "chunk_id": "term:" + str(row.get("term_id") or ""),
            "source_id": row.get("source_id") or "",
            "source_name": row.get("source_name") or "", "source_type": row.get("source_type") or "",
            "source_location": row.get("source_location") or row.get("location") or "",
            "text": f"{row.get('term') or ''} {alias_text}".strip(), "kind": "term",
        })
    return docs


# ---------------------------------------------------------------- 受保护内容与约束验证
def protected_tokens(text: str) -> dict:
    s = normalize_term(text)
    return {
        "negations": sorted(t for t in NEGATIONS if t in s),
        "quantifiers": sorted(t for t in QUANTIFIERS if t in s),
        "numbers": sorted(NUMBER_RE.findall(s) + CN_NUM_UNIT_RE.findall(s)),
        "question_words": sorted(t for t in QUESTION_WORDS if t in s),
    }


def protected_diff(original_span: str, proposed_span: str) -> list[str]:
    a, b = protected_tokens(original_span), protected_tokens(proposed_span)
    flags: list[str] = []
    for key, label in (("negations", "negation"), ("quantifiers", "quantifier"),
                       ("numbers", "number_or_unit"), ("question_words", "question_word")):
        if a[key] != b[key]:
            flags.append(f"protected_{label}_change")
    return flags


def damerau_levenshtein(a: str, b: str) -> int:
    a, b = a or "", b or ""
    la, lb = len(a), len(b)
    if not la:
        return lb
    if not lb:
        return la
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[la][lb]


def char_ngrams(text: str, n: int = 2) -> set[str]:
    s = PUNCT_RE.sub("", normalize_term(text))
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def validate_suggestion(text: str, start: int, end: int, original_span: str, proposed_span: str,
                        *, term: dict, risk_flags: list[str] | None = None) -> tuple[bool, list[str], dict]:
    """约束校验；返回 (是否保留为候选, risk_flags, extra_evidence)。"""
    flags = list(risk_flags or [])
    if start < 0 or end > len(text) or start >= end:
        return False, flags + ["invalid_span"], {}
    if text[start:end] != original_span:
        return False, flags + ["span_mismatch"], {}
    original_span = str(original_span or "")
    proposed_span = str(proposed_span or "")
    if not original_span.strip() or not proposed_span.strip() or original_span == proposed_span:
        return False, flags + ["empty_or_unchanged"], {}
    if len(proposed_span) > max(len(original_span) * 2 + 2, len(original_span) + 4):
        flags.append("large_edit")
    if any(p in proposed_span for p in ("。", "！", "？", "!", "?")) and not any(p in original_span for p in ("。", "！", "？", "!", "?")):
        flags.append("sentence_level_edit_forbidden")
    flags.extend(protected_diff(original_span, proposed_span))
    domain = str(term.get("domain") or "").lower()
    if domain in PROTECTED_DOMAINS:
        flags.append("protected_entity_requires_review")
    # 不自动应用的硬边界：纯标点/整句补写/新增句子级标点等直接拒绝成为候选
    hard_reject = {"sentence_level_edit_forbidden"}
    if any(f in hard_reject for f in flags):
        return False, flags, {"auto_apply_allowed": False, "requires_manual_confirmation": True}
    flags = list(dict.fromkeys(flags))
    extra = {
        "auto_apply_allowed": False,  # R6A 默认只生成候选，不自动应用
        "requires_manual_confirmation": True,
        "protected_diff": [f for f in flags if f.startswith("protected_")],
    }
    return True, flags, extra


# ---------------------------------------------------------------- 候选生成
def _flatten_terms(term_rows: list[dict]) -> list[dict]:
    """合并重复术语（保留所有来源引用），禁用项不参与。"""
    merged: dict[str, dict] = {}
    for row in term_rows:
        if not row.get("enabled", 1):
            continue
        term = normalize_term(row.get("term") or "")
        if not term:
            continue
        key = term_key(term)
        aliases = [normalize_term(a) for a in parse_json(row.get("aliases"), []) if normalize_term(a)]
        py = parse_json(row.get("pinyin_json"), None) or pinyin_sequence(term)
        src_ref = {
            "term_id": row.get("term_id"), "source_id": row.get("source_id"),
            "source_name": row.get("source_name") or "", "source_type": row.get("source_type") or "",
            "source_location": row.get("source_location") or row.get("location") or "",
            "domain": row.get("domain") or "",
        }
        if key not in merged:
            merged[key] = {
                "term": term, "normalized_term": key, "term_id": row.get("term_id"),
                "aliases": [], "pinyin": list(py), "domain": row.get("domain") or "",
                "sources": [src_ref],
            }
        for a in aliases + [term]:
            if a and a not in merged[key]["aliases"]:
                merged[key]["aliases"].append(a)
        if src_ref not in merged[key]["sources"]:
            merged[key]["sources"].append(src_ref)
    return list(merged.values())


def _content_positions(text: str) -> list[tuple[int, str]]:
    """CJK 内容字符及其在原文本中的下标（用于允许跨过顿号/空格等标点匹配）。"""
    out = []
    for i, ch in enumerate(text):
        if CJK_RE.match(ch):
            out.append((i, ch))
    return out


def _find_alias_spans(text: str, alias: str) -> list[tuple[int, int]]:
    if not alias:
        return []
    spans = []
    if re.search(r"[A-Za-z]", alias):
        for m in re.finditer(re.escape(alias), text, flags=re.IGNORECASE):
            spans.append((m.start(), m.end()))
    else:
        start = 0
        while True:
            pos = text.find(alias, start)
            if pos < 0:
                break
            spans.append((pos, pos + len(alias)))
            start = pos + 1
    return spans


def generate_candidates(text: str, term_rows: list[dict], chunk_rows: list[dict] | None = None, *,
                        config: dict | None = None, segment_meta: dict | None = None,
                        pinyin_available: bool | None = None, retrieval_limit: int = 3) -> dict:
    """生成候选建议（纯函数，便于消融/单测）。

    返回 {candidates, diagnostics, timings_ms}；不修改 text。
    """
    t0 = time.perf_counter()
    cfg = config or correction_env_config({})
    flags = cfg.get("flags") or MODES.get(cfg.get("mode") or DEFAULT_MODE, MODES[DEFAULT_MODE])
    use_dict = bool(flags.get("dictionary"))
    use_pinyin = bool(flags.get("pinyin"))
    use_retrieval = bool(flags.get("retrieval"))
    py_ok = pinyin_dependency_available() if pinyin_available is None else bool(pinyin_available)
    if not py_ok:
        use_pinyin = False
    chunk_rows = chunk_rows or []
    terms = _flatten_terms(term_rows)
    meta = segment_meta or {}
    diagnostics = {
        "mode": cfg.get("mode") or DEFAULT_MODE, "use_dictionary": use_dict,
        "use_pinyin": use_pinyin, "use_retrieval": use_retrieval,
        "pinyin_available": py_ok, "term_count": len(terms),
        "empty_knowledge_base": len(terms) == 0,
        "degradation_notes": list(cfg.get("degradation_notes") or []),
        "confidence_calibration_status": CALIBRATION_STATUS,
    }
    if cfg.get("enabled") is False:
        return {"candidates": [], "diagnostics": {**diagnostics, "disabled": True},
                "timings_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    if not terms or not text:
        return {"candidates": [], "diagnostics": diagnostics,
                "timings_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    if not py_ok and MODES.get(cfg.get("mode") or "", {}).get("pinyin"):
        diagnostics["degradation_notes"] = list(dict.fromkeys(
            diagnostics["degradation_notes"] + ["pinyin_dependency_unavailable"]))
    index = LocalBM25Index(build_retrieval_docs(term_rows, chunk_rows)) if use_retrieval else None
    content_positions = _content_positions(text)
    content_chars = [ch for _, ch in content_positions]
    raw_hits: dict[tuple[int, int, str], dict] = {}

    def add_hit(start: int, end: int, term_obj: dict, source: str, *, extra_features: dict | None = None):
        original_span = text[start:end]
        proposed = term_obj["term"]
        if not original_span or original_span == proposed:
            return
        key = (start, end, proposed)
        hit = raw_hits.get(key)
        if hit is None:
            hit = {"start": start, "end": end, "original_span": original_span,
                   "proposed_span": proposed, "term": term_obj, "sources": [],
                   "features": {}, "risk_flags": []}
            raw_hits[key] = hit
        if source not in hit["sources"]:
            hit["sources"].append(source)
        if extra_features:
            hit["features"].update(extra_features)

    for term_obj in terms:
        term = term_obj["term"]
        term_py = [str(x).lower() for x in term_obj.get("pinyin") or pinyin_sequence(term)]
        cjk_term = "".join(CJK_RE.findall(term))
        L = len(term)

        # 1) 术语词典：显式别名 / 项目自定义拼写（英文不分大小写）
        if use_dict:
            for alias in term_obj["aliases"]:
                if term_key(alias) == term_key(term):
                    # 仅大小写不同时也作为词典候选，但标记 case_only
                    if alias == term:
                        continue
                    for s, e in _find_alias_spans(text, alias):
                        if text[s:e] == term:
                            continue
                        add_hit(s, e, term_obj, "dictionary_alias",
                                extra_features={"dictionary_alias": alias, "case_only": alias.lower() == term.lower()})
                    continue
                for s, e in _find_alias_spans(text, alias):
                    if text[s:e] == term:
                        continue
                    add_hit(s, e, term_obj, "dictionary_alias",
                            extra_features={"dictionary_alias": alias})

        # 2) 拼音/字形候选（纯 CJK 术语，长度 >= 2；跨顿号/空格等标点）
        if use_pinyin and L >= 2 and len(cjk_term) == L and term_py:
            py_tuple = tuple(term_py)
            for i in range(0, max(0, len(content_positions) - L + 1)):
                win = content_positions[i:i + L]
                s, e = win[0][0], win[-1][0] + 1
                # 窗口之间只能夹标点/空白，不能跨过英文或数字
                between = text[s:e]
                if re.search(r"[A-Za-z0-9]", between):
                    continue
                orig_chars = "".join(ch for _, ch in win)
                if orig_chars == term:
                    continue
                orig_py = [pinyin_of(ch) for _, ch in win]
                if any(not p for p in orig_py):
                    continue
                py_tuple_orig = tuple(orig_py)
                same = sum(1 for a, b in zip(orig_chars, term) if a == b)
                edit_sim = 1.0 - damerau_levenshtein(orig_chars, term) / max(L, 1)
                if py_tuple_orig == py_tuple:
                    # 两字纯同音且无共同字：预取高频正常词可能误伤（如 事实/实时），不自动作为候选
                    if L == 2 and same == 0:
                        continue
                    add_hit(s, e, term_obj, "pinyin_exact", extra_features={
                        "pinyin_similarity": 1.0, "same_char_count": same,
                        "edit_similarity": round(edit_sim, 4),
                    })
                else:
                    py_sim = difflib.SequenceMatcher(None, " ".join(py_tuple_orig), " ".join(py_tuple)).ratio()
                    if L >= 3 and same >= 1 and py_sim >= 0.82 and edit_sim >= 0.5:
                        add_hit(s, e, term_obj, "pinyin_near", extra_features={
                            "pinyin_similarity": round(py_sim, 4), "same_char_count": same,
                            "edit_similarity": round(edit_sim, 4),
                        })
                # 字形/编辑距离：L>=3 且仅差一个字符（形近字）；拼音已完全相同时不再重复标记
                if L >= 3 and same == L - 1 and py_tuple_orig != py_tuple:
                    add_hit(s, e, term_obj, "shape_edit_distance", extra_features={
                        "same_char_count": same, "edit_similarity": round(edit_sim, 4),
                        "shape_edit_distance": 1,
                    })

        # 3) 英文/缩写模糊匹配（按词边界，处理换位/漏字/错字）
        if use_pinyin and re.search(r"[A-Za-z]", term) and not CJK_RE.search(term):
            low_term = term.lower()
            for m in EN_TOKEN_RE.finditer(text):
                tok = m.group(0)
                if tok == term:
                    continue
                if tok.lower() == low_term:
                    if use_dict:
                        add_hit(m.start(), m.end(), term_obj, "dictionary_case",
                                extra_features={"case_only": True, "edit_similarity": 1.0})
                    continue
                dist = damerau_levenshtein(tok.lower(), low_term)
                sim = 1.0 - dist / max(len(tok), len(low_term), 1)
                threshold = 0.70 if min(len(tok), len(low_term)) >= 4 else 0.82
                if sim >= threshold and len(low_term) >= 3:
                    add_hit(m.start(), m.end(), term_obj, "english_fuzzy", extra_features={
                        "edit_similarity": round(sim, 4), "english_fuzzy_distance": dist,
                    })

    # 去重/评分/校验
    candidates = []
    for hit in raw_hits.values():
        start, end = hit["start"], hit["end"]
        original_span, proposed = hit["original_span"], hit["proposed_span"]
        term_obj = hit["term"]
        L = max(len(PUNCT_RE.sub("", original_span)), 1)
        c_pad = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", original_span)
        p_pad = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", proposed)
        same = sum(1 for a, b in zip(c_pad, p_pad) if a == b)
        char_sim = same / max(len(c_pad), len(p_pad), 1)
        edit_sim = 1.0 - damerau_levenshtein(c_pad.lower(), p_pad.lower()) / max(len(c_pad), len(p_pad), 1)
        ngram_sim = jaccard(char_ngrams(original_span), char_ngrams(proposed))
        feat = {
            "char_similarity": round(char_sim, 4), "edit_similarity": round(edit_sim, 4),
            "ngram_jaccard": round(ngram_sim, 4), "same_char_count": same,
            "term_sources": term_obj["sources"],
            "confidence_calibration_status": CALIBRATION_STATUS,
        }
        feat.update(hit["features"])
        risk_flags: list[str] = []
        sources = list(hit["sources"])
        if "pinyin_exact" in sources and same == 0:
            risk_flags.append("homophone_only")
        if "pinyin_near" in sources and same <= 1:
            risk_flags.append("near_homophone_only")
        if "shape_edit_distance" in sources:
            risk_flags.append("shape_similarity_only")
        if "english_fuzzy" in sources:
            risk_flags.append("english_fuzzy_match")
        if "case_only" in feat and feat.get("case_only"):
            risk_flags.append("case_only")
        if "dictionary_alias" in sources:
            risk_flags.append("explicit_alias")
        term_source_meta = (term_obj["sources"][0] if term_obj["sources"] else {})
        if str(term_source_meta.get("source_type") or "") == "manual":
            risk_flags.append("manual_term_source")

        # 本地检索：只补充证据/排序，不凭空产生候选
        if use_retrieval and index is not None:
            ctx_start, ctx_end = max(0, start - 28), min(len(text), end + 28)
            query = f"{text[ctx_start:ctx_end]} {proposed}"
            ev = index.search(query, limit=retrieval_limit)
            supporting = []
            aliases = term_obj["aliases"]
            for r in ev:
                blob = r["text"]
                supports = proposed in blob or any(a and a in blob for a in aliases)
                supporting.append({**r, "source_supports_term": bool(supports)})
            if supporting:
                supports_any = any(r["source_supports_term"] for r in supporting)
                best_score = max(float(r["score"]) for r in supporting)
                feat["retrieval_evidence"] = supporting
                feat["retrieval_score"] = round(min(1.0, best_score / 8.0), 4)
                feat["retrieval_supports_term"] = supports_any
                ctx_tokens = set(bm25_tokens(text[ctx_start:ctx_end]))
                term_tokens = set(bm25_tokens(proposed))
                feat["context_token_overlap"] = round(
                    len(ctx_tokens & term_tokens) / max(len(term_tokens), 1), 4)
                if supports_any or feat["context_token_overlap"] >= 0.5:
                    sources.append("local_retrieval")
            else:
                feat["retrieval_evidence"] = []
                feat["retrieval_score"] = 0.0
                risk_flags.append("no_local_retrieval_evidence")

        # 若既无检索支持标记，也没有词典/拼音来源（理论上不会发生），跳过
        kept, risk_flags, extra = validate_suggestion(
            text, start, end, original_span, proposed,
            term={"domain": term_obj.get("domain") or ""}, risk_flags=risk_flags)
        if not kept:
            continue
        feat.update(extra)
        # 排序分（未校准）
        score = 0.0
        if "dictionary_alias" in sources:
            score += 0.52
        if "dictionary_case" in sources:
            score += 0.36
        if "pinyin_exact" in sources:
            score += 0.40 + 0.12 * char_sim
        if "pinyin_near" in sources:
            score += 0.24 + 0.26 * float(feat.get("pinyin_similarity") or 0.0)
        if "shape_edit_distance" in sources:
            score += 0.26 + 0.16 * edit_sim
        if "english_fuzzy" in sources:
            score += 0.42 * float(feat.get("edit_similarity") or 0.0)
        if "local_retrieval" in sources:
            score += 0.10 + 0.18 * float(feat.get("retrieval_score") or 0.0)
            if feat.get("retrieval_supports_term"):
                score += 0.06
        score = min(0.99, max(0.01, score))
        if risk_flags:
            feat["risk_flags"] = risk_flags
        risk_meta = classify_risk(risk_flags)
        candidates.append({
            "original_span": original_span, "proposed_span": proposed,
            "start_char": start, "end_char": end,
            "candidate_sources": list(dict.fromkeys(sources)),
            "evidence_features": feat,
            "confidence_score": round(score, 4),
            "confidence_calibration_status": CALIBRATION_STATUS,
            "risk_flags": list(dict.fromkeys(risk_flags)),
            **risk_meta,
            "requires_manual_confirmation": True,
            "term_id": term_obj.get("term_id"), "term": term_obj["term"],
            "term_sources": term_obj["sources"],
            "domain": term_obj.get("domain") or "",
        })

    # 重叠候选按排序分贪心保留（同片段只给最可信的替换建议，避免互斥建议同时展示）
    candidates.sort(key=lambda c: (-c["confidence_score"], -(c["end_char"] - c["start_char"]), c["start_char"]))
    chosen = []
    occupied: list[tuple[int, int]] = []
    for c in candidates:
        if any(not (c["end_char"] <= s or c["start_char"] >= e) for s, e in occupied):
            continue
        occupied.append((c["start_char"], c["end_char"]))
        chosen.append(c)
    chosen.sort(key=lambda c: (c["start_char"], c["end_char"]))
    return {
        "candidates": chosen, "diagnostics": diagnostics,
        "timings_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------- 来源成文抽取（仅授权文本）
def extract_terms_from_authorized_text(text: str, source_type: str, *, max_terms: int = 80) -> list[str]:
    text = normalize_term(text)
    if not text:
        return []
    if source_type == "project_name":
        return [text]
    if source_type == "term_list":
        return [t for t in (normalize_term(x) for x in re.split(r"[\n,，、;；\t]+", text)) if len(t) >= 2]
    terms: list[str] = []
    # 英文术语/缩写
    for tok in EN_TOKEN_RE.findall(text):
        if len(tok) >= 2:
            terms.append(tok)
    try:
        import jieba
        import jieba.analyse
        try:
            jieba.setLogLevel(30)
        except Exception:
            pass
        tags = jieba.analyse.extract_tags(text, topK=max_terms,
                                          allowPOS=("n", "nr", "ns", "nt", "nz", "nw", "vn", "an", "eng", "l", "j"))
        for t in tags:
            t = normalize_term(t)
            if 2 <= len(t) <= 12:
                terms.append(t)
    except Exception:
        pass
    if not terms:
        # 无 jieba 时退化为连续中文片段（按标点切分），保持确定性
        for part in re.split(r"[，。！？；：,\n]+", text):
            part = normalize_term(part)
            if 2 <= len(part) <= 16:
                terms.append(part)
    out = []
    seen = set()
    for t in terms:
        k = term_key(t)
        if k and k not in seen:
            seen.add(k)
            out.append(t)
    return out[:max_terms]


def split_chunks(text: str, source_id: str) -> list[dict]:
    chunks = []
    text = normalize_term(text)
    if not text:
        return chunks
    start = 0
    for m in re.finditer(r"[。！？；\n]+", text):
        end = m.end()
        seg = text[start:end].strip()
        if seg:
            chunks.append({"source_id": source_id, "location": f"chars:{start}-{end}", "text": seg})
        start = end
    tail = text[start:].strip()
    if tail:
        chunks.append({"source_id": source_id, "location": f"chars:{start}-{len(text)}", "text": tail})
    if not chunks:
        chunks.append({"source_id": source_id, "location": "chars:0-0", "text": text})
    return chunks
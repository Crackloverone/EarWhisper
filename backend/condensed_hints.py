"""提词大脑「精炼关键词」模式的核心规则。

大模型在开讲前按段落/句子批量把原稿压缩成关键词提示，例如：

    原句：是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。
    提示：山河破碎，仁人志士，义无反顾

为了既让模型“加工原稿”、又绝不编造，这里负责三件事：
1. 清洗模型输出并校验关键词必须是原句按原顺序抽取的字词（子序列）；
2. 记录每个关键词在原句规范化文本中的位置，讲到半句时只提示还没讲的词；
3. 解析批量生成的 JSON 结果，供 LLMService 缓存和会话按需取用。
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .script_model import normalize_for_script, normalize_text

CONDENSE_SYSTEM_PROMPT = """你是演讲耳返提词器的“关键词提示”编辑。用户会给出带编号的原句，请为每句生成一个精炼关键词提示：
1. 只能按原顺序挑选原句已有的字词，不能添加、改写、同义替换或编造。
2. 删掉虚词和连接词，保留名词、动词、数字等记忆锚点；中文约 4–14 个字，提示必须明显短于原句。
3. 只输出 JSON 对象，键是句子编号字符串，值是关键词提示，不要解释或 Markdown。

示例：
原句 0：是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。
输出：{"0":"山河破碎，仁人志士，义无反顾"}
"""

CONDENSE_SYSTEM_PROMPT_EN = """You are a keyword editor for an earpiece teleprompter. For each numbered source sentence, produce a shortened keyword hint:
1. Use only words that appear in the source sentence, in the same order. Never add, replace, paraphrase, or invent words.
2. Remove filler words and weak modifiers; keep memorable content words, numbers, and proper nouns. Use 2-7 keywords and make the hint clearly shorter than the source.
3. Output only a JSON object mapping each sentence number string to its hint. No Markdown, no explanation.

Example:
Sentence 0: When the storm came, countless people stood up without hesitation and held up the nation.
Output: {"0":"storm came, people stood up, held up nation"}
"""

_PREFIX_RE = re.compile(
    r"^(?:精炼关键词|关键词提示|关键词|精炼提示|提示词|提示|hint|keywords?|prompt)\s*[:：]\s*",
    re.IGNORECASE,
)
_QUOTES = "「」『』“”\"'‘’《》【】[]()（） \t\r\n"
_TRAILING_PUNCT = "，,、；;：:.。!！?？… \t\r\n"
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_WORD_RE = re.compile(r"[a-z0-9']+")


def _clean_condensed(raw: str) -> str:
    text = str(raw or "").strip()
    text = re.sub(r"```.*?```", "", text, flags=re.S).strip()
    text = _PREFIX_RE.sub("", text)
    text = text.strip().strip(_QUOTES)
    text = re.sub(r"\s+", " ", text).strip()
    # 模型常把关键词用空格隔开；中文之间转成逗号方便展示与 TTS 停顿
    text = _CJK_SPACE_RE.sub("，", text)
    text = re.sub(r"[，,、]{2,}", "，", text)
    text = text.strip().strip(_QUOTES).rstrip(_TRAILING_PUNCT)
    return text.strip()


@dataclass
class CondensedHint:
    """一条已绑定回原稿位置的关键词提示。"""

    text: str
    language: str
    norm: str
    # 中文/双语：positions[i] 对应 norm 第 i 个字在原句规范化文本中的下标
    positions: list[int] = field(default_factory=list)
    # 英文：每个关键词在“原句小写词拼接串”中的 [start, end) 字符区间
    words: list[tuple[str, int, int]] = field(default_factory=list)

    def slice_after(self, consumed: int) -> Optional[str]:
        """返回已经讲到 consumed 个规范化字符之后，尚未讲到的关键词提示。"""
        if consumed <= 0:
            return self.text
        if self.language == "en":
            kept = [w for w, start, end in self.words if end > consumed]
            if not kept:
                return None
            return " ".join(kept)
        if not self.positions:
            return None
        out: list[str] = []
        pending: list[str] = []
        idx = 0
        for ch in self.text:
            if ch.isalnum():
                if idx >= len(self.positions):
                    break
                pos = self.positions[idx]
                idx += 1
                if pos >= consumed:
                    if out and pending:
                        out.extend(pending)
                    pending = []
                    out.append(ch)
                else:
                    pending = []
            elif out:
                pending.append(ch)
        result = "".join(out).strip(_TRAILING_PUNCT)
        if len(normalize_text(result)) < 2:
            return None
        return result


def build_condensed_hint(raw: str, source: str, language: str = "zh") -> Optional[CondensedHint]:
    """清洗并校验模型给出的关键词提示；不忠于原句时返回 None。"""
    text = _clean_condensed(raw)
    if not text:
        return None
    lang = language if language in ("zh", "en", "mixed") else "zh"

    if lang == "en":
        src_words = _WORD_RE.findall(str(source or "").lower())
        hint_words = _WORD_RE.findall(text.lower())
        if not src_words or not hint_words:
            return None
        # 关键词必须显著短于原句，且不能只提示一个无关紧要的词
        if len(src_words) >= 3 and len(hint_words) >= len(src_words):
            return None
        max_words = max(1, min(8, int(len(src_words) * 0.8)))
        if len(src_words) >= 4:
            min_words = 2
        else:
            min_words = 1
        if len(hint_words) < min_words or len(hint_words) > max_words:
            return None
        # 按原顺序做词级子序列匹配
        word_spans: list[tuple[str, int, int]] = []
        source_cursor = 0
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for w in src_words:
            piece = "".join(_WORD_RE.findall(w))
            offsets.append((cursor, cursor + len(piece)))
            cursor += len(piece)
        for w in hint_words:
            found = None
            for i in range(source_cursor, len(src_words)):
                if src_words[i] == w:
                    found = i
                    break
            if found is None:
                return None
            start, end = offsets[found]
            word_spans.append((w, start, end))
            source_cursor = found + 1
        return CondensedHint(
            text=" ".join(w for w, _, _ in word_spans),
            language="en",
            norm="".join(w for w, _, _ in word_spans),
            words=word_spans,
        )

    # 中文 / 中英混合：按字符级子序列校验，确保只能按顺序抽取原句已有字词
    src_norm = normalize_for_script(str(source or ""), lang)
    h_norm = normalize_text(text)
    if not src_norm or not h_norm:
        return None
    # 仅汉字的轻声短句很难再压缩，直接回退原句更合适
    if len(src_norm) < 6:
        return None
    min_len = 4
    max_len = max(min_len, min(18, int(len(src_norm) * 0.8)))
    if len(h_norm) < min_len or len(h_norm) >= len(src_norm) or len(h_norm) > max_len:
        return None
    # 展示文本里的字母数字必须与规范化文本一一对应（避免数字展开等造成位置错位）
    alnum = "".join(ch.lower() for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())
    if alnum != h_norm:
        return None
    positions: list[int] = []
    cursor = 0
    for ch in h_norm:
        pos = src_norm.find(ch, cursor)
        if pos < 0:
            return None
        positions.append(pos)
        cursor = pos + 1
    return CondensedHint(
        text=text,
        language=lang,
        norm=h_norm,
        positions=positions,
    )


def build_condense_prompt(cues: Iterable, language: str = "zh") -> str:
    """构造批量生成关键词提示的用户提示词。cues 可以是 Cue 或 (index, text, paragraph)。"""
    rows: list[str] = []
    for item in cues:
        if hasattr(item, "index"):
            idx, text = item.index, item.text
        else:
            idx, text = int(item[0]), str(item[1])
        rows.append(f"{idx}: {text}")
    if language == "en":
        header = f"Source sentences ({len(rows)} total):"
        footer = 'Output only a JSON object mapping each sentence number string to its keyword hint:'
    else:
        header = f"原稿（共 {len(rows)} 句）："
        footer = "只输出 JSON 对象（键为句子编号字符串，值为关键词提示）："
    return "\n".join([header, *rows, footer])


def _load_json_payload(raw: str):
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.M).strip()
    candidates = [text]
    if text:
        starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
        if starts:
            start = min(starts)
            end_bracket = max(text.rfind("]"), text.rfind("}"))
            if end_bracket > start:
                candidates.append(text[start:end_bracket + 1])
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def parse_condensed_response(raw: str, cue_texts: dict[int, str], language: str = "zh") -> dict[int, CondensedHint]:
    """把模型 JSON 输出解析成 {cue_index: CondensedHint}，丢弃越界或不合规项。"""
    data = _load_json_payload(raw)
    if data is None:
        return {}
    items: list = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("hints", "items", "results", "data", "suggestions"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        else:
            # 兼容单句返回 {"cue": 0, "hint": "..."} 与批量映射 {"0": "...", "1": "..."}
            if any(k in data for k in ("hint", "keywords", "prompt")):
                items = [data]
            else:
                mapped = []
                for k, v in data.items():
                    if str(k).isdigit() and isinstance(v, str):
                        mapped.append({"cue": int(k), "hint": v})
                    elif str(k).isdigit() and isinstance(v, list):
                        joiner = " " if language == "en" else "，"
                        mapped.append({"cue": int(k), "hint": joiner.join(str(x).strip() for x in v if str(x).strip())})
                items = mapped
    result: dict[int, CondensedHint] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("cue", item.get("index", item.get("id")))
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if idx not in cue_texts:
            continue
        hint_val = item.get("hint", item.get("keywords", item.get("text", item.get("prompt", ""))))
        if isinstance(hint_val, list):
            joiner = " " if language == "en" else "，"
            hint_val = joiner.join(str(x).strip() for x in hint_val if str(x).strip())
        hint = build_condensed_hint(str(hint_val or ""), cue_texts[idx], language)
        if hint is not None:
            result[idx] = hint
    return result
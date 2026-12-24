"""提词大脑 · 私人表达搭档（非逐字、有灵魂的现场提示）。

设计要点：
1. 预生成「搭档提词卡」：每句原稿提炼出画面线索（img）、思路引子（say）、
   口语同义接话（alt）与冷场救场过渡句（res），以及表达角色（role）。
2. 严格护栏：长度上限保证耳返几秒内播完；数字/年份/百分比事实校验防止 3B 小模型编造；
   剥离“提示：/你可以说”等元话语前缀和省略号，确保 TTS 播出来就像搭档在耳边直接递话。
3. 现场感知选择：不是静态读某一张卡，而是根据当前停顿已提醒次数、这句已讲比例、
   实时 ASR partial 是否已讲后半句或跳到了后文，以及搭档人设（温暖/导演/金句），
   动态选择此刻最像“懂你的搭档”的提醒方式。
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .script_model import normalize_text

BRAIN_PERSONAS = ("warm", "coach", "eloquent")
BRAIN_PERSONA_LABELS = {
    "warm": "温暖搭档",
    "coach": "导演点拨",
    "eloquent": "金句灵感",
}
BRAIN_ROLES = ("opening", "story", "argument", "climax", "closing", "plain")

BRAIN_SYSTEM_PROMPT = """你是演讲者耳机里的真人搭档（后台提词导演）。演讲者忘词或卡壳时，你在他耳边用简短的一句话把他点醒，而不是替他照念原稿。
用户会给你几句编号稿本，请为每一句生成一张「搭档提词卡」，必须输出 JSON 对象 {"cards":[ ... ]}，cards 数组的长度必须与输入句子数一致，每项包含：
- i: 句子编号（整数，必须与输入行号一致）
- role: 表达角色，只能选 opening / story / argument / climax / closing / plain
- img: 画面线索（10~22字）：用有画面感的情境、人物动作或意象提醒这句在讲什么，让演讲者自己想起原句，不要照抄整句。
- say: 思路引子（10~24字）：以动词开头（如“顺着…”“先讲…”“落到…”“引出…”），告诉演讲者接下来往哪个方向说。
- alt: 口语接话：保持这句的核心意思、事实和逻辑完全不变，换一种句式和措辞，改成更口语、更好脱口而出的完整句子（长度接近原句）。严禁只截取原句后半段或原封不动复制原句。
- res: 冷场救场（12~28字）：演讲者可以直接对台下观众说出口的第一人称过渡台词，承接上文并自然引出这句的核心意思或意象（必须带上这句讲的具体对象/关键词，让人一听就知道接哪句），把冷场变成刻意的停顿强调。严禁写“用微笑拉近与听众的距离”“深呼吸别紧张”等与句意无关的泛泛客套话，也不要写成幕后指令。

严格规则：
1. 每条都要能直接念出口。禁止写“提示：”“你可以说”等废话前缀，禁止省略号“…”。
2. 绝不添加原稿和上下文里没有的数字、年份、百分比、人名、地名或新事实。意思不能跑偏，也不要提前泄露后面句子才讲的新信息。
3. img、say、alt、res 四条内容必须互不相同，且全部用陈述句或动作提示，不要用疑问句、不要以“吗/呢/？”结尾。alt 绝不能与原句逐字相同，必须替换措辞或调整语序（例如把“先辈们挺身而出”换成“前辈们站了出来”）。
只输出 {"cards":[...]} JSON 对象，不要 markdown 代码块，不要解释。

示例（输入 2 句 → cards 里正好 2 项）：
输入:
0: 是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。
1: 在实验室里熬过的一千多个日夜，让我明白，所谓奇迹不过是日复一日的坚持。
输出: {"cards":[{"i":0,"role":"climax","img":"想象国难当头时，一群普通人豁出命站出来","say":"顺着刚才的风雨，讲到有人用命扛起国家","alt":"国家到了最危险的时候，是无数有志之士豁出性命撑起了民族的脊梁","res":"其实爱国最动人的地方，就看国家最难的时候谁来扛"},{"i":1,"role":"story","img":"深夜里实验室亮着的灯和反复修改的实验数据","say":"顺着时间的积累，点出坚持才是奇迹的底色","alt":"那些年在实验室熬过来的漫长日子让我懂得，奇迹其实就是一天天坚持下来","res":"说到坚持这两个字，我自己在实验室里就深有体会"}]}"""

BRAIN_SYSTEM_PROMPT_EN = """You are the speaker's real-time speaking partner whispering in their earpiece. When they stall or forget a word, whisper a short human cue that helps them find their own words - never read the script verbatim.
Given numbered script lines, return a strict JSON object {"cards":[...]} where the "cards" array has EXACTLY one item per input line. Each item MUST have:
- i: line number (integer, matching the input line number)
- role: one of opening / story / argument / climax / closing / plain
- img: vivid image cue (6-12 words): a concrete scene or image that triggers recall without copying the sentence.
- say: direction cue (6-12 words): start with a verb like "Connect to...", "Land on..." guiding the flow.
- alt: natural spoken paraphrase: keep exact meaning and facts, but rewrite sentence structure into natural spoken English they can say directly. Never just copy a slice of the original line.
- res: rescue bridge (8-16 words): a first-person transition line the speaker can say directly to the audience that names this line's key idea or image so they know what to say next (no generic filler like "take a deep breath", not stage directions).

Rules:
1. Short and speakable. Never output meta prefixes like "Hint:" or "You can say:", no ellipses.
2. Never invent numbers, years, percentages, names or facts not in the provided lines. Do not spoil later lines' new facts.
3. img, say, alt, res must be distinct and all be statements or action cues, never questions ending with '?'. alt must rephrase wording, never be identical to the original line.
Output ONLY {"cards":[...]} as a JSON object, no markdown fences."""

FIELD_ALIASES = {
    "core_idea": ("core_idea", "core", "idea"),
    "image_cue": ("img", "image_cue", "image"),
    "bridge": ("say", "bridge"),
    "paraphrase": ("alt", "paraphrase"),
    "rescue": ("res", "rescue"),
}

# 常见前缀/标签清理（只清理提示包装，不动正文语义）
_PREFIX_LABEL_RE = re.compile(
    r"^(?:提示|搭档提示|搭档|导演|备注|建议|画面线索|画面提示|思路引子|口语接话|救场句|过渡句|核心要点|核心意思|关键词)\s*[:：]\s*"
)
_PREFIX_PHRASE_RE = re.compile(
    r"^(?:你可以这样说|你可以说|你应该说|建议你这样说|你可以这样表达|试着说)\s*[:：，,]?\s*"
)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}\s*[.、)])\s*")
_FORBIDDEN_META = (
    "作为AI", "作为 AI", "人工智能", "大模型", "语言模型", "以下是", "下面是",
    "我需要", "JSON", "json", "原稿第", "提词卡", "搭档提词卡", "让听众", "演讲者", "听众更",
)
_QUOTE_CHARS = "\"'“”‘’「」『』`* "

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_int(cn: str) -> Optional[int]:
    """把常见中文数字（一到九千九百九十九、十、二十等）转成整数，供事实数字比对。"""
    if not cn:
        return None
    if cn.isdigit():
        return int(cn)
    if all(ch in _CN_DIGITS for ch in cn):
        if len(cn) == 1:
            return _CN_DIGITS[cn]
        # 处理“二三”这类口语连读不转整数（避免误判），仅支持单字数字
        return None
    total = 0
    section = 0
    number = 0
    units = {"十": 10, "百": 100, "千": 1000}
    for ch in cn:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in units:
            unit = units[ch]
            section += (number if number else 1) * unit
            number = 0
        else:
            return None
    return total + section + number


def _quantity_tokens(text: str) -> tuple[set[int], bool]:
    """抽取文本里的数字量值集合与是否包含百分比，防止模型编造数据。"""
    s = text or ""
    nums: set[float] = set()
    # “近代百年 / 百年大计 / 这两个字 / 一句话”是惯用语而非具体数量，不当作精确数字卡护栏
    s_scan = re.sub(r"(?<!一)百年|两个字|一句话|一番话|一颗心", "", s)
    for m in re.finditer(r"\d+(?:\.\d+)?", s_scan):
        nums.add(round(float(m.group(0)), 2))
    # 兼容“百分之七十五”与“75%”等价
    for pm in re.finditer(r"百分之\s*([零一二两三四五六七八九十百千万\d.]+)", s):
        tok = pm.group(1)
        try:
            v_pct = float(tok) if "." in tok or tok.isdigit() else _cn_int(tok)
            if v_pct is not None:
                nums.add(round(float(v_pct), 2))
        except (TypeError, ValueError):
            pass
    # 中文数字+量词（如“三次”“三十年”“五个”），转换为数值比对，兼容“3次”与“三次”等价
    for m in re.finditer(r"([一二两三四五六七八九十百千万零]{1,7})(?=多?[%％年个次倍人位条款天岁倍])", s_scan):
        v = _cn_int(m.group(1))
        if v is not None:
            nums.add(float(v))
    has_pct = bool(re.search(r"%|％|百分之", s))
    return nums, has_pct


def facts_safe(text: str, source: str, context: str = "") -> bool:
    """校验提示里没有引入原稿与相邻上下文之外的数字量值或百分比。"""
    allowed_nums, allowed_pct = _quantity_tokens(f"{context} {source}")
    nums, has_pct = _quantity_tokens(text)
    if has_pct and not allowed_pct:
        return False
    for n in nums:
        if not any(abs(n - a) < 1e-6 for a in allowed_nums):
            return False
    return True


def clean_brain_text(raw: Any, lang: str = "zh") -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"```[a-zA-Z]*|```", "", s).strip()
    s = s.replace("**", "").replace("__", "")
    s = s.replace("…", "，")  # 省略号会让 TTS 产生长停顿，换成普通停顿
    for _ in range(3):
        prev = s
        s = _BULLET_RE.sub("", s.strip())
        s = s.strip(_QUOTE_CHARS)
        s = _PREFIX_LABEL_RE.sub("", s)
        s = _PREFIX_PHRASE_RE.sub("", s)
        s = s.strip(_QUOTE_CHARS).strip()
        if s == prev:
            break
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" ,，;；:：、-—")
    return s


def _norm_len(s: str) -> int:
    return len(normalize_text(s))


def _field_bounds(kind: str, source: str, lang: str) -> tuple[int, int]:
    src_n = max(1, _norm_len(source))
    if lang == "en":
        src_words = max(1, len((source or "").split()))
        bounds_en = {
            "core_idea": (2, 14),
            "image_cue": (3, 14),
            "bridge": (3, 14),
            "paraphrase": (4, min(34, max(14, int(src_words * 1.35) + 6))),
            "rescue": (5, 22),
        }
        return bounds_en.get(kind, (3, 20))
    bounds_zh = {
        "core_idea": (3, 26),
        "image_cue": (4, 30),
        "bridge": (4, 30),
        "paraphrase": (4, min(46, max(22, int(src_n * 1.35) + 6))),
        "rescue": (6, 36),
    }
    return bounds_zh.get(kind, (4, 30))


def _basic_brain_field_text(kind: str, value: Any, source_for_len: str, lang: str = "zh") -> Optional[str]:
    """与归属句无关的基础检查：清洗、禁词、非疑问句、长度范围。"""
    text = clean_brain_text(value, lang)
    if not text:
        return None
    if any(bad in text for bad in _FORBIDDEN_META):
        return None
    if text.endswith(("？", "?")) or re.search(r"(吗|呢|么)[？?]?$", text):
        return None
    lo, hi = _field_bounds(kind, source_for_len, lang)
    if lang == "en":
        wc = len(text.split())
        if wc < lo or wc > hi:
            return None
    else:
        n = _norm_len(text)
        if n < lo or n > hi:
            return None
    if kind in ("image_cue", "bridge") and lang != "en" and re.match(r"^(?:之时|之后|的时候|以及|并且|但是|然后)，", text):
        return None
    return text


def validate_brain_field(kind: str, value: Any, source: str, lang: str = "zh", context: str = "") -> Optional[str]:
    """校验并清洗单个搭档提示字段；不合格返回 None，由组合层用规则卡补位。"""
    text = _basic_brain_field_text(kind, value, source, lang)
    if not text:
        return None
    norm_h = normalize_text(text)
    norm_s = normalize_text(source)
    # 拒绝整句原封不动照抄：搭档提示必须加工过
    if norm_s and norm_h == norm_s:
        return None
    # paraphrase 若只是原句的长连续片段（没有换说法），不视为口语重构
    if kind == "paraphrase" and norm_s:
        if norm_h in norm_s and len(norm_h) >= 0.7 * len(norm_s):
            return None
        lcs = difflib.SequenceMatcher(None, norm_h, norm_s, autojunk=False).find_longest_match().size
        if lcs >= 12 and lcs >= 0.55 * max(1, len(norm_h)):
            return None
    if not facts_safe(text, source, context):
        return None
    return text


def clean_brain_text(raw: Any, lang: str = "zh") -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"```[a-zA-Z]*|```", "", s).strip()
    s = s.replace("**", "").replace("__", "")
    s = s.replace("…", "，")  # 省略号会让 TTS 产生长停顿，换成普通停顿
    for _ in range(3):
        prev = s
        s = _BULLET_RE.sub("", s.strip())
        s = s.strip(_QUOTE_CHARS)
        s = _PREFIX_LABEL_RE.sub("", s)
        s = _PREFIX_PHRASE_RE.sub("", s)
        s = s.strip(_QUOTE_CHARS).strip()
        if s == prev:
            break
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" ,，;；:：、-—")
    return s


def _norm_len(s: str) -> int:
    return len(normalize_text(s))


def _field_bounds(kind: str, source: str, lang: str) -> tuple[int, int]:
    src_n = max(1, _norm_len(source))
    if lang == "en":
        src_words = max(1, len((source or "").split()))
        bounds_en = {
            "core_idea": (2, 14),
            "image_cue": (3, 14),
            "bridge": (3, 14),
            "paraphrase": (4, min(34, max(14, int(src_words * 1.35) + 6))),
            "rescue": (5, 22),
        }
        return bounds_en.get(kind, (3, 20))
    bounds_zh = {
        "core_idea": (3, 26),
        "image_cue": (3, 30),
        "bridge": (4, 30),
        "paraphrase": (4, min(46, max(22, int(src_n * 1.35) + 6))),
        "rescue": (6, 36),
    }
    return bounds_zh.get(kind, (4, 30))


def validate_brain_field(kind: str, value: Any, source: str, lang: str = "zh", context: str = "") -> Optional[str]:
    """校验并清洗单个搭档提示字段；不合格返回 None，由组合层用同卡其他合格字段或规则兜底。"""
    text = clean_brain_text(value, lang)
    if not text:
        return None
    if any(bad in text for bad in _FORBIDDEN_META):
        return None
    if kind == "rescue" and any(cliché in text for cliché in ("用微笑", "拉近与听众", "拉近彼此距离", "深呼吸", "别紧张", "放松心情")):
        return None
    if text.endswith(("？", "?")) or re.search(r"(吗|呢|么)[？?]?$", text):
        return None
    lo, hi = _field_bounds(kind, source, lang)
    if lang == "en":
        wc = len(text.split())
        if wc < lo or wc > hi:
            return None
    else:
        n = _norm_len(text)
        if n < lo or n > hi:
            return None
    norm_h = normalize_text(text)
    norm_s = normalize_text(source)
    # 拒绝整句原封不动照抄：搭档提示必须加工过
    if norm_s and norm_h == norm_s:
        return None
    # paraphrase 若只是原句的长连续片段（没有换说法），不视为口语重构
    if kind == "paraphrase" and norm_s:
        if norm_h in norm_s and len(norm_h) >= 0.7 * len(norm_s):
            return None
        lcs = difflib.SequenceMatcher(None, norm_h, norm_s, autojunk=False).find_longest_match().size
        if lcs >= 8 and lcs >= 0.45 * max(1, len(norm_h)):
            return None
    # 以虚词/连接残片开头（模型把原稿后半截原样截来）则不适合 img/say
    if kind in ("image_cue", "bridge") and lang != "en" and re.match(r"^(?:之时|之后|的时候|以及|并且|但是|然后)，", text):
        return None
    if kind == "image_cue":
        # 画面意象里的“一/两”常是不定冠词或修辞（“一个人”“一盏灯”），不是事实数据；>=3 的具体数字与百分比仍严格核对
        nums_h, has_pct = _quantity_tokens(text)
        nums_s, pct_s = _quantity_tokens(f"{context} {source}")
        if (has_pct and not pct_s) or any(n >= 3 and not any(abs(n - a) < 1e-6 for a in nums_s) for n in nums_h):
            return None
    elif not facts_safe(text, source, context):
        return None
    return text


@dataclass
class BrainCard:
    cue_index: int
    source: str
    role: str = "plain"
    core_idea: str = ""
    image_cue: str = ""
    bridge: str = ""
    paraphrase: str = ""
    rescue: str = ""
    llm_fields: frozenset = field(default_factory=frozenset)

    @property
    def enriched(self) -> bool:
        """是否有大模型成功补写的内容（>=2 个字段来自 LLM 视为 LLM 搭档卡）。"""
        return len(self.llm_fields) >= 2


@dataclass
class BrainChoice:
    text: str
    kind: str
    label: str
    note: str
    target_cue: int
    fallback: bool = False
    fallback_reason: str = ""


_STOP_CN = {
    "一个", "一种", "我们", "你们", "他们", "这个", "那个", "就是", "可以", "没有", "什么", "怎么",
    "这样", "那样", "因为", "所以", "但是", "如果", "已经", "还是", "不是", "进行", "通过", "以及",
    "自己", "每个", "所有", "之中", "之间", "作为", "成为", "对于", "关于", "起来", "下去", "来时", "此时此刻",
}

_STOP_EN = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "has", "have",
    "its", "not", "but", "can", "our", "you", "your", "they", "their", "them", "into", "about",
    "will", "would", "could", "should", "there", "when", "what", "which", "who", "how", "why",
}


def infer_cue_role(text: str, index: int, total: int, lang: str = "zh") -> str:
    s = text or ""
    if index == 0 and re.search(r"大家好|各位|尊敬|亲爱的|Hello|Dear", s, re.I):
        return "opening"
    if index == max(0, total - 1) and re.search(r"谢谢|感谢|最后|总之|让我们|谢谢大家|Thank", s, re.I):
        return "closing"
    if re.search(r"最后|总之|总而言之|未来|让我们共同|征程|明天会|In conclusion|Let us", s, re.I):
        return "closing"
    if re.search(r"山河|脊梁|义无反顾|挺身而出|担当|命运|呐喊|热血|信仰|梦想|伟大|奋斗|spirit|destiny", s, re.I):
        return "climax"
    if re.search(r"因为|所以|因此|数据|表明|研究|意味着|证明|百分之|\d+|because|data|therefore|study", s, re.I):
        return "argument"
    if re.search(r"那年|曾经|记得|故事|当时|画面|风雨|长河|夜里|后来|有一天|story|remember|once", s, re.I):
        return "story"
    return "plain"


def _content_words_cn(text: str) -> list[str]:
    words: list[tuple[int, str]] = []
    try:
        import jieba.posseg as pseg
        for w, flag in pseg.cut(text or ""):
            w = (w or "").strip()
            if not w or w in _STOP_CN or len(w) < 2:
                continue
            if not flag or flag[0] not in ("n", "v", "t", "a", "z"):
                continue
            pos = (text or "").find(w)
            words.append((pos, w))
    except Exception:
        words = []
    if not words:
        # jieba 不可用时的轻量兜底：按标点分句截取实词片段
        for seg in re.split(r"[，。；：、！？,.;:!?\s]+", text or ""):
            seg = re.sub(r"^(?:是|的|在|和|与|以|把|被|从|向)", "", seg.strip())
            if len(seg) >= 2:
                words.append(((text or "").find(seg), seg[:8]))
    out: list[str] = []
    seen: set[str] = set()
    for _, w in sorted(words, key=lambda item: item[0]):
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _content_words_en(text: str) -> list[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z'-]{1,}", text or "")
    out: list[str] = []
    seen: set[str] = set()
    for t in toks:
        low = t.lower()
        if low in _STOP_EN or low in seen:
            continue
        seen.add(low)
        out.append(t)
    return out


def _clauses(text: str, lang: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[，。；：！？\n,;:!?]+", text or "") if p.strip()]
    return parts or ([text.strip()] if (text or "").strip() else [])


def rule_brain_card(cue_index: int, text: str, prev_text: str = "", next_text: str = "",
                    role: str = "", lang: str = "zh") -> BrainCard:
    """不依赖大模型的即时兜底搭档卡：保证开讲瞬间就有“非整句照读”的提示可用。"""
    clean = clean_brain_text(text, lang) or (text or "").strip()
    role_val = role if role in BRAIN_ROLES else infer_cue_role(clean, cue_index, 99, lang)
    clauses = _clauses(clean, lang)
    if lang == "en":
        kws = _content_words_en(clean)
        core = " · ".join(kws[:3]) if kws else clean[:48]
        image = ", ".join(kws[:3]) if kws else clean[:36]
        first_c = clauses[0][:44]
        last_c = clauses[-1][-44:]
        bridge = f"Go from {first_c} to {last_c}" if len(clauses) > 1 else f"Keep going on {image}"
        para = ", ".join(kws[:4]) if kws else clean[:48]
        rescue = f"What really matters here is {last_c}" if last_c else core
        return BrainCard(cue_index, clean, role_val, core, image, bridge, para, rescue)

    kws = _content_words_cn(clean)
    core_kw = "、".join(kws[:3]) if kws else (clauses[0][:12])
    core_idea = f"重点是：{core_kw}"
    image_cue = "、".join(kws[:3]) if kws else clean[:14]
    first_cl = re.sub(r"^是(?=\S{3})", "", clauses[0])
    last_cl = clauses[-1]
    tail_phrase = _tail_by_words(last_cl, 12)
    head_phrase = first_cl[:12]
    if len(clauses) >= 2 and tail_phrase:
        bridge = f"先点{head_phrase}，再落到{tail_phrase}"
    else:
        bridge = f"顺着往下说，落到{tail_phrase or image_cue}"
    para = "、".join(kws[:4]) if len(kws) >= 2 else (tail_phrase or clean[:14])
    rescue = f"说到这儿，核心就是{ '、'.join(kws[:2]) if kws else core_kw }"
    return BrainCard(cue_index, clean, role_val, core_idea, image_cue, bridge, para, rescue)


def jieba_cut(s: str) -> list[str]:
    import jieba
    return list(jieba.cut(s))


def _tail_by_words(clause: str, max_chars: int = 12) -> str:
    """按 jieba 词边界取句尾短语，避免切出“肉之躯”“护这片”这类半截词。"""
    s = (clause or "").strip()
    if not s:
        return ""
    try:
        toks = [w for w in jieba_cut(s) if w.strip()]
    except Exception:
        toks = list(s)
    picked: list[str] = []
    total = 0
    for w in reversed(toks):
        if total + len(w) > max_chars and picked:
            break
        picked.append(w)
        total += len(w)
    out = "".join(reversed(picked)).strip("，,。；;：:、 ")
    out = re.sub(r"^[以从把被向对](?=.{4,})", "", out)
    return out or s[-max_chars:]


def build_brain_prompt(batch: list, language: str = "zh", prev_text: str = "", next_text: str = "") -> str:
    # 只放编号待生成句：3B 小模型容易把“上文/后文参考”原句误当成编号输入项并错位生成
    lines: list[str] = []
    if language == "en":
        for c in batch:
            lines.append(f"{c.index}: {c.text}")
        lines.append(
            f"There are {len(batch)} numbered lines above. Generate EXACTLY {len(batch)} cards "
            f'(one per line, i equals line number) and output ONLY a JSON object {{"cards":[...]}}.'
        )
        return "\n".join(lines)
    for c in batch:
        lines.append(f"{c.index}: {c.text}")
    lines.append(
        f"以上共 {len(batch)} 句（编号为 {batch[0].index} 到 {batch[-1].index}），请为每一句都生成一张搭档提词卡"
        f"（正好 {len(batch)} 张，一张不能少也不能多，i 必须严格等于对应行号，内容必须对应那一行的意思），"
        '只输出 {"cards":[...]} 格式的 JSON 对象。'
    )
    return "\n".join(lines)


def _extract_json_payload(raw: str) -> Any:
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    # 截取首个数组或对象块
    candidates = []
    a0, a1 = s.find("["), s.rfind("]")
    if 0 <= a0 < a1:
        candidates.append(s[a0:a1 + 1])
    o0, o1 = s.find("{"), s.rfind("}")
    if 0 <= o0 < o1:
        candidates.append(s[o0:o1 + 1])
    for c in candidates:
        try:
            return json.loads(c)
        except Exception:
            continue
    # 宽松逐对象恢复：小模型有时在数组末尾多输出逗号或说明文字
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", s):
        try:
            objs.append(json.loads(m.group(0)))
        except Exception:
            pass
    return objs if objs else None


def _field_affinity(val: str, source: str, lang: str = "zh") -> float:
    """提示文本在多大程度上能在某句原稿中找到词汇依据（用于发现跨句错位）。"""
    if not val or not source:
        return 0.0
    if lang == "en":
        vw = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", val) if w.lower() not in _STOP_EN}
        sw = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", source) if w.lower() not in _STOP_EN}
        if not vw:
            return 0.0
        return len(vw & sw) / max(1, len(vw))
    v = normalize_text(val)
    s = normalize_text(source)
    if not v or not s:
        return 0.0
    sm = difflib.SequenceMatcher(None, v, s, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return matched / max(1, len(v))


def parse_brain_response(raw: str, cues: dict[int, str], lang: str = "zh",
                         context: str = "", nearby_cues: Optional[dict[int, str]] = None
                         ) -> dict[int, dict[str, str]]:
    """解析模型 JSON 为 {cue_index: {字段: 文本}}，带逐字段跨句归属度校验与自动归位。

    小模型偶尔把第 k 句内容错标到别的 i：若某字段在相邻其他原句上的词汇依据显著高于当前句，
    则不放进当前句（避免卡住 A 句耳机却提示 B 句），能确定归属句则归位，否则丢弃用规则卡补位。
    """
    payload = _extract_json_payload(raw)
    items: list[tuple[Optional[int], dict]] = []
    _all_field_keys = [k for ks in FIELD_ALIASES.values() for k in ks]
    if (isinstance(payload, dict)
            and any(k in payload for k in _all_field_keys)
            and any(k in payload for k in ("i", "index", "cue", "cue_index"))):
        try:
            _si = int(payload.get('i', payload.get('index', payload.get('cue', payload.get('cue_index')))))
        except (TypeError, ValueError):
            _si = None
        items.append((_si, payload))
        payload = []
    if isinstance(payload, dict):
        inner = None
        for key in ("cards", "hints", "results", "items", "data"):
            if isinstance(payload.get(key), list):
                inner = payload[key]
                break
        if inner is not None:
            payload = inner
        else:
            for k, v in payload.items():
                if isinstance(v, dict):
                    idx_k = None
                    try:
                        idx_k = int(k)
                    except (TypeError, ValueError):
                        pass
                    items.append((idx_k, v))
            payload = []
    if isinstance(payload, list):
        for it in payload:
            if isinstance(it, dict):
                raw_i = it.get("i", it.get("index", it.get("cue", it.get("cue_index"))))
                try:
                    idx = int(raw_i)
                except (TypeError, ValueError):
                    idx = None
                items.append((idx, it))

    ref_pool = nearby_cues if nearby_cues else cues
    direct: dict[int, dict[str, str]] = {}
    redirects: list[tuple[str, str, int]] = []

    for idx, it in items:
        if idx is None or idx not in cues:
            continue
        src = cues[idx]
        fields_out: dict[str, str] = {}
        role_val = it.get("role")
        role_ok = isinstance(role_val, str) and role_val.strip().lower() in BRAIN_ROLES
        for fname, aliases in FIELD_ALIASES.items():
            val = None
            for ak in aliases:
                if ak in it and it[ak] is not None:
                    val = it[ak]
                    break
            basic = _basic_brain_field_text(fname, val, src, lang)
            if not basic:
                continue
            # 先做跨句归属判定（只看基础文本特征），再对真正归属句做原句照抄/数字事实护栏校验
            cur_aff = _field_affinity(basic, src, lang)
            owner_ci = idx
            best_aff = cur_aff
            for other_ci, other_src in ref_pool.items():
                if other_ci == idx:
                    continue
                a = _field_affinity(basic, other_src, lang)
                if a > best_aff:
                    best_aff = a
                    owner_ci = other_ci
            redirected = bool(owner_ci != idx and best_aff >= 0.40 and best_aff >= cur_aff + 0.18)
            check_src = ref_pool.get(owner_ci, src)
            ok = validate_brain_field(fname, basic, check_src, lang, context)
            if not ok:
                continue
            if redirected:
                redirects.append((fname, ok, owner_ci))
            else:
                fields_out[fname] = ok
        if fields_out:
            if role_ok:
                fields_out["role"] = role_val.strip().lower()
            direct[idx] = fields_out

    # 直接为本句生成的字段优先，错位归位字段仅补空缺
    out = {ci: dict(f) for ci, f in direct.items()}
    for fname, val, target_ci in redirects:
        if target_ci in ref_pool and fname not in out.get(target_ci, {}):
            out.setdefault(target_ci, {})[fname] = val
    return out


def compose_brain_card(rule_card: BrainCard, llm_fields: dict[str, str], lang: str = "zh") -> BrainCard:
    """在规则兜底卡之上叠加通过护栏的 LLM 字段，未通过的字段自动用规则卡补位。"""
    role = llm_fields.get("role", rule_card.role)
    if role not in BRAIN_ROLES:
        role = rule_card.role
    vals: dict[str, str] = {}
    used: set[str] = set()
    for fname in ("core_idea", "image_cue", "bridge", "paraphrase", "rescue"):
        v = validate_brain_field(fname, llm_fields.get(fname), rule_card.source, lang)
        if v:
            vals[fname] = v
            used.add(fname)
        else:
            vals[fname] = getattr(rule_card, fname)
    return BrainCard(
        cue_index=rule_card.cue_index,
        source=rule_card.source,
        role=role,
        core_idea=vals["core_idea"],
        image_cue=vals["image_cue"],
        bridge=vals["bridge"],
        paraphrase=vals["paraphrase"],
        rescue=vals["rescue"],
        llm_fields=frozenset(used),
    )


# ------------------------------------------------------------------ 现场感知选择
def _norm_prefix_match_len(partial_norm: str, rem_norm: str) -> int:
    """从实时 partial 尾部估计在剩余原稿中又多讲了多少字符（容错同音/近音替换）。"""
    if not partial_norm or not rem_norm:
        return 0
    p = partial_norm[-40:]
    max_k = min(len(p), len(rem_norm), 36)
    for k in range(max_k, 3, -1):
        cand_p = p[-min(len(p), k + 3):]
        cand_r = rem_norm[:k]
        ratio = difflib.SequenceMatcher(None, cand_p, cand_r, autojunk=False).ratio()
        if ratio >= 0.84:
            # 在比例达标区间里取匹配最好的长度，避免过度外推
            return k
    return 0


def _norm_offset_to_raw(cue_text: str, norm_consumed: int) -> int:
    cnt = 0
    for i, ch in enumerate(cue_text or ""):
        if ch.isalnum():
            cnt += 1
            if cnt >= norm_consumed:
                return i + 1
    return len(cue_text or "")


def _best_catch_up_cue(partial: str, script: Any, base_idx: int, lang: str) -> Optional[int]:
    """如果实时 partial 明显更贴合后面 1~3 句，返回那句的下标（搭档顺势接思路，不拉人回头）。"""
    if not partial or script is None or not getattr(script, "cues", None):
        return None
    min_chars = 10 if lang != "en" else 18
    p_norm = normalize_text(partial)
    if len(p_norm) < min_chars:
        return None
    frag = p_norm[-30:] if lang != "en" else " ".join(partial.lower().split()[-8:])
    if lang == "en":
        # 英文用单词集合命中率更稳
        fw = set(re.findall(r"[a-z]{3,}", frag.lower()))
        if len(fw) < 4:
            return None

        def score(cue_text: str) -> float:
            cw = set(re.findall(r"[a-z]{3,}", (cue_text or "").lower()))
            return len(fw & cw) / max(1, len(fw))
    else:
        def score(cue_text: str) -> float:
            cn = normalize_text(cue_text)
            sm = difflib.SequenceMatcher(None, frag, cn, autojunk=False)
            return sum(b.size for b in sm.get_matching_blocks()) / max(1, len(frag))

    cues = script.cues
    cur_score = score(cues[base_idx].text) if 0 <= base_idx < len(cues) else 0.0
    best_j = None
    best_s = cur_score
    for j in range(base_idx + 1, min(len(cues), base_idx + 5)):
        s = score(cues[j].text)
        if s >= 0.66 and s >= best_s + 0.20:
            best_s = s
            best_j = j
    return best_j


def _clean_join_landing(rem_text: str, lang: str) -> str:
    clauses = _clauses(rem_text, lang)
    frag = ""
    for idx_c, cl in enumerate(clauses):
        if _norm_len(cl) >= 4 or idx_c == len(clauses) - 1:
            frag = cl
            if _norm_len(frag) < 6 and idx_c + 1 < len(clauses):
                frag = f"{frag}，{clauses[idx_c + 1]}"
            break
    if not frag:
        frag = clauses[0] if clauses else rem_text.strip()
    frag = frag.strip("，,。；;：: ")
    if lang != "en" and _norm_len(frag) > 20:
        frag = frag[:20].rstrip("，,。；;：:、 ")
    return f"接着往下：{frag}" if lang != "en" else f"Carry on: {frag}"


def _norm_len_text(s: str) -> str:
    return normalize_text(s)


def select_brain_hint(
    card: BrainCard,
    *,
    script: Any = None,
    brain_card_fn: Optional[Callable[[int], BrainCard]] = None,
    pos: int = 0,
    partial: str = "",
    heard_tail: str = "",
    attempt: int = 0,
    stall_seconds: float = 0.0,
    is_repeat: bool = False,
    manual: bool = False,
    persona: str = "warm",
    paraphrase_ok: bool = True,
    rescue_ok: bool = True,
    lang: str = "zh",
) -> BrainChoice:
    """根据现场卡壳状态、已讲进度与人设，像真人搭档一样选择此刻最合适的提醒。"""
    persona = persona if persona in BRAIN_PERSONAS else "warm"
    if lang != "en":
        lang = "en" if (not re.search(r"[\u4e00-\u9fff]", card.source or "") and re.search(r"[A-Za-z]", card.source or "")) else "zh"
    target_idx = int(card.cue_index)
    cue = None
    pos_in_cue = int(pos or 0)
    if script is not None and getattr(script, "cues", None) and 0 <= target_idx < len(script.cues):
        cue = script.cues[target_idx]
        pos_in_cue = max(0, min(cue.char_count, int(pos) - int(cue.char_start)))

    # 1) 已经跳到后面讲了：顺着用户当前的思路接，绝不往回拉
    live_check = (partial or "").strip() or (heard_tail or "").strip()
    jump_idx = _best_catch_up_cue(live_check, script, target_idx, lang)
    if jump_idx is not None and brain_card_fn is not None:
        next_card = brain_card_fn(jump_idx)
        text = next_card.bridge or next_card.image_cue or next_card.core_idea
        return BrainChoice(
            text=text, kind="catch_up", label="顺接思路",
            note="搭档发现你顺着意思讲到后面了，直接接你现在的位置，不让你回头念",
            target_cue=jump_idx,
        )

    eff_consumed = pos_in_cue
    progress_in_cue = (eff_consumed / max(1, cue.char_count)) if cue is not None else 0.0
    if cue is not None and partial and pos_in_cue < cue.char_count:
        base_norm = normalize_text(cue.text)[:pos_in_cue]
        rem_norm = normalize_text(cue.text)[len(base_norm):]
        extra = _norm_prefix_match_len(normalize_text(partial), rem_norm)
        eff_consumed = min(cue.char_count, pos_in_cue + extra)
        progress_in_cue = eff_consumed / max(1, cue.char_count)

    # 2) 当前这句只剩结尾：只接后半句落点，避免重复用户已说内容
    if cue is not None and 0.42 <= progress_in_cue < 0.86 and not manual:
        raw_off = _norm_offset_to_raw(cue.text, eff_consumed)
        rem_text = (cue.text or "")[raw_off:]
        if _norm_len(rem_text) >= 4:
            return BrainChoice(
                text=_clean_join_landing(rem_text, lang), kind="landing", label="后半句接应",
                note="你已经讲了这句的大半，搭档只接后半句帮你收住，不让你从头重念",
                target_cue=target_idx,
            )

    # 3) 这句已基本讲完：直接铺垫下一句
    if (cue is not None and progress_in_cue >= 0.86 and brain_card_fn is not None
            and target_idx + 1 < len(script.cues)):
        nxt = brain_card_fn(target_idx + 1)
        text = nxt.bridge or nxt.image_cue or nxt.paraphrase
        return BrainChoice(
            text=text, kind="next_bridge", label="铺垫下一句",
            note="这句快讲完了，搭档提前帮你把下一句的话头递过来",
            target_cue=target_idx + 1,
        )

    # 4) 大冷场 / 连续卡壳 / 主动求救：给能圆场的过渡话或直白接话，先把台救回来
    if manual or attempt >= 2:
        if rescue_ok and card.rescue:
            note = ("你主动喊提示，搭档给一句自然过渡话帮你圆回这句，不显得背不出"
                    if manual else
                    f"这句已经提醒过 {attempt} 次还没接上，搭档帮你把冷场圆成自然的停顿强调")
            return BrainChoice(card.rescue, "rescue", "冷场救场" if not manual else "搭档救急", note, target_idx)
        if paraphrase_ok and card.paraphrase:
            return BrainChoice(
                card.paraphrase, "paraphrase", "搭档救急",
                "已经卡了好几轮，直接给一句意思相同、顺口好说的人话帮你接回去",
                target_idx,
            )
        return _script_fallback(card, eff_consumed if cue else 0, lang, "已关闭口语改写与冷场救场，回退原句片段兜底")

    # 5) 第二次提醒还没接上：从“轻点线索”升级为“直接给口语接话/核心意思”
    if attempt == 1:
        if paraphrase_ok and card.paraphrase and "paraphrase" in card.llm_fields:
            return BrainChoice(
                card.paraphrase, "paraphrase", "口语接话",
                "刚才给的线索还没让你接上，这次直接给一句意思一样、更好说出口的话",
                target_idx,
            )
        # LLM 的整句改写没过护栏时，优先用同样经过大模型加工的救场/思路句，不念规则顿号关键词串
        if paraphrase_ok and card.rescue and "rescue" in card.llm_fields:
            return BrainChoice(
                card.rescue, "paraphrase", "搭档接话",
                "刚才的线索没接上，搭档换一句更顺嘴的话帮你把这句意思递出来",
                target_idx,
            )
        if card.bridge and "bridge" in card.llm_fields:
            return BrainChoice(
                card.bridge, "bridge", "思路引子",
                "再点一下这句的逻辑走向，顺着它把后半截接出来",
                target_idx,
            )
        cue_bridge = card.bridge or card.core_idea
        return BrainChoice(
            cue_bridge, "bridge", "要点串联",
            "这句先用思路引子帮你串起首尾，不落回原句照读",
            target_idx,
        )

    # 6) 第一次轻卡：按搭档人设给“有灵魂的第一推”
    if persona == "coach":
        return BrainChoice(
            card.bridge, "bridge", "导演点拨",
            "刚停顿，导演式搭档只点逻辑走向，把思考空间留给你",
            target_idx,
        )
    if persona == "eloquent":
        if paraphrase_ok and card.paraphrase and "paraphrase" in card.llm_fields:
            return BrainChoice(
                card.paraphrase, "inspire", "表达灵感",
                "搭档给你一句更顺口、更有感染力的说法引子，接住就能往下讲",
                target_idx,
            )
        return BrainChoice(card.bridge, "bridge", "灵感引子", "搭档给你一个顺承上一句的思路走向", target_idx)

    # 默认 warm（温暖搭档）：优先递 LLM 画面钩子；若画面字段尚未由大模型写好，用通顺的思路走向引子而非顿号词串
    if "image_cue" in card.llm_fields and card.image_cue:
        img = card.image_cue
        if lang == "en":
            text = img if re.match(r"^(?:Think|Picture|Imagine|See)\b", img, re.I) else f"Think of: {img}"
        else:
            text = img if re.match(r"^(?:想想|想象|记得|看看|想到)", img) else f"想想：{img}"
        return BrainChoice(
            text, "image", "画面提示",
            f"刚停住，{BRAIN_PERSONA_LABELS[persona]}先递一个画面线索，让你自己想起来",
            target_idx,
        )
    text = card.bridge or card.core_idea or card.image_cue
    return BrainChoice(
        text, "bridge", "思路引子",
        "画面线索还在用大模型备写，先给你一个思路走向引子帮你顺下去",
        target_idx,
    )


def _script_fallback(card: BrainCard, consumed: int, lang: str, reason: str) -> BrainChoice:
    src = card.source or ""
    raw_off = _norm_offset_to_raw(src, consumed) if consumed > 0 else 0
    rem = src[raw_off:].strip()
    if not rem:
        rem = src.strip()
    cut = _clauses(rem, lang)[0][:20] if lang != "en" else " ".join(rem.split()[:8])
    text = cut or src[:20]
    return BrainChoice(text, "fallback_script", "原句兜底", reason, card.cue_index, True, reason)


def lookahead_candidates(card: BrainCard, persona: str = "warm", paraphrase_ok: bool = True,
                         rescue_ok: bool = True, lang: str = "zh") -> list[str]:
    """返回某句最值得提前 TTS 预合成的搭档提示候选（首选提示 + 二档接话 + 救场句，去重）。"""
    first = select_brain_hint(
        card, pos=0, attempt=0, persona=persona,
        paraphrase_ok=paraphrase_ok, rescue_ok=rescue_ok, lang=lang,
    ).text
    out: list[str] = []
    for t in (first, card.paraphrase if paraphrase_ok else "", card.rescue if rescue_ok else "", card.bridge):
        t = (t or "").strip()
        if t and t not in out:
            out.append(t)
    return out

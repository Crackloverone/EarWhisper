"""答辩问答助听：实时捕捉评委问题，抽取题型/关键词/回答骨架/稿本依据并生成耳返提示。

设计为独立于 CoachSession 的一路轻量流式识别：
- 汇报结束进入 qa 阶段后由 WebSocket 激活；
- 评委讲话 partial 实时推送，停顿或引擎 endpoint 后生成提示卡；
- 主讲人自己的回答通过声纹相似度跳过，不刷提示；
- 规则版先生成提示卡并立即播报，LLM 可选做后台压缩更新（不得编造事实）。
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import unicodedata
from typing import Any, Optional

import numpy as np

from .config import DEFAULT_VOICE, settings
from .lang import is_english_dominant
from .script_model import normalize_text

try:  # 可选依赖：jieba 用于中文关键词与术语抽取
    import jieba  # type: ignore
    import jieba.posseg as pseg  # type: ignore
    jieba.setLogLevel(60)
except Exception:  # pragma: no cover - 无 jieba 时走正则兜底
    jieba = None
    pseg = None


_STOPWORDS = set("""
的 了 是 在 和 与 及 或 也 就 都 而 但 但是 如果 那么 这个 那个 这些 那些 我们 你们 他们 她们 它们
老师 评委 同学 请问 请 一下 一个 一些 一种 可以 能够 有没有 是不是 怎么 怎样 如何 为什么 为何 什么
哪些 哪个 多少 吗 呢 吧 啊 嗯 把 被 对 对于 关于 以及 然后 其实 就是 还是 或者 而且 因为 所以
这里 那里 这样 那样 时候 方面 情况 问题 内容 部分 主要 具体 简单 一下 说说 谈谈 讲讲 介绍 解释 说明
请问您 请您 请你 您 你 我 他 她 它 这 那 有 没有 做 做了 使用 用的 采用 通过 进行 实现 需要 应该
可能 比较 非常 很多 较多 较少 一定 相关 相应 目前 现在 之后 之前 最后 首先 其次 另外 同时
""".split())

_EN_STOP = set("""
a an the is are was were be been being am do does did done have has had of to in on for with about
and or but if then so this that these those it its you your we our they their he she his her
why how what which who whom when where can could would should will shall may might please explain
tell describe give talk discuss question answer ok okay yes no just very really more less
""".split())

_QUESTION_PATTERNS = [
    r"为什么", r"为何", r"怎么", r"怎样", r"如何", r"什么", r"什么是", r"哪些", r"哪个", r"哪里",
    r"多少", r"几", r"是否", r"有没有", r"是不是", r"能不能", r"能否", r"可不可以", r"可不可行",
    r"请问", r"请解释", r"请说明", r"请介绍", r"请谈", r"请你", r"请您", r"说说", r"谈谈", r"解释一下",
    r"介绍一下", r"说明一下", r"对不对", r"是不是这样", r"吗(?=[？?。！!\s]|$)",
]

_EN_QUESTION_PATTERNS = [
    r"\bwhy\b", r"\bhow\b", r"\bwhat\b", r"\bwhich\b", r"\bwho\b", r"\bwhen\b", r"\bwhere\b",
    r"\bcan you\b", r"\bcould you\b", r"\bwould you\b", r"\bplease\b", r"\bexplain\b",
    r"\bis it\b", r"\bare there\b", r"\bdo you\b", r"\bdid you\b", r"\bdoes\b", r"\bhow much\b",
]

# 题型规则：顺序即同分时的优先级；patterns 同时用于线索捕获（中文）
_CATEGORIES = [
    {
        "type": "stress",
        "label": "压力追问",
        "label_en": "Challenge follow-up",
        "patterns": [r"真的", r"确定吗", r"怎么可能", r"难道", r"是不是", r"有没有", r"为什么没有",
                     r"为什么不用", r"凭什么", r"质疑", r"重复", r"抄袭", r"类似", r"区别不大",
                     r"意义不大", r"必要性", r"真的有效", r"有没有意义"],
        "skeleton": ["稳住结论", "用证据回应", "未做就坦言补救"],
        "skeleton_en": ["Hold your conclusion", "Back it with evidence", "Admit gaps and give a fix"],
    },
    {
        "type": "experiment",
        "label": "实验与数据",
        "label_en": "Experiment & data",
        "patterns": [r"实验", r"消融", r"对比", r"基线", r"baseline", r"数据", r"指标", r"准确率",
                     r"召回", r"精确率", r"f1", r"参数量", r"延迟", r"耗时", r"测试集", r"数据集",
                     r"样本", r"提升", r"下降", r"多少", r"百分比", r"数值", r"误差", r"帧率", r"速度",
                     r"结果", r"performance", r"accuracy", r"ablation", r"latency", r"metric"],
        "skeleton": ["说实验设置", "报关键数值", "讲对比结论"],
        "skeleton_en": ["State the setup", "Give key numbers", "Explain the comparison"],
    },
    {
        "type": "innovation",
        "label": "创新与贡献",
        "label_en": "Novelty & contribution",
        "patterns": [r"创新", r"亮点", r"贡献", r"优势", r"区别", r"不同", r"新意", r"原创", r"特色",
                     r"突破", r"改进点", r"相比", r"novel", r"innovation", r"contribution", r"advantage"],
        "skeleton": ["一句话讲差异", "讲解决什么问题", "对比已有方案"],
        "skeleton_en": ["One-line difference", "What problem it solves", "Compare with prior work"],
    },
    {
        "type": "concept",
        "label": "概念与原理",
        "label_en": "Concept & principle",
        "patterns": [r"什么是", r"是什么", r"解释", r"概念", r"定义", r"含义", r"原理", r"机制",
                     r"为什么", r"流程", r"步骤", r"介绍一下", r"如何实现", r"怎么实现", r"怎么工作",
                     r"what is", r"explain", r"definition", r"principle", r"concept"],
        "skeleton": ["先下定义", "讲原理或流程", "举稿本例子"],
        "skeleton_en": ["Define it first", "Explain the mechanism", "Give a script example"],
    },
    {
        "type": "method",
        "label": "方法与方案",
        "label_en": "Method & design",
        "patterns": [r"方法", r"模型", r"算法", r"架构", r"为什么选", r"为何选", r"不用", r"替代",
                     r"比较", r"优缺点", r"方案", r"模块", r"设计", r"技术路线", r"为什么这么",
                     r"method", r"model", r"algorithm", r"architecture", r"trade-?off", r"approach"],
        "skeleton": ["先给结论", "讲选择理由", "对比替代方案"],
        "skeleton_en": ["Give the conclusion", "Why this choice", "Compare alternatives"],
    },
    {
        "type": "workload",
        "label": "工作量与分工",
        "label_en": "Workload & ownership",
        "patterns": [r"工作量", r"做了哪些", r"负责", r"分工", r"几个人", r"几篇", r"周期", r"时间",
                     r"多久", r"花了多少", r"主要工作", r"自己做了什么", r"workload", r"your part",
                     r"who did", r"how long", r"timeline"],
        "skeleton": ["列负责模块", "讲难点", "说结果产出"],
        "skeleton_en": ["List your modules", "Key difficulty", "Results delivered"],
    },
    {
        "type": "limitation",
        "label": "不足与展望",
        "label_en": "Limitation & outlook",
        "patterns": [r"不足", r"局限", r"缺点", r"问题", r"改进", r"优化", r"下一步", r"展望",
                     r"未来", r"边界", r"风险", r"如何改进", r"怎么改进", r"哪些不足",
                     r"limitation", r"weakness", r"future work", r"improve", r"next step", r"drawback"],
        "skeleton": ["承认不足", "说明原因边界", "给改进计划"],
        "skeleton_en": ["Acknowledge the gap", "Explain the boundary", "Give next steps"],
    },
]

_GENERIC_CUES = set("""
多少 什么 为什么 为何 怎么 怎样 如何 是不是 有没有 能不能 请问 解释 说明 介绍 一下 哪些 哪个
什么 是什么 什么是 如何实现 怎么实现 怎么做 如何做 结果 数据 实验 方法 模型 设计 优势
不用 为什么选 为何选 为什么没有 为什么不用
""".split())

_CN_NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|ms|秒|毫秒|倍|万|次|帧|fps)?", re.IGNORECASE)
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#._-]*")
_CN_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]{2,12}")
# 领域术语常见结尾字（用于从稿件中切出 2-5 字复合术语，如 参数量/消融实验/声纹门控）
_TERM_SUFFIX = set("量率度数法器型阵门控置醒验点性力集图表流端别计构层词句段组值比差列齐模态化网")
_TERM_BAD_START = set("的了是在和与及或也就都而但我你他她它这那有把被对让给从到很没吗呢吧啊为等做用可能要会")
_TERM_BAD_CHARS = set("的了是在和与及或也就都而但我你他她它这那有把被对让给从到很没吗呢吧啊为等做用可能要会包含三个线")
_QUESTION_PREFIX_RE = re.compile(r"^(为什么|为何|怎么|怎样|如何|是不是|有没有|能不能|可不可以|哪些|哪个|多少|是否|请问)")


def _dedupe_keep(values, limit: int = 6) -> list[str]:
    """去重并合并子串碎片：后到的更长词会替换已保留的短词（如 数量 → 参数量）。"""
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        s = (v or "").strip()
        if not s:
            continue
        key = s.lower()
        if key in seen or key in _STOPWORDS or key in _EN_STOP:
            continue
        if len(s) == 1 and not (s.isupper() or s.isdigit()):
            continue
        # 已有更长关键词包含当前短词：跳过
        if any(len(s) >= 2 and len(x) >= 2 and s in x for x in out):
            continue
        # 当前词包含已有短词：替换为更完整的关键词
        replaced = False
        for i, old in enumerate(list(out)):
            if len(old) >= 2 and len(s) > len(old) and old in s:
                out[i] = s
                seen.add(key)
                replaced = True
                break
        if replaced:
            if len(out) >= limit:
                out = out[:limit]
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _segment_tags(text: str) -> list[str]:
    """中文分词并保留名词/术语类词；无 jieba 时用正则兜底。"""
    if not text:
        return []
    text = unicodedata.normalize("NFKC", text)
    tokens: list[str] = []
    if pseg is not None:
        try:
            for word, flag in pseg.cut(text):
                w = (word or "").strip()
                if len(w) < 2 and not (w.isascii() and w.isupper()):
                    continue
                if flag.startswith(("n", "vn", "nz", "eng", "j", "l", "i")):
                    tokens.append(w)
        except Exception:
            tokens = []
    if not tokens and jieba is not None:
        try:
            tokens = [w for w in jieba.lcut(text) if len(w) >= 2]
        except Exception:
            tokens = []
    if not tokens:
        tokens = _LATIN_RE.findall(text) + _CN_CHUNK_RE.findall(text)
    out: list[str] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if re.fullmatch(r"[A-Za-z]+", t) and t.lower() in _EN_STOP:
            continue
        if t in _STOPWORDS or t.lower() in _EN_STOP:
            continue
        if len(t) >= 2 or (t.isascii() and t.isupper()):
            out.append(t)
    return out


def extract_script_terms(script, limit: int = 60) -> list[str]:
    """从答辩稿抽取术语/关键词表，用于问题关键词命中与识别热词。"""
    text = getattr(script, "raw_text", "") or ""
    if not text:
        return []
    counts: dict[str, int] = {}
    order: list[str] = []
    display: dict[str, str] = {}

    def _add(term: str, weight: int = 1) -> None:
        t = (term or "").strip(" \t\r\n“”\"'‘’《》()（）,，.。;；:：")
        if not t or len(t) < 2 or t.lower() in _EN_STOP or t in _STOPWORDS:
            return
        if len(t) > 24:
            return
        key = t.lower()
        if key not in counts:
            order.append(key)
            counts[key] = 0
            display[key] = t
        counts[key] += weight

    # 引号/书名号内的专有名词权重最高
    for m in re.finditer(r"[“\"《]([^”\"》]{2,16})[”\"》]", text):
        _add(m.group(1), 5)
    # 英文术语、模型名、指标名
    for m in _LATIN_RE.finditer(text):
        t = m.group(0)
        if len(t) >= 2 and not t.lower() in _EN_STOP:
            _add(t, 2)
    # 领域复合术语：按常见结尾字切 2-5 字短语（参数量、消融实验、声纹门控、麦克风阵列）
    # 只保留能从稿件中某个名词/术语词头起步的短语，避免切出“式语音识别”这类半截碎片
    base_tokens = _segment_tags(text)
    allowed_prefix2 = {t[:2] for t in base_tokens if len(t) >= 2}
    # 处理 jieba 把“参数量”切成“参(n)+数量(n)”的情况：允许单字名词 + 后续名词的首字作为词头
    if pseg is not None:
        try:
            pieces = [(w.strip(), f) for w, f in pseg.cut(text) if w.strip()]
            for (w1, f1), (w2, _f2) in zip(pieces, pieces[1:]):
                if len(w1) == 1 and f1.startswith("n") and len(w2) >= 2:
                    allowed_prefix2.add(w1 + w2[0])
        except Exception:
            pass
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for end in range(2, len(chunk) + 1):
            if chunk[end - 1] not in _TERM_SUFFIX:
                continue
            for length in (2, 3, 4, 5):
                start = end - length
                if start < 0:
                    continue
                phrase = chunk[start:end]
                if not phrase or phrase[0] in _TERM_BAD_START:
                    continue
                if phrase[:2] not in allowed_prefix2:
                    continue
                if any(ch in _TERM_BAD_CHARS for ch in phrase):
                    continue
                if all(ch in _STOPWORDS for ch in phrase):
                    continue
                _add(phrase, 3 if len(phrase) >= 3 else 2)
    # 中文名词/术语按出现频次排序
    for tok in base_tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]{2,10}", tok):
            _add(tok, 1)
    ordered = sorted(order, key=lambda k: (-counts[k], -len(k)))
    out: list[str] = []
    seen: set[str] = set()
    for key in ordered:
        if key in seen:
            continue
        seen.add(key)
        out.append(display.get(key, key))
        if len(out) >= limit:
            break
    return out


def question_score(text: str) -> int:
    """问题句检测打分：问号、疑问词、请求式提问均加分。"""
    q = (text or "").strip()
    if len(q) < 3:
        return 0
    score = 0
    if re.search(r"[?？]\s*$", q):
        score += 2
    elif "?" in q or "？" in q:
        score += 1
    hits = 0
    for pat in _QUESTION_PATTERNS:
        if re.search(pat, q):
            hits += 1
    low = q.lower()
    for pat in _EN_QUESTION_PATTERNS:
        if re.search(pat, low):
            hits += 1
    score += min(4, hits * 2)
    if re.search(r"(请你|请您|请解释|请说明|请介绍|请谈|能不能|能否|可不可以|说说|谈谈|给我讲|告诉我)", q):
        score += 2
    return score


def looks_like_question(text: str) -> bool:
    q = normalize_text(text)
    return len(q) >= 3 and question_score(text) >= 2


def _matched_cues(text: str, patterns: list[str]) -> list[str]:
    found: list[str] = []
    low = text.lower()
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            s = (m.group(0) or "").strip()
            if not s:
                continue
            if s.lower() in _GENERIC_CUES or s in _STOPWORDS:
                continue
            if _QUESTION_PREFIX_RE.match(s) or s.startswith(("这项", "这个", "这篇", "这部", "这块")):
                continue
            if len(s) < 2 and not (s.isascii() and s.isupper()):
                continue
            found.append(s)
        # 纯英文 pattern 也检查小写文本（re.IGNORECASE 已覆盖，此处仅防特殊字符）
        _ = low
    return _dedupe_keep(found, 6)


def classify_question(text: str) -> dict[str, Any]:
    """规则版题型识别，返回题型、中文标签、线索词与回答骨架。"""
    q = (text or "").strip()
    best: Optional[dict[str, Any]] = None
    best_score = 0
    best_cues: list[str] = []
    for cat in _CATEGORIES:
        # 计分用原始模式命中数（不被关键词过滤影响），线索词用于展示与检索
        hits = 0
        for pat in cat["patterns"]:
            if re.search(pat, q, re.IGNORECASE):
                hits += 1
        cues = _matched_cues(q, cat["patterns"])
        score = hits
        if score > best_score:
            best = cat
            best_score = score
            best_cues = cues
    if best is None or best_score <= 0:
        best = {
            "type": "general",
            "label": "综合追问",
            "label_en": "General follow-up",
            "patterns": [],
            "skeleton": ["先复述问题核心", "给结论", "补依据"],
            "skeleton_en": ["Restate the question", "Give the conclusion", "Support it with evidence"],
        }
        best_cues = []
    return {
        "type": best["type"],
        "label": best["label"],
        "label_en": best["label_en"],
        "cues": best_cues,
        "skeleton": list(best["skeleton"]),
        "skeleton_en": list(best["skeleton_en"]),
        "confidence": round(min(1.0, 0.45 + 0.15 * best_score), 2),
    }


def extract_keywords(question: str, terms: Optional[list[str]] = None,
                     matched_cues: Optional[list[str]] = None, limit: int = 6) -> list[str]:
    """从问题中提取关键实体：稿本术语优先，其次拉丁词/数字/中文名词与题型线索词。"""
    q = (question or "").strip()
    if not q:
        return []
    candidates: list[str] = []
    # 1) 稿本术语命中（长词优先）
    if terms:
        hit_terms = [t for t in terms if t and t.lower() in q.lower()]
        hit_terms.sort(key=lambda t: (-len(t), t.lower()))
        candidates.extend(hit_terms)
    # 2) 题型线索词（如 消融/参数量/对比）
    if matched_cues:
        candidates.extend(matched_cues)
    # 3) 英文/模型名（含单个大写字母如 模型B）
    candidates.extend([m.group(0) for m in _LATIN_RE.finditer(q)])
    # 4) 数字/百分比
    candidates.extend([m.group(0).strip() for m in _CN_NUM_RE.finditer(q)
                       if any(ch.isdigit() for ch in m.group(0))])
    # 5) 中文名词短语
    for tok in _segment_tags(q):
        if re.fullmatch(r"[\u4e00-\u9fff]{2,12}", tok):
            candidates.append(tok)
    # 去掉问句里的疑问词/泛词
    cleaned: list[str] = []
    for c in candidates:
        s = c.strip()
        if not s or s in _STOPWORDS or s.lower() in _EN_STOP or s.lower() in _GENERIC_CUES:
            continue
        if s in ("为什么", "为何", "怎么", "怎样", "如何", "什么", "哪些", "哪个", "多少"):
            continue
        cleaned.append(s)
    return _dedupe_keep(cleaned, limit)


def _snippet_around(text: str, keywords: list[str], width: int = 42) -> str:
    raw = (text or "").strip()
    if len(raw) <= width:
        return raw
    low = raw.lower()
    pos = -1
    for kw in keywords:
        k = (kw or "").strip().lower()
        if not k:
            continue
        idx = low.find(k)
        if idx >= 0 and (pos < 0 or len(k) > 1):
            pos = idx
            break
    if pos < 0:
        return raw[:width].rstrip() + "…"
    start = max(0, pos - width // 3)
    end = min(len(raw), start + width)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(raw) else ""
    return f"{prefix}{raw[start:end].strip()}{suffix}"


_MODULE_QUESTION_RE = re.compile(
    r"((哪些|哪几|哪几个|哪三个|哪四个|什么|几个|三个|四个|五个).{0,4}模块"
    r"|模块.{0,4}(组成|划分|构成|有哪些|包含|包括|是什么)"
    r"|(包含|分为|分成|分成哪|包括).{0,8}(哪些|哪几|哪几个|哪三个|哪四个|什么|几个|三个|四个)?模块"
    r"|组成|构成|子系统|组件|功能块|架构"
    r"|(哪些|哪几).{0,2}部分"
    r"|\b(what|which|list|name)\b.{0,24}\b(modules?|components?|subsystems?)\b"
    r"|consist|compris|subsystem|architecture)",
    re.IGNORECASE,
)
_MODULE_CUE_RE = re.compile(
    r"(模块|组成|构成|包含|分为|架构|子系统|组件|功能块|"
    r"\bmodules?\b|\bcomponents?\b|consist|compris|subsystem)",
    re.IGNORECASE,
)


def _is_module_question(question: str) -> bool:
    return bool(_MODULE_QUESTION_RE.search(question or ""))


def find_script_evidence(question: str, keywords: list[str], script,
                         top_k: int = 2) -> list[dict[str, Any]]:
    """在答辩稿 cue 中检索与问题最相关的段落（按关键词命中 + 字符 bigram 重叠）。"""
    cues = list(getattr(script, "cues", None) or [])
    if not cues:
        return []
    module_intent = _is_module_question(question)
    qnorm = normalize_text(question)
    qgrams = {qnorm[i:i + 2] for i in range(max(0, len(qnorm) - 1)) if len(qnorm) >= 2}
    kw_norms = [(kw, normalize_text(kw)) for kw in (keywords or [])]
    kw_norms = [(kw, n) for kw, n in kw_norms if n]
    results: list[dict[str, Any]] = []
    for idx, cue in enumerate(cues):
        ctext = getattr(cue, "text", "") or ""
        cnorm = normalize_text(ctext)
        if not cnorm:
            continue
        # 问“系统包含哪些模块/组成部分”时，只接受真正描述模块组成的稿本句，
        # 避免把“我做了提词系统/它会实时判断……”这类流程句误当成模块回答。
        if module_intent and not _MODULE_CUE_RE.search(ctext):
            continue
        hit_weight = 0.0
        head_weight = 0.0
        for kw, kn in kw_norms:
            if kn and kn in cnorm:
                hit_weight += 1.0 + min(1.0, len(kn) / 6.0)
                # 多段问答稿里答案常以题干主题开头；同一术语在段首出现时优先，
                # 避免正文顺带提及（如模块清单里一句“支持开口即打断”）抢走主题段落。
                pos = cnorm.find(kn)
                if pos <= 2:
                    head_weight = max(head_weight, 0.55)
                elif pos <= 14:
                    head_weight = max(head_weight, 0.3)
        denom = max(1.0, float(len(kw_norms)))
        score = hit_weight / denom + head_weight
        if qgrams and len(cnorm) >= 2:
            cgrams = {cnorm[i:i + 2] for i in range(len(cnorm) - 1)}
            if cgrams:
                overlap = len(qgrams & cgrams) / float(len(qgrams))
                score += 0.35 * overlap
        if score < 0.28:
            continue
        results.append({
            "cue_index": int(getattr(cue, "index", idx)),
            "cue_number": int(getattr(cue, "index", idx)) + 1,
            "text": _snippet_around(ctext, keywords),
            "score": round(float(score), 3),
        })
    results.sort(key=lambda r: (-r["score"], r["cue_index"]))
    if results:
        top_score = float(results[0]["score"])
        results = [r for r in results if float(r["score"]) >= max(0.28, top_score * 0.92)]
        # 多段落问答稿：每个段落本身就是一条完整回答，只保留最匹配段落，
        # 避免同一术语在别段顺带出现时混入另一条答案（如“开口打断响应 30ms”）。
        para_by_idx = {
            int(getattr(cue, "index", i)): getattr(cue, "paragraph", None)
            for i, cue in enumerate(cues)
        }
        if len(set(para_by_idx.values())) > 1:
            top_para = para_by_idx.get(int(results[0]["cue_index"]))
            same = [r for r in results if para_by_idx.get(int(r["cue_index"])) == top_para]
            if same:
                results = same
    return results[:max(1, top_k)]


_LEADING_CONNECTORS = ("所以", "因此", "而", "但", "不过", "同时", "并且", "而且", "另外", "首先", "其次", "最后")
_CONTINUATION_PREFIXES = ("它", "这", "该", "其", "因此", "所以", "而", "但", "不过", "只有", "才", "同时", "并且", "而且", "另外")
_EN_CONTINUATION_PREFIXES = ("it ", "this ", "that ", "which ", "so ", "and ", "but ", "therefore ", "then ")


def _split_clauses(text: str) -> list[str]:
    parts = re.split(r"[，,；;。！？!?]+|(?<!\d)\.(?!\d)", str(text or "").strip())
    return [p.strip(" \t\r\n：:") for p in parts if len(p.strip(" \t\r\n：:")) >= 2]


def _strip_leading_connector(text: str) -> str:
    t = str(text or "").strip()
    for conn in _LEADING_CONNECTORS:
        if t.startswith(conn) and len(t) > len(conn) + 2:
            return t[len(conn):].lstrip("，, ")
    return t


def _script_cue_map(script) -> tuple[list[tuple[int, str]], dict[int, int]]:
    """返回按顺序排列的 (cue_index, text) 与 cue_index→位置 的映射。"""
    ordered: list[tuple[int, str]] = []
    pos_by_idx: dict[int, int] = {}
    for pos, cue in enumerate(list(getattr(script, "cues", None) or [])):
        try:
            idx = int(getattr(cue, "index", pos))
        except Exception:
            idx = pos
        text = str(getattr(cue, "text", "") or "").strip()
        pos_by_idx[idx] = len(ordered)
        ordered.append((idx, text))
    return ordered, pos_by_idx


def _cue_answer_parts(question: str, keywords: list[str], evidence: list[dict[str, Any]],
                      script, english: bool = False):
    """从稿本依据提炼具体关键点与详细回答；只摘录稿本原句，不编造。"""
    if not evidence:
        return [], ""
    ordered, pos_by_idx = _script_cue_map(script)
    if not ordered:
        return [], ""

    # 1) 详细回答：把命中依据与其顺承句拼成完整可照读段落（合并跨 cue 的断句）
    raw_cues = list(getattr(script, "cues", None) or [])
    paragraphs = {getattr(c, "paragraph", None) for c in raw_cues}
    multi_para = len(paragraphs) > 1
    chunks: list[tuple[int, str]] = []
    used: set[int] = set()
    used_paras: set[Any] = set()
    for ev in evidence[:2]:
        try:
            idx = int(ev.get("cue_index"))
        except Exception:
            continue
        pos = pos_by_idx.get(idx)
        if pos is None or idx in used:
            continue
        # 多段落稿本（如「答辩 · 项目问答库」）：一个段落就是一条完整回答，直接取整段；
        # 单段落稿本保持按 cue 召回，避免把整篇稿子混成一条回答。
        para = getattr(raw_cues[pos], "paragraph", None) if pos < len(raw_cues) else None
        if multi_para and para is not None:
            if para in used_paras:
                continue
            used_paras.add(para)
            para_texts = [
                ordered[i][1]
                for i, cue in enumerate(raw_cues)
                if getattr(cue, "paragraph", None) == para and ordered[i][1]
            ]
            merged = (" " if english else "").join(para_texts).strip()
            if not merged:
                continue
            if not english:
                merged = _strip_leading_connector(merged)
            else:
                merged = re.sub(r"^(So|Therefore|And|But|Thus|Hence)[,\s]+", "", merged, flags=re.IGNORECASE)
            chunks.append((pos, merged))
            continue
        part_cues = [ordered[pos][1]]
        used.add(idx)
        cur_pos = pos
        while cur_pos + 1 < len(ordered) and len(part_cues) < 4:
            cur_text = part_cues[-1]
            nxt_idx, nxt_text = ordered[cur_pos + 1]
            if not nxt_text:
                break
            if english:
                cont = cur_text.rstrip().endswith((",", ";", ":")) or nxt_text.lower().startswith(_EN_CONTINUATION_PREFIXES)
            else:
                cont = (bool(cur_text) and cur_text[-1] in "，,、：:；;") or any(
                    nxt_text.startswith(p) for p in _CONTINUATION_PREFIXES
                )
            if not cont:
                break
            part_cues.append(nxt_text)
            used.add(nxt_idx)
            cur_pos += 1
        merged = " ".join(part_cues) if english else "".join(part_cues)
        if not english:
            merged = _strip_leading_connector(merged)
        else:
            merged = re.sub(r"^(So|Therefore|And|But|Thus|Hence)[,\s]+", "", merged, flags=re.IGNORECASE)
        chunks.append((pos, merged))
    chunks.sort(key=lambda item: item[0])
    detail = (" " if english else "").join(text for _, text in chunks if text).strip()
    if len(detail) > 600:
        detail = detail[:597].rstrip() + "…"

    # 2) 关键点：从详细回答中拆成可直接说出口的短句（最多 4 条）
    clauses: list[str] = []
    for _, chunk_text in chunks:
        for clause in _split_clauses(chunk_text):
            piece = clause if english else _strip_leading_connector(clause)
            if piece and piece not in clauses:
                clauses.append(piece)
    if len(clauses) > 4:
        kw_norms = [normalize_text(k) for k in (keywords or []) if normalize_text(k)]
        scored: list[tuple[float, int]] = []
        for i, piece in enumerate(clauses):
            pnorm = normalize_text(piece)
            score = sum(2.0 for kn in kw_norms if kn and kn in pnorm)
            score += 1.2 if re.search(r"\d", piece) else 0.0
            score += 0.6 if i == 0 or i == len(clauses) - 1 else 0.0
            score += min(len(piece), 24) / 100.0
            scored.append((score, i))
        keep = sorted(i for _, i in sorted(scored, key=lambda x: (-x[0], x[1]))[:4])
        clauses = [clauses[i] for i in keep]
    return clauses, detail


def _join_spoken(points: list[str], *, english: bool, limit: int) -> str:
    """按回答顺序取能放进长度预算的最长前缀，保证耳返要点连贯不跳条。"""
    sep = "; " if english else "；"
    usable = [p for p in points if p][:4]
    for n in range(len(usable), 0, -1):
        joined = sep.join(usable[:n])
        if len(joined) <= limit:
            return joined
    first = usable[0] if usable else ""
    if len(first) <= limit:
        return first
    return first[: max(0, limit - 1)].rstrip() + "…"


def _compose_spoken(label: str, keywords: list[str], points: list[str],
                    evidence: list[dict[str, Any]], english: bool = False) -> str:
    """耳返短句：直接播报回答关键点，不再播报题型/“关键词/思路”等空模板。"""
    if not evidence:
        return "Not in the script; do not invent facts." if english else "稿本未提及，如实说明，别编造。"
    body = _join_spoken(points, english=english, limit=150 if english else 84)
    if not body:
        return "Not in the script; do not invent facts." if english else "稿本未提及，如实说明，别编造。"
    text = f"Key points: {body}." if english else f"回答要点：{body}。"
    if len(text) > (170 if english else 96):
        text = text[: (167 if english else 93)].rstrip() + "…"
    return text


def build_hint_card(question: str, script, terms: Optional[list[str]] = None, *,
                    card_id: Optional[str] = None, created_at: Optional[float] = None,
                    english: Optional[bool] = None) -> dict[str, Any]:
    """生成一张完整的问答提示卡（纯规则、无外部依赖，耗时毫秒级）。"""
    q = (question or "").strip()
    cls = classify_question(q)
    keywords = extract_keywords(q, terms, cls["cues"])
    evidence = find_script_evidence(q, keywords, script)
    if english is None:
        try:
            from .lang import is_english_dominant
            # 中文问题里夹带 Whisper / Zipformer / TTS 等英文术语时仍按中文处理，
            # 只有中文几乎可忽略（纯英文/双语英文问句）才切英文提示。
            zh_chars = len(re.findall(r"[\u4e00-\u9fff]", q))
            english = bool(is_english_dominant(q) and zh_chars <= 2)
        except Exception:
            english = False
    label = cls["label_en"] if english else cls["label"]
    key_points, detailed_answer = _cue_answer_parts(q, keywords, evidence, script, english=bool(english))
    module_missing = _is_module_question(q) and not evidence
    if key_points:
        pts = key_points
    elif evidence:
        pts = [str(evidence[0].get("text") or "").strip()[:60]]
    elif english and module_missing:
        pts = ["The script does not specify the system modules", "Do not replace modules with workflow steps"]
    elif english:
        pts = ["Not in the script; state it honestly", "Do not invent facts"]
    elif module_missing:
        pts = ["稿本未提及系统模块组成", "不要用流程描述代替模块名称"]
    else:
        pts = ["稿本未提及，如实说明", "不要编造数据或结论"]
    if not detailed_answer:
        if english and module_missing:
            detailed_answer = (
                "The current script does not clearly list the system modules or components. "
                "Say honestly that the script does not specify them, and do not use workflow "
                "descriptions as module names; you may add the modules your real system has."
            )
        elif english:
            detailed_answer = (
                "The current script does not contain direct evidence for this question. "
                "State honestly that it is not covered and do not invent data or conclusions."
            )
        elif module_missing:
            detailed_answer = (
                "当前稿本没有明确写出系统由哪些模块组成（模块名称、各模块作用）。回答时请如实说明稿本未提及模块组成，"
                "不要用“做了提词系统 / 实时判断 / 提醒下一句”这类流程描述代替模块回答；可以补充你实际系统的模块划分。"
            )
        else:
            detailed_answer = (
                "当前稿本没有检索到与这个问题直接对应的内容。回答时请如实说明稿本未涉及，"
                "不要编造实验数据或结论；可以补充“这部分需要结合实际情况说明”。"
            )
    spoken = _compose_spoken(label, keywords, pts, evidence, english=bool(english))
    if module_missing:
        spoken = (
            "Modules are not specified in the script; state it honestly and do not invent them."
            if english else "稿本未提及模块组成，如实说明，别编造。"
        )
    now = time.time() if created_at is None else float(created_at)
    cid = card_id or f"qa_{int(now * 1000)}"
    return {
        "id": cid,
        "question": q,
        "question_type": cls["type"],
        "type_label": label,
        "cues": cls["cues"],
        "keywords": keywords,
        "points": pts,
        "detailed_answer": detailed_answer,
        "evidence": evidence,
        "spoken": spoken,
        "confidence": cls["confidence"],
        "llm_used": False,
        "answer_source": "script" if evidence else "none",
        "grounded": bool(evidence),
        "audio_url": None,
        "created_at": now,
        "answered": False,
    }


_LLM_SYSTEM = (
    "你是答辩问答助教。请只依据评委问题、答辩稿证据和规则提示卡，生成具体、可直接口述的回答。"
    "严禁编造答辩稿里没有的实验数据、结论或文献；稿本未提及的内容必须明确写“稿本未提及”。"
    "只输出一个 JSON 对象，不要 Markdown："
    "{\"keywords\":[\"关键词\"],\"points\":[\"具体回答关键点\"],\"detailed_answer\":\"详细回答\",\"spoken\":\"耳返播报短句\"}。"
    "要求：keywords 2-4 个；points 2-4 条，必须是从稿本证据提炼的具体事实（模块、数据、创新点等），"
    "禁止写“先下定义/讲原理/举例子”这类空泛骨架，每条不超过 24 个字；"
    "detailed_answer 60-130 字，完整、可直接照读；"
    "spoken 不超过 70 字，直接播报回答关键点，不播报题型或“关键词/思路”等模板词。"
)


_LLM_FALLBACK_SYSTEM = (
    "你是答辩问答助教。选手的答辩稿中没有检索到当前问题的直接依据。"
    "请用通用专业知识给出谨慎、可直接口述的补充回答，并明确标注这是模型补充、不是稿本原文。"
    "回答语言必须与评委问题一致。"
    "严禁编造选手的个人经历、项目实验数据、准确率、参数量、文献或未提供的实现细节；不确定时提示“请结合项目实际补充”。"
    "只输出一个 JSON 对象，不要 Markdown："
    "{\"keywords\":[\"关键词\"],\"points\":[\"具体回答关键点\"],\"detailed_answer\":\"详细回答\",\"spoken\":\"耳返播报短句\"}。"
    "要求：keywords 2-4 个；points 2-4 条，每条不超过 24 个字；detailed_answer 60-150 字；"
    "spoken 不超过 70 字，口语化，只播报最关键的 2-3 个要点，不播报“关键词/思路”等模板词。"
)


def _question_is_english(question: str) -> bool:
    q = question or ""
    return bool(re.search(r"[A-Za-z]{4,}", q) and not re.search(r"[\u4e00-\u9fff]", q))


def _extract_json_obj(raw: str) -> Optional[dict]:
    s = (raw or "").strip()
    if not s:
        return None
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(s[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def apply_llm_refinement(card: dict[str, Any], raw: str, *, provider: str = "", model: str = "") -> Optional[dict[str, Any]]:
    """校验并应用 LLM 压缩结果；格式不合法返回 None（保留规则卡）。"""
    obj = _extract_json_obj(raw)
    if not obj:
        return None
    keywords = [str(x).strip()[:20] for x in (obj.get("keywords") or []) if str(x).strip()]
    points = [str(x).strip()[:28] for x in (obj.get("points") or []) if str(x).strip()]
    if not points and not keywords:
        return None
    updated = dict(card)
    if keywords:
        updated["keywords"] = _dedupe_keep(keywords, 5)
    if points:
        updated["points"] = points[:4]
    detailed = str(obj.get("detailed_answer") or "").strip()
    if detailed:
        updated["detailed_answer"] = detailed[:400]
    spoken = str(obj.get("spoken") or "").strip()
    if not spoken:
        spoken = _compose_spoken(
            updated.get("type_label") or "追问", updated.get("keywords") or [],
            updated.get("points") or [], updated.get("evidence") or [],
            english=_question_is_english(str(updated.get("question") or "")),
        )
    updated["spoken"] = spoken[:110]
    updated["llm_used"] = True
    if provider:
        updated["llm_provider"] = provider
    if model:
        updated["llm_model"] = model
    return updated


def apply_llm_fallback(card: dict[str, Any], raw: str, *, provider: str = "", model: str = "") -> Optional[dict[str, Any]]:
    """校验并应用“稿本外模型补充”回答；必须明确标注非稿本依据。"""
    obj = _extract_json_obj(raw)
    if not obj:
        return None
    keywords = [str(x).strip()[:20] for x in (obj.get("keywords") or []) if str(x).strip()]
    points = [str(x).strip()[:28] for x in (obj.get("points") or []) if str(x).strip()]
    detailed = str(obj.get("detailed_answer") or "").strip()
    if not points and not detailed:
        return None
    updated = dict(card)
    if keywords:
        updated["keywords"] = _dedupe_keep(keywords, 5)
    if points:
        updated["points"] = points[:4]
    english = _question_is_english(str(card.get("question") or ""))
    detail_prefix = "Model supplement (not from the script): " if english else "模型补充（非稿本依据）："
    spoken_prefix = "Model supplement: " if english else "模型补充："
    if not detailed:
        detailed = ("; " if english else "；").join(points)
    if not detailed.startswith(detail_prefix):
        detailed = detail_prefix + detailed
    updated["detailed_answer"] = detailed[:600]
    spoken = str(obj.get("spoken") or "").strip()
    if not spoken:
        spoken = ("; " if english else "；").join(points[:2])
    if not spoken.startswith(spoken_prefix):
        spoken = spoken_prefix + spoken
    updated["spoken"] = spoken[:120]
    updated["llm_used"] = True
    updated["answer_source"] = "llm_fallback"
    updated["grounded"] = False
    updated["confidence"] = "low"
    if provider:
        updated["llm_provider"] = provider
    if model:
        updated["llm_model"] = model
    return updated


class QAAssistant:
    """答辩提问阶段的流式问答助听器（独立 ASR 流，不占用/不恢复演讲 CoachSession）。"""

    def __init__(self, *, engine, script, tts=None, llm=None, speaker=None,
                 presenter_embedding=None, voice: str = DEFAULT_VOICE, speed: int = 0,
                 on_event=None, terms: Optional[list[str]] = None,
                 lang: Optional[str] = None, presenter_threshold: float = 0.36,
                 llm_timeout_s: Optional[float] = None,
                 llm_fallback: Optional[bool] = None,
                 fallback_timeout_s: Optional[float] = None):
        self.engine = engine
        self.script = script
        self.tts = tts
        self.llm = llm
        self.speaker = speaker
        self.presenter_embedding = presenter_embedding
        self.voice = voice or DEFAULT_VOICE
        self.speed = int(speed or 0)
        self.on_event = on_event
        self.terms = list(terms) if terms is not None else extract_script_terms(script)
        self.asr_lang = lang or ("bilingual" if getattr(script, "language", "zh") != "zh" else "zh")
        self.presenter_threshold = float(presenter_threshold)
        self.llm_timeout_s = float(llm_timeout_s if llm_timeout_s is not None else getattr(
            settings, "qa_assist_llm_timeout_s", 4.0))
        self.llm_fallback = bool(llm_fallback if llm_fallback is not None else getattr(
            settings, "qa_assist_llm_fallback", True))
        self.fallback_timeout_s = float(fallback_timeout_s if fallback_timeout_s is not None else getattr(
            settings, "qa_assist_fallback_timeout_s", 8.0))
        self.active = False
        self.closed = False
        self._stream = None
        self._partial = ""
        self._utt_audio: list[np.ndarray] = []
        self._utt_samples = 0
        self._silence_samples = 0
        self._last_voice_at = 0.0
        self._seq = 0
        self._cards: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._llm_cache: dict[str, dict[str, Any]] = {}
        self._bg_tasks: set[asyncio.Task] = set()

    # ---------------- 生命周期 ----------------
    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active == self.active:
            return
        if not active:
            self._reset_utt()
        self.active = active

    def set_presenter_embedding(self, embedding) -> None:
        self.presenter_embedding = embedding

    def reset(self) -> None:
        self._reset_utt()
        self._partial = ""

    async def close(self) -> None:
        self.closed = True
        self.active = False
        self._reset_utt()
        tasks = list(self._bg_tasks)
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                pass
        self._bg_tasks.clear()

    # ---------------- ASR 流 ----------------
    def _new_stream(self):
        fn = getattr(self.engine, "new_stream", None)
        if not callable(fn):
            return None
        hw = ""
        enc = getattr(self.engine, "encode_hotwords", None)
        if callable(enc) and self.terms:
            try:
                hw = enc(self.terms[:50], self.asr_lang) or ""
            except Exception:
                hw = ""
        try:
            if hw:
                return fn(lang=self.asr_lang, hotwords=hw)
            return fn(lang=self.asr_lang)
        except TypeError:
            try:
                return fn()
            except Exception:
                return None
        except Exception:
            return None

    def _decode(self, stream, samples: np.ndarray) -> tuple[str, bool]:
        fn = getattr(self.engine, "accept_and_decode", None)
        if not callable(fn):
            return "", False
        try:
            text, endpoint = fn(stream, samples, self.asr_lang)
        except TypeError:
            text, endpoint = fn(stream, samples)
        return str(text or "").strip(), bool(endpoint)

    def _reset_stream(self) -> None:
        if self._stream is None:
            return
        fn = getattr(self.engine, "reset_stream", None)
        if callable(fn):
            try:
                fn(self._stream, self.asr_lang)
            except TypeError:
                try:
                    fn(self._stream)
                except Exception:
                    pass
            except Exception:
                pass
        self._stream = None

    def _reset_utt(self) -> None:
        self._reset_stream()
        self._partial = ""
        self._utt_audio = []
        self._utt_samples = 0
        self._silence_samples = 0
        self._last_voice_at = 0.0

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            res = self.on_event(payload)
            if asyncio.iscoroutine(res):
                await res
        except Exception:
            pass

    # ---------------- 音频入口 ----------------
    async def feed_audio(self, pcm: bytes) -> None:
        if not self.active or self.closed or not pcm:
            return
        if len(pcm) % 2:
            pcm = pcm[:-1]
        if not pcm:
            return
        try:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        except Exception:
            return
        if samples.size == 0:
            return
        if self._stream is None:
            self._stream = self._new_stream()
            if self._stream is None:
                return
        now = time.monotonic()
        try:
            rms = float(np.sqrt(np.mean(samples * samples)))
        except Exception:
            rms = 0.0
        voiced = rms >= 0.012
        if voiced:
            self._last_voice_at = now
            self._silence_samples = 0
            cap = 16000 * 12
            if self._utt_samples < cap:
                self._utt_audio.append(samples.copy())
                self._utt_samples += int(samples.size)
        else:
            self._silence_samples += int(samples.size)
        try:
            text, endpoint = await asyncio.to_thread(self._decode, self._stream, samples)
        except Exception:
            text, endpoint = "", False
        if text and text != self._partial:
            self._partial = text
            await self._emit({"type": "qa_partial", "text": text, "active": True})
        # 停顿判定：引擎 endpoint 或 至少 0.75s 静音（帧数或墙钟取大）
        silence_s = self._silence_samples / 16000.0
        if self._last_voice_at > 0:
            silence_s = max(silence_s, now - self._last_voice_at)
        if self._partial and (endpoint or silence_s >= 0.75):
            await self._finalize(self._partial)

    async def sim_text(self, text: str, *, final: bool = True) -> Optional[dict[str, Any]]:
        """演示/测试用：直接注入一段识别文本，跳过音频与声纹门控。"""
        if self.closed:
            return None
        text = (text or "").strip()
        if not text:
            return None
        if not final:
            self._partial = text
            await self._emit({"type": "qa_partial", "text": text, "active": True})
            return None
        return await self._finalize(text, check_question=True)

    # ---------------- 收句与提示卡 ----------------
    def _presenter_audio(self, audio: Optional[np.ndarray]) -> bool:
        if audio is None or self.speaker is None or self.presenter_embedding is None:
            return False
        if not getattr(self.speaker, "available", True):
            return False
        if audio.size < int(16000 * 0.35):
            return False
        try:
            emb = self.speaker.embed(audio)
            if emb is None:
                return False
            ref = np.asarray(self.presenter_embedding, dtype=np.float32).reshape(-1)
            sim = float(self.speaker.similarity(ref, emb))
            return sim >= self.presenter_threshold
        except Exception:
            return False

    async def _finalize(self, text: str, *, check_question: bool = True) -> Optional[dict[str, Any]]:
        q = (text or "").strip()
        audio = np.concatenate(self._utt_audio) if self._utt_audio else None
        self._reset_utt()
        await self._emit({"type": "qa_partial", "text": "", "active": True})
        if not q or len(normalize_text(q)) < 3:
            return None
        # 主讲人自己开口回答：跳过提问提示
        if audio is not None:
            is_presenter = await asyncio.to_thread(self._presenter_audio, audio)
            if is_presenter:
                await self._emit({"type": "qa_skip", "reason": "presenter", "text": q})
                return None
        if check_question and not looks_like_question(q):
            await self._emit({"type": "qa_skip", "reason": "not_question", "text": q})
            return None
        self._seq += 1
        cid = f"qa_{int(time.time() * 1000)}_{self._seq}"
        card = build_hint_card(q, self.script, self.terms, card_id=cid, english=None)
        # 同一问题缓存命中时复用 LLM 结果（避免重复调用）
        cached = self._llm_cache.get(normalize_text(q))
        if cached:
            card.update({k: v for k, v in cached.items() if k not in ("id", "created_at", "audio_url", "answered")})
        # 先生成 TTS（本地缓存命中很快；TTS 不可用不影响文字卡）
        spoken = str(card.get("spoken") or "")
        audio_url = None
        if spoken and self.tts is not None:
            audio_url = await self._synth(spoken)
            if audio_url:
                card["audio_url"] = audio_url
        self._cards[cid] = card
        self._order.append(cid)
        await self._emit({"type": "qa_hint", **card})
        if (not cached) and self._llm_available():
            if card.get("evidence") or self.llm_fallback:
                self._spawn_llm_refine(card)
        return card

    def _voice_for(self, text: str) -> str:
        """英文耳返短句优先英文音色，避免中文词典模型丢弃英文单词。"""
        if not bool(getattr(settings, "bilingual_auto_voice", True)):
            return self.voice
        if not is_english_dominant(text or ""):
            return self.voice
        available = list(getattr(self.tts, "voices", []) or [])
        en_voice = next((v for v in available if str(v).startswith("en_")), None)
        if en_voice:
            return en_voice
        if "xiaoyu" in available:
            return "xiaoyu"
        return self.voice

    async def _synth(self, spoken: str) -> Optional[str]:
        tts = self.tts
        if tts is None:
            return None
        fn = getattr(tts, "ensure_async", None)
        if not callable(fn):
            return None
        voice = self._voice_for(spoken)
        try:
            try:
                # 首次合成含模型预热，3s 在部分机器上会误超时导致首张卡缺耳返音频
                path = await fn(spoken, voice, self.speed, timeout=6.0, priority=0, lane="main")
            except TypeError:
                path = await fn(spoken, voice, self.speed)
            if not path:
                return None
            url_fn = getattr(tts, "url_for", None)
            if callable(url_fn):
                try:
                    return url_fn(spoken, voice, self.speed)
                except TypeError:
                    return url_fn(spoken, voice)
            return None
        except Exception:
            return None

    # ---------------- 可选 LLM 压缩 ----------------
    def _llm_available(self) -> bool:
        if not bool(getattr(settings, "qa_assist_llm", True)):
            return False
        llm = self.llm
        if llm is None or not callable(getattr(llm, "complete", None)):
            return False
        status_fn = getattr(llm, "status", None)
        if callable(status_fn):
            try:
                st = status_fn() or {}
                return bool(st.get("available"))
            except Exception:
                return False
        return True

    def _spawn_llm_refine(self, card: dict[str, Any]) -> None:
        try:
            task = asyncio.create_task(self._refine_with_llm(card))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
        except Exception:
            pass

    def _llm_prompt(self, card: dict[str, Any], *, fallback: bool = False) -> str:
        ev_parts: list[str] = []
        cues = list(getattr(self.script, "cues", None) or [])
        for ev in card.get("evidence") or []:
            idx = int(ev.get("cue_index", 0))
            if 0 <= idx < len(cues):
                txt = getattr(cues[idx], "text", "") or ""
                ev_parts.append(f"第{idx + 1}段：{txt[:260]}")
        ev_text = "\n".join(ev_parts) if ev_parts else "稿本中未检索到直接依据。"
        if fallback:
            title = str(getattr(self.script, "title", "") or "")
            excerpt = "\n".join(str(getattr(c, "text", "") or "").strip() for c in cues)[:500]
            return (
                f"评委问题：{card.get('question', '')}\n"
                f"规则题型：{card.get('type_label', '')}\n"
                f"规则关键词：{'、'.join(card.get('keywords') or [])}\n"
                f"答辩稿标题：{title}\n"
                f"答辩稿内容片段：\n{excerpt}\n"
                f"答辩稿依据：{ev_text}\n"
                "稿本没有该问题的直接答案。请输出模型补充回答 JSON，明确说明这是模型补充而非稿本原文，不要编造项目数据。"
            )
        return (
            f"评委问题：{card.get('question', '')}\n"
            f"规则题型：{card.get('type_label', '')}\n"
            f"规则关键词：{'、'.join(card.get('keywords') or [])}\n"
            f"规则要点：{'；'.join(card.get('points') or [])}\n"
            f"答辩稿依据：\n{ev_text}\n"
            "请输出压缩后的 JSON。"
        )

    async def _refine_with_llm(self, card: dict[str, Any]) -> None:
        fallback = bool(self.llm_fallback and not card.get("evidence"))
        if not card.get("evidence") and not fallback:
            return
        try:
            timeout_s = self.fallback_timeout_s if fallback else self.llm_timeout_s
            raw, model, provider = await self.llm.complete(
                _LLM_FALLBACK_SYSTEM if fallback else _LLM_SYSTEM,
                self._llm_prompt(card, fallback=fallback),
                timeout_s=timeout_s, temperature=0.1, max_tokens=260 if fallback else 240)
        except Exception:
            return
        if self.closed:
            return
        apply_fn = apply_llm_fallback if fallback else apply_llm_refinement
        updated = apply_fn(card, raw, provider=provider, model=model)
        if updated is None:
            return
        # spoken 有变化时重新合成语音；合成失败则清空旧音频，避免文字与播报不一致
        if updated.get("spoken") and updated.get("spoken") != card.get("spoken"):
            updated["audio_url"] = None
            url = await self._synth(str(updated["spoken"]))
            if url:
                updated["audio_url"] = url
        self._llm_cache[normalize_text(card.get("question") or "")] = dict(updated)
        self._cards[card["id"]] = updated
        await self._emit({"type": "qa_hint_update", **updated})

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(self._cards[cid]) for cid in self._order if cid in self._cards]
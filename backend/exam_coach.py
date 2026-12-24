"""「合书考官」大题闯关与「模拟考官面试」核心引擎（v2.0）。

设计原则：
1. 独立模块实现，不触碰 CoachSession 提词对齐与触发时机铁律；
2. 得分点判定按“意思覆盖”而非逐字一致（字面 LCS + 实义词素覆盖 + 可选语义向量双通道）；
3. 防剧透与防依赖：
   - 第一次没答全只给一个核心「钩子词」，绝不暴露标准骨架或完整得分点；
   - 给了钩子才答对不算“完全掌握”（记入 hint_passes，掌握度加成低、明天再考）；
   - 彻底想不起来（第二次仍未通过或用户放弃）才亮出标准骨架，并记入错题本排入艾宾浩斯队列；
4. 所有 LLM 调用都有毫秒级确定性规则兜底，Ollama 离线或超时也能完整开练，并如实标注 provider。
"""
from __future__ import annotations

import math
import re
import time
import uuid
from typing import Any, Optional

from .recite_scoring import _batch_vectors, _clean_phrase, lcs_ratio, normalize_text, score_points_against_spoken
from .structured_output import complete_with_schema

# ------------------------------------------------------------------ 常量与正则
_STOP_CHARS = set("的了是在和有与及或者并对于从中为其所等这都就被以到之个一也还又于你把它们我他可以很更最")

_FILLER_PREFIX_RE = re.compile(
    r"^(?:一是|二是|三是|四是|五是|六是|首先|其次|再次|然后|最后|第一|第二|第三|第四|第五|第六|[①②③④⑤⑥⑦⑧])[:：、，,.\s]*"
)
_Q_NUM_RE = re.compile(r"^\s*(?:第\s*)?(\d{1,3})\s*(?:[.、．)）:：]|题[、.．:：\s])\s*(.*)$")
_ANS_MARK_RE = re.compile(r"(?:参考答案|标准答案|答案|要点|答)\s*[:：]\s*")

QUIZ_REFINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "question": {"type": "string"},
                    "points": {"type": "array", "items": {"type": "string"}},
                    "skeleton": {"type": "string"},
                },
                "required": ["index", "question", "points", "skeleton"],
            },
        },
    },
    "required": ["items"],
}

INTERVIEW_TURN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "comment": {"type": "string"},
        "score": {"type": "number"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "reference_answer": {"type": "string"},
        "next_question": {"type": "string"},
        "next_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["comment", "score", "strengths", "risks", "reference_answer", "next_question", "next_points"],
}

EN_STOP_WORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "with", "as", "by", "at", "from", "my", "i", "we", "our",
}


# ------------------------------------------------------------------ 文本与分点工具
def _is_english(text: str) -> bool:
    letters = len(re.findall(r"[A-Za-z]", text or ""))
    cjk = len(re.findall(r"[一-鿿]", text or ""))
    return letters >= 20 and letters > cjk * 1.5


def _clean_point(raw: str) -> str:
    s = str(raw or "").strip()
    s = _ANS_MARK_RE.sub("", s) if len(s) < 8 else s
    s = re.sub(r"^[\d一二三四五六七八九十]+[、.．)）]\s*", "", s)
    s = _FILLER_PREFIX_RE.sub("", s).strip()
    s = s.strip(" ，,。;；:：、\t\"'“”‘’")
    if len(s) > 28:
        # 优先在语义连接词前截断，避免半句没头没尾
        cut = re.split(r"[，,；;]?(?:同时|并且|而且|以及|从而|从而|以便)", s, maxsplit=1)[0]
        s = (cut if len(cut) >= 6 else s)[:26]
    return s.strip(" ，,。;；:：、")


def rule_points_from_text(text: str, min_pts: int = 4, max_pts: int = 6) -> list[str]:
    """规则拆 4~6 个核心得分点（毫秒级兜底，供无 LLM 或校验失败时兜底）。"""
    src = re.sub(r"\s+", " ", str(text or "").strip())
    if not src:
        return []
    # 先剥离定义句中的「……是指：……」头（保留宾语主体定义，避免把“边际效用递减规律是指”当得分点）
    src = re.sub(r"^[^。；\n]{2,22}(?:是指|指的是)\s*[:：]?\s*", lambda m: m.group(0).split("是指")[0].split("指的是")[0] + "：" + m.group(0).split("：")[-1] if "：" in m.group(0) else m.group(0), src)
    src = src.replace("是指：", "：").replace("是指", "：")
    if _is_english(src):
        raw_parts = re.split(r"[;.!?]|(?:\b(?:First|Second|Third|Fourth|Finally|Also|Besides)\b[,:]?)", src)
        cand = [p.strip(" -•\t") for p in raw_parts if len(p.strip().split()) >= 2]
    else:
        # 优先识别显式序号分点
        enum_parts = re.split(r"(?:[①②③④⑤⑥⑦⑧]|[（(]\d{1,2}[)）]|\b\d{1,2}[)）])", src)
        if len(enum_parts) >= 4:
            raw_parts = enum_parts
        else:
            raw_parts = re.split(r"[。！？!?；;\n]", src)
            # 句内较长时再用逗号分意群
            refined: list[str] = []
            for p in raw_parts:
                p = p.strip()
                if len(p) > 38:
                    refined.extend(re.split(r"[，,：:]", p))
                else:
                    refined.append(p)
            raw_parts = refined
        cand = []
        for p in raw_parts:
            cp = _clean_point(p)
            if len(normalize_text(cp)) >= 2:
                cand.append(cp)

    # 合并过短碎片（<5 字且中文）到前一项，保证钩子有实质内容
    merged: list[str] = []
    for c in cand:
        unit = len(c.split()) if _is_english(c) else len(normalize_text(c))
        min_unit = 2 if _is_english(c) else 5
        if merged and unit < min_unit:
            sep = ", " if _is_english(merged[-1]) else "，"
            merged[-1] = _clean_point(f"{merged[-1]}{sep}{c}")
        else:
            merged.append(c)

    if not merged:
        fallback = _clean_point(src[:24]) or src[:20]
        return [fallback]

    # 数量调整到 4~6（若本身要点特别少如一句话考点，允许保留 2~3 个）
    dedup: list[str] = []
    for m in merged:
        if m not in dedup and len(normalize_text(m)) >= 2:
            dedup.append(m)
    # 剔除纯时间/条件状语碎片（如“在一定时期内”），它们不是得分点（若删后仍够 3 点才删）
    non_adverb = [d for d in dedup if not re.match(r"^(?:在一定时期内|在一定条件下|在.{1,6}内|当.{1,8}时|随着.{1,10})$", d)]
    if len(non_adverb) >= 3:
        dedup = non_adverb

    if len(dedup) > max_pts:
        if max_pts <= 3:
            return dedup[:max_pts]
        # 均匀抽样覆盖首尾与中段，同时兼顾长度较长的信息密集点
        n = max_pts
        idxs = [round(i * (len(dedup) - 1) / (n - 1)) for i in range(n)]
        chosen = [dedup[i] for i in sorted(set(idxs))]
        for extra in sorted(dedup, key=lambda s: -len(s)):
            if len(chosen) >= n:
                break
            if extra not in chosen:
                chosen.append(extra)
        # 保持原顺序
        chosen_set = set(chosen)
        return [d for d in dedup if d in chosen_set][:max_pts]

    if len(dedup) < min_pts:
        # 长意群二次切分补足：用拆出的独立子项替换原长项，避免父子重叠重复计分
        rebuilt: list[str] = []
        for m in dedup:
            if len(rebuilt) < min_pts:
                subs = [
                    _clean_point(x) for x in re.split(r"[，,、/与和及且]|(?:以及|并且)", m)
                    if len(normalize_text(_clean_point(x))) >= 2
                ]
                uniq: list[str] = []
                for s in subs:
                    if s not in uniq:
                        uniq.append(s)
                if len(uniq) >= 2:
                    rebuilt.extend(uniq)
                    continue
            if m not in rebuilt:
                rebuilt.append(m)
        dedup = rebuilt
    return dedup[:max_pts]


def _point_keyword_phrase(point: str) -> str:
    """把得分点压缩成适合骨架串联的完整短词（2~6 字，绝不在词中间硬截）。"""
    p = point.strip()
    if _is_english(p):
        words = [w for w in re.findall(r"[A-Za-z'-]+", p) if w.lower() not in EN_STOP_WORDS]
        return " ".join(words[:2]) or p.split()[0]
    p = re.sub(r"[（(].*?[)）]", "", p).strip()
    p = re.sub(r"^(?:核心是|核心为|是指|指的是|包括|分为|通过|依靠|在于|确保|保证|实现|坚持|注意)", "", p)
    p = re.sub(r"^(?:在一定时期内|在一定条件下|随着|当|对于)", "", p)
    # 去掉句末状语/助词尾巴，在「的/是/和/与」等天然词边界前断开
    p = re.split(r"[，,。;；]|的|是指|即为", p)[0].strip() or p
    # （在下方按天然词边界切分候选词组）
    # 按连词/介词切候选，优先挑 3~5 字的完整名词/动词片段
    segs = [s.strip(" ，,、的了") for s in re.split(r"[，,、与和及且从]", p) if len(s.strip(" ，,、的了")) >= 2]
    chosen = ""
    if segs:
        # 过滤纯介词状语开头（以在/对/把/向/被开头且较长）
        good = [s for s in segs if not (s[0] in "在对把向被因随通" and len(s) > 5)]
        pool = good or segs
        # 优先选 3~5 字的短词，其次 6 字
        fit = [s for s in pool if 3 <= len(s) <= 5] or [s for s in pool if 2 <= len(s) <= 6]
        chosen = fit[0] if fit else pool[0][:5]
    else:
        chosen = p[:5]
    chosen = re.sub(r"(?:保持不变时|不断增加时)$", "", chosen).strip() or p[:4]
    # 汉语双音节构词为主：4/5 字词组完整保留，>5 字截 4 字（避免截出“生理心理满”这类奇数字断词）
    return chosen if len(chosen) <= 5 else chosen[:4]


def make_skeleton(points: list[str], ref_answer: str = "") -> str:
    phrases = [_point_keyword_phrase(p) for p in (points or []) if p.strip()]
    phrases = [x for i, x in enumerate(phrases) if x and x not in phrases[:i]]
    if not phrases:
        return ref_answer[:32]
    return " → ".join(phrases[:6])


_HOOK_BAD_START = set("的有并和与及或在对于把被从向由因随通其此该这那")
_HOOK_BAD_END = set("的有并和与及或在对于把被从向由因随通的了着过之")
_HOOK_CONJ_RE = re.compile(r"以及|或者|并|和|与|及|、")
_HOOK_GENERIC_WORDS = {
    "优点", "缺点", "定义", "成因", "原因", "特点", "特征", "内容", "方面", "问题", "东西", "情况",
    "作用", "意义", "标准", "方式", "方法", "条件", "原则", "过程", "阶段", "要素", "能力", "性质",
    "不同", "区别", "包括", "分为", "核心", "基本", "重要", "主要", "表现", "形式", "要求",
}
_HOOK_WEAK_VERBS = {
    "提高", "提升", "使用", "产生", "进行", "作为", "形成", "属于", "通过", "达到", "保证", "实现",
    "满足", "减少", "增加", "降低", "避免", "防止", "具有", "成为", "发挥", "推动", "促进", "影响",
}
_HOOK_GENERIC_HEADS = {
    "创造者", "决定力量", "根本保证", "重要标志", "核心标志", "标志", "根本动力", "直接动力", "源泉",
    "根本目的", "落脚点", "出发点", "归宿", "必然要求", "本质要求", "内在要求", "重要保障",
}


def _clean_hook_piece(s: str) -> str:
    return re.sub(r"^[的了着过及与和并把被在对从向是]+|[的了着过及与和并，,。、：:；;]+$", "", (s or "").strip())


def _jieba_hook_token(piece: str) -> str:
    """用 jieba.posseg 切出完整实词 token，选最核心的名词/动词（绝不从词中间切字）；无 jieba 时安全降级。"""
    try:
        import jieba.posseg as pseg
    except Exception:
        pseg = None

    piece = (piece or "").strip()
    if not piece:
        return ""

    if pseg is not None:
        pairs = [(w, f) for w, f in pseg.cut(piece) if w.strip() and not re.fullmatch(r"[\s\W_]+", w)]
        # 合并相邻纯英文单词（如 undo log / thread safe），确保英文以完整词组为单位
        merged: list[list[str]] = []
        for w, f in pairs:
            if w == "不" and merged is not None:
                # 否定词「不」紧跟下一个动词时暂存为标记，防止「不加锁」被提示成「加锁」
                merged.append(["__NEG__", "neg"])
                continue
            if merged and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.+/-]*", w) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.+/-]*", merged[-1][0]):
                merged[-1][0] += " " + w
            else:
                merged.append([w, f])
        merged_clean: list[list[str]] = []
        for w, f in merged:
            if merged_clean and merged_clean[-1][0] == "__NEG__":
                merged_clean[-1] = ["不" + w, f]
            elif w != "__NEG__":
                merged_clean.append([w, f])
        merged = merged_clean
        cands: list[tuple[float, str]] = []
        n = len(merged)
        for idx, (w, f) in enumerate(merged):
            w_clean = w.strip(" ，,。、：:；;的了与和及或并")
            if not w_clean or len(w_clean) < 2 and not re.match(r"^[A-Za-z]{2,}$", w_clean):
                continue
            if w_clean in _HOOK_GENERIC_WORDS:
                continue
            is_eng = bool(re.match(r"^[A-Za-z]", w_clean))
            if is_eng:
                # 英文单词完整给出（不按汉字长度切）；超过 3 个单词的短语取最后 2 个核心词
                ew = [x for x in w_clean.split() if x.lower() not in EN_STOP_WORDS]
                en_out = " ".join(ew[-2:]) if len(ew) > 2 else w_clean
                cands.append((8.0 + idx / max(1, n), en_out))
                continue
            if len(w_clean) > 4:
                continue
            score = 5.0 + (idx / max(1, n - 1)) * 2.0 if n > 1 else 5.0
            if len(w_clean) == 4:
                score += 1.8
            elif len(w_clean) == 3:
                score += 1.2
            if w_clean in _HOOK_WEAK_VERBS:
                score -= 3.5
            if f.startswith("n") or f in ("vn", "nz"):
                score += 2.6
            elif f.startswith("v"):
                score += 1.5
            elif f.startswith(("a", "t")):
                score += 0.6
            else:
                score -= 3.0
            if len(w_clean) == 1:
                score -= 4.0
            cands.append((score, w_clean))
        if cands:
            cands.sort(key=lambda x: -x[0])
            return cands[0][1]

    # 无 jieba 的安全降级：只在词首/词尾完整边界取，不在词中间随意截，绝不跨虚词
    if 2 <= len(piece) <= 4:
        return piece
    for cand in (piece[:4], piece[:3], piece[:2], piece[-4:], piece[-2:]):
        if 2 <= len(cand) <= 4 and cand[0] not in _HOOK_BAD_START and cand[-1] not in _HOOK_BAD_END and not any(c in cand for c in "的了并和与及或"):
            return cand
    return _clean_hook_piece(piece)[:2] or "要点"


def extract_hook_word(point: str) -> str:
    """从漏掉的得分点中提取一个精炼钩子词（如「互斥」「占有」「循环等待」），2~4 汉字或 1~2 个英文单词。

    铁律：只给钩子不给后半句，且绝不出“有并等待”“迟到的历”“cket”这类残词。
    """
    raw = str(point or "").strip()
    if not raw:
        return "关键词"
    main = re.sub(r"[（(].*?[)）]", "", raw).strip() or raw
    if _is_english(main) or (re.match(r"^[A-Za-z]", main) and len(re.findall(r"[A-Za-z]+", main)) >= 2 and len(re.findall(r"[\u4e00-\u9fff]", main)) <= 2):
        words = [w for w in re.findall(r"[A-Za-z'-]+", main) if w.lower() not in EN_STOP_WORDS]
        return " ".join(words[:2]) if words else main.split()[0]

    # 冒号结构：冒号后才是实质内容（避免把「优点：」「定义：」当钩子）
    for sep in ("：", ":"):
        if sep in main:
            head, tail = main.split(sep, 1)
            if len(re.sub(r"[\W_]+", "", tail)) >= 2 and len(head) <= 8:
                main = tail
                break

    # 取第一个完整分句（不在顿号处切，让顿号交给并列项筛选）
    core = re.split(r"[，,。;；\n]", main)[0].strip()
    core = re.sub(
        r"^(?:坚持|遵循|通过|利用|保证|确保|实现|防止|解决|处理|避免|确认|检查|维护|强调|落实|体现|是指|指的是|核心是|包括|分为|具有|具有着)",
        "",
        core,
    ) or core

    # 剥常见泛后缀（重复 2 轮覆盖「必要性」「基本方式」等组合）
    for _ in range(2):
        core2 = re.sub(
            r"(?:原则性|本质特征|基本内涵|的条件|条件|原则|机制|特点|内涵|要求|意义|作用|因素|方面|阶段|过程|能力|状态|问题|标准|方式|方法|精神|不同|差异)$",
            "",
            core,
        ).strip()
        if len(_clean_hook_piece(core2)) >= 2:
            core = _clean_hook_piece(core2)
        else:
            break

    # 偏正「的」字结构：取「的」后中心语（含「是」的判断句留给后面专门提取定语，避免先丢掉区分词）
    if "的" in core and "是" not in core:
        after = _clean_hook_piece(core.split("的")[-1])
        if len(after) >= 2:
            core = after

    # 转折/因果承接句（「训练集好而测试集差」「流畅但与事实不符」）：后半段更有信息量，足够长则取后半段
    turn_parts = [x for x in re.split(r"然而|但是|因此|所以|从而|但|而", core) if len(_clean_hook_piece(x)) >= 2]
    if len(turn_parts) > 1:
        tail_turn = _clean_hook_piece(turn_parts[-1])
        if len(tail_turn) >= 4:
            core = tail_turn

    # 并列结构切分：选第一个非泛词并列子项（如「占有并等待」→「占有」，不把后半截也说出去）
    parts = [_clean_hook_piece(x) for x in _HOOK_CONJ_RE.split(core)]
    parts_clean = [p for p in parts if len(p) >= 2 and p not in _HOOK_GENERIC_WORDS]
    if len(parts_clean) > 1:
        piece = parts_clean[0]
    elif parts_clean:
        piece = parts_clean[0]
    else:
        piece = _clean_hook_piece(core) or main[:2]

    # 「A 是 B」判断句：取表语核心 B（如「实践是认识的来源」→「来源」）
    if "是" in piece and not _is_english(piece):
        seg_after = _clean_hook_piece(piece.split("是")[-1])
        if len(seg_after) >= 2:
            piece = seg_after

    # 「……的创造者/标志/保障」同模板句：万能中心词区分度低，优先用「的」前定语做钩子（物质财富 vs 精神财富）
    if "的" in piece:
        attr, head = piece.rsplit("的", 1)
        head_c = _clean_hook_piece(head)
        attr_c = _clean_hook_piece(attr)
        if head_c in _HOOK_GENERIC_HEADS and len(attr_c) >= 2:
            piece = attr_c

    # ≤4 字的完整中文词组（尤其含「不可/不/非」否定或限定修饰的术语）直接整体保留，不二次拆散
    if 2 <= len(piece) <= 4 and all("\u4e00" <= ch <= "\u9fff" for ch in piece) and piece not in _HOOK_GENERIC_WORDS:
        return piece

    hook = _jieba_hook_token(piece)
    hook = hook.strip(" ，,。、：:；;的了着过") or piece[:2]
    return hook


# ------------------------------------------------------------------ 题库解析与构建
def parse_source_items(raw_text: str, max_items: int = 40) -> list[dict[str, Any]]:
    """把用户粘贴的老师重点文字智能拆成题目列表（支持编号问答、冒号问答、纯段落三种形态）。"""
    text = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    lines = [ln.strip() for ln in text.split("\n")]
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        if not ln:
            continue
        if _Q_NUM_RE.match(ln):
            if cur:
                blocks.append(cur)
            cur = [ln]
        else:
            if not cur and len(blocks) == 0 and ln:
                cur = [ln]
            elif cur:
                cur.append(ln)
            else:
                cur = [ln]
    if cur:
        blocks.append(cur)

    items: list[dict[str, Any]] = []
    # 情况 A：明确的编号题块且 >= 2 块，或单块内出现「答：/答案：」
    joined_has_ans = bool(_ANS_MARK_RE.search(text))
    is_explicit_q = len(blocks) >= 2 and sum(1 for b in blocks if _Q_NUM_RE.match(b[0])) >= max(2, len(blocks) // 2)
    if is_explicit_q or (blocks and joined_has_ans):
        for blk in blocks:
            first = blk[0]
            m = _Q_NUM_RE.match(first)
            if m:
                blk[0] = m.group(2) or first
            joined = "\n".join(blk).strip()
            if not joined:
                continue
            am = _ANS_MARK_RE.search(joined)
            if am:
                q_part = joined[:am.start()].strip(" \n，,。：:")
                a_part = joined[am.end():].strip()
            else:
                ls = [x for x in joined.split("\n") if x.strip()]
                if len(ls) >= 2:
                    q_part = ls[0].strip(" 。")
                    a_part = "\n".join(ls[1:]).strip()
                else:
                    # 单行内冒号分隔 或 问句无答案（用问题本身做参考答案交由 LLM/补充）
                    col = re.search(r"[:：]", joined)
                    if col and col.start() < 45:
                        q_part = joined[:col.start()].strip()
                        a_part = joined[col.end():].strip()
                    else:
                        q_part = joined.split("。")[0].strip()
                        a_part = joined
            q_part = q_part.strip()
            if len(q_part) < 4 and not a_part:
                continue
            if not q_part.endswith(("?", "？")) and len(q_part) < 60:
                q_part = q_part.rstrip("。") + ("？" if not q_part.startswith(("请", "简述", "什么", "如何", "为什么")) else "")
                if not q_part.startswith("请") and not any(q_part.startswith(w) for w in ("简述", "什么", "如何", "为什么", "谈谈", "试述")) and ("?" in q_part or "？" in q_part):
                    pass
            if not a_part or len(normalize_text(a_part)) < 8:
                a_part = q_part
            items.append({
                "question": q_part[:140],
                "ref_answer": a_part[:1600],
            })
            if len(items) >= max_items:
                break
        return items

    # 情况 B：纯陈述重点段落（无明确编号与答案标记）→ 按句号切成 2~3 句一组自测卡，提取主干做引导问题
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?])|\n", text) if len(normalize_text(s)) >= 8]
    if not sents and text:
        sents = [text]
    group: list[str] = []
    group_len = 0
    cards: list[str] = []
    for s in sents:
        group.append(s)
        group_len += len(s)
        if len(group) >= 3 or group_len >= 150:
            cards.append("".join(group))
            group = []
            group_len = 0
    if group:
        cards.append("".join(group))

    for card in cards[:max_items]:
        first_sent = card.split("。")[0][:20]
        clean_head = re.sub(r"^(?:所谓|什么是)", "", first_sent).strip(" ，,的")
        if 2 <= len(clean_head) <= 12 and not _is_english(clean_head):
            q = f"请简述“{clean_head}”相关表述的核心要点。"
        else:
            q = f"合上书，请完整说出这段核心内容：{first_sent}……"
        items.append({"question": q, "ref_answer": card})
    return items


async def build_quiz_deck(llm: Any, raw_text: str, deck_title: str = "", use_llm: bool = True, semantic: Any = None) -> dict[str, Any]:
    """解析重点并构建题库（每题 4~6 得分点 + 标准骨架），优先 Qwen 精修、规则兜底。"""
    raw_items = parse_source_items(raw_text, max_items=40)
    base_items: list[dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        ans_text = it["ref_answer"]
        pts = rule_points_from_text(ans_text, 4, 6)
        base_items.append({
            "index": idx,
            "question": it["question"],
            "ref_answer": ans_text,
            "points": pts,
            "skeleton": make_skeleton(pts, ans_text),
            "lang": "en" if _is_english(it["question"] + " " + ans_text) else "zh",
        })
    if not base_items:
        return {"title": deck_title or "我的大题题库", "items": [], "provider": "none"}

    provider = "rule"
    llm_ok_items: dict[int, dict[str, Any]] = {}
    if use_llm and llm is not None:
        batches = [base_items[i:i + 6] for i in range(0, len(base_items), 6)]
        import asyncio

        async def _one_batch(batch: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
            sys_p = (
                "你是大学期末闭卷考试与考研复试的命题阅卷专家，负责把复习资料整理成「合书口述自测题」。\n"
                "铁律：\n"
                "1. 输入有 N 道题（index 分别为列表中的值），输出 items 必须恰好 N 项，index 一一对应，严禁串题；\n"
                "2. question 写成自然清晰的考题问法（如“简述……”“为什么……”）；若原文已是好问句直接保留或微调；\n"
                "3. points 必须是 4~6 个核心得分点短语（每个 4~18 字），只能来自该题答案本身，覆盖最重要的阅卷关键词，不要写空话套话；若原答案过短实在不足 4 个，最少保留 3 个；\n"
                "4. skeleton 用“→”把 4~6 个核心词串成一句话骨架（总长不超过 42 字），让学生在彻底忘记时能一眼看懂逻辑链；\n"
                "5. 若原文是英文，points 和 skeleton 也用简洁英文短语。只输出合法 JSON。"
            )
            payload = [{"index": b["index"], "question": b["question"], "answer": b["ref_answer"]} for b in batch]
            usr_p = "请整理以下题目：\n" + __import__("json").dumps(payload, ensure_ascii=False)
            try:
                raw, _m, _p = await complete_with_schema(
                    llm, sys_p, usr_p, schema=QUIZ_REFINE_SCHEMA,
                    timeout_s=40.0, temperature=0.15, max_tokens=1800,
                )
                from .recite_scoring import _extract_json_obj
                obj = _extract_json_obj(raw)
                out: dict[int, dict[str, Any]] = {}
                for row in (obj.get("items") or []) if isinstance(obj, dict) else []:
                    if not isinstance(row, dict):
                        continue
                    try:
                        idx = int(row.get("index"))
                    except Exception:
                        continue
                    out[idx] = row
                return out
            except Exception:
                return {}

        results = await asyncio.gather(*[_one_batch(b) for b in batches], return_exceptions=True)
        any_llm = False
        for res in results:
            if isinstance(res, dict):
                for k, v in res.items():
                    llm_ok_items[k] = v
        for item in base_items:
            row = llm_ok_items.get(item["index"])
            if not row:
                continue
            q = str(row.get("question") or item["question"]).strip()
            clean_pts: list[str] = []
            for p in row.get("points") or []:
                cp = _clean_point(str(p))
                if 2 <= len(normalize_text(cp)) <= 36 and cp not in clean_pts:
                    clean_pts.append(cp)
            # 语义护栏：不足 4 个有效得分点时，用规则拆出的意群补足到 4~6 个（避免 Qwen 只给 3 个大而化之的点）
            min_need = 3 if len(normalize_text(item["ref_answer"])) < 45 else 4
            if len(clean_pts) < min_need:
                for rp in item["points"]:
                    if len(clean_pts) >= min_need:
                        break
                    # 与已有 LLM 点完全同义重叠（互相高度子串包含）的跳过
                    dup = any((rp in ex or ex in rp) and min(len(rp), len(ex)) >= 3 for ex in clean_pts)
                    if not dup:
                        clean_pts.append(rp)
            # 仍不足 min_need（原文极短）才接受 >=3
            if len(clean_pts) < 3:
                continue
            item["question"] = (q[:140] if q else item["question"])
            item["points"] = clean_pts[:6]
            # 骨架护栏：必须是箭头链条格式，若是普通长句则用最终得分点生成标准箭头骨架
            sk = str(row.get("skeleton") or "").strip()
            sk = sk.replace("->", "→").replace("→", "→")
            if sk.count("→") >= 2 and len(sk) <= 60:
                item["skeleton"] = sk
            else:
                item["skeleton"] = make_skeleton(item["points"], item["ref_answer"])
            any_llm = True
        if any_llm:
            provider = "qwen" if len(llm_ok_items) >= max(1, len(base_items) // 2) else "qwen+rule"

    return {
        "title": (deck_title or "").strip()[:60] or (base_items[0]["question"][:18] + "…" if len(base_items) == 1 else f"自定义大题包（{len(base_items)} 题）"),
        "items": base_items,
        "provider": provider,
    }


# ------------------------------------------------------------------ 得分点判定
def _meaning_cover_ratio(point: str, answer: str) -> float:
    """实义词素/单词覆盖度：支持学生换语序、省略连接词、省略括号注解或后缀泛词但意思讲到了的情况。"""
    raw = str(point or "").strip()
    if not raw:
        return 0.0
    answer = str(answer or "")

    # 拆分候选词组：主词去后缀泛词、括号内注解（常是主词的同义解释）、完整主词；任一覆盖达标即算命中
    bracket_parts = re.findall(r"[（(]([^)）]+)[)）]", raw)
    main = re.sub(r"[（(].*?[)）]", "", raw).strip(" ，,。、") or raw
    main_core = re.sub(
        r"(?:的条件|条件|的原则|原则|机制|的特征|的特点|特点|的内涵|内涵|的内容|要求|意义|作用|因素|方面|阶段|过程|能力|状态|问题|标准|方式|方法)$",
        "",
        main,
    ).strip() or main
    candidates = [c for c in [main_core, main, *bracket_parts] if c and len(normalize_text(c)) >= 2]
    if not candidates:
        candidates = [raw]

    is_en = _is_english(raw) or bool(re.match(r"^[A-Za-z]", raw))
    best = 0.0
    for cand in candidates:
        if is_en:
            pw = {w.lower() for w in re.findall(r"[A-Za-z']+", cand) if w.lower() not in EN_STOP_WORDS and len(w) >= 2}
            if not pw:
                continue
            aw = {w.lower() for w in re.findall(r"[A-Za-z']+", answer)}
            ratio = len(pw & aw) / max(1, len(pw))
        else:
            chars = [ch for ch in normalize_text(cand) if ch not in _STOP_CHARS and re.match(r"[一-鿿A-Za-z0-9]", ch)]
            if not chars:
                continue
            ans_norm = normalize_text(answer)
            aset = set(ans_norm)
            uniq_chars = list(dict.fromkeys(chars))
            char_hit = sum(1 for ch in uniq_chars if ch in aset) / max(1, len(uniq_chars))
            bigrams = ["".join(chars[i:i + 2]) for i in range(len(chars) - 1)]
            bg_hit = (sum(1 for bg in set(bigrams) if bg in ans_norm) / max(1, len(set(bigrams)))) if bigrams else char_hit
            ratio = 0.5 * char_hit + 0.5 * bg_hit
        if ratio > best:
            best = ratio
    return round(best, 3)


def judge_points(points: list[str], answer_text: str, semantic: Any = None) -> list[dict[str, Any]]:
    answer = str(answer_text or "").strip()
    vectors = None
    if semantic is not None and answer and points:
        cand = [c for c in re.split(r"[，,。;；\n]", answer) if len(normalize_text(c)) >= 3][:10]
        enc = "en" if _is_english(" ".join(points)) else "zh"
        vectors = _batch_vectors(list(points) + cand, semantic, enc) or None
    # LCS 基线对主词（去括号注解）计算，避免解释性括号文本稀释 LCS
    main_texts = [re.sub(r"[（(].*?[)）]", "", p).strip() or p for p in points]
    base_main = score_points_against_spoken(main_texts, answer, vectors)
    results: list[dict[str, Any]] = []
    for idx, pt in enumerate(points):
        r = base_main[idx]
        cover = _meaning_cover_ratio(pt, answer)
        score = float(r.get("score") or 0.0)
        final_score = max(score, cover * 0.96)
        hit = bool(r.get("hit")) or cover >= 0.76
        results.append({
            "text": pt,
            "hook": extract_hook_word(pt),
            "hit": hit,
            "score": round(final_score, 3),
            "cover": cover,
            "method": r.get("method") if r.get("score", 0) >= cover else "meaning_cover",
        })
    return results


def evaluate_quiz_attempt(
    item: dict[str, Any],
    answer_text: str,
    *,
    attempt: int = 1,
    hint_used: bool = False,
    give_up: bool = False,
    semantic: Any = None,
) -> dict[str, Any]:
    """判定一次作答（或「首次作答 + 钩子提示后补充」的合并作答）。

    返回给前端的结构严格遵循防剧透规则：
    - status = retry：只给 1 个钩子词 hook，绝不返回 skeleton；
    - status = wrong：返回完整 skeleton（标准骨架）；
    - status = passed：显示命中的得分点列表。
    """
    points = list(item.get("points") or [])
    if not points:
        return {
            "status": "passed", "score": 100, "coverage": 1.0, "hit_count": 0, "total_points": 0,
            "hit_points": [], "missed_count": 0, "hook": "", "skeleton": "",
            "feedback": "本题无预设得分点，直接通过。",
        }
    judged = judge_points(points, answer_text, semantic=semantic)
    hit_pts = [r["text"] for r in judged if r["hit"]]
    missed = [r for r in judged if not r["hit"]]
    hit_count = len(hit_pts)
    total = len(points)
    coverage = round(hit_count / max(1, total), 3)
    mean_score = sum(r["score"] for r in judged) / max(1, total)
    score = int(round(max(coverage * 100, mean_score * 95)))

    clean_len = len(normalize_text(answer_text))
    passed = (coverage >= 0.75 and hit_count >= max(1, math.ceil(total * 0.72))) or (score >= 80 and coverage >= 0.66)

    if give_up:
        status = "wrong"
    elif passed:
        status = "passed"
    elif int(attempt or 1) < 2:
        status = "retry"
    else:
        status = "wrong"

    hook = ""
    skeleton = ""
    if status == "retry":
        # 只挑最关键的一个未命中得分点给 2~4 字钩子词
        hook = missed[0]["hook"] if missed else ""
        if clean_len < 4:
            feedback = "大脑还在检索对吧？别急，我只给你一个小钩子，顺着它往下想。"
        elif hit_count > 0:
            feedback = f"已经有 {hit_count} 个点说对了！还差一点点，我只递一个钩子给你："
        else:
            feedback = f"方向可能偏了一点，别背原句，顺着这个钩子重新组织语言："
    elif status == "wrong":
        skeleton = item.get("skeleton") or make_skeleton(points, item.get("ref_answer", ""))
        if hit_count > 0:
            feedback = f"这次先记骨架！你说到了 {hit_count}/{total} 个点，漏掉的环节已经帮你排进记忆复习队列。"
        else:
            feedback = "这道题先别硬耗了，看一眼标准骨架，读顺一遍，15 秒后它会再来考你。"
    else:
        if hint_used:
            feedback = f"顺着钩子把剩下的想起来了！{hit_count}/{total} 个得分点拿下，明天再独立考你一次巩固一下。"
        else:
            praise = ["漂亮，完全不用看稿！", "稳！这就是合上书也能脱口而出的状态。", "一次过，连击继续！", "说得很全，阅卷老师想扣分都难。"][hit_count % 4]
            feedback = f"{praise} 命中 {hit_count}/{total} 个得分点。"

    return {
        "status": status,
        "score": score,
        "coverage": coverage,
        "hit_count": hit_count,
        "total_points": total,
        "hit_points": hit_pts,
        "missed_count": len(missed),
        "hook": hook,
        "skeleton": skeleton,
        "feedback": feedback,
    }


# ------------------------------------------------------------------ 模拟考官面试
PERSONAS: dict[str, dict[str, str]] = {
    "gentle": {
        "label": "温和鼓励型导师",
        "open_q": "别紧张，我们先从轻松的聊起。请用一到两分钟简单介绍一下你自己，重点说说你最感兴趣或最满意的一段学习、项目经历。",
        "style_hint": "语气温和鼓励、循循善诱，在学生回答薄弱处用引导式提问帮助他补充完整，但绝不放过明显的事实漏洞。",
    },
    "strict": {
        "label": "严谨学术型考官",
        "open_q": "我们开始正式面试。请用一分半钟介绍你的专业背景和做过的一个核心项目，要求讲清楚你本人具体负责什么、取得了什么可量化的结果。",
        "style_hint": "学术严谨、标准高，重点考察原理深度、数据真实性、技术选型依据与个人真实贡献，回答空泛时必须追问具体细节。",
    },
    "stress": {
        "label": "高压挑战型考官",
        "open_q": "时间宝贵，客套话就免了。直接说：你觉得自己做过的项目里，最核心、最难的一个技术点是什么？它到底难在哪里？",
        "style_hint": "犀利直接的压力面考官，专门质疑回答中模糊的表述、夸大的成果、可能的短板与边界条件，问题简短尖锐但专业不人身攻击。",
    },
}


class InterviewEngine:
    """模拟考官面试会话管理（服务端内存态，线程安全由外部事件循环串行保证）。"""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}

    def start(self, material: str, persona: str = "gentle", total_turns: int = 5) -> dict[str, Any]:
        p = PERSONAS.get(persona, PERSONAS["gentle"])
        turns = max(2, min(10, int(total_turns or 5)))
        sid = uuid.uuid4().hex[:12]
        sess = {
            "session_id": sid,
            "material": str(material or "").strip()[:5000],
            "persona": persona if persona in PERSONAS else "gentle",
            "persona_label": p["label"],
            "total_turns": turns,
            "created_at": time.time(),
            "current_question": p["open_q"],
            "current_points": ["个人背景清晰", "具体经历或项目", "个人职责与贡献", "成果与收获"],
            "current_ref": "介绍背景与亮点：说清角色分工、具体行动、遇到的难点及量化结果、个人成长收获。",
            "turns": [],
        }
        self.sessions[sid] = sess
        return {
            "session_id": sid,
            "persona": sess["persona"],
            "persona_label": sess["persona_label"],
            "total_turns": turns,
            "turn": 1,
            "question": sess["current_question"],
            "points": list(sess["current_points"]),
        }

    def get(self, session_id: str) -> Optional[dict[str, Any]]:
        return self.sessions.get(session_id)

    def _fallback_next_question(self, sess: dict[str, Any], answer_text: str, turn_idx: int) -> tuple[str, list[str]]:
        """LLM 离线时的追问生成：结合材料关键词与考生本轮提到的关键词生成自然追问。"""
        mat = sess["material"]
        asked = [t["question"] for t in sess["turns"]]
        # 从考生回答中抓一个长度 4~10 的实义词组做抓手
        segs = [s for s in re.split(r"[，,。；;、\s]+", answer_text or "") if 3 <= len(normalize_text(s)) <= 12]
        anchor = segs[min(1, len(segs) - 1)] if segs else ""
        candidates = [
            f"刚才你提到了「{anchor}」，能具体展开讲讲你在这个环节里遇到的最大的困难是什么，最后是怎么解决的吗？" if anchor else "你刚才说的经历里，遇到过的最大困难是什么？你具体是怎么一步步解决的？",
            "你在这个项目（或经历）中觉得最能体现你个人能力的一件事是什么？为什么这件事是你做成的而不是别人？",
            "如果让你重新做一次刚才说的这个项目，你觉得哪里做得还不够好？你会从哪三个方面改进？",
            "你提到的工作里有没有用到什么具体的指标或数据来衡量效果？这些数字是怎么测出来的？",
            "看你的材料里还提到了专业基础，如果让你给学弟学妹推荐三门最重要的专业课并说明原因，你会选哪三门？",
        ]
        pool = [c for c in candidates if c not in asked]
        # 有材料时优先插入一道围绕材料的题
        if mat and turn_idx % 2 == 1 and len(pool) > 1:
            mat_head = mat.split("。")[0].replace("\n", " ")[:24]
            mq = f"结合你提交的材料中提到的「{mat_head}」，谈谈你对这个方向未来发展趋势的看法？"
            if mq not in asked:
                return mq, ["核心趋势判断", "结合材料内容", "个人独立思考", "表达条理清晰"]
        chosen = pool[0] if pool else candidates[turn_idx % len(candidates)]
        return chosen, ["回答切题具体", "有真实细节或例子", "逻辑结构清晰", "反思与改进深度"]

    def _fallback_review(self, sess: dict[str, Any], answer_text: str, duration_s: float, q_points: list[str]) -> dict[str, Any]:
        clean = normalize_text(answer_text)
        n = len(clean)
        judged = judge_points(q_points, answer_text) if q_points else []
        hits = sum(1 for r in judged if r["hit"]) if judged else 0
        base = 45 + min(40, n / 5.0) + (10 if 25 <= duration_s <= 120 else -8)
        if n < 35:
            score = 38
            comment = "这次回答太短了，考官很难判断你的真实水平。面试里至少要讲清“背景—你做了什么—结果怎样”三件事，哪怕只展开一个例子也比一句话带过强。"
            strengths: list[str] = []
            risks = ["回答过于简略，信息量严重不足", "缺少具体行动与结果细节"]
            ref = "结构化答法：先用一句话点明主题/背景，再讲你承担的具体角色与两个关键动作，最后用一个结果或收获收尾。"
        else:
            score = int(max(50, min(88, base)))
            if hits and n > 60:
                score = min(92, score + 4)
            comment = f"这次回答有实质内容（约 {n} 字、用时 {int(duration_s)} 秒）。建议再收紧结构：开口先抛结论，中间只讲 2~3 个最有说服力的点，每个点配一个具体细节或数据，结尾用一句话总结价值。"
            strengths = ["开口输出了具体信息，没有冷场"]
            risks = []
            if n < 100:
                risks.append("展开略显单薄，关键过程可再展开 30~40 秒")
            if duration_s > 0 and n / (duration_s / 60) > 300:
                risks.append("语速偏快，像赶稿背诵，重点不够突出")
            if not risks:
                risks.append("部分表述偏概括，可补充更具体的个人贡献与量化指标")
            ref = "高分骨架：一句话结论 → 背景与难点 → 我的两个关键动作 → 量化结果 → 一句收获升华。"

        if sess["persona"] == "stress":
            comment = comment.replace("这次回答有实质内容", "内容勉强够用，但说服力还不够硬")
        nq, npts = self._fallback_next_question(sess, answer_text, len(sess["turns"]))
        return {
            "comment": comment,
            "score": score,
            "strengths": strengths[:3],
            "risks": risks[:3],
            "reference_answer": ref,
            "next_question": nq,
            "next_points": npts,
            "provider": "rule",
        }

    async def submit_turn(self, llm: Any, session_id: str, answer_text: str, duration_s: float, filler_count: int = 0) -> dict[str, Any]:
        sess = self.sessions.get(session_id)
        if sess is None:
            raise KeyError("面试会话不存在或已结束，请重新开局")

        q = sess["current_question"]
        q_pts = list(sess["current_points"] or [])
        clean_n = len(normalize_text(answer_text))
        cpm = round(clean_n / max(1.0, duration_s) * 60, 1) if duration_s > 0 else 0.0
        review: Optional[dict[str, Any]] = None
        provider = "rule"

        done_after = (len(sess["turns"]) + 1) >= int(sess["total_turns"])

        if llm is not None:
            try:
                p_info = PERSONAS.get(sess["persona"], PERSONAS["gentle"])
                history_lines = []
                for t in sess["turns"][-4:]:
                    history_lines.append(f"问：{t['question']}\n考生答：{t['answer_text'][:500]}")
                history_txt = "\n".join(history_lines) if history_lines else "（这是面试第一题）"
                sys_p = (
                    f"你是大学考研复试 / 求职面试现场的考官，当前人设：{sess['persona_label']}。{p_info['style_hint']}\n"
                    "任务：针对考生刚才对这第 {cur} 题的回答做出一针见血但有帮助的点评与打分，并在面试未结束时提出下一道有逻辑衔接的追问。\n"
                    "铁律：\n"
                    "1. comment 控制在 60~120 字，必须结合考生刚才回答里具体说了什么（可引用其提到的关键词），指出好在哪或虚在哪，禁止泛泛套话；\n"
                    "2. score 为 0~100 的真实严格分：完全没答或胡言乱语给 20~40 分，一般空泛给 50~65 分，具体有细节给 75~88 分，非常出彩给 90+；\n"
                    "3. strengths 与 risks 各给 1~3 条短语（risks 是本场面试的风险点，便于生成体检报告）；\n"
                    "4. reference_answer 给出这道题的参考回答骨架或示范要点（80~180 字，让考生知道自己该怎么补）；\n"
                    "5. next_question 是下一道题（如果最后一题则填空字符串\"\"），绝不能与已问过的问题重复，优先顺着考生刚才提到但没讲透的点深挖；next_points 给 3~5 个该题期望听到的关键要点短语；\n"
                    "6. 只输出合法 JSON。"
                ).format(cur=len(sess["turns"]) + 1)
                usr_p = (
                    f"【考生提交的背景材料（简历/项目/稿本，可能为空）】\n{sess['material'] or '（未提供材料，按通用专业面试考察）'}\n\n"
                    f"【之前已问过的问题与回答】\n{history_txt}\n\n"
                    f"【本题（第 {len(sess['turns']) + 1}/{sess['total_turns']} 题）】\n题目：{q}\n考察要点：{'、'.join(q_pts)}\n\n"
                    f"【考生刚才的口述转写（约 {clean_n} 字，用时 {duration_s:.1f} 秒，语速 {cpm:.0f} 字/分，口水词 {filler_count} 次）】\n{answer_text[:2000] or '（考生没有说出有效内容，可能完全卡壳）'}\n\n"
                    f"注意：这是第 {len(sess['turns']) + 1} 题，总共 {sess['total_turns']} 题。{'这已经是最后一题，next_question 必须填空字符串。' if done_after else '请生成下一道针对性追问（next_question）。'}"
                )
                raw, _m, _p = await complete_with_schema(
                    llm, sys_p, usr_p, schema=INTERVIEW_TURN_SCHEMA,
                    timeout_s=42.0, temperature=0.4, max_tokens=1100,
                )
                from .recite_scoring import _extract_json_obj
                obj = _extract_json_obj(raw)
                if isinstance(obj, dict) and str(obj.get("comment") or "").strip():
                    sc = obj.get("score")
                    try:
                        sc = float(sc)
                    except Exception:
                        sc = 60.0
                    # 语义护栏：完全没说话不允许给高分
                    if clean_n < 20:
                        sc = min(sc, 45.0)
                    nq = str(obj.get("next_question") or "").strip()
                    if done_after:
                        nq = ""
                    elif not nq or nq in [t["question"] for t in sess["turns"]] or nq == q:
                        nq = self._fallback_next_question(sess, answer_text, len(sess["turns"]))[0]
                    review = {
                        "comment": str(obj["comment"]).strip()[:240],
                        "score": int(round(max(0, min(100, sc)))),
                        "strengths": [str(s).strip()[:60] for s in (obj.get("strengths") or []) if str(s).strip()][:3],
                        "risks": [str(r).strip()[:60] for r in (obj.get("risks") or []) if str(r).strip()][:3],
                        "reference_answer": str(obj.get("reference_answer") or "").strip()[:450],
                        "next_question": nq,
                        "next_points": [str(x).strip()[:24] for x in (obj.get("next_points") or []) if str(x).strip()][:5] or ["内容具体", "逻辑清晰", "有细节支撑"],
                        "provider": "qwen",
                    }
                    provider = "qwen"
            except Exception:
                review = None

        if review is None:
            review = self._fallback_review(sess, answer_text, duration_s, q_pts)
            provider = "rule"
            if done_after:
                review["next_question"] = ""

        if not review.get("reference_answer"):
            review["reference_answer"] = "参考骨架：先亮核心观点，再用一个具体例子展开行动与结果，最后总结收获。"

        turn_record = {
            "turn": len(sess["turns"]) + 1,
            "question": q,
            "answer_text": answer_text,
            "duration_s": round(duration_s, 1),
            "char_count": clean_n,
            "cpm": round(cpm),
            "filler_count": int(filler_count),
            "score": review["score"],
            "comment": review["comment"],
            "strengths": review["strengths"],
            "risks": review["risks"],
            "reference_answer": review["reference_answer"],
            "is_weak": bool(review["score"] < 58 or clean_n < 40),
        }
        sess["turns"].append(turn_record)
        done = len(sess["turns"]) >= int(sess["total_turns"]) or not review["next_question"]

        nq = "" if done else review["next_question"]
        sess["current_question"] = nq
        sess["current_points"] = review.get("next_points") or []
        sess["current_ref"] = review["reference_answer"]
        sess["last_provider"] = provider

        out = {
            "session_id": session_id,
            "turn": turn_record["turn"],
            "turn_score": review["score"],
            "comment": review["comment"],
            "strengths": review["strengths"],
            "risks": review["risks"],
            "reference_answer": review["reference_answer"],
            "done": done,
            "next_turn": (turn_record["turn"] + 1) if not done else None,
            "next_question": nq,
            "next_points": sess["current_points"],
            "provider": provider,
            "is_weak": turn_record["is_weak"],
        }
        if done:
            out["report"] = self.build_final_report(sess)
        return out

    def build_final_report(self, sess: dict[str, Any]) -> dict[str, Any]:
        turns = sess["turns"]
        if not turns:
            return {}
        scores = [t["score"] for t in turns]
        avg_score = int(round(sum(scores) / len(scores)))
        # 面试综合分：均分占 75%，稳定性（最低分不太崩）占 25%
        composite = int(round(avg_score * 0.75 + min(scores) * 0.25))
        blank = sum(1 for t in turns if t["is_weak"])
        avg_s = round(sum(t["duration_s"] for t in turns) / len(turns), 1)
        total_fillers = sum(t["filler_count"] for t in turns)
        if composite >= 85:
            grade, tag = "A", "压轴出场级发挥"
        elif composite >= 72:
            grade, tag = "B", "稳扎稳过型选手"
        elif composite >= 58:
            grade, tag = "C", "有亮点但经不起深挖"
        else:
            grade, tag = "D", "上台前急需急救"

        strengths: list[str] = []
        risks: list[str] = []
        for t in sorted(turns, key=lambda x: -x["score"]):
            for s in t["strengths"]:
                if s and s not in strengths:
                    strengths.append(s)
        for t in sorted(turns, key=lambda x: x["score"]):
            for r in t["risks"]:
                if r and r not in risks:
                    risks.append(r)

        dangerous = [
            {
                "question": t["question"],
                "score": t["score"],
                "reason": t["comment"],
                "reference_answer": t["reference_answer"],
            }
            for t in sorted(turns, key=lambda x: x["score"])[:3]
        ]
        summary = (
            f"{len(turns)} 轮问答综合得分 {composite} 分（{grade} 级 · {tag}）。"
            f"平均每题作答 {avg_s:.0f} 秒，其中 {blank} 道题表现不稳（低于 58 分或明显没答上来）。"
            f"{'你表达底子不错，重点防细节追问。' if composite >= 72 else '先把“结论—行动—结果”三段式骨架练顺，再补充具体数据与例子。'}"
        )
        return {
            "score": composite,
            "avg_turn_score": avg_score,
            "grade": grade,
            "tag": tag,
            "persona_label": sess["persona_label"],
            "total_turns": len(turns),
            "avg_turn_s": avg_s,
            "blank_count": blank,
            "total_fillers": total_fillers,
            "summary": summary,
            "strengths": strengths[:4] or ["愿意开口完整表达"],
            "risks": risks[:4] or ["注意控制单题节奏"],
            "dangerous_questions": dangerous,
            "turns": [
                {
                    "turn": t["turn"], "question": t["question"], "score": t["score"],
                    "duration_s": t["duration_s"], "answer_preview": t["answer_text"][:140],
                    "is_weak": t["is_weak"], "reference_answer": t["reference_answer"],
                }
                for t in turns
            ],
            "provider": sess.get("last_provider", "rule"),
        }

    def finish_early(self, session_id: str) -> dict[str, Any]:
        sess = self.sessions.get(session_id)
        if sess is None:
            raise KeyError("面试会话不存在或已结束")
        return self.build_final_report(sess)

"""模拟考官面试引擎与共享语义判分工具。

原「合书考官」期末刷题模块已下线；此处仅保留模拟考官面试（InterviewEngine）及其兜底评分依赖的
judge_points / 钩子提取等纯工具函数。
"""


from __future__ import annotations
import math
import re
import time
import uuid
from typing import Any, Optional
from .recite_scoring import _batch_vectors, _clean_phrase, lcs_ratio, normalize_text, score_points_against_spoken
from .structured_output import complete_with_schema


_STOP_CHARS = set("的了是在和有与及或者并对于从中为其所等这都就被以到之个一也还又于你把它们我他可以很更最")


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


def _is_english(text: str) -> bool:
    letters = len(re.findall(r"[A-Za-z]", text or ""))
    cjk = len(re.findall(r"[一-鿿]", text or ""))
    return letters >= 20 and letters > cjk * 1.5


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


DEFENSE_PERSONAS: dict[str, dict[str, str]] = {
    "gentle": {
        "label": "温和导师型评委",
        "open_q": "别紧张，我们先从整体上梳理一下。请用一到两分钟简要介绍你的选题背景、要解决的核心问题，以及你完成的主要工作。",
        "style_hint": "像熟悉学生课题的温和导师，语气和缓、先肯定合理部分，再围绕概念不清或论据薄弱处给出启发式追问，帮助汇报人把话说完整。",
    },
    "strict": {
        "label": "严谨评审型评委",
        "open_q": "我们开始正式答辩提问。请先用一分半钟概括你的核心研究结论、关键技术路线，以及支撑这些结论的核心实验或测试数据。",
        "style_hint": "学术标准严格，重点核查数据真实性与测试口径、技术选型对比依据、核心概念边界、个人实际工作量，对含糊其辞与数据无出处必追到底。",
    },
    "stress": {
        "label": "犀利质询型评委",
        "open_q": "时间有限，直接说重点：你的工作和现有方案相比，真正的创新点或不可替代之处到底在哪里？用一个具体例子或数据证明。",
        "style_hint": "风格犀利尖锐的答辩质询评委，专门质疑创新点包装、实验样本偏小、结论外推过度和方案局限性，问题简短有力但对事不对人。",
    },
}


class InterviewEngine:
    """模拟面试与模拟答辩会话管理（服务端内存态，支持 mode='interview' | 'defense'）。"""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _persona_map(mode: str) -> dict[str, dict[str, str]]:
        return DEFENSE_PERSONAS if mode == "defense" else PERSONAS

    def start(self, material: str, persona: str = "gentle", total_turns: int = 5, mode: str = "interview",
              preset_qa: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        mode = "defense" if mode == "defense" else "interview"
        pmap = self._persona_map(mode)
        p = pmap.get(persona, pmap["gentle"])
        turns = max(2, min(10, int(total_turns or 5)))
        sid = uuid.uuid4().hex[:12]
        mat_clean = str(material or "").strip()[:5000]
        open_q = p["open_q"]
        if mode == "defense" and mat_clean:
            first_line = next((ln.strip() for ln in mat_clean.splitlines() if len(ln.strip()) >= 4), mat_clean[:24])
            head = first_line[:26].replace("【", "").replace("】", "")
            open_q = f"我看了你提交的答辩材料（《{head}》相关内容）。请先简要概括你的核心问题、技术路线与最有说服力的一个结论。"

        norm_preset: list[dict[str, Any]] = []
        for item in (preset_qa or [])[:10]:
            qtxt = str((item or {}).get("question") or "").strip()
            if not qtxt:
                continue
            kp = [str(x).strip()[:30] for x in ((item or {}).get("key_points") or []) if str(x).strip()][:6]
            norm_preset.append({
                "qa_id": (item or {}).get("qa_id"),
                "question": qtxt[:200],
                "key_points": kp,
                "reference_answer": str((item or {}).get("reference_answer") or "").strip()[:800],
            })
        if norm_preset:
            # 预设错题补考：严格考原题、顺序固定、支持 1 题起考
            turns = len(norm_preset)
            first = norm_preset[0]
            sess = {
                "session_id": sid,
                "mode": mode,
                "material": (mat_clean or "错题补考专练")[:5000],
                "persona": persona if persona in pmap else "strict",
                "persona_label": p["label"],
                "total_turns": turns,
                "created_at": time.time(),
                "current_question": first["question"],
                "current_points": first["key_points"],
                "current_ref": first["reference_answer"],
                "turns": [],
                "preset_qa": norm_preset,
                "preset_idx": 0,
                "current_qa_id": first.get("qa_id"),
            }
            self.sessions[sid] = sess
            return {
                "session_id": sid,
                "mode": mode,
                "mode_label": "错题补考",
                "is_retry": True,
                "persona": sess["persona"],
                "persona_label": sess["persona_label"],
                "total_turns": turns,
                "turn": 1,
                "question": sess["current_question"],
                "points": list(sess["current_points"]),
            }

        sess = {
            "session_id": sid,
            "mode": mode,
            "material": mat_clean,
            "persona": persona if persona in pmap else "gentle",
            "persona_label": p["label"],
            "total_turns": turns,
            "created_at": time.time(),
            "current_question": open_q,
            "current_points": (
                ["研究背景与问题清晰", "核心工作与方法明确", "主要结论有依据", "个人贡献点清楚"]
                if mode == "defense" else
                ["个人背景清晰", "具体经历或项目", "个人职责与贡献", "成果与收获"]
            ),
            "current_ref": (
                "高分陈述骨架：一句话说清研究问题 → 为什么值得做 → 用了什么方法/系统 → 最关键的一组结果数据 → 一句创新点或价值总结。"
                if mode == "defense" else
                "介绍背景与亮点：说清角色分工、具体行动、遇到的难点及量化结果、个人成长收获。"
            ),
            "turns": [],
            "current_qa_id": None,
        }
        self.sessions[sid] = sess
        return {
            "session_id": sid,
            "mode": mode,
            "mode_label": "模拟答辩" if mode == "defense" else "模拟面试",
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
        """LLM 离线时的追问生成：面试与答辩使用各自的专业追问库，并结合材料与本轮回答关键词。"""
        mat = sess["material"]
        asked = [t["question"] for t in sess["turns"]]
        segs = [s for s in re.split(r"[，,。；;、\s]+", answer_text or "") if 3 <= len(normalize_text(s)) <= 12]
        anchor = segs[min(1, len(segs) - 1)] if segs else ""
        if sess.get("mode") == "defense":
            candidates = [
                f"刚才你提到了「{anchor}」，这里的实现原理或计算公式能具体解释一下吗？为什么它适用于你的问题？" if anchor else "你的核心方案中，最关键的一步原理是什么？为什么它适合解决这个问题？",
                "你论文（报告）里的核心性能指标是怎么测出来的？测试集规模、对照基线和评价口径分别是什么？",
                "你的工作和传统方法或现成开源方案相比，具体优势和代价（比如延迟、资源占用）分别是什么？",
                "如果实验数据波动或现场环境变差（比如噪声、口音、网络不稳定），你的结论还成立吗？你做过哪些鲁棒性验证？",
                "客观评价一下，你目前这项工作最大的局限性是什么？如果再做三个月，你最优先改进哪一块？",
            ]
            pts_pool = [
                ["原理讲透", "适用条件明确", "非背诵原稿"],
                ["指标定义清楚", "有对照与测试口径", "数据能溯源"],
                ["对比对象合理", "优势有证据", "能承认代价"],
                ["考虑干扰边界", "有验证方法", "不盲目外推结论"],
                ["能正视局限", "改进方向具体可行", "态度诚恳不狡辩"],
            ]
        else:
            candidates = [
                f"刚才你提到了「{anchor}」，能具体展开讲讲你在这个环节里遇到的最大的困难是什么，最后是怎么解决的吗？" if anchor else "你刚才说的经历里，遇到过的最大困难是什么？你具体是怎么一步步解决的？",
                "你在这个项目（或经历）中觉得最能体现你个人能力的一件事是什么？为什么这件事是你做成的而不是别人？",
                "如果让你重新做一次刚才说的这个项目，你觉得哪里做得还不够好？你会从哪三个方面改进？",
                "你提到的工作里有没有用到什么具体的指标或数据来衡量效果？这些数字是怎么测出来的？",
                "看你的材料里还提到了专业基础，如果让你给学弟学妹推荐三门最重要的专业课并说明原因，你会选哪三门？",
            ]
            pts_pool = [
                ["回答切题具体", "有真实细节或例子", "逻辑结构清晰", "反思与改进深度"],
            ] * len(candidates)
        pool = [(c, pts_pool[i]) for i, c in enumerate(candidates) if c not in asked]
        if mat and turn_idx % 2 == 1 and len(pool) > 1:
            mat_head = mat.split("。")[0].replace("\n", " ")[:24]
            mq = (
                f"你提交的材料里提到了「{mat_head}」，能不能具体讲讲这一部分背后的技术取舍或实验依据？"
                if sess.get("mode") == "defense" else
                f"结合你提交的材料中提到的「{mat_head}」，谈谈你对这个方向未来发展趋势的看法？"
            )
            if mq not in asked:
                return mq, (["紧扣材料内容", "讲清取舍依据", "有独立思考"] if sess.get("mode") == "defense" else ["核心趋势判断", "结合材料内容", "个人独立思考", "表达条理清晰"])
        chosen, cpts = pool[0] if pool else (candidates[turn_idx % len(candidates)], pts_pool[turn_idx % len(pts_pool)])
        return chosen, cpts

    def _fallback_review(self, sess: dict[str, Any], answer_text: str, duration_s: float, q_points: list[str]) -> dict[str, Any]:
        is_def = sess.get("mode") == "defense"
        who = "评委" if is_def else "考官"
        clean = normalize_text(answer_text)
        n = len(clean)
        judged = judge_points(q_points, answer_text) if q_points else []
        hits = sum(1 for r in judged if r["hit"]) if judged else 0
        base = 45 + min(40, n / 5.0) + (10 if 25 <= duration_s <= 120 else -8)
        if n < 35:
            score = 38
            comment = (
                f"这次回答太短了，{who}很难判断你对课题的真实掌握程度。答辩里至少要讲清“问题是什么—用了什么方法—得到什么结论/数据”三件事，哪怕只把一个小点讲透也比一句话带过强。"
                if is_def else
                "这次回答太短了，考官很难判断你的真实水平。面试里至少要讲清“背景—你做了什么—结果怎样”三件事，哪怕只展开一个例子也比一句话带过强。"
            )
            strengths: list[str] = []
            risks = ["回答过于简略，信息量严重不足", "缺少具体方法、数据或结果细节"] if is_def else ["回答过于简略，信息量严重不足", "缺少具体行动与结果细节"]
            ref = "高分答法：先一句话直接回应评委的问题（是/否/核心结论），再展开方法原理或实验依据，最后补一句边界条件或数据结果。"
        else:
            score = int(max(50, min(88, base)))
            if hits and n > 60:
                score = min(92, score + 4)
            comment = f"这次回答有实质内容（约 {n} 字、用时 {int(duration_s)} 秒）。建议再收紧结构：开口先抛结论直接回应问题，中间只讲 2~3 个最有说服力的点，每个点配上原理依据或测试数据，结尾一句话总结。"
            strengths = ["开口输出了具体信息，没有冷场"]
            risks = []
            if n < 100:
                risks.append("展开略显单薄，核心原理或数据出处可再讲透一些")
            if duration_s > 0 and n / (duration_s / 60) > 300:
                risks.append("语速偏快，像赶稿背诵，重点不够突出")
            if not risks:
                risks.append(
                    "部分表述偏概括，建议补充实验测试条件、指标口径与个人工作量说明"
                    if is_def else
                    "部分表述偏概括，可补充更具体的个人贡献与量化指标"
                )
            ref = "高分骨架：一句话结论 → 方法/原理依据 → 具体实验或项目数据 → 边界与局限说明。" if is_def else "高分骨架：一句话结论 → 背景与难点 → 我的两个关键动作 → 量化结果 → 一句收获升华。"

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

        is_def = sess.get("mode") == "defense"
        who = "汇报人" if is_def else "考生"

        if llm is not None:
            try:
                pmap = self._persona_map(sess.get("mode", "interview"))
                p_info = pmap.get(sess["persona"], pmap["gentle"])
                history_lines = []
                for t in sess["turns"][-4:]:
                    history_lines.append(f"问：{t['question']}\n{who}答：{t['answer_text'][:500]}")
                history_txt = "\n".join(history_lines) if history_lines else ("（这是答辩第一题）" if is_def else "（这是面试第一题）")
                scene_role = (
                    "大学毕业论文答辩 / 课程设计答辩现场的评审老师"
                    if is_def else
                    "大学考研复试 / 求职面试现场的考官"
                )
                focus_desc = (
                    "重点围绕汇报人提交的答辩稿/材料，追问研究问题与意义、技术路线原理与选型依据、实验或测试数据真实性与口径、个人工作量与创新点、结论边界与不足；"
                    if is_def else
                    "重点围绕考生的简历/项目材料，追问专业基础、个人真实职责与贡献、项目细节与量化成果、解决问题的思路与成长；"
                )
                sys_p = (
                    f"你是{scene_role}，当前人设：{sess['persona_label']}。{p_info['style_hint']}\n"
                    f"{focus_desc}\n"
                    f"任务：针对{who}刚才对这第 {{cur}} 题的回答做出一针见血但有帮助的点评与打分，并在本场未结束时提出下一道有逻辑衔接的追问。\n"
                    "铁律：\n"
                    f"1. comment 控制在 60~120 字，必须结合{who}刚才回答里具体说了什么（可引用其提到的关键词），指出好在哪或虚在哪，禁止泛泛套话；\n"
                    "2. score 为 0~100 的真实严格分：完全没答或胡言乱语给 20~40 分，一般空泛给 50~65 分，具体有细节给 75~88 分，非常出彩给 90+；\n"
                    f"3. strengths 与 risks 各给 1~3 条短语（risks 是本场{'答辩' if is_def else '面试'}暴露的风险点，便于生成复盘报告）；\n"
                    f"4. reference_answer 给出这道题的参考回答骨架或示范要点（80~180 字，让{who}知道自己该怎么补）；\n"
                    f"5. next_question 是下一道题（如果最后一题则填空字符串\"\"），绝不能与已问过的问题重复，优先顺着{who}刚才提到但没讲透的点深挖；next_points 给 3~5 个该题期望听到的关键要点短语；\n"
                    "6. 只输出合法 JSON。"
                ).format(cur=len(sess["turns"]) + 1)
                mat_label = "汇报人提交的答辩稿 / PPT 大纲 / 论文摘要" if is_def else "考生提交的背景材料（简历/项目/稿本，可能为空）"
                usr_p = (
                    f"【{mat_label}】\n{sess['material'] or '（未提供材料，按通用专业考察）'}\n\n"
                    f"【之前已问过的问题与回答】\n{history_txt}\n\n"
                    f"【本题（第 {len(sess['turns']) + 1}/{sess['total_turns']} 题）】\n题目：{q}\n考察要点：{'、'.join(q_pts)}\n\n"
                    f"【{who}刚才的口述转写（约 {clean_n} 字，用时 {duration_s:.1f} 秒，语速 {cpm:.0f} 字/分，口水词 {filler_count} 次）】\n{answer_text[:2000] or f'（{who}没有说出有效内容，可能完全卡壳）'}\n\n"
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

        preset_qa = sess.get("preset_qa") or []
        cur_idx = int(sess.get("preset_idx", 0) or 0)
        cur_item = preset_qa[cur_idx] if preset_qa and 0 <= cur_idx < len(preset_qa) else None
        if cur_item and str(cur_item.get("reference_answer") or "").strip():
            review["reference_answer"] = str(cur_item["reference_answer"]).strip()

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
            # 错题补考按意思与得分点给分，不因简洁作答字数不足 40 而误判未过；普通模拟维持防敷衍阈值 40 字
            "is_weak": bool(review["score"] < 58 or clean_n < (15 if preset_qa else 40)),
            "qa_item_id": sess.get("current_qa_id"),
        }
        sess["turns"].append(turn_record)
        if preset_qa:
            next_idx = cur_idx + 1
            if next_idx < len(preset_qa):
                done = False
                sess["preset_idx"] = next_idx
                nxt = preset_qa[next_idx]
                nq = nxt["question"]
                sess["current_question"] = nq
                sess["current_points"] = list(nxt.get("key_points") or [])
                sess["current_ref"] = str(nxt.get("reference_answer") or "")
                sess["current_qa_id"] = nxt.get("qa_id")
            else:
                done = True
                nq = ""
                sess["current_question"] = ""
        else:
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
            "qa_item_id": turn_record.get("qa_item_id"),
        }
        if done:
            out["report"] = self.build_final_report(sess)
        out["mode"] = sess.get("mode", "interview")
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
        mode = sess.get("mode", "interview")
        scene_word = "答辩" if mode == "defense" else "面试"
        summary = (
            f"{scene_word}共 {len(turns)} 轮问答综合得分 {composite} 分（{grade} 级 · {tag}）。"
            f"平均每题作答 {avg_s:.0f} 秒，其中 {blank} 道题表现不稳（低于 58 分或明显没答上来）。"
            f"{'你表达底子不错，重点防细节追问。' if composite >= 72 else '先把“结论—依据—数据”三段式骨架练顺，再补充具体数据与例子。'}"
        )
        return {
            "mode": mode,
            "mode_label": "模拟答辩" if mode == "defense" else "模拟面试",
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

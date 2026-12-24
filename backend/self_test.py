"""脱稿自测（耳返教练）核心算法：

- 遮稿大纲与论点槽位抽取（允许换说法，按论点覆盖而非逐字背诵判断）
- 三信号语义卡壳检测：静音停顿 / 水词填充 / 绕圈自我重复
- 防依赖提示阶梯：思路大纲 → 关键词槽位 → 短桥接 → 半句骨架 → 原句兜底
- 场外提问（非讲者说话）与耳语回声区分、自测健康分合成

全部确定性实现，不依赖同步大模型调用，卡壳判定零 LLM 延迟。
"""
from __future__ import annotations

import math
import re
from collections import deque
from difflib import SequenceMatcher
from typing import Any, Iterable, Optional

from .script_model import normalize_text

STOP_SLOTS = {
    "我们", "可以", "进行", "这个", "一个", "一些", "什么", "怎么", "通过", "因为", "所以",
    "但是", "就是", "那个", "然后", "如果", "已经", "没有", "不是", "还是", "以及", "对于",
    "关于", "目前", "非常", "比较", "主要", "需要", "能够", "实现", "时候", "方面", "问题",
    "大家", "老师", "今天", "接下来", "首先", "其次", "最后", "其实", "这样", "那么", "the",
    "and", "for", "with", "that", "this", "from", "are", "is", "to", "of", "in", "on", "a", "an",
}

FILLER_RE = re.compile(
    r"(嗯+|啊+|呃+|额+|唔+|噢+|哦+|唉+|哎+|嗯哼|那个|就是|这个|然后|那什么|怎么说呢|怎么说|"
    r"就是说|然后呢|对对对|我想想|让我想想|等一下|umm+|uh+|er+|well)"
)

# 非讲者提问文本的最低质量门槛：纯语气词、极短碎片、明显耳语回声碎片不算有效问题
_QA_STOP_ONLY = re.compile(r"^(嗯+|啊+|哦+|好|好的|行|可以|是的|对|谢谢|感谢)+$")


def _tokenize_keywords(text: str) -> list[str]:
    """优先 jieba 词性标注提取名词/动名词槽位，不可用时退回标点短语切分。"""
    raw = text or ""
    found: list[str] = []
    seen: set[str] = set()

    def add(t: str) -> None:
        t = (t or "").strip(" \t\r\n，。、；：,.!?（）()「」《》“”\"'")
        if not t or t in seen or t.lower() in STOP_SLOTS:
            return
        n = normalize_text(t)
        if len(n) < 2:
            return
        seen.add(t)
        found.append(t)

    # 英文技术词 / 数字组合先收（如 ASR、Qwen、100%、27B）
    for m in re.findall(r"[A-Za-z][A-Za-z0-9+#_.-]{1,}|\d+(?:\.\d+)?%?", raw):
        if m.lower() not in STOP_SLOTS:
            add(m)

    try:
        import jieba.posseg as pseg
        pairs = pseg.lcut(raw)
        for word, flag in pairs:
            if not flag:
                continue
            if flag.startswith(("n", "v", "eng", "t")) and not flag.startswith("uj"):
                if 2 <= len(word) <= 8 or re.search(r"[A-Za-z0-9]", word):
                    add(word)
            if len(found) >= 6:
                break
    except Exception:
        pass

    if len(found) < 2:
        for seg in re.split(r"[，。、；：,.!?；\n]|以及|并且|同时|不仅|而且", raw):
            seg = seg.strip()
            if 2 <= len(normalize_text(seg)) <= 10:
                add(seg)
            elif len(normalize_text(seg)) > 10:
                add(seg[:8])
    return found[:6]


def build_cue_outline(cue_text: str, lang: str = "zh", max_slots: int = 4) -> dict[str, Any]:
    """把一句原稿压成遮稿大纲（关键词组合）与论点槽位列表。"""
    kws = _tokenize_keywords(cue_text)
    # 纯标点分隔但 jieba 词过碎时补充短语骨架
    if not kws:
        short = re.split(r"[，。、；：,.!?]", cue_text or "")
        kws = [s.strip()[:6] for s in short if s.strip()][:3]
    slots = kws[:max(2, int(max_slots))]
    outline = " · ".join(slots[:3]) if slots else (cue_text or "")[:10]
    return {
        "outline": outline,
        "slots": slots,
        "slot_norms": [normalize_text(s) for s in slots],
    }


def _fuzzy_contains(hay: str, needle: str) -> bool:
    """槽位匹配：中文允许 1 字 ASR 同音/近音误差（长度≥3），英文用词边界匹配。"""
    if not hay or not needle:
        return False
    if needle in hay:
        return True
    n = len(needle)
    if n < 3 or not re.search(r"[\u4e00-\u9fff]", needle):
        return False
    max_err = 1 if n <= 6 else 2
    best = 0.0
    for i in range(0, max(0, len(hay) - n + 1)):
        sub = hay[i:i + n]
        score = SequenceMatcher(None, needle, sub).ratio()
        if score > best:
            best = score
        if best >= (n - max_err) / n:
            return True
    return False


def match_slots(slot_norms: Iterable[str], spoken_text: str) -> list[bool]:
    hay = normalize_text(spoken_text or "")
    return [_fuzzy_contains(hay, s) for s in slot_norms]


def build_self_test_snapshot(
    cues: list[Any],
    script_id: str,
    pos: int,
    current_cue: int,
    covered_by_cue: dict[int, list[int]],
    cue_stats: Optional[dict[int, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """生成下发给前端/桌面端的遮稿大纲快照（不含完整原句 text，真正遮稿）。"""
    outlines = getattr(build_self_test_snapshot, "_outline_cache", None)
    cache_key = (str(script_id), id(cues[0]) if cues else 0, len(cues))
    if outlines is None:
        outlines = {}
        build_self_test_snapshot._outline_cache = outlines  # type: ignore[attr-defined]
    cached = outlines.get(cache_key)
    if cached is None:
        built = []
        for c in cues:
            info = build_cue_outline(c.text)
            built.append({
                "index": int(c.index),
                "paragraph": int(getattr(c, "paragraph", 0) or 0),
                "char_start": int(getattr(c, "char_start", 0) or 0),
                "char_end": int(getattr(c, "char_end", 0) or 0),
                "outline": info["outline"],
                "slots": info["slots"],
                "slot_count": len(info["slots"]),
                "is_long": len(c.text or "") > 90,
            })
        if len(outlines) > 16:
            outlines.clear()
        outlines[cache_key] = built
        cached = built

    items = []
    stats = cue_stats or {}
    total_slots = 0
    total_hit = 0
    for meta, c in zip(cached, cues):
        hits = list(covered_by_cue.get(meta["index"], []))
        total_slots += meta["slot_count"]
        total_hit += len(hits)
        st = stats.get(meta["index"], {})
        hit_cnt = len([s for s in range(meta["slot_count"]) if s in hits])
        items.append({
            **meta,
            "slots": meta["slots"],
            "covered": [s in hits for s in range(meta["slot_count"])],
            "hit_count": hit_cnt,
            "stalls": int(st.get("stalls", 0)),
            "whispers": int(st.get("whispers", 0)),
            "ladder_level": int(st.get("ladder_level", 0)),
            "is_current": meta["index"] == current_cue,
            "is_done": meta["index"] < current_cue or bool(meta["slot_count"] and hit_cnt >= meta["slot_count"]),
        })
    # 当前句的大纲可展开显示全部槽位；已完成的句显示覆盖状态；未到的句只给一句话提示前 2 个槽位避免泄底
    public_items = []
    for it in items:
        if it["is_current"]:
            pub_slots = it["slots"]
        elif it["is_done"]:
            pub_slots = it["slots"]
        else:
            pub_slots = it["slots"][:2]
        public_items.append({k: v for k, v in {**it, "slots": pub_slots}.items()})

    return {
        "enabled": True,
        "pos": int(pos),
        "current_cue": int(current_cue),
        "current_index": int(current_cue),
        "current_outline": cached[current_cue]["outline"] if 0 <= current_cue < len(cached) else "",
        "current_slots": items[current_cue]["slots"] if 0 <= current_cue < len(items) else [],
        "current_covered": items[current_cue]["covered"] if 0 <= current_cue < len(items) else [],
        "total_slots": total_slots,
        "covered_slots": total_hit,
        "slot_coverage": round(total_hit / total_slots, 4) if total_slots else 0.0,
        "cue_count": len(public_items),
        "items": public_items,
    }


class SemanticStallDetector:
    """三信号语义卡壳：静音停顿（session 侧）+ 水词填充 + 绕圈自我重复。"""

    def __init__(self, window_s: float = 7.0):
        self.window_s = float(window_s)
        self.events: deque[tuple[float, str, bool]] = deque()

    def reset(self) -> None:
        self.events.clear()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def observe(self, text: str, now: float) -> None:
        text = (text or "").strip()
        if not text:
            return
        norm = normalize_text(text)
        if len(norm) < 1:
            return
        # 如果同一条 partial 反复刷新，只更新最新一条相近文本，避免把 partial 次数当重复说话次数
        if self.events and (now - self.events[-1][0]) < 0.6 and self.events[-1][1] != text:
            prev_text, prev_f = self.events[-1][1], self.events[-1][2]
            # 若新文本包含旧文本（partial 增长），用新的替换旧的
            if prev_text in text and normalize_text(prev_text) != normalize_text(text):
                self.events.pop()
                self.events.append((now, text, self._is_pure_filler(text)))
                self._prune(now)
                return
        self.events.append((now, text, self._is_pure_filler(text)))
        self._prune(now)

    @staticmethod
    def _is_pure_filler(text: str) -> bool:
        norm = normalize_text(text)
        if not norm:
            return False
        stripped = FILLER_RE.sub("", norm)
        stripped = re.sub(r"[\u4e00-\u9fff]{1,2}", lambda m: m.group(0) if m.group(0) not in ("啊", "嗯", "呃", "额", "哦") else "", stripped)
        # 更稳妥：去掉水词后直接看剩余实义字符数
        rem = FILLER_RE.sub("", norm)
        return len(rem) <= 1

    def filler_ratio(self, now: float) -> tuple[float, int]:
        self._prune(now)
        if not self.events:
            return 0.0, 0
        pure = sum(1 for _t, _x, f in self.events if f)
        total_chars = sum(len(normalize_text(x)) for _t, x, _f in self.events)
        filler_chars = sum(len(FILLER_RE.findall(x)) and sum(len(m) for m in FILLER_RE.findall(x)) for _t, x, _f in self.events)
        char_ratio = (filler_chars / total_chars) if total_chars > 0 else 0.0
        event_ratio = pure / len(self.events)
        ratio = max(char_ratio, event_ratio if pure >= 2 else char_ratio)
        return min(1.0, ratio), pure

    def repetition_ratio(self, now: float) -> float:
        """最近窗口内非纯语气词发言之间的最大重复覆盖度（绕圈自我重复）。"""
        self._prune(now)
        texts = [normalize_text(x) for _t, x, f in self.events if not f and len(normalize_text(x)) >= 4]
        if len(texts) < 2:
            # 单条 utterance 内部的重复词组（例如“就是……就是……”重复念同一片段）
            joined = normalize_text(" ".join(x for _t, x, f in self.events if not f))
            return self._internal_repeat(joined)
        best = self._internal_repeat(normalize_text(" ".join(x for _t, x, f in list(self.events)[-6:] if not f)))
        for i in range(len(texts) - 1):
            for j in range(i + 1, len(texts)):
                a, b = texts[i], texts[j]
                sh = 4 if len(a) >= 6 and len(b) >= 6 else 3
                if len(a) < sh or len(b) < sh:
                    continue
                grams_a = {a[k:k + sh] for k in range(len(a) - sh + 1)}
                grams_b = {b[k:k + sh] for k in range(len(b) - sh + 1)}
                inter = len(grams_a & grams_b)
                cov = inter / max(1, min(len(grams_a), len(grams_b)))
                best = max(best, cov)
        return best

    @staticmethod
    def _internal_repeat(text: str) -> float:
        if len(text) < 8:
            return 0.0
        half = len(text) // 2
        a, b = text[:half], text[half:]
        m = SequenceMatcher(None, a, b).ratio()
        return m if m >= 0.72 else 0.0

    def evaluate(self, now: float, no_progress_s: float, min_stall_s: float = 0.8) -> dict[str, Any]:
        filler_ratio, pure_fillers = self.filler_ratio(now)
        rep_ratio = self.repetition_ratio(now)
        reasons: list[str] = []
        if no_progress_s >= min_stall_s:
            if filler_ratio >= 0.45 or pure_fillers >= 2:
                reasons.append("filler")
            if rep_ratio >= 0.62:
                reasons.append("loop")
        return {
            "semantic_stall": bool(reasons),
            "reasons": reasons,
            "filler_ratio": round(filler_ratio, 3),
            "repetition_ratio": round(rep_ratio, 3),
            "no_progress_s": round(no_progress_s, 3),
            "pure_fillers": pure_fillers,
        }


LADDER_LABELS = {
    1: "思路大纲",
    2: "关键词槽位",
    3: "短桥接",
    4: "半句骨架",
    5: "原句兜底",
}


def _clip_chars(text: str, n: int) -> str:
    s = (text or "").strip()
    if len(s) <= n:
        return s
    part = s[:n]
    # 尽量不在半词处生硬截断，但在中文逗号/空格处可自然收
    m = list(re.finditer(r"[，,、：:；; ]", part))
    if m and m[-1].start() >= n * 0.55:
        return part[: m[-1].start()]
    return part


def choose_ladder_step(level: int, cue_text: str, remaining_text: str,
                       outline: str, slots: list[str], covered: list[bool]) -> dict[str, Any]:
    """按提示阶梯等级生成防依赖提示。等级 1 最轻，等级 5 才播原句。"""
    lv = max(1, min(5, int(level)))
    missing = [s for i, s in enumerate(slots) if i < len(covered) and not covered[i]]
    focus = missing or slots[:3]
    rem = (remaining_text or "").strip() or (cue_text or "").strip()
    if lv == 1:
        hint = " · ".join(focus[:2]) if focus else outline
        return {"text": hint, "ladder_level": 1, "label": LADDER_LABELS[1], "kind": "outline", "max_len": len(hint)}
    if lv == 2:
        hint = " / ".join(focus[:3]) if focus else outline
        return {"text": hint, "ladder_level": 2, "label": LADDER_LABELS[2], "kind": "keywords", "max_len": len(hint)}
    if lv == 3:
        # 短桥接：优先取剩余原稿中的前 8 字（对应核心动作词）
        hint = _clip_chars(rem, 8)
        return {"text": hint, "ladder_level": 3, "label": LADDER_LABELS[3], "kind": "bridge", "max_len": len(hint)}
    if lv == 4:
        hint = _clip_chars(rem, 14)
        return {"text": hint, "ladder_level": 4, "label": LADDER_LABELS[4], "kind": "skeleton", "max_len": len(hint)}
    return {
        "text": rem,
        "ladder_level": 5,
        "label": LADDER_LABELS[5],
        "kind": "full",
        "max_len": len(rem),
    }


def next_ladder_level(prev_level: int, progressed_since_last: bool) -> int:
    """用户接上了（有推进）但很快又卡：升一级或保持上一级适度加力；连续没推进则逐级加压。"""
    if prev_level <= 0:
        return 1
    if progressed_since_last:
        # 上次提示后曾推进过：本次先给同级的思路/关键词，不猛加全句
        return max(1, min(5, prev_level))
    return min(5, prev_level + 1)


def is_meaningful_qa_text(text: str) -> bool:
    norm = normalize_text(text or "")
    if len(norm) < 3:
        return False
    if _QA_STOP_ONLY.match(norm):
        return False
    if FILLER_RE.sub("", norm).strip() == "":
        return False
    return True


def compute_self_test_score(
    slot_total: int, slot_hit: int, duration_s: float, stall_seconds_total: float,
    whisper_count: int, self_recoveries: int, hint_resumed: int, finished_or_progress: float,
) -> float:
    """自测综合健康分（0–100）：论点覆盖 45% + 流畅度 30% + 自主接回与低依赖 25%。"""
    cover = (slot_hit / slot_total) if slot_total > 0 else max(0.0, min(1.0, finished_or_progress))
    fluency = 1.0 if duration_s <= 0 else max(0.0, min(1.0, 1.0 - (stall_seconds_total / max(duration_s, 1.0)) * 2.2))
    total_resolves = self_recoveries + hint_resumed
    autonomy = (self_recoveries / total_resolves) if total_resolves > 0 else (0.9 if whisper_count == 0 else 0.6)
    score = 100.0 * (0.45 * cover + 0.30 * fluency + 0.25 * autonomy)
    return round(max(0.0, min(100.0, score)), 1)

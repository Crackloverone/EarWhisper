"""「5 分钟汇报急救室」与「60 秒口才挑战」核心计算（v2.0）。

确定性优先：
- 时长/超时比例、口水词次数与时间点、分段语速快慢警报、急救评分等全部由确定性算法计算，可测试、可复现、不编造；
- Qwen 只负责它不擅长之外真正擅长的「理解语义并精炼改写压稿 + 提炼 5 个极简提词关键词」，离线时自动规则压稿兜底并如实标注。
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .recite_scoring import normalize_text
from .structured_output import complete_with_schema

# 按长度降序匹配，避免「就是说」被重复算成「就是」、「然后的话」被重复算成「然后」
FILLER_WORDS = [
    "然后的话", "就是说", "怎么说呢", "那个那个", "然后然后", "就是就是",
    "然后", "那个", "就是", "这个", "对吧", "好吧", "嗯嗯", "嗯", "呃", "额", "其实", "反正", "的话",
]

LOGIC_GROUPS = {
    "顺序分层": ["首先", "第一", "第二点", "第二", "第三", "其次", "再次", "最后", "一方面", "另一方面", "第一条", "第二条"],
    "因果推导": ["因为", "所以", "因此", "之所以", "导致", "根源在于", "原因", "从而"],
    "转折递进": ["但是", "然而", "不过", "而且", "并且", "更重要的是", "不仅", "与此同时", "相反"],
    "举例总结": ["比如", "例如", "举个例子", "拿……来说", "说白了", "总之", "总的来说", "换句话说", "归根结底", "总结一下"],
}

CLINIC_COMPRESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "compressed_script": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "cut_summary": {"type": "string"},
        "estimated_seconds": {"type": "number"},
    },
    "required": ["compressed_script", "keywords", "cut_summary", "estimated_seconds"],
}


def fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def count_units(text: str) -> int:
    """有效字数统计：中文汉字 + 英文单词数 + 连续数字串。"""
    t = str(text or "")
    cjk = len(re.findall(r"[一-鿿]", t))
    en_words = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t))
    nums = len(re.findall(r"\d+(?:\.\d+)?", t))
    return cjk + en_words + nums


def find_fillers(text: str, duration_s: float = 0.0) -> dict[str, Any]:
    """非重叠扫描口水词，返回各词次数与按转写时间轴估算的精确到秒的时点列表。"""
    t = str(text or "")
    counts: dict[str, int] = {}
    positions: dict[str, list[int]] = {}
    i = 0
    n = len(t)
    ordered = sorted(set(FILLER_WORDS), key=lambda w: -len(w))
    while i < n:
        matched = None
        for w in ordered:
            if t.startswith(w, i):
                # 「这个」若在「这个系统/这个方法」中且前后紧邻实义词，降低误判：统计仍记录，但保留在主表
                matched = w
                break
        if matched:
            counts[matched] = counts.get(matched, 0) + 1
            positions.setdefault(matched, []).append(i)
            i += len(matched)
        else:
            i += 1
    total = sum(counts.values())
    per_min = round(total / max(0.2, duration_s / 60.0), 1) if duration_s > 0 else 0.0

    items = []
    for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        times = []
        for p in positions[w][:12]:
            ts = (p / max(1, n)) * duration_s if duration_s > 0 else 0.0
            times.append({"s": round(ts, 1), "label": fmt_mmss(ts)})
        items.append({"word": w, "count": c, "times": times})
    return {"total": total, "per_min": per_min, "items": items}


def parse_script_paragraphs(script_text: str) -> list[str]:
    """把讲稿或 PPT 大纲按页标记 / 空行 / 换行拆成段落列表。"""
    raw = str(script_text or "").replace("\r\n", "\n")
    # 先按【第X页...】或「第X页」标记切分（保留标记到段首）
    blocks = re.split(r"(?=\n\s*(?:【第?\d+页|\*\*第?\d+页|第\s*\d+\s*页[ ：:]))|\n\s*\n", raw)
    paras: list[str] = []
    for b in blocks:
        lines = [ln.strip() for ln in b.split("\n") if ln.strip()]
        joined = "\n".join(lines).strip()
        if not joined:
            continue
        # 若整块仍很长且无分页标记，按句号聚成 80~180 字语义段
        if len(joined) > 220 and "【" not in joined[:4]:
            sents = re.split(r"(?<=[。！？!?])", joined)
            cur = ""
            for s in sents:
                if len(cur) + len(s) > 160 and cur:
                    paras.append(cur)
                    cur = s
                else:
                    cur += s
            if cur.strip():
                paras.append(cur.strip())
        else:
            paras.append(joined)
    return paras


def build_segment_timeline(segments: list[dict[str, Any]], duration_s: float) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    prev_end = 0.0
    for seg in segments or []:
        txt = str((seg or {}).get("text") or "").strip()
        if not txt:
            continue
        try:
            st = float(seg.get("start_s", prev_end))
            en = float(seg.get("end_s", st + 2))
        except Exception:
            st, en = prev_end, prev_end + 2.0
        st = max(0.0, min(st, max(duration_s, en)))
        en = max(st + 0.5, en)
        clean.append({"text": txt, "start_s": round(st, 2), "end_s": round(en, 2)})
        prev_end = en
    if not clean and duration_s > 0:
        # 无细粒度片段时退化整段（语速曲线分析自动标 estimated）
        pass
    return clean


def speech_rate_buckets(segments: list[dict[str, Any]], duration_s: float) -> list[dict[str, Any]]:
    """按 25 秒桶（桶间重叠 10 秒步进）统计实际说话窗口语速，抓语速飙车与忘词冷场区间。"""
    if duration_s < 12 or not segments:
        return []
    bucket_s = 25.0
    step_s = 20.0
    alerts: list[dict[str, Any]] = []
    t = 0.0
    seen_kinds: list[tuple[float, str]] = []
    while t < duration_s - 4:
        end = min(duration_s, t + bucket_s)
        win_s = end - t
        chars = 0.0
        voiced_s = 0.0
        sample = ""
        for seg in segments:
            st, en = seg["start_s"], seg["end_s"]
            u = count_units(seg["text"])
            if u <= 0:
                continue
            # 段内按时间线性摊入窗口
            overlap = max(0.0, min(en, end) - max(st, t))
            span = max(0.5, en - st)
            chars += u * (overlap / span)
            voiced_s += overlap
            if overlap > 0 and len(sample) < 26:
                sample += seg["text"][: 26 - len(sample)]
        # 语速过快（赶火车背书）按有声片段时长计算（避免“说10秒停15秒”把狂奔语速平均掉）；
        # 语速过慢（忘词冷场）按墙钟窗口时长计算（停顿与冷场本身就是过慢的一部分）。
        cpm_fast = round(chars / max(2.0, voiced_s) * 60)
        cpm_slow = round(chars / max(1.0, win_s) * 60)
        cpm = cpm_fast if cpm_fast >= 258 else cpm_slow
        kind = ""
        if cpm_fast >= 258 and voiced_s >= 3.0:
            kind = "fast"
            cpm = cpm_fast
        elif cpm_slow <= 135 and t >= 8:
            kind = "slow"
            cpm = cpm_slow
        if kind:
            # 相邻同类警报合并避免刷屏
            if alerts and alerts[-1]["kind"] == kind and t - alerts[-1]["end_s"] <= 15:
                alerts[-1]["end_s"] = round(end, 1)
                alerts[-1]["max_cpm"] = max(alerts[-1]["max_cpm"], cpm) if kind == "fast" else min(alerts[-1]["max_cpm"], cpm)
                alerts[-1]["cpm"] = alerts[-1]["max_cpm"]
            else:
                alerts.append({
                    "start_s": round(t, 1), "end_s": round(end, 1),
                    "range_label": f"{fmt_mmss(t)}–{fmt_mmss(end)}",
                    "cpm": cpm, "max_cpm": cpm, "kind": kind,
                    "text_preview": sample,
                })
        t += step_s
    for a in alerts:
        a.pop("max_cpm", None)
        if a["kind"] == "fast":
            a["message"] = f"{a['range_label']} 语速飙到 {a['cpm']} 字/分，像在赶火车背书"
        elif a["cpm"] < 30:
            a["message"] = f"{a['range_label']} 几乎没听到声音，疑似忘词冷场"
        else:
            a["message"] = f"{a['range_label']} 语速跌到 {a['cpm']} 字/分，疑似忘词或冷场"
    return alerts[:8]


def analyze_clinic(
    script_text: str,
    segments: list[dict[str, Any]] | None,
    duration_s: float,
    target_s: float = 300.0,
    full_transcript: str = "",
) -> dict[str, Any]:
    duration_s = max(1.0, float(duration_s or 1.0))
    target_s = max(30.0, float(target_s or 300.0))
    segs = build_segment_timeline(segments or [], duration_s)
    transcript = full_transcript.strip() if full_transcript.strip() else "".join(s["text"] for s in segs)

    paras = parse_script_paragraphs(script_text)
    script_units = sum(count_units(p) for p in paras)
    spoken_units = count_units(transcript)
    over_s = round(duration_s - target_s, 1)
    over_ratio = round(over_s / target_s, 4)
    pct = round(abs(over_ratio) * 100)
    if over_ratio > 0.10:
        verdict = f"超时 {pct}%（多讲了 {int(round(over_s))} 秒），正式上台大概率被老师中途叫停扣分！"
        time_level = "danger"
    elif over_ratio > 0.05:
        verdict = f"轻微超时 {pct}%，一紧张再多两个停顿就会超线。"
        time_level = "warn"
    elif duration_s < target_s * 0.82:
        verdict = f"提前 {pct} 结束，讲稿厚度不够或语速太赶，台下还没听明白就结束了。"
        time_level = "warn"
    else:
        verdict = f"时长踩点漂亮！实测与目标只差 {fmt_mmss(abs(over_s)) if abs(over_s) >= 1 else '0 秒'}，完全在 ±10% 安全区内。"
        time_level = "good"

    cpm = round(spoken_units / max(1.0, duration_s / 60.0), 1) if transcript.strip() else 0.0
    fillers = find_fillers(transcript, duration_s)
    alerts = speech_rate_buckets(segs, duration_s)

    # 评分：时间贴合 40 + 语速节奏 30 + 口水词 30
    time_part = max(0.0, 40.0 - abs(over_ratio) * 200.0)
    if 185 <= cpm <= 255:
        rate_part = 30.0
    else:
        dev = abs(cpm - 220)
        rate_part = max(0.0, 30.0 - dev * 0.22)
    extra_fill = max(0.0, fillers["per_min"] - 2.0)
    filler_part = max(0.0, 30.0 - extra_fill * 3.0)
    score = int(round(max(10.0, min(100.0, time_part + rate_part + filler_part))))

    tips: list[str] = []
    if abs(over_ratio) > 0.05:
        tips.append(f"建议一键压稿：把讲稿压到 {fmt_mmss(max(40, target_s - 20))}（预留 20 秒上台缓冲）再上台")
    if fillers["items"] and fillers["per_min"] > 3:
        top = fillers["items"][0]
        tips.append(f"戒掉头号口头禅「{top['word']}」（本场 {top['count']} 次）：句与句之间宁愿停顿半秒也别拿它填缝")
    if any(a["kind"] == "fast" for a in alerts):
        tips.append("标记的红色语速区间是赶稿重灾区，讲到那里刻意降速并在句号后停 1 秒")
    if not tips:
        tips.append("保持现在的节奏，上台前只看 5 个极简关键词过一遍结构即可")

    grade = "S" if score >= 90 else ("A" if score >= 80 else ("B" if score >= 68 else "C"))

    # 段落计划与实际节奏对比（用于报告明细与前端实时状态条共用思路）
    para_stats: list[dict[str, Any]] = []
    if paras:
        is_outline = script_units < target_s * 2.2  # 讲稿字数明显撑不起时长说明是 PPT 提纲，页均分配
        total_p = len(paras)
        acc_plan = 0.0
        full_spoken = normalize_text(transcript)
        for idx, p in enumerate(paras):
            u = count_units(p) or 1
            weight = (1.0 / total_p) if is_outline else (u / max(1, script_units))
            plan_s = weight * target_s
            plan_start = acc_plan
            acc_plan += plan_s
            # 估算该段讲到的大致时刻：用该段特征 bigram 在累计转写中最早匹配位置比例
            p_norm = normalize_text(p)
            est_end = None
            if full_spoken and len(p_norm) >= 4:
                probe = p_norm[-min(len(p_norm), 10):]
                pos = full_spoken.find(probe[-4:]) if len(probe) >= 4 else -1
                if pos >= 0 and segs:
                    # 按字符比例找到该段对应转写位置的时间
                    char_ratio = pos / max(1, len(full_spoken))
                    est_end = round(char_ratio * duration_s, 1)
            para_stats.append({
                "index": idx + 1,
                "preview": p[:32],
                "planned_s": round(plan_s, 1),
                "planned_start_s": round(plan_start, 1),
                "planned_end_s": round(acc_plan, 1),
                "est_actual_end_s": est_end,
            })

    return {
        "score": score,
        "grade": grade,
        "duration_s": round(duration_s, 1),
        "duration_label": fmt_mmss(duration_s),
        "target_s": round(target_s, 1),
        "target_label": fmt_mmss(target_s),
        "over_s": over_s,
        "over_ratio": over_ratio,
        "over_pct": round(over_ratio * 100, 1),
        "time_level": time_level,
        "time_verdict": verdict,
        "spoken_units": spoken_units,
        "script_units": script_units,
        "cpm": cpm,
        "fillers": fillers,
        "rate_alerts": alerts,
        "paragraphs": para_stats,
        "tips": tips[:3],
        "transcript_preview": transcript[:600],
        "has_transcript": bool(transcript.strip()),
    }


# ------------------------------------------------------------------ AI 压稿与极简提词卡
DEFAULT_STRUCTURE_KWS = ["痛点引入", "现状短板", "核心方案", "实测效果", "总结展望"]


def _clean_kw_candidate(text: str, fallback_idx: int = 0) -> str:
    s = str(text or "").strip()
    # 优先利用【第X页 标题】自带的小标题词
    m = re.match(r"^【[^】\s]*(?:页)?[ \t]*([^】]+)】", s)
    if m and m.group(1).strip():
        s = m.group(1).strip()
    else:
        s = re.sub(r"^【[^】]*】\s*", "", s)
    # 去称呼与开场虚词
    s = re.sub(r"^(?:各位老师|各位同学|大家好|尊敬的|亲爱的|各位)[^，,。！!]{0,8}[，,！!]?", "", s)
    s = re.sub(r"^(?:那|先|所以|因此|因此|接下来|下面|最后|总之|针对|通过|今天|我们|我|要把|要做)", "", s)
    s = re.split(r"[，,。！!？?；;：:]", s)[0]
    # 在助词/介词边界截断，避免“假把式”切成“假把”
    parts = [x for x in re.split(r"[的以把给让使在和与及就都很更还也]", s) if x]
    cand = ""
    for pt in parts:
        if 4 <= len(pt) <= 7:
            cand = pt
            break
    if not cand:
        fit = [pt for pt in parts if 3 <= len(pt) <= 8 and not pt.startswith(("是", "有", "会", "能"))]
        cand = fit[0] if fit else (parts[0] if parts else "")
    cand = re.sub(r"^(?:了|是|有|的)", "", cand).strip(" ，,、")
    # 过滤纯称呼或过虚词
    if len(cand) < 3 or cand in ("老师", "同学", "大家", "这个", "一个", "我们"):
        cand = DEFAULT_STRUCTURE_KWS[min(fallback_idx, len(DEFAULT_STRUCTURE_KWS) - 1)]
    return cand[:7]


def _rule_keywords(paras: list[str], limit: int = 5) -> list[str]:
    out: list[str] = []
    for idx, p in enumerate(paras):
        kw = _clean_kw_candidate(p, idx)
        # 若与已有关键词高度重复（共享前缀）则换默认结构词
        if kw in out or any(kw[:3] == o[:3] for o in out):
            for alt in DEFAULT_STRUCTURE_KWS:
                if alt not in out and not any(alt[:2] == o[:2] for o in out):
                    kw = alt
                    break
        if kw not in out:
            out.append(kw)
        if len(out) >= limit:
            break
    for i, d in enumerate(DEFAULT_STRUCTURE_KWS):
        if len(out) >= limit:
            break
        if d not in out:
            out.append(d)
    return out[:limit]


def _rule_compress(script_text: str, target_seconds: float) -> dict[str, Any]:
    paras = parse_script_paragraphs(script_text)
    target_chars = int(target_seconds * 4.0)  # 按 240 字/分从容语速估算
    if not paras:
        return {"compressed_script": "", "keywords": [], "cut_summary": "讲稿为空", "estimated_seconds": 0}
    full_chars = sum(count_units(p) for p in paras)
    ratio = min(1.0, target_chars / max(1, full_chars))
    kept: list[str] = []
    for p in paras:
        p_clean = re.sub(r"^【[^】]*】\s*", "", p)
        sents = [s.strip() for s in re.split(r"(?<=[。！？!?])", p_clean) if s.strip()]
        if not sents:
            continue
        # 按本段字数预算顺序装满句子（首句必保留，其余依次累加到接近预算），避免压过头只剩一句话
        budget = max(40, int(count_units(p_clean) * ratio))
        chosen = sents[0]
        for s in sents[1:]:
            cur_u = count_units(chosen)
            if cur_u >= budget:
                break
            # 优先拿带数据/结论的句子，但普通关键句也能进
            if cur_u + count_units(s) <= budget * 1.15:
                chosen += s
        kept.append(chosen)
    # 若整体仍明显偏短（比如首句短但其他长句被预算挡住），放宽上限再补一轮关键句直到接近 target_chars
    cur_total = sum(count_units(k) for k in kept)
    if cur_total < target_chars * 0.85:
        idx = 0
        while cur_total < target_chars * 0.92 and idx < len(paras):
            p_clean = re.sub(r"^【[^】]*】\s*", "", paras[idx])
            sents = [s.strip() for s in re.split(r"(?<=[。！？!?])", p_clean) if s.strip()]
            for s in sents[1:]:
                if s not in kept[idx] and cur_total + count_units(s) <= target_chars * 1.06:
                    kept[idx] += s
                    cur_total += count_units(s)
            idx += 1
    text = "\n".join(kept)
    units = count_units(text)
    return {
        "compressed_script": text,
        "keywords": _rule_keywords(paras, 5),
        "cut_summary": f"规则压缩：保留各段核心论点与关键数据句，删去重复铺垫（{full_chars} → {units} 字）。",
        "estimated_seconds": round(units / 4.0),
    }


async def compress_script(
    llm: Any,
    script_text: str,
    target_s: float = 300.0,
    actual_s: float = 0.0,
    use_llm: bool = True,
) -> dict[str, Any]:
    target_s = max(45.0, float(target_s or 300.0))
    # 预留 20 秒上台缓冲：5 分钟目标默认压到 4 分 40 秒（280 秒）
    buffer_target_s = max(40.0, target_s - 20.0)
    target_chars = int(buffer_target_s * 4.0)
    paras = parse_script_paragraphs(script_text)
    fallback = _rule_compress(script_text, buffer_target_s)
    provider = "rule"
    result = dict(fallback)
    result["target_seconds"] = int(round(buffer_target_s))
    result["target_label"] = fmt_mmss(buffer_target_s)
    result["fallback"] = True

    if use_llm and llm is not None and script_text.strip():
        try:
            sys_p = (
                "你是课堂汇报与毕业答辩的金牌演讲教练，负责把超时讲稿压到老师规定的时长内，同时保证内容不掉价、篇幅足够。\n"
                "铁律：\n"
                f"1. 【最重要的字数红线】精修后讲稿正文的汉字数量必须达到 {int(target_chars * 0.85)} 字以上、不超过 {int(target_chars * 1.08)} 字！"
                f"这是一个篇幅接近原稿的「精简润色版」，绝不是 200~400 字的内容摘要！按正常汇报语速 240 字/分，这个字数讲下来刚好 {int(buffer_target_s)} 秒。"
                "如果你只写三四百字，学生上台一分半就讲完了，会导致严重不达标，所以宁可多保留几句有细节的论述也绝不能过度删减！\n"
                "2. 必须保留核心论点、关键数据、最有说服力的例子和最终结论；优先精简绕弯解释、重复啰嗦的同义句和书面八股词，让句子更紧凑有节奏感；\n"
                "3. 语言口语化、自然流畅，保留【第X页】分页标记，方便学生对着 PPT 逐页讲；\n"
                "4. keywords 必须恰好 5 个极简提词关键词（每个 3~6 字，例如“汇报痛点”“核心方案”“实测数据”“应用成效”“未来展望”），串起整场的逻辑骨架；\n"
                "5. cut_summary 用 1~2 句大白话告诉用户你主要精简了什么；estimated_seconds 按 240 字/分估算精修稿讲完秒数；只输出合法 JSON。"
            )
            usr_p = (
                f"老师规定汇报时长：{fmt_mmss(target_s)}（{int(target_s)} 秒）。为了留出 20 秒上台缓冲，讲稿要压缩到刚好讲 {fmt_mmss(buffer_target_s)}（约 {target_chars} 个汉字）。\n"
                f"上次试讲实测用时：{int(actual_s)} 秒（超时了！）；原稿共约 {sum(count_units(p) for p in paras)} 字。\n"
                f"请记住：成品必须在 {int(target_chars * 0.85)}~{int(target_chars * 1.08)} 汉字之间，不要写成超短摘要！现在输出精修讲稿：\n{script_text[:9000]}"
            )
            raw, _m, _p = await complete_with_schema(
                llm, sys_p, usr_p, schema=CLINIC_COMPRESS_SCHEMA,
                timeout_s=55.0, temperature=0.3, max_tokens=3200,
            )
            from .recite_scoring import _extract_json_obj
            obj = _extract_json_obj(raw)
            cs = str((obj or {}).get("compressed_script") or "").strip() if isinstance(obj, dict) else ""
            cs_units = count_units(cs)

            # 二次篇幅配平：小模型若压过头写成短摘要，让它在保持语言风格下把论述与例子展开回目标篇幅
            if cs and cs_units < target_chars * 0.78:
                try:
                    fix_sys = (
                        "你是演讲稿润色编辑。学生反映你上一版压缩稿写得太短了，上台根本撑不满规定时间。"
                        f"请在你刚才的语言风格和结构基础上，把讲稿中的论点理由、例子细节与数据说明适度展开写充分，"
                        f"使正文字数达到约 {target_chars} 个汉字（严格不少于 {int(target_chars * 0.85)} 字、不超过 {int(target_chars * 1.08)} 字），"
                        "保留【第X页】分页标记。只输出与原格式相同的合法 JSON，keywords 保持 5 个。"
                    )
                    fix_usr = f"上一版只有约 {cs_units} 字，太短了。目标约 {target_chars} 字。请扩写充实到规定字数（不是加客套话，而是补回有信息量的论述）：\n" + cs
                    raw2, _m2, _p2 = await complete_with_schema(
                        llm, fix_sys, fix_usr, schema=CLINIC_COMPRESS_SCHEMA,
                        timeout_s=55.0, temperature=0.3, max_tokens=3200,
                    )
                    obj2 = _extract_json_obj(raw2)
                    cs2 = str((obj2 or {}).get("compressed_script") or "").strip() if isinstance(obj2, dict) else ""
                    u2 = count_units(cs2)
                    if cs2 and u2 > cs_units and u2 <= max(300, target_chars * 1.3):
                        obj = obj2
                        cs = cs2
                        cs_units = u2
                except Exception:
                    pass

            if isinstance(obj, dict):
                # 接受区间：不短于 60% 目标（防止严重缩水）且不超过 150% 目标；偏离目标太远的用规则精准版或融合修正
                min_ok = max(180, target_chars * 0.6)
                max_ok = max(300, target_chars * 1.5)
                if cs and cs_units >= min_ok and cs_units <= max_ok:
                    # 黄金篇幅区间（目标 82%~115%）内优先采用 Qwen 更自然的润色表达；偏离过大才退回规则精准裁剪版兜底篇幅
                    fb_u = count_units(fallback["compressed_script"])
                    in_golden_band = target_chars * 0.82 <= cs_units <= target_chars * 1.15
                    use_llm_script = in_golden_band or abs(cs_units - target_chars) <= abs(fb_u - target_chars)
                    chosen_cs = cs if use_llm_script else fallback["compressed_script"]
                    chosen_u = cs_units if use_llm_script else fb_u
                    kws = [str(k).strip()[:10] for k in (obj.get("keywords") or []) if str(k).strip()]
                    kws = [k for k in kws if len(k) >= 2 and k not in ("老师", "大家")]
                    for rk in fallback["keywords"]:
                        if len(kws) >= 5:
                            break
                        if rk not in kws:
                            kws.append(rk)
                    cut_txt = str(obj.get("cut_summary") or "已保留核心论点与数据，精简冗余铺垫").strip()[:120]
                    if not use_llm_script:
                        cut_txt = f"大模型初稿篇幅偏离目标，已用规则按 {fmt_mmss(buffer_target_s)} 精准配平至约 {chosen_u} 字。"
                    result = {
                        "compressed_script": chosen_cs,
                        "keywords": kws[:5],
                        "cut_summary": cut_txt,
                        "estimated_seconds": int(round(chosen_u / 4.0)),
                        "target_seconds": int(round(buffer_target_s)),
                        "target_label": fmt_mmss(buffer_target_s),
                        "fallback": not use_llm_script,
                    }
                    provider = "qwen" if use_llm_script else "rule"
        except Exception:
            provider = "rule"
            result["fallback"] = True
    result["provider"] = provider
    result["compressed_units"] = count_units(result.get("compressed_script", ""))
    return result


# ------------------------------------------------------------------ 60 秒口才挑战体检
TOPICS_POOL = [
    "你怎么看大学生用 AI 写作业？",
    "如果明天有一场完全没准备的比赛，你会怎么安排今天剩下的 24 小时？",
    "用一分钟说服面试官录用你，最大的理由是什么？",
    "你觉得大学里最值得花时间练的一项非专业技能是什么？",
    "线上办公和去教室/办公室线下学习，你更支持哪一种？",
    "如果让你给大一刚入学的自己提一个最真诚的建议，你会说什么？",
]

LOGIC_SCORE_DEFAULT = 0


def evaluate_challenge(
    topic: str,
    transcript: str,
    duration_s: float,
    max_pause_s: float = 0.0,
    pause_count: int = 0,
    ref_text: str = "",
) -> dict[str, Any]:
    duration_s = max(1.0, float(duration_s or 1.0))
    max_pause_s = max(0.0, min(float(max_pause_s or 0.0), duration_s))
    pause_count = max(0, int(pause_count or 0))
    units = count_units(transcript)
    cpm = round(units / max(0.05, duration_s / 60.0))
    fillers = find_fillers(transcript, duration_s)

    logic_types: set[str] = set()
    logic_cats: list[str] = []
    low_t = transcript or ""
    for cat, words in LOGIC_GROUPS.items():
        hit_here = False
        for w in words:
            if w == "拿……来说":
                if re.search(r"拿.{1,8}来说", low_t):
                    logic_types.add("拿…来说")
                    hit_here = True
            elif w in low_t:
                logic_types.add(w)
                hit_here = True
        if hit_here:
            logic_cats.append(cat)
    logic_count = len(logic_types)

    # 脱稿/完整度（仅跟稿模式有 ref_text 时计算）
    ref_coverage = None
    if ref_text and ref_text.strip():
        ref_chars = {ch for ch in normalize_text(ref_text) if ch.strip()}
        t_chars = {ch for ch in normalize_text(transcript) if ch.strip()}
        ref_coverage = round(len(ref_chars & t_chars) / max(1, len(ref_chars)), 3)

    # 计分：100 扣分制，上限 98（留“还能更高”的挑战空间）
    if duration_s < 10 or units < 18:
        score = min(52, max(12, int(units * 0.9)))
    else:
        dev = abs(cpm - 220)
        ded_rate = min(24.0, dev * 0.13)
        ded_fill = min(28.0, max(0.0, fillers["per_min"] - 2.0) * 4.0)
        ded_pause = min(24.0, max(0.0, max_pause_s - 2.5) * 3.8)
        bonus_logic = 6 if len(logic_cats) >= 3 else (3 if len(logic_cats) == 2 else 0)
        score = 100.0 - ded_rate - ded_fill - ded_pause + bonus_logic
        if duration_s < 25:
            score = min(score, 72)
        score = max(15.0, min(98.0, score))
        score = round(score)
    score = int(score)

    top_filler = fillers["items"][0]["word"] if fillers["items"] else "然后"
    if duration_s < 12 or units < 25:
        tag = "惜字如金型选手"
        roast = "嘴比评委的反应还快，还没听清题目你就说完了。"
    elif max_pause_s >= 6.0:
        tag = "沉默震耳欲聋型选手"
        roast = f"最长一次卡壳沉默了 {max_pause_s:.1f} 秒，台下空气都凝固了。"
    elif fillers["per_min"] >= 8.5:
        tag = f"被「{top_filler}」绑架的选手"
        roast = f"{int(duration_s)} 秒里说了 {fillers['total']} 次口头禅，「{top_filler}」含量严重超标。"
    elif cpm >= 270:
        tag = "语速起飞型选手"
        roast = f"每分钟飙到 {cpm} 字，听众大脑根本跟不上你的嘴。"
    elif cpm <= 135 and duration_s >= 28:
        tag = "慢热树懒型选手"
        roast = f"每分钟才 {cpm} 字，冷场比内容更抢镜。"
    elif len(logic_cats) >= 3 and score >= 78:
        tag = "天生答辩型选手"
        roast = f"逻辑连接词用了 {len(logic_cats)} 大类，开口就是「首先/因为/总之」的导师范儿。"
    elif score >= 85:
        tag = "定海神针型选手"
        roast = "节奏稳、废话少，台下不自觉就想听你继续讲。"
    elif score >= 70:
        tag = "潜力股型选手"
        roast = "底子在平均水平之上，把零散的口头禅剪掉就能上台。"
    else:
        tag = "还在热身型选手"
        roast = "脑子里有东西但嘴还没跟上，多脱稿说两轮就顺了。"

    logic_label = "逻辑层次丰富" if len(logic_cats) >= 3 else ("有基础逻辑串联" if len(logic_cats) >= 1 else "缺少逻辑连接词，像流水账")
    cover_pct = round(ref_coverage * 100) if ref_coverage is not None else None

    share_text = (
        f"我在 X EarWhisper 口才挑战拿到 {score} 分（{tag}）！"
        f"语速 {cpm} 字/分、口头禅 {fillers['total']} 次、最长卡壳 {max_pause_s:.1f} 秒。"
        f"敢不敢测测你开口卡不卡壳？"
    )

    advice: list[str] = []
    if fillers["total"] >= 3:
        advice.append(f"把「{top_filler}」换成半秒沉默，听起来会立刻自信一倍")
    if max_pause_s >= 4:
        advice.append("卡住时别干站着，用「换句话说」把上一句意思换个说法接下去")
    if cpm > 260:
        advice.append("语速超 260 字/分像背书，重点句前刻意停 1 秒让评委记住")
    elif cpm < 150 and duration_s >= 20:
        advice.append("节奏偏慢，用「观点+1个例子+1句总结」塞满一分钟就不会拖")
    if not advice:
        advice.append("保持这个状态，下次可以试试不看提示词完整讲满 60 秒")

    return {
        "score": score,
        "tag": tag,
        "roast": roast,
        "topic": topic,
        "duration_s": round(duration_s, 1),
        "units": units,
        "cpm": cpm,
        "max_pause_s": round(max_pause_s, 1),
        "pause_count": pause_count,
        "fillers": fillers,
        "filler_count": fillers["total"],
        "logic_types": sorted(logic_types),
        "logic_categories": logic_cats,
        "logic_label": logic_label,
        "ref_coverage": ref_coverage,
        "ref_coverage_pct": cover_pct,
        "advice": advice[:3],
        "share_text": share_text,
        "transcript": transcript[:1600],
    }

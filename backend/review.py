# -*- coding: utf-8 -*-
"""Round 7 答辩复盘纯函数引擎：证据验证、结构化问答配对、意见/任务提取。

设计边界（强制）：
- 只有“人工确认或声纹确认角色”的教师发言才能进入正式老师问题/老师意见；未确认角色保持匿名并进入待确认清单；
- 不能因为出现问号就认定是老师提问；老师意见区分明确要求与原话证据；AI 推导建议永不作为老师原话；
- 每条事实性复盘项必须绑定真实 segment_id 与音频范围；引用验证器拒绝不存在的分段与越界时间；
- 默认确定性规则 + 本地术语/文本证据；不调用 LLM、不联网、不生成原始录音之外的事实。
"""
from __future__ import annotations

import re
from typing import Any

ROLE_CONFIRMED_SOURCES = {"manual", "verified", "voiceprint"}
QUESTION_RE = re.compile(
    r"(为什么|为何|怎么|怎样|如何|是否|能否|能不能|可以吗|什么|哪个|哪些|哪里|哪儿|"
    r"多少|几组|几次|几项|吗|呢|请问|是不是|对不对|有没有|谈谈|介绍一下)")
# Round 7.1：只认真正的追问线索。“第二个问题/第二，”是编号新问题，不能误判为追问。
FOLLOWUP_RE = re.compile(
    r"^(?:那|那么|再问|追问|接着|刚才|继续问|另外再问|另外问|如果|还有一点)|再进一步|追问|刚才")
NEW_QUESTION_MARKER_RE = re.compile(
    r"^(?:第[二三四五六七八九十]+个问题|第[二三四五六七八九十]+[，,、：:]|再问|下一个问题|"
    r"另外问|还有一个问题|最后一个问题)")
COMPOUND_CONTINUATION_RE = re.compile(r"^(?:和|与|跟|以及|同时|还有|并且|而且)")
# 枚举形式（支持句内“第一，……，第二，……”以及“首先/其次/另外/还有一点”）
ENUM_MARKER_RE = re.compile(r"(?:第[一二三四五六七八九十]+|首先|其次|再次|最后|另外|此外|还有一点|还有|接下来)")
ENUM_PREFIX_RE = re.compile(
    r"^(第[一二三四五六七八九十]+|首先|其次|再次|最后|另外|此外|还有一点|还有|接下来)(?:[，,、：:]\s*)?")
STRONG_DIRECTIVE_RE = re.compile(
    r"(建议|要求|应该|应当|必须|最好|希望|务必|请(?:你)?(?:补充|完善|修改|说明|提供|核对|确认|增加|去掉|给出|列出|写|改|删除|保留|注意|把|将)|"
    r"需要(?:你)?(?:补充|完善|修改|增加|说明|提供|开展|做|给出|列出|改|删|核对|统一|规范)|"
    r"补充|完善|改进|加强|调整|核对|规范|统一|明确|给出|提供|说明|解释|列出|列举|增加|加上|增设|添加|"
    r"删掉|删除|去掉|去除|保留|细化|量化|确保|突出|强调|标注|注明|重新(?:写|做|跑|统计|分析)|"
    r"(?:把|将).+?(?:改成|改为|换成|替换成|变成|删掉|删除|去掉|补充|加上|写|改|调整|放到|移到|统一|规范|列出来|说清楚)|"
    r"(?:修改)(?:一下|下|为|成|第|这|那|摘要|论文|稿|PPT|图表|实验|数据|文本|内容|结果|部分|格式)|"
    r"(?:请|需要|要|建议|应该|必须|务必|再)\s*修改|"
    r"下一步|回去|后面要)")
NEGATIVE_OPINION_RE = re.compile(
    r"(不建议|不要|不应该|不应|不必|不用|不需要|不得|不能|别再|不要继续|不应继续)")
# 否定要求必须是“否定 + 动作/对象”，避免把普通否定评价误当修改要求
NEGATIVE_DIRECTIVE_RE = re.compile(
    r"(?:不建议|不要|不能|不得|别|不应|不必|不用|不需要|别再)\s*"
    r"(?:再|把|将|在|用|写|说|提|只|直接|随便|继续|删|改|加|放|作为|表述|出现|保留|说成|当成|写成|突出|强调|夸大|忽略|省略|漏掉|跳过)")
PREVIEW_RE = re.compile(
    r"(?:修改意见|意见|要求|建议)[，,]?\s*(?:如下|有|是|我(?:明确)?提|大概有)|"
    r"(?:我)?(?:明确)?\s*提(?:两|三|四|五|几|以下|如下)(?:点|条|个)|"
    r"^(?:有|共)(?:两|三|四|五|几)(?:点|条|个)(?:修改)?(?:意见|要求|建议)[。.!！]?$")
CLOSING_RE = re.compile(
    r"(今天就(?:到这里|到这儿)|今天(?:就)?先这样|先这样|就这样吧|到此为止|"
    r"(?:修改|改|调整|完善|整理)(?:之?后|完了|好了)?再(?:发|给|说|聊|看|联系)|"
    r"改完(?:了)?再(?:发|给|说)|按(?:这个|这三年|这版)|先按这个|辛苦|谢谢)")
META_ECHO_RE = re.compile(r"(?:你刚才|你刚刚|你前面)(?:说|讲|复述)|你复述的")
CROSS_SEGMENT_CONT_RE = re.compile(
    r"^(?:并且|并(?:给出|说明|补充|增加|修改|调整|写出|列出|明确)|以及|而且|还要)")
AMBIGUOUS_RE = re.compile(r"(要不要|是否需要|可以考虑|看情况|视情况|也许|可能(?:需要|要)|酌情|是不是(?:可以|应该))")
SENTENCE_RE = re.compile(r"[^。！？!?；;]+[。！？!?；;]?")
PROTECTED_WORDS = ("没有", "不", "未", "无", "不能", "不要", "不得", "只", "仅", "至少", "至多",
                   "明显", "必要", "更大", "更高", "具体", "全部", "所有")
AI_DISCLAIMER = "AI 推导建议（非老师原话）"
REVIEW_ENGINE_VERSION = "r7.1_deterministic_v2"
REVIEW_ALGORITHM = "deterministic_rules_v2_r7_1"


def _split_sentences(text: str) -> list[tuple[int, int, str]]:
    out = []
    for m in SENTENCE_RE.finditer(text or ""):
        raw = m.group(0)
        if not raw.strip():
            continue
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        s, e = m.start() + lead, m.end() - trail
        if e > s:
            out.append((s, e, text[s:e]))
    return out


def _enum_marker_starts(sent: str) -> list[int]:
    """句内枚举起点（仅识别位于句首或逗号/分号后的枚举词）。"""
    starts: list[int] = []
    for m in ENUM_MARKER_RE.finditer(sent):
        if m.start() == 0 or (m.start() > 0 and (sent[m.start() - 1] in "，,；;" or sent[m.start() - 1].isspace())):
            starts.append(m.start())
    return sorted(set(starts))


def _trim_span(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s] in " \t\r\n，,；;":
        s += 1
    while e > s and text[e - 1] in " \t\r\n，,；;":
        e -= 1
    return s, e


def _split_units(text: str) -> list[tuple[int, int, str]]:
    """句子切分 + 句内编号枚举拆解，返回精确 char 区间与原文片段。"""
    units: list[tuple[int, int, str]] = []
    for s_start, s_end, sent in _split_sentences(text):
        marks = _enum_marker_starts(sent)
        if len(marks) >= 2:
            cuts = [0] + marks[1:] + [len(sent)]
            for a, b in zip(cuts[:-1], cuts[1:]):
                us, ue = _trim_span(sent, a, b)
                if ue > us:
                    units.append((s_start + us, s_start + ue, text[s_start + us:s_start + ue]))
        else:
            us, ue = _trim_span(sent, 0, len(sent))
            if ue > us:
                units.append((s_start + us, s_start + ue, text[s_start + us:s_start + ue]))
    return units


def _strip_marker_prefix(unit: str) -> tuple[str, str]:
    m = ENUM_PREFIX_RE.match(unit)
    if not m:
        return "无序号", unit
    return m.group(1), unit[m.end():].strip()


def _is_question(sentence: str) -> bool:
    return ("?" in sentence or "？" in sentence or bool(QUESTION_RE.search(sentence)))


def _is_preview_or_closing(body: str) -> bool:
    if re.search(r"提(?:两|三|四|五|几)点[。.!！]?$", body):
        return True
    if PREVIEW_RE.search(body) and not STRONG_DIRECTIVE_RE.search(body):
        return True
    if CLOSING_RE.search(body) and not STRONG_DIRECTIVE_RE.search(body):
        return True
    if re.fullmatch(r"(?:好|好的|行|可以)?[，,]?\s*修改后再发.*", body):
        return True
    return False


def _starts_directive(sentence: str) -> bool:
    _, body = _strip_marker_prefix(sentence)
    return bool(re.match(
        r"^(?:建议|请|要求|应该|应当|必须|最好|希望|需要|务必|不要|不能|不得|别|把|将|补充|增加|加上|完善|改进|加强|调整|"
        r"核对|规范|统一|明确|给出|提供|说明|列出|删除|删掉|去掉|保留|修改)", body))


def _is_meta_echo(body: str) -> bool:
    m = META_ECHO_RE.search(body)
    if not m:
        return False
    rest = body[m.end():]
    # 只有后半句出现明确针对学生的指令时才当作要求；复述学生作业本身不是老师要求
    return not bool(re.search(r"(还需要|需要你|请你|建议你|应该|必须|务必|把.+?(?:改|补|删|加))", rest))


def _is_opinion(sentence: str) -> bool:
    if not sentence:
        return False
    _, body = _strip_marker_prefix(sentence)
    if _is_preview_or_closing(body) or _is_meta_echo(body):
        return False
    has_directive = bool(STRONG_DIRECTIVE_RE.search(body)) or bool(NEGATIVE_DIRECTIVE_RE.search(body))
    if not has_directive:
        return False
    # 问句优先：带问号/疑问词且不是明确指令开头的，不认作修改要求；
    # 但含“是否需要/可以考虑/看情况”等歧义措辞且有具体动作的，保留为待确认要求。
    if (_is_question(sentence) and not _starts_directive(sentence)
            and not (_is_ambiguous_requirement(sentence) and has_directive)):
        return False
    return True


def _is_followup_question(sentence: str) -> bool:
    _, body = _strip_marker_prefix(sentence)
    if NEW_QUESTION_MARKER_RE.match(sentence) or NEW_QUESTION_MARKER_RE.match(body):
        return False
    if re.match(r"^第[二三四五六七八九十]+[个项条]?", body) and not re.match(r"^第[二三四五六七八九十]+[，,、：:]", body):
        return False
    return bool(FOLLOWUP_RE.search(sentence))


def _is_ambiguous_requirement(sentence: str) -> bool:
    return bool(AMBIGUOUS_RE.search(sentence)) and not bool(re.search(r"(必须|务必|一定要|请)", sentence))


def _can_merge_compound_question(sentence: str) -> bool:
    _, body = _strip_marker_prefix(sentence)
    if NEW_QUESTION_MARKER_RE.match(sentence) or NEW_QUESTION_MARKER_RE.match(body):
        return False
    if re.match(r"^(?:那|那么|再问|追问|接着|继续问|下一个)", body):
        return False
    if COMPOUND_CONTINUATION_RE.match(body):
        return True
    # 同一教师发言段内，后句没有“第N个问题/再问/那…”等新问题标记时，视为同一轮复合提问
    return True


def _role_info(seg: dict) -> dict:
    role = str(seg.get("role") or "unknown")
    source = str(seg.get("role_source") or "none")
    confirmed = source in ROLE_CONFIRMED_SOURCES and role in ("student", "teacher", "other")
    display = str(seg.get("speaker_label") or "").strip()
    if confirmed and role == "teacher":
        label = "老师" if (not display or display.startswith("说话人") or display.startswith("未识别")) else f"老师（{display}）"
    elif confirmed and role == "student":
        label = "学生" if (not display or display.startswith("说话人") or display.startswith("未识别")) else f"学生（{display}）"
    elif confirmed and role == "other":
        label = "其他与会者" if (not display or display.startswith("说话人")) else f"其他与会者（{display}）"
    else:
        # 未确认角色一律匿名，绝不使用“老师”字样
        label = display or "未确认说话人"
        if label == "未识别说话人":
            label = "未确认说话人"
    return {
        "formal_role": role if confirmed else "unknown",
        "role_confirmed": confirmed,
        "role_verification_status": "confirmed" if confirmed else "unconfirmed",
        "speaker_label": label,
        "raw_role": role,
        "raw_role_source": source,
    }


def _range_of(seg: dict) -> dict:
    return {
        "segment_id": seg.get("segment_id"),
        "start_ms": int(seg.get("start_ms") or 0),
        "end_ms": int(seg.get("end_ms") or 0),
        "wav_start_ms": int(seg.get("wav_start_ms") or 0),
        "wav_end_ms": int(seg.get("wav_end_ms") or 0),
    }


def _protected_terms(text: str) -> list[str]:
    text = text or ""
    terms = [w for w in PROTECTED_WORDS if w in text]
    # 数字、英文缩写与带单位数值也作为受保护事实词（仅记录，不参与改写）
    for m in re.finditer(r"\d+(?:\.\d+)?%?|[A-Za-z][A-Za-z0-9+./-]{1,}", text):
        tok = m.group(0)
        if tok not in terms:
            terms.append(tok)
    return terms


def _overlap(a: dict, b: dict) -> int:
    return max(0, min(int(a.get("end_ms") or 0), int(b.get("end_ms") or 0)) -
               max(int(a.get("start_ms") or 0), int(b.get("start_ms") or 0)))


def make_review_items(segments: list[dict]) -> dict:
    """根据一份转写版本生成结构化复盘项（纯函数，可离线测试）。

    返回 {"items": [...], "diagnostics": {...}}。item 中包含 local_id / local_question_id /
    parent_item_local_id，由持久化层映射为全局 ID。
    """
    segs = sorted(segments or [], key=lambda s: (int(s.get("seg_index") or 0), str(s.get("segment_id") or "")))
    seg_by_id = {str(s.get("segment_id")): s for s in segs}
    items: list[dict] = []
    q_seq = op_seq = a_seq = ai_seq = p_seq = 0
    pending_questions: list[str] = []
    latest_question_local: str | None = None
    latest_opinion_local: str | None = None
    previous_question_local: str | None = None
    open_answer_local: str | None = None
    open_answer_linked: list[str] = []
    last_processed_role = "none"
    question_items: list[dict] = []
    opinion_items: list[dict] = []
    answer_items: list[dict] = []

    def base_item(seg: dict, role_info: dict, item_type: str, **kw) -> dict:
        text = str(seg.get("text") or seg.get("confirmed_text") or seg.get("raw_text") or "")
        item = {
            "local_id": "", "local_question_id": None, "parent_item_local_id": None,
            "item_type": item_type,
            "original_text": str(seg.get("raw_text") or ""),
            "confirmed_text": text,
            "quote_text": text,
            "char_start": 0, "char_end": len(text),
            "speaker_cluster": seg.get("speaker_cluster"),
            "speaker_label": role_info["speaker_label"],
            "role": role_info["formal_role"],
            "role_source": role_info["raw_role_source"],
            "role_verification_status": role_info["role_verification_status"],
            "evidence_segment_ids": [seg.get("segment_id")],
            "answer_segment_ids": [],
            "source_audio_ranges": [_range_of(seg)],
            "extraction_method": "deterministic_rule",
            "extraction_basis": "",
            "confidence_or_rank": 0.5,
            "confidence_calibration_status": "uncalibrated_rank_only",
            "review_status": "pending_confirmation",
            "is_teacher_quote": False,
            "ai_generated": False,
            "risk_flags": [],
            "metadata": {},
            "order_index": len(items),
        }
        item.update(kw)
        return item

    for seg in segs:
        seg_id = str(seg.get("segment_id") or "")
        text = str(seg.get("text") or seg.get("confirmed_text") or seg.get("raw_text") or "")
        raw_text = str(seg.get("raw_text") or "")
        role_info = _role_info(seg)
        flags = list(seg.get("quality_flags") or [])
        role = role_info["formal_role"]
        confirmed = role_info["role_confirmed"]

        if not confirmed:
            open_answer_local = None
            open_answer_linked = []
            if text.strip():
                p_seq += 1
                item = base_item(
                    seg, role_info, "pending_confirmation",
                    local_id=f"p{p_seq}", quote_text=text,
                    extraction_method="deterministic_role_gate",
                    extraction_basis="speaker_role_unconfirmed_or_missing",
                    confidence_or_rank=0.0,
                    risk_flags=["role_unconfirmed_not_labeled_teacher"] + (["question_mark_not_teacher_evidence"] if ("?" in text or "？" in text) else []),
                    metadata={"subtype": "unconfirmed_role", "raw_role": role_info["raw_role"],
                              "raw_role_source": role_info["raw_role_source"],
                              "question_mark_present": bool("?" in text or "？" in text),
                              "note": "说话人角色未匹配到主讲人声纹（保持匿名），不判定为老师提问"},
                )
                items.append(item)
            last_processed_role = "unconfirmed"
            continue

        if role == "other":
            open_answer_local = None
            open_answer_linked = []
            if text.strip():
                p_seq += 1
                items.append(base_item(
                    seg, role_info, "other_statement", local_id=f"p{p_seq}",
                    extraction_method="deterministic_role_gate",
                    extraction_basis="confirmed_other_role_not_teacher_or_student",
                    confidence_or_rank=0.3,
                    metadata={"note": "已确认角色为其他与会者，不计入老师问题/意见"},
                ))
            last_processed_role = "other"
            continue

        if role == "teacher":
            prev_role = last_processed_role
            open_answer_local = None
            open_answer_linked = []
            new_questions: list[str] = []
            segment_opinions: list[str] = []
            last_q_this_seg: str | None = None
            for u_start, u_end, unit in _split_units(text):
                marker, body = _strip_marker_prefix(unit)
                op_like = _is_opinion(unit)
                q_like = _is_question(unit) and not (
                    op_like and (_starts_directive(unit) or _is_ambiguous_requirement(unit)))
                if q_like:
                    if last_q_this_seg and _can_merge_compound_question(unit):
                        prev_q = next(i for i in items if i["local_id"] == last_q_this_seg)
                        md = prev_q["metadata"]
                        subs = md.get("subquestions") or [{
                            "index": 1, "quote_text": prev_q["quote_text"],
                            "char_start": prev_q["char_start"], "char_end": prev_q["char_end"],
                        }]
                        subs.append({"index": len(subs) + 1, "quote_text": unit,
                                     "char_start": u_start, "char_end": u_end})
                        # 同一段内复合提问：原文从首个子问题起点到当前子问题终点连续引用
                        prev_q["quote_text"] = text[int(prev_q["char_start"]):u_end]
                        prev_q["char_end"] = u_end
                        md["subquestions"] = subs
                        md["is_compound"] = True
                        md["subquestion_count"] = len(subs)
                        prev_q["extraction_basis"] = "confirmed_teacher_role + compound_question_in_same_turn"
                        prev_q["confidence_or_rank"] = max(float(prev_q["confidence_or_rank"]), 0.86)
                        continue
                    q_seq += 1
                    local_id = f"q{q_seq}"
                    follow_up = bool(previous_question_local and _is_followup_question(unit))
                    q_item = base_item(
                        seg, role_info, "teacher_question",
                        local_id=local_id, local_question_id=local_id,
                        parent_item_local_id=previous_question_local if follow_up else None,
                        quote_text=unit, char_start=u_start, char_end=u_end,
                        confirmed_text=text, original_text=raw_text,
                        extraction_method="deterministic_rule_confirmed_role_question",
                        extraction_basis="confirmed_teacher_role + question_pattern" + (" + follow_up_cue" if follow_up else ""),
                        confidence_or_rank=0.88 if ("?" in unit or "？" in unit) else 0.78,
                        is_teacher_quote=True,
                        risk_flags=list(flags),
                        metadata={
                            "question_kind": "follow_up" if follow_up else "primary",
                            "is_follow_up": follow_up,
                            "is_compound": False,
                            "subquestions": [{"index": 1, "quote_text": unit,
                                              "char_start": u_start, "char_end": u_end}],
                            "subquestion_count": 1,
                            "enumeration_marker": marker,
                            "sentence_has_question_mark": bool("?" in unit or "？" in unit),
                            "protected_terms": _protected_terms(unit),
                            "answer_status": "pending", "unanswered": False,
                        },
                    )
                    items.append(q_item)
                    question_items.append(q_item)
                    new_questions.append(local_id)
                    last_q_this_seg = local_id
                    previous_question_local = local_id
                    latest_question_local = local_id
                elif op_like:
                    is_continuation = bool(
                        CROSS_SEGMENT_CONT_RE.match(body) and prev_role == "teacher"
                        and not segment_opinions and latest_opinion_local is not None)
                    if is_continuation:
                        op_item = next(i for i in items if i["local_id"] == latest_opinion_local)
                        if seg_id not in op_item["evidence_segment_ids"]:
                            op_item["evidence_segment_ids"].append(seg_id)
                            op_item["source_audio_ranges"].append(_range_of(seg))
                        md = op_item["metadata"]
                        sq = md.setdefault("segment_quotes", [{
                            "segment_id": op_item["evidence_segment_ids"][0],
                            "quote": op_item["quote_text"].split("\n")[0],
                        }])
                        sq.append({"segment_id": seg_id, "quote": unit,
                                   "char_start": u_start, "char_end": u_end})
                        op_item["quote_text"] = op_item["quote_text"] + "\n" + unit
                        op_item["char_start"], op_item["char_end"] = 0, len(op_item["quote_text"])
                        md["is_cross_segment_continuation"] = True
                        md["continuation_unit_count"] = len(sq)
                        md["protected_terms"] = list(dict.fromkeys(
                            (md.get("protected_terms") or []) + _protected_terms(unit)))
                        if "cross_segment_continuation" not in op_item["extraction_basis"]:
                            op_item["extraction_basis"] += " + cross_segment_continuation"
                        segment_opinions.append(op_item["local_id"])
                        latest_opinion_local = op_item["local_id"]
                        continue
                    op_seq += 1
                    local_id = f"op{op_seq}"
                    polarity = "negative" if NEGATIVE_OPINION_RE.search(unit) else "positive"
                    ambiguous = _is_ambiguous_requirement(unit)
                    extra_flags = []
                    if polarity == "negative":
                        extra_flags.append("negative_opinion")
                    if ambiguous:
                        extra_flags.append("ambiguous_requirement")
                    basis = f"confirmed_teacher_role + explicit_directive_pattern ({polarity})"
                    if marker != "无序号":
                        basis += f" + enumerated_requirement({marker})"
                    op_item = base_item(
                        seg, role_info, "teacher_opinion",
                        local_id=local_id, quote_text=unit, char_start=u_start, char_end=u_end,
                        confirmed_text=text, original_text=raw_text,
                        extraction_method="deterministic_rule_confirmed_role_opinion",
                        extraction_basis=basis,
                        confidence_or_rank=0.60 if ambiguous else 0.89,
                        review_status="pending_confirmation",
                        is_teacher_quote=True,
                        risk_flags=list(flags) + extra_flags,
                        metadata={"opinion_source": "teacher_explicit",
                                  "task_category": "teacher_explicit_requirement",
                                  "opinion_type": "explicit_requirement",
                                  "polarity": polarity,
                                  "has_negation": polarity == "negative",
                                  "enumeration": marker != "无序号",
                                  "enumeration_marker": marker,
                                  "requirement_index": op_seq,
                                  "ambiguous_requirement": ambiguous,
                                  "atomic_requirement": True,
                                  "is_cross_segment_continuation": False,
                                  "segment_quotes": [{"segment_id": seg_id, "quote": unit,
                                                      "char_start": u_start, "char_end": u_end}],
                                  "protected_terms": _protected_terms(unit)})
                    items.append(op_item)
                    opinion_items.append(op_item)
                    segment_opinions.append(local_id)
                    latest_opinion_local = local_id
            if new_questions:
                if pending_questions and last_processed_role == "teacher":
                    pending_questions.extend(new_questions)
                else:
                    pending_questions = list(new_questions)
            if segment_opinions:
                latest_opinion_local = segment_opinions[-1]
            last_processed_role = "teacher"
            continue

        # 已确认学生发言：先延续连续回答，再处理新问题的回答配对
        if not text.strip():
            continue
        if open_answer_local is not None and (pending_questions or open_answer_linked):
            # 同一问题的连续学生分段合并为一个回答
            ans = next(i for i in items if i["local_id"] == open_answer_local)
            ans["evidence_segment_ids"].append(seg_id)
            ans["source_audio_ranges"].append(_range_of(seg))
            ans["original_text"] = "\n".join(x for x in [ans["original_text"], raw_text] if x)
            ans["confirmed_text"] = "\n".join(x for x in [ans["confirmed_text"], text] if x)
            ans["quote_text"] = ans["confirmed_text"]
            ans["char_start"], ans["char_end"] = 0, len(ans["quote_text"])
            ans["metadata"].setdefault("segment_quotes", []).append({"segment_id": seg_id, "quote": text})
            for qid in open_answer_linked:
                q = next(i for i in items if i["local_id"] == qid)
                if seg_id not in q["answer_segment_ids"]:
                    q["answer_segment_ids"].append(seg_id)
            if flags:
                ans["risk_flags"] = list(dict.fromkeys(ans["risk_flags"] + flags))
            last_processed_role = "student"
            continue
        if pending_questions:
            a_seq += 1
            local_id = f"a{a_seq}"
            linked = list(dict.fromkeys(pending_questions))
            ans = base_item(
                seg, role_info, "student_answer",
                local_id=local_id, local_question_id=linked[0],
                parent_item_local_id=linked[0],
                quote_text=text, extraction_method="deterministic_rule_question_answer_pairing",
                extraction_basis="confirmed_student_role + following_confirmed_teacher_question",
                confidence_or_rank=0.82,
                risk_flags=list(flags),
                metadata={"linked_question_local_ids": linked, "shared_answer_across_questions": len(linked) > 1,
                          "segment_quotes": [{"segment_id": seg_id, "quote": text}]},
            )
            items.append(ans)
            answer_items.append(ans)
            open_answer_local = local_id
            open_answer_linked = linked
            for qid in linked:
                q = next(i for i in items if i["local_id"] == qid)
                q["answer_segment_ids"].append(seg_id)
            pending_questions = []  # 已开始作答：问题不再等待新回答，连续分段由 open_answer 合并
            last_processed_role = "student"
            continue

        if latest_opinion_local is not None and last_processed_role == "teacher":
            a_seq += 1
            local_id = f"a{a_seq}"
            ans = base_item(
                seg, role_info, "student_response",
                local_id=local_id, parent_item_local_id=latest_opinion_local,
                quote_text=text, extraction_method="deterministic_rule_opinion_response_pairing",
                extraction_basis="confirmed_student_role + following_confirmed_teacher_opinion",
                confidence_or_rank=0.78,
                risk_flags=list(flags),
                metadata={"response_to_opinion_local_id": latest_opinion_local},
            )
            items.append(ans)
            answer_items.append(ans)
            last_processed_role = "student"
            continue

        a_seq += 1
        ans = base_item(
            seg, role_info, "student_statement", local_id=f"a{a_seq}",
            quote_text=text, extraction_method="deterministic_rule_confirmed_role",
            extraction_basis="confirmed_student_role_without_pending_question",
            confidence_or_rank=0.5, risk_flags=list(flags),
        )
        items.append(ans)
        answer_items.append(ans)
        last_processed_role = "student"

    # 未回答问题与待确认事项
    unanswered_items = []
    for q in question_items:
        if q["answer_segment_ids"]:
            q["metadata"]["answer_status"] = "answered"
            q["metadata"]["unanswered"] = False
        else:
            q["metadata"]["answer_status"] = "unanswered"
            q["metadata"]["unanswered"] = True
            q["risk_flags"] = list(dict.fromkeys(q["risk_flags"] + ["unanswered_question"]))
            q["confidence_or_rank"] = round(float(q["confidence_or_rank"]) * 0.9, 3)
            p_seq += 1
            pend = {
                "local_id": f"p{p_seq}", "local_question_id": q["local_id"],
                "parent_item_local_id": q["local_id"], "item_type": "pending_confirmation",
                "original_text": q["original_text"], "confirmed_text": q["confirmed_text"],
                "quote_text": q["quote_text"], "char_start": q["char_start"], "char_end": q["char_end"],
                "speaker_cluster": q["speaker_cluster"], "speaker_label": q["speaker_label"],
                "role": q["role"], "role_source": q["role_source"],
                "role_verification_status": q["role_verification_status"],
                "evidence_segment_ids": list(q["evidence_segment_ids"]),
                "answer_segment_ids": [], "source_audio_ranges": list(q["source_audio_ranges"]),
                "extraction_method": "deterministic_missing_answer_check",
                "extraction_basis": "confirmed_teacher_question_with_no_following_confirmed_student_answer",
                "confidence_or_rank": 0.72,
                "confidence_calibration_status": "uncalibrated_rank_only",
                "review_status": "pending_confirmation", "is_teacher_quote": False,
                "ai_generated": False, "risk_flags": ["unanswered_question"],
                "metadata": {"subtype": "unanswered_question", "question_local_id": q["local_id"]},
                "order_index": len(items),
            }
            items.append(pend)
            unanswered_items.append(pend)

    # 语音重叠/混说风险检查（不改变原始分段，只降低配对可信度并转待确认）
    for item in items:
        if item["item_type"] not in ("teacher_question", "teacher_opinion", "student_answer", "student_response"):
            continue
        seg_ids = set(item["evidence_segment_ids"])
        for sid in list(seg_ids):
            seg = seg_by_id.get(str(sid)) or {}
            qf = list(seg.get("quality_flags") or [])
            if "possible_mixed_speakers" in qf or "speaker_uncertain" in qf:
                item["risk_flags"] = list(dict.fromkeys(item["risk_flags"] + ["speaker_overlap_possible"] + qf))
                item["review_status"] = "pending_confirmation"
                item["confidence_or_rank"] = round(min(float(item["confidence_or_rank"]), 0.55), 3)
        if item["item_type"] in ("student_answer", "student_response"):
            for sid in list(seg_ids):
                a_seg = seg_by_id.get(str(sid)) or {}
                for other in segs:
                    if str(other.get("segment_id")) in seg_ids:
                        continue
                    other_role = _role_info(other)["formal_role"]
                    if other_role not in ("teacher", "student"):
                        continue
                    if _overlap(a_seg, other) > 0 and other_role != item["role"]:
                        item["risk_flags"] = list(dict.fromkeys(item["risk_flags"] + ["speaker_overlap_possible"]))
                        item["review_status"] = "pending_confirmation"
                        item["confidence_or_rank"] = round(min(float(item["confidence_or_rank"]), 0.55), 3)
                        item["metadata"]["overlap_segment_ids"] = sorted(
                            set(item["metadata"].get("overlap_segment_ids") or []) | {str(other.get("segment_id"))})

    # 重算未回答：若问题通过连续多问共享回答已填充，则移除对应 pending
    for q in question_items:
        if q["answer_segment_ids"] and q["metadata"].get("unanswered"):
            q["metadata"]["unanswered"] = False
            q["metadata"]["answer_status"] = "answered"
            q["risk_flags"] = [f for f in q["risk_flags"] if f != "unanswered_question"]

    # AI 推导建议：逐条关联已确认老师意见/未答问题证据生成，明确不是老师原话
    if opinion_items:
        for op in opinion_items:
            ai_seq += 1
            txt = op["quote_text"]
            if "消融" in txt:
                suggestion = "补充消融实验与误差分析，覆盖不同信噪比条件，并给出可复核的对照结果。"
            elif "失败案例" in txt or "无停顿" in txt:
                suggestion = "按老师要求补充失败案例章节，尤其列出无停顿换人被错误合并的片段，并保留原声证据。"
            elif "置信区间" in txt or "划分方式" in txt or "120" in txt or "一百二十" in txt:
                suggestion = "补充 120 条样本的划分方式与必要置信区间，写明计算口径和可复核数据。"
            elif "摘要" in txt and op["metadata"].get("polarity") == "negative":
                suggestion = "核对摘要表述，将离线实验结果与实时性能明确区分，删除容易误解的实时性能说法。"
            elif "数值" in txt or "改成" in txt or "改为" in txt:
                suggestion = "把“明显提升”等笼统表述替换为具体数值对比，并保留统计口径与对照条件。"
            elif "误差" in txt:
                suggestion = "补充误差分析与失败样本讨论，说明模型在复杂噪声条件下的稳定性。"
            elif op["metadata"].get("polarity") == "negative":
                suggestion = "核对被指出的事项并按原要求修正，保留修改前后对照证据，避免再出现被否定的表述。"
            else:
                suggestion = "将该条老师要求拆解为可核验的修改任务，在下一版材料中给出对应证据与完成说明。"
            ai = {
                "local_id": f"ai{ai_seq}", "local_question_id": None,
                "parent_item_local_id": op["local_id"], "item_type": "ai_suggestion",
                "original_text": f"{AI_DISCLAIMER}：{suggestion}",
                "confirmed_text": f"{AI_DISCLAIMER}：{suggestion}",
                "quote_text": f"{AI_DISCLAIMER}：{suggestion}",
                "char_start": 0, "char_end": len(f"{AI_DISCLAIMER}：{suggestion}"),
                "speaker_cluster": None, "speaker_label": "AI 分析（不是老师）",
                "role": "ai", "role_source": "system_generated",
                "role_verification_status": "not_applicable",
                "evidence_segment_ids": list(op["evidence_segment_ids"]),
                "answer_segment_ids": [], "source_audio_ranges": list(op["source_audio_ranges"]),
                "extraction_method": "deterministic_template_from_evidence",
                "extraction_basis": "derived_from_confirmed_teacher_opinion_evidence_only",
                "confidence_or_rank": 0.35,
                "confidence_calibration_status": "uncalibrated_rank_only",
                "review_status": "pending_confirmation", "is_teacher_quote": False,
                "ai_generated": True, "risk_flags": ["ai_inferred_not_teacher_quote"],
                "metadata": {"task_category": "ai_inferred_suggestion",
                             "derived_from_item_local_ids": [op["local_id"]],
                             "source_opinion_local_id": op["local_id"],
                             "source_opinion_quote": op["quote_text"],
                             "disclaimer": "AI 推导建议，不是老师原话"},
                "order_index": len(items),
            }
            items.append(ai)
    elif unanswered_items:
        ai_seq += 1
        ev_ids: list[str] = []
        ranges: list[dict] = []
        derived = []
        for p in unanswered_items[:2]:
            derived.append(p["local_id"])
            for sid in p["evidence_segment_ids"]:
                if sid not in ev_ids:
                    ev_ids.append(sid)
            ranges.extend(p["source_audio_ranges"])
        suggestion = f"{AI_DISCLAIMER}：针对未回答的问题补充书面回应，并标注所需证据。"
        items.append({
            "local_id": f"ai{ai_seq}", "local_question_id": None,
            "parent_item_local_id": derived[0] if derived else None, "item_type": "ai_suggestion",
            "original_text": suggestion, "confirmed_text": suggestion, "quote_text": suggestion,
            "char_start": 0, "char_end": len(suggestion), "speaker_cluster": None,
            "speaker_label": "AI 分析（不是老师）", "role": "ai", "role_source": "system_generated",
            "role_verification_status": "not_applicable", "evidence_segment_ids": ev_ids,
            "answer_segment_ids": [], "source_audio_ranges": ranges,
            "extraction_method": "deterministic_template_from_evidence",
            "extraction_basis": "derived_from_unanswered_question_evidence_only",
            "confidence_or_rank": 0.3, "confidence_calibration_status": "uncalibrated_rank_only",
            "review_status": "pending_confirmation", "is_teacher_quote": False, "ai_generated": True,
            "risk_flags": ["ai_inferred_not_teacher_quote"],
            "metadata": {"task_category": "ai_inferred_suggestion",
                         "derived_from_item_local_ids": derived,
                         "disclaimer": "AI 推导建议，不是老师原话"},
            "order_index": len(items),
        })

    if not opinion_items and segs:
        p_seq += 1
        ev_ids = [s.get("segment_id") for s in segs if s.get("segment_id")][:8]
        ranges = [_range_of(s) for s in segs if s.get("segment_id")][:8]
        items.append({
            "local_id": f"p{p_seq}", "local_question_id": None, "parent_item_local_id": None,
            "item_type": "pending_confirmation",
            "original_text": "", "confirmed_text": "未识别到明确教师修改意见，需人工确认；系统不编造意见。",
            "quote_text": "未识别到明确教师修改意见，需人工确认；系统不编造意见。",
            "char_start": 0, "char_end": 0, "speaker_cluster": None,
            "speaker_label": "系统提示", "role": "system", "role_source": "system_rule",
            "role_verification_status": "not_applicable", "evidence_segment_ids": ev_ids,
            "answer_segment_ids": [], "source_audio_ranges": ranges,
            "extraction_method": "deterministic_opinion_absence_check",
            "extraction_basis": "no_confirmed_teacher_directive_matched_rule",
            "confidence_or_rank": 0.0, "confidence_calibration_status": "uncalibrated_rank_only",
            "review_status": "pending_confirmation", "is_teacher_quote": False, "ai_generated": False,
            "risk_flags": ["no_explicit_opinion_found_requires_human_review"],
            "metadata": {"subtype": "no_explicit_teacher_opinion",
                         "note": "这是“未匹配到老师意见”的待确认提示，不是老师发言"},
            "order_index": len(items),
        })

    # 全局按原始顺序 + 生成顺序稳定排序
    items.sort(key=lambda x: (int(x.get("order_index") or 0), str(x.get("local_id") or "")))
    for i, it in enumerate(items):
        it["order_index"] = i
        if it["item_type"] == "teacher_opinion":
            it["task_category"] = "teacher_explicit_requirement"
            it["task_category_label"] = "老师明确要求（原话）"
        elif it["item_type"] == "ai_suggestion":
            it["task_category"] = "ai_inferred_suggestion"
            it["task_category_label"] = "AI 推导建议（非老师原话）"
        elif it["item_type"] == "teacher_question":
            it["task_category"] = "teacher_question"
            it["task_category_label"] = "老师提问"
        else:
            it["task_category"] = it["item_type"]

    counts: dict[str, int] = {}
    for it in items:
        counts[it["item_type"]] = counts.get(it["item_type"], 0) + 1
    return {
        "items": items,
        "diagnostics": {
            "segment_count": len(segs), "item_count": len(items), "item_type_counts": counts,
            "confirmed_teacher_questions": counts.get("teacher_question", 0),
            "teacher_explicit_opinions": counts.get("teacher_opinion", 0),
            "ai_inferred_suggestions": counts.get("ai_suggestion", 0),
            "pending_items": counts.get("pending_confirmation", 0),
            "role_unconfirmed_segments": sum(1 for s in segs if not _role_info(s)["role_confirmed"]),
        },
    }


def validate_review_items(items: list[dict], segments: list[dict],
                          audio_duration_ms: int | None = None,
                          wav_duration_ms: int | None = None) -> dict:
    """证据引用验证器：拒绝不存在的 segment_id、越界音频范围、老师身份未确认的原话引用。"""
    seg_by_id = {str(s.get("segment_id")): s for s in (segments or [])}
    if audio_duration_ms is None:
        audio_duration_ms = max([int(s.get("end_ms") or 0) for s in segments or []] or [0])
    if wav_duration_ms is None:
        wav_duration_ms = max([int(s.get("wav_end_ms") or 0) for s in segments or []] or [0])
    errors_all: list[dict] = []
    for item in items or []:
        errs: list[str] = []
        ev_ids = item.get("evidence_segment_ids") or []
        if not ev_ids:
            errs.append("missing_evidence_segment_ids")
        for sid in ev_ids:
            if str(sid) not in seg_by_id:
                errs.append(f"segment_not_found:{sid}")
        ranges = item.get("source_audio_ranges") or []
        if ev_ids and not ranges:
            errs.append("missing_source_audio_ranges")
        for r in ranges:
            sid = str(r.get("segment_id"))
            seg = seg_by_id.get(sid)
            if not seg:
                errs.append(f"range_segment_not_found:{sid}")
                continue
            sm, em = int(r.get("start_ms") or 0), int(r.get("end_ms") or 0)
            wm, we = int(r.get("wav_start_ms") or 0), int(r.get("wav_end_ms") or 0)
            if sm < 0 or em < sm or em > int(audio_duration_ms):
                errs.append(f"audio_range_out_of_bounds:{sid}:{sm}-{em}>{audio_duration_ms}")
            if wm < 0 or we < wm or we > int(wav_duration_ms):
                errs.append(f"wav_range_out_of_bounds:{sid}:{wm}-{we}>{wav_duration_ms}")
            # range 必须与该段真实范围一致（防止伪造任意时间）
            if (sm != int(seg.get("start_ms") or 0) or em != int(seg.get("end_ms") or 0) or
                    wm != int(seg.get("wav_start_ms") or 0) or we != int(seg.get("wav_end_ms") or 0)):
                errs.append(f"audio_range_mismatch_with_segment:{sid}")
        itype = item.get("item_type")
        if itype in ("teacher_question", "teacher_opinion"):
            if item.get("role") != "teacher" or item.get("role_verification_status") != "confirmed":
                errs.append("teacher_quote_role_not_manually_confirmed")
            if not item.get("is_teacher_quote"):
                errs.append("teacher_item_missing_quote_flag")
            quote = str(item.get("quote_text") or "")
            md = item.get("metadata") or {}
            seg_quotes = md.get("segment_quotes") or []
            if seg_quotes:
                range_sids = {str(r.get("segment_id")) for r in ranges}
                for sq in seg_quotes:
                    qsid = str(sq.get("segment_id") or "")
                    qpart = str(sq.get("quote") or "")
                    if qsid not in [str(x) for x in ev_ids]:
                        errs.append(f"segment_quote_segment_not_in_evidence:{qsid}")
                        continue
                    if qsid not in range_sids:
                        errs.append(f"segment_quote_missing_audio_range:{qsid}")
                    seg = seg_by_id.get(qsid)
                    if not seg:
                        continue
                    confirmed = str(seg.get("text") or seg.get("confirmed_text") or seg.get("raw_text") or "")
                    raw = str(seg.get("raw_text") or "")
                    if qpart and qpart not in confirmed and qpart not in raw:
                        errs.append(f"quote_not_found_in_evidence_segment:{qsid}")
                    cs, ce = sq.get("char_start"), sq.get("char_end")
                    if isinstance(cs, int) and isinstance(ce, int) and 0 <= cs < ce <= len(confirmed):
                        if confirmed[cs:ce].strip() != qpart:
                            errs.append(f"segment_quote_char_range_mismatch:{qsid}")
            elif quote:
                found_in = None
                for sid in ev_ids:
                    seg = seg_by_id.get(str(sid))
                    if not seg:
                        continue
                    confirmed = str(seg.get("text") or seg.get("confirmed_text") or seg.get("raw_text") or "")
                    raw = str(seg.get("raw_text") or "")
                    if quote in confirmed or quote in raw:
                        found_in = sid
                        break
                if not found_in:
                    errs.append("quote_not_found_in_evidence_segment")
            if itype == "teacher_question":
                subs = md.get("subquestions") or []
                for sub in subs:
                    sqt = str(sub.get("quote_text") or "")
                    if not sqt:
                        continue
                    scs, sce = sub.get("char_start"), sub.get("char_end")
                    sfound = False
                    for sid in ev_ids:
                        seg = seg_by_id.get(str(sid))
                        if not seg:
                            continue
                        seg_text = str(seg.get("text") or seg.get("confirmed_text") or seg.get("raw_text") or "")
                        if isinstance(scs, int) and isinstance(sce, int) and 0 <= scs < sce <= len(seg_text):
                            if seg_text[scs:sce].strip() == sqt:
                                sfound = True
                                break
                        elif sqt in seg_text:
                            sfound = True
                            break
                    if not sfound:
                        errs.append("subquestion_not_found_in_evidence_segment")
        if itype == "student_answer":
            for sid in ev_ids:
                seg = seg_by_id.get(str(sid))
                if seg and _role_info(seg)["formal_role"] != "student":
                    errs.append(f"answer_evidence_not_confirmed_student:{sid}")
        if itype == "ai_suggestion":
            if item.get("is_teacher_quote"):
                errs.append("ai_suggestion_cannot_be_teacher_quote")
            if not item.get("ai_generated"):
                errs.append("ai_suggestion_missing_ai_generated_flag")
        if itype == "pending_confirmation" and item.get("is_teacher_quote"):
            errs.append("pending_item_cannot_be_teacher_quote")
        if errs:
            errors_all.append({"local_id": item.get("local_id") or item.get("item_id"),
                               "item_type": itype, "errors": sorted(set(errs))})
    return {
        "valid": len(errors_all) == 0,
        "checked_count": len(items or []),
        "valid_count": len(items or []) - len(errors_all),
        "invalid_count": len(errors_all),
        "errors": errors_all,
    }


def role_attribution_errors(items: list[dict]) -> list[dict]:
    """检查正式结果中是否存在未确认角色却标成老师/学生，或 AI 建议冒充老师原话。"""
    errs = []
    for item in items or []:
        itype = item.get("item_type")
        if itype in ("teacher_question", "teacher_opinion"):
            if item.get("role") != "teacher" or item.get("role_verification_status") != "confirmed" or not item.get("is_teacher_quote"):
                errs.append({"item_id": item.get("local_id") or item.get("item_id"), "error": "teacher_attribution_unconfirmed"})
        if itype == "ai_suggestion" and (item.get("is_teacher_quote") or item.get("role") == "teacher"):
            errs.append({"item_id": item.get("local_id") or item.get("item_id"), "error": "ai_suggestion_masquerading_as_teacher"})
    return errs
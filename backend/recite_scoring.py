"""背诵双层评测与整篇结束大模型综合评分。

两层评测体系：
1. 过程客观层（可解释、可复算）：
   - 逐字还原度（LCS 覆盖率）：适合古诗词、法条等必须精确的场景；
   - 语义得分点覆盖率：本地 BGE 向量语义相似度 + 字面重合，允许同义换说法，适合思政/专业课/论述；
   - 提示依赖度（最高拿到的提示阶梯、提示次数）与卡顿流畅度统计。
2. 结果大模型层（本地 Qwen）：
   - 整篇背诵结束后，把原稿、用户整篇真实转写、逐句要点命中与提示依赖数据一起交给大模型；
   - 由大模型给出综合总分、等级、四维小分、总评、亮点、问题定位与优先重背建议；
   - 服务端做分数边界约束（与客观基线偏差上限保护、越界句索引清洗），防止大模型幻觉；
   - 大模型超时、离线或返回非法 JSON 时回退到本地规则评分，并明确标注 fallback=True。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import numpy as np

from .config import settings
from .script_model import normalize_text

EVAL_MODES = ("key_points", "strict")
MAX_LLM_SCORE_DELTA = 22.0

# 提示依赖等级（dep_level）对应的“独立背诵能力”折算分（0~1）
DEP_LEVEL_INDEPENDENCE = {0: 1.0, 1: 0.86, 2: 0.64, 3: 0.42, 4: 0.18}

_POINT_SEP_RE = re.compile(r"[，,；;。！？!?：:\n]+")
_VIRTUAL_ONLY_RE = re.compile(r"^(?:的|了|是|和|与|在|就|也|都|而|及|等|我们|他们|大家|一个|一种)+$")


def levenshtein_distance(a: str, b: str) -> int:
    a, b = a[:450], b[:450]
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def lcs_length(a: str, b: str) -> int:
    """最长公共子序列长度（不要求连续，适合评估“背出了原句多少字”）。"""
    if not a or not b:
        return 0
    a, b = a[:450], b[:600]
    if len(b) > len(a):
        # 让 b 是较短的一维，降低内存
        pass
    prev = [0] * (len(b) + 1)
    for ca in a:
        curr = [0] * (len(b) + 1)
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def lcs_ratio(ref: str, hyp: str) -> float:
    """原句（已规范化或任意文本）在发言中被复述出的字比例（对多背后面的内容宽容）。"""
    r = normalize_text(ref) if ref else ""
    h = normalize_text(hyp) if hyp else ""
    if not r or not h:
        return 0.0
    return min(1.0, max(0.0, lcs_length(r, h) / float(len(r))))


def _clean_phrase(s: str) -> str:
    return (s or "").strip(" \t\r\n，,。；;、：:！!？?“”\"'（）()")


def extract_points_rule(text: str, max_points: int = 3) -> list[str]:
    """离线规则得分点提取：按意群切分原句，保留 1~3 个代表性得分短语（不联网、毫秒级）。"""
    t = (text or "").strip()
    if not t:
        return []
    parts = [_clean_phrase(p) for p in _POINT_SEP_RE.split(t) if _clean_phrase(p)]
    parts = [p for p in parts if len(normalize_text(p)) >= 2 and not _VIRTUAL_ONLY_RE.match(p)]
    if not parts:
        return [_clean_phrase(t)[:32]]

    # 合并过短的碎短语到相邻片段
    merged: list[str] = []
    for p in parts:
        if merged and len(normalize_text(merged[-1])) < 5:
            merged[-1] = f"{merged[-1]}，{p}"
        else:
            merged.append(p)
    if len(merged) >= 2 and len(normalize_text(merged[-1])) < 5:
        merged[-2] = f"{merged[-2]}，{merged[-1]}"
        merged.pop()

    if len(merged) <= max_points:
        return [m[:32] for m in merged]

    # 长句意群很多：均匀采样首、中、尾，保证覆盖整句主线
    if max_points == 1:
        return [merged[len(merged) // 2][:32]]
    chosen = [merged[0]]
    if max_points == 3:
        chosen.append(merged[len(merged) // 2])
    chosen.append(merged[-1])
    dedup: list[str] = []
    for c in chosen:
        if c not in dedup:
            dedup.append(c[:32])
    return dedup


def normalize_key_points(value: Any, source_text: str) -> list[str]:
    if isinstance(value, str):
        items = re.split(r"[；;|\n]+", value)
    elif isinstance(value, list):
        items = value
    else:
        items = []
    out: list[str] = []
    for it in items:
        s = _clean_phrase(str(it or ""))
        s = re.sub(r"^[\d一二三四五六七八九十]+[、.．)）]\s*", "", s)
        if len(normalize_text(s)) >= 2 and s not in out:
            out.append(s[:36])
        if len(out) >= 3:
            break
    return out or extract_points_rule(source_text)


def build_key_points_prompt(batch: list[tuple[int, str]]) -> tuple[str, str]:
    system_prompt = (
        "你是背诵评分命题专家，负责给指定的每一句话分别提炼得分要点（key_points）。\n"
        "铁律：\n"
        "1. 输入有 N 句，输出就必须在 \"points_by_cue\" 里包含同样 N 个对象，每个对象的 \"index\" 必须等于输入那一项的 \"index\"，一句对应一项，严禁跨句合并、严禁把一个句子的要点写到另一个句子的 index 下；\n"
        "2. 要点必须从【这一句自己的原稿】里提取核心意象、术语、数字或动作短语（每个 4~18 字），不要把整段话概括成“爱国体现在……”这类跨句套话；\n"
        "3. 每句 1~3 个要点；只输出合法 JSON，不要任何解释。\n"
        "示例：\n"
        "输入：[{\"index\": 5, \"text\": \"是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。\"}]\n"
        "输出：{\"points_by_cue\": [{\"index\": 5, \"points\": [\"山河破碎的背景\", \"仁人志士义无反顾\", \"血肉之躯撑起民族脊梁\"]}]}"
    )
    payload = [{"index": i, "text": t} for i, t in batch]
    user_prompt = (
        f"下面共 {len(batch)} 句（index 分别为 {[i for i, _ in batch]}），请逐句提取各自原稿内部的要点，严格按 index 一一对应返回：\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    return system_prompt, user_prompt


def _point_source_affinity(point: str, src_text: str) -> float:
    """衡量要点与本句原稿的字面/意群关联度（用于识别跨句串位）。"""
    if not point or not src_text:
        return 0.0
    # 长公共子串占比与字重合率结合：同义压缩会有一定重合，错配的邻句要点重合度极低
    lex = lcs_ratio(point, src_text)
    chars_src = set(normalize_text(src_text))
    chars_pt = set(normalize_text(point))
    char_overlap = len(chars_src & chars_pt) / max(1, len(chars_pt))
    return 0.55 * lex + 0.45 * char_overlap


def parse_key_points_json(raw: Any, batch: list[tuple[int, str]]) -> dict[int, list[str]]:
    """解析得分要点并做防串句归属校验：拒绝把属于邻句的要点贴到本句名下。"""
    if not raw:
        return {}
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw).strip(), flags=re.I | re.M).strip()
    start_obj, end_obj = text.find("{"), text.rfind("}")
    if start_obj < 0 or end_obj <= start_obj:
        return {}
    try:
        obj = json.loads(text[start_obj:end_obj + 1])
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}

    raw_map: dict[Any, Any] = {}
    arr = obj.get("points_by_cue")
    if isinstance(arr, list):
        for it in arr:
            if isinstance(it, dict) and ("index" in it or "cue_index" in it):
                k = it.get("index", it.get("cue_index"))
                raw_map[k] = it.get("points", it.get("key_points", it.get("value")))
    else:
        # 兼容旧的裸映射或 {"points": [...]} 包裹形式
        if isinstance(obj.get("points"), dict):
            obj = obj["points"]
        raw_map.update(obj)

    # 规范化 map 的键为 int（找不到合法 int 的键跳过）
    int_map: dict[int, Any] = {}
    for k, v in raw_map.items():
        try:
            ik = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, (list, str, dict)):
            int_map[ik] = v

    src_by_idx = {int(i): str(t) for i, t in batch}
    # 第一遍：收集模型给出的候选要点，并计算每个要点对【每一句原稿】的归属关联度
    candidates: list[str] = []
    seen_cand: set[str] = set()
    for idx_i, val in int_map.items():
        if isinstance(val, dict):
            val = val.get("points") or val.get("items") or []
        pts_raw = normalize_key_points(val, "") if isinstance(val, (list, str)) else []
        for pt in pts_raw:
            if pt and pt not in seen_cand:
                seen_cand.add(pt)
                candidates.append(pt)

    # 第二遍：自动归位——把每个要点分到与它原句意思最贴近的那一句桶里（模型即使整体错位也能纠正）
    buckets: dict[int, list[str]] = {int(i): [] for i, _ in batch}
    for pt in candidates:
        best_idx: Optional[int] = None
        best_aff = -1.0
        for idx_j, src_j in src_by_idx.items():
            aff = _point_source_affinity(pt, src_j)
            if aff > best_aff:
                best_aff = aff
                best_idx = idx_j
        if best_idx is not None and best_aff >= 0.28 and len(buckets[best_idx]) < 3:
            buckets[best_idx].append(pt)
    return {i: pts for i, pts in buckets.items() if pts}


def score_points_against_spoken(
    points: list[str],
    spoken_text: str,
    vectors: Optional[dict[str, np.ndarray]] = None,
) -> list[dict[str, Any]]:
    """对一句原稿的每个得分点给出命中判定与 0~1 得分。"""
    spoken_norm = normalize_text(spoken_text or "")
    # 只拿用户的真实发言分句去匹配要点向量，绝不把要点本身放进候选（否则自身点积恒为 1 造成覆盖虚高）
    chunks = [normalize_text(c) for c in _POINT_SEP_RE.split(spoken_text or "") if len(normalize_text(c)) >= 3]
    cand_texts = chunks[:12] if chunks else ([spoken_norm] if spoken_norm else [])
    results: list[dict[str, Any]] = []
    for pt in points:
        lex = lcs_ratio(pt, spoken_text or "")
        sem_sim: Optional[float] = None
        if vectors and spoken_norm and pt in vectors and cand_texts:
            pv = vectors[pt]
            best_sim = -1.0
            for ct in cand_texts:
                cv = vectors.get(ct)
                if cv is None:
                    cv = vectors.get(normalize_text(ct))
                if cv is not None:
                    sim = float(np.dot(pv, cv))
                    if sim > best_sim:
                        best_sim = sim
            if best_sim > -1.0:
                sem_sim = max(-1.0, min(1.0, best_sim))

        if sem_sim is not None:
            # 基于 bge 中文模型实测余弦分布校准：<=0.43 无关(0分)，0.60 沾边未讲全(~0.34分)，
            # >=0.69 同义换说法(~0.69分且判命中)，>=0.76 高度同义(接近满分)
            base = max(0.0, min(1.0, (sem_sim - 0.43) / 0.33))
            sem_score = base ** 1.6
            score = max(lex, sem_score)
            hit = bool(lex >= 0.62 or sem_sim >= 0.66)
            method = "semantic+lexical"
        else:
            score = min(1.0, lex / 0.88)
            hit = bool(lex >= 0.65)
            method = "lexical"
        results.append({
            "text": pt,
            "hit": hit,
            "score": round(score, 3),
            "lexical": round(lex, 3),
            "semantic": round(sem_sim, 3) if sem_sim is not None else None,
            "method": method,
        })
    return results


def _batch_vectors(texts: list[str], semantic: Any, encoder: str) -> dict[str, np.ndarray]:
    """一次性批量编码文本，返回 {原文本: 归一化向量}；失败返回空字典（自动回退纯文本）。"""
    unique: list[str] = []
    seen = set()
    for t in texts:
        clean = (t or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            unique.append(clean)
    if not unique or semantic is None:
        return {}
    encode = getattr(semantic, "_encode", None)
    if not callable(encode):
        return {}
    out: dict[str, np.ndarray] = {}
    # 每批 64 条，避免超长列表撑爆 tokenizer
    for i in range(0, len(unique), 64):
        chunk = unique[i:i + 64]
        try:
            arr = encode(chunk, encoder=encoder)
        except Exception:
            arr = None
        if arr is None or not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[0] != len(chunk):
            return {}
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        arr = arr / norms
        for t, vec in zip(chunk, arr):
            out[t] = vec
            nk = normalize_text(t)
            if nk:
                out.setdefault(nk, vec)
    return out


def build_objective_report(
    script: Any,
    spoken_by_cue: dict[int, list[str]],
    cue_stats: dict[int, dict[str, Any]],
    touched_cues: set[int],
    eval_mode: str = "key_points",
    semantic: Any = None,
    llm_points: Optional[dict[int, list[str]]] = None,
    script_lang: str = "zh",
    stats_extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    eval_mode = eval_mode if eval_mode in EVAL_MODES else "key_points"
    cues = list(getattr(script, "cues", []) or [])
    total_cues = len(cues)
    llm_points = llm_points or {}

    # 先按句确定要点与发言片段
    per_cue_points: dict[int, list[str]] = {}
    per_cue_spoken: dict[int, str] = {}
    attempted: list[int] = []
    for c in cues:
        i = int(c.index)
        pts = llm_points.get(i) or extract_points_rule(c.text)
        per_cue_points[i] = pts
        sp = "。".join(s for s in (spoken_by_cue.get(i) or []) if s)
        per_cue_spoken[i] = sp
        cs = cue_stats.get(i) or {}
        norm_sp = normalize_text(sp)
        # 判定该句是否被尝试：有对应发言，或游标明确到达并输入过文本
        # （仅触发了提示但还没开口的句不算“已尝试”，避免把下一句提示误判为已背差）
        if len(norm_sp) >= 2 or i in touched_cues:
            attempted.append(i)

    # 批量语义编码（所有要点 + 用户发言分句 + 整段发言）
    encoder = "ollama" if script_lang in ("en", "mixed") else "zh"
    texts_to_encode: list[str] = []
    for i in attempted:
        texts_to_encode.extend(per_cue_points[i])
        sp = per_cue_spoken[i]
        texts_to_encode.append(sp[:220])
        for ch in _POINT_SEP_RE.split(sp):
            if len(normalize_text(ch)) >= 3:
                texts_to_encode.append(ch)
    vectors: dict[str, np.ndarray] = {}
    semantic_used = False
    if semantic is not None and attempted:
        try:
            vectors = _batch_vectors(texts_to_encode, semantic, encoder)
            semantic_used = bool(vectors)
        except Exception:
            vectors = {}
            semantic_used = False

    cue_rows: list[dict[str, Any]] = []
    attempted_set = set(attempted)
    for c in cues:
        i = int(c.index)
        sp = per_cue_spoken[i]
        cs = cue_stats.get(i) or {}
        is_att = i in attempted_set
        verbatim = lcs_ratio(c.text, sp) if is_att else 0.0
        pts = per_cue_points[i]
        # 语义匹配候选用该句发言的分句（已在批量编码里覆盖）
        scored_pts = score_points_against_spoken(pts, sp, vectors if semantic_used else None)
        pt_score = sum(p["score"] for p in scored_pts) / float(len(scored_pts)) if scored_pts else verbatim
        pt_hit_rate = sum(1 for p in scored_pts if p["hit"]) / float(len(scored_pts)) if scored_pts else verbatim
        coverage = verbatim if eval_mode == "strict" else (0.65 * pt_score + 0.35 * pt_hit_rate)

        dep = max(0, min(4, int(cs.get("max_dep_level") or 0)))
        whispers = int(cs.get("whisper_count") or 0)
        manual_hints = int(cs.get("manual_hints") or 0)
        indep = DEP_LEVEL_INDEPENDENCE.get(dep, 0.5) if is_att else 0.0
        indep = max(0.0, min(1.0, indep - 0.08 * max(0, manual_hints - 1)))

        missed = [p["text"] for p in scored_pts if not p["hit"]]
        cue_rows.append({
            "cue_index": i,
            "text": c.text,
            "spoken": sp[:260],
            "attempted": is_att,
            "verbatim": round(verbatim, 3),
            "coverage": round(min(1.0, max(0.0, coverage)), 3),
            "point_score": round(pt_score, 3),
            "points": scored_pts,
            "missed_points": missed,
            "whisper_count": whispers,
            "manual_hints": manual_hints,
            "max_dep_level": dep,
            "max_stage_label": cs.get("max_stage_label") or "",
            "independence": round(indep, 3),
            "first_hint_stall_seconds": round(float(cs.get("first_hint_stall_seconds") or 0.0), 2),
        })

    attempted_rows = [r for r in cue_rows if r["attempted"]]
    n_att = len(attempted_rows)
    if n_att:
        mean_coverage = sum(r["coverage"] for r in attempted_rows) / n_att
        mean_verbatim = sum(r["verbatim"] for r in attempted_rows) / n_att
        mean_indep = sum(r["independence"] for r in attempted_rows) / n_att
    else:
        mean_coverage = mean_verbatim = mean_indep = 0.0

    completion_ratio = (n_att / float(total_cues)) if total_cues else 0.0
    total_whispers = sum(int(r["whisper_count"]) for r in cue_rows)
    manual_hints = sum(int(r["manual_hints"]) for r in cue_rows)
    max_stall_sum = sum(max(0.0, float((cue_stats.get(r["cue_index"]) or {}).get("max_stall_seconds") or 0.0)) for r in attempted_rows)
    restart_jump = int((stats_extra or {}).get("jump_count") or 0) + int((stats_extra or {}).get("restart_count") or 0)
    # 流畅度：提示次数与长停顿、手动跳句重来共同扣减（0~1）
    fluency_penalty = total_whispers * 0.085 + min(0.35, max_stall_sum * 0.02) + restart_jump * 0.03
    fluency = max(0.05, min(1.0, 1.0 - fluency_penalty)) if n_att else 0.0

    raw_blend = 0.42 * mean_coverage + 0.18 * mean_verbatim + 0.22 * mean_indep + 0.18 * fluency
    baseline = round(100.0 * raw_blend * (0.35 + 0.65 * completion_ratio), 1) if n_att else 0.0
    baseline = max(0.0, min(100.0, baseline))

    semantic_only = sum(1 for r in attempted_rows if r["whisper_count"] > 0 and r["max_dep_level"] <= 1 and r["coverage"] >= 0.6)
    full_sentence_dependent = sum(1 for r in attempted_rows if r["max_dep_level"] >= 4)

    return {
        "eval_mode": eval_mode,
        "baseline_score": baseline,
        "coverage": round(mean_coverage, 3),
        "verbatim": round(mean_verbatim, 3),
        "independence": round(mean_indep, 3),
        "fluency": round(fluency, 3),
        "completion_ratio": round(completion_ratio, 3),
        "attempted_count": n_att,
        "total_cues": total_cues,
        "total_whispers": total_whispers,
        "manual_hints": manual_hints,
        "semantic_only_success_cues": semantic_only,
        "full_sentence_dependent_cues": full_sentence_dependent,
        "semantic_used": semantic_used,
        "point_source": "llm+rule" if llm_points else "rule",
        "cue_rows": cue_rows,
    }


def grade_for_score(score: float) -> str:
    if score >= 90:
        return "优秀 · 接近脱稿"
    if score >= 80:
        return "良好"
    if score >= 65:
        return "基本掌握"
    if score >= 50:
        return "仍需巩固"
    return "需要重背"


def build_rule_score(objective: dict[str, Any], reason: str = "", use_llm_requested: bool = True) -> dict[str, Any]:
    cov = round(objective["coverage"] * 100)
    acc = round(objective["verbatim"] * 100)
    flu = round(objective["fluency"] * 100)
    ind = round(objective["independence"] * 100)
    score = int(round(max(0.0, min(100.0, objective["baseline_score"]))))

    strengths: list[str] = []
    if objective["independence"] >= 0.85 and objective["attempted_count"] > 0:
        strengths.append("绝大多数内容靠独立回忆背出，对提示的依赖很低")
    if objective.get("semantic_only_success_cues", 0) > 0:
        strengths.append(f"有 {objective['semantic_only_success_cues']} 句只靠意思启发就顺利接回，语义提取能力不错")
    if objective["coverage"] >= 0.85 and objective["attempted_count"] > 0:
        strengths.append("核心内容覆盖完整，主要得分点基本都讲到了")
    if not strengths and objective["attempted_count"] > 0:
        strengths.append("完成了整篇开口输出，为后续针对性复习积累了基线数据")

    problems: list[dict[str, Any]] = []
    candidates = sorted(
        [r for r in objective["cue_rows"] if r["attempted"] and (r["coverage"] < 0.72 or r["max_dep_level"] >= 3 or not r["points"] or len(r["missed_points"]) > 0)],
        key=lambda r: (r["coverage"], -r["max_dep_level"]),
    )
    for r in candidates[:6]:
        if r["max_dep_level"] >= 4:
            issue = f"这一句一直没能独立接上，看到了完整提示才背出来（当前还原度 {int(r['coverage']*100)}%）"
            sug = "把这句单独拿出来读 3 遍再遮住背 3 遍，先记句子的骨架逻辑"
        elif r["missed_points"]:
            issue = f"漏掉了要点：{'、'.join(r['missed_points'][:2])}"
            sug = "用自己的话把漏掉的意思补进去，再完整背一遍这句"
        else:
            issue = f"这一句表述与原稿偏差较大，内容覆盖约 {int(r['coverage']*100)}%"
            sug = "对照原稿找出记混的字词或句式，重点重背这一处"
        problems.append({"cue_index": r["cue_index"], "issue": issue, "suggestion": sug})

    if not objective["attempted_count"]:
        summary = "本次几乎没有采集到你的背诵语音，无法评估记忆效果。请靠近麦克风、确认收音正常后重新完整背一遍。"
        problems = []
    else:
        summary = (
            f"本次尝试背诵了 {objective['attempted_count']}/{objective['total_cues']} 句，"
            f"内容覆盖约 {cov}%、逐字还原 {acc}%、独立性 {ind} 分。"
            + ("提示依赖偏高，建议优先攻克依赖提示的句子。" if ind < 70 else "整体脱稿状态不错，继续保持主动回忆。")
        )

    priority_indices = [p["cue_index"] for p in problems][:5]
    return {
        "score": score,
        "grade": grade_for_score(score),
        "summary": summary,
        "dimensions": {"coverage": cov, "accuracy": acc, "fluency": flu, "independence": ind},
        "strengths": strengths[:4],
        "problems": problems,
        "priority_cues": priority_indices,
        "fallback": bool(use_llm_requested and reason),
        "fallback_reason": reason if use_llm_requested else "",
        "provider": "rule-fallback" if (use_llm_requested and reason) else "rule",
        "model": "",
    }


def build_llm_prompts(
    script: Any,
    full_transcript: str,
    objective: dict[str, Any],
    duration_seconds: float,
) -> tuple[str, str]:
    system_prompt = (
        "你是一位严格、专业且善于鼓励的背诵考评官，负责在整篇背诵结束后给出权威的综合评分。"
        "你必须只依据提供的【原稿】【用户整篇实际背诵转写】和【客观过程数据】进行评判，遵守以下铁律：\n"
        "1. 只认转写里真实说出的内容：原稿里有但用户转写里没出现的要点，一律视为没背出来，绝不能脑补；\n"
        "2. 区分评测模式：若评测模式为“得分点覆盖”，只要意思到位、关键术语/数字正确，允许用户同义换说法，不要死扣字面；"
        "若为“严格逐字”，则要求字句高度吻合，明显错字漏字要扣分；\n"
        "3. 参考提示依赖与流畅度：完全没提示独立背出的句子表现最好；只看语义线索（第1级）就接回说明理解力好，可适当肯定；"
        "拿到首字（第2级）提示才接回说明背得不够熟，若还漏意思则重点列入重背；\n"
        "4. 严格区分问题类型，严禁张冠李戴：\n"
        "   - 标注为「未尝试」的句子代表整句没背出来，它的 issue 只写“整句未背出”，绝不要把别的句子里的词说成本句漏掉的；\n"
        "   - 标注为「覆盖高/已背全」的句子说明用户已经讲到了这些内容，绝不能说它漏掉了已经说过的字句；\n"
        "   - problems 里的 cue_index 必须严格照抄该句前面的 [序号] 数字（从 0 开始），不能把 A 句的问题写到 B 句序号上；\n"
        "5. issue 用 15~40 个字概括具体缺了什么意思或哪处卡壳（例如“提到了站了出来，但没讲出义无反顾和血肉之躯的意象”），"
        "禁止把原稿整句复制粘贴进 issue；suggestion 必须非空、给出 15~35 字的具体记忆办法（给一个锚点词或前后句连接方法）；\n"
        "6. 用户只背了一部分就结束的，必须在总分和总评中体现“完成度不足”；几乎没开口的，总分必须低于 15 分；\n"
        "7. 只输出一个合法 JSON 对象（不要 Markdown 代码块、不要多余解释），字段严格为：\n"
        '{"score": 整数0到100, "summary": "60~120字的整体点评，称呼用户为你，先肯定再指出最关键短板", '
        '"dimensions": {"coverage": 0-100, "accuracy": 0-100, "fluency": 0-100, "independence": 0-100}, '
        '"strengths": ["具体亮点1", "具体亮点2"], '
        '"problems": [{"cue_index": 整数句序号, "issue": "具体问题概括（勿照抄整句原稿）", "suggestion": "具体记忆建议（必填非空）"}], '
        '"priority_cues": [最需要优先重背的句序号整数，只能从未掌握或漏要点的句中选，最多5个]}\n'
        "其中 coverage=内容与要点完整度, accuracy=字词与术语准确度, fluency=流畅不卡壳程度, independence=脱稿独立程度。"
    )

    mode_label = "严格逐字（要求字句吻合）" if objective["eval_mode"] == "strict" else "得分点覆盖（允许合理的同义表达）"
    cue_lines: list[str] = []
    untouched_indices: list[int] = []
    for r in objective["cue_rows"]:
        idx = r["cue_index"]
        if not r["attempted"]:
            untouched_indices.append(idx)
            flag = "未尝试（整句没有背出，视为未掌握）"
        else:
            cov_pct = int(round(float(r["coverage"]) * 100))
            ver_pct = int(round(float(r["verbatim"]) * 100))
            state_tag = "已较完整背出" if cov_pct >= 88 else "部分背出"
            flag = f"{state_tag}：内容覆盖{cov_pct}%，逐字吻合{ver_pct}%，最深提示={r['max_stage_label'] or '无（独立背出）'}（提示{r['whisper_count']}次）"
            missed = r.get("missed_points") or []
            if missed and state_tag == "部分背出":
                flag += f"；客观未命中要点：{' / '.join(str(m)[:20] for m in missed[:3])}"
        sp = r["spoken"].replace("\n", " ")[:130] or "（无：用户没有讲到这句）"
        cue_lines.append(f"[{idx}] 原稿：{r['text'][:130]}\n    用户讲到：{sp}\n    客观判定：{flag}")

    untouched_block = (
        "【整句未背出的句序号】\n" + (", ".join(str(i) for i in untouched_indices) if untouched_indices else "（无，全部句子都有尝试）") + "\n\n"
    )
    prompt = (
        f"【评测模式】{mode_label}\n"
        f"【时长】本次用时约 {duration_seconds:.0f} 秒\n"
        f"【客观汇总】基线参考分 {objective['baseline_score']}；尝试 {objective['attempted_count']}/{objective['total_cues']} 句；"
        f"要点/内容覆盖 {objective['coverage']:.2f}；逐字还原 {objective['verbatim']:.2f}；"
        f"独立性 {objective['independence']:.2f}；流畅度 {objective['fluency']:.2f}；"
        f"累计提示 {objective['total_whispers']} 次（主动喊提示 {objective['manual_hints']} 次）。\n\n"
        "【用户整篇连续转写（按说话先后顺序）】\n"
        + ((full_transcript or "").strip()[:2600] or "（空：未识别到任何有效背诵内容）")
        + "\n\n" + untouched_block
        + "【逐句对照与过程数据（方括号 [数字] 就是该句在 JSON 中要填的 cue_index）】\n" + "\n".join(cue_lines[:80])
        + "\n\n请现在以 JSON 输出你对这次整篇背诵的最终评分与诊断。再次提醒：已背全的句子不要放进 problems，issue 不要照抄整句原稿，suggestion 不能为空。"
    )
    return system_prompt, prompt


def _extract_json_obj(raw: Any) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip(), flags=re.I | re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("大模型返回中未找到 JSON 对象")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("大模型返回的 JSON 不是对象")
    return obj


def _clamp_score(val: Any, fallback_val: float) -> float:
    try:
        if isinstance(val, str):
            m = re.search(r"-?\d+(?:\.\d+)?", val)
            val = m.group(0) if m else fallback_val
        v = float(val)
    except (TypeError, ValueError):
        v = fallback_val
    return max(0.0, min(100.0, v))


def parse_llm_score_response(raw: Any, objective: dict[str, Any]) -> dict[str, Any]:
    """解析并校验大模型评分 JSON：夹紧分数、锚定客观基线防幻觉、清洗越界句索引。"""
    obj = _extract_json_obj(raw)
    if "score" not in obj and "total_score" in obj:
        obj["score"] = obj["total_score"]
    baseline = float(objective.get("baseline_score") or 0.0)
    score = _clamp_score(obj.get("score"), baseline)
    # 防幻觉锚定：模型总分偏离客观基线不超过 ±MAX_LLM_SCORE_DELTA
    score = max(baseline - MAX_LLM_SCORE_DELTA, min(baseline + MAX_LLM_SCORE_DELTA, score))

    transcript_empty = int(objective.get("attempted_count") or 0) == 0
    if transcript_empty:
        score = min(12.0, score)

    raw_dims = obj.get("dimensions") if isinstance(obj.get("dimensions"), dict) else {}
    obj_cov = round(float(objective["coverage"]) * 100)
    obj_acc = round(float(objective["verbatim"]) * 100)
    obj_flu = round(float(objective["fluency"]) * 100)
    obj_ind = round(float(objective["independence"]) * 100)

    def _dim(key: str, alt_keys: tuple[str, ...], base: float) -> int:
        v: Any = raw_dims.get(key)
        if v is None:
            for ak in alt_keys:
                if ak in raw_dims:
                    v = raw_dims[ak]
                    break
        if v is None and key in obj and isinstance(obj[key], (int, float)):
            v = obj[key]
        dv = _clamp_score(v, base)
        # 单维度与客观分偏离限制在 35 分内，保持维度之间逻辑自洽
        dv = max(base - 35.0, min(base + 35.0, dv))
        return int(round(max(0.0, min(100.0, dv))))

    dimensions = {
        "coverage": _dim("coverage", ("completeness",), obj_cov),
        "accuracy": _dim("accuracy", ("precision",), obj_acc),
        "fluency": _dim("fluency", (), obj_flu),
        "independence": _dim("independence", ("independent",), obj_ind),
    }
    # 总分再与四维均值对齐一次（防止模型只改总分数值）
    dim_mean = sum(dimensions.values()) / 4.0
    if abs(score - dim_mean) > 20.0:
        score = max(dim_mean - 20.0, min(dim_mean + 20.0, score))
    score_int = int(round(max(0.0, min(100.0, score))))

    total_cues = int(objective.get("total_cues") or 0)

    def _parse_cue_idx(val: Any) -> Optional[int]:
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, (int, float)):
            iv = int(val)
        else:
            m = re.search(r"\d+", str(val))
            if not m:
                return None
            iv = int(m.group(0))
        return iv if 0 <= iv < total_cues else None

    problems: list[dict[str, Any]] = []
    raw_probs = obj.get("problems") if isinstance(obj.get("problems"), list) else []
    seen_prob_idx: set[int] = set()
    cue_map = {int(r["cue_index"]): r for r in (objective.get("cue_rows") or []) if isinstance(r, dict) and "cue_index" in r}
    # 只匹配“漏掉/没讲出/缺少……”之后紧跟的引号片段，避免误杀“只说了‘用户原话’”这类引用用户发言的诊断
    quote_miss_re = re.compile(r"(?:漏掉|漏了|遗漏|缺少|缺失|没讲出|没讲到|没说出|没背出|未讲到|未提及|未能讲到)\s*[“\"]([^”\"]{2,60})[”\"]")

    def _issue_is_hallucinated(ci: int, issue: str) -> bool:
        """核查模型声称“漏掉”的原稿片段是否其实已出现在用户这句转写里；或把整句已背全的误判为漏。"""
        if not cue_map:
            return False  # 无逐句数据（如纯解析单测）时不做内容过滤
        row = cue_map.get(ci)
        if row is None:
            return True
        if row.get("attempted"):
            cov = float(row.get("coverage") or 0.0)
            verb = float(row.get("verbatim") or 0.0)
            # 仅当“意思覆盖与字句吻合”双高（>=0.90 且 >=0.85）才视为已背全；意思对但字词错的批评仍应保留
            if cov >= 0.90 and verb >= 0.85:
                return True
            spoken = str(row.get("spoken") or "")
            if spoken.strip():
                for frag in quote_miss_re.findall(issue):
                    if len(normalize_text(frag)) >= 4 and lcs_ratio(frag, spoken) >= 0.85:
                        return True
        return False

    for item in raw_probs:
        if not isinstance(item, dict):
            continue
        ci = _parse_cue_idx(item.get("cue_index", item.get("index")))
        if ci is None or ci in seen_prob_idx:
            continue
        issue = str(item.get("issue") or item.get("problem") or "").strip()[:140]
        sug = str(item.get("suggestion") or item.get("advice") or "").strip()[:120]
        if not issue:
            continue
        row = cue_map.get(ci)
        if row is not None and not row.get("attempted"):
            # 整句没尝试：issue 与 suggestion 均基于本句给出，杜绝模型抄别句原稿，也避免要点硬切截断半个句子
            issue = "本句没有背出来（整句未完成）"
            sug = "这句还没开口，先通读两遍原稿理清意思先后顺序，再遮住文字尝试把整句背出来"
            problems.append({"cue_index": ci, "issue": issue, "suggestion": sug})
            seen_prob_idx.add(ci)
            if len(problems) >= 6:
                break
            continue
        elif _issue_is_hallucinated(ci, issue):
            continue
        # 若模型直接把原句/未命中要点短语裸贴成 issue（没有“漏/没/错”等诊断动词），包装成通顺诊断句
        if cue_map and row is not None and len(issue) <= 60:
            ref_text = str(row.get("text") or "")
            has_diag_verb = any(ch in issue for ch in ("漏", "没", "未", "缺", "少", "错", "卡", "忘", "不完整", "不熟"))
            if not has_diag_verb and ref_text and lcs_ratio(issue, ref_text) >= 0.62:
                frag_clean = re.sub(r"^是+", "", issue.strip(" ，。、：:；;“”\"")).strip()
                if len(frag_clean) >= 2:
                    issue = f"没有讲到「{frag_clean[:24]}」这部分内容"
        if not sug and cue_map and row is not None:
            sug = "结合意思线索先回忆核心意象，再对照原稿脱稿重背一遍"
        seen_prob_idx.add(ci)
        problems.append({"cue_index": ci, "issue": issue, "suggestion": sug})
        if len(problems) >= 6:
            break

    # 若模型漏列了客观明显薄弱句（或幻觉条目被过滤后为空），用真实转写未命中要点补齐
    if len(problems) < 2:
        weak = sorted(
            [r for r in (objective.get("cue_rows") or []) if r.get("attempted") and (r.get("coverage", 1) < 0.78 or r.get("max_dep_level", 0) >= 2)],
            key=lambda r: r.get("coverage", 1.0),
        )
        for r in weak:
            ci = int(r["cue_index"])
            if ci in seen_prob_idx:
                continue
            missed = r.get("missed_points") or []
            if missed:
                issue = f"要点没讲全：「{'、'.join(str(m)[:14] for m in missed[:2])}」没表达出来"
                sug = f"把「{str(missed[0])[:12]}」作为锚点，先对着意思说一遍再脱稿"
            elif r.get("max_dep_level", 0) >= 2:
                issue = f"意思基本记得，但卡壳后要看到「{r.get('max_stage_label') or '字词'}」提示才接得上"
                sug = "遮住提示只看句首默想整句，连续独立背出两遍即可"
            else:
                continue
            problems.append({"cue_index": ci, "issue": issue, "suggestion": sug})
            seen_prob_idx.add(ci)
            if len(problems) >= 5:
                break

    strengths: list[str] = []
    raw_st = obj.get("strengths") if isinstance(obj.get("strengths"), list) else []
    for s in raw_st:
        st = str(s or "").strip()[:120]
        if st and st not in strengths:
            strengths.append(st)
        if len(strengths) >= 4:
            break

    summary = str(obj.get("summary") or obj.get("overall_comment") or "").strip()[:260]
    if not summary:
        summary = build_rule_score(objective, use_llm_requested=False)["summary"]
    comp_ratio = float(objective.get("completion_ratio") or 0.0)
    if comp_ratio < 0.5 and any(kw in summary for kw in ("基本覆盖", "完整覆盖", "全部背出", "全部讲完")):
        summary += f"（客观补充：本次实际尝试 {objective.get('attempted_count', 0)}/{objective.get('total_cues', 0)} 句，完成度约 {int(round(comp_ratio * 100))}%。）"

    # 优先重背列表只包含经防幻觉核验仍成立的问题句（绝不把已背全的好句塞进去）
    model_pc: list[int] = []
    for v in (obj.get("priority_cues") if isinstance(obj.get("priority_cues"), list) else []):
        ci = _parse_cue_idx(v)
        if ci is not None and ci not in model_pc:
            model_pc.append(ci)
    problem_order = [p["cue_index"] for p in problems]
    priority_cues: list[int] = []
    for ci in model_pc:
        if ci in seen_prob_idx and ci not in priority_cues:
            priority_cues.append(ci)
    for ci in problem_order:
        if ci not in priority_cues:
            priority_cues.append(ci)
    priority_cues = priority_cues[:5]

    return {
        "score": score_int,
        "grade": grade_for_score(score_int),
        "summary": summary,
        "dimensions": dimensions,
        "strengths": strengths,
        "problems": problems,
        "priority_cues": priority_cues,
        "fallback": False,
        "fallback_reason": "",
    }


def build_priority_items(script: Any, priority_cues: list[int], problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cues = list(getattr(script, "cues", []) or [])
    prob_map = {int(p["cue_index"]): p for p in (problems or []) if isinstance(p, dict) and "cue_index" in p}
    items: list[dict[str, Any]] = []
    for ci in priority_cues:
        if 0 <= int(ci) < len(cues):
            pr = prob_map.get(int(ci), {})
            iss = pr.get("issue") or ""
            sug = pr.get("suggestion") or ""
            reason = iss + (f"；建议：{sug}" if sug else "")
            items.append({
                "cue_index": int(ci),
                "text": cues[int(ci)].text,
                "issue": iss or "建议重点复背这一句",
                "suggestion": sug or "对照原稿先记意思要点，再遮住文字完整背一遍",
                "reason": reason or iss,
            })
    return items


class ReciteScoreStore:
    """背诵评分记录本地持久化（JSON 原子写入，线程安全，最多保留 150 条）。"""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else Path(settings.data_dir) / "recite_scores.json"
        self._lock = threading.Lock()
        self._items: Optional[list[dict[str, Any]]] = None

    def _load(self) -> list[dict[str, Any]]:
        if self._items is not None:
            return self._items
        items: list[dict[str, Any]] = []
        try:
            if self.path.is_file():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    items = [x for x in data if isinstance(x, dict)]
        except Exception:
            items = []
        self._items = items[-150:]
        return self._items

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self._items[-150:], ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def save(self, report: dict[str, Any]) -> None:
        with self._lock:
            items = self._load()
            rid = report.get("report_id")
            items[:] = [x for x in items if x.get("report_id") != rid]
            items.append(report)
            self._items = items[-150:]
            try:
                self._flush()
            except Exception:
                pass

    def get(self, report_id: Optional[str] = None, session_id: Optional[str] = None,
            started_at: Optional[float] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            items = self._load()
            for it in reversed(items):
                if report_id and it.get("report_id") == report_id:
                    return it
                if session_id and it.get("session_id") == session_id:
                    if started_at is not None and float(it.get("started_at") or 0.0) != float(started_at):
                        continue
                    return it
        return None

    def list_reports(self, script_id: str = "", limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._load())
        items.reverse()
        out: list[dict[str, Any]] = []
        for it in items:
            if script_id and it.get("script_id") != script_id:
                continue
            out.append({
                "report_id": it.get("report_id"),
                "session_id": it.get("session_id"),
                "script_id": it.get("script_id"),
                "script_title": it.get("script_title"),
                "score": it.get("score"),
                "grade": it.get("grade"),
                "eval_mode": it.get("eval_mode"),
                "created_at": it.get("created_at"),
                "provider": it.get("provider"),
                "fallback": it.get("fallback"),
            })
            if len(out) >= limit:
                break
        return out

    def recent_history(self, script_id: str, limit: int = 5, exclude_session_id: str = "",
                       exclude_report_id: str = "") -> list[dict[str, Any]]:
        """按时间升序返回同一篇稿最近若干次的分数，便于展示“上次 → 本次”进步曲线。"""
        with self._lock:
            items = [
                x for x in self._load()
                if x.get("script_id") == script_id
                and (x.get("session_id") != exclude_session_id or x.get("report_id") == exclude_report_id)
                and (not exclude_report_id or x.get("report_id") != exclude_report_id)
            ]
        items.sort(key=lambda x: int(x.get("created_at") or 0))
        last = items[-max(1, limit):]
        return [
            {
                "report_id": x.get("report_id"),
                "score": x.get("score"),
                "grade": x.get("grade"),
                "created_at": x.get("created_at"),
            }
            for x in last
        ]


class ReciteScoreService:
    """背诵评分后台服务：预生成得分点、整篇结束触发大模型评分、持久化与状态查询。"""

    def __init__(self, llm: Any, semantic: Any = None, store: Optional[ReciteScoreStore] = None):
        self.llm = llm
        self.semantic = semantic
        self.store = store if store is not None else ReciteScoreStore()
        self.training_db: Any = None
        self.key_points_cache: dict[str, dict[int, list[str]]] = {}
        self._kp_inflight: dict[str, asyncio.Task] = {}
        self._by_session: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, str] = {}
        self._pending_round: dict[str, float] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._lock = threading.Lock()

    async def prepare_key_points_async(self, script: Any, force: bool = False) -> dict[int, list[str]]:
        """预生成得分要点缓存（后台调用；失败句自动回退规则要点，绝不阻塞主链路）。"""
        script_id = str(getattr(script, "id", "") or "")
        if not force and script_id in self.key_points_cache:
            return self.key_points_cache[script_id]
        if script_id and script_id in self._kp_inflight and not self._kp_inflight[script_id].done():
            return await self._kp_inflight[script_id]

        async def _build() -> dict[int, list[str]]:
            complete = getattr(self.llm, "complete", None)
            cues = list(getattr(script, "cues", []) or [])
            texts = [(int(c.index), c.text) for c in cues]
            result: dict[int, list[str]] = {}
            if callable(complete) and texts:
                sem = asyncio.Semaphore(2)

                async def _batch(b: list[tuple[int, str]]) -> dict[int, list[str]]:
                    sys_p, usr_p = build_key_points_prompt(b)
                    async with sem:
                        try:
                            from .structured_output import KEY_POINTS_JSON_SCHEMA, complete_with_schema
                            raw, _m, _p = await complete_with_schema(
                                self.llm, sys_p, usr_p,
                                schema=KEY_POINTS_JSON_SCHEMA,
                                timeout_s=24.0, temperature=0.2, max_tokens=800,
                            )
                        except Exception:
                            return {}
                    return parse_key_points_json(raw, b)

                batches = [texts[i:i + 8] for i in range(0, len(texts), 8)]
                for t in await asyncio.gather(*[_batch(b) for b in batches], return_exceptions=True):
                    if isinstance(t, dict):
                        result.update(t)
            # 缓存合并规则兜底，保证每一句都有确定要点可用
            return {i: (result.get(i) or extract_points_rule(src)) for i, src in texts}

        if not script_id:
            return await _build()
        task = asyncio.create_task(_build())
        self._kp_inflight[script_id] = task
        try:
            merged = await task
            self.key_points_cache[script_id] = merged
            return merged
        finally:
            if self._kp_inflight.get(script_id) is task:
                self._kp_inflight.pop(script_id, None)

    def get_key_points(self, script_id: str, cue_index: int, source_text: str) -> list[str]:
        cached = self.key_points_cache.get(script_id) or {}
        return cached.get(cue_index) or extract_points_rule(source_text)

    def session_status(self, session_id: str, started_at: Optional[float] = None) -> dict[str, Any]:
        target_round = float(started_at) if started_at is not None else None
        with self._lock:
            in_pending = session_id in self._pending
            pending_round = self._pending_round.get(session_id)
            pending_rid = self._pending.get(session_id)
            cached = self._by_session.get(session_id)

        def _wrap(report: dict[str, Any]) -> dict[str, Any]:
            rid = report.get("report_id")
            history = self.store.recent_history(
                str(report.get("script_id") or ""), limit=5, exclude_report_id=str(rid or "")
            )
            return {
                "status": "done", "session_id": session_id, "report_id": rid,
                "started_at": report.get("started_at"), "report": report, "history": history,
            }

        if cached is not None and (target_round is None or float(cached.get("started_at") or 0.0) == target_round):
            if not in_pending or target_round is not None or pending_round == float(cached.get("started_at") or 0.0):
                return _wrap(cached)

        if in_pending and (target_round is None or pending_round == target_round):
            return {"status": "pending", "session_id": session_id, "report_id": pending_rid, "started_at": pending_round}

        # 磁盘记录仅在精确匹配轮次（或未指定期望轮次）时返回，绝不拿上一轮分数冒充当前轮
        report = self.store.get(session_id=session_id, started_at=target_round)
        if report is not None and not (in_pending and pending_round == target_round):
            return _wrap(report)
        return {"status": "none", "session_id": session_id}

    def start_score(self, session: Any, push: Optional[Callable[[dict], Awaitable[None]]] = None,
                    force: bool = False) -> Optional[str]:
        """从 session 同步抓取快照并启动后台评分任务；同一轮（按 started_at）幂等，新一轮独立评分。"""
        snapshot = session.build_recite_snapshot()
        session_id = str(snapshot.get("session_id") or "")
        round_ts = float(snapshot.get("started_at") or 0.0)
        if not session_id:
            return None
        with self._lock:
            if not force:
                if session_id in self._pending and self._pending_round.get(session_id) == round_ts:
                    return self._pending.get(session_id)
                cached = self._by_session.get(session_id) or {}
                if float(cached.get("started_at") or 0.0) == round_ts and cached.get("report_id"):
                    return str(cached["report_id"])
            report_id = uuid.uuid4().hex[:12]
            self._pending[session_id] = report_id
            self._pending_round[session_id] = round_ts

        task = asyncio.create_task(self._run(snapshot, report_id, push))
        with self._lock:
            self._tasks[session_id] = task

        def _cleanup(_t: asyncio.Task) -> None:
            with self._lock:
                if self._tasks.get(session_id) is _t:
                    self._tasks.pop(session_id, None)

        task.add_done_callback(_cleanup)
        return report_id

    async def _safe_push(self, push: Optional[Callable[[dict], Awaitable[None]]], payload: dict) -> None:
        if push is None:
            return
        try:
            await push(payload)
        except Exception:
            pass

    async def _compute_objective_async(self, snapshot: dict[str, Any], llm_points: dict[int, list[str]]) -> dict[str, Any]:
        def _calc(use_semantic: Any) -> dict[str, Any]:
            return build_objective_report(
                snapshot["script"],
                snapshot["spoken_by_cue"],
                snapshot["cue_stats"],
                snapshot["touched_cues"],
                eval_mode=snapshot.get("eval_mode") or "key_points",
                semantic=use_semantic,
                llm_points=llm_points,
                script_lang=snapshot.get("script_lang") or "zh",
                stats_extra=snapshot.get("stats") or {},
            )

        # 有语义向量时走带向量的混合打分（限时保护，避免首次冷加载拖慢结算）
        if self.semantic is not None and snapshot["touched_cues"]:
            try:
                obj = await asyncio.wait_for(asyncio.to_thread(_calc, self.semantic), timeout=14.0)
                if obj.get("semantic_used"):
                    return obj
            except Exception:
                pass
        return await asyncio.to_thread(_calc, None)

    async def _run(self, snapshot: dict[str, Any], report_id: str,
                   push: Optional[Callable[[dict], Awaitable[None]]]) -> dict[str, Any]:
        session_id = str(snapshot.get("session_id") or "")
        script = snapshot["script"]
        try:
            await self._safe_push(push, {
                "type": "recite_score", "status": "pending",
                "session_id": session_id, "report_id": report_id,
                "started_at": float(snapshot.get("started_at") or 0.0),
            })

            script_id = str(snapshot.get("script_id") or "")
            if script_id and script_id not in self.key_points_cache and script_id in self._kp_inflight:
                # 预生成还在跑：最多给它 2.5 秒机会完成，避免高分质量因过早结束而用不上 LLM 要点
                try:
                    await asyncio.wait_for(asyncio.shield(self._kp_inflight[script_id]), timeout=2.5)
                except Exception:
                    pass
            llm_points = dict(self.key_points_cache.get(script_id) or snapshot.get("key_points") or {})
            objective = await self._compute_objective_async(snapshot, llm_points)
            objective_summary = {k: v for k, v in objective.items() if k != "cue_rows"}

            use_llm = bool(snapshot.get("use_llm", True))
            fallback_reason = ""
            llm_meta_model = ""
            llm_meta_provider = ""
            if use_llm:
                complete = getattr(self.llm, "complete", None)
                if not callable(complete):
                    fallback_reason = "当前未接入大模型 complete 接口"
                else:
                    sys_p, usr_p = build_llm_prompts(
                        script, snapshot.get("full_transcript") or "", objective, snapshot.get("duration_seconds") or 0.0
                    )
                    try:
                        from .structured_output import RECITE_SCORE_JSON_SCHEMA, complete_with_schema
                        schema_used_flag = False

                        def _mark(ok_flag: bool) -> None:
                            nonlocal schema_used_flag
                            schema_used_flag = bool(ok_flag)

                        raw, llm_meta_model, llm_meta_provider = await complete_with_schema(
                            self.llm, sys_p, usr_p,
                            schema=RECITE_SCORE_JSON_SCHEMA,
                            timeout_s=45.0, temperature=0.2, max_tokens=1300,
                            on_schema_used=_mark,
                        )
                        score_part = parse_llm_score_response(raw, objective)
                        if isinstance(score_part, dict):
                            score_part["json_schema_used"] = schema_used_flag
                    except Exception as exc:
                        score_part = build_rule_score(objective, reason=str(exc)[:180], use_llm_requested=True)
            else:
                score_part = build_rule_score(objective, use_llm_requested=False)

            if not score_part.get("fallback"):
                if use_llm:
                    llm_meta_provider = llm_meta_provider or "ollama"
                    score_part["provider"] = llm_meta_provider
                    score_part["model"] = llm_meta_model or getattr(self.llm, "ollama_model", "") or ""
                else:
                    score_part["provider"] = "rule"
                    score_part["model"] = ""

            priority_items = build_priority_items(script, score_part["priority_cues"], score_part["problems"])
            report = {
                "report_id": report_id,
                "session_id": session_id,
                "started_at": float(snapshot.get("started_at") or 0.0),
                "script_id": script_id,
                "script_title": getattr(script, "title", "") or "",
                "scene_mode": "recite",
                "status": "done",
                "eval_mode": snapshot.get("eval_mode") or "key_points",
                "created_at": int(time.time() * 1000),
                "duration_seconds": round(float(snapshot.get("duration_seconds") or 0.0), 1),
                "transcript_preview": (snapshot.get("full_transcript") or "")[:400],
                "transcript_chars": len(normalize_text(snapshot.get("full_transcript") or "")),
                "objective": objective_summary,
                "cue_details": objective["cue_rows"],
                "priority_items": priority_items,
                "stats": snapshot.get("stats") or {},
                **score_part,
            }
            round_ts = float(snapshot.get("started_at") or 0.0)
            # 先同步落盘 store，再发布到 _by_session 内存缓存：
            # 保证任何查询方看到 status == "done" 时，历史列表/持久化存储中必定能读到该报告（消除并发读竞态）
            try:
                self.store.save(report)
            except Exception:
                pass
            with self._lock:
                # 若用户极快开启了下一轮并触发评分，旧轮完成时不覆盖最新轮缓存指针
                if self._pending_round.get(session_id, round_ts) == round_ts:
                    self._by_session[session_id] = report
                    self._pending.pop(session_id, None)
            if self.training_db is not None:
                try:
                    await asyncio.to_thread(self.training_db.attach_recite_score, session_id, report)
                except Exception:
                    pass
            history = self.store.recent_history(script_id, limit=5, exclude_report_id=report_id)
            await self._safe_push(push, {
                "type": "recite_score", "status": "done",
                "session_id": session_id, "report_id": report_id,
                "started_at": round_ts,
                "report": report, "history": history,
            })
            return report
        except Exception as exc:
            round_ts = float(snapshot.get("started_at") or 0.0)
            with self._lock:
                if self._pending_round.get(session_id) == round_ts:
                    self._pending.pop(session_id, None)
            await self._safe_push(push, {
                "type": "recite_score", "status": "error",
                "session_id": session_id, "report_id": report_id,
                "started_at": round_ts,
                "message": f"评分任务异常：{exc}",
            })
            raise

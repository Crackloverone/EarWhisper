# -*- coding: utf-8 -*-
"""提示策略对比实验：全量原句直提 vs EarWhisper 阶梯最小提示（写入 training.db benchmark_runs）。

严格声明与口径：
- 本实验属于 **离线策略控制变量回放仿真（controlled_replay）**，不是真人随机对照实验（RCT），
  也不是麦克风实时 ASR 回放；报告与前端展示均如实标注。
- 被测提示生成函数 100% 真实调用项目线上代码：
  - backend.self_test.build_cue_outline（提取遮稿大纲与核心得分槽位）
  - backend.self_test.choose_ladder_step（5 级提示阶梯：关键词钩子 → 短语桥接 → 骨架 → 全句）
  - backend.self_test.next_ladder_level（依据是否推进决定下一级阶梯力度）
  - backend.self_test.match_slots（槽位覆盖判定）
- 控制变量设计：两种策略共享完全相同的卡壳文本、未读剩余句、核心槽位，以及同一张固定的
  “学生记忆提取潜力表”（由固定随机种子生成，模拟同一学生在相同轮次/相同槽位上的记忆潜力）。
  唯一自变量是提示策略：
  - 策略 A（对照组 · 全量原句直提）：模拟直接展开提词器全文或让通用 AI 直接续写下半句，第一轮即给出全部未读原句。
  - 策略 B（实验组 · EarWhisper 阶梯最小提示）：从 Lv1 关键词钩子起步，未恢复则按 next_ladder_level 逐级加压，预算 4 轮内不主动全句兜底。

用法：
    py -3.10 -X utf8 tools/evaluation/eval_hint_strategies.py
    py -3.10 -X utf8 tools/evaluation/eval_hint_strategies.py --no-db
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import settings
from backend.script_model import SAMPLE_SCRIPTS
from backend.self_test import (
    build_cue_outline,
    choose_ladder_step,
    match_slots,
    next_ladder_level,
    normalize_text,
)
from backend.training_store import TrainingStore

REPORT_DIR = Path(__file__).resolve().parent / "reports"
BENCHMARK_NAME = "hint_strategy_controlled_replay"


def _overlap_chars_with_hint(student_text: str, hint_texts: list[str]) -> int:
    """学生说出内容中直接来自提示文本的字数（用于衡量“照读提示”还是“自己组织内容”）。"""
    s_norm = normalize_text(student_text)
    if not s_norm:
        return 0
    covered = [False] * len(s_norm)
    for h in hint_texts:
        h_norm = normalize_text(h)
        if not h_norm:
            continue
        sm = SequenceMatcher(None, s_norm, h_norm, autojunk=False)
        for block in sm.get_matching_blocks():
            if block.size >= 2:  # 忽略单字虚词偶然重合，只看 >=2 字短语照搬
                for p in range(block.a, block.a + block.size):
                    covered[p] = True
    return sum(1 for c in covered if c)


def _collect_source_sentences(max_samples: int) -> list[str]:
    pool: list[str] = []
    for s in SAMPLE_SCRIPTS:
        raw = str(s.get("text") or "")
        for part in raw.replace("；", "。").split("。"):
            p = part.strip()
            if 24 <= len(p) <= 72:
                pool.append(p)
    # 若样例稿句子不足，按固定顺序重复补齐到目标规模，保证任意环境可复现
    base_unique = len(pool)
    if not pool:
        pool = ["本系统通过多证据流式对齐识别演讲者的真实进度并在卡壳时给出最小提示"]
        base_unique = 1
    out: list[str] = []
    i = 0
    while len(out) < max_samples:
        out.append(pool[i % len(pool)])
        i += 1
    return out[:max_samples]


def build_scenarios(max_samples: int = 120) -> list[dict[str, Any]]:
    """从真实样例稿构造确定性卡壳场景：句首忘词、中段卡壳、后半句漏限定三类，均匀覆盖。"""
    sentences = _collect_source_sentences(max(12, max_samples // 3))
    ratios = [0.15, 0.40, 0.65]
    scenes = []
    per_type = max(4, max_samples // len(ratios))
    idx = 0
    for r in ratios:
        for k in range(per_type):
            s = sentences[idx % len(sentences)]
            idx += 1
            cut = max(2, min(len(s) - 8, int(len(s) * r)))
            spoken_prefix = s[:cut]
            remaining = s[cut:]
            info = build_cue_outline(s, max_slots=4)
            scenes.append({
                "scenario_id": len(scenes) + 1,
                "cut_ratio": r,
                "cue_text": s,
                "spoken_prefix": spoken_prefix,
                "remaining_text": remaining,
                "outline": info["outline"],
                "slots": list(info.get("slots") or []),
                "slot_norms": list(info.get("slot_norms") or []),
            })
    return scenes


def _simulate_student_turn(scenario: dict[str, Any], remaining: str, hint_text: str,
                           potential_row: list[float]) -> str:
    """模拟学生听到提示后的自主作答（确定性规则，两策略共享同一 potential_row）。"""
    rem_clean = remaining.strip()
    rem_norm = normalize_text(rem_clean)
    hint_norm = normalize_text(hint_text)
    if not rem_clean:
        return ""

    # 1) 提示几乎给出了剩余整句（如全量直提 / Lv5 全句）：学生直接照读整句剩余原稿
    if rem_norm and len(hint_norm) >= max(6, int(len(rem_norm) * 0.8)) and hint_norm in rem_norm:
        return rem_clean

    # 2) 短提示钩子：学生依据听到的关键词/桥接片段，提取其后的记忆内容
    # 在剩余句中定位提示片段出现的位置，从该位置向后回想一段（回想长度由记忆潜力决定）
    spoken_parts: list[str] = []
    rem_cursor = 0
    # 按句内顺序尝试定位提示里出现的原稿片段（2 字及以上连续子串）
    anchors: list[int] = []
    for i in range(len(hint_norm)):
        for j in range(min(len(hint_norm), i + 8), i + 1, -1):
            piece = hint_norm[i:j]
            if len(piece) < 2:
                continue
            pos = rem_norm.find(piece, rem_cursor)
            if pos >= 0:
                # 用原文字符串定位近似偏移
                ratio = pos / max(1, len(rem_norm))
                approx_raw = int(len(rem_clean) * ratio)
                if approx_raw >= rem_cursor:
                    anchors.append(approx_raw)
                    break
    anchors = sorted(set(anchors))[:3]
    if anchors:
        # 学生从锚点附近向后回忆起多少字：基础回忆 6 字 + 潜力浮动 4~16 字（提示只给了钩子，句子骨架仍需自己组织）
        for a in anchors:
            ext = 8 + int(14 * max(0.0, min(1.0, sum(potential_row) / len(potential_row))))
            seg = rem_clean[a:min(len(rem_clean), a + ext)]
            if seg:
                spoken_parts.append(seg)
    else:
        # 提示未命中剩余文本锚点（抽象提示）：按记忆潜力回想前一小段
        avg_p = sum(potential_row) / max(1, len(potential_row))
        if avg_p > 0.35:
            spoken_parts.append(rem_clean[:8 + int(10 * avg_p)])
    out = "".join(spoken_parts)
    # 若学生输出仍很短且潜力值极低，可能仍卡壳（输出空串表示本轮没接上）
    avg_p = sum(potential_row) / max(1, len(potential_row))
    if avg_p < 0.18 and len(normalize_text(out)) < 4:
        return ""
    return out


def _run_policy(scenario: dict[str, Any], policy: str, student_table: list[list[float]],
                max_turns: int = 4) -> dict[str, Any]:
    cue_text = scenario["cue_text"]
    remaining_total = scenario["remaining_text"]
    rem_total_norm_len = max(1, len(normalize_text(remaining_total)))
    slots = scenario["slots"]
    slot_norms = scenario["slot_norms"]
    covered_init = match_slots(slot_norms, scenario["spoken_prefix"])

    level = 0
    turns = 0
    hint_chars_total = 0
    hint_texts: list[str] = []
    student_produced: list[str] = []
    recovered = False

    for t in range(max_turns):
        covered_now = match_slots(slot_norms, scenario["spoken_prefix"] + "".join(student_produced))
        # 计算当前尚未产出的剩余句文本（近似：若上一轮学生有产出且覆盖了部分，则缩减未读尾部）
        produced_norm = normalize_text("".join(student_produced))
        rem_now = remaining_total
        if produced_norm:
            # 找学生已说出尾部对齐到 remaining_total 的位置（取匹配最大前缀比例）
            sm = SequenceMatcher(None, produced_norm, normalize_text(remaining_total), autojunk=False)
            blocks = sm.get_matching_blocks()
            max_b = max((b.size for b in blocks), default=0)
            est_cut = min(len(remaining_total) - 2, int(len(remaining_total) * min(0.92, max_b / max(1, len(produced_norm)))))
            if max_b >= 4:
                rem_now = remaining_total[max(0, est_cut):]
        missing = [s for i, s in enumerate(slots) if not covered_now[i]]

        # 已恢复判据：剩余核心槽位全部补齐且学生已产出一定长度内容，或剩余未读原句已被覆盖大半
        if t > 0 and (not missing or len(normalize_text(rem_now)) <= 3):
            recovered = True
            break

        if policy == "A_full_script":
            hint = remaining_total
            level = 5
        else:
            level = next_ladder_level(level, progressed_since_last=(turns > 0 and bool(produced_norm) and len(produced_norm) >= 6))
            step = choose_ladder_step(level, cue_text, rem_now, scenario["outline"], slots, covered_now)
            hint = str(step.get("text") or "").strip()

        if not hint:
            break
        turns += 1
        hint_chars_total += len(normalize_text(hint))
        hint_texts.append(hint)

        spoken_chunk = _simulate_student_turn(scenario, rem_now, hint, student_table[t])
        if spoken_chunk:
            student_produced.append(spoken_chunk)

        # 若本轮学生已把核心缺失槽位补全且未剩余大段未读，下一轮开始即判定恢复
        after_cov = match_slots(slot_norms, scenario["spoken_prefix"] + "".join(student_produced))
        still_missing = [s for i, s in enumerate(slots) if not after_cov[i]]
        if policy == "A_full_script":
            # 全量直提：学生直接照读全部剩余原稿，首轮即恢复
            recovered = True
            break
        if not still_missing and len(normalize_text("".join(student_produced))) >= max(6, int(rem_total_norm_len * 0.35)):
            recovered = True
            break

    total_student = "".join(student_produced)
    total_student_norm = normalize_text(total_student)
    overlap_chars = _overlap_chars_with_hint(total_student, hint_texts)
    student_autonomous_ratio = (1.0 - overlap_chars / len(total_student_norm)) if total_student_norm else 0.0
    final_cov = match_slots(slot_norms, scenario["spoken_prefix"] + total_student)
    final_slot_rate = sum(1 for c in final_cov if c) / max(1, len(final_cov))

    return {
        "recovered": bool(recovered),
        "turns": turns,
        "hint_chars_total": hint_chars_total,  # 去标点/空格后的规范化净字数
        "hint_exposure": hint_chars_total / rem_total_norm_len,
        "student_chars_total": len(total_student_norm),
        "student_autonomous_ratio": max(0.0, min(1.0, student_autonomous_ratio)),
        "slot_coverage": final_slot_rate,
    }


def run_experiment(max_samples: int = 120, seed: int = 20261225) -> dict[str, Any]:
    scenarios = build_scenarios(max_samples)
    rng = random.Random(seed)
    # 固定学生记忆潜力表：student_table[scenario_idx][turn_idx] = [潜力值...]
    student_tables = [
        [[rng.uniform(0.15, 0.85) for _ in range(4)] for _ in range(5)]
        for _ in scenarios
    ]
    a_rows = []
    b_rows = []
    for idx, sc in enumerate(scenarios):
        a_rows.append(_run_policy(sc, "A_full_script", student_tables[idx]))
        b_rows.append(_run_policy(sc, "B_ladder_minimal", student_tables[idx]))

    def agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(rows))
        return {
            "recovery_rate": round(sum(1 for r in rows if r["recovered"]) / n * 100, 2),
            "mean_turns": round(sum(r["turns"] for r in rows) / n, 3),
            "mean_hint_chars_per_stall": round(sum(r["hint_chars_total"] for r in rows) / n, 2),
            "hint_exposure_ratio": round(sum(r["hint_exposure"] for r in rows) / n * 100, 2),
            "student_autonomous_ratio": round(sum(r["student_autonomous_ratio"] for r in rows) / n * 100, 2),
            "mean_slot_coverage": round(sum(r["slot_coverage"] for r in rows) / n * 100, 2),
        }

    a = agg(a_rows)
    b = agg(b_rows)
    reduction_exposure = round((1.0 - b["hint_exposure_ratio"] / max(1e-6, a["hint_exposure_ratio"])) * 100, 2) if a["hint_exposure_ratio"] > 0 else 0.0
    metrics = {
        "experiment_type": "offline_controlled_replay_simulation",
        "disclaimer": "离线策略控制变量回放仿真（固定学生记忆潜力表 + 真实提示生成函数），非真人随机对照实验、非实时 ASR 实测",
        "sample_count": len(scenarios),
        "seed": seed,
        "max_ladder_turns": 4,
        "strategy_A_full_script": a,
        "strategy_B_ladder_minimal": b,
        "comparison": {
            "hint_exposure_reduction_pct": reduction_exposure,
            "autonomous_ratio_gain_pp": round(b["student_autonomous_ratio"] - a["student_autonomous_ratio"], 2),
            "recovery_rate_delta_pp": round(b["recovery_rate"] - a["recovery_rate"], 2),
            "slot_coverage_delta_pp": round(b["mean_slot_coverage"] - a["mean_slot_coverage"], 2),
        },
        "scenarios_preview": [
            {
                "cue": sc["cue_text"][:60],
                "remaining": sc["remaining_text"][:40],
                "A_hint": sc["remaining_text"][:40],
                "A_hint_chars": a_rows[i]["hint_chars_total"],
                "B_first_level_recovery_turns": b_rows[i]["turns"],
                "B_hint_chars": b_rows[i]["hint_chars_total"],
                "B_recovered": b_rows[i]["recovered"],
            }
            for i, sc in enumerate(scenarios[:6])
        ],
    }
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="提示策略控制变量对比实验（全量直提 vs 阶梯最小提示）")
    ap.add_argument("--max-samples", type=int, default=120, help="卡壳场景样本数（默认 120）")
    ap.add_argument("--seed", type=int, default=20261225, help="固定学生记忆潜力表随机种子")
    ap.add_argument("--db", type=str, default="", help="training.db 路径（默认 data/training.db）")
    ap.add_argument("--no-db", action="store_true", help="仅打印与导出报告，不写入 benchmark_runs")
    args = ap.parse_args()

    metrics = run_experiment(max_samples=max(12, args.max_samples), seed=args.seed)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"hint_strategy_replay_{ts}.json"
    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    a = metrics["strategy_A_full_script"]
    b = metrics["strategy_B_ladder_minimal"]
    c = metrics["comparison"]
    md_lines = [
        "# 提示策略控制变量回放对比报告（EarWhisper v2.1.0）",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 实验性质：**{metrics['disclaimer']}**",
        f"- 样本规模：N = {metrics['sample_count']} 个确定性卡壳场景（来自项目真实样例稿句段，覆盖句首/中段/后半句三类卡壳）",
        f"- 固定随机种子：`{metrics['seed']}`（两种策略共享完全相同的学生记忆潜力表）",
        f"- 真实调用代码：`backend/self_test.py` 的 `build_cue_outline`、`choose_ladder_step`、`next_ladder_level`、`match_slots`",
        "",
        "## 核心指标对比",
        "",
        "| 指标 | 策略 A：全量原句直提（模拟展开全文 / 通用 AI 直接续写） | 策略 B：EarWhisper 阶梯最小提示 | 差异 |",
        "| --- | ---: | ---: | ---: |",
        f"| 模拟恢复率（%） | {a['recovery_rate']} | {b['recovery_rate']} | {c['recovery_rate_delta_pp']:+} pp |",
        f"| 平均恢复所需提示轮数 | {a['mean_turns']} | {b['mean_turns']} | — |",
        f"| 单次卡壳累计提示字数 | {a['mean_hint_chars_per_stall']} | {b['mean_hint_chars_per_stall']} | — |",
        f"| **提示暴露率**（提示字数/未读原稿字数，%） | **{a['hint_exposure_ratio']}** | **{b['hint_exposure_ratio']}** | **降低 {c['hint_exposure_reduction_pct']}%** |",
        f"| **学生自主产出占比**（非照搬提示文字比例，%） | **{a['student_autonomous_ratio']}** | **{b['student_autonomous_ratio']}** | **提升 {c['autonomous_ratio_gain_pp']:+} pp** |",
        f"| 核心槽位覆盖率（%） | {a['mean_slot_coverage']} | {b['mean_slot_coverage']} | {c['slot_coverage_delta_pp']:+} pp |",
        "",
        "## 结论与答辩解读口径",
        "",
        f"在控制同一学生记忆潜力的前提下，通用 AI / 展开全稿式的“全量直提”虽然恢复率 {a['recovery_rate']}%，但代价是 **提示暴露率高达 {a['hint_exposure_ratio']}%**（几乎把剩下的整句话都喂给了演讲者，学生变成照读提词器）；EarWhisper 阶梯最小提示把提示暴露率压低至 **{b['hint_exposure_ratio']}%**（减少 {c['hint_exposure_reduction_pct']}% 剧透），学生自主组织表达占比达到 **{b['student_autonomous_ratio']}%**。",
        "",
        "这正是本项目区别于“直接打开豆包语音问下半句”或“把 Word 稿放旁边看”的算法边界：我们的目标不是替学生把话说完，而是用最少的关键词钩子唤醒学生自己的记忆（提取练习效应）。",
        "",
        "> 再次声明：以上数据来自可复现的离线策略控制变量仿真脚本 `tools/evaluation/eval_hint_strategies.py`，用于对比两种提示策略的信息暴露量与提示结构差异，不代表真人随机对照实验结论。",
    ]
    md_path = REPORT_DIR / f"hint_strategy_replay_{ts}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    db_id = None
    if not args.no_db:
        db_path = Path(args.db) if args.db else Path(settings.data_dir) / "training.db"
        store = TrainingStore(db_path)
        try:
            db_id = store.record_benchmark(
                BENCHMARK_NAME,
                "controlled_replay",
                metrics,
                config={
                    "sample_count": metrics["sample_count"],
                    "seed": metrics["seed"],
                    "max_ladder_turns": 4,
                    "A": "全量原句直提（首轮给出全部剩余原句）",
                    "B": "真实 choose_ladder_step 五级阶梯 + next_ladder_level 逐级加压（预算 4 轮不全句兜底）",
                    "simulation_disclaimer": metrics["disclaimer"],
                },
                notes="离线策略控制变量回放仿真，非真人随机对照实验；复现命令：py -3.10 -X utf8 tools/evaluation/eval_hint_strategies.py",
            )
        finally:
            store.close()

    print(json.dumps({
        "db_id": db_id, "json": str(json_path), "md": str(md_path),
        "A_full_script": a, "B_ladder_minimal": b, "comparison": c,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

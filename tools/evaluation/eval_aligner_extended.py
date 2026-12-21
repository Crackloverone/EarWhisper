# -*- coding: utf-8 -*-
"""对齐器独立扩展评测集（Round 4.1 任务七）。

与开发调参集（eval_aligner.py 的 4 篇示例稿）严格分离：
本集使用种子随机生成的独立讲稿（每篇 cue 内容唯一、结构受控），
覆盖 7 类 × 20 例，统计跳段位置命中/事件 Precision/Recall/F1、
漏字误跳率、重复句误跳率、偏移 mean/P95。

口径说明（2026-12-18 修正）：事件正类为 label=="skip"；TP=期望跳段且 label=="skip"
且位置命中；FN=期望跳段中非 TP；FP=对照类中输出 label=="skip"。
位置命中率单独报告，不与 P/R/F1 混算。（原实现把 "label!=skip 且位置未命中" 才计 FN，
导致 short/long_skip 中"位置命中但标签为 forward"的样本既不算 TP 也不算 FN，
出现 P=1.0、R=0.85、F1=1.0 的自相矛盾结果。）

用法: python eval_aligner_extended.py --seed 2024 --cases 20
输出: benchmarks/results/aligner_extended.json
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__import__("os").environ.get("EAR_WHISPER_ROOT", str(HERE.parents[1])))
sys.path.insert(0, str(ROOT))

from backend.aligner import ScriptAligner
from backend.script_model import build_script, normalize_text

OUT = HERE.parents[1] / "benchmarks" / "results" / "aligner_extended.json"

_POOL_A = ["数据一致性", "模型推理", "系统架构", "实时链路", "端到端评估", "上下文增强",
           "时序对齐", "缓存策略", "降级路径", "声学特征", "多说话人", "反馈闭环"]
_POOL_B = ["需要重点讨论", "已经验证", "存在风险", "计划优化", "完成实现", "待进一步测试",
           "初步完成", "需要权衡", "保持现状", "重新设计", "通过实验确认", "记录在案"]


def gen_script(rng, n_cues=9):
    """生成独立讲稿：每句唯一（含序号），长度受控 8–30 字。"""
    a = rng.sample(_POOL_A, n_cues)
    b = rng.sample(_POOL_B, n_cues)
    lines = []
    for i in range(n_cues):
        pad = "此外" * rng.randint(0, 3)
        lines.append(f"第{i + 1}部分讨论{a[i]}{pad}{b[i]}")
    return build_script("\n\n".join(lines), title="扩展评测", source="custom")


def gen_script_distinct(rng, n_cues=9):
    """词汇唯一稿本：每句从大字符池不放回采样，句间无共享词汇。"""
    pool = [chr(c) for c in range(0x4E00, 0x4E00 + 400)]   # CJK 常用区段
    rng.shuffle(pool)
    lines = []
    idx = 0
    for i in range(n_cues):
        length = rng.randint(8, 30)
        chars = "".join(pool[idx: idx + length])
        idx += length
        lines.append(f"段落{i + 1}：" + chars)
    return build_script("\n\n".join(lines), title="扩展评测", source="custom")


def speak(a, script, n):
    acc = ""
    for cue in script.cues[:n]:
        acc = normalize_text(acc + cue.norm)
        a.update(acc)
    return acc


def run_case(rng, category, script):
    """返回结果字典；ground_truth_jump: 是否期望跳段事件（skip）。"""
    a = ScriptAligner(script)
    acc = ""
    res = {"category": category, "trajectory": [], "label": None, "pos": 0,
           "offset": None, "expect_jump": False, "target_cue": None}
    k = rng.randint(1, len(script.cues) - 4)
    if category == "short_skip":
        acc = speak(a, script, k)
        target = k + 1
        r = a.update(normalize_text(acc + script.cues[target].norm))
        res.update({"expect_jump": True, "target_cue": target})
    elif category == "long_skip":
        acc = speak(a, script, k)
        target = k + 1
        r = a.update(normalize_text(acc + script.cues[target].norm))
        res.update({"expect_jump": True, "target_cue": target})
    elif category == "multi_skip":
        acc = speak(a, script, k)
        target = k + 3
        r = a.update(normalize_text(acc + script.cues[target].norm))
        res.update({"expect_jump": True, "target_cue": target})
    elif category == "omission":
        acc = speak(a, script, k)
        cue = script.cues[k]
        seg = normalize_text(cue.norm[:-3])          # 句尾漏 3 字
        r = a.update(normalize_text(acc + seg))
        res.update({"target_cue": k, "expect_jump": False})
    elif category == "paraphrase":
        acc = speak(a, script, k)
        cue = script.cues[k]
        head = cue.norm[: max(4, len(cue.norm) - 6)]
        seg = normalize_text(head + "换一种说法来讲")
        r = a.update(normalize_text(acc + seg))
        res.update({"target_cue": k, "expect_jump": False})
    elif category == "duplicate":
        acc = speak(a, script, k)
        r = a.update(normalize_text(acc + script.cues[k - 1].norm))   # 重讲同句
        res.update({"target_cue": k - 1, "expect_jump": False})
    elif category == "respeak_prev":
        acc = speak(a, script, k + 1)
        nxt = script.cues[k + 1]
        acc = normalize_text(acc + nxt.norm[:8])
        a.update(acc)                                # 讲进下一句中途
        r = a.update(normalize_text(acc + script.cues[k].norm))       # 重讲上一句
        res.update({"target_cue": k, "expect_jump": False})
    else:
        raise ValueError(category)

    res["label"] = r.jump
    res["pos"] = r.pos
    res["trajectory"].append(r.pos)
    if res.get("target_cue") is not None:
        target = script.cues[res["target_cue"]]
        res["offset"] = abs(r.pos - target.char_end)
        # 命中口径：跳段/重讲按"落在目标边界"；漏字/改写/重复按"留在目标句内"
        if category in ("omission", "paraphrase", "duplicate"):
            res["pos_hit"] = target.char_start <= r.pos <= target.char_end
        else:
            res["pos_hit"] = res["offset"] <= 2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--out", type=str, default=str(OUT))
    args = ap.parse_args()
    out_path = Path(args.out)
    rng = random.Random(args.seed)

    categories = ["short_skip", "long_skip", "multi_skip", "omission",
                  "paraphrase", "duplicate", "respeak_prev"]
    report = {"seed": args.seed, "cases_per_category": args.cases, "variants": {}}
    for variant, gen in (("overlap_vocab", gen_script), ("distinct_vocab", gen_script_distinct)):
        vrep = {"categories": {}}
        for cat in categories:
            rows = []
            for _ in range(args.cases):
                script = gen(rng)
                rows.append(run_case(rng, cat, script))
            # ---- 统计口径（Round 4 统计口径修正，2026-12-18）----
            # 事件正类 = 该例输出 label == "skip"（跳段事件）
            #   期望跳段（short/long/multi_skip）：
            #     TP = 期望跳段 且 label=="skip" 且位置命中目标边界（pos_hit）
            #     FN = 期望跳段 - TP（无论 label 是 forward 还是位置未命中，均算漏检）
            #   对照类（omission/paraphrase/duplicate/respeak_prev）：
            #     FP = 不应跳段却输出 label=="skip"（误跳事件）
            #   P = TP/(TP+FP)，R = TP/(TP+FN)，F1 = 2TP/(2TP+FP+FN)
            # 位置命中率（position_hit）单独统计，不与事件 P/R/F1 混用。
            exp = [r for r in rows if r["expect_jump"]]
            ctl = [r for r in rows if not r["expect_jump"]]
            tp = sum(1 for r in exp if r["label"] == "skip" and r.get("pos_hit"))
            fn = len(exp) - tp
            fp_evt = sum(1 for r in ctl if r["label"] == "skip")
            pos_hits = sum(1 for r in rows if r.get("pos_hit"))
            offsets = [r["offset"] for r in rows if r.get("offset") is not None]
            denom_p = tp + fp_evt
            vrep["categories"][cat] = {
                "position_hit": f"{pos_hits}/{len(rows)}",
                "offset_mean": round(statistics.mean(offsets), 2) if offsets else None,
                "offset_p95": round(sorted(offsets)[int(len(offsets) * 0.95) - 1], 2) if offsets else None,
                "jump_tp": tp if exp else None,
                "jump_fn": fn if exp else None,
                "jump_fp": fp_evt if exp else None,
                "jump_precision": (round(tp / denom_p, 4) if denom_p > 0 else None) if exp else None,
                "jump_recall": round(tp / len(exp), 4) if exp else None,
                "jump_f1": (round(2 * tp / (2 * tp + fp_evt + fn), 4)
                            if (2 * tp + fp_evt + fn) > 0 else None) if exp else None,
                "false_jump_rate": round(fp_evt / len(ctl), 4) if ctl else None,
                "label_dist": {lbl: sum(1 for r in rows if r["label"] == lbl)
                               for lbl in ("skip", "restart", "forward", None)},
                "rows": rows,
            }
        report["variants"][variant] = vrep
        print(f"\n=== {variant} ===")
        for cat in categories:
            c = vrep["categories"][cat]
            print(f"{cat:<12} 位置 {c['position_hit']:<7} 偏移 {c['offset_mean']}/{c['offset_p95']}  "
                  f"P/R/F1 {c['jump_precision']}/{c['jump_recall']}/{c['jump_f1']}  误跳 {c['false_jump_rate']}  "
                  f"标签 {c['label_dist']}")
        def _pos_rate(cat_name):
            rs = vrep["categories"][cat_name]["rows"]
            return round(sum(1 for r in rs if r.get("pos_hit")) / len(rs), 4) if rs else None

        vrep["summary"] = {
            "omission_false_jump": vrep["categories"]["omission"]["false_jump_rate"],
            "duplicate_false_jump": vrep["categories"]["duplicate"]["false_jump_rate"],
            "duplicate_position_hold": _pos_rate("duplicate"),
            "respeak_restart_recall": round(
                sum(1 for r in vrep["categories"]["respeak_prev"]["rows"] if r["label"] == "restart")
                / args.cases, 4),
            "respeak_position_hit": _pos_rate("respeak_prev"),
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for variant, vrep in report["variants"].items():
        s = vrep["summary"]
        print(f"\n[{variant}] 汇总: 漏字误跳率={s['omission_false_jump']}  "
              f"重复句误跳率={s['duplicate_false_jump']}  重讲召回={s['respeak_restart_recall']}")
    print(f"结果: {out_path}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""EarWhisper 对齐器定位精度评测（文本级合成扰动，离线可运行，不依赖模型/音频）。

协议：模拟真实链路"逐句喂入带扰动的转写"，期望光标落在该句 char_end 附近。
扰动类型：同音字替换 / 漏字 / 语气词插入 / 三者混合 / 改写 / 跳段 / 重讲 / 重复句。
A/B：pinyin_enabled 开关（monkeypatch backend.aligner.pinyin_of）量化拼音容错增益。

用法:
    python eval_aligner.py [--seed 42]
输出: eval_out/aligner_eval.json + 控制台摘要
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("EAR_WHISPER_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT))

import backend.aligner as aligner_mod
from backend.aligner import ScriptAligner
from backend.script_model import SAMPLE_SCRIPTS, build_script, normalize_text

OUT = HERE.parents[1] / "benchmarks" / "results" / "aligner_eval.json"

_FALLBACK_HOMO = {
    "视": "是", "是": "事", "在": "再", "再": "在", "的": "得", "时": "实",
    "讲": "奖", "提": "题", "题": "提", "听": "厅", "到": "道", "道": "到",
    "新": "心", "心": "新", "报": "抱", "告": "高", "研": "烟", "统": "通",
    "系": "习", "部": "步", "分": "份",
}


def _py_of(ch):
    try:
        from pypinyin import Style, lazy_pinyin
        r = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
        return r[0] if r else ""
    except Exception:
        return ""


def make_homophone_map(scripts, rng):
    """由稿本自身字符构建同音映射（确定性；pypinyin 缺失时用固定映射）。"""
    chars = sorted({c for s in scripts for t in s.cues for c in t.norm if "\u4e00" <= c <= "\u9fff"})
    by_py = {}
    for ch in chars:
        p = _py_of(ch)
        if p:
            by_py.setdefault(p, []).append(ch)
    mapping = {}
    for p, cs in by_py.items():
        if len(cs) >= 2:
            for i, ch in enumerate(cs):
                mapping[ch] = cs[(i + 1) % len(cs)]
    if not mapping:
        mapping = dict(_FALLBACK_HOMO)
    return mapping


def perturb(text, homo_map, rng, p_homo=0.15, p_del=0.05, p_fill=0.07):
    """同音替换 + 漏字 + 语气词插入（只作用于可替换的字）。"""
    fillers = ["嗯", "那个", "就是", "啊"]
    out = []
    for ch in text:
        r = rng.random()
        if ch in homo_map and r < p_homo:
            out.append(homo_map[ch])
        elif r < p_homo + p_del and ch not in (" ",):
            continue  # 漏字
        else:
            out.append(ch)
        if rng.random() < p_fill:
            out.append(fillers[rng.randrange(len(fillers))])
    return normalize_text("".join(out))


def build_all_scripts():
    return [build_script(s["text"], title=s["title"], scene=s["scene"],
                         source="sample", script_id=s["id"]) for s in SAMPLE_SCRIPTS]


def run_sequential(script, homo_map, rng, p_homo, p_del, p_fill):
    """逐句喂入：前缀保持干净，当前句扰动。返回 (cue_acc, offsets)。"""
    a = ScriptAligner(script)
    acc = ""
    cue_acc = 0
    offsets = []
    rows = []
    for i, cue in enumerate(script.cues):
        seg = perturb(cue.norm, homo_map, rng, p_homo, p_del, p_fill)
        acc = normalize_text(acc + seg)
        r = a.update(acc)
        # 边界感知：pos 落在 [char_start, char_end] 即算定位正确
        # （pos == char_end 时 cue_index_at 按约定返回下一句，不判错）
        ok = cue.char_start <= r.pos <= cue.char_end and r.cue_index in (i, i + 1)
        cue_acc += int(ok)
        offsets.append(abs(r.pos - cue.char_end))
        rows.append({"cue": i, "expected_end": cue.char_end, "pos": r.pos,
                     "cue_ok": ok, "jump": r.jump, "confidence": r.confidence})
    return cue_acc / len(script.cues), offsets, rows


def run_jump(script, k=2, j=2):
    """讲完前 k+1 句后直接讲第 k+j 句（真实链路：已提交前缀 + 当前句混合文本）。
    成功标准（按位置）：光标落在目标句 char_end 附近；另记录标签是否 skip。"""
    a = ScriptAligner(script)
    acc = ""
    for cue in script.cues[: k + 1]:
        acc = normalize_text(acc + cue.norm)
        a.update(acc)
    before = a.pos
    acc = normalize_text(acc + script.cues[k + j].norm)
    r = a.update(acc)
    target = script.cues[k + j]
    pos_ok = abs(r.pos - target.char_end) <= 4 and r.cue_index in (k + j, k + j + 1)
    return {"jump": r.jump, "pos_ok": pos_ok, "label_skip": r.jump == "skip",
            "from_pos": before, "to_pos": r.pos, "cue": r.cue_index, "expected_cue": k + j}


def run_restart(script, k=3):
    """真实缺陷场景（第三轮修正后的几何）：讲完第 k 句并讲进第 k+1 句中途后，
    回头完整重讲第 k 句（"上一句"）。成功标准（按位置）：光标回退到第 k 句句末附近。
    注：二轮评测曾以"站在句边界重讲 k-1"作为样本——那是重讲 2 句前的历史句，
    按设计应被拒绝，不构成重讲缺陷场景。"""
    a = ScriptAligner(script)
    acc = ""
    for cue in script.cues[: k + 1]:
        acc = normalize_text(acc + cue.norm)
        a.update(acc)
    nxt = script.cues[k + 1] if k + 1 < len(script.cues) else None
    if nxt is None:
        return {"jump": None, "pos_back": False, "label_restart": False,
                "from_pos": a.pos, "to_pos": a.pos, "cue": a.cue_index}
    acc = normalize_text(acc + nxt.norm[:8])
    a.update(acc)                        # 讲进下一句中途
    before = a.pos
    acc = normalize_text(acc + script.cues[k].norm)
    r = a.update(acc)
    target_end = script.cues[k].char_end
    return {"jump": r.jump, "pos_back": abs(r.pos - target_end) <= 2 and r.pos < before,
            "label_restart": r.jump == "restart",
            "from_pos": before, "to_pos": r.pos, "cue": r.cue_index}


def run_far_back_guard(script, k=3):
    """对照样本：重讲隔 2 句以上的历史句，按设计不得回退（防误回退守卫）。"""
    a = ScriptAligner(script)
    acc = ""
    for cue in script.cues[: k + 2]:
        acc = normalize_text(acc + cue.norm)
        a.update(acc)
    before = a.pos
    r = a.update(normalize_text(acc + script.cues[k - 1].norm))
    return {"guard_ok": r.pos == before and r.jump is None,
            "from_pos": before, "to_pos": r.pos, "jump": r.jump}


def run_duplicate(script, k=2):
    """把第 k 句原文重复讲一遍 → 期望不发生远跳。"""
    a = ScriptAligner(script)
    acc = ""
    for cue in script.cues[: k + 1]:
        acc = normalize_text(acc + cue.norm)
        a.update(acc)
    before = a.pos
    acc = normalize_text(acc + script.cues[k].norm)
    r = a.update(acc)
    delta = abs(r.pos - before)
    return {"jump": r.jump, "dup_ok": r.jump is None and delta <= 8,
            "from_pos": before, "to_pos": r.pos, "delta": delta}


_PARAPHRASES = {
    # (script_id, cue_index) -> 改写文本（模拟现场换说法）
    ("sample-defense", 2): "我先给大家还原一个画面汇报到一半突然大脑一片空白",
    ("sample-defense", 4): "现在的提词器得盯着屏幕看眼神会飘而且语音助手不知道你讲到第几行",
    ("sample-wedding", 2): "我和新郎认识十二年从同桌到室友再到当伴郎",
    ("sample-interview", 1): "我本科学计算机主要方向是语音识别和前端",
    ("sample-report", 2): "方案就是三个关键词实时听模糊对齐卡顿才提示",
}


def run_paraphrase(script, cue_idx, alt):
    a = ScriptAligner(script)
    acc = ""
    for cue in script.cues[:cue_idx]:
        acc = normalize_text(acc + cue.norm)
        a.update(acc)
    acc = normalize_text(acc + alt)
    r = a.update(acc)
    cue = script.cues[cue_idx]
    ok = r.pos >= cue.char_start and r.cue_index >= cue_idx
    return {"paraphrase_ok": ok, "cue": r.cue_index, "expected_cue": cue_idx,
            "pos": r.pos, "span": [cue.char_start, cue.char_end], "jump": r.jump}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    scripts = build_all_scripts()
    homo_map = make_homophone_map(scripts, rng)
    print(f"homophone map: {len(homo_map)} 对 (e.g. {list(homo_map.items())[:5]})")

    report = {"seed": args.seed, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "homophone_pairs": len(homo_map), "runs": []}

    def scenario(kind, p_homo, p_del, p_fill, pinyin_on, n_scripts=4):
        cue_accs, all_offsets, rows = [], [], []
        for s in scripts[:n_scripts]:
            orig = aligner_mod.pinyin_of
            if not pinyin_on:
                aligner_mod.pinyin_of = lambda c: ""  # 模拟 pypinyin 缺失
            try:
                acc, offs, rr = run_sequential(s, homo_map, rng, p_homo, p_del, p_fill)
            finally:
                aligner_mod.pinyin_of = orig
            cue_accs.append(acc)
            all_offsets.extend(offs)
            rows.append({"script": s.id, "cue_acc": round(acc, 4), "rows": rr})
        return {
            "kind": kind, "pinyin": pinyin_on, "p_homo": p_homo, "p_del": p_del, "p_fill": p_fill,
            "cue_accuracy": round(statistics.mean(cue_accs), 4),
            "offset_mean": round(statistics.mean(all_offsets), 2),
            "offset_p95": round(sorted(all_offsets)[int(len(all_offsets) * 0.95) - 1], 2),
            "scripts": rows,
        }

    for pinyin_on in (False, True):
        report["runs"].append(scenario("clean", 0.0, 0.0, 0.0, pinyin_on))
        report["runs"].append(scenario("homophone", 0.15, 0.0, 0.0, pinyin_on))
        report["runs"].append(scenario("homophone_hard", 0.30, 0.0, 0.0, pinyin_on))
        report["runs"].append(scenario("deletion", 0.0, 0.06, 0.0, pinyin_on))
        report["runs"].append(scenario("filler", 0.0, 0.0, 0.08, pinyin_on))
        report["runs"].append(scenario("combined", 0.12, 0.04, 0.05, pinyin_on))

    # 跳段/重讲/重复句/改写（拼音开，每个脚本一组）
    jumps, restarts, far_backs, dups, paras = [], [], [], [], []
    for s in scripts:
        jumps.append(run_jump(s, 2, 2))
        jumps.append(run_jump(s, 2, 5))
        restarts.append(run_restart(s, 3))
        far_backs.append(run_far_back_guard(s, 3))
        dups.append(run_duplicate(s, 2))
    for (sid, ci), alt in _PARAPHRASES.items():
        s = next(x for x in scripts if x.id == sid)
        paras.append(run_paraphrase(s, ci, alt))
    report["jump"] = {"pos_ok": sum(r["pos_ok"] for r in jumps), "label_skip": sum(r["label_skip"] for r in jumps),
                      "total": len(jumps), "rows": jumps}
    report["restart"] = {"pos_back": sum(r["pos_back"] for r in restarts), "label_restart": sum(r["label_restart"] for r in restarts),
                         "total": len(restarts), "rows": restarts}
    report["far_back_guard"] = {"guard_ok": sum(r["guard_ok"] for r in far_backs), "total": len(far_backs), "rows": far_backs}
    report["duplicate"] = {"ok": sum(r["dup_ok"] for r in dups), "total": len(dups), "rows": dups}
    report["paraphrase"] = {"ok": sum(r["paraphrase_ok"] for r in paras), "total": len(paras), "rows": paras}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 场景汇总（cue 定位准确率 / 平均偏移字符 / P95）===")
    for r in report["runs"]:
        py = "拼音开" if r["pinyin"] else "拼音关"
        print(f"{r['kind']:<10} {py}: cue_acc={r['cue_accuracy']:.3f}  "
              f"offset_mean={r['offset_mean']:.1f}  offset_p95={r['offset_p95']:.1f}")
    print(f"\n跳段: 位置命中 {report['jump']['pos_ok']}/{report['jump']['total']} (标签skip {report['jump']['label_skip']}/{report['jump']['total']})  "
          f"重讲回退: 位置回退 {report['restart']['pos_back']}/{report['restart']['total']} (标签restart {report['restart']['label_restart']}/{report['restart']['total']})  "
          f"隔2句回退守卫: {report['far_back_guard']['guard_ok']}/{report['far_back_guard']['total']}  "
          f"重复句不跳: {report['duplicate']['ok']}/{report['duplicate']['total']}  改写保持进度: {report['paraphrase']['ok']}/{report['paraphrase']['total']}")
    print(f"详细结果: {OUT}")


if __name__ == "__main__":
    main()

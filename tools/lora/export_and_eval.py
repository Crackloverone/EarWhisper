"""把 0.5B 基座与 LoRA 合并模型导入 Ollama，并在严格留出集上做对比评测。

对比三组模型：
- earwhisper-05b-base（未微调 0.5B 基座，检验微调本身增益）
- earwhisper-lora（LoRA 合并后 0.5B）
- qwen2.5:3b（项目原默认基线模型，同现场同机重测）
评测口径复用生产 `LLMService.prepare_condensed_hints` 与 `build_condensed_hint` 校验：
覆盖率 = 通过护栏的句子数 / 总句数，压缩率 = 关键词规范化长度 / 原句规范化长度。
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.brain_coach import compose_brain_card, rule_brain_card
from backend.config import settings
from backend.llm import LLMService
from backend.script_model import SAMPLE_SCRIPTS, build_script
from tools.evaluation.benchmark import build_scripts

REPORTS_DIR = ROOT / "tools" / "evaluation" / "reports"
MERGED_DIR = ROOT / "models" / "lora_merged_05b"
BASE_DIR = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
TMP_MODELFILES = Path(__file__).resolve().parent / "dataset" / "modelfiles"

def create_ollama_model(name: str, hf_dir: Path) -> dict[str, Any]:
    TMP_MODELFILES.mkdir(parents=True, exist_ok=True)
    mf = TMP_MODELFILES / f"Modelfile.{name}"
    # 不覆盖 TEMPLATE：Ollama 使用 HF chat_template.jinja 嵌入的 Qwen2.5 原生对话模板，
    # 保证 .Messages 正确渲染 system/user（自定义 {{ .User }} 在 /api/chat 下为空）。
    base_tpl = BASE_DIR / "chat_template.jinja"
    if base_tpl.is_file() and not (hf_dir / "chat_template.jinja").is_file():
        (hf_dir / "chat_template.jinja").write_bytes(base_tpl.read_bytes())
    content = f'FROM "{hf_dir.resolve().as_posix()}"\nPARAMETER temperature 0.2\n'
    mf.write_text(content, encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(["ollama", "create", name, "-f", str(mf)], capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        # 新版 safetensors 实验导入分支兜底
        proc = subprocess.run(["ollama", "create", name, "--experimental", "-f", str(mf)], capture_output=True, text=True, timeout=900)
    dt = time.perf_counter() - t0
    return {
        "name": name,
        "returncode": proc.returncode,
        "seconds": round(dt, 1),
        "stdout_tail": proc.stdout[-600:],
        "stderr_tail": proc.stderr[-800:],
    }


async def eval_condense_for_model(model_name: str, scripts: dict[str, Any], base_url: str | None = None) -> dict[str, Any]:
    orig_url = settings.ollama_base_url
    if base_url:
        settings.ollama_base_url = base_url
    try:
        settings.lora_model_name = ""  # 直接固定 svc.ollama_model，禁用 lora 路由干扰公平对比
        svc = LLMService()
        await svc.refresh_status()
        svc.ollama_ok = True
        svc.ollama_model = model_name
        svc.ollama_models = [model_name]

        rows = []
        acc_total, cue_total = 0, 0
        ratios = []
        total_s = 0.0
        for sid, script in scripts.items():
            t0 = time.perf_counter()
            err = ""
            try:
                hints = await asyncio.wait_for(svc.prepare_condensed_hints(script), timeout=150.0)
            except Exception as exc:
                hints = {}
                err = f"{type(exc).__name__}: {exc}"
            dt = time.perf_counter() - t0
            total_s += dt
            n_acc = len(hints)
            acc_total += n_acc
            cue_total += len(script.cues)
            s_ratios = []
            for c in script.cues:
                h = hints.get(c.index)
                if h is not None and c.norm:
                    r = len(h.norm) / max(1, len(c.norm))
                    ratios.append(r)
                    s_ratios.append(r)
            rows.append({
                "script_id": sid,
                "cues": len(script.cues),
                "accepted": n_acc,
                "coverage": round(n_acc / max(1, len(script.cues)), 4),
                "compression_ratio": round(statistics.mean(s_ratios), 4) if s_ratios else None,
                "seconds": round(dt, 2),
                "error": err,
            })
        return {
            "model": model_name,
            "cues": cue_total,
            "accepted": acc_total,
            "coverage": round(acc_total / max(1, cue_total), 4),
            "mean_compression_ratio": round(statistics.mean(ratios), 4) if ratios else None,
            "total_seconds": round(total_s, 1),
            "seconds_per_cue": round(total_s / max(1, cue_total), 3),
            "rows": rows,
        }
    finally:
        settings.ollama_base_url = orig_url


async def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    created = []
    skip_create = "--skip-create" in sys.argv
    if not skip_create and (BASE_DIR / "model.safetensors").is_file():
        created.append(create_ollama_model("earwhisper-05b-base", BASE_DIR))
        print("create earwhisper-05b-base ->", created[-1]["returncode"], created[-1]["seconds"], flush=True)
    if not skip_create and (MERGED_DIR / "model.safetensors").is_file():
        created.append(create_ollama_model("earwhisper-lora", MERGED_DIR))
        print("create earwhisper-lora ->", created[-1]["returncode"], created[-1]["seconds"], flush=True)
    elif not (MERGED_DIR / "model.safetensors").is_file():
        raise SystemExit(f"找不到 LoRA 合并模型目录：{MERGED_DIR}")

    # 留出集 1：官方基准 SCRIPT_TEXTS（训练从未使用）
    bench_scripts = build_scripts()
    # 留出集 2：三篇未参与训练的内置稿本（样本量更大的留出补充）
    held_titles = {"婚礼致辞 · 致最好的朋友", "面试 · 一分钟自我介绍", "演讲 · 理想与信念"}
    sample_heldout = {}
    for s in SAMPLE_SCRIPTS:
        if s.get("title") in held_titles:
            sc = build_script(s["text"], title=s.get("title", ""), scene="speech")
            if sc.language == "zh":
                sample_heldout[s.get("title", "")[:16]] = sc

    models = [
        ("qwen2.5:3b 原基线", "qwen2.5:3b"),
        ("0.5B 未微调基座", "earwhisper-05b-base"),
        ("0.5B + LoRA", "earwhisper-lora"),
    ]
    results: dict[str, Any] = {
        "experiment": "LoRA 领域微调留出集对比评测（0.5B CPU 先导实验）",
        "data_note": "训练标签为本地 3B 教师蒸馏与规则生成并经现有护栏校验的合成样本（非真人语料）；留出稿本在训练时完全未出现。",
        "created_models": created,
        "benchmark_scripts_cues": sum(len(s.cues) for s in bench_scripts.values()),
        "sample_heldout_cues": sum(len(s.cues) for s in sample_heldout.values()),
        "condense": {"benchmark_script_texts": {}, "heldout_sample_scripts": {}},
    }

    lora_base_url = os.environ.get("LORA_OLLAMA_BASE_URL") or None
    for label, mname in models:
        mb_url = lora_base_url if (mname == "earwhisper-lora" and lora_base_url) else None
        print(f"eval condense benchmark: {label} ({mname})", flush=True)
        results["condense"]["benchmark_script_texts"][label] = await eval_condense_for_model(mname, bench_scripts, base_url=mb_url)
        print(f"eval condense heldout samples: {label} ({mname})", flush=True)
        results["condense"]["heldout_sample_scripts"][label] = await eval_condense_for_model(mname, sample_heldout, base_url=mb_url)

    out_json = REPORTS_DIR / "lora_benchmark.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    # 数据闭环：仅写 benchmark_runs 表（不触碰场次表与卡壳明细），如实标注合成教学与留出评测口径
    try:
        from backend.training_store import TrainingStore

        store = TrainingStore()
        for subset_key, subset_label in (("benchmark_script_texts", "official_SCRIPT_TEXTS"), ("heldout_sample_scripts", "heldout_sample_scripts")):
            metrics = {
                label: {
                    "accepted": d["accepted"], "cues": d["cues"], "coverage": d["coverage"],
                    "mean_compression_ratio": d["mean_compression_ratio"], "seconds_per_cue": d["seconds_per_cue"],
                }
                for label, d in results["condense"][subset_key].items()
            }
            store.record_benchmark(
                f"v18_lora_{subset_label}", "lora_teacher_distill_heldout", metrics,
                notes=results["data_note"],
            )
        store.close()
    except Exception as exc:
        print(f"benchmark_runs 写入跳过（不影响报告文件）: {exc}", flush=True)

    lines = [
        "# LoRA 领域微调留出集对比报告",
        "",
        f"> {results['data_note']}",
        "",
        "## 评测口径",
        "- 复用生产 `LLMService.prepare_condensed_hints` + `build_condensed_hint` 原稿子序列与长度护栏；",
        "- 覆盖率 = 通过护栏的句数 / 总句数；压缩率 = 关键词规范化长度 / 原句规范化长度（越小越精炼）；",
        "- Ollama 导入方式：`ollama create` 导入 HF safetensors 合并目录（脚本自动修复 transformers 5 顶层 `rope_theta` 与内联 `chat_template` 兼容字段）。",
        "",
        f"## 1. 官方基准 SCRIPT_TEXTS 留出集（{results['benchmark_scripts_cues']} 句）",
        "| 模型 | 有效覆盖 | 覆盖率 | 平均压缩率 | 总耗时(s) | 每句耗时(s) |",
        "|---|---|---|---|---|---|",
    ]
    for label, d in results["condense"]["benchmark_script_texts"].items():
        cr = f"{d['mean_compression_ratio']:.3f}" if d["mean_compression_ratio"] is not None else "-"
        lines.append(f"| {label} | {d['accepted']}/{d['cues']} | {d['coverage']*100:.1f}% | {cr} | {d['total_seconds']} | {d['seconds_per_cue']} |")
    lines += [
        "",
        f"## 2. 未参与训练的三篇内置稿本留出集（{results['sample_heldout_cues']} 句）",
        "| 模型 | 有效覆盖 | 覆盖率 | 平均压缩率 | 总耗时(s) | 每句耗时(s) |",
        "|---|---|---|---|---|---|",
    ]
    for label, d in results["condense"]["heldout_sample_scripts"].items():
        cr = f"{d['mean_compression_ratio']:.3f}" if d["mean_compression_ratio"] is not None else "-"
        lines.append(f"| {label} | {d['accepted']}/{d['cues']} | {d['coverage']*100:.1f}% | {cr} | {d['total_seconds']} | {d['seconds_per_cue']} |")

    train_summary_path = REPORTS_DIR / "lora_train_summary.json"
    if train_summary_path.is_file():
        ts = json.loads(train_summary_path.read_text(encoding="utf-8"))
        lines += [
            "",
            "## 3. 训练配置与损失收敛（CPU 实测）",
            f"- 基座：`{ts['base_model']}`，可训练参数 {ts['trainable_params']:,}（LoRA r={ts['lora_rank']}, alpha={ts['lora_alpha']}）",
            f"- 训练样本：{ts['dataset_samples']} 条合成教学样本；优化器步数：{ts['optimizer_steps_done']}；训练耗时：{ts['train_seconds']}s",
            f"- 训练首步 loss={ts['first_loss']} → 末步 loss={ts['final_loss']}",
        ]
    (REPORTS_DIR / "lora_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    asyncio.run(main())

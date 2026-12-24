"""CPU LoRA 微调 Qwen2.5-0.5B-Instruct（领域任务适配先导实验）。

特点：
- 纯 CPU 训练（避免改动用户现有 CUDA 环境），默认 r=8, alpha=16, target=q_proj,v_proj；
- 只对助手回答部分计算交叉熵损失（prompt 部分 label 置 -100）；
- 训练后 merge_and_unload 保存完整 HF safetensors 目录，便于 Ollama 直接导入；
- 输出真实训练曲线与耗时到 tools/evaluation/reports/lora_train_summary.json。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "sft_dataset.jsonl"
REPORTS_DIR = ROOT / "tools" / "evaluation" / "reports"


class SFTDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int = 640):
        self.items: list[tuple[list[int], list[int]]] = []
        self.skipped = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt_text = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": row["system"]},
                        {"role": "user", "content": row["user"]},
                    ],
                    tokenize=False, add_generation_prompt=True,
                )
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                ans_ids = tokenizer(row["assistant"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
                if len(prompt_ids) + len(ans_ids) > max_len:
                    # 超长时截断 prompt 左侧，保留完整 assistant 标签
                    keep_p = max(32, max_len - len(ans_ids))
                    prompt_ids = prompt_ids[-keep_p:]
                self.items.append((prompt_ids, ans_ids))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, a = self.items[idx]
        input_ids = p + a
        labels = [-100] * len(p) + list(a)
        return input_ids, labels


def collate_fn(batch: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    maxlen = max(len(x[0]) for x in batch)
    maxlen = ((maxlen + 7) // 8) * 8
    input_ids, labels, attn = [], [], []
    for ids, labs in batch:
        pad_n = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        labels.append(labs + [-100] * pad_n)
        attn.append([1] * len(ids) + [0] * pad_n)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
    )


def main(
    base_dir: str,
    out_dir: str,
    merged_dir: str,
    epochs: float = 1.6,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    max_steps: int = 180,
    threads: int = 8,
) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(max(1, int(threads)))
    torch.manual_seed(42)
    t_start = time.perf_counter()

    base_path = Path(base_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(base_path))
    model = AutoModelForCausalLM.from_pretrained(str(base_path), dtype=torch.float32)
    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    ds = SFTDataset(DATASET_PATH, tokenizer, max_len=640)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id or 151643))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    total_micro = math.ceil(len(dl) * epochs)
    max_opt_steps = min(max_steps, math.ceil(total_micro / grad_accum))

    model.train()
    opt_steps = 0
    micro_step = 0
    accum_loss = 0.0
    history: list[dict] = []
    t_train0 = time.perf_counter()

    while opt_steps < max_opt_steps:
        for input_ids, labels, attn in dl:
            micro_step += 1
            out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            # 手动 shift 交叉熵，仅对非 -100 位置计算
            logits = out.logits[:, :-1, :].contiguous()
            tgt = labels[:, 1:].contiguous()
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
            (loss / grad_accum).backward()
            accum_loss += float(loss.item())

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                avg_loss = round(accum_loss / grad_accum, 4)
                accum_loss = 0.0
                rec = {
                    "opt_step": opt_steps, "micro_step": micro_step, "loss": avg_loss,
                    "elapsed_s": round(time.perf_counter() - t_train0, 1),
                }
                history.append(rec)
                if opt_steps % 5 == 0 or opt_steps in (1, max_opt_steps):
                    print(f"opt {opt_steps}/{max_opt_steps} loss={avg_loss:.4f} elapsed={rec['elapsed_s']}s", flush=True)
                if opt_steps >= max_opt_steps:
                    break
        # 确保 epoch 边界不空转

    adapter_out = Path(out_dir)
    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))

    merged_out = Path(merged_dir)
    merged_out.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out))

    # Ollama safetensors 兼容补丁：transformers 5.x 会把 rope_theta 挪进 rope_parameters、
    # 把 chat_template 拆到外部 chat_template.jinja，而 Ollama 导入器读顶层 rope_theta 与内联 chat_template。
    import json as _json

    base_cfg_path = Path(base_path) / "config.json"
    if base_cfg_path.is_file():
        bcfg = _json.loads(base_cfg_path.read_text(encoding="utf-8"))
        mcfg_p = merged_out / "config.json"
        mcfg = _json.loads(mcfg_p.read_text(encoding="utf-8"))
        for key in ("rope_theta", "sliding_window", "rope_scaling", "max_position_embeddings"):
            if key in bcfg:
                mcfg[key] = bcfg[key]
        mcfg["torch_dtype"] = bcfg.get("torch_dtype", "bfloat16")
        mcfg_p.write_text(_json.dumps(mcfg, ensure_ascii=False, indent=2), encoding="utf-8")
    base_tc_path = Path(base_path) / "tokenizer_config.json"
    if base_tc_path.is_file():
        btc = _json.loads(base_tc_path.read_text(encoding="utf-8"))
        if "chat_template" in btc:
            mtc_p = merged_out / "tokenizer_config.json"
            mtc = _json.loads(mtc_p.read_text(encoding="utf-8"))
            mtc["chat_template"] = btc["chat_template"]
            mtc_p.write_text(_json.dumps(mtc, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "experiment": "CPU LoRA 领域微调先导实验（合成教师蒸馏+规则护栏标签）",
        "data_note": "训练标签为本地 qwen2.5:3b 教师蒸馏或确定性规则生成并经现有语义护栏校验的合成样本，非真人语料；CPU 训练。",
        "base_model": str(base_path),
        "device": "cpu",
        "torch_version": torch.__version__,
        "lora_rank": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "trainable_params": trainable,
        "total_params": total,
        "dataset_samples": len(ds),
        "skipped_samples": ds.skipped,
        "epochs_planned": epochs,
        "optimizer_steps_done": opt_steps,
        "final_loss": history[-1]["loss"] if history else None,
        "first_loss": history[0]["loss"] if history else None,
        "train_seconds": round(time.perf_counter() - t_train0, 1),
        "wall_total_seconds": round(time.perf_counter() - t_start, 1),
        "adapter_dir": str(adapter_out),
        "merged_dir": str(merged_out),
        "loss_curve": history,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "lora_train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_curve"}, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(ROOT / "models" / "Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--out-dir", default=str(ROOT / "models" / "lora_adapter"))
    ap.add_argument("--merged-dir", default=str(ROOT / "models" / "lora_merged_05b"))
    ap.add_argument("--epochs", type=float, default=1.6)
    ap.add_argument("--max-steps", type=int, default=180)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    main(args.base_dir, args.out_dir, args.merged_dir, args.epochs, 1, 4, 1.5e-4, args.max_steps, args.threads)

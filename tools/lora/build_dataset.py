"""构建精炼关键词与搭档卡领域 LoRA 训练集（教师蒸馏 + 规则教师兜底 + 现有语义护栏全量校验）。

- 严格留出：tools/evaluation/benchmark.py 的 SCRIPT_TEXTS 与指定 3 篇 SAMPLE_SCRIPTS 完全不进训练集；
- 精炼关键词标签 100% 经过 build_condensed_hint 原稿子序列与长度校验，不编造无法通过护栏的答案；
- 搭档卡标签来自 rule_brain_card / 本地 qwen2.5:3b 且必须通过 parse_brain_response 校验；
- 所有样本均为“本地大模型/规则生成的合成教学样本”（非真人语料），在元数据中如实标注。
"""
from __future__ import annotations

import argparse
import asyncio
import json
from types import SimpleNamespace
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.brain_coach import (
    BRAIN_SYSTEM_PROMPT, build_brain_prompt, compose_brain_card,
    parse_brain_response, rule_brain_card,
)
from backend.condensed_hints import (
    CONDENSE_SYSTEM_PROMPT, CONDENSE_SYSTEM_PROMPT_EN, build_condense_prompt, build_condensed_hint,
)
from backend.llm import LLMService
from backend.script_model import SAMPLE_SCRIPTS, build_script, normalize_for_script, normalize_text
from backend.self_test import _tokenize_keywords
from backend.structured_output import BRAIN_JSON_SCHEMA, CONDENSE_JSON_SCHEMA
from tools.evaluation.benchmark import SCRIPT_TEXTS

OUT_DIR = Path(__file__).resolve().parent / "dataset"
DATASET_PATH = OUT_DIR / "sft_dataset.jsonl"
META_PATH = OUT_DIR / "dataset_meta.json"

# 训练专用补充语料：科技项目汇报、答辩问答陈述、理想信念演讲、校园介绍等（不含基准测试原句）
TRAIN_SENTENCES: list[str] = [
    "我们致力于打造一个真正懂演讲者的耳返教练，而不是把稿子照着念一遍的机器。",
    "在实训中心嘈杂的环境下，高准确率的语音识别是一切智能功能的前提。",
    "团队将麦克风采集到的信号先送入回声消除模块，再交给流式识别引擎解码。",
    "每当讲者停顿时，系统会判断这是正常换气还是真的忘词，避免胡乱打断思路。",
    "通过引入本地大模型，我们把生硬的原文复述变成了有画面感的思路点拨。",
    "实测过程中我们遇到了不少困难，但每一次调试都让系统更加贴近真实使用场景。",
    "本设计采用了前后端分离的架构，网页端与桌面客户端共享同一套后端服务。",
    "为了保障数据隐私，所有的语音转写和评分计算都在用户的个人电脑上离线完成。",
    "我们的模型在噪声环境下依然能够稳定锁定当前句子，不会轻易跳到错误的段落。",
    "未来我们计划收集更多真实的演讲语料，进一步降低多说话人场景下的误唤醒率。",
    "青春最动人的地方，不在于从未跌倒，而在于每次跌倒后都有重新出发的勇气。",
    "历史的接力棒传到了我们这一代人手中，唯有奋斗才能不负时代的重托。",
    "真正的理想从来不是挂在嘴边的口号，而是日复一日的坚持与行动。",
    "面对挑战时，退缩只会放大困难，迎难而上才能打开全新的局面。",
    "一个人的力量也许微不足道，但一群人的并肩前行足以跨越山海。",
    "读书让我们站在巨人的肩膀上，而实践让我们走出属于自己的路。",
    "在这个快速变化的时代，唯有保持终身学习的心态才不会被浪潮淘汰。",
    "创新的意义在于解决真实的问题，让技术成为普通人触手可及的帮手。",
    "细节决定成败，哪怕是一个看似不起眼的延迟毫秒数，也会影响讲者的信心。",
    "我们的目标是用科技的温度，帮助每一位登台的人自信地表达自己。",
    "首先，请各位评委老师允许我简要介绍一下项目的研究背景与意义。",
    "针对传统纸质提词卡携带不便且无法实时互动的问题，我们提出了智能化解决方案。",
    "项目的核心创新点体现在多模态融合、低延迟耳语干预以及数据闭环三个方面。",
    "经过反复测试，系统在本地处理器上的平均推理耗时控制在毫秒级别。",
    "在结构设计方面，我们将采集层、算法层、决策层与呈现层进行了清晰的解耦。",
    "如果遇到老师临时提问，系统会自动进入闭耳语保护状态，不会干扰现场交流。",
    "测试数据表明，采用前瞻预合成策略后，耳语播报的首字出声延迟显著下降。",
    "我们深知系统还有许多可以完善的空间，恳请各位老师批评指正。",
    "接下来我将从硬件连接、信号处理和软件交互三个维度展开详细说明。",
    "得益于模块化设计，后续可以方便地替换更高精度的语音识别模型。",
    "大学四年的学习生涯里，我不仅收获了专业知识，更学会了如何与团队协作。",
    "我曾担任班级的组织委员，负责策划并执行过多次大型集体活动。",
    "性格沉稳细致的我，喜欢把复杂的事情拆解成一个个可以执行的小目标。",
    "编程对我而言不仅是一门技能，更是把脑海中的想法变成现实的魔法。",
    "课余时间里我热衷于阅读技术文档，并尝试将最新的算法应用到个人项目中。",
    "这段实习经历教会了我如何在压力之下保持沟通效率与工作质量。",
    "我希望应聘的岗位能够让我把软件开发能力与产品思维结合起来。",
    "面对陌生的领域，我习惯先查阅权威资料搭建知识框架，再动手实践验证。",
    "在团队出现分歧时，我更倾向于用数据和实验结果来说话。",
    "我相信扎实的基础加上强烈的求知欲，能够让我快速胜任未来的工作。",
    "勇气不是没有恐惧，而是在恐惧面前依然选择向前迈出那一步。",
    "每一个不曾起舞的日子，都是对生命的辜负，唯有热爱可抵岁月漫长。",
    "我们要在风雨中守住内心的火种，让它照亮前行的漫漫长路。",
    "山再高，往上攀总能登顶；路再长，走下去定能到达。",
    "那些打不倒我们的磨难，终将化作我们身上最坚硬的铠甲。",
    "把平凡的事情做到极致，本身就是一种不平凡。",
    "时代从不辜负每一个努力奔跑的人，汗水终会浇灌出最绚烂的花朵。",
    "梦想的种子只有埋进泥土，经过寒冬的蛰伏才能迎来春天的破土。",
    "与其在原地焦虑徘徊，不如现在就低头迈出第一步。",
    "星光不问赶路人，时光不负有心人，坚持到底就能看见曙光。",
    "当同伴忘记台词时，一句恰到好处的画面提示胜过千言万语的催促。",
    "麦克风阵列采集的多路音频经过波束成形后，信噪比得到了明显改善。",
    "前端界面采用组件化开发，保证演讲卡片、词云与计时器互不干扰。",
    "每一次成功的接回背后，都是识别、对齐与语音合成三条链路的默契配合。",
    "我们对异常断连做了自动重连处理，确保现场演示不会因为网络波动中断。",
    "为了避免耳返声音再次进入麦克风形成自触发，我们专门设计了回声抑制策略。",
    "训练模型所用的数据集涵盖了安静、嘈杂以及不同语速等多种测试条件。",
    "系统还内置了脱稿自测模式，通过遮住原句的方式检验真实记忆效果。",
    "记忆不是简单的复制粘贴，而是在理解逻辑的基础上用自己的话重新组织。",
    "经过一学期的打磨，这个项目从最初的原型demo成长为如今功能完整的系统。",
]

EXTRA_EN_SENTENCES: list[str] = [
    "Good morning everyone, today I am excited to present our real-time teleprompter system.",
    "Our project combines streaming speech recognition with local large language models.",
    "Instead of reading the script word by word, our assistant offers gentle memory cues.",
    "During noisy demonstrations, robust echo cancellation keeps the speaker's voice clear.",
    "We designed a modular architecture so each component can be tested independently.",
    "When the speaker gets stuck, a short keyword hint appears within milliseconds.",
    "All voice data is processed locally on the laptop to protect personal privacy.",
    "Looking ahead, we plan to support more languages and richer rehearsal analytics.",
]

HELDOUT_SAMPLE_TITLES = {"婚礼致辞 · 致最好的朋友", "面试 · 一分钟自我介绍", "演讲 · 理想与信念"}
# 基准测试句子及高相似句严格不进训练集
HELDOUT_NORMS = [normalize_text(t) for t in SCRIPT_TEXTS.values()]


def is_heldout_sentence(text: str) -> bool:
    n = normalize_text(text)
    if not n:
        return True
    for hn in HELDOUT_NORMS:
        if n in hn or hn in n:
            return True
        # 句级重合超过 12 字也排除
        for L in range(min(len(n), 24), 11, -1):
            for st in range(0, len(n) - L + 1, 4):
                if n[st:st + L] in hn:
                    return True
    return False


def rule_teacher_hint(text: str, lang: str = "zh") -> str:
    """用关键词提取与停用字剔除构造 100% 符合子序列与长度护栏的训练兜底目标。"""
    src = normalize_for_script(text, lang)
    if lang == "zh" and len(src) >= 6:
        kws = [k for k in _tokenize_keywords(text) if normalize_text(k)]
        # 依次选能在源句剩余位置按序匹配的关键词（优先非单字且非纯语气词）
        kws_sorted = sorted(kws, key=lambda k: (-min(len(k), 4), len(k)))[:8]
        chosen: list[str] = []
        cursor = 0
        for k in kws_sorted:
            kn = normalize_text(k)
            # 查找 kn 在原句中的位置，必须严格在 cursor 之后
            pos_list: list[int] = []
            c2 = cursor
            ok = True
            for ch in kn:
                p = src.find(ch, c2)
                if p < 0:
                    ok = False
                    break
                pos_list.append(p)
                c2 = p + 1
            if ok and pos_list:
                # 插到正确位置保持全局顺序
                insert_at = 0
                first_pos = pos_list[0]
                prev_positions = []
                cc = 0
                for it in chosen:
                    cc = src.find(it, cc) + 1
                # 简化：按原句首个匹配位置排序候选片段
                chosen.append(k)
                chosen.sort(key=lambda s: src.find(normalize_text(s)))
            _ = cursor
        for take in range(min(3, len(chosen)), 0, -1):
            cand = "，".join(chosen[:take])
            if build_condensed_hint(cand, text, "zh") is not None:
                return cand
        # 兜底：按逗号/分号子句截取核心词并去除虚词
        clauses = [c.strip() for c in __import__("re").split(r"[，。、；：,.!?]", text) if len(normalize_text(c)) >= 2]
        stop_chars = set("的了地得之与和及而也在是就都也还被把让对于中到上下里外来时会能可")
        cleaned: list[str] = []
        for cl in clauses[:3]:
            s = "".join(ch for ch in normalize_text(cl) if ch not in stop_chars)
            if len(s) >= 2:
                cleaned.append(s[:5])
        cand = "，".join(cleaned[:3])
        if build_condensed_hint(cand, text, "zh") is not None:
            return cand
        # 最后尝试 src_norm 前 8 字 + 后 5 字组合
        for a, b in ((10, 6), (8, 5), (8, 4), (6, 4), (12, 0)):
            cand = src[:a] + (src[-b:] if b else "")
            if build_condensed_hint(cand, text, "zh") is not None:
                return cand
    return ""


def rule_brain_label(ci: int, text: str, prev_text: str, next_text: str, lang: str = "zh") -> dict[str, Any] | None:
    from types import SimpleNamespace

    card = rule_brain_card(ci, text, prev_text, next_text, lang=lang)
    _ = SimpleNamespace
    row = {
        "i": int(ci),
        "role": str(card.role or "plain"),
        "img": str(card.image_cue or "")[:40],
        "say": str(card.bridge or card.core_idea or "")[:40],
        "alt": str(card.paraphrase or "")[:40],
        "res": str(card.rescue or "")[:40],
    }
    if row["role"] not in ("opening", "story", "argument", "climax", "closing", "plain"):
        row["role"] = "plain"
    return row


async def generate_teacher_labels(llm: LLMService, batches_zh: list[list[str]], batches_en: list[list[str]]) -> dict[int, tuple[str, str]]:
    """对给定的句子列表批量调用本地 3B 教师，返回 index -> (hint_text, origin)。"""
    out: dict[int, tuple[str, str]] = {}
    total_batches = len(batches_zh) + len(batches_en)
    done = 0
    t0 = time.perf_counter()
    for lang, batches in (("zh", batches_zh), ("en", batches_en)):
        for b_idx, batch_texts in enumerate(batches):
            base = sum(len(x) for x in (batches_zh[:b_idx] if lang == "zh" else []))
            if lang == "en":
                base = len(all_zh_flat) + sum(len(x) for x in batches_en[:b_idx])
            from types import SimpleNamespace
            cues = [SimpleNamespace(index=j, text=t) for j, t in enumerate(batch_texts)]
            from backend.condensed_hints import CONDENSE_SYSTEM_PROMPT_EN

            sys_p = CONDENSE_SYSTEM_PROMPT if lang == "zh" else CONDENSE_SYSTEM_PROMPT_EN
            prompt = build_condense_prompt(cues, lang)
            try:
                raw, model_name, _ = await llm.complete(sys_p, prompt, timeout_s=45.0, temperature=0.2, max_tokens=600, json_schema=CONDENSE_JSON_SCHEMA)
                import re
                raw_s = re.sub(r"```(?:json)?|```", "", raw or "").strip()
                s_idx, e_idx = raw_s.find("{"), raw_s.rfind("}")
                obj = json.loads(raw_s[s_idx:e_idx + 1]) if s_idx >= 0 and e_idx > s_idx else {}
                for j, t in enumerate(batch_texts):
                    val = obj.get(str(j), obj.get(j, ""))
                    hint_obj = build_condensed_hint(str(val or ""), t, lang)
                    if hint_obj is not None:
                        out[base + j] = (hint_obj.text, f"teacher:{model_name}")
            except Exception as exc:
                print(f"batch {b_idx} teacher err: {exc}", flush=True)
            done += 1
            if done % 5 == 0 or done == total_batches:
                print(f"teacher batches {done}/{total_batches} elapsed={time.perf_counter()-t0:.1f}s kept={len(out)}", flush=True)
    return out


all_zh_flat: list[str] = []


async def main(max_samples: int = 420) -> None:
    global all_zh_flat
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 训练稿本源：排除留出标题的 SAMPLE_SCRIPTS
    train_script_texts: list[tuple[str, str]] = []
    for s in SAMPLE_SCRIPTS:
        if s.get("title") in HELDOUT_SAMPLE_TITLES:
            continue
        script = build_script(s["text"], title=s.get("title", ""), scene="speech")
        if script.language != "zh":
            continue
        for c in script.cues:
            t = c.text.strip()
            if len(normalize_text(t)) >= 6 and not is_heldout_sentence(t):
                train_script_texts.append((t, s.get("title", "")))

    extra_zh = [(t, "domain_extra") for t in TRAIN_SENTENCES if not is_heldout_sentence(t)]
    all_zh = train_script_texts + extra_zh
    all_zh_flat = [t for t, _ in all_zh]
    all_en = [(t, "en_extra") for t in EXTRA_EN_SENTENCES]

    # 按生产批大小组批（中文 6 句，英文 4 句）
    zh_batches = [all_zh_flat[i:i + 6] for i in range(0, len(all_zh_flat), 6)]
    en_texts = [t for t, _ in all_en]
    en_batches = [en_texts[i:i + 4] for i in range(0, len(en_texts), 4)]

    llm = LLMService()
    await llm.refresh_status()
    teacher = await generate_teacher_labels(llm, zh_batches, en_batches) if (llm.ollama_ok or llm.api_ok) else {}

    samples: list[dict[str, Any]] = []
    n_teacher = 0
    n_rule = 0
    # 1) 精炼关键词单句强化（每条独立样本，有助于小模型聚焦学格式与压缩率）
    for idx, (text, src_tag) in enumerate(all_zh):
        th = teacher.get(idx)
        origin = th[1] if th else "rule_teacher"
        hint_text = th[0] if th else rule_teacher_hint(text, "zh")
        if not hint_text:
            continue
        # 再次严格校验，保证训练目标 100% 过护栏
        if build_condensed_hint(hint_text, text, "zh") is None:
            hint_text = rule_teacher_hint(text, "zh")
            origin = "rule_teacher"
            if not hint_text:
                continue
            n_rule += 1
        else:
            n_teacher += 1
        obj = {"0": hint_text}
        # 采用生产一致的批量 prompt 的单句子集格式（单句 index=0）
        from types import SimpleNamespace as _SN

        user_p = build_condense_prompt([_SN(index=0, text=text)], "zh")
        samples.append({
            "task": "condense",
            "system": CONDENSE_SYSTEM_PROMPT,
            "user": user_p,
            "assistant": json.dumps(obj, ensure_ascii=False),
            "label_origin": origin,
            "source_group": src_tag,
        })

    # 额外给教师失败的难句构造“多句合批”样本，模拟生产 6 句一批场景
    hard_pairs = [(idx, t) for idx, (t, _) in enumerate(all_zh) if idx not in teacher]
    for start in range(0, len(hard_pairs), 4):
        group = hard_pairs[start:start + 4]
        if len(group) < 2:
            break
        pairs = [(k, t) for k, (_orig_idx, t) in enumerate(group)]
        obj: dict[str, str] = {}
        ok_all = True
        for k, t in pairs:
            _orig_idx = group[k][0]
            h = rule_teacher_hint(t, "zh")
            if not h or build_condensed_hint(h, t, "zh") is None:
                ok_all = False
                break
            obj[str(k)] = h
        if ok_all and obj:
            samples.append({
                "task": "condense_batch",
                "system": CONDENSE_SYSTEM_PROMPT,
                "user": build_condense_prompt([SimpleNamespace(index=k, text=t) for k, t in pairs], "zh"),
                "assistant": json.dumps(obj, ensure_ascii=False),
                "label_origin": "rule_teacher_batch",
                "source_group": "hard_mix",
            })

    # 2) 搭档卡训练样本（约 25% 占比）：rule_brain_card 合规标签 + parse_brain_response 验证
    brain_texts = [(t, g) for t, g in all_zh if len(normalize_text(t)) >= 8][:120]
    for start in range(0, len(brain_texts) - 2, 3):
        tri = brain_texts[start:start + 3]
        prev_t = brain_texts[start - 1][0] if start > 0 else ""
        next_t = brain_texts[start + 3][0] if start + 3 < len(brain_texts) else ""
        sn_objs = [SimpleNamespace(index=j, text=t) for j, (t, _g) in enumerate(tri)]
        cards = []
        for j, (t, _g) in enumerate(tri):
            row = rule_brain_label(j, t, prev_t, next_t, "zh")
            if row:
                cards.append(row)
        raw = json.dumps({"cards": cards}, ensure_ascii=False)
        cue_map = {j: t for j, (t, _g) in enumerate(tri)}
        ctx = f"{prev_t} {next_t}"
        nearby = {j: t for j, (t, _g) in enumerate(brain_texts[max(0, start - 2):start + 5])}
        got = parse_brain_response(raw, cue_map, "zh", context=ctx, nearby_cues=nearby)
        if not got:
            continue
        clean_cards = []
        for row in cards:
            ci = row["i"]
            if ci in got:
                g = got[ci]
                clean_cards.append({
                    "i": ci,
                    "role": g.get("role", row["role"]),
                    "img": g.get("image_cue", row["img"]),
                    "say": g.get("bridge", row["say"]),
                    "alt": g.get("paraphrase", row["alt"]),
                    "res": g.get("rescue", row["res"]),
                })
        if not clean_cards:
            continue
        user_p = build_brain_prompt(sn_objs, "zh", prev_t, next_t)
        samples.append({
            "task": "brain",
            "system": BRAIN_SYSTEM_PROMPT,
            "user": user_p,
            "assistant": json.dumps({"cards": clean_cards}, ensure_ascii=False),
            "label_origin": "rule_brain_verified",
            "source_group": "brain_mix",
        })

    # 3) 英文精炼样本
    for j, t in enumerate(en_texts):
        h = teacher.get(len(all_zh_flat) + j)
        cand = h[0] if h else ""
        if not cand or build_condensed_hint(cand, t, "en") is None:
            import re
            words = re.findall(r"[A-Za-z']+", t)
            pick = [w for w in words if w.lower() not in ("the", "a", "an", "to", "of", "in", "on", "is", "are", "and", "we", "our", "i")][:6]
            cand = " ".join(pick)
        if build_condensed_hint(cand, t, "en") is not None:
            samples.append({
                "task": "condense_en",
                "system": CONDENSE_SYSTEM_PROMPT_EN,
                "user": build_condense_prompt([SimpleNamespace(index=0, text=t)], "en"),
                "assistant": json.dumps({"0": cand}, ensure_ascii=False),
                "label_origin": "en_mix",
                "source_group": "en_extra",
            })

    rng.shuffle(samples)
    if max_samples and len(samples) > max_samples:
        samples = samples[:max_samples]

    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    by_task: dict[str, int] = {}
    by_origin: dict[str, int] = {}
    for s in samples:
        by_task[s["task"]] = by_task.get(s["task"], 0) + 1
        by_origin[s["label_origin"]] = by_origin.get(s["label_origin"], 0) + 1
    meta = {
        "samples": len(samples),
        "by_task": by_task,
        "by_origin": by_origin,
        "teacher_accepted_single": n_teacher,
        "rule_fallback_single": n_rule,
        "heldout_excluded_titles": sorted(HELDOUT_SAMPLE_TITLES),
        "heldout_script_ids": sorted(SCRIPT_TEXTS.keys()),
        "data_note": "训练样本标签全部由本地 qwen2.5:3b 教师蒸馏或确定性规则生成并经现有语义护栏校验，属合成教学样本（非真人语料）；基准测试集 SCRIPT_TEXTS 与三篇留出稿本严格未参与训练。",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=420)
    args = ap.parse_args()
    asyncio.run(main(args.max_samples))

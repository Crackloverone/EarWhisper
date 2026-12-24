"""背诵记忆教练：四级脚手架提示、思考保护与语义线索生成校验。

认知科学依据（提取练习效应 Retrieval Practice）：
- 立刻报出原句会让背诵者形成“提示依赖”，看似背得快，实则未形成长期记忆；
- 本模块把背诵提示拆为：思考保护期（含犹豫词延长）→ 语义线索 → 首字引子 → 补充更多 → 完整句；
- 第 1 级“语义线索”优先用本地大模型预生成（严格校验不照抄原句连续字词），
  未就绪或未开启大模型时使用不泄露原词的“逻辑角色线索”兜底，保证零延迟可用。
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Callable, Optional

from .script_model import normalize_text

# 思考时的常见口语犹豫词（不含单独的“这个/就是”在句中非犹豫位置？——仅对尾部或高占比场景判定）
_HESITATION_TAIL_RE = re.compile(
    r"(?:嗯+|啊+|呃+|额+|唔+|噢+|哦+|唉+|哎+|那个|这个|就是|然后|那什么|怎么说呢|让我想想)+$"
)
_HESITATION_ONLY_RE = re.compile(r"^(?:嗯+|啊+|呃+|额+|唔+|噢+|哦+|唉+|哎+|那个|这个|就是|那什么|\s|[，。,、！？!?])+$")

# 阶梯 key -> (展示序号 stage, 中文标签, 依赖等级 dep_level 1..4)
COACH_STAGE_META: dict[str, tuple[int, str, int]] = {
    "semantic": (1, "语义线索", 1),
    "first": (2, "首字引子", 2),
    "more": (3, "补充更多", 3),
    "full": (4, "完整句", 4),
}


def has_hesitation(text: str) -> bool:
    """判断一段流式文本是否处于“边想边嘀咕”的犹豫状态。

    - 整串几乎全是语气词（如“嗯……那个……就是”）→ True；
    - 末尾挂着犹豫词（如“爱国是……嗯那个”）→ True；
    - 正常句子即使中间出现“那个”也不会误判（因为要求匹配串尾或高占比）。
    """
    if not text:
        return False
    compact = re.sub(r"[\s，。,、！？!?：:；;“”\"'（）()…—-]+", "", text)
    if not compact:
        return False
    if _HESITATION_ONLY_RE.match(compact):
        return True
    if len(compact) <= 10 and _HESITATION_TAIL_RE.search(compact):
        # 短句末尾是犹豫词，且犹豫词本身占据至少一半长度
        m = _HESITATION_TAIL_RE.search(compact)
        if m and len(m.group(0)) >= max(1, len(compact) // 2):
            return True
    # 长句末尾 8 字内带明显语气词（嗯/呃/额/怎么说呢/让我想想）
    tail = compact[-8:]
    return bool(re.search(r"(?:嗯+|呃+|额+|唔+|怎么说呢|让我想想)$", tail))


def longest_common_substring_len(a: str, b: str) -> int:
    """两个字符串的最长公共连续子串长度（DP，限制长度防极端输入）。"""
    a, b = a[:400], b[:400]
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for ch_a in a:
        curr = [0] * (len(b) + 1)
        for j, ch_b in enumerate(b, start=1):
            if ch_a == ch_b:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def _word_list(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9']+", (text or "").lower())


def longest_common_words_len(a: str, b: str) -> int:
    wa, wb = _word_list(a), _word_list(b)
    if not wa or not wb:
        return 0
    prev = [0] * (len(wb) + 1)
    best = 0
    for x in wa:
        curr = [0] * (len(wb) + 1)
        for j, y in enumerate(wb, start=1):
            if x == y:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def clean_semantic_cue(raw: Any) -> str:
    text = str(raw or "").strip()
    text = re.sub(r"^(?:语义提示|语义线索|提示|线索|答案|Hint)\s*[：:]\s*", "", text, flags=re.I).strip()
    text = text.strip("“”\"'` ")
    return text.strip()


def validate_semantic_cue(cue: Any, source_text: str, lang: str = "zh") -> tuple[bool, str]:
    """校验 LLM 生成的语义线索是否合格（非空、长度适中、不照抄原句连续词）。"""
    cleaned = clean_semantic_cue(cue)
    if not cleaned:
        return False, "empty"
    if "\n" in cleaned or len(cleaned) > 48:
        return False, "too_long_or_multiline"
    norm_cue = normalize_text(cleaned)
    norm_src = normalize_text(source_text or "")
    if len(norm_cue) < 4:
        return False, "too_short"
    # 如果线索几乎就是原句的子串（长度占原句一半以上），属于变相报原句
    is_en = lang in ("en", "mixed") and len(_word_list(source_text)) >= 4
    if is_en:
        if len(_word_list(cleaned)) < 3:
            return False, "too_few_words"
        lcs_w = longest_common_words_len(cleaned, source_text)
        if lcs_w > 2:
            return False, "copies_source_words"
    else:
        if len(norm_cue) > 36:
            return False, "too_long_zh"
        lcs = longest_common_substring_len(norm_cue, norm_src)
        # 允许人名地名等 3 字以内专有锚点，禁止连续 4 字及以上照抄原句
        if lcs > 3:
            return False, "copies_source_chars"
        if norm_src and len(norm_cue) >= max(8, int(len(norm_src) * 0.6)) and lcs >= len(norm_cue) * 0.5:
            return False, "nearly_verbatim"
    return True, cleaned


def role_based_cue(source_text: str, prev_text: str = "", next_text: str = "",
                   index: int = 0, total: int = 1) -> str:
    """离线规则兜底的“逻辑角色线索”：只给这句话在全文中的作用/方向，绝不嵌入原句字词。"""
    t = source_text or ""
    compact = normalize_text(t)
    low = t.lower()
    is_en = len(_word_list(t)) >= 5 and len(re.findall(r"[\u4e00-\u9fff]", t)) < 3

    if is_en:
        if index == 0 or total <= 1:
            return "English opening: recall the topic sentence and what the speaker wants to introduce"
        if re.search(r"\b(however|but|nevertheless|yet)\b", low):
            return "English transition: this sentence turns to a contrast or opposite point"
        if re.search(r"\b(for example|for instance|such as)\b", low):
            return "English example: this sentence gives a concrete example to support the point"
        if re.search(r"\b(therefore|thus|consequently|in conclusion)\b", low):
            return "English conclusion: recall the result or conclusion drawn here"
        if re.search(r"\d", t):
            return "English detail: recall the number, date or statistic mentioned here"
        if re.search(r"\b(should|can|need to|way to|how to)\b", low):
            return "English suggestion: recall what action or method this sentence proposes"
        return "English development: recall what point follows naturally from the previous sentence"

    if re.search(r"(为什么|原因|由于|因为|根源|源于)", t):
        return "这一句在解释原因：想想为什么会这样、背后是什么因素在推动"
    if re.search(r"(如何|怎样|怎么|通过|措施|途径|路径|方法|策略)", t):
        return "这一句在讲做法：想想具体通过什么方法或路径去实现"
    if re.search(r"(意义|价值|作用|有助于|有利于|能够|使得|促进了|提升了)", t):
        return "这一句在讲意义或作用：想想这件事带来了什么价值、改变了什么"
    if re.search(r"(首先|第一|其一)", t):
        return "这是分层论述的第一层：先回忆这一层的小标题或核心关键词"
    if re.search(r"(其次|第二|其二)", t):
        return "这是分层论述的第二层：顺着第一点往下想，另一方面是什么"
    if re.search(r"(总之|综上|因此|所以|可见|总而言之)", t):
        return "这一句在做总结推论：想想前面铺垫之后得出了什么结论"
    if re.search(r"\d|[一二三四五六七八九十百千万两]+[个项次年月日条种%％]", t):
        return "这一句含有数字、时间或数量信息：试着回想关键数字和它说明的对象"

    # 按上下文角色与句型长度给出启发式引导（不嵌入原词）
    prev_role_link = "承接上一句继续往下推" if prev_text else "开场点题"
    if index == 0 or not prev_text:
        return "这是全篇开场：想一想用什么主题句或背景把整篇引入"
    if index >= max(1, total - 1):
        return "这是收尾部分：想一想全篇最后落在什么态度、号召或总结上"
    if re.search(r"[“\"《][^”\"》]{2,12}[”\"》]", t):
        return "这一句引用了一个关键概念、名言或名称，先回忆这个名字再展开"
    if len(compact) <= 14:
        return f"{prev_role_link}：这一句比较短，是对前面内容的一句提炼或判断"
    if "，" in t and t.count("，") >= 2:
        return f"{prev_role_link}：这一句由几个并列的层次组成，先想起第一个小分句再顺下去"
    return f"{prev_role_link}：想一想作者紧接着补充了哪一层具体事实或细节"


def plan_coach_levels(repeat_limit: int) -> list[str]:
    """根据“同一处最多提醒 N 次”返回 coach 模式的提示阶梯 key 序列。

    1 次：首字引子（给一次最少但最能救场的提示）
    2 次：语义线索 → 完整句
    3 次：语义线索 → 首字引子 → 完整句（默认背诵阶梯）
    4 次：语义线索 → 首字引子 → 补充更多 → 完整句（完整四级）
    """
    n = max(1, min(4, int(repeat_limit or 3)))
    if n == 1:
        return ["first"]
    if n == 2:
        return ["semantic", "full"]
    if n == 3:
        return ["semantic", "first", "full"]
    return ["semantic", "first", "more", "full"]


def build_semantic_cue_prompt(cues_batch: list[tuple[int, str]], script_lang: str = "zh") -> tuple[str, str]:
    system_prompt = (
        "你是一位记忆教练，在背诵者卡壳时给一条“意思线索”帮他想起下一句，但绝不能泄露原句的字词。\n"
        "规则：\n"
        "1. 每句给 1 条线索，中文 8~22 字，大白话描述这句讲的什么事、什么处境或什么道理；\n"
        "2. 必须大量换词，严禁包含原句中连续 3 个及以上相同的字（把书面词换成口语说法，用比喻或场景描述）；\n"
        "3. 输出 JSON 对象：{\"cues\": [{\"index\": 原序号整数, \"cue\": \"线索文字\"}, ...]}，一句一项、index 与输入一致，不输出任何解释。\n"
        "示例：\n"
        "输入：[{\"index\": 2, \"source\": \"是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。\"}]\n"
        "输出：{\"cues\": [{\"index\": 2, \"cue\": \"家国遭难时，有志者豁出命去扛\"}]}（注意：这里不能写“山河破碎”或“仁人志士”，因为原句里有这几个连续字！）"
    )
    items = [{"index": idx, "source": txt} for idx, txt in cues_batch]
    if script_lang == "en":
        system_prompt = (
            "You are a retrieval-practice memory coach. For each source sentence, write ONE short hint "
            "(6 to 14 words) describing its core meaning or role without copying 3 or more consecutive words "
            "from the source. Output ONLY a JSON object: {\"cues\": [{\"index\": 0, \"cue\": \"...\"}]} matching input indices."
        )
    user_prompt = f"共 {len(items)} 句，请按 index 一一对应输出 JSON：\n" + json.dumps(items, ensure_ascii=False)
    return system_prompt, user_prompt


def parse_semantic_cues_json(raw: Any, batch: list[tuple[int, str]], lang: str = "zh") -> dict[int, str]:
    if not raw:
        return {}
    text = str(raw).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}
    norm_obj: dict[str, Any] = dict(obj)
    arr = obj.get("cues")
    if isinstance(arr, list):
        for it in arr:
            if isinstance(it, dict) and ("index" in it or "cue_index" in it):
                k = it.get("index", it.get("cue_index"))
                norm_obj[str(k)] = it.get("cue", it.get("text", it.get("hint")))
    out: dict[int, str] = {}
    for idx, src in batch:
        val = norm_obj.get(str(idx), norm_obj.get(idx))
        ok, cleaned_or_reason = validate_semantic_cue(val, src, lang=lang)
        if ok:
            out[idx] = cleaned_or_reason
    return out


async def generate_semantic_cues_async(
    llm: Any,
    texts: list[str],
    lang: str = "zh",
    batch_size: int = 8,
    timeout_s: float = 24.0,
    on_batch: Optional[Callable[[dict[int, str]], Awaitable[None]]] = None,
) -> dict[int, str]:
    """后台分批生成语义线索：每完成一批就通过 on_batch 回调立即写入缓存。

    任何一批超时/格式错误只跳过该批（后续提示自动回退规则角色线索），不影响其他批次。
    """
    complete = getattr(llm, "complete", None)
    if not callable(complete):
        return {}
    all_cues: dict[int, str] = {}
    indexed = [(i, t) for i, t in enumerate(texts or []) if (t or "").strip()]
    sem = asyncio.Semaphore(2)

    async def _one_batch(batch: list[tuple[int, str]]) -> dict[int, str]:
        sys_p, usr_p = build_semantic_cue_prompt(batch, lang)
        async with sem:
            try:
                raw, _model, _provider = await complete(
                    sys_p, usr_p, timeout_s=timeout_s, temperature=0.4, max_tokens=700, json_mode=True
                )
            except Exception:
                return {}
        return parse_semantic_cues_json(raw, batch, lang=lang)

    batches = [indexed[i:i + batch_size] for i in range(0, len(indexed), max(1, batch_size))]
    # 小批次依次并发度受限执行，首批优先返回，保证前几句尽快有 LLM 线索可用
    tasks = [asyncio.create_task(_one_batch(b)) for b in batches]
    for task in tasks:
        try:
            res = await task
        except Exception:
            res = {}
        if res:
            all_cues.update(res)
            if on_batch is not None:
                try:
                    await on_batch(res)
                except Exception:
                    pass
    return all_cues

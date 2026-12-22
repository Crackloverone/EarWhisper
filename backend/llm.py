"""提词大脑：优先调用本地 Ollama qwen 模型，其次 OpenAI 兼容 API，最后回退到原稿原句。
所有调用都带硬超时与“忠于原稿”校验，保证卡顿时提示及时且不编造。
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, asdict
from typing import Optional

import httpx

from .config import settings
from .lang import is_english_dominant
from .script_model import ScriptModel, normalize_for_script, normalize_text

SYSTEM_PROMPT = (
    "你是耳返提词器。请把用户给出的「紧接其后的原稿」从第一个字开始原样念出来，最多22个字，"
    "必须逐字忠实，不得漏掉开头的词、跳字、续写、改写、解释或添加任何字。只输出这段提词文字，不要引号。"
)
SYSTEM_PROMPT_EN = (
    "You are a discreet earpiece teleprompter. Repeat the given NEXT SCRIPT TEXT verbatim from its very first word, "
    "at most 12 words. Do not omit leading words, skip words, continue, paraphrase, explain, or add anything. "
    "Output only the prompt text, without quotes."
)

_PREFIX_RE = re.compile(
    r"^(?:提词|提示|下一句|接下来|你可以说|请说|耳语|答案|输出)[：:\s]*"
)
# 英文提示前缀只有带冒号/破折号时才剥离，避免误删原稿本身以 Next/Say 开头的词
_PREFIX_RE_EN = re.compile(
    r"^(?:hint|prompt|next line|next sentence|you can say|answer|output)\s*[:：\-—]\s*",
    re.IGNORECASE,
)
_SUFFIX_RE = re.compile(r"(?:请继续|继续吧|加油|谢谢)[。！!….!\s]*$")
_SUFFIX_RE_EN = re.compile(r"(?:please continue|please go on|continue)\s*[.!…]*$", re.IGNORECASE)
_QUOTES = "「」『』“”\"'‘’《》【】[]()（） \t\r\n"


def longest_common_substring(a: str, b: str) -> int:
    if not a or not b:
        return 0
    # 短串通常 <= 40，直接 DP 足够快
    prev = [0] * (len(b) + 1)
    best = 0
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                v = prev[j - 1] + 1
                cur[j] = v
                if v > best:
                    best = v
        prev = cur
    return best


def _tidy_spaces(text: str) -> str:
    """中文之间去空格；英文单词之间保留单个空格。"""
    t = re.sub(r"\s+", " ", text or "").strip()
    # 两个汉字之间的空白删掉，保持中文原行为
    t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", t)
    # 标点前不留空格；中英文标点后按需保留英文空格
    t = re.sub(r"\s+([，。！？；：、,.!?;:])", r"\1", t)
    return t


def clean_raw_hint(raw: str, english: bool = False) -> str:
    text = (raw or "").strip()
    text = re.sub(r"```.*?```", "", text, flags=re.S).strip()
    text = _tidy_spaces(text)
    if english:
        text = _PREFIX_RE_EN.sub("", text)
        text = text.strip().strip(_QUOTES)
        text = _SUFFIX_RE_EN.sub("", text).strip().strip(_QUOTES)
    else:
        text = _PREFIX_RE.sub("", text)
        text = text.strip().strip(_QUOTES)
        text = _SUFFIX_RE.sub("", text).strip().strip(_QUOTES)
    # 仅取第一句，防止模型补充解释
    if english:
        m = re.search(r"[.!?](?:\s|$)", text)
        if m and len(normalize_text(text[:m.start()])) >= 4:
            text = text[:m.start() + 1].strip()
        limit = 84
        if len(text) > limit:
            cut = text.rfind(" ", 0, limit)
            text = text[:cut if cut > 20 else limit].rstrip(" ,;:")
        return text.strip(_QUOTES)

    for sep in ("\n", "。", "！", "？"):
        if sep in text[:-1]:
            head = text.split(sep, 1)[0]
            if len(normalize_text(head)) >= 4:
                text = head + (sep if sep in "。！？" else "")
                break
    if len(text) > 28:
        text = text[:28].rstrip("，,、；;：:")
    return text.strip(_QUOTES)


def is_grounded(hint: str, source: str) -> bool:
    """判断提词是否忠于原稿：必须从原稿的第一个字开始，且不能漏掉开头的词。"""
    nh = normalize_text(hint)
    ns = normalize_text(source)
    if not nh or not ns:
        return False
    # 至少覆盖原稿开头 4 个字（原稿本身不足 4 个字时要求全部覆盖），避免只提示一两个字
    if len(nh) < min(4, len(ns)):
        return False
    # 提词必须是被提示原稿的前缀：如果模型输出的是原稿中间/后面的子串（例如漏掉“长河里”），
    # 这里会判为不忠实并回退到原句，而不是直接跳过未读内容。
    if ns.startswith(nh):
        return True
    # 允许极小的同音/错字偏差，但开头字符必须一致且整体高度贴合原稿前缀
    if nh[0] != ns[0]:
        return False
    prefix = ns[:len(nh)]
    if len(prefix) != len(nh):
        return False
    lcs = longest_common_substring(nh, prefix)
    return lcs >= 4 and lcs / len(nh) >= 0.85


async def _await_with_timeout(coro, timeout_s: float):
    """硬超时：到点立刻返回，不等待底层 HTTP 连接真正取消，保证耳语不被慢请求拖住。"""
    task = asyncio.ensure_future(coro)
    done, _ = await asyncio.wait({task}, timeout=timeout_s)
    if task not in done:
        task.cancel()

        def _consume(t: asyncio.Future) -> None:
            try:
                t.exception()
            except BaseException:
                pass

        task.add_done_callback(_consume)
        raise asyncio.TimeoutError()
    return task.result()


@dataclass
class Hint:
    text: str
    provider: str              # llm / script / script-fallback
    model: str = ""
    latency_ms: int = 0
    grounded: bool = False
    fallback: bool = False
    fallback_reason: str = ""
    target_cue: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class LLMService:
    def __init__(self):
        self.ollama_ok = False
        self.ollama_model = ""
        self.ollama_models: list[str] = []
        self.api_ok = bool(settings.openai_base_url and settings.openai_api_key and settings.openai_model)
        self.last_error = ""
        self._prewarmed = False
        self._warming = False
        self._client: Optional[httpx.AsyncClient] = None
        self._checked_at = 0.0

    async def startup(self) -> None:
        await self.refresh_status()
        if self.ollama_ok and settings.llm_prewarm and not self._prewarmed and not self._warming:
            asyncio.create_task(self._prewarm())

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=1.2))
        return self._client

    async def refresh_status(self) -> None:
        self._checked_at = time.time()
        self.api_ok = bool(settings.openai_base_url and settings.openai_api_key and settings.openai_model)
        self.ollama_ok = False
        self.ollama_models = []
        try:
            client = self._get_client()
            r = await client.get(f"{settings.ollama_base_url}/api/tags", timeout=1.5)
            r.raise_for_status()
            data = r.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            self.ollama_models = models
            want = settings.ollama_model
            chosen = ""
            if want in models:
                chosen = want
            else:
                # 未安装指定模型时，自动挑选可用的 qwen 模型（参数小的优先）
                qwen = sorted([m for m in models if "qwen" in m.lower()], key=lambda x: len(x))
                if qwen:
                    chosen = qwen[0]
            if chosen:
                self.ollama_model = chosen
                self.ollama_ok = True
        except Exception as exc:
            self.last_error = f"Ollama 未连接：{exc}"

    async def _prewarm(self) -> None:
        """后台预热：让 qwen 模型常驻显存/内存，首次卡顿不必等模型加载。"""
        self._warming = True
        model = self.ollama_model
        try:
            client = self._get_client()
            payload = {
                "model": model,
                "stream": False,
                "keep_alive": "30m",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "当前句原稿：下面我将从研究背景开始汇报。\n已说：\n紧接其后的原稿：下面我将从研究背景开始汇报。\n直接复述「紧接其后的原稿」："},
                ],
                "options": {"num_predict": 24, "num_ctx": 512, "temperature": 0.0},
            }
            await client.post(f"{settings.ollama_base_url}/api/chat", json=payload, timeout=45.0)
            self._prewarmed = True
        except Exception as exc:
            self.last_error = f"Ollama 预热失败：{exc}"
        finally:
            self._warming = False

    def status(self) -> dict:
        providers = []
        if self.ollama_ok:
            providers.append({"id": "ollama", "name": "Ollama 本地", "model": self.ollama_model, "ready": True})
        if self.api_ok:
            providers.append({"id": "api", "name": "API 模型", "model": settings.openai_model, "ready": True})
        if self._warming and self.ollama_ok:
            providers[0]["warming"] = True
        return {
            "available": bool(providers),
            "providers": providers,
            "ollama": {
                "available": self.ollama_ok,
                "base_url": settings.ollama_base_url,
                "model": self.ollama_model,
                "models": self.ollama_models,
                "prewarmed": self._prewarmed,
                "warming": self._warming,
            },
            "api": {
                "available": self.api_ok,
                "base_url": settings.openai_base_url,
                "model": settings.openai_model,
            },
            "timeout_ms": settings.ollama_timeout_ms,
            "error": self.last_error if not providers else "",
        }

    def resolve_target(self, script: ScriptModel, cue_index: int, pos: int) -> tuple[int, str]:
        """快速给出“卡顿时该提示哪一句、原句是什么”，不经过 LLM，用于并行保底。"""
        ci = max(0, min(len(script.cues) - 1, int(cue_index)))
        cue = script.cues[ci]
        next_cue = script.cues[ci + 1] if ci + 1 < len(script.cues) else None
        remaining = script.remaining_text(ci, pos)
        cue_progress = script.cue_progress_at(pos)
        if next_cue and (cue_progress >= 0.86 or len(normalize_for_script(remaining, script.language)) <= 3):
            return next_cue.index, (next_cue.text.strip() or next_cue.text)
        return cue.index, (remaining.strip() or cue.text.strip())

    # ---------- 生成提词 ----------
    async def suggest(self, script: ScriptModel, cue_index: int, pos: int, mode: str = "auto",
                      timeout_ms: Optional[int] = None) -> Hint:
        t0 = time.perf_counter()
        ci = max(0, min(len(script.cues) - 1, cue_index))
        cue = script.cues[ci]
        next_cue = script.cues[ci + 1] if ci + 1 < len(script.cues) else None

        remaining = script.remaining_text(ci, pos)
        spoke = script.spoken_prefix(ci, pos)
        cue_progress = script.cue_progress_at(pos)
        # 当前句已经基本讲完（或卡在句尾）→ 直接提示下一句
        if next_cue and (cue_progress >= 0.86 or len(normalize_for_script(remaining, script.language)) <= 3):
            target_cue = next_cue
            target_text = next_cue.text
            target_remaining = next_cue.text
            spoken_for_target = ""
        else:
            target_cue = cue
            target_text = cue.text
            target_remaining = remaining or cue.text
            spoken_for_target = spoke

        direct_text = target_remaining.strip() or target_text

        def direct(provider: str = "script", fallback: bool = False, reason: str = "", latency: Optional[int] = None) -> Hint:
            return Hint(
                text=direct_text,
                provider=provider,
                model="",
                latency_ms=latency if latency is not None else int((time.perf_counter() - t0) * 1000),
                grounded=True,
                fallback=fallback,
                fallback_reason=reason,
                target_cue=target_cue.index,
            )

        if mode == "script":
            return direct("script")

        if not (self.ollama_ok or self.api_ok):
            return direct("script", fallback=True, reason="未配置可用模型")

        # 选择提供方
        use_api = (not self.ollama_ok) or (mode == "api")
        if mode == "ollama" and not self.ollama_ok:
            return direct("script", fallback=True, reason="Ollama 不可用")
        timeout_s = max(0.25, (timeout_ms or settings.ollama_timeout_ms) / 1000.0)

        turn_english = is_english_dominant(target_remaining or target_text)
        if turn_english:
            context_lines = [
                f"Current script sentence: {target_text}",
                f"Already spoken: {spoken_for_target if spoken_for_target else '(not started yet)'}",
                f"Next script text: {target_remaining or target_text}",
            ]
            if next_cue and target_cue.index == ci:
                context_lines.append(f"Next sentence for reference only (do not say it early): {next_cue.text}")
            user_prompt = "\n".join(context_lines) + "\nRepeat the NEXT SCRIPT TEXT verbatim from its very first word:"
        else:
            context_lines = [
                f"当前句原稿：{target_text}",
                f"已说：{spoken_for_target if spoken_for_target else '（还没开始）'}",
                f"紧接其后的原稿：{target_remaining or target_text}",
            ]
            if next_cue and target_cue.index == ci:
                context_lines.append(f"下一句参考（不要提前说出来）：{next_cue.text}")
            user_prompt = "\n".join(context_lines) + "\n从第一个字开始直接复述「紧接其后的原稿」："
        # 只允许忠于“要提示的那一小句”，防止模型把后面的整句也一起读出来
        grounding_scope = target_remaining or target_text

        try:
            call = (self._call_openai(user_prompt, english=turn_english) if use_api
                    else self._call_ollama(user_prompt, english=turn_english))
            raw, model_name, provider = await _await_with_timeout(call, timeout_s)
        except asyncio.TimeoutError:
            ms = int((time.perf_counter() - t0) * 1000)
            # 可能是模型被系统换出；后台重新预热，下一次卡顿就能命中热模型
            if self.ollama_ok and not self._prewarmed and not self._warming:
                asyncio.create_task(self._prewarm())
            return direct("script-fallback", fallback=True, reason="模型响应超时，已秒回原句", latency=ms)
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            self.last_error = str(exc)
            return direct("script-fallback", fallback=True, reason="模型调用失败，已回退原句", latency=ms)

        hint_text = clean_raw_hint(raw, english=turn_english)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if not hint_text or not is_grounded(hint_text, grounding_scope):
            return direct("script-fallback", fallback=True, reason="模型输出偏离原稿，已回退原句", latency=latency_ms)
        return Hint(
            text=hint_text,
            provider="llm",
            model=model_name,
            latency_ms=latency_ms,
            grounded=True,
            fallback=False,
            fallback_reason="",
            target_cue=target_cue.index,
        )

    async def _call_ollama(self, user_prompt: str, english: bool = False) -> tuple[str, str, str]:
        client = self._get_client()
        prompt = SYSTEM_PROMPT_EN if english else SYSTEM_PROMPT
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": 0.0,
                "num_predict": 40 if english else 28,
                "num_ctx": 640 if english else 512,
                "top_p": 0.7,
            },
        }
        r = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        text = (data.get("message") or {}).get("content", "")
        return text, self.ollama_model, "ollama"

    async def _call_openai(self, user_prompt: str, english: bool = False) -> tuple[str, str, str]:
        client = self._get_client()
        base = settings.openai_base_url.rstrip("/")
        if not base.endswith("/v1") and "/chat/completions" not in base:
            url = base + "/chat/completions"
        elif base.endswith("/v1"):
            url = base + "/chat/completions"
        else:
            url = base
        payload = {
            "model": settings.openai_model,
            "temperature": 0.1,
            "max_tokens": 64 if english else 48,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_EN if english else SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
        r = await client.post(url, json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
        text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        return text, settings.openai_model, "api"

    async def complete(self, system_prompt: str, user_prompt: str, *, timeout_s: float = 60.0,
                       temperature: float = 0.1, max_tokens: int = 1400,
                       json_mode: bool = False) -> tuple[str, str, str]:
        """通用长文本补全（答辩纪要整理/术语纠错/证据约束建议）。

        返回 (text, model, provider)，失败抛异常。本地 Ollama 可用时优先本地 Qwen，
        避免已配置 API 时答辩复盘意外走云端；仅本地不可用时才回退 API。
        """
        if not (self.ollama_ok or self.api_ok):
            raise RuntimeError("未配置可用的本地大模型或 API 模型")
        timeout = httpx.Timeout(max(5.0, float(timeout_s)), connect=3.0)
        client = self._get_client()
        if self.ollama_ok:
            payload = {
                "model": self.ollama_model,
                "stream": False,
                "keep_alive": "30m",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {
                    "temperature": float(temperature),
                    "num_predict": int(max_tokens),
                    "num_ctx": 4096,
                    "top_p": 0.8,
                },
            }
            if json_mode:
                payload["format"] = "json"
            r = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            text = (data.get("message") or {}).get("content", "")
            return text.strip(), self.ollama_model, "ollama"
        if self.api_ok:
            base = settings.openai_base_url.rstrip("/")
            if not base.endswith("/v1") and "/chat/completions" not in base:
                url = base + "/chat/completions"
            elif base.endswith("/v1"):
                url = base + "/chat/completions"
            else:
                url = base
            payload = {
                "model": settings.openai_model,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
            r = await client.post(url, json=payload, headers=headers, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            return text.strip(), settings.openai_model, "api"
        raise RuntimeError("未配置可用的本地大模型或 API 模型")

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()


_llm_singleton: Optional[LLMService] = None


def get_llm() -> LLMService:
    global _llm_singleton
    if _llm_singleton is None:
        _llm_singleton = LLMService()
    return _llm_singleton
"""Ollama JSON Schema 结构化约束输出（第一层：格式与类型硬约束）。

设计原则：
1. 通过 Ollama `/api/chat` 的 ``format`` 字段传入 JSON Schema（而非仅 ``"json"``），
   在解码阶段用语法约束保证输出一定是合法 JSON 且字段/类型符合结构定义；
2. Schema 只保证“格式合法”，绝不替代第二层业务语义护栏：
   - 精炼关键词仍走 ``parse_condensed_response`` 的原稿子序列与压缩率校验；
   - 搭档卡仍走 ``parse_brain_response`` 的跨句归属、禁照抄、数字事实护栏；
   - 答辩 AI 建议仍走 ``parse_ai_suggestion_response`` 的 local_id 锚点与 teacher_* 归属校验；
   - 背诵评分仍走 ``parse_llm_score_response`` 的 ±22 分基线锚定与漏背幻觉回查。
3. 对测试中注入的伪 LLM（不接受 ``json_schema`` 参数）自动退化为普通 ``json_mode`` / 无约束调用。
"""
from __future__ import annotations

from typing import Any, Optional

from .config import settings

# 搭档提词卡：{"cards":[{"i":int,"role":enum,"img":str,"say":str,"alt":str,"res":str}]}
BRAIN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "role": {
                        "type": "string",
                        "enum": ["opening", "story", "argument", "climax", "closing", "plain"],
                    },
                    "img": {"type": "string"},
                    "say": {"type": "string"},
                    "alt": {"type": "string"},
                    "res": {"type": "string"},
                },
                "required": ["i", "role", "img", "say", "alt", "res"],
            },
        },
    },
    "required": ["cards"],
}

# 精炼关键词：{"0": "关键词", "1": "关键词"} —— 动态键名映射，键的合法性由解析器校验
CONDENSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": {"type": "string"},
}

# 答辩证据约束 AI 建议：{"suggestions":[{"text":str,"based_on_local_ids":[str]}]}
AI_SUGGESTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "suggestions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "based_on_local_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                },
                "required": ["text", "based_on_local_ids"],
            },
        },
    },
    "required": ["suggestions"],
}

# 背诵整篇大模型综合评分
RECITE_SCORE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "summary": {"type": "string"},
        "dimensions": {
            "type": "object",
            "properties": {
                "coverage": {"type": "number"},
                "accuracy": {"type": "number"},
                "fluency": {"type": "number"},
                "independence": {"type": "number"},
            },
            "required": ["coverage", "accuracy", "fluency", "independence"],
        },
        "strengths": {"type": "array", "items": {"type": "string"}},
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cue_index": {"type": "integer"},
                    "issue": {"type": "string"},
                    "suggestion": {"type": "string"},
                },
                "required": ["cue_index", "issue", "suggestion"],
            },
        },
        "priority_cues": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["score", "summary", "dimensions", "strengths", "problems", "priority_cues"],
}

# 背诵得分要点预生成：{"points_by_cue":[{"index":int,"points":[str]}]}
KEY_POINTS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "points_by_cue": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "points": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["index", "points"],
            },
        },
    },
    "required": ["points_by_cue"],
}


def schema_enabled() -> bool:
    return bool(getattr(settings, "llm_json_schema_enabled", True))


async def complete_with_schema(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    schema: Optional[dict[str, Any]],
    timeout_s: float = 60.0,
    temperature: float = 0.1,
    max_tokens: int = 1400,
    on_schema_used: Optional[Any] = None,
) -> tuple[str, str, str]:
    """以 JSON Schema 调用 ``llm.complete``，并对不支持该参数的 LLM 实现安全降级。

    on_schema_used: 可选回调 ``fn(used: bool)``，用于业务层在诊断信息里如实记录是否启用了 schema 约束。
    """
    complete = getattr(llm, "complete", None)
    if not callable(complete):
        raise RuntimeError("当前未接入大模型 complete 接口")
    base_kwargs = {
        "timeout_s": timeout_s,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "json_mode": True,
    }
    use_schema = schema_enabled() and schema is not None
    if use_schema:
        try:
            out = await complete(system_prompt, user_prompt, json_schema=schema, **base_kwargs)
            if on_schema_used is not None:
                try:
                    on_schema_used(True)
                except Exception:
                    pass
            return out
        except TypeError as exc:
            msg = str(exc)
            if "json_schema" not in msg and "unexpected keyword" not in msg:
                raise
        except Exception as exc:
            # 仅在服务端明确拒绝 schema（HTTP 400 等请求格式错误）时回退 json_mode；
            # 超时 / 连接异常直接抛出，交由调用方既有的秒级规则兜底，避免双倍阻塞等待。
            import httpx as _httpx
            if isinstance(exc, _httpx.HTTPStatusError):
                code = exc.response.status_code if exc.response is not None else 0
                if code < 400 or code >= 500:
                    raise
            elif isinstance(exc, (TimeoutError, _httpx.TimeoutException, ConnectionError)):
                raise
            else:
                raise
    if on_schema_used is not None:
        try:
            on_schema_used(False)
        except Exception:
            pass
    try:
        return await complete(system_prompt, user_prompt, **base_kwargs)
    except TypeError as exc:
        if "json_mode" not in str(exc) and "unexpected keyword" not in str(exc):
            raise
        bare = {k: v for k, v in base_kwargs.items() if k != "json_mode"}
        return await complete(system_prompt, user_prompt, **bare)

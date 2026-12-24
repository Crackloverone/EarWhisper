# -*- coding: utf-8 -*-
"""答辩模式自动流程判定：演讲稿结束 / 收束提示词 → 自动进入答辩提问环节。

本模块保持纯函数，便于单元测试，不依赖 FastAPI / 模型。
"""
from __future__ import annotations

import re
from typing import Any

# 中文答辩收束提示词（按长度从长到短匹配，命中任意一条即可）
END_PRESENTATION_PHRASES = (
    "我的汇报到此结束",
    "我的演讲到此结束",
    "我的答辩到此结束",
    "我的报告到此结束",
    "我的展示到此结束",
    "我的陈述到此结束",
    "我的汇报完毕",
    "我的演讲完毕",
    "我的答辩完毕",
    "我的汇报结束了",
    "我的演讲结束了",
    "我的答辩结束了",
    "我的汇报完成了",
    "我的演讲完成了",
    "我的答辩完成了",
    "汇报到此结束",
    "演讲到此结束",
    "答辩到此结束",
    "汇报结束",
    "演讲结束",
    "答辩结束",
    "以上就是我的汇报",
    "以上就是我的演讲",
    "以上就是我的答辩",
    "以上是我的汇报",
    "以上是我的演讲",
    "以上是我的答辩",
    "我的汇报就到这里",
    "我的演讲就到这里",
    "我的答辩就到这里",
    "汇报完毕",
    "演讲完毕",
    "答辩完毕",
    "我讲完了",
    "我说完了",
    "我就讲到这里",
    "我的分享到此结束",
    "我的分享完毕",
    "讲解完毕",
    "介绍完毕",
    "请老师批评指正",
    "请各位老师批评指正",
    "请老师指正",
    "谢谢各位老师",
    "感谢各位老师",
    "谢谢各位评委",
    "感谢各位评委",
    "谢谢大家聆听",
)

_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:…~～\"'“”‘’（）()【】\[\]<>《》\-—_/\\]+")
_ASCII_LOWER = str.maketrans({c: c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})


def normalize_utterance(text: str) -> str:
    """去掉标点与空白，统一英文小写，便于稳健匹配收束提示词。"""
    raw = str(text or "").translate(_ASCII_LOWER)
    return _PUNCT_RE.sub("", raw)


def detect_end_phrase(text: str) -> str:
    """在识别文本尾部/内部检测收束提示词；返回命中的提示词，未命中返回空串。"""
    norm = normalize_utterance(text)
    if not norm:
        return ""
    best_phrase, best_end = "", -1
    for phrase in END_PRESENTATION_PHRASES:
        if not phrase:
            continue
        pos = norm.rfind(phrase)
        if pos >= 0 and pos + len(phrase) > best_end:
            best_phrase, best_end = phrase, pos + len(phrase)
    return best_phrase


def detect_auto_qa(payload: dict[str, Any]) -> dict[str, Any] | None:
    """检查 CoachSession 发出的实时消息，判断是否应自动开启答辩环节。

    - ``align.finished`` 表示稿本已讲到结尾（与演讲模式完全一致的稿本结束判定）；
    - ``asr`` 的 final / partial 文本命中收束提示词（例如「我的汇报到此结束」）。
    返回 ``{"reason": "script_finished" | "end_phrase", "phrase": ..., "text": ...}``。
    """
    if not isinstance(payload, dict):
        return None
    ptype = str(payload.get("type") or "")
    if ptype == "align" and payload.get("finished"):
        return {"reason": "script_finished", "phrase": "", "text": ""}
    if ptype in ("end_phrase_kws", "end_phrase_detected"):
        phrase = str(payload.get("phrase") or payload.get("keyword") or "我的演讲到此结束")
        return {"reason": "end_phrase", "phrase": phrase, "text": phrase}
    if ptype in ("asr", "heard"):
        texts = []
        for key in ("final", "partial", "heard", "text"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                texts.append(value)
        # 实时事件可能把最终句放在 final，也可能只更新 heard/partial；合并检测避免漏判
        for text in texts:
            hit = detect_end_phrase(text)
            if hit:
                return {"reason": "end_phrase", "phrase": hit, "text": text[-160:]}
    return None
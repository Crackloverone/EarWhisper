"""X EarWhisper 自动化评测基准。

当前覆盖三层：
1. 对齐器离线回放：干净顺读、ASR 噪声、口头填充/重复、跳稿、回退重讲；
2. 会话级虚拟时钟仿真：卡顿触发/误触发、阈值精度、重复提醒上限、随讲恢复、跳稿后提示；
3. 可选 LLM 精炼关键词评测：覆盖率、压缩率、生成耗时（需要本机 Ollama/API 可用）。

运行：
    py -3.10 tools/evaluation/benchmark.py --out tools/evaluation/reports/baseline.md
    py -3.10 tools/evaluation/benchmark.py --with-llm --json tools/evaluation/reports/baseline.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aligner import ScriptAligner  # noqa: E402
from backend.llm import Hint, LLMService  # noqa: E402
from backend.script_model import ScriptModel, build_script, normalize_for_script, normalize_text  # noqa: E402
from backend.session import CoachSession  # noqa: E402

SCRIPT_TEXTS: dict[str, str] = {
    "zh_lecture": (
        "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"
        "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。"
        "今天，我们更应把这份担当化作脚踏实地的行动。"
    ),
    "zh_defense": (
        "各位老师好，我的课题是基于深度学习的智能耳返提词系统。"
        "系统通过流式语音识别实时跟踪讲稿进度，并在讲者停顿卡壳时通过耳机给出简短提示。"
        "为了验证效果，我们构建了包含多种噪声与跳稿场景的测试集。"
        "实验结果表明，该系统在多种场景下都能保持稳定且低延迟的提示效果。"
    ),
    "en_speech": (
        "Good morning everyone. Today I will present our work on a real-time earpiece teleprompter. "
        "The system listens to the speaker and tracks the script with a streaming aligner. "
        "When the speaker pauses, it whispers a short prompt through the earphone."
    ),
    "mixed_tech": (
        "我们的 X EarWhisper 系统采用 FastAPI 后端和 PyQt5 桌面端。"
        "ASR 使用 Sherpa-ONNX 流式模型，TTS 使用 Piper 与 MeloTTS，并通过 BGE-M3 做语义兜底。"
        "答辩复盘阶段由本地 Qwen 模型生成证据约束建议。"
    ),
}

# 模拟 ASR 近音误识别 / 漏字 / 口头填充的确定性替换表
_CONFUSION = {
    "提": "题", "题": "提", "词": "辞", "智": "知", "能": "能", "系": "细", "统": "通",
    "实": "时", "时": "实", "示": "是", "是": "事", "流": "留", "式": "是", "语": "与",
    "音": "因", "识": "石", "别": "别", "跟": "根", "踪": "宗", "讲": "奖", "稿": "搞",
    "卡": "咔", "顿": "盾", "耳": "尔", "机": "鸡", "给": "给", "出": "初", "简": "减",
    "短": "段", "停": "庭", "通": "同", "过": "果", "屏": "平", "幕": "木", "灵": "林",
    "感": "敢", "稳": "温", "定": "订", "低": "底", "延": "言", "迟": "池", "效": "校",
    "果": "过", "模": "摸", "型": "行", "数": "树", "据": "据", "对": "队", "齐": "起",
}


def build_scripts() -> dict[str, ScriptModel]:
    return {
        sid: build_script(text, title=sid, scene="speech", source="eval", script_id=sid)
        for sid, text in SCRIPT_TEXTS.items()
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _r(value: float, digits: int = 4) -> float:
    try:
        return round(float(value), digits)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# 1. 对齐器离线基准
# ---------------------------------------------------------------------------
def _corrupt_asr_text(text: str, seed: int = 17) -> str:
    """确定性模拟 ASR 误识别、漏字与口头填充。"""
    rng = random.Random(seed)
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    out: list[str] = []
    for i, ch in enumerate(text):
        if has_cjk:
            if i > 0 and i % 13 == 0:
                out.append("嗯")
            if ch in _CONFUSION and (i % 11 == 4 or rng.random() < 0.06):
                out.append(_CONFUSION[ch])
            elif i % 19 == 9:
                continue
            else:
                out.append(ch)
        else:
            # 英文按字母流对齐，噪声率放低一些，避免整段词形完全破坏
            if i > 0 and i % 29 == 0:
                continue
            out.append(ch)
    return "".join(out)


def build_alignment_scenarios(scripts: dict[str, ScriptModel]) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for sid, script in scripts.items():
        cues = script.cues
        if len(cues) < 2:
            continue

        # 1) 干净顺读：逐句注入累计转录窗口
        steps = []
        window = ""
        for cue in cues:
            window = (window + cue.norm)[-260:]
            expected_pos = cue.char_end
            steps.append({
                "kind": "clean",
                "text": window,
                "expected_pos": expected_pos,
                "expected_cue": script.cue_index_at(expected_pos),
                "tol": 2,
            })
        scenarios.append({
            "id": f"{sid}:clean",
            "script_id": sid,
            "type": "clean",
            "steps": steps,
        })

        # 2) ASR 噪声：错字、漏字、语气词插入
        steps = []
        window = ""
        for cue in cues:
            corrupted = _corrupt_asr_text(cue.norm, seed=17 + cue.index)
            window = (window + corrupted)[-260:]
            expected_pos = cue.char_end
            steps.append({
                "kind": "asr_noise",
                "text": window,
                "expected_pos": expected_pos,
                "expected_cue": script.cue_index_at(expected_pos),
                "tol": max(6, int(cue.char_count * 0.35)),
            })
        scenarios.append({
            "id": f"{sid}:asr_noise",
            "script_id": sid,
            "type": "asr_noise",
            "steps": steps,
        })

        # 3) 口头填充 + 重复：模拟“嗯……那个……就是说”和句首重复
        steps = []
        window = ""
        for cue in cues:
            fillers = ["嗯", "那个", "就是说"]
            spoken = fillers[cue.index % len(fillers)] + cue.norm + cue.norm[: min(4, len(cue.norm))]
            window = (window + spoken)[-260:]
            expected_pos = cue.char_end
            steps.append({
                "kind": "filler_repeat",
                "text": window,
                "expected_pos": expected_pos,
                "expected_cue": script.cue_index_at(expected_pos),
                "tol": max(5, int(cue.char_count * 0.25)),
            })
        scenarios.append({
            "id": f"{sid}:filler_repeat",
            "script_id": sid,
            "type": "filler_repeat",
            "steps": steps,
        })

        # 4) 跳稿：讲完第 1 句，跳过第 2 句，直接接第 3 句
        if len(cues) >= 3:
            spoken = cues[0].norm + cues[2].norm
            expected_pos = cues[2].char_end
            scenarios.append({
                "id": f"{sid}:skip_cue",
                "script_id": sid,
                "type": "skip_cue",
                "steps": [{
                    "kind": "skip_cue",
                    "text": spoken[-260:],
                    "expected_pos": expected_pos,
                    "expected_cue": script.cue_index_at(expected_pos),
                    "tol": max(3, int(cues[2].char_count * 0.2)),
                }],
            })

        # 5) 回退/重复旧内容：讲完第 1 句、讲第 2 句一半，又说回第 1 句前半。
        # 当前产品语义是“进度单向推进，自动对齐不回跳，重来由用户手动/语音指令触发”，
        # 因此这里评测的是“重复旧内容不误跳、保持原位”，而不是要求自动回退。
        if len(cues) >= 2:
            first = cues[0]
            second = cues[1]
            second_part_len = max(6, int(len(second.norm) * 0.45))
            second_part = second.norm[:second_part_len]
            expected_before = second.char_start + second_part_len
            restart_part = first.norm[: max(6, int(len(first.norm) * 0.6))]
            before_text = (first.norm + second_part)[-260:]
            after_text = (before_text + restart_part)[-260:]
            steps = [
                {
                    "kind": "before_backtrack",
                    "text": before_text,
                    "expected_pos": expected_before,
                    "expected_cue": script.cue_index_at(expected_before),
                    "tol": 2,
                },
                {
                    "kind": "backtrack_hold",
                    "text": after_text,
                    "expected_pos": expected_before,
                    "expected_cue": script.cue_index_at(expected_before),
                    "tol": 2,
                },
            ]
            scenarios.append({
                "id": f"{sid}:backtrack_hold",
                "script_id": sid,
                "type": "backtrack_hold",
                "steps": steps,
            })
    return scenarios


def run_alignment_benchmark(script_ids: Optional[list[str]] = None) -> dict[str, Any]:
    scripts = build_scripts()
    if script_ids:
        scripts = {k: v for k, v in scripts.items() if k in set(script_ids)}
    scenarios = build_alignment_scenarios(scripts)
    results = []
    all_pos_errors: list[float] = []
    all_align_ms: list[float] = []
    by_type: dict[str, list[dict[str, Any]]] = {}
    for scenario in scenarios:
        script = scripts[scenario["script_id"]]
        aligner = ScriptAligner(script)
        step_results = []
        for step in scenario["steps"]:
            t0 = time.perf_counter()
            res = aligner.update(step["text"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pos_err = abs(int(res.pos) - int(step["expected_pos"]))
            cue_ok = int(res.cue_index) == int(step["expected_cue"])
            pos_ok = pos_err <= int(step["tol"])
            entry = {
                "expected_cue": int(step["expected_cue"]),
                "actual_cue": int(res.cue_index),
                "expected_pos": int(step["expected_pos"]),
                "actual_pos": int(res.pos),
                "pos_error": pos_err,
                "tol": int(step["tol"]),
                "cue_ok": cue_ok,
                "pos_ok": pos_ok,
                "jump": res.jump or "",
                "confidence": _r(res.confidence, 3),
                "align_ms": _r(elapsed_ms, 3),
            }
            step_results.append(entry)
            all_pos_errors.append(float(pos_err))
            all_align_ms.append(elapsed_ms)
            by_type.setdefault(scenario["type"], []).append(entry)
        results.append({
            "id": scenario["id"],
            "script_id": scenario["script_id"],
            "type": scenario["type"],
            "steps": step_results,
            "cue_accuracy": _r(sum(1 for s in step_results if s["cue_ok"]) / max(1, len(step_results))),
            "pos_accuracy": _r(sum(1 for s in step_results if s["pos_ok"]) / max(1, len(step_results))),
            "pos_mae": _r(statistics.mean([s["pos_error"] for s in step_results]) if step_results else 0.0, 3),
        })

    def _summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(entries)
        return {
            "steps": n,
            "cue_accuracy": _r(sum(1 for e in entries if e["cue_ok"]) / n if n else 0.0),
            "pos_accuracy": _r(sum(1 for e in entries if e["pos_ok"]) / n if n else 0.0),
            "pos_mae": _r(statistics.mean([e["pos_error"] for e in entries]) if n else 0.0, 3),
            "align_ms_p50": _r(_percentile([e["align_ms"] for e in entries], 50), 3),
            "align_ms_p95": _r(_percentile([e["align_ms"] for e in entries], 95), 3),
        }

    all_entries = [e for entries in by_type.values() for e in entries]
    return {
        "scripts": len(scripts),
        "scenarios": results,
        "overall": {
            **_summary(all_entries),
            "scenario_count": len(results),
        },
        "by_type": {k: _summary(v) for k, v in sorted(by_type.items())},
    }


# ---------------------------------------------------------------------------
# 2. 会话级虚拟时钟仿真（卡顿→耳语链路）
# ---------------------------------------------------------------------------
class VirtualClock:
    def __init__(self, start: float = 1000.0):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t


class _EvalInfo:
    @staticmethod
    def to_dict() -> dict[str, Any]:
        return {"asr_ready": False, "asr_model": "eval-stub", "asr_type": "none", "vad_ready": False, "error": ""}


class EvalEngine:
    vad = None
    info = _EvalInfo()

    def new_stream(self):
        return object()

    def reset_stream(self, stream) -> None:
        pass

    def accept_and_decode(self, stream, samples):
        return "", False


class EvalTTS:
    available = False
    voices: list = []
    error = None

    def path_for(self, text, voice="xiaoyu", speed=0):
        return Path("_eval_never_exists_.wav")

    def cache_key(self, text, voice="xiaoyu", speed=0):
        return "eval-key"

    def url_for(self, text, voice="xiaoyu", speed=0):
        return None

    async def ensure_async(self, text, voice="xiaoyu", speed=0, timeout=8.0, priority=0, lane="main"):
        return None

    def close(self) -> None:
        pass


class EvalLLM:
    """会话仿真的提词替身：即时返回原句剩余/下一句，不联网、不加载模型。"""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls: list[tuple[int, int]] = []

    async def suggest(self, script: ScriptModel, cue_index: int, pos: int, mode: str = "auto", timeout_ms=None) -> Hint:
        self.calls.append((int(cue_index), int(pos)))
        if self.delay:
            await asyncio.sleep(self.delay)
        ci = max(0, min(len(script.cues) - 1, int(cue_index)))
        cue = script.cues[ci]
        next_cue = script.cues[ci + 1] if ci + 1 < len(script.cues) else None
        remaining = script.remaining_text(ci, pos)
        progress = script.cue_progress_at(pos)
        if next_cue and (progress >= 0.86 or len(normalize_text(remaining)) <= 3):
            target = next_cue
            text = next_cue.text
        else:
            target = cue
            text = (remaining or cue.text).strip()
        return Hint(
            text=text,
            provider="script",
            model="eval-stub",
            latency_ms=0,
            grounded=True,
            fallback=False,
            fallback_reason="",
            target_cue=target.index,
        )

    def status(self) -> dict[str, Any]:
        return {
            "available": False,
            "providers": [],
            "ollama": {"available": False, "model": "", "models": [], "prewarmed": False, "warming": False},
            "api": {"available": False, "base_url": "", "model": ""},
            "timeout_ms": 800,
            "error": "",
        }

    async def refresh_status(self) -> None:
        pass

    async def close(self) -> None:
        pass


class VirtualSession:
    """用虚拟时钟 + 手动 `_tick` 驱动真实 CoachSession，毫秒级跑完整卡顿场景。"""

    def __init__(self, script: ScriptModel, config: dict[str, Any]):
        self.clock = VirtualClock()
        self.events: list[dict[str, Any]] = []
        self.session = CoachSession(
            script,
            self._send,
            EvalEngine(),
            EvalTTS(),
            EvalLLM(delay=0.0),
            config,
        )
        self.session._now = self.clock  # type: ignore[method-assign]
        self.session._psutil_proc = None

    async def _send(self, message: dict[str, Any]) -> None:
        self.events.append(message)

    @staticmethod
    async def _drain(turns: int = 8) -> None:
        for _ in range(turns):
            await asyncio.sleep(0)

    async def start(self) -> None:
        await self.session.start()
        await self._drain()

    async def say(self, text: str) -> None:
        await self.session.sim_text(text, final=True)
        await self._drain()

    async def tick(self) -> None:
        self.clock.t += 0.1
        await self.session._tick()
        await self._drain()

    async def advance(self, seconds: float) -> None:
        steps = max(1, int(round(seconds / 0.1)))
        for _ in range(steps):
            await self.tick()

    def whispers(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") == "whisper"]

    async def wait_for_whisper(self, max_wait: float = 3.0) -> tuple[Optional[dict[str, Any]], float]:
        """返回 (whisper事件, 从当前时刻到耳语送达的虚拟延迟秒数)。"""
        start_t = self.clock.t
        before = len(self.whispers())
        steps = max(1, int(round(max_wait / 0.1)))
        for _ in range(steps):
            await self.tick()
            ws = self.whispers()
            if len(ws) > before:
                return ws[-1], self.clock.t - start_t
        return None, self.clock.t - start_t

    def close(self) -> None:
        self.session.close()


def _norm(text: str, script: ScriptModel) -> str:
    return normalize_for_script(text or "", script.language)


def _hint_targets_cue(whisper: dict[str, Any], script: ScriptModel, cue_index: int) -> bool:
    text_n = _norm(str(whisper.get("text") or ""), script)
    if not text_n:
        return False
    cue_n = script.cues[cue_index].norm
    return text_n == cue_n or cue_n.startswith(text_n) or text_n in cue_n


def _session_config(threshold: float = 1.2, repeat_limit: int = 1) -> dict[str, Any]:
    return {
        "threshold": threshold,
        "llm_mode": "script",
        "voice": "xiaoyu",
        "speed": 0,
        "whisper_enabled": True,
        "repeat_limit": repeat_limit,
        "hint_mode": "resume_stop",
        "scene_mode": "speech",
        "speaker_enabled": False,
        "speaker_threshold": 0.36,
    }


async def _run_session_case(case_id: str, script: ScriptModel, threshold: float, fn) -> dict[str, Any]:
    vs = VirtualSession(script, _session_config(threshold=threshold))
    try:
        await vs.start()
        record = await fn(vs, script)
        record["id"] = case_id
        record["script_id"] = script.id
        record["threshold"] = threshold
        record["whisper_count"] = len(vs.whispers())
        record["session_whisper_count"] = int(vs.session.stats.get("whisper_count", 0))
        return record
    finally:
        vs.close()


async def _fluent_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    for cue in script.cues:
        await vs.say(cue.norm)
        await vs.advance(0.5)
    observed = len(vs.whispers())
    return {
        "kind": "fluent",
        "expected_whispers": 0,
        "observed_whispers": observed,
        "triggered_ok": observed == 0,
        "target_ok": True,
        "latency_ms": None,
        "note": "逐句顺读、句间停顿 0.5s（小于阈值 1.2s）不应触发耳语",
    }


async def _stall_mid_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    cue = script.cues[0]
    cut = max(6, int(cue.char_count * 0.35))
    await vs.say(cue.norm[:cut])
    w, latency = await vs.wait_for_whisper(3.0)
    target_ok = bool(w) and int(w.get("cue_index", -1)) == 0 and _hint_targets_cue(w, script, 0)
    return {
        "kind": "stall_mid",
        "expected_whispers": 1,
        "observed_whispers": len(vs.whispers()),
        "triggered_ok": w is not None,
        "target_ok": target_ok,
        "latency_ms": _r(latency * 1000.0, 1) if w else None,
        "note": f"讲到第 1 句约 {cut} 字后停顿，应提示该句剩余内容",
    }


async def _stall_after_cue_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    await vs.say(script.cues[0].norm)
    w, latency = await vs.wait_for_whisper(3.0)
    target_ok = bool(w) and int(w.get("cue_index", -1)) == 1 and _hint_targets_cue(w, script, 1)
    return {
        "kind": "stall_after_cue",
        "expected_whispers": 1,
        "observed_whispers": len(vs.whispers()),
        "triggered_ok": w is not None,
        "target_ok": target_ok,
        "latency_ms": _r(latency * 1000.0, 1) if w else None,
        "note": "讲完第 1 句后停顿，应提示第 2 句",
    }


async def _threshold_precision_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    threshold = 1.2
    cue = script.cues[0]
    await vs.say(cue.norm[: max(6, int(cue.char_count * 0.3))])
    await vs.advance(threshold - 0.2)  # 1.0s：未到阈值
    early = len(vs.whispers())
    w, latency = await vs.wait_for_whisper(1.5)
    observed = len(vs.whispers())
    return {
        "kind": "threshold_precision",
        "expected_whispers": 1,
        "observed_whispers": observed,
        "triggered_ok": early == 0 and w is not None,
        "target_ok": bool(w),
        "latency_ms": _r((1.0 + latency) * 1000.0, 1) if w else None,
        "note": "阈值前 0.2s 不应触发，越过阈值后应立即触发",
    }


async def _repeat_limit_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    threshold = 1.2
    await vs.say(script.cues[0].norm)
    w, latency = await vs.wait_for_whisper(3.0)
    await vs.advance(threshold * 2.5 + 1.0)
    observed = len(vs.whispers())
    return {
        "kind": "repeat_limit",
        "expected_whispers": 1,
        "observed_whispers": observed,
        "triggered_ok": w is not None and observed == 1,
        "target_ok": bool(w) and int(w.get("cue_index", -1)) == 1,
        "latency_ms": _r(latency * 1000.0, 1) if w else None,
        "note": "repeat_limit=1：同一轮停顿内提示一次后不应再次提醒",
    }


async def _resume_after_whisper_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    cue = script.cues[0]
    cut = max(6, int(cue.char_count * 0.35))
    await vs.say(cue.norm[:cut])
    w, latency = await vs.wait_for_whisper(3.0)
    # 讲者接上剩余内容，随后只安静 0.5s，不应再触发新的耳语
    await vs.say(cue.norm[cut:])
    await vs.advance(0.5)
    observed = len(vs.whispers())
    return {
        "kind": "resume_after_whisper",
        "expected_whispers": 1,
        "observed_whispers": observed,
        "triggered_ok": w is not None and observed == 1,
        "target_ok": bool(w),
        "latency_ms": _r(latency * 1000.0, 1) if w else None,
        "note": "提示后讲者接上剩余内容，不应在同一场景重复触发",
    }


async def _skip_then_stall_case(vs: VirtualSession, script: ScriptModel) -> dict[str, Any]:
    if len(script.cues) < 4:
        # 没有足够句子时退化为“跳过一句后停顿”
        await vs.say(script.cues[0].norm)
        await vs.advance(0.3)
        return {
            "kind": "skip_then_stall",
            "expected_whispers": 0,
            "observed_whispers": len(vs.whispers()),
            "triggered_ok": True,
            "target_ok": True,
            "latency_ms": None,
            "note": "稿本不足 4 句，跳过该用例",
        }
    await vs.say(script.cues[0].norm)
    await vs.advance(0.2)
    await vs.say(script.cues[2].norm)  # 跳过第 2 句，直接讲第 3 句
    w, latency = await vs.wait_for_whisper(3.0)
    target_ok = bool(w) and int(w.get("cue_index", -1)) == 3 and _hint_targets_cue(w, script, 3)
    return {
        "kind": "skip_then_stall",
        "expected_whispers": 1,
        "observed_whispers": len(vs.whispers()),
        "triggered_ok": w is not None,
        "target_ok": target_ok,
        "latency_ms": _r(latency * 1000.0, 1) if w else None,
        "note": "讲完第 1 句后直接跳到第 3 句并停顿，应提示第 4 句",
    }


SESSION_CASES = [
    ("fluent", _fluent_case),
    ("stall_mid", _stall_mid_case),
    ("stall_after_cue", _stall_after_cue_case),
    ("threshold_precision", _threshold_precision_case),
    ("repeat_limit", _repeat_limit_case),
    ("resume_after_whisper", _resume_after_whisper_case),
    ("skip_then_stall", _skip_then_stall_case),
]


async def _run_session_benchmark_async(script_ids: Optional[list[str]] = None) -> dict[str, Any]:
    scripts = build_scripts()
    if script_ids:
        scripts = {k: v for k, v in scripts.items() if k in set(script_ids)}
    cases: list[dict[str, Any]] = []
    for sid, script in scripts.items():
        for case_name, fn in SESSION_CASES:
            if case_name == "fluent" and sid not in ("zh_lecture", "en_speech"):
                continue
            if case_name == "skip_then_stall" and len(script.cues) < 4:
                continue
            cases.append(await _run_session_case(f"{sid}:{case_name}", script, 1.2, fn))
    latencies = [float(c["latency_ms"]) for c in cases if c.get("latency_ms") is not None]
    expected_cases = [c for c in cases if int(c.get("expected_whispers", 0)) > 0]
    no_whisper_cases = [c for c in cases if int(c.get("expected_whispers", 0)) == 0]
    false_cases = [
        c for c in no_whisper_cases
        if int(c.get("observed_whispers", 0)) > 0
    ]
    missing_cases = [c for c in expected_cases if not c.get("triggered_ok")]
    target_cases = [c for c in expected_cases if c.get("triggered_ok")]
    target_ok_count = sum(1 for c in target_cases if c.get("target_ok"))
    extra_cases = [
        c for c in cases
        if int(c.get("observed_whispers", 0)) > int(c.get("expected_whispers", 0))
    ]
    return {
        "cases": cases,
        "overall": {
            "case_count": len(cases),
            "expected_trigger_cases": len(expected_cases),
            "no_whisper_cases": len(no_whisper_cases),
            "false_whisper_cases": len(false_cases),
            "false_whisper_rate": _r(len(false_cases) / len(no_whisper_cases) if no_whisper_cases else 0.0),
            "stall_trigger_recall": _r((len(expected_cases) - len(missing_cases)) / len(expected_cases) if expected_cases else 0.0),
            "target_accuracy": _r(target_ok_count / len(target_cases) if target_cases else 0.0),
            "extra_whisper_cases": len(extra_cases),
            "trigger_latency_ms_p50": _r(_percentile(latencies, 50), 1),
            "trigger_latency_ms_p95": _r(_percentile(latencies, 95), 1),
        },
    }


def run_session_benchmark(script_ids: Optional[list[str]] = None) -> dict[str, Any]:
    return asyncio.run(_run_session_benchmark_async(script_ids))


# ---------------------------------------------------------------------------
# 3. 可选：LLM 精炼关键词质量与耗时
# ---------------------------------------------------------------------------
async def _run_llm_hint_benchmark_async(script_ids: Optional[list[str]] = None,
                                        timeout_s: float = 60.0) -> dict[str, Any]:
    all_scripts = build_scripts()
    if script_ids:
        all_scripts = {k: v for k, v in all_scripts.items() if k in set(script_ids)}
    svc = LLMService()
    try:
        await svc.refresh_status()
        available = bool(svc.ollama_ok or svc.api_ok)
        if not available:
            return {"available": False, "reason": "未检测到可用 Ollama/API 模型", "rows": [], "overall": {}}
        rows = []
        ratios: list[float] = []
        accepted = 0
        total_cues = 0
        total_seconds = 0.0
        for sid, script in all_scripts.items():
            t0 = time.perf_counter()
            try:
                hints = await asyncio.wait_for(svc.prepare_condensed_hints(script), timeout=timeout_s)
            except Exception as exc:
                rows.append({"script_id": sid, "cues": len(script.cues), "accepted": 0, "coverage": 0.0,
                             "compression_ratio": None, "model": "", "seconds": _r(time.perf_counter() - t0, 2),
                             "error": str(exc)})
                total_cues += len(script.cues)
                continue
            elapsed = time.perf_counter() - t0
            model = svc.condensed_model_for(script)
            script_ratios = []
            for cue in script.cues:
                hint = hints.get(cue.index)
                if hint is None or not cue.norm:
                    continue
                script_ratios.append(len(hint.norm) / max(1, len(cue.norm)))
            ratios.extend(script_ratios)
            n_acc = len(hints)
            accepted += n_acc
            total_cues += len(script.cues)
            total_seconds += elapsed
            rows.append({
                "script_id": sid,
                "cues": len(script.cues),
                "accepted": n_acc,
                "coverage": _r(n_acc / max(1, len(script.cues))),
                "compression_ratio": _r(statistics.mean(script_ratios)) if script_ratios else None,
                "model": model,
                "seconds": _r(elapsed, 2),
                "error": "",
            })
        return {
            "available": True,
            "model_default": svc.ollama_model if svc.ollama_ok else getattr(svc, "api_ok", "") and "api",
            "rows": rows,
            "overall": {
                "cues": total_cues,
                "accepted": accepted,
                "coverage": _r(accepted / total_cues if total_cues else 0.0),
                "mean_compression_ratio": _r(statistics.mean(ratios)) if ratios else None,
                "total_seconds": _r(total_seconds, 2),
                "seconds_per_cue": _r(total_seconds / max(1, total_cues), 3),
            },
        }
    finally:
        await svc.close()


def run_llm_hint_benchmark(script_ids: Optional[list[str]] = None, timeout_s: float = 60.0) -> dict[str, Any]:
    return asyncio.run(_run_llm_hint_benchmark_async(script_ids, timeout_s))


# ---------------------------------------------------------------------------
# 报告渲染
# ---------------------------------------------------------------------------
def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# X EarWhisper 自动化评测基线报告")
    lines.append("")
    lines.append(f"- 生成时间：{report.get('generated_at', '')}")
    lines.append(f"- 运行环境：{report.get('environment', {}).get('platform', '')} / Python {report.get('environment', {}).get('python', '')}")
    lines.append("")
    lines.append("## 1. 对齐器离线回放")
    lines.append("")
    align = report.get("alignment", {})
    ov = align.get("overall", {})
    lines.append(f"- 稿本数：{align.get('scripts', 0)}，场景数：{ov.get('scenario_count', 0)}，步骤数：{ov.get('steps', 0)}")
    lines.append(f"- 句级准确率：**{ov.get('cue_accuracy', 0) * 100:.1f}%**，位置容差内准确率：**{ov.get('pos_accuracy', 0) * 100:.1f}%**，位置 MAE：**{ov.get('pos_mae', 0)}** 字")
    lines.append(f"- 单步对齐耗时：p50 **{ov.get('align_ms_p50', 0)} ms** / p95 **{ov.get('align_ms_p95', 0)} ms**")
    lines.append("")
    lines.append("| 场景类型 | 步骤 | 句级准确率 | 位置容差内 | 位置 MAE | p95 耗时(ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, item in align.get("by_type", {}).items():
        lines.append(
            f"| {name} | {item.get('steps', 0)} | {item.get('cue_accuracy', 0) * 100:.1f}% | "
            f"{item.get('pos_accuracy', 0) * 100:.1f}% | {item.get('pos_mae', 0)} | {item.get('align_ms_p95', 0)} |"
        )
    lines.append("")
    lines.append("## 2. 会话级虚拟时钟仿真（卡顿→耳语）")
    lines.append("")
    sess = report.get("session", {})
    sov = sess.get("overall", {})
    lines.append(f"- 场景数：{sov.get('case_count', 0)}；预期触发场景：{sov.get('expected_trigger_cases', 0)}；不应触发场景：{sov.get('no_whisper_cases', 0)}")
    lines.append(f"- 卡顿触发召回率：**{sov.get('stall_trigger_recall', 0) * 100:.1f}%**；顺读误触发率：**{sov.get('false_whisper_rate', 0) * 100:.1f}%**；目标句正确率：**{sov.get('target_accuracy', 0) * 100:.1f}%**")
    lines.append(f"- 触发延迟（虚拟时钟）：p50 **{sov.get('trigger_latency_ms_p50', 0)} ms** / p95 **{sov.get('trigger_latency_ms_p95', 0)} ms**；超量重复提醒场景：{sov.get('extra_whisper_cases', 0)}")
    lines.append("")
    lines.append("| 用例 | 预期 | 实际 | 触发/行为符合 | 目标正确 | 延迟(ms) |")
    lines.append("|---|---:|---:|---|---|---:|")
    for c in sess.get("cases", []):
        lines.append(
            f"| {c.get('id')} | {c.get('expected_whispers', 0)} | {c.get('observed_whispers', 0)} | "
            f"{'✓' if c.get('triggered_ok') else '✗'} | {'✓' if c.get('target_ok') else '✗'} | "
            f"{c.get('latency_ms') if c.get('latency_ms') is not None else '-'} |"
        )
    lines.append("")
    lines.append("## 3. LLM 精炼关键词评测（可选）")
    lines.append("")
    llm = report.get("llm_condensed")
    if not llm:
        lines.append("未启用 `--with-llm`，本次未运行 LLM 关键词生成评测。")
    elif not llm.get("available"):
        lines.append(f"未检测到可用模型：{llm.get('reason', '')}")
    else:
        lov = llm.get("overall", {})
        lines.append(f"- 句子数：{lov.get('cues', 0)}；有效关键词覆盖：{lov.get('accepted', 0)}（{lov.get('coverage', 0) * 100:.1f}%）；平均压缩率：{lov.get('mean_compression_ratio')}；总耗时：{lov.get('total_seconds')} s")
        lines.append("")
        lines.append("| 稿本 | 句数 | 有效 | 覆盖率 | 平均压缩率 | 模型 | 耗时(s) |")
        lines.append("|---|---:|---:|---:|---:|---|---:|")
        for r in llm.get("rows", []):
            lines.append(
                f"| {r.get('script_id')} | {r.get('cues', 0)} | {r.get('accepted', 0)} | "
                f"{r.get('coverage', 0) * 100:.1f}% | {r.get('compression_ratio')} | {r.get('model', '') or '-'} | {r.get('seconds', 0)} |"
            )
    lines.append("")
    lines.append("## 指标说明")
    lines.append("")
    lines.append("- 对齐器评测直接驱动 `ScriptAligner.update()`，位置为规范化字符坐标；`pos_mae` 越小越接近真实讲稿位置。")
    lines.append("- 会话评测用虚拟时钟驱动真实 `CoachSession._tick()`，不依赖真实麦克风与大模型，结果可复现；延迟为虚拟时钟从当前时刻到耳语事件送达的耗时。")
    lines.append("- LLM 关键词评测复用 `LLMService.prepare_condensed_hints()`，覆盖率=通过原稿子序列校验的句子数/总句数，压缩率=关键词规范化长度/原句规范化长度。")
    lines.append("")
    return "\n".join(lines)


def build_report(script_ids: Optional[list[str]] = None, with_llm: bool = False, llm_timeout: float = 60.0) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "alignment": run_alignment_benchmark(script_ids),
        "session": run_session_benchmark(script_ids),
    }
    if with_llm:
        report["llm_condensed"] = run_llm_hint_benchmark(script_ids, timeout_s=llm_timeout)
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="X EarWhisper 自动化评测基准")
    parser.add_argument("--out", type=str, default="", help="Markdown 报告输出路径")
    parser.add_argument("--json", type=str, default="", help="JSON 结果输出路径")
    parser.add_argument("--with-llm", action="store_true", help="同时运行本地 LLM 精炼关键词评测")
    parser.add_argument("--llm-timeout", type=float, default=60.0, help="LLM 单个稿本评测超时秒数")
    parser.add_argument("--scripts", type=str, default="", help="逗号分隔的稿本 id，默认全部")
    args = parser.parse_args(argv)
    script_ids = [s.strip() for s in args.scripts.split(",") if s.strip()] or None
    report = build_report(script_ids=script_ids, with_llm=args.with_llm, llm_timeout=args.llm_timeout)
    md = render_markdown(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md + "\n", encoding="utf-8")
    else:
        print(md)
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out:
        print(f"report written: {args.out}")
    if args.json:
        print(f"json written: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
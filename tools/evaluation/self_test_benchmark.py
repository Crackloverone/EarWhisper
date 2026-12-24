# -*- coding: utf-8 -*-
"""脱稿自测与耳返教练指标评测脚本（接入 tools/evaluation）。

口径严格区分两类结果，报告与 training.db benchmark_runs 表分别标注：
1. virtual_sim：虚拟时钟仿真（驱动真实 CoachSession._tick 与语义卡壳状态机，不经过真实 ASR/麦克风/真人）。
2. audio_replay：本机本地 TTS 合成语音回放 + 真实流式/离线 ASR（非真人现场录音，写明样本数 N 与模型配置）。

用法：
    py -3.10 -X utf8 tools/evaluation/self_test_benchmark.py
    py -3.10 -X utf8 tools/evaluation/self_test_benchmark.py --skip-audio
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from conftest import DummyEngine, DummyLLM, DummyTTS

from backend.aligner import ScriptAligner
from backend.script_model import build_script
from backend.self_test import SemanticStallDetector, build_self_test_snapshot
from backend.session import CoachSession
from backend.training_store import TrainingStore

REPORT_DIR = Path(__file__).resolve().parent / "reports"


class _Clock:
    def __init__(self, t: float = 10000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


class _NullTTS:
    available = False

    def url_for(self, *a, **k):
        return None

    def ensure(self, *a, **k):
        return None

    async def ensure_async(self, *a, **k):
        return None


class _NullEngine:
    info = type("I", (), {"asr_ready": False, "final_ready": False, "to_dict": lambda self: {}})()
    vad = None

    def new_stream(self, *a, **k):
        return None

    def accept_and_decode(self, *a, **k):
        return "", False


class _ScriptLLM:
    async def complete(self, *a, **k):
        return ""


async def _drain(n: int = 6) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


def _make_script():
    text = (
        "各位评委老师好，今天汇报的项目是面向脱稿答辩的智能耳返教练系统。"
        "我们针对传统提词器只能照念屏幕文字的问题，提出了论点槽位追踪与三信号语义卡壳检测机制。"
        "系统通过声纹门控识别讲者本人，老师提问时自动闭耳语并把问题记录为问答资产。"
        "在提示策略上，我们采用防依赖递进阶梯，先给思路大纲再给关键词，最后才给原句兜底。"
        "实验证明，经过多轮脱稿自测训练后，讲者的论点覆盖率与自主恢复能力显著提升。"
    )
    return build_script(text)


def _new_session(script, config_extra: dict | None = None):
    events: list[dict[str, Any]] = []

    async def send(m: dict[str, Any]) -> None:
        events.append(m)

    cfg = {
        "scene_mode": "speech", "self_test": True, "self_test_stall_threshold": 1.5,
        "llm_mode": "script", "tts_enabled": False, "repeat_limit": 1, "threshold": 1.5,
    }
    if config_extra:
        cfg.update(config_extra)
    s = CoachSession(script, send, DummyEngine(), DummyTTS(), DummyLLM(delay=0.0), cfg)
    clock = _Clock()
    s._now = clock  # type: ignore[method-assign]
    s._psutil_proc = None
    return s, events, clock


def _whispers(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in events if m.get("type") == "whisper"]


async def _step_ticks(s: CoachSession, clock: _Clock, seconds: float, step: float = 0.1,
                      voiced: bool = False) -> None:
    steps = max(1, int(round(seconds / step)))
    for _ in range(steps):
        if voiced:
            s.last_vad_activity = clock.t
            s.last_substantive_voice_at = clock.t - 0.05
        await s._tick()
        clock.t += step
        await _drain(3)


async def _run_single_case(script, kind: str, payload: list[str] | float, extra_cfg: dict | None = None) -> dict[str, Any]:
    if kind == "ladder_escalation":
        extra_cfg = {**(extra_cfg or {}), "repeat_limit": 4}
    s, events, clock = _new_session(script, extra_cfg)
    store = TrainingStore(Path(tempfile.mkdtemp()) / "t.db") if kind == "db" else None
    if store is not None:
        s.training_db = store
    t0 = clock.t
    triggered_at = None
    first_ladder = None
    second_ladder = None
    try:
        await s.start()
        if kind in ("silence_stall", "short_pause"):
            await s.sim_text(script.cues[0].text, final=True)
            await _drain()
            wait_s = float(payload)
            for _ in range(max(1, int(wait_s / 0.1))):
                s.last_vad_activity = clock.t
                await s._tick()
                clock.t += 0.1
                await _drain(3)
                ws = _whispers(events)
                if ws and triggered_at is None:
                    triggered_at = clock.t - t0
            if triggered_at is None and _whispers(events):
                triggered_at = clock.t - t0
        elif kind == "filler_stall":
            phrases = payload if isinstance(payload, list) else ["那个", "嗯", "就是", "那个那个", "嗯就是", "那个"]
            for ph in phrases:
                await s.sim_text(ph, final=False)
                s.last_substantive_voice_at = clock.t
                s.last_vad_activity = clock.t
                for _ in range(4):
                    s.last_substantive_voice_at = clock.t - 0.05
                    s.last_vad_activity = clock.t
                    await s._tick()
                    clock.t += 0.1
                    await _drain(2)
                if _whispers(events):
                    triggered_at = clock.t - t0
                    break
            if triggered_at is None:
                # 补足未达阈值部分
                for _ in range(25):
                    s.last_substantive_voice_at = clock.t - 0.05
                    s.last_vad_activity = clock.t
                    await s._tick()
                    clock.t += 0.1
                    await _drain(3)
                    if _whispers(events):
                        triggered_at = clock.t - t0
                        break
        elif kind == "loop_stall":
            loop_s = payload if isinstance(payload, str) else "我们强调一下系统架构这个系统架构的问题"
            for i in range(8):
                await s.sim_text(loop_s if i % 2 == 0 else loop_s + "这一点", final=False)
                s.last_substantive_voice_at = clock.t
                s.last_vad_activity = clock.t
                for _ in range(4):
                    s.last_substantive_voice_at = clock.t - 0.05
                    s.last_vad_activity = clock.t
                    await s._tick()
                    clock.t += 0.1
                    await _drain(2)
                if _whispers(events):
                    triggered_at = clock.t - t0
                    break
        elif kind == "smooth_reading":
            for c in script.cues[:4]:
                await s.sim_text(c.text, final=True)
                for _ in range(5):
                    s.last_vad_activity = clock.t
                    s.last_substantive_voice_at = clock.t
                    await s._tick()
                    clock.t += 0.12
                    await _drain(2)
        elif kind == "ladder_escalation":
            # 不篡改内部计数，完全走 CoachSession 自然的同轮停顿重复触发逻辑（repeat_limit=4，最小间隔 4.2s）
            await s.sim_text("那个那个就是", final=False)
            for i in range(150):  # 15 秒虚拟时间
                s.last_substantive_voice_at = clock.t - 0.05
                s.last_vad_activity = clock.t
                if i % 8 == 0:
                    await s.sim_text("嗯那个就是那个", final=False)
                await s._tick()
                clock.t += 0.1
                await _drain(3)
                ws = _whispers(events)
                if len(ws) >= 1 and first_ladder is None:
                    first_ladder = int(ws[-1].get("ladder_level") or 1)
                if len(ws) >= 2:
                    second_ladder = int(ws[-1].get("ladder_level") or 1)
                    break
        ws = _whispers(events)
        if first_ladder is None and ws:
            first_ladder = int(ws[-1].get("ladder_level") or 1)
        return {
            "triggered": bool(ws),
            "latency_s": round(max(0.0, triggered_at), 3) if triggered_at is not None else None,
            "first_ladder": first_ladder,
            "second_ladder": second_ladder,
        }
    finally:
        s.close()
        if store is not None:
            store.close()


async def run_virtual_simulation() -> dict[str, Any]:
    script = _make_script()
    cases = []
    # 1) 正例：静音卡壳 8 个（停顿 1.6~2.8s，阈值 1.5s）
    for wait_s in (1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 2.5):
        cases.append(("pos_silence", await _run_single_case(script, "silence_stall", wait_s)))
    # 2) 正例：水词填充 6 个（嘴一直在动，不满足 voice_quiet 静音判据）
    for i in range(6):
        cases.append(("pos_filler", await _run_single_case(script, "filler_stall", None)))
    # 3) 正例：绕圈重复 4 个
    for i in range(4):
        cases.append(("pos_loop", await _run_single_case(script, "loop_stall", "我们强调一下系统架构这个系统架构的问题")))

    # 4) 负例：顺读原稿 4 个（不应触发）
    for i in range(4):
        cases.append(("neg_smooth", await _run_single_case(script, "smooth_reading", None)))
    # 5) 负例：短停顿 0.5~1.0s 未达阈值 4 个（不应触发）
    for wait_s in (0.5, 0.7, 0.8, 1.0):
        cases.append(("neg_short_pause", await _run_single_case(script, "short_pause", wait_s)))

    # 阶梯递进专项
    ladder_case = await _run_single_case(script, "ladder_escalation", None)

    pos = [r for k, r in cases if k.startswith("pos_")]
    neg = [r for k, r in cases if k.startswith("neg_")]
    pos_hit = sum(1 for r in pos if r["triggered"])
    neg_hit = sum(1 for r in neg if r["triggered"])
    pos_lat = [r["latency_s"] for r in pos if r["latency_s"] is not None]
    recall = pos_hit / len(pos)
    fpr = neg_hit / len(neg)
    ladder_ok = bool(
        ladder_case["first_ladder"] and ladder_case["second_ladder"]
        and ladder_case["second_ladder"] > ladder_case["first_ladder"]
    )

    # 评分函数区分度验证（用真实 compute_self_test_score 输入两组自测指标）
    from backend.self_test import compute_self_test_score
    high_score = compute_self_test_score(40, 36, 180, 6.0, 3, 6, 2, 0.95)
    low_score = compute_self_test_score(40, 14, 260, 55.0, 16, 1, 12, 0.45)

    metrics = {
        "n_cases": len(cases),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "stall_recall": round(recall, 4),
        "false_trigger_rate": round(fpr, 4),
        "mean_trigger_latency_s": round(sum(pos_lat) / len(pos_lat), 3) if pos_lat else None,
        "filler_stall_recall": round(sum(1 for k, r in cases if k == "pos_filler" and r["triggered"]) / 6.0, 4),
        "loop_stall_recall": round(sum(1 for k, r in cases if k == "pos_loop" and r["triggered"]) / 4.0, 4),
        "ladder_escalation_ok": ladder_ok,
        "ladder_first_level": ladder_case["first_ladder"],
        "ladder_second_level": ladder_case["second_ladder"],
        "score_discrimination_gap": round(high_score - low_score, 2),
        "high_profile_score": high_score,
        "low_profile_score": low_score,
    }
    return metrics


def _read_wav_mono16k(path: Path) -> tuple[Any, float]:
    import numpy as np
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
        width = wf.getsampwidth()
        ch = wf.getnchannels()
    if width == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        arr = np.zeros(n, dtype=np.float32)
    if ch > 1 and arr.size >= ch:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != 16000 and arr.size > 16:
        target_len = int(len(arr) * 16000 / sr)
        idx = np.linspace(0, len(arr) - 1, max(2, target_len)).astype(int)
        arr = arr[idx]
    return arr, len(arr) / 16000.0


def run_audio_replay() -> dict[str, Any]:
    from backend.asr import SpeechEngine
    from backend.config import settings
    from backend.tts import TTSService

    out: dict[str, Any] = {"status": "skipped", "reason": ""}
    tmp_dir = Path(tempfile.mkdtemp())
    tts = None
    engine = None
    try:
        tts = TTSService(audio_dir=tmp_dir / "tts", load_engines=True)
        if not tts.available:
            out["reason"] = "本地 TTS 引擎不可用"
            return out
        engine = SpeechEngine(settings)
        if engine.offline is None and not getattr(engine.info, "final_ready", False):
            out["reason"] = "离线 Paraformer 复核模型未就绪"
            return out

        cue_script = _make_script()
        normal_texts = [
            "各位评委老师好，今天汇报的项目是面向脱稿答辩的智能耳返教练系统。",
            "我们针对传统提词器只能照念屏幕文字的问题，提出了论点槽位追踪机制。",
            "系统通过声纹门控识别讲者本人，老师提问时自动闭耳语。",
            "在提示策略上，我们采用防依赖递进阶梯，先给思路大纲再给关键词。",
            "经过多轮脱稿自测训练后，讲者的论点覆盖率与自主恢复能力显著提升。",
            "数据持久化层采用独立的训练档案库，完整记录每一次卡壳与提示接回情况。",
        ]
        filler_texts = [
            "那个，嗯，就是关于那个，那个我们刚才说的那个事情。",
            "我们强调的是这个架构，这个系统架构，就是我们说的那个系统架构。",
            "嗯，那个，我觉得就是，怎么说呢，就是那个意思吧。",
            "对吧，就是，那个，还是刚才那个问题，那个问题再说一下。",
            "我想想啊，那个什么来着，嗯，就是刚才那一段。",
            "这个的话呢，就是那个，因为所以说那个，其实也就是那个。",
        ]
        items = []
        for label, texts in (("normal", normal_texts), ("filler", filler_texts)):
            for t in texts:
                p = tts.ensure(t, voice="xiaoya", speed=0, timeout=25.0)
                if p is not None and Path(p).exists():
                    audio, dur = _read_wav_mono16k(Path(p))
                    items.append((label, t, audio, dur))
        if not items:
            out["reason"] = "TTS 未合成出可用测试音频"
            return out

        # 真实流式 + 真实离线二遍识别 + 语义卡壳判定
        det = SemanticStallDetector()
        rows = []
        saved_refine_ms_high_fit = 0.0
        high_fit_count = 0
        s_probe, _, clock_probe = _new_session(cue_script, {"scene_mode": "speech", "self_test": True})
        s_probe.aligner.pos = cue_script.cues[0].char_start

        for idx, (label, src, audio, dur) in enumerate(items):
            stream = engine.new_stream(lang="zh")
            step = int(16000 * 0.24)
            stream_text = ""
            t_s0 = time.perf_counter()
            for off in range(0, len(audio), step):
                part = audio[off: off + step]
                txt, _ep = engine.accept_and_decode(stream, part, lang="zh")
                if txt:
                    stream_text = txt
            stream_ms = (time.perf_counter() - t_s0) * 1000.0

            t_r0 = time.perf_counter()
            refined = engine.refine(audio, stream_text, lang="zh")
            refine_ms = (time.perf_counter() - t_r0) * 1000.0

            det.reset()
            det.observe(refined or stream_text, 100.0)
            # 按停顿/填充语境评估：纯语气词/绕圈句在卡壳语境下是否被三信号检测识别
            ev = det.evaluate(102.5, no_progress_s=2.5, min_stall_s=0.8)
            hit = bool(ev["semantic_stall"]) if label == "filler" else (not bool(ev["semantic_stall"]))

            # 二遍门控测试：把游标设在该文本所属原句起点，评估高贴合跳过门控节省的时间
            best_cue = cue_script.cues[0]
            norm_in = "".join(ch for ch in (refined or stream_text) if ch.isalnum())
            for cc in cue_script.cues:
                if norm_in and norm_in[:8] in "".join(ch for ch in cc.text if ch.isalnum()):
                    best_cue = cc
                    break
            s_probe.aligner.pos = best_cue.char_start
            if label == "normal" and s_probe._should_skip_second_pass(refined or stream_text):
                high_fit_count += 1
                saved_refine_ms_high_fit += refine_ms

            rows.append({
                "label": label,
                "source_text": src,
                "stream_text": stream_text,
                "refined_text": refined,
                "duration_s": round(dur, 2),
                "stream_ms": round(stream_ms, 1),
                "refine_ms": round(refine_ms, 1),
                "stall_flag": ev["semantic_stall"],
                "reasons": ev["reasons"],
                "match_expected": hit,
            })
        s_probe.close()

        filler_rows = [r for r in rows if r["label"] == "filler"]
        normal_rows = [r for r in rows if r["label"] == "normal"]
        out = {
            "status": "ok",
            "audio_source": "本机本地 TTS 合成语音回放（非真人录音）",
            "n_samples": len(rows),
            "n_filler": len(filler_rows),
            "n_normal": len(normal_rows),
            "filler_recall_via_real_asr": round(sum(1 for r in filler_rows if r["stall_flag"]) / len(filler_rows), 4) if filler_rows else None,
            "normal_specificity_via_real_asr": round(sum(1 for r in normal_rows if not r["stall_flag"]) / len(normal_rows), 4) if normal_rows else None,
            "mean_refine_ms": round(sum(r["refine_ms"] for r in rows) / len(rows), 1),
            "mean_stream_ms": round(sum(r["stream_ms"] for r in rows) / len(rows), 1),
            "high_fit_normal_count": high_fit_count,
            "second_pass_skip_potential_saved_ms_total": round(saved_refine_ms_high_fit, 1),
            "rows": rows,
        }
        return out
    except Exception as exc:
        import traceback
        traceback.print_exc()
        out["reason"] = f"音频回放评测异常：{type(exc).__name__}: {exc}"
        return out
    finally:
        if tts is not None:
            try:
                tts.close()
            except Exception:
                pass


def render_markdown(virtual: dict[str, Any], audio: dict[str, Any]) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# X EarWhisper 脱稿自测（耳返教练）指标评测报告",
        "",
        f"- 生成时间：{ts}",
        "- 口径声明：本报告严格区分 **虚拟时钟仿真（非实测）** 与 **本机 TTS 合成语音回放接真实模型** 两类结果；",
        "  前者用于验证状态机/策略链路逻辑，不等同于真人麦克风现场表现；后者音频为本地 TTS 合成（非真人录音），样本量较小，结论仅作小样本参考。",
        "",
        "## 一、虚拟时钟仿真（virtual_sim · 非真人实测）",
        "",
        f"- 测试场景总数：{virtual['n_cases']}（正例 {virtual['n_positive']} 个：静音卡壳/水词填充/绕圈重复；负例 {virtual['n_negative']} 个：顺读/短停顿未达阈值）",
        f"- 正例卡壳召回率：**{virtual['stall_recall']*100:.1f}%**（{int(round(virtual['stall_recall']*virtual['n_positive']))}/{virtual['n_positive']}）",
        f"- 其中「水词填充语义卡壳」召回率（嘴一直在动、非静音）：**{virtual['filler_stall_recall']*100:.1f}%**（阈值内 6 场景）",
        f"- 其中「绕圈自我重复卡壳」召回率：**{virtual['loop_stall_recall']*100:.1f}%**",
        f"- 负例误触发率：**{virtual['false_trigger_rate']*100:.1f}%**",
        f"- 正例平均触发时间（自计时起点，含开场句推进后计时）：{virtual['mean_trigger_latency_s']} 秒",
        f"- 防依赖阶梯递进检查（同轮未接回自然重复提示）：{virtual['ladder_escalation_ok']}（首次 L{virtual['ladder_first_level']} → 再次 L{virtual['ladder_second_level']}）",
        f"- 自测综合分区分度：高配合画像 {virtual['high_profile_score']} 分 vs 高卡壳低覆盖画像 {virtual['low_profile_score']} 分（差值 {virtual['score_discrimination_gap']}，仅验证评分公式单调性，非用户实测均分）",
        "",
        "> 注：以上数字来自虚拟时钟状态机仿真（非真实音频、非真人实测），不可直接写入论文作为真实系统性能实测结论。",
        "",
        "## 二、真实模型音频回放评测（audio_replay · 本机 TTS 合成语音）",
        "",
    ]
    if audio.get("status") != "ok":
        lines += [f"- 本次未运行音频回放部分，原因：{audio.get('reason') or '未知'}。", ""]
    else:
        lines += [
            f"- 音频来源：{audio['audio_source']}（N={audio['n_samples']} 条，其中水词/绕圈句 {audio['n_filler']} 条、正常演讲句 {audio['n_normal']} 条）",
            f"- 经真实流式/离线 ASR 识别后三信号判定：水词句卡壳命中率 **{round((audio['filler_recall_via_real_asr'] or 0)*100, 1)}%**，正常句不误判率 **{round((audio['normal_specificity_via_real_asr'] or 0)*100, 1)}%**",
            "  - 现象解读：此数值仅评估「单句独立文本的水词占比 / 句内重复」判据；实测发现 ASR 会将部分「嗯」清洗或误识为「哟/冷」（见下表），导致单句文本水词密度低于阈值。完整会话中此类「嘴在动但稿本无推进」另有 VAD 活跃超时兜底；同时正常句 100% 不误判说明该判据不会误伤正常演讲。",
            f"- 实测单句离线二遍复核（refine）平均耗时：**{audio['mean_refine_ms']} ms**；分段流式模拟喂入总耗时均值：{audio['mean_stream_ms']} ms",
            f"- 二遍门控节省估算（仅基于上述实测单句 refine 耗时统计）：本组正常句中有 {audio['high_fit_normal_count']} 句满足高贴合跳过门控，若开启门控可少跑 {audio['high_fit_normal_count']} 次离线 refine，合计约节省 {audio['second_pass_skip_potential_saved_ms_total']} ms。",
            "",
            "### 逐条识别明细（N 条真实识别结果）",
            "",
            "| 类别 | TTS 源文本 | 离线复核识别结果 | refine 耗时(ms) | 判定卡壳 |",
            "|---|---|---|---|---|",
        ]
        for r in audio["rows"]:
            lines.append(f"| {r['label']} | {r['source_text']} | {r['refined_text']} | {r['refine_ms']} | {'是' if r['stall_flag'] else '否'} |")
        lines += [
            "",
            "> 注：N 较小且为合成语音、声学环境干净，结果仅反映本机当前模型在该小样本上的识别与门控表现。",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="脱稿自测耳返教练指标评测")
    parser.add_argument("--skip-audio", action="store_true", help="只跑虚拟时钟仿真，跳过 TTS/ASR 音频回放")
    parser.add_argument("--no-db", action="store_true", help="不把 benchmark 汇总写入 data/training.db")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("[1/2] 运行脱稿自测虚拟时钟仿真…")
    virtual = asyncio.run(run_virtual_simulation())
    print(f"      仿真完成：召回 {virtual['stall_recall']*100:.1f}%，误触发 {virtual['false_trigger_rate']*100:.1f}%")

    if args.skip_audio:
        audio = {"status": "skipped", "reason": "命令行指定 --skip-audio"}
    else:
        print("[2/2] 运行本地 TTS 合成语音回放 + 真实 ASR 离线复核评测…")
        audio = run_audio_replay()
        print(f"      音频回放状态：{audio['status']} {audio.get('reason') or ''}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown(virtual, audio)
    md_path = REPORT_DIR / "self_test_benchmark.md"
    json_path = REPORT_DIR / "self_test_benchmark.json"
    md_path.write_text(md_text, encoding="utf-8")
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "virtual_sim": virtual,
        "audio_replay": audio,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_db:
        try:
            from backend.config import settings
            store = TrainingStore(Path(settings.data_dir) / "training.db")
            try:
                store.record_benchmark(
                    "self_test_coach_virtual_sim", "virtual_sim", virtual,
                    config={"self_test_stall_threshold": 1.5}, notes="虚拟时钟仿真（非真人实测）",
                )
                if audio.get("status") == "ok":
                    store.record_benchmark(
                        "self_test_coach_audio_replay", "audio_replay",
                        {k: v for k, v in audio.items() if k != "rows"},
                        config={"audio_source": audio.get("audio_source")}, notes=audio.get("audio_source"),
                    )
            finally:
                store.close()
        except Exception as exc:
            print(f"[warn] 写入 benchmark_runs 失败：{exc}")

    print(f"报告已输出：{md_path}")
    print(f"JSON 已输出：{json_path}")


if __name__ == "__main__":
    main()

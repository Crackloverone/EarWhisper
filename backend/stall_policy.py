# -*- coding: utf-8 -*-
"""Round 8 自适应卡壳检测候选策略（独立模块，可开关/回滚）。

设计原则：
- 默认策略 A = 现有固定阈值行为，不改变 CoachSession 的默认触发逻辑；
- B/C/D/E 为实验候选，仅通过环境变量 EARWHISPER_STALL_POLICY 显式开启；
- 所有特征可解释，输出 action / reasons / diagnostics，而不是只有 true/false；
- 个性化基线是单会话实例，带冷启动最小样本和异常值 winsorize，不跨演讲者共享。
"""
from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional

STALL_POLICY_ENV = "EARWHISPER_STALL_POLICY"
DEFAULT_STALL_POLICY = "A"

QUIET_GRACE = 0.32
VOICE_GRACE_CAP = 1.6
MIN_REPEAT_GAP = 4.2

STALL_POLICY_PRESETS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "fixed_baseline",
        "description": "现有固定静音阈值策略（默认，保持原行为）",
        "adaptive": False, "use_progress": False, "use_history": False, "use_guards": False,
    },
    "B": {
        "label": "adaptive_threshold",
        "description": "个性化自然停顿基线自适应阈值（冷启动回退固定阈值）",
        "adaptive": True, "use_progress": False, "use_history": False, "use_guards": False,
    },
    "C": {
        "label": "adaptive_plus_progress",
        "description": "B + 讲稿进度/句末停顿/对齐置信度保护",
        "adaptive": True, "use_progress": True, "use_history": False, "use_guards": False,
    },
    "D": {
        "label": "adaptive_progress_rate_history",
        "description": "C + 最近语速与自然停顿分布历史",
        "adaptive": True, "use_progress": True, "use_history": True, "use_guards": False,
    },
    "E": {
        "label": "final_candidate",
        "description": "D + 防重复/跳段恢复/他人插话/ASR 暂时无输出保护（最终实验候选）",
        "adaptive": True, "use_progress": True, "use_history": True, "use_guards": True,
    },
}
_ALIASES = {
    "fixed": "A", "baseline": "A", "a_fixed": "A",
    "b_adaptive": "B", "adaptive_threshold": "B",
    "c_progress": "C", "adaptive_plus_progress": "C",
    "d_history": "D", "adaptive_progress_rate_history": "D",
    "e_final": "E", "final_candidate": "E",
}


def _normalize_policy_name(raw: Optional[str]) -> tuple[str, Optional[str]]:
    if raw is None:
        return DEFAULT_STALL_POLICY, None
    key = str(raw).strip()
    if not key:
        return DEFAULT_STALL_POLICY, None
    upper = key.upper()
    if upper in STALL_POLICY_PRESETS:
        return upper, None
    low = key.lower()
    if low in _ALIASES:
        return _ALIASES[low], None
    return DEFAULT_STALL_POLICY, key


def resolve_stall_policy() -> tuple[str, str, Optional[str]]:
    raw_env = os.environ.get(STALL_POLICY_ENV)
    name, invalid_raw = _normalize_policy_name(raw_env)
    if raw_env is None or str(raw_env).strip() == "":
        return name, "default", None
    if invalid_raw is not None:
        return name, "env_invalid_fallback", invalid_raw
    return name, "env", str(raw_env).strip()


def load_stall_policy() -> dict[str, Any]:
    name, source, raw = resolve_stall_policy()
    out = dict(STALL_POLICY_PRESETS[name])
    out.update({
        "name": name,
        "default": DEFAULT_STALL_POLICY,
        "source": source,
        "requested_env": raw,
        "env_var": STALL_POLICY_ENV,
    })
    return out


def stall_policy_info() -> dict[str, Any]:
    return load_stall_policy()


@dataclass
class StallFeatures:
    now: float
    no_prog: float
    base_threshold: float
    vad_active: bool = False
    quiet_for: float = 0.0
    at_cue_end: bool = False
    cue_progress: float = 0.0
    align_confidence: float = 1.0
    recent_speech_rate: float = 4.5
    recent_chars: int = 0
    last_jump_age: Optional[float] = None
    last_restart_age: Optional[float] = None
    last_whisper_age: Optional[float] = None
    whispered_in_excursion: bool = False
    whisper_count_in_excursion: int = 0
    repeat_limit: int = 2
    other_speaker_active: bool = False
    speech_active_no_progress: bool = False
    last_recovery_age: Optional[float] = None
    baseline_median: Optional[float] = None
    baseline_samples: int = 0
    recent_asr_chars: int = 0


class PersonalPauseBaseline:
    """单会话自然停顿基线：冷启动 + winsorize + 中位数/MAD 鲁棒阈值。"""

    def __init__(self, base_threshold: float, *, min_samples: int = 4, max_samples: int = 30,
                 min_ratio: float = 0.85, max_ratio: float = 1.55,
                 min_margin: float = 1.10, mad_k: float = 2.5,
                 min_pause: float = 0.15, max_pause: float = 5.0):
        self.base_threshold = max(0.5, float(base_threshold))
        self.min_samples = max(1, int(min_samples))
        self.max_samples = max(self.min_samples, int(max_samples))
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.min_margin = float(min_margin)
        self.mad_k = float(mad_k)
        self.min_pause = float(min_pause)
        self.max_pause = float(max_pause)
        self.samples: list[float] = []

    def clear(self) -> None:
        self.samples.clear()

    def add_sample(self, seconds: float) -> bool:
        try:
            val = float(seconds)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(val) or val < self.min_pause or val > self.max_pause:
            return False
        if len(self.samples) >= self.min_samples:
            med = statistics.median(self.samples)
            mad = statistics.median(abs(x - med) for x in self.samples) or 0.15
            low = max(self.min_pause, med - max(0.55, 3.0 * mad))
            high = min(self.max_pause, med + max(0.70, 3.0 * mad))
            # 单次异常停顿不能污染基线：只允许夹在稳健上下界内
            val = min(max(val, low), high)
        self.samples.append(round(val, 3))
        if len(self.samples) > self.max_samples:
            self.samples = self.samples[-self.max_samples:]
        return True

    @property
    def count(self) -> int:
        return len(self.samples)

    def is_warm(self) -> bool:
        return len(self.samples) >= self.min_samples

    def stats(self) -> dict[str, Any]:
        if not self.samples:
            return {"count": 0, "warm": False, "median": None, "mad": None, "p75": None}
        med = statistics.median(self.samples)
        mad = statistics.median(abs(x - med) for x in self.samples)
        ordered = sorted(self.samples)
        p75 = ordered[min(len(ordered) - 1, int(round(0.75 * (len(ordered) - 1))))]
        return {"count": len(self.samples), "warm": self.is_warm(),
                "median": round(med, 3), "mad": round(mad, 3), "p75": round(p75, 3)}

    def adaptive_threshold(self, extra_rate_adjust: float = 0.0) -> tuple[float, str]:
        if not self.is_warm():
            return self.base_threshold, "baseline_cold_start"
        med = statistics.median(self.samples)
        mad = statistics.median(abs(x - med) for x in self.samples)
        raw = med + max(self.min_margin, self.mad_k * mad) + float(extra_rate_adjust)
        low = self.base_threshold * self.min_ratio
        high = self.base_threshold * self.max_ratio
        return round(max(low, min(high, raw)), 3), "baseline_personalized"


def _repeat_gap(threshold: float, whisper_text_len: int = 0) -> float:
    gap = max(MIN_REPEAT_GAP, float(threshold) * 2.1)
    if whisper_text_len > 0:
        gap = max(gap, min(12.0, whisper_text_len / 4.5 + 0.8))
    return gap


@dataclass
class StallDecision:
    policy: str
    action: str                    # trigger / wait / suppress / idle
    should_trigger: bool
    effective_threshold: float
    score: float
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    visual_feedback: Optional[str] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy, "action": self.action,
            "should_trigger": self.should_trigger,
            "effective_threshold": self.effective_threshold,
            "score": round(float(self.score), 4),
            "reasons": list(self.reasons), "warnings": list(self.warnings),
            "visual_feedback": self.visual_feedback,
            "diagnostics": dict(self.diagnostics),
        }


class StallPolicyEvaluator:
    """可解释的自适应卡壳评分器；同一实现用于运行时与离线消融实验。"""

    def __init__(self, policy: str | None = None, base_threshold: float = 2.0,
                 *, min_samples: int = 4, max_samples: int = 30,
                 repeat_text_len: int = 0):
        name, _invalid = _normalize_policy_name(policy)
        self.policy = name
        self.preset = dict(STALL_POLICY_PRESETS[name])
        self.base_threshold = max(0.5, float(base_threshold))
        self.repeat_text_len = int(repeat_text_len)
        self.baseline = PersonalPauseBaseline(
            self.base_threshold, min_samples=min_samples, max_samples=max_samples
        )
        self._last_action: str = "idle"

    def observe_natural_pause(self, seconds: float) -> bool:
        return self.baseline.add_sample(seconds)

    def reset_personalization(self) -> None:
        self.baseline.clear()

    def baseline_stats(self) -> dict[str, Any]:
        return self.baseline.stats()

    def evaluate(self, f: StallFeatures) -> StallDecision:
        p = self.preset
        base = max(0.5, float(f.base_threshold or self.base_threshold))
        no_prog = max(0.0, float(f.no_prog))
        quiet_for = max(0.0, float(f.quiet_for))
        reasons: list[str] = []
        warnings: list[str] = []
        visual: Optional[str] = None
        effective = base
        baseline_label = "fixed_threshold"

        # -------- 自适应阈值（B/C/D/E）
        if p["adaptive"]:
            rate_adjust = 0.0
            if p["use_history"]:
                # 仅使用已观测的最近语速：快语速略提前，慢语速略延后；有界防抖
                rr = float(f.recent_speech_rate or 0.0)
                if rr >= 5.2:
                    rate_adjust = -0.20
                    reasons.append("recent_fast_speech_rate")
                elif 0.0 < rr <= 3.1:
                    rate_adjust = 0.25
                    reasons.append("recent_slow_speech_rate")
            effective, baseline_label = self.baseline.adaptive_threshold(rate_adjust)
            if not p["use_history"]:
                # B/C 也允许 baseline 使用默认 0 调整
                pass
            reasons.append(baseline_label)

        # -------- 讲稿进度与句末保护（C/D/E）
        if p["use_progress"]:
            progress = min(1.0, max(0.0, float(f.cue_progress or 0.0)))
            if f.at_cue_end or progress >= 0.82:
                # DEV 调参：句末自然停顿可到 ~2.8s（基线 0.45s + 1.2s 宽限 ≈2.9s），避免句末误提示
                end_grace = max(0.60, min(1.25, base * 0.60))
                effective += end_grace
                reasons.append("cue_end_natural_pause_grace")
            if float(f.align_confidence or 0.0) < 0.35:
                effective += 0.35
                reasons.append("low_align_confidence_guard")
            if f.last_jump_age is not None and f.last_jump_age < 1.2:
                effective += 0.35
                reasons.append("recent_jump_progress_guard")
            if f.last_restart_age is not None and f.last_restart_age < 1.2:
                effective += 0.35
                reasons.append("recent_restart_progress_guard")

        effective = round(max(0.8, min(6.0, effective)), 3)

        # -------- 恢复证据：有新的讲话证据时永不触发旧提示
        if f.no_prog < 0.05 or (f.last_recovery_age is not None and f.last_recovery_age < 0.20):
            return self._decision("idle", False, effective, no_prog, reasons + ["recovery_evidence"],
                                  warnings, None, f, baseline_label, base)

        # -------- 重复提示冷却/次数上限
        repeat_blocked = False
        if f.whispered_in_excursion:
            count = int(f.whisper_count_in_excursion or 0)
            if count >= max(1, int(f.repeat_limit or 1)):
                repeat_blocked = True
                reasons.append("repeat_limit_reached")
            if f.last_whisper_age is not None:
                gap = _repeat_gap(effective, self.repeat_text_len)
                if float(f.last_whisper_age) < gap:
                    repeat_blocked = True
                    reasons.append("repeat_cooldown")

        # -------- 语音活动 / ASR 暂时无输出 / 他人插话 / 讲稿位置保护（E）
        voice_quiet = quiet_for >= QUIET_GRACE and (not f.vad_active or quiet_for >= 0.8)
        voice_capped = no_prog >= effective + VOICE_GRACE_CAP
        guard_blocked = False
        if p["use_guards"]:
            if f.other_speaker_active:
                guard_blocked = True
                reasons.append("other_speaker_active_guard")
                visual = "other_speaker_detected"
                warnings.append("他人正在说话，保持等待，不触发耳语")
            rr = float(f.recent_speech_rate or 0.0)
            progress = min(1.0, max(0.0, float(f.cue_progress or 0.0)))
            at_end = bool(f.at_cue_end or progress >= 0.82)
            if (f.vad_active and not voice_quiet) or (f.speech_active_no_progress and quiet_for < 1.0):
                # 仍有讲话/ASR 活动：不能用 voice_capped 强行提示
                voice_capped = False
                if f.speech_active_no_progress:
                    guard_blocked = True
                    reasons.append("active_speech_without_progress_guard")
                    visual = "checking_script_position"
                    warnings.append("检测到讲话但讲稿进度未变，保持等待并显示非侵入式定位提示")
            if (f.last_jump_age is not None and f.last_jump_age < 1.8
                    and float(f.align_confidence or 0.0) < 0.45):
                guard_blocked = True
                reasons.append("post_jump_low_confidence_guard")
                visual = "checking_script_position"
                warnings.append("跳段后对齐置信度不足，等待稳定后再判断")
            if f.last_restart_age is not None and f.last_restart_age < 1.4 and f.vad_active:
                guard_blocked = True
                reasons.append("restart_repetition_guard")
                warnings.append("检测到重讲/重复上一句，等待讲者完成恢复")
            if f.whispered_in_excursion and f.last_recovery_age is not None and f.last_recovery_age < 1.0:
                guard_blocked = True
                reasons.append("post_prompt_recovery_guard")

        score = no_prog / max(0.2, effective)
        reached = no_prog >= effective
        if not reached:
            reasons.append("below_effective_threshold")
            return self._decision("wait", False, effective, no_prog, reasons, warnings, visual,
                                  f, baseline_label, base)

        if repeat_blocked:
            return self._decision("suppress", False, effective, no_prog, reasons, warnings, visual,
                                  f, baseline_label, base)
        if guard_blocked:
            return self._decision("wait", False, effective, no_prog, reasons, warnings, visual,
                                  f, baseline_label, base)

        if not p["use_guards"]:
            # A/B/C/D 与现有策略保持相同语音静默门槛
            if not (voice_quiet or voice_capped):
                reasons.append("voice_activity_wait")
                return self._decision("wait", False, effective, no_prog, reasons, warnings, visual,
                                      f, baseline_label, base)
        else:
            # E：VAD 活跃但 quiet_for>=0.8 可视为安静；否则等待
            if not voice_quiet and not voice_capped:
                reasons.append("voice_activity_wait")
                return self._decision("wait", False, effective, no_prog, reasons, warnings, visual,
                                      f, baseline_label, base)

        if f.at_cue_end or float(f.cue_progress or 0.0) >= 0.82:
            reasons.append("trigger_at_cue_end_with_grace")
        reasons.append("stall_threshold_reached")
        if voice_capped and not voice_quiet:
            reasons.append("voice_grace_capped")
        if visual is None and p["use_guards"] and float(f.align_confidence or 0.0) < 0.35:
            visual = "low_confidence_watch"
        if p["use_guards"] and float(f.align_confidence or 0.0) < 0.35:
            warnings.append("对齐置信度偏低，触发原因已记录，建议人工核对当前讲稿位置")
        return self._decision("trigger", True, effective, no_prog, reasons, warnings, visual,
                              f, baseline_label, base)

    def _decision(self, action: str, should: bool, effective: float, no_prog: float,
                  reasons: list[str], warnings: list[str], visual: Optional[str],
                  f: StallFeatures, baseline_label: str, base: float) -> StallDecision:
        self._last_action = action
        diag = {
            "base_threshold": round(base, 3),
            "baseline_label": baseline_label,
            "baseline": self.baseline.stats(),
            "no_prog": round(no_prog, 3),
            "quiet_for": round(float(f.quiet_for or 0.0), 3),
            "vad_active": bool(f.vad_active),
            "at_cue_end": bool(f.at_cue_end),
            "cue_progress": round(float(f.cue_progress or 0.0), 3),
            "align_confidence": round(float(f.align_confidence or 0.0), 3),
            "recent_speech_rate": round(float(f.recent_speech_rate or 0.0), 3),
            "other_speaker_active": bool(f.other_speaker_active),
            "speech_active_no_progress": bool(f.speech_active_no_progress),
            "whispered_in_excursion": bool(f.whispered_in_excursion),
            "whisper_count_in_excursion": int(f.whisper_count_in_excursion or 0),
            "last_jump_age": None if f.last_jump_age is None else round(float(f.last_jump_age), 3),
            "last_restart_age": None if f.last_restart_age is None else round(float(f.last_restart_age), 3),
            "last_whisper_age": None if f.last_whisper_age is None else round(float(f.last_whisper_age), 3),
            "leak_cost": "none" if should else ("delayed_observation" if action == "wait" else
                                                 ("suppressed" if action == "suppress" else "none")),
        }
        return StallDecision(
            policy=self.policy, action=action, should_trigger=bool(should),
            effective_threshold=round(float(effective), 3),
            score=no_prog / max(0.2, effective),
            reasons=list(dict.fromkeys(reasons)), warnings=list(dict.fromkeys(warnings)),
            visual_feedback=visual, diagnostics=diag,
        )
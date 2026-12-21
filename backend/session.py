"""单次提词会话：音频 -> VAD/流式 ASR -> 模糊对齐 -> 卡顿检测 -> 耳语提示 -> 恢复识别。

所有状态变更都会通过事件推送给前端：
session_state / tick / asr / align / jump / whisper / whisper_cancel / resume / command / event
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import numpy as np

from .aligner import AlignResult, ScriptAligner
from .asr import SileroVAD, SpeechEngine
from .config import DEFAULT_VOICE, VOICE_PROFILES, settings
from .hotwords import build_hotword_bias
from .llm import Hint, LLMService
from .script_model import ScriptModel, normalize_text
from .semantic import SemanticMatcher
from .speaker import SpeakerGate, SpeakerVerifier
from .stall_policy import StallFeatures, StallPolicyEvaluator, stall_policy_info
from .tts import TTSService

SAMPLE_RATE = 16000
VAD_FRAME = 512
TICK_INTERVAL = 0.10
QUIET_GRACE = 0.32          # 最后一个“有意义的词”之后至少安静这么久才提示
VOICE_GRACE_CAP = 1.6       # 即使识别一直在吐字，超过阈值这么久无新进度也强制提示
ACTIVE_VAD_HOLD = 0.36      # VAD 活跃保持时间
MAX_ALIGN_CHARS = 260
MAX_REPEATS_PER_CUE = 2
# 同一轮停顿里两次耳语之间的最小间隔：至少让上一句耳语完整播完，再留一点反应时间。
# 否则长句会被冷却时间提前打断、不断从开头重播，听起来像反复卡在第一个字。
MIN_WHISPER_REPEAT_GAP = 4.2
_SPEECH_CHARS_PER_SEC = 4.5
_REPEAT_AUDIO_GUARD = 0.8


# Round 5.2：Barge-in 联合证据判定预设（可用环境变量 EARWHISPER_BARGE_POLICY 选择，
# 仅影响播放窗口内的打断放行策略；不改变 VAD/回声阈值常量与 3 tick 机制本身）。
# r51 = Round 5.1 行为（回滚/对照用）；joint_c1/c2/c3 = 开发集候选方案；
# probe_no_barge = 仅诊断用，窗口内不放行（采集原始 ASR/VAD 轨迹）。
BARGE_POLICY_PRESETS = {
    "r51": {"mode": "legacy"},
    "probe_no_barge": {"mode": "joint", "min_a_len": 99, "cont_thresh": 0.60,
                       "fresh_s": 0.45, "stable_s": 0.06, "require_stable": True,
                       "c_timeout_s": 0.0, "c_timeout_min_len": 99},
    "joint_c1": {"mode": "joint", "min_a_len": 3, "cont_thresh": 0.60,
                 "fresh_s": 0.45, "stable_s": 0.06, "require_stable": False,
                 "c_timeout_s": 0.80, "c_timeout_min_len": 2},
    "joint_c2": {"mode": "joint", "min_a_len": 4, "cont_thresh": 0.65,
                 "fresh_s": 0.40, "stable_s": 0.10, "require_stable": True,
                 "c_timeout_s": 1.20, "c_timeout_min_len": 3},
    "joint_c3": {"mode": "joint", "min_a_len": 3, "cont_thresh": 0.65,
                 "fresh_s": 0.45, "stable_s": 0.06, "require_stable": True,
                 "c_timeout_s": 0.80, "c_timeout_min_len": 2},
    # Round 5.3 候选原型（Round 5.3 决策后默认切为 r53_b_vad_confirm；其余需显式设环境变量启用）：
    # A = 保留 C3 阈值与 3 tick，但 A 类证据一到立即做一次 barge 评估（不等下一个 100ms tick 相位）；
    # B = VAD 快速候选 + 最终确认：持续 VAD 已累计 >=3 tick 时，首个 A/C 超时确认 tick 即可取消；
    # C = 两阶段播放控制原型：在 B 基础上发送 barge_candidate / barge_candidate_cleared 事件，
    #     由隔离的浏览器原型控制器执行暂停/恢复（正式 player.js 不改）。
    "r53_a_partial": {"mode": "joint", "min_a_len": 3, "cont_thresh": 0.65,
                      "fresh_s": 0.45, "stable_s": 0.06, "require_stable": True,
                      "c_timeout_s": 0.80, "c_timeout_min_len": 2, "immediate_on_a": True},
    "r53_b_vad_confirm": {"mode": "joint", "min_a_len": 3, "cont_thresh": 0.65,
                          "fresh_s": 0.45, "stable_s": 0.06, "require_stable": True,
                          "c_timeout_s": 0.80, "c_timeout_min_len": 2,
                          "vad_confirm": True, "confirm_vad_ticks": 3},
    "r53_c_two_stage": {"mode": "joint", "min_a_len": 3, "cont_thresh": 0.65,
                        "fresh_s": 0.45, "stable_s": 0.06, "require_stable": True,
                        "c_timeout_s": 0.80, "c_timeout_min_len": 2,
                        "vad_confirm": True, "confirm_vad_ticks": 3,
                        "two_stage": True, "candidate_ticks": 2, "candidate_hold_s": 1.0},
}


DEFAULT_BARGE_POLICY = "r53_b_vad_confirm"
BARGE_POLICY_ENV = "EARWHISPER_BARGE_POLICY"


def _resolve_barge_policy_name() -> tuple[str, str, Optional[str]]:
    raw = (os.environ.get(BARGE_POLICY_ENV) or "").strip().lower()
    if not raw:
        return DEFAULT_BARGE_POLICY, "default", None
    if raw in BARGE_POLICY_PRESETS:
        return raw, "env", raw
    return DEFAULT_BARGE_POLICY, "env_invalid_fallback", raw


def barge_policy_info() -> dict:
    """当前生效的 Barge-in 策略与来源（供启动日志与 /api/health 观测）。"""
    name, source, raw = _resolve_barge_policy_name()
    return {
        "name": name,
        "default": DEFAULT_BARGE_POLICY,
        "source": source,
        "requested_env": raw,
        "env_var": BARGE_POLICY_ENV,
    }


def load_barge_policy() -> dict:
    # 技术负责人 Round 5.3 决策：默认采用 r53_b_vad_confirm（VAD 连续候选 + A/C 最终确认）；
    # 显式设置 EARWHISPER_BARGE_POLICY=joint_c3 或 r51 可回滚；未知值回退默认。
    name, _source, _raw = _resolve_barge_policy_name()
    out = dict(BARGE_POLICY_PRESETS[name])
    out["name"] = name
    return out


def whisper_repeat_gap(threshold: float, whisper: Optional[dict] = None) -> float:
    gap = max(MIN_WHISPER_REPEAT_GAP, float(threshold) * 2.1)
    if whisper:
        norm_len = len(normalize_text(whisper.get("text") or ""))
        if norm_len > 0:
            # 按中文播报语速估算音频长度，再留 0.8s 给讲者接上
            gap = max(gap, min(12.0, norm_len / _SPEECH_CHARS_PER_SEC + _REPEAT_AUDIO_GUARD))
    return gap

_FILLER_RE = re.compile(r"(嗯+|啊+|呃+|额+|哦+|噢+|唔+|唉+|哎+|那个|这个|就是|然后|那什么|怎么说呢|嗯呐)+")

_COMMANDS: list[tuple[str, list[str]]] = [
    ("skip", ["跳过", "下一段", "下一句", "跳到下一段", "跳过去", "skip", "next"]),
    ("restart", ["重来", "重讲", "重新开始", "从头开始", "从头来", "再来一遍", "restart"]),
    ("stop", ["停", "停下", "暂停", "停止", "停一下", "先停一下", "别说了", "stop"]),
]
_COMMAND_FILLERS = {"嗯", "啊", "呃", "额", "那", "好", "请", "先", "我们", "那就", "好的"}


def detect_voice_command(text: str) -> Optional[str]:
    """只把完整、简短的指令句识别为命令，避免正常讲稿误触。"""
    norm = normalize_text(text)
    if not norm or len(norm) > 10:
        return None
    for cmd, phrases in _COMMANDS:
        for phrase in phrases:
            np_ = normalize_text(phrase)
            if not np_:
                continue
            if norm == np_:
                return cmd
            if len(np_) >= 2 and norm.endswith(np_):
                prefix = norm[: -len(np_)]
                if prefix in _COMMAND_FILLERS:
                    return cmd
    return None


def is_substantive(text: str) -> bool:
    """去掉语气词后是否还有实际内容，用来区分“卡壳语气词”和“正在改口讲述”。"""
    norm = normalize_text(text)
    if len(norm) < 2:
        return False
    stripped = _FILLER_RE.sub("", norm)
    return len(stripped) >= 2


class CoachSession:
    def __init__(
        self,
        script: ScriptModel,
        send: Callable[[dict], Awaitable[None]],
        engine: SpeechEngine,
        tts: TTSService,
        llm: LLMService,
        config: Optional[dict] = None,
        semantic: Optional[SemanticMatcher] = None,
        speaker: Optional[SpeakerVerifier] = None,
    ):
        self.id = uuid.uuid4().hex[:12]
        self.script = script
        self._send = send
        self.engine = engine
        self.tts = tts
        self.llm = llm
        self.semantic = semantic
        self.speaker = speaker
        self._speaker_snapshot: Optional[dict] = None
        self.closed = False
        self.aligner = ScriptAligner(script)
        try:
            self.hotwords = build_hotword_bias(script) if settings.hotwords_enabled else None
        except Exception:
            self.hotwords = None
        self._hw_cache: dict[str, tuple[str, bool]] = {}

        self.config: dict[str, Any] = {
            "threshold": float(settings.default_threshold),
            "llm_mode": settings.default_llm_mode if settings.default_llm_mode in ("auto", "script", "ollama", "api") else "auto",
            "voice": settings.default_voice if settings.default_voice in VOICE_PROFILES else DEFAULT_VOICE,
            "speed": 0,
            "whisper_enabled": True,
            "repeat_limit": MAX_REPEATS_PER_CUE,
            "speaker_enabled": bool(settings.speaker_enabled),
            "speaker_threshold": float(settings.speaker_threshold),
        }
        self.speaker_gate: Optional[SpeakerGate] = (
            SpeakerGate(
                speaker,
                threshold=self.config["speaker_threshold"],
                enabled=self.config["speaker_enabled"],
                require_script_match=settings.speaker_require_script_match,
            )
            if speaker is not None else None
        )
        if config:
            self._merge_config(config)
        # Round 8：默认 A = 现有固定阈值策略（不创建自适应评估器，保持原逻辑零改变）；
        # B/C/D/E 仅通过 EARWHISPER_STALL_POLICY 显式开启，可随时回滚到 A。
        self.stall_policy_info: dict = stall_policy_info()
        self.stall_policy_name: str = self.stall_policy_info["name"]
        self._stall_evaluator: Optional[StallPolicyEvaluator] = (
            StallPolicyEvaluator(self.stall_policy_name, base_threshold=float(self.config["threshold"]))
            if self.stall_policy_name != "A" else None
        )
        self._stall_last_decision: Optional[dict] = None
        self._stall_timeline: deque[dict] = deque(maxlen=1200)
        self._recent_progress: deque[tuple[float, int]] = deque(maxlen=60)
        self._last_alignment_jump_at: Optional[float] = None
        self._last_alignment_restart_at: Optional[float] = None
        self._last_other_speaker_at: Optional[float] = None
        self._last_recovery_at: Optional[float] = None
        self._last_stall_visual_feedback: Optional[str] = None
        self._last_lookahead_key: Optional[tuple] = None

        self.events: deque[dict] = deque(maxlen=40)
        self.stats: dict[str, Any] = {
            "whisper_count": 0,
            "resume_count": 0,
            "asr_chars": 0,
            "jump_count": 0,
            "restart_count": 0,
            "response_ms": [],
            "lead_ms": [],
            "resume_ms": [],
            "total_stalled_seconds": 0.0,
            "asr_ms": [],
            "hotword_fixes": 0,
            "semantic_jumps": 0,
            "speaker_rejected": 0,
        }

        # 运行时状态
        self.started = False
        self.paused = False
        self.holding = False
        self.finished = False
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self.hold_started_at: Optional[float] = None
        self.last_progress_at: float = 0.0
        self.last_substantive_voice_at: float = -1e9
        self.last_vad_activity: float = -1e9
        self.excursion_start: float = 0.0

        self.partial = ""
        self.align_committed = ""
        self.heard: list[str] = []

        self.asr_stream = None
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._vad_probs: deque[float] = deque(maxlen=8)
        self._vad_state = None
        # 当前语句的原始 16k 音频（用于端点两遍识别复核）
        self._utt_audio: list[np.ndarray] = []
        self._utt_audio_len = 0
        self._utt_started_at: Optional[float] = None
        # partial 稳定性确认：ASR 结果回退/改写时等待连续确认，单调增长立即生效
        self._pending_partial = ""
        self._pending_partial_count = 0
        self._last_applied_partial_norm = ""
        # 语义召回兜底（异步，不阻塞音频管线）
        self._last_semantic_at = 0.0
        self._semantic_busy = False
        self._semantic_generation = 0

        self.whisper_pending = False
        self.whisper_generation = 0
        self.last_whisper: Optional[dict] = None
        self.last_whisper_time: Optional[float] = None
        self.last_whisper_cue: Optional[int] = None
        self.cue_whisper_count = 0
        self.whispered_in_excursion = False
        self.trigger_count = 0

        self._tick_task: Optional[asyncio.Task] = None
        if self.engine.vad and self.engine.vad.available:
            self.vad: SileroVAD = SileroVAD(session=self.engine.vad._session)
        else:
            self.vad = SileroVAD(None, session=None)

        # ---- Round 4：Defense Session / 统一时间轴 / 阶段 / 播放生命周期 / 回声 / Barge-in
        self.defense_id: Optional[str] = None
        self.defense_mgr = None                # backend.defense.DefenseSessionManager（app 注入）
        # 默认 presentation：独立耳返模式（无 Defense Session）行为与历史版本一致；
        # Defense 流程由 app 显式置为 preparation 再切 presentation（记录阶段历史）。
        self.phase: str = "presentation"       # preparation / presentation / qa / feedback / finished
        self.audio_offset_samples = 0          # 统一时间轴：已接收原始音频样本总数
        self.play_state: dict = {"whisper_id": None, "state": "idle", "started_at": None,
                                 "est_duration_ms": 0, "updated_at": None, "stale_events": 0}
        self._echo_guard: dict = {"active": False, "text": "", "until": -1e9}
        self._echo_suspect_count = 0
        # Barge-in 与回声的联合判定证据：最近一帧识别文本及其"是否疑似回声"
        self._recent_asr_text = ""
        self._recent_asr_is_echo = True
        self._recent_asr_at: Optional[float] = None
        # Round 5.2 可观测性：仅在调试 WS 指令开启时逐帧记录（默认关闭，零业务影响）
        self._barge_trace: deque[dict] = deque(maxlen=6000)
        self._barge_trace_enabled: bool = False
        self._barge_policy: dict = load_barge_policy()
        self._barge_vad_ticks = 0
        self._barge_first_vad_at: Optional[float] = None
        self._play_vad_first_at: Optional[float] = None
        # Round 5.3 候选 B/C 原型状态：持续 VAD 候选 tick / 两阶段暂停候选状态
        self._vad_run_ticks: int = 0
        self._vad_run_started_at: Optional[float] = None
        self._two_stage_active: bool = False
        self._two_stage_armed_at: Optional[float] = None
        self._two_stage_holdoff: bool = False
        self._last_barge_grade: str = ""
        # Round 5.2 联合证据判定状态
        self._c_vad_since: Optional[float] = None
        self._asr_evidence_norm: str = ""
        self._asr_evidence_since: Optional[float] = None
        self._asr_evidence_count: int = 0
        self._utt_start_offset = 0             # 当前句起点（样本偏移，供转写段定位）
        self._audio_inflight = 0               # 实时处理在途帧计数（背压保护）
        self._audio_inflight_max = 0           # 本会话观测到的背压在途峰值（仅统计观测）

    # ------------------------------------------------------------------ 配置
    def _merge_config(self, data: dict) -> None:
        cfg = self.config
        if "threshold" in data:
            try:
                cfg["threshold"] = max(1.0, min(4.0, round(float(data["threshold"]), 2)))
            except (TypeError, ValueError):
                pass
        if "llm_mode" in data and data["llm_mode"] in ("auto", "script", "ollama", "api"):
            cfg["llm_mode"] = data["llm_mode"]
        if "voice" in data and data["voice"] in VOICE_PROFILES:
            cfg["voice"] = data["voice"]
        if "speed" in data:
            try:
                cfg["speed"] = max(-1, min(1, int(data["speed"])))
            except (TypeError, ValueError):
                pass
        if "whisper_enabled" in data:
            cfg["whisper_enabled"] = bool(data["whisper_enabled"])
        if "repeat_limit" in data:
            try:
                cfg["repeat_limit"] = max(1, min(3, int(data["repeat_limit"])))
            except (TypeError, ValueError):
                pass
        if "speaker_enabled" in data:
            cfg["speaker_enabled"] = bool(data["speaker_enabled"])
            if self.speaker_gate is not None:
                self.speaker_gate.set_enabled(cfg["speaker_enabled"])
        if "speaker_threshold" in data:
            try:
                th = max(0.20, min(0.60, round(float(data["speaker_threshold"]), 2)))
                cfg["speaker_threshold"] = th
                if self.speaker_gate is not None:
                    self.speaker_gate.set_threshold(th)
            except (TypeError, ValueError):
                pass
        if getattr(self, "_stall_evaluator", None) is not None:
            self._stall_evaluator.base_threshold = float(cfg["threshold"])
            self._stall_evaluator.baseline.base_threshold = float(cfg["threshold"])

    async def set_config(self, data: dict) -> None:
        prev_voice = self.config.get("voice")
        prev_speed = self.config.get("speed")
        self._merge_config(data or {})
        if (self.config.get("voice") != prev_voice or self.config.get("speed") != prev_speed):
            self._last_lookahead_key = None
            if self.started and not self.finished:
                self._schedule_lookahead()
        await self.send_state()

    async def reset_speaker(self, use_saved_profile: bool = True) -> None:
        if self.speaker_gate is None:
            return
        self.speaker_gate.reset(use_saved_profile=use_saved_profile)
        self._speaker_snapshot = self._take_speaker_snapshot()
        if self.speaker_gate.enrolled and self.speaker_gate.enroll_source == "profile":
            self._add_event("speaker", "已应用预录声纹", "将按你提前录好的声纹校验说话人")
        else:
            self._add_event("speaker", "已重置本场声纹", "你继续按稿件朗读约 2 秒后将重新锁定本人声纹")
        await self.send_state()

    def _schedule_lookahead(self, cue_index: Optional[int] = None, force: bool = False) -> None:
        """滑动前瞻预合成：在后台提前合成即将讲到的 1–2 句，卡壳时直接命中缓存 (<50ms)。"""
        if self.closed or not getattr(self.tts, "available", False):
            return
        enqueuer = getattr(self.tts, "enqueue_lookahead", None)
        if not callable(enqueuer):
            return
        n_ahead = int(settings.tts_lookahead_cues)
        if n_ahead <= 0 or not self.script.cues:
            return
        voice = str(self.config.get("voice") or DEFAULT_VOICE)
        speed = int(self.config.get("speed") or 0)
        pos = self.aligner.pos
        ci = self.script.cue_index_at(pos) if cue_index is None else max(0, min(len(self.script.cues) - 1, int(cue_index)))
        # 无独立保底声道的慢引擎（如小语 MeloTTS）只前瞻 1 句，避免主声道长队阻塞；Piper 双声道前瞻 2 句
        supports_spec = bool(getattr(self.tts, "supports_speculative", lambda v: False)(voice))
        extra = n_ahead if supports_spec else min(1, n_ahead)
        cue_prog = self.script.cue_progress_at(pos)
        phase = 1 if cue_prog >= 0.45 else 0
        key = (ci, phase, voice, speed)
        if not force and key == self._last_lookahead_key:
            return
        self._last_lookahead_key = key

        texts: list[str] = []
        if phase == 0:
            texts.append(self.script.cues[ci].text)
        for step in range(1, extra + 1):
            nxt = ci + step
            if nxt < len(self.script.cues):
                texts.append(self.script.cues[nxt].text)
        try:
            enqueuer(texts, voice, speed)
        except Exception:
            pass

    # ------------------------------------------------------------------ 发送
    def _capture_ws_event(self, payload: dict) -> None:
        """Round 8.1 可选事件日志：环境变量显式开启时，把每条下行事件按统一时间轴
        追加到 data/defense/<session_id>/ws_events.jsonl（默认关闭，零行为变化）。"""
        if os.getenv("EARWHISPER_WS_EVENT_LOG", "0") in ("0", "", "false", "False"):
            return
        if not self.defense_id or self.defense_mgr is None:
            return
        try:
            d = Path(self.defense_mgr.data_root) / "defense" / self.defense_id
            d.mkdir(parents=True, exist_ok=True)
            rec = {"wall_ms": int(time.time() * 1000),
                   "audio_offset_ms": self._audio_offset_ms(),
                   "payload": payload}
            with open(d / "ws_events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    async def _emit(self, payload: dict) -> None:
        if self.closed:
            return
        self._capture_ws_event(payload)
        try:
            await self._send(payload)
        except Exception:
            self.closed = True

    def _add_event(self, kind: str, title: str, detail: str = "", **extra) -> dict:
        ev = {
            "id": uuid.uuid4().hex[:10],
            "t": int(time.time() * 1000),
            "kind": kind,
            "title": title,
            "detail": detail,
        }
        ev.update(extra)
        self.events.appendleft(ev)
        return ev

    def _now(self) -> float:
        return asyncio.get_running_loop().time()

    def _barge_trace_add(self, kind: str, **fields: Any) -> None:
        if not self._barge_trace_enabled:
            return
        now = self._now()
        rec: dict[str, Any] = {
            "kind": kind,
            "epoch_ms": round(time.time() * 1000, 1),
            "mono": round(now, 4),
            "play_state": self.play_state.get("state"),
            "play_elapsed_ms": (round((now - self.play_state["started_at"]) * 1000, 1)
                                if self.play_state.get("started_at") is not None else None),
            "guard_active": bool(self._echo_guard_active(now)),
            "guard_until": self._echo_guard.get("until"),
            "recent_asr_text": self._recent_asr_text[:80],
            "recent_asr_is_echo": bool(self._recent_asr_is_echo),
            "recent_asr_age_ms": (round((now - self._recent_asr_at) * 1000, 1)
                                  if self._recent_asr_at is not None else None),
        }
        rec.update(fields)
        self._barge_trace.append(rec)

    def _echo_overlap_metrics(self, text: str) -> dict:
        """只读诊断：与当前回声守卫文本的重合度。"""
        from .llm import longest_common_substring
        n = normalize_text(text or "")
        t = str(self._echo_guard.get("text") or "")
        if not n or not t:
            return {"overlap": 0.0, "containment": 0.0}
        lcs = longest_common_substring(n, t)
        return {
            "overlap": round(lcs / max(len(n), len(t)), 3),
            "containment": round(lcs / max(1, min(len(n), len(t))), 3),
        }

    # ------------------------------------------------------------------ 生命周期
    async def start(self) -> None:
        now = self._now()
        self.whisper_generation += 1
        self.paused = False
        self.holding = False
        self.hold_started_at = None
        self.finished = False
        self.started = True
        self.started_at = now
        self.ended_at = None
        self.last_progress_at = now
        self.last_substantive_voice_at = now - 100.0
        self.last_vad_activity = now - 100.0
        self.excursion_start = now
        self.partial = ""
        self.align_committed = ""
        self.heard = []
        self.whisper_pending = False
        self.last_whisper = None
        self.last_whisper_time = None
        self.last_whisper_cue = None
        self.cue_whisper_count = 0
        self.whispered_in_excursion = False
        self.trigger_count = 0
        self._stall_last_decision = None
        self._stall_timeline.clear()
        self._recent_progress.clear()
        self._last_alignment_jump_at = None
        self._last_alignment_restart_at = None
        self._last_other_speaker_at = None
        self._last_recovery_at = None
        self._last_stall_visual_feedback = None
        if self._stall_evaluator is not None:
            self._stall_evaluator.base_threshold = float(self.config["threshold"])
            self._stall_evaluator.baseline.base_threshold = float(self.config["threshold"])
            self._stall_evaluator.reset_personalization()
        self.play_state = {"whisper_id": None, "state": "idle", "started_at": None,
                           "est_duration_ms": 0, "updated_at": None, "stale_events": 0}
        self._echo_guard = {"active": False, "text": "", "until": -1e9}
        self._echo_suspect_count = 0
        self._barge_vad_ticks = 0
        self._barge_first_vad_at = None
        self._play_vad_first_at = None
        self._vad_run_ticks = 0
        self._vad_run_started_at = None
        self._two_stage_active = False
        self._two_stage_armed_at = None
        self._two_stage_holdoff = False
        self._utt_start_offset = self._audio_offset_ms()
        self.aligner.reset(0)
        self.align_committed = ""
        if self.speaker_gate is not None:
            self.speaker_gate.set_enabled(bool(self.config.get("speaker_enabled", True)))
            self.speaker_gate.set_threshold(float(self.config.get("speaker_threshold", settings.speaker_threshold)))
            self.speaker_gate.reset()
        self._speaker_snapshot = self._take_speaker_snapshot()
        self._semantic_generation += 1
        self._last_lookahead_key = None
        self._reset_audio_pipeline()
        if self.semantic is not None and settings.semantic_enabled:
            try:
                import threading
                threading.Thread(target=self.semantic.prepare, args=(self.script,), daemon=True,
                                 name="semantic-prepare").start()
            except Exception:
                pass
        self._schedule_lookahead(cue_index=0, force=True)
        if self.speaker_gate is not None and self.speaker_gate.enabled and self.speaker_gate.enroll_source == "profile":
            self._add_event("speaker", "已加载预录声纹", "开场即锁定本人声音，自动忽略主持人和现场旁人")
        self._add_event("start", "开始提词", "正在监听你的讲述，停顿超过阈值才会开口")
        await self.send_state()

    async def pause(self) -> None:
        if not self.started or self.finished or self.paused:
            return
        self.paused = True
        self.holding = False
        self.hold_started_at = None
        self._cancel_pending(emit=False)
        self.partial = ""
        self.align_committed = ""
        self._reset_audio_pipeline(keep_pos=True)
        self._add_event("pause", "暂停耳语", "已暂停监听与提示")
        await self.send_state()

    async def resume(self) -> None:
        if not self.started or self.finished or not self.paused:
            return
        now = self._now()
        self.paused = False
        self.last_progress_at = now
        self.last_substantive_voice_at = now - 100.0
        self.last_vad_activity = now - 100.0
        self.excursion_start = now
        self.whisper_pending = False
        self.last_whisper = None
        self.last_whisper_time = None
        self.last_whisper_cue = None
        self.cue_whisper_count = 0
        self.whispered_in_excursion = False
        self.whisper_generation += 1
        self._reset_audio_pipeline(keep_pos=True)
        self._schedule_lookahead(force=True)
        self._add_event("resume_session", "继续提词", "已恢复监听")
        await self.send_state()

    async def stop(self) -> None:
        if not self.started or self.finished:
            return
        now = self._now()
        self.finished = True
        self.paused = False
        self.holding = False
        self.hold_started_at = None
        self.ended_at = now
        self._cancel_pending(emit=False)
        self._reset_audio_pipeline(keep_pos=True)
        self._add_event("finish", "本次提词结束", f"共触发 {self.stats['whisper_count']} 次耳语")
        await self.send_state()

    async def set_hold(self, on: bool) -> None:
        if not self.started or self.finished:
            return
        if on:
            if self.holding:
                return
            self.holding = True
            self.hold_started_at = self._now()
            self._cancel_pending(emit=False)
            self._add_event("hold", "我自己停一下", "手动停顿期间不会触发耳语，再次开口自动恢复")
        else:
            if not self.holding:
                return
            now = self._now()
            self.holding = False
            self.hold_started_at = None
            self.last_progress_at = now
            self.last_substantive_voice_at = now - 100.0
            self.excursion_start = now
            self.last_whisper = None
            self.last_whisper_time = None
            self.last_whisper_cue = None
            self.cue_whisper_count = 0
            self.whispered_in_excursion = False
            self.whisper_generation += 1
            self._add_event("unhold", "恢复监听", "继续讲，耳语会在卡顿时出现")
        await self.send_state()

    # ------------------------------------------------------------------ Round 4：阶段 / 播放生命周期 / 回声 / Barge-in
    def _audio_offset_ms(self) -> int:
        return self.audio_offset_samples // 16

    def _defense_event(self, event_type: str, payload: Optional[dict] = None,
                       source: str = "realtime") -> None:
        """统一时间轴事件落库（有 defense 会话时才记录）。"""
        if self.defense_mgr is None or not self.defense_id:
            return
        try:
            self.defense_mgr.record_event(
                self.defense_id, event_type, self._audio_offset_ms(), payload or {},
                monotonic_ms=self._now() if self._has_loop() else None, source=source)
        except Exception:
            pass

    def _defense_segment(self, raw_text: str) -> None:
        if self.defense_mgr is None or not self.defense_id:
            return
        try:
            self.defense_mgr.record_transcript_segment(
                self.defense_id,
                min(self._utt_start_offset, self._audio_offset_ms()) or None,
                self._audio_offset_ms(), raw_text, "streaming")
        except Exception:
            pass

    def attach_defense(self, session_id: str, manager) -> None:
        """绑定 Defense Session（由 app 在 defense_session 消息时调用）。"""
        self.defense_id = session_id
        self.defense_mgr = manager
        if manager is not None:
            try:
                manager.update_session(session_id, started_at=time.time(),
                                       session_status="active")
            except Exception:
                pass
        self._defense_event("session_attach", {"session_id": session_id})

    async def set_phase(self, phase: str) -> None:
        """答辩阶段切换（第一版手动切换）。qa/feedback 阶段：
        录音与识别继续，但不再进入讲稿对齐/卡壳提示/语音跳段。"""
        if phase not in ("preparation", "presentation", "qa", "feedback", "finished"):
            return
        if phase == self.phase:
            return
        prev = self.phase
        self.phase = phase
        # 切换即取消旧耳语与生成中提示；对齐上下文重置为稿本前缀（位置保留）
        self._cancel_pending(emit=False)
        self.partial = ""
        self.align_committed = self.script.norm[: int(self.aligner.pos)]
        self._reset_audio_pipeline(keep_pos=True)
        if self.defense_mgr is not None and self.defense_id:
            try:
                self.defense_mgr.record_phase(self.defense_id, phase, self._audio_offset_ms())
            except Exception:
                pass
        ev = self._add_event("phase", f"答辩阶段：{phase}", f"由 {prev} 切换为 {phase}")
        await self._emit({"type": "phase", "phase": phase, "prev": prev,
                          "audio_offset_ms": self._audio_offset_ms(), "event": ev})
        await self.send_state()

    async def on_play_event(self, kind: str, whisper_id: str) -> None:
        """前端播放生命周期上报。过期 whisper_id 直接忽略（stale 防护）。"""
        now = self._now()
        ps = self.play_state
        if ps.get("whisper_id") != whisper_id:
            ps["stale_events"] = int(ps.get("stale_events", 0)) + 1
            return
        if kind not in ("play_started", "play_done", "play_cancelled", "play_error"):
            return
        ps["state"] = {
            "play_started": "playing", "play_done": "completed",
            "play_cancelled": "cancelled", "play_error": "error",
        }[kind]
        ps["updated_at"] = now
        if kind == "play_started":
            ps["started_at"] = now
            self._play_vad_first_at = None
            # 新一轮播放开始时丢弃上一轮/提示前的 ASR 证据，避免陈旧文本绕过回声保护
            self._reset_asr_evidence()
            self._echo_guard = {"active": True, "text": self._echo_guard.get("text", ""),
                                "until": now + max(0.3, ps.get("est_duration_ms", 3000) / 1000) + 0.3}
        else:
            # 播放结束/取消/错误后保留 0.3s 残余回声尾巴
            self._echo_guard = {"active": True, "text": self._echo_guard.get("text", ""),
                                "until": now + 0.3}
        self._barge_trace_add("play_event", event=kind, whisper_id=whisper_id,
                              echo_guard_text=str(self._echo_guard.get("text", ""))[:80],
                              echo_guard_until=self._echo_guard.get("until"),
                              echo_suspect_count=int(self._echo_suspect_count))
        self._defense_event(kind, {"whisper_id": whisper_id})
        await self._emit({"type": "play_state", "state": ps["state"], "whisper_id": whisper_id,
                          "audio_offset_ms": self._audio_offset_ms()})

    def _echo_guard_active(self, now: float) -> bool:
        g = self._echo_guard
        return bool(g.get("active")) and now < float(g.get("until", -1e9))

    def _echo_metrics(self, text: str) -> dict:
        return self._echo_overlap_metrics(text)

    def _evidence_kind(self, text: str, now: float) -> str:
        """Round 5.2 证据三态：A=可确认用户讲话；B=疑似回声；C=证据不足。

        仅基于当前播放窗口内的最近 ASR 文本、新鲜度、稳定性与回声文本相似度；
        不读取测试场景名称，不依赖外部声学参考信号。
        """
        p = self._barge_policy
        n = normalize_text(text or "")
        if not n:
            return "C"
        if self._recent_asr_is_echo or self._barge_echo_suspect(text, now):
            return "B"
        if len(n) < int(p.get("min_a_len", 3)):
            return "C"
        ts = self._recent_asr_at
        if ts is not None:
            if (now - ts) > float(p.get("fresh_s", 0.45)):
                return "C"
            if p.get("require_stable"):
                same_for = 0.0
                if self._asr_evidence_since is not None:
                    same_for = now - self._asr_evidence_since
                if self._asr_evidence_count < 2 and same_for < float(p.get("stable_s", 0.06)):
                    return "C"
        return "A"

    def _barge_allowed(self, now: float) -> bool:
        """Barge-in 是否放行（R5.1 旧策略 / Round 5.2 联合证据策略）。

        窗口外：纯 VAD 证据即可打断。
        窗口内：A 类（新鲜、稳定、足够长且与当前耳语不同的 ASR 文本）放行；
        B 类（疑似回声/提示复述）保护；C 类（短 partial/单字/不稳定/证据不足）
        不放行，由 _tick 中的有界观察窗口处理超时。"""
        p = self._barge_policy
        if not self._echo_guard_active(now):
            return True
        txt = (self._recent_asr_text or "").strip()
        if not txt:
            return False
        if p.get("mode") == "legacy":
            return not self._recent_asr_is_echo
        return self._evidence_kind(txt, now) == "A"

    def _barge_echo_suspect(self, text: str, now: float) -> bool:
        """Barge-in 证据层的疑似回声判定（仅用于播放中的打断放行决策）。

        与对齐/恢复过滤用的 _echo_suspect() 分离：R5.1 的 overlap（除以 max）
        对 4~8 字回声前缀几乎为 0，无法阻止早期 partial 误放行；这里改用包含度
        （LCS / min(len)），在保留"用户按提示接话可恢复/对齐"核心循环的同时，
        只收紧播放窗口内的打断证据。"""
        g = self._echo_guard
        if not g.get("active") or not g.get("text") or now >= float(g.get("until", -1e9)):
            return False
        from .llm import longest_common_substring
        n = normalize_text(text)
        t = str(g.get("text") or "")
        if not n or not t:
            return False
        p = self._barge_policy
        if p.get("mode") != "joint":
            return self._echo_suspect(text, now)
        lcs = longest_common_substring(n, t)
        containment = lcs / max(1, min(len(n), len(t)))
        return containment >= float(p.get("cont_thresh", 0.65))

    def _echo_suspect(self, text: str, now: float) -> bool:
        """文本层疑似回声判定（用于 ASR 抑制/对齐/恢复过滤，保持 R5.1 语义）：
        窗口内且与正在播放的耳语文本接近完整重合（overlap≥0.75）。
        仅用于实时决策（不进对齐/不触发 resume）；原始录音不受影响。"""
        g = self._echo_guard
        if not g.get("active") or not g.get("text") or now >= float(g.get("until", -1e9)):
            return False
        from .llm import longest_common_substring
        n = normalize_text(text)
        t = str(g.get("text") or "")
        if len(n) < 4 or not t:
            return False
        overlap = longest_common_substring(n, t) / max(len(n), len(t))
        return overlap >= 0.75

    def _record_asr_evidence(self, text: str, now: float, stable: bool = False) -> None:
        """记录最近 ASR 证据与稳定性（供 A/B/C 三态与新鲜度判定使用）。

        与 _partial_stable_ready 的稳定性语义保持一致：单调增长（新文本是旧文本的前缀扩展）
        立即可视为已确认；只有回退/改写才需要连续确认。避免 ASR 正常续写一个字时
        恰好撞上 tick，把已经满足 A 类的证据瞬间打回 C 类并清零 VAD tick。"""
        norm = normalize_text(text or "")
        if not norm:
            return
        prev_norm = self._asr_evidence_norm
        if norm == prev_norm:
            self._asr_evidence_count += 1
            if stable:
                self._asr_evidence_count = max(self._asr_evidence_count, 2)
        else:
            monotonic_growth = bool(prev_norm) and norm.startswith(prev_norm)
            self._asr_evidence_norm = norm
            self._asr_evidence_since = now
            self._asr_evidence_count = 2 if (stable or monotonic_growth) else 1
        self._recent_asr_text = text
        self._recent_asr_at = now

    def _reset_asr_evidence(self) -> None:
        self._recent_asr_text = ""
        self._recent_asr_is_echo = True
        self._recent_asr_at = None
        self._c_vad_since = None
        self._asr_evidence_norm = ""
        self._asr_evidence_since = None
        self._asr_evidence_count = 0
        self._last_barge_grade = ""
        self._vad_run_ticks = 0
        self._vad_run_started_at = None
        self._two_stage_active = False
        self._two_stage_armed_at = None
        self._two_stage_holdoff = False

    # ------------------------------------------------------------------ 手动控制
    async def seek_cue(self, cue_index: int, offset: int = 0, kind: str = "seek") -> None:
        res = self.aligner.seek_cue(int(cue_index), int(offset))
        await self._after_manual_jump(res, kind, f"已定位到第 {res.cue_index + 1} 句")

    async def skip_cue(self, kind: str = "skip") -> None:
        res = self.aligner.skip_cue()
        await self._after_manual_jump(res, kind, "已跳过当前句" if not res.finished else "已跳到稿末")

    async def restart_cue(self, kind: str = "restart") -> None:
        res = self.aligner.restart_cue()
        await self._after_manual_jump(res, kind, "已回到当前句开头")

    async def step_cue(self, delta: int) -> None:
        res = self.aligner.advance_cue(int(delta))
        await self._after_manual_jump(res, "skip" if delta > 0 else "seek", "已切换句子")

    async def _after_manual_jump(self, res: AlignResult, kind: str, detail: str) -> None:
        now = self._now()
        self.whisper_generation += 1
        self.whisper_pending = False
        self.last_whisper = None
        self.last_whisper_time = None
        self.last_whisper_cue = None
        self.cue_whisper_count = 0
        self.whispered_in_excursion = False
        self.holding = False
        self.hold_started_at = None
        self.partial = ""
        self.align_committed = ""
        self._reset_audio_pipeline(keep_pos=True)
        if self.started:
            self.last_progress_at = now
            self.last_substantive_voice_at = now - 100.0
            self.last_vad_activity = now - 100.0
            self.excursion_start = now
            if kind == "skip":
                self.stats["jump_count"] += 1
                self._last_alignment_jump_at = now
            elif kind == "restart":
                self.stats["restart_count"] += 1
                self._last_alignment_restart_at = now
            self._last_recovery_at = now
        if res.finished and self.started:
            self.finished = True
            self.paused = False
            self.ended_at = now
            detail = "已到稿末，本次提词完成"
        elif self.started:
            self.finished = False
            self._schedule_lookahead(cue_index=res.cue_index, force=True)
        # 手动跳转后同样重置已提交历史为稿本前缀，避免旧位置文本干扰对齐
        self.align_committed = self.script.norm[: int(res.pos)]
        title = {
            "skip": "跳过这一段",
            "restart": "回到句首",
            "seek": "手动定位",
            "prev": "上一句",
        }.get(kind, "切换句子")
        jump_event = self._add_event(kind, title, detail)
        await self._emit({
            "type": "jump",
            "kind": kind,
            "cue_index": res.cue_index,
            "pos": res.pos,
            "detail": detail,
            "event": jump_event,
            "stats": self._stats_snapshot(now),
        })
        await self.send_state()

    # ------------------------------------------------------------------ 音频管线
    def _reset_audio_pipeline(self, keep_pos: bool = True) -> None:
        self.asr_stream = self.engine.new_stream()
        if self.asr_stream is not None and not keep_pos:
            self.engine.reset_stream(self.asr_stream)
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._vad_probs.clear()
        self.last_vad_activity = self._now() - 100.0
        self._utt_audio = []
        self._utt_audio_len = 0
        self._utt_started_at = None
        self._pending_partial = ""
        self._pending_partial_count = 0
        self._last_applied_partial_norm = ""
        if self.speaker_gate is not None:
            # 保留已记住的声纹，只清掉当前校验窗口，避免跨停顿/跳转混合声音
            self.speaker_gate.clear_probe()
        try:
            self._vad_state = self.vad.new_state()
        except Exception:
            self._vad_state = None

    def _cancel_pending(self, emit: bool = False) -> None:
        was_pending = self.whisper_pending
        self.whisper_generation += 1
        self.whisper_pending = False
        if emit and was_pending:
            asyncio.create_task(self._emit({"type": "whisper_cancel", "reason": "state_change"}))

    def _vad_active(self, now: float) -> bool:
        return (now - self.last_vad_activity) < ACTIVE_VAD_HOLD

    def _process_audio_sync(self, samples: np.ndarray, now: float) -> dict:
        """在工作线程里跑 VAD + 声纹门控 + 流式 ASR，避免 ONNX 推理阻塞事件循环。"""
        # 1) VAD：按 512 样本分帧
        if self._vad_buf.size:
            buf = np.concatenate((self._vad_buf, samples))
        else:
            buf = samples
        pos = 0
        voiced = False
        prob_max = 0.0
        while len(buf) - pos >= VAD_FRAME:
            frame = buf[pos:pos + VAD_FRAME]
            pos += VAD_FRAME
            try:
                prob, self._vad_state = self.vad.prob(frame, self._vad_state)
            except Exception:
                prob = 1.0 if float(np.sqrt(np.mean(frame ** 2))) > 0.02 else 0.0
            prob_max = max(prob_max, float(prob))
            self._vad_probs.append(prob)
            if prob >= settings.vad_threshold:
                self.last_vad_activity = now
                voiced = True
        # VAD 帧是 512 样本（32ms）、音频块是 20ms；短块跨帧时用最近概率兜底判断有声
        if not voiced and self._vad_probs and self._vad_probs[-1] >= settings.vad_threshold:
            voiced = True
            prob_max = max(prob_max, float(self._vad_probs[-1]))
        self._vad_buf = buf[pos:].copy() if pos < len(buf) else np.zeros(0, dtype=np.float32)

        # 2) 声纹门控：开局记录讲者声纹，之后非讲者声音不送入 ASR
        gate_event = None
        similarity = None
        chunks: list[np.ndarray] = []
        if self.speaker_gate is not None:
            g = self.speaker_gate.feed(samples, voiced)
            action = g.get("action")
            gate_event = g.get("event")
            similarity = g.get("similarity")
            if action == "reject":
                if self.asr_stream is not None:
                    self.engine.reset_stream(self.asr_stream)
                return {
                    "text": "", "endpoint": False, "accepted": [],
                    "speaker_event": "rejected", "similarity": similarity,
                    "voiced": bool(voiced), "action": action,
                }
            if action == "drop":
                return {
                    "text": "", "endpoint": False, "accepted": [],
                    "speaker_event": None, "similarity": similarity,
                    "voiced": bool(voiced), "action": action,
                }
            fed = g.get("samples")
            if fed is not None and len(fed):
                chunks = [np.asarray(fed, dtype=np.float32).reshape(-1)]
        else:
            chunks = [samples]

        # 3) 流式 ASR（只喂通过声纹门控的音频）
        text, endpoint = "", False
        accepted: list[np.ndarray] = []
        if self.asr_stream is not None and self.engine.info.asr_ready:
            for chunk in chunks:
                text, endpoint = self.engine.accept_and_decode(self.asr_stream, chunk)
                accepted.append(chunk)
        return {
            "text": text, "endpoint": bool(endpoint), "accepted": accepted,
            "speaker_event": gate_event, "similarity": similarity,
            "voiced": bool(voiced), "vad_prob": round(prob_max, 3), "action": "pass",
        }

    async def feed_audio(self, pcm: bytes) -> None:
        if self.closed or not pcm:
            return
        if len(pcm) % 2 == 1:
            pcm = pcm[:-1]
        # 统一时间轴：无论暂停/阶段如何，收到的原始音频都计入样本偏移
        # （录音旁路在 ws 层独立进行，此处只维护时间轴计数）。
        self.audio_offset_samples += len(pcm) // 2
        if not self.started or self.paused or self.finished:
            return
        try:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        except Exception:
            return
        if samples.size == 0:
            return
        now = self._now()
        if self._utt_started_at is None:
            self._utt_started_at = now

        # 实时管线背压保护：在途处理积压过大时跳过本帧识别（避免事件循环
        # 被洪泛音频压垮、WS 心跳饿死）。录音旁路在 ws 层独立进行，不受影响。
        if self._audio_inflight > 24:
            self.stats["realtime_skipped"] = int(self.stats.get("realtime_skipped", 0)) + 1
            return

        self._audio_inflight += 1
        if self._audio_inflight > self._audio_inflight_max:
            self._audio_inflight_max = self._audio_inflight
        try:
            t0 = time.perf_counter()
            res = await asyncio.to_thread(self._process_audio_sync, samples, now)
        finally:
            self._audio_inflight -= 1
        dec_ms = int((time.perf_counter() - t0) * 1000)
        if (res.get("voiced") and self.play_state.get("state") == "playing"
                and self._play_vad_first_at is None):
            self._play_vad_first_at = now
        self.stats["asr_ms"].append(dec_ms)
        if len(self.stats["asr_ms"]) > 200:
            self.stats["asr_ms"] = self.stats["asr_ms"][-200:]

        speaker_event = res.get("speaker_event")
        accepted = res.get("accepted") or []
        if speaker_event == "rejected":
            await self._handle_speaker_rejected(res.get("similarity"))
            return

        # 只有通过声纹门控的音频才进入两遍识别缓存（非讲者声音不落任何记录）
        for chunk in accepted:
            if chunk is None or not len(chunk):
                continue
            self._utt_audio.append(chunk)
            self._utt_audio_len += int(chunk.size)
            if self._utt_audio_len > 16000 * 25:
                while self._utt_audio and self._utt_audio_len > 16000 * 20:
                    old = self._utt_audio.pop(0)
                    self._utt_audio_len -= int(old.size)

        if not accepted and res.get("voiced"):
            # 其他人的声音持续存在时，不要让卡顿计时误以为讲者安静下来而触发耳语
            self.last_substantive_voice_at = now
            self._last_other_speaker_at = now

        if speaker_event == "enrolled":
            ev = self._add_event("speaker", "声纹已记录", "已悄悄记住你的声音，之后会自动忽略其他人的说话")
            await self._emit({
                "type": "speaker", "enrolled": True, "accepted": True, "similarity": 1.0,
                "event": ev, "stats": self._stats_snapshot(now),
            })
        elif speaker_event == "accepted":
            sim = float(res.get("similarity") or 0.0)
            ev = self._add_event("speaker", "声纹重新匹配", "讲者回来了，继续记录你的演讲")
            await self._emit({
                "type": "speaker", "enrolled": True, "accepted": True,
                "similarity": round(sim, 3), "event": ev, "stats": self._stats_snapshot(now),
            })

        await self._on_asr_update(res.get("text", ""), bool(res.get("endpoint")), now)
        if self._barge_trace_enabled:
            raw_text = res.get("text") or ""
            ov = self._echo_overlap_metrics(raw_text)
            self._barge_trace_add(
                "frame", offset_ms=self._audio_offset_ms(), feed_mono=round(now, 4),
                voiced=bool(res.get("voiced")), vad_prob=float(res.get("vad_prob", 0.0)),
                raw_text=raw_text[:120], endpoint=bool(res.get("endpoint")), asr_ms=dec_ms,
                norm_len=len(normalize_text(raw_text)), echo_overlap=ov["overlap"],
                echo_containment=ov["containment"], partial=self.partial[:120],
                echo_suspect_count=int(self._echo_suspect_count), barge_vad_ticks=int(self._barge_vad_ticks),
            )
        if speaker_event in ("enrolled", "accepted", "window_ok"):
            self._speaker_snapshot = self._take_speaker_snapshot()

    def _apply_hotwords(self, text: str) -> tuple[str, bool]:
        if not text or self.hotwords is None:
            return text, False
        cached = self._hw_cache.get(text)
        if cached is not None:
            return cached
        out, changed = self.hotwords.correct_with_flag(text)
        if changed:
            self.stats["hotword_fixes"] = int(self.stats.get("hotword_fixes", 0)) + 1
        self._hw_cache[text] = (out, changed)
        if len(self._hw_cache) > 256:
            for k in list(self._hw_cache.keys())[:64]:
                self._hw_cache.pop(k, None)
        return out, changed

    def _partial_stable_ready(self, text: str, endpoint: bool) -> bool:
        """ASR partial 稳定性确认：单调增长立即生效；回退/改写需要连续几帧一致。"""
        if endpoint:
            return True
        norm = normalize_text(text)
        prev = self._last_applied_partial_norm
        if not prev or norm.startswith(prev):
            self._pending_partial = ""
            self._pending_partial_count = 0
            return True
        if norm == self._pending_partial:
            self._pending_partial_count += 1
        else:
            self._pending_partial = norm
            self._pending_partial_count = 1
        need = max(1, int(settings.asr_stable_frames))
        return self._pending_partial_count >= need

    def _reset_utt_buffers(self, reset_stream: bool = True) -> None:
        self._utt_audio = []
        self._utt_audio_len = 0
        self._utt_started_at = None
        self._utt_start_offset = self._audio_offset_ms()
        self._pending_partial = ""
        self._pending_partial_count = 0
        self._last_applied_partial_norm = ""
        if reset_stream and not self.closed:
            self.engine.reset_stream(self.asr_stream)

    # ------------------------------------------------------------------ 声纹门控
    def _take_speaker_snapshot(self) -> dict:
        return {
            "pos": int(self.aligner.pos),
            "align_committed": self.align_committed,
            "heard": list(self.heard),
            "last_progress_at": self.last_progress_at,
            "last_substantive_voice_at": self.last_substantive_voice_at,
            "asr_chars": int(self.stats.get("asr_chars", 0)),
            "finished": bool(self.finished),
            "ended_at": self.ended_at,
        }

    def _restore_speaker_snapshot(self, snap: dict) -> None:
        self.aligner.seek(int(snap.get("pos", 0)))
        self.align_committed = snap.get("align_committed", "")
        self.heard = list(snap.get("heard", []))
        self.last_progress_at = float(snap.get("last_progress_at", self.last_progress_at))
        self.last_substantive_voice_at = float(snap.get("last_substantive_voice_at", self.last_substantive_voice_at))
        self.stats["asr_chars"] = int(snap.get("asr_chars", 0))
        self.finished = bool(snap.get("finished", False))
        self.ended_at = snap.get("ended_at")
        self.partial = ""
        self._pending_partial = ""
        self._pending_partial_count = 0
        self._last_applied_partial_norm = ""

    async def _handle_speaker_rejected(self, similarity: Optional[float]) -> None:
        """检测到非讲者：丢弃这一小段并回滚到上一个已确认的讲者进度。"""
        self.stats["speaker_rejected"] = int(self.stats.get("speaker_rejected", 0)) + 1
        self._last_other_speaker_at = self._now()
        snap = self._speaker_snapshot
        if snap is not None:
            self._restore_speaker_snapshot(snap)
        else:
            self.partial = ""
        self._reset_utt_buffers(reset_stream=True)
        sim = float(similarity or 0.0)
        threshold = float(self.speaker_gate.threshold) if self.speaker_gate is not None else 0.0
        ev = self._add_event(
            "speaker", "已忽略其他人的声音",
            f"声纹相似度 {sim:.2f}，低于阈值 {threshold:.2f}，这段不计入演讲进度",
            similarity=round(sim, 3),
        )
        await self._emit({
            "type": "speaker", "enrolled": True, "accepted": False,
            "similarity": round(sim, 3), "theta": threshold,
            "event": ev, "stats": self._stats_snapshot(self._now()),
        })
        await self.send_state()

    async def _refine_utterance(self, streaming_text: str) -> str:
        """端点两遍识别：离线 Paraformer 重解当前句，再按稿本匹配度择优融合。"""
        text = (streaming_text or "").strip()
        if not settings.asr_second_pass or not text:
            return text
        info = getattr(self.engine, "info", None)
        if not (info is not None and getattr(info, "final_ready", False)):
            return text
        if not self._utt_audio or not hasattr(self.engine, "refine"):
            return text
        try:
            audio = np.concatenate(self._utt_audio)
            refined = await asyncio.to_thread(self.engine.refine, audio, text)
            refined = (refined or "").strip()
        except Exception:
            return text
        if not refined or refined == text:
            return text
        ns, nr = normalize_text(text), normalize_text(refined)
        if len(nr) < max(4, int(len(ns) * 0.72)):
            return text  # 离线模型把英文术语/半句丢掉了，不采用
        try:
            s_score, s_fuzzy, _ = self.aligner.score_text(text, use_pinyin=False)
            r_score, r_fuzzy, _ = self.aligner.score_text(refined, use_pinyin=False)
        except Exception:
            return text
        # 只有离线结果在“逐字贴合稿本”上明显更好（同音纠错/补全）才替换
        if r_score >= s_score + 8 and r_fuzzy >= s_fuzzy + 0.02:
            return refined
        if r_fuzzy >= s_fuzzy + 0.08 and r_score >= s_score:
            return refined
        return text

    async def _finalize_utterance(self, streaming_text: str) -> None:
        final_text = await self._refine_utterance(streaming_text)
        final_text, _ = self._apply_hotwords(final_text)
        self.partial = ""
        if final_text:
            cmd = detect_voice_command(final_text)
            if cmd:
                await self._handle_voice_command(cmd, final_text)
                self._reset_utt_buffers(reset_stream=True)
                return
            # 会话历史隔离：仅陈述阶段把识别文本提交进"对齐计算上下文"；
            # heard（原始 ASR 历史）与转写段在所有阶段都保留。
            if self.phase == "presentation":
                self.align_committed = (self.align_committed + final_text)[-MAX_ALIGN_CHARS:]
            self.heard.append(final_text)
            if len(self.heard) > 30:
                self.heard = self.heard[-30:]
            self.stats["asr_chars"] += len(normalize_text(final_text))
            self._defense_segment(final_text)
            await self._emit({
                "type": "asr",
                "heard": self._heard_text(),
                "partial": "",
                "final": final_text,
                "audio_offset_ms": self._audio_offset_ms(),
            })
        self._reset_utt_buffers(reset_stream=True)

    async def _on_asr_update(self, text: str, endpoint: bool, now: float) -> None:
        raw_text = (text or "").strip()
        text, _fixed = self._apply_hotwords(raw_text)

        # 记录最近识别证据（Barge-in 与回声联合判定使用）
        if text:
            self._record_asr_evidence(text, now, stable=bool(endpoint))
        self._recent_asr_is_echo = bool(self._echo_guard_active(now) and self._echo_suspect(text, now))
        _grade = self._evidence_kind(text, now) if (text and self._echo_guard_active(now)) else "C"
        _prev_grade = self._last_barge_grade
        self._last_barge_grade = _grade
        stable_ready: Optional[bool] = None
        if self._barge_trace_enabled:
            ov = self._echo_overlap_metrics(text)
            self._barge_trace_add(
                "asr_update", raw_text=raw_text[:120], text=text[:120], endpoint=bool(endpoint),
                norm_len=len(normalize_text(text)), echo_suspect=bool(self._echo_suspect(text, now)),
                echo_overlap=ov["overlap"], echo_containment=ov["containment"],
                recent_asr_is_echo=bool(self._recent_asr_is_echo),
                evidence_kind=_grade, policy=self._barge_policy.get("name"),
                echo_suspect_count=int(self._echo_suspect_count),
            )

        # Round 5.3 候选 A 原型：A 类证据首次到达时立即评估一次，避免等下一个 100ms tick 相位；
        # 仍保留 3 tick 要求，不改变阈值、不把单字/两字幻觉放为 A。
        if (self._barge_policy.get("immediate_on_a") and _grade == "A" and _prev_grade != "A"
                and self.play_state.get("state") == "playing"
                and self._echo_guard_active(now) and self._vad_active(now)):
            await self._barge_step(now)

        # 疑似回声（播放窗口内与耳语文本高度重合）：不进对齐/指令/恢复判定，
        # 不推进进度、不触发 resume。原始录音在 ws 层旁路，完全不受影响。
        if self._recent_asr_is_echo:
            self._echo_suspect_count += 1
            self._defense_event("echo_suspect", {
                "text": text[:40], "whisper_id": self.play_state.get("whisper_id")})
            if endpoint:
                self._reset_utt_buffers(reset_stream=True)
            return

        changed = text != self.partial

        if changed and text:
            cmd = detect_voice_command(text)
            if cmd:
                await self._handle_voice_command(cmd, text)
                return

        if changed:
            if text:
                stable_ready = self._partial_stable_ready(text, endpoint)
                if stable_ready:
                    if not self.partial:
                        self._utt_start_offset = self._audio_offset_ms()
                    self.partial = text
                    self._last_applied_partial_norm = normalize_text(text)
                    self._pending_partial = ""
                    self._pending_partial_count = 0
                    if is_substantive(text):
                        self.last_substantive_voice_at = now
                    # 仅陈述阶段进入讲稿对齐；问答/点评阶段的识别只用于记录，
                    # 不推进讲稿位置、不触发跳段（老师发言不得污染对齐上下文）
                    if self.phase == "presentation":
                        await self._apply_alignment(self.align_committed + self.partial, "asr")
            else:
                self.partial = ""
            # 空结果：不推进，也不重置任何计时

        if self._barge_trace_enabled:
            self._barge_trace_add(
                "asr_update_result", text=text[:120], endpoint=bool(endpoint),
                changed=bool(changed), stable_ready=stable_ready, partial=self.partial[:120],
                pending_partial=self._pending_partial[:80],
                pending_partial_count=int(self._pending_partial_count),
            )

        if endpoint:
            # 先把当前端点的完整识别结果复核、提交，再重置流
            final_text = text or self.partial
            await self._finalize_utterance(final_text)

    async def sim_text(self, text: str, final: bool = True) -> None:
        """演示/测试用：直接注入一段“识别结果”，不经过麦克风。"""
        if self.closed or not self.started or self.paused or self.finished:
            return
        now = self._now()
        text = (text or "").strip()
        if not text:
            return
        # 与真实 ASR 路径对称：疑似回声不进入对齐；非陈述阶段只记录不对齐
        self._record_asr_evidence(text, now, stable=bool(final))
        self._recent_asr_is_echo = bool(self._echo_guard_active(now) and self._echo_suspect(text, now))
        if self._recent_asr_is_echo:
            self._echo_suspect_count += 1
            self._defense_event("echo_suspect", {
                "text": text[:40], "whisper_id": self.play_state.get("whisper_id")})
            return
        cmd = detect_voice_command(text)
        if cmd:
            await self._handle_voice_command(cmd, text)
            return
        if final:
            self.partial = ""
            if self.phase == "presentation":
                self.align_committed = (self.align_committed + text)[-MAX_ALIGN_CHARS:]
            self.heard.append(text)
            if len(self.heard) > 30:
                self.heard = self.heard[-30:]
            self.stats["asr_chars"] += len(normalize_text(text))
            if is_substantive(text):
                self.last_substantive_voice_at = now
            self._defense_segment(text)
            await self._emit({"type": "asr", "heard": self._heard_text(), "partial": "", "final": text})
            if self.phase == "presentation":
                await self._apply_alignment(self.align_committed, "sim")
        else:
            self.partial = text
            if is_substantive(text):
                self.last_substantive_voice_at = now
            await self._emit({"type": "asr", "heard": self._heard_text(), "partial": self.partial})
            if self.phase == "presentation":
                await self._apply_alignment(self.align_committed + self.partial, "sim")
        self.last_substantive_voice_at = now

    def sim_settle(self) -> None:
        """演示用：模拟一句话说完后的自然安静（让“改口/卡顿”能立刻触发）。"""
        now = self._now()
        self.last_substantive_voice_at = min(self.last_substantive_voice_at, now - QUIET_GRACE - 0.05)
        self.last_vad_activity = now - 100.0

    async def _handle_voice_command(self, cmd: str, text: str) -> None:
        if cmd == "stop":
            ev = self._add_event("command", "语音指令：停", f"识别到「{text}」，已暂停监听")
            self.paused = True
            self.holding = False
            self.hold_started_at = None
            self.partial = ""
            self.align_committed = ""
            self._cancel_pending(emit=False)
            self._reset_audio_pipeline(keep_pos=True)
            await self._emit({"type": "command", "command": "stop", "text": text, "event": ev, "stats": self._stats_snapshot(self._now())})
            await self.send_state()
            return
        ev = self._add_event("command", "语音指令：" + ("跳过" if cmd == "skip" else "重来"), f"识别到「{text}」")
        await self._emit({"type": "command", "command": cmd, "text": text, "event": ev})
        if cmd == "skip":
            await self.skip_cue(kind="skip")
        elif cmd == "restart":
            await self.restart_cue(kind="restart")

    # ------------------------------------------------------------------ 对齐与恢复
    async def _apply_alignment(self, full_text: str, source: str) -> None:
        if self.closed or not self.started or self.paused or self.finished:
            return
        old_pos = self.aligner.pos
        old_cue = self.script.cue_index_at(old_pos)
        res = self.aligner.update(full_text)
        now = self._now()
        if res.changed:
            await self._handle_progress(res, old_pos, old_cue, now, source)
            return
        self._maybe_semantic_fallback(full_text, old_pos, old_cue, source, now)

    async def _sim_jump_cue(self, cue_index: int, old_pos: int, old_cue: int, source: str) -> None:
        res = self.aligner.seek_cue(cue_index, 0)
        res.delta = res.pos - old_pos
        res.changed = res.delta != 0
        res.jump = "skip" if res.delta > 0 else None
        self.stats["semantic_jumps"] = int(self.stats.get("semantic_jumps", 0)) + 1
        await self._handle_progress(res, old_pos, old_cue, self._now(), source + "-semantic")

    def _maybe_semantic_fallback(self, full_text: str, old_pos: int, old_cue: int, source: str, now: float) -> None:
        """字面/拼音对齐找不到位置时，异步用本地 bge-small 语义向量召回下一段候选。"""
        if self.semantic is None or not settings.semantic_enabled:
            return
        if self.closed or not self.started or self.paused or self.finished:
            return
        norm_text = normalize_text(full_text)
        if len(norm_text) < 6:
            return
        if (now - self._last_semantic_at) < 0.7 or self._semantic_busy:
            return
        self._last_semantic_at = now
        self._semantic_busy = True
        query = norm_text[-48:]
        gen = self._semantic_generation
        asyncio.create_task(self._run_semantic_fallback(query, old_pos, old_cue, source, gen))

    def _schedule_seek_task(self, coro):
        return asyncio.create_task(coro)

    async def _run_semantic_fallback(self, query: str, old_pos: int, old_cue: int, source: str, gen: int) -> None:
        try:
            matches = await asyncio.to_thread(self.semantic.match, query, self.script, 12)
        except Exception:
            matches = []
        finally:
            self._semantic_busy = False
        if self.closed or not self.started or self.paused or self.finished or gen != self._semantic_generation:
            return
        if self.aligner.pos != old_pos:
            return
        import re as _re
        meta_re = _re.compile(r"^\s*第\s*\d+\s*页|^\s*第\s*[一二三四五六七八九十]+\s*部分")
        scores = {int(idx): float(sc) for idx, sc in matches}
        threshold = float(settings.semantic_threshold)
        # 当前/已讲区域里若有更高的相似句，说明讲者还在复述这一段，不要往前跳
        cur_best = max([sc for idx, sc in scores.items() if idx <= old_cue] or [0.0])
        best = None
        # 语义兜底只负责“原地改口后往前跟 1 句左右”，不做远距离瞬移：
        # 远跳必须靠字面/关键词锚点或手动跳过，避免把 20% 处与 70% 处相似的句子误判为跳稿。
        for step in range(1, 7):
            idx = old_cue + step
            if idx >= len(self.script.cues):
                break
            cue = self.script.cues[idx]
            if cue.char_start - old_pos > 240:
                break
            if meta_re.search(cue.text or ""):
                continue
            score = scores.get(idx, 0.0)
            need = threshold + 0.025 * (step - 1)
            if score < need:
                continue
            if step == 1:
                if score < cur_best - 0.02:
                    continue
            elif score < cur_best:
                # 往前跨多句时，目标句必须比当前句更像正在说的内容
                continue
            best = (idx, score)
            break
        if best is None:
            return
        idx, score = best
        res = self.aligner.seek_cue(idx, 0)
        res.delta = res.pos - old_pos
        res.changed = res.delta != 0
        if not res.changed:
            return
        res.jump = "skip" if res.delta > 0 else None
        res.confidence = round(float(score), 3)
        self.stats["semantic_jumps"] = int(self.stats.get("semantic_jumps", 0)) + 1
        await self._handle_progress(res, old_pos, old_cue, self._now(), source + "-semantic")

    async def _handle_progress(self, res: AlignResult, old_pos: int, old_cue: int, now: float, source: str) -> None:
        prev_progress_at = self.last_progress_at
        had_pending = self.whisper_pending
        had_whisper = self.whispered_in_excursion
        pause_duration = (now - prev_progress_at) if prev_progress_at > 0 else 0.0

        # 手动停顿期间再次开口 → 自动解除 hold
        auto_unhold = self.holding
        if auto_unhold:
            self.holding = False
            self.hold_started_at = None
            self._add_event("unhold", "检测到你继续讲了", "已自动解除手动停顿")

        if had_whisper and self.last_whisper_time is not None:
            inferred_resume_ms = int((now - self.last_whisper_time) * 1000)
            total_stall_ms = int((now - self.excursion_start) * 1000) if self.excursion_start else 0
            self.stats["resume_count"] += 1
            self.stats["total_stalled_seconds"] += max(0.0, (now - self.excursion_start)) if self.excursion_start else 0.0
            self.stats["resume_ms"].append(inferred_resume_ms)
            self.stats["resume_ms"] = self.stats["resume_ms"][-50:]
            ev = self._add_event(
                "resume", "恢复讲述 · 耳语收起",
                f"停顿 {total_stall_ms / 1000:.1f} 秒后接上，提词用了 {inferred_resume_ms / 1000:.1f} 秒",
                cue_index=res.cue_index,
            )
            self._defense_event("resume", {"resumed_after_ms": inferred_resume_ms,
                                           "total_stall_ms": total_stall_ms,
                                           "cue": res.cue_index})
            await self._emit({
                "type": "resume",
                "had_whisper": True,
                "cue_index": res.cue_index,
                "resumed_after_ms": inferred_resume_ms,
                "total_stall_ms": total_stall_ms,
                "whisper_id": (self.last_whisper or {}).get("id"),
                "event": ev,
                "stats": self._stats_snapshot(now),
                "at": int(time.time() * 1000),
            })
            self.whispered_in_excursion = False
            self.last_whisper_cue = None
            self.cue_whisper_count = 0
        elif had_pending:
            self.whisper_generation += 1
            self.whisper_pending = False
            self._add_event("resume", "恢复讲述", "卡顿解除，未触发耳语")
            await self._emit({"type": "whisper_cancel", "reason": "progress"})

        # 任何新的进度都取消仍在生成中的提示，避免过期提示
        if self.whisper_pending:
            self.whisper_generation += 1
            self.whisper_pending = False
            await self._emit({"type": "whisper_cancel", "reason": "progress"})

        if res.cue_index != old_cue and not had_whisper:
            self.cue_whisper_count = 0
            if self.last_whisper_cue != res.cue_index:
                self.last_whisper_cue = None
        # 讲者已真正对齐到稿件内容：通知声纹门控允许完成静默自动锁定（防开场误录主持人）
        if self.speaker_gate is not None and res.pos >= 4:
            self.speaker_gate.mark_script_matched()
        # 滑动前瞻预合成：趁讲者平稳讲述时在后台预合成下 1–2 句，卡壳时直接命中缓存
        if not res.finished:
            self._schedule_lookahead(cue_index=res.cue_index)

        auto_event = None
        if res.jump == "skip":
            self.stats["jump_count"] += 1
            auto_event = self._add_event("skip", "自动跳稿 · 已重新对齐", f"跟到了第 {res.cue_index + 1} 句")
            self._defense_event("align_skip", {"cue": res.cue_index, "pos": res.pos,
                                               "confidence": res.confidence})
        elif res.jump == "restart":
            self.stats["restart_count"] += 1
            auto_event = self._add_event("restart", "识别到重讲 · 已回到句首", f"第 {res.cue_index + 1} 句")
            self._defense_event("align_restart", {"cue": res.cue_index, "pos": res.pos})

        if res.jump in ("skip", "restart"):
            # 位置跳变后把已提交历史重置为稿本前缀：旧位置的识别文本
            # （含重讲造成的重复片段）不再参与后续对齐，避免光标在
            # 新旧位置之间反复振荡（重讲 → 前进 → 重讲 → 前进）。
            self.align_committed = self.script.norm[: int(res.pos)]

        if self._stall_evaluator is not None:
            # 只在“自然停顿后正常恢复”时采集个人基线：真正卡壳（已提示）或跳段/重讲不进入基线；
            # 单次异常停顿由 PersonalPauseBaseline winsorize 保护，且基线只属于当前会话/演讲者。
            if (not had_whisper and not had_pending and prev_progress_at > 0 and res.delta > 0
                    and res.jump not in ("skip", "restart") and 0.15 <= pause_duration <= 5.0):
                self._stall_evaluator.observe_natural_pause(pause_duration)
            if res.delta > 0:
                self._recent_progress.append((now, int(res.delta)))
                self._last_recovery_at = now
            if had_whisper or had_pending:
                self._last_recovery_at = now
            if res.jump == "skip":
                self._last_alignment_jump_at = now
            elif res.jump == "restart":
                self._last_alignment_restart_at = now
            self._stall_last_decision = None

        self.last_progress_at = now
        self.excursion_start = now
        self.last_substantive_voice_at = max(self.last_substantive_voice_at, now - 0.15)

        if res.finished:
            self.finished = True
            self.paused = False
            self.ended_at = now
            self._cancel_pending(emit=False)
            auto_event = self._add_event("finish", "演讲完成", "已跟到稿末，耳语自动关闭")
        elif self.whisper_pending:
            self.whisper_generation += 1
            self.whisper_pending = False

        await self._emit({
            "type": "align",
            "pos": res.pos,
            "cue_index": res.cue_index,
            "cue_offset": res.cue_offset,
            "cue_progress": res.cue_progress,
            "overall_progress": res.overall_progress,
            "delta": res.delta,
            "jump": res.jump,
            "confidence": res.confidence,
            "aligned_script": res.aligned_script,
            "finished": res.finished,
            "source": source,
            "event": auto_event,
            "stats": self._stats_snapshot(now),
            "at": int(time.time() * 1000),
        })
        if auto_unhold or res.finished or res.jump in ("skip", "restart"):
            await self.send_state()

    # ------------------------------------------------------------------ 卡顿检测与耳语
    def _recent_speech_rate(self, now: float) -> tuple[float, int]:
        """最近 12 秒有效讲稿推进语速（字/秒）；不足以估计时返回 0。"""
        recent = [(t, c) for t, c in self._recent_progress if (now - t) <= 12.0 and c > 0]
        if not recent:
            return 0.0, 0
        chars = sum(c for _, c in recent)
        if len(recent) == 1:
            return round(min(12.0, chars / 1.0), 3), int(chars)
        span = max(1.0, recent[-1][0] - recent[0][0])
        return round(min(12.0, chars / span), 3), int(chars)

    def _build_stall_features(self, now: float, no_prog: float, vad_active: bool) -> StallFeatures:
        pos = int(self.aligner.pos)
        cue_index = self.script.cue_index_at(pos)
        cue_progress = float(self.script.cue_progress_at(pos))
        remaining = self.script.remaining_text(cue_index, pos)
        at_cue_end = bool(cue_progress >= 0.86 or len(normalize_text(remaining)) <= 3)
        last_result = getattr(self.aligner, "last_result", None)
        align_conf = float(getattr(last_result, "confidence", 0.0) or 0.0) if last_result is not None else 1.0
        rate, recent_chars = self._recent_speech_rate(now)
        if rate <= 0.0:
            rate = 4.5
        quiet_for = now - self.last_substantive_voice_at
        base = self._stall_evaluator.baseline.stats() if self._stall_evaluator is not None else {}
        return StallFeatures(
            now=now,
            no_prog=no_prog,
            base_threshold=float(self.config["threshold"]),
            vad_active=bool(vad_active),
            quiet_for=quiet_for,
            at_cue_end=at_cue_end,
            cue_progress=cue_progress,
            align_confidence=align_conf,
            recent_speech_rate=rate,
            recent_chars=recent_chars,
            last_jump_age=(now - self._last_alignment_jump_at) if self._last_alignment_jump_at is not None else None,
            last_restart_age=(now - self._last_alignment_restart_at) if self._last_alignment_restart_at is not None else None,
            last_whisper_age=(now - self.last_whisper_time) if self.last_whisper_time is not None else None,
            whispered_in_excursion=bool(self.whispered_in_excursion),
            whisper_count_in_excursion=int(self.cue_whisper_count),
            repeat_limit=int(self.config.get("repeat_limit", MAX_REPEATS_PER_CUE)),
            other_speaker_active=bool(
                self._last_other_speaker_at is not None and (now - self._last_other_speaker_at) < 0.8
            ),
            speech_active_no_progress=bool(vad_active and quiet_for < 1.0 and no_prog >= 1.0),
            last_recovery_age=(now - self._last_recovery_at) if self._last_recovery_at is not None else None,
            baseline_median=base.get("median"),
            baseline_samples=int(base.get("count") or 0),
            recent_asr_chars=int(self.stats.get("asr_chars", 0)),
        )

    def _compute_status(self, now: float, no_prog: float, vad_active: bool) -> str:
        if not self.started:
            return "idle"
        if self.finished:
            return "finished"
        if self.paused:
            return "paused"
        if self.holding:
            return "holding"
        if self.whisper_pending:
            return "thinking"
        threshold = float(self.config["threshold"])
        if self.whispered_in_excursion and self.last_whisper_time and (now - self.last_whisper_time) < 6.0:
            return "whispering"
        if no_prog >= threshold * 0.55:
            if vad_active:
                return "adjusting"
            return "stalling"
        if no_prog < 0.6 or vad_active:
            return "speaking"
        return "tracking"

    def _schedule_whisper(self, now: float, no_prog: float, *,
                          threshold_override: Optional[float] = None,
                          stall_decision: Optional[dict] = None) -> None:
        threshold = float(threshold_override if threshold_override is not None else self.config["threshold"])
        cue_index = self.script.cue_index_at(self.aligner.pos)
        anchor_pos = self.aligner.pos
        anchor_progress_t = self.last_progress_at
        self.whisper_pending = True
        self.whisper_generation += 1
        gen = self.whisper_generation
        self.trigger_count += 1
        trig = int(time.time() * 1000)
        # 同一轮停顿里“已经提过一次、讲者还没接上”的再次提醒：
        # 响应耗时从“冷却结束 / 阈值到达”的较晚时刻起算，不污染首次响应指标。
        is_repeat = bool(self.whispered_in_excursion and self.last_whisper_time is not None)
        cooldown = whisper_repeat_gap(threshold, self.last_whisper if is_repeat else None)
        if is_repeat:
            due_at = max(anchor_progress_t + threshold, self.last_whisper_time + cooldown)
        else:
            due_at = anchor_progress_t + threshold
        asyncio.create_task(self._generate_whisper(
            gen=gen,
            anchor_pos=anchor_pos,
            anchor_progress_t=anchor_progress_t,
            threshold_at_trigger=threshold,
            trigger_cue=cue_index,
            triggered_at=now,
            triggered_wall=trig,
            due_at=due_at,
            is_repeat=is_repeat,
            stall_decision=stall_decision,
        ))

    def _resolve_target_local(self, trigger_cue: int, anchor_pos: int) -> tuple[int, str]:
        resolver = getattr(self.llm, "resolve_target", None)
        if callable(resolver):
            try:
                return resolver(self.script, trigger_cue, anchor_pos)
            except Exception:
                pass
        ci = max(0, min(len(self.script.cues) - 1, int(trigger_cue)))
        cue = self.script.cues[ci]
        next_cue = self.script.cues[ci + 1] if ci + 1 < len(self.script.cues) else None
        remaining = self.script.remaining_text(ci, anchor_pos)
        if next_cue and (self.script.cue_progress_at(anchor_pos) >= 0.86 or len(normalize_text(remaining)) <= 3):
            return next_cue.index, (next_cue.text.strip() or next_cue.text)
        return cue.index, (remaining.strip() or cue.text.strip())

    async def _generate_whisper(self, gen: int, anchor_pos: int, anchor_progress_t: float,
                                threshold_at_trigger: float, trigger_cue: int,
                                triggered_at: float, triggered_wall: int,
                                due_at: Optional[float] = None,
                                is_repeat: bool = False,
                                stall_decision: Optional[dict] = None) -> None:
        t0 = time.perf_counter()
        cfg = dict(self.config)
        voice = cfg["voice"]
        speed = int(cfg["speed"])
        hint: Optional[Hint] = None
        tts_wait = 1.15 if voice == "xiaoya" else 2.3
        audio_path = None
        tts_ms = 0
        tts_cached = False
        parallel_used = False

        can_parallel = False
        if settings.llm_parallel and cfg["llm_mode"] != "script":
            supports = getattr(self.tts, "supports_speculative", None)
            if callable(supports):
                try:
                    can_parallel = bool(supports(voice))
                except Exception:
                    can_parallel = False

        if can_parallel:
            parallel_used = True
            target_idx, direct_text = self._resolve_target_local(trigger_cue, anchor_pos)
            direct_was_cached = bool(getattr(self.tts, "is_cached", lambda *a: False)(direct_text, voice, speed))
            # 1) 立刻在保底声道合成原句（若已被滑动前瞻预合成，立刻命中磁盘缓存）
            fallback_task = asyncio.create_task(
                self.tts.ensure_async(direct_text, voice, speed, timeout=tts_wait, priority=0, lane="spec")
            )
            # 2) 同时请求 LLM，只给很短的并行预算；超时就播已经/即将就绪的原句
            budget_ms = max(80, int(settings.llm_parallel_ms))
            llm_t0 = time.perf_counter()
            try:
                hint = await asyncio.wait_for(
                    self.llm.suggest(self.script, trigger_cue, anchor_pos, mode=cfg["llm_mode"], timeout_ms=budget_ms),
                    timeout=(budget_ms / 1000.0) + 0.12,
                )
            except asyncio.TimeoutError:
                hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                            fallback_reason=f"LLM 超过 {budget_ms} ms 并行预算，已用原句保底",
                            target_cue=target_idx, latency_ms=int((time.perf_counter() - llm_t0) * 1000))
            except Exception as exc:
                hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                            fallback_reason=f"提词生成异常：{exc}", target_cue=target_idx,
                            latency_ms=int((time.perf_counter() - llm_t0) * 1000))

            if hint.provider == "llm" and normalize_text(hint.text) != normalize_text(direct_text):
                # LLM 在预算内返回了不同改写：在主声道合成改写句，超时则退回已就绪原句
                hint_was_cached = bool(getattr(self.tts, "is_cached", lambda *a: False)(hint.text, voice, speed))
                ts = time.perf_counter()
                try:
                    audio_path = await self.tts.ensure_async(
                        hint.text, voice, speed, timeout=min(tts_wait, 0.70), priority=0, lane="main"
                    )
                except Exception:
                    audio_path = None
                tts_ms = int((time.perf_counter() - ts) * 1000)
                if audio_path is None:
                    audio_path = await fallback_task
                    tts_cached = bool(audio_path and direct_was_cached)
                    hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                                fallback_reason="改写语音未在预算内合成，已播原句保底",
                                target_cue=target_idx, latency_ms=hint.latency_ms)
                else:
                    tts_cached = bool(hint_was_cached)
            else:
                # LLM 没返回 / 返回的就是原句 → 直接用保底声道音频
                ts = time.perf_counter()
                try:
                    audio_path = await fallback_task
                except Exception:
                    audio_path = None
                tts_ms = int((time.perf_counter() - ts) * 1000)
                tts_cached = bool(audio_path and direct_was_cached)
                if hint is None:
                    hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                                fallback_reason="使用原句保底", target_cue=target_idx)
                else:
                    hint.text = direct_text
        else:
            try:
                hint = await self.llm.suggest(
                    self.script, trigger_cue, anchor_pos, mode=cfg["llm_mode"],
                    timeout_ms=settings.ollama_timeout_ms,
                )
            except Exception as exc:
                cue = self.script.cues[trigger_cue]
                hint = Hint(text=cue.text, provider="script-fallback", fallback=True,
                            fallback_reason=f"提词生成异常：{exc}", target_cue=trigger_cue)

            # 生成 TTS（滑动前瞻命中缓存时直接返回，通常 <20ms）。
            # 小雅（Piper 神经语音）首合成约 0.3–0.6s，最多等 1.15s；
            # 小语（MeloTTS 更细腻）单句约 1.0–1.9s，未命中前瞻时给 2.3s 等待。
            hint_was_cached = bool(getattr(self.tts, "is_cached", lambda *a: False)(hint.text, voice, speed))
            ts = time.perf_counter()
            try:
                audio_path = await self.tts.ensure_async(
                    hint.text, voice, speed, timeout=tts_wait, priority=0, lane="main"
                )
            except TypeError:
                # 兼容只实现旧签名的轻量替身
                audio_path = await self.tts.ensure_async(hint.text, voice, speed, timeout=tts_wait)
            except Exception:
                audio_path = None
            tts_ms = int((time.perf_counter() - ts) * 1000)
            tts_cached = bool(audio_path and hint_was_cached)
        assert hint is not None

        # 期间若用户已恢复/暂停/切句，作废本条提示
        if gen != self.whisper_generation:
            return
        now = self._now()
        if (self.closed or not self.started or self.paused or self.holding or self.finished
                or abs(self.last_progress_at - anchor_progress_t) > 1e-9):
            if gen == self.whisper_generation:
                self.whisper_pending = False
            return

        compute_ms = int((time.perf_counter() - t0) * 1000)
        ref_time = due_at if due_at is not None else (anchor_progress_t + threshold_at_trigger)
        decision_ms = max(0, int((now - ref_time) * 1000))
        stall_seconds = round(max(0.0, now - anchor_progress_t), 2)

        cue_for_whisper = hint.target_cue
        if cue_for_whisper is None or cue_for_whisper >= len(self.script.cues):
            cue_for_whisper = trigger_cue
        audio_url = self.tts.url_for(hint.text, cfg["voice"], int(cfg["speed"])) if audio_path else None
        audio_key = (self.tts.cache_key(hint.text, cfg["voice"], int(cfg["speed"])) if audio_path else None)

        whisper = {
            "id": "w_" + uuid.uuid4().hex[:10],
            "trigger_cue_index": trigger_cue,
            "cue_index": cue_for_whisper,
            "cue_text": self.script.cues[cue_for_whisper].text,
            "text": hint.text,
            "provider": hint.provider,
            "model": hint.model,
            "fallback": hint.fallback,
            "fallback_reason": hint.fallback_reason,
            "grounded": hint.grounded,
            "audio_url": audio_url,
            "audio_key": audio_key,
            "voice": cfg["voice"],
            "speed": int(cfg["speed"]),
            "stall_seconds": stall_seconds,
            "threshold": threshold_at_trigger,
            "decision_ms": decision_ms,
            "compute_ms": compute_ms,
            "llm_ms": hint.latency_ms,
            "tts_ms": tts_ms,
            "tts_cached": tts_cached,
            "parallel_tts": parallel_used,
            "created_at": triggered_wall,
            "emitted_at": int(time.time() * 1000),
            "triggered_at_mono": triggered_at,
            "anchor_pos": anchor_pos,
            "is_repeat": bool(is_repeat),
            "audio_offset_ms": self._audio_offset_ms(),
        }
        if stall_decision:
            whisper["stall_policy"] = self.stall_policy_name
            whisper["stall_reasons"] = list(stall_decision.get("reasons") or [])
            whisper["stall_decision"] = stall_decision

        # 播放生命周期：queued（前端收到事件后上报 play_started 转为 playing）
        est_ms = max(600, int(len(normalize_text(hint.text)) / _SPEECH_CHARS_PER_SEC * 1000) + 300)
        self.play_state = {"whisper_id": whisper["id"], "state": "queued",
                           "started_at": None, "est_duration_ms": est_ms,
                           "updated_at": now, "stale_events": 0}
        self._echo_guard = {"active": True, "text": normalize_text(hint.text),
                            "until": now + est_ms / 1000 + 1.0}
        # 新耳语开始：提示发出前的 ASR 文本不属于本轮播放窗口，清空陈旧证据
        self._reset_asr_evidence()
        self._echo_suspect_count = 0
        self._barge_trace_add("whisper_emitted", whisper_id=whisper["id"], text=whisper["text"][:120],
                              echo_guard_until=self._echo_guard.get("until"),
                              est_duration_ms=est_ms)
        self._defense_event("whisper", {"whisper_id": whisper["id"], "cue": whisper["cue_index"],
                                        "text": whisper["text"][:60]})

        self.whisper_pending = False
        self.last_whisper = whisper
        self.last_whisper_time = now
        self.last_whisper_cue = cue_for_whisper
        self.cue_whisper_count += 1
        self.whispered_in_excursion = True
        self.excursion_start = anchor_progress_t

        self.stats["whisper_count"] += 1
        if not is_repeat:
            # 只有同一轮停顿里的首次提词才计入“判定→出声”响应指标
            self.stats["response_ms"].append(decision_ms)
            self.stats["response_ms"] = self.stats["response_ms"][-50:]
            self.stats["lead_ms"].append(int(stall_seconds * 1000))
            self.stats["lead_ms"] = self.stats["lead_ms"][-50:]

        source_label = "Qwen 智能提句" if hint.provider == "llm" else ("原句直提" if hint.provider == "script" else "原句兜底")
        if is_repeat:
            ev = self._add_event(
                "whisper", f"耳语再提醒 · 第 {cue_for_whisper + 1} 句",
                f"仍没接上，停顿 {stall_seconds:.1f} 秒，{decision_ms}ms 内再次轻声提醒 · {source_label}",
                text=hint.text,
            )
        else:
            ev = self._add_event(
                "whisper", f"耳语提示 · 第 {cue_for_whisper + 1} 句",
                f"停顿 {stall_seconds:.1f} 秒，{decision_ms}ms 内出声 · {source_label}",
                text=hint.text,
            )
        await self._emit({
            "type": "whisper",
            "event": ev,
            "stats": self._stats_snapshot(now),
            **whisper,
        })

    async def _tick_loop(self) -> None:
        try:
            while not self.closed:
                await asyncio.sleep(TICK_INTERVAL)
                await self._tick()
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    def start_ticker(self) -> None:
        if self._tick_task is None:
            self._tick_task = asyncio.create_task(self._tick_loop())

    def close(self) -> None:
        self.closed = True
        self.whisper_generation += 1
        self.whisper_pending = False
        if self._tick_task is not None:
            self._tick_task.cancel()
            self._tick_task = None

    async def _finalize_if_quiet(self, now: float) -> None:
        """VAD 判定一句话说完并安静后，提交本轮识别文本并重置流。
        静音等待按语速自适应（快语速更快收句，慢语速多留缓冲），
        这样下一句指令（“跳过/重来/停”）总能作为独立短句被识别。
        """
        if not self.partial:
            return
        silence_needed = 0.50
        if self._utt_started_at is not None:
            elapsed = max(0.4, now - self._utt_started_at)
            rate = len(normalize_text(self.partial)) / elapsed
            if rate >= 4.5:
                silence_needed = 0.40
            elif rate <= 2.2:
                silence_needed = 0.58
            else:
                silence_needed = 0.49
        if (now - self.last_vad_activity) < silence_needed:
            return
        final_text = self.partial.strip()
        await self._finalize_utterance(final_text)

    async def _emit_two_stage_clear(self, reason: str, now: float) -> None:
        armed = self._two_stage_armed_at
        held_ms = round((now - armed) * 1000, 1) if armed is not None else None
        self._two_stage_active = False
        self._two_stage_armed_at = None
        self._barge_trace_add("two_stage_cleared", reason=reason, held_ms=held_ms,
                              grade=self._last_barge_grade, vad_run_ticks=int(self._vad_run_ticks))
        await self._emit({"type": "barge_candidate_cleared", "reason": reason,
                          "whisper_id": self.play_state.get("whisper_id"),
                          "epoch_ms": round(time.time() * 1000, 1), "held_ms": held_ms})

    async def _two_stage_step(self, now: float, vad_active: bool, playing: bool,
                              guard_now: bool, grade: str, final_confirmed: bool) -> None:
        """Round 5.3 候选 C 隔离原型：只发事件，不直接改正式播放器行为。
        候选 = 持续 VAD 达到 candidate_ticks 且当前证据非 B（非疑似回声）且有最近 ASR 文本；
        若证据转为 B（回声）、VAD 结束、播放结束或候选超时，发 cleared 让前端恢复；最终取消仍由
        A 类新鲜非回声文本或 C 类有界超时确认（与候选 B 相同的安全最终门）。"""
        p = self._barge_policy
        if not playing or not guard_now:
            if self._two_stage_active:
                await self._emit_two_stage_clear("play_inactive" if not playing else "guard_end", now)
            self._two_stage_holdoff = False
            return
        if not vad_active:
            if self._two_stage_active:
                await self._emit_two_stage_clear("vad_inactive", now)
            self._two_stage_holdoff = False
            return
        if self._two_stage_active:
            held = now - (self._two_stage_armed_at if self._two_stage_armed_at is not None else now)
            if grade == "B":
                await self._emit_two_stage_clear("echo_B", now)
            elif held >= float(p.get("candidate_hold_s", 1.0)):
                await self._emit_two_stage_clear("timeout", now)
                self._two_stage_holdoff = True
            elif final_confirmed:
                # 已获最终确认：不恢复；随后本 tick 会发 whisper_cancel 让播放器 stop()
                self._two_stage_active = False
                self._two_stage_armed_at = None
            return
        recent = (self._recent_asr_text or "").strip()
        candidate_ok = (
            not self._two_stage_holdoff
            and grade != "B"
            and bool(recent)
            and self._vad_run_ticks >= int(p.get("candidate_ticks", 2))
        )
        if candidate_ok:
            self._two_stage_active = True
            self._two_stage_armed_at = now
            self._barge_trace_add("two_stage_candidate", grade=grade,
                                  vad_run_ticks=int(self._vad_run_ticks), recent_asr_text=recent[:80])
            await self._emit({"type": "barge_candidate", "action": "pause",
                              "whisper_id": self.play_state.get("whisper_id"),
                              "epoch_ms": round(time.time() * 1000, 1),
                              "vad_run_ticks": int(self._vad_run_ticks),
                              "evidence_kind": grade})

    async def _barge_step(self, now: float) -> None:
        """Barge-in 判定（由 _tick 调用；候选 A 会在 A 类证据首次到达时额外调用一次）。"""
        vad_active = self._vad_active(now) if (self.started and not self.paused and not self.finished) else False
        _playing = self.play_state.get("state") == "playing"
        _guard_now = self._echo_guard_active(now)
        _policy = self._barge_policy
        _joint = _policy.get("mode") == "joint"
        _vad_confirm = bool(_policy.get("vad_confirm"))
        _two_stage = bool(_policy.get("two_stage"))
        _grade = self._evidence_kind(self._recent_asr_text, now) if (_playing and _guard_now) else "A"
        _c_elapsed = 0.0
        _c_eligible = False
        _c_timeout_ok = False
        if _joint and vad_active and _playing and _guard_now and _grade == "C":
            if self._c_vad_since is None:
                self._c_vad_since = now
            _nlen = len(normalize_text(self._recent_asr_text or ""))
            _c_eligible = bool(self._recent_asr_text.strip()) and self._recent_asr_at is not None and _nlen >= int(_policy.get("c_timeout_min_len", 2))
            _c_elapsed = max(0.0, now - self._c_vad_since)
            if _c_eligible and float(_policy.get("c_timeout_s", 0.0)) > 0 and _c_elapsed >= float(_policy.get("c_timeout_s", 0.0)):
                _c_timeout_ok = True
        elif _joint:
            self._c_vad_since = None
        # Round 5.3 候选 B/C：持续 VAD 候选只提供“去抖已满足”的计数；最终取消仍必须 A 类或 C 超时确认
        if _joint and vad_active and _playing and _guard_now:
            if self._vad_run_ticks == 0:
                self._vad_run_started_at = now
            self._vad_run_ticks += 1
        elif _joint:
            self._vad_run_ticks = 0
            self._vad_run_started_at = None
        _confirm_vad_ticks = max(1, int(_policy.get("confirm_vad_ticks", 3)))
        if _joint:
            if _vad_confirm:
                _final_ok = (not _guard_now) or _grade == "A" or _c_timeout_ok
                _vad_ready = (not _guard_now) or self._vad_run_ticks >= _confirm_vad_ticks
                allowed_now = bool(vad_active and _playing and _final_ok and _vad_ready)
            else:
                allowed_now = bool(vad_active and _playing and ((not _guard_now) or _grade == "A" or _c_timeout_ok))
        else:
            allowed_now = bool(vad_active and _playing and self._barge_allowed(now))
        if _two_stage:
            await self._two_stage_step(now, vad_active, _playing, _guard_now, _grade, allowed_now)
        if allowed_now:
            if self._barge_first_vad_at is None:
                self._barge_first_vad_at = now
            if _vad_confirm:
                self._barge_vad_ticks = max(self._barge_vad_ticks + 1, 3)
            else:
                self._barge_vad_ticks += 1
        else:
            self._barge_vad_ticks = 0
            self._barge_first_vad_at = None
        if (self._barge_trace_enabled
                and (self.play_state.get("state") in ("playing", "stopping")
                     or self._echo_guard_active(now) or self._barge_vad_ticks > 0 or vad_active)):
            self._barge_trace_add(
                "tick", vad_active=bool(vad_active), barge_allowed=allowed_now,
                barge_vad_ticks=int(self._barge_vad_ticks),
                vad_run_ticks=int(self._vad_run_ticks),
                vad_confirm=bool(_vad_confirm),
                last_vad_age_ms=round((now - self.last_vad_activity) * 1000, 1),
                barge_first_vad_at=self._barge_first_vad_at,
                evidence_kind=_grade, c_elapsed_ms=round(_c_elapsed * 1000, 1),
                c_timeout_eligible=bool(_c_eligible), c_timeout_ok=bool(_c_timeout_ok),
                policy=_policy.get("name"),
                echo_suspect_count=int(self._echo_suspect_count),
                two_stage_active=bool(self._two_stage_active),
            )
        if self._barge_vad_ticks >= 3:
            self._barge_vad_ticks = 0
            first_vad_at = self._barge_first_vad_at or now
            barge_ms = int((now - first_vad_at) * 1000)
            self.stats["barge_ms"] = barge_ms
            first_voiced_at = self._play_vad_first_at
            self._barge_first_vad_at = None
            wall_offset = time.time() - now
            if _vad_confirm:
                _via = ("outside_guard" if not _guard_now else
                        ("vad_confirm_c_timeout" if _c_timeout_ok else "vad_confirm_a"))
            else:
                _via = ("legacy" if not _joint else
                        ("c_timeout" if _c_timeout_ok else
                         ("asr_A" if _guard_now and _grade == "A" else "outside_guard")))
            server_timing = {
                "first_vad_active_epoch_ms": round((first_voiced_at + wall_offset) * 1000, 1) if first_voiced_at is not None else None,
                "barge_condition_met_epoch_ms": round((first_vad_at + wall_offset) * 1000, 1),
                "cancel_emitted_epoch_ms": round(time.time() * 1000, 1),
                "barge_ms": barge_ms,
                "vad_ticks_required": 3,
                "echo_guard_active_at_cancel": self._echo_guard_active(now),
                "echo_guard_text": str(self._echo_guard.get("text", ""))[:80],
                "recent_asr_text_at_cancel": self._recent_asr_text[:80],
                "recent_asr_is_echo_at_cancel": bool(self._recent_asr_is_echo),
                "echo_suspect_count": int(self._echo_suspect_count),
                "policy": _policy.get("name"),
                "evidence_kind_at_cancel": _grade,
                "barge_via": _via,
                "c_elapsed_ms_at_cancel": round(_c_elapsed * 1000, 1),
                "vad_confirm": bool(_vad_confirm),
                "vad_run_ticks_at_cancel": int(self._vad_run_ticks),
                "vad_run_started_epoch_ms": round((self._vad_run_started_at + wall_offset) * 1000, 1) if self._vad_run_started_at is not None else None,
                "two_stage_active_at_cancel": bool(self._two_stage_active),
            }
            self._barge_trace_add("barge_cancel", barge_ms=barge_ms,
                                  first_vad_at=first_vad_at, server_timing=server_timing,
                                  audio_offset_ms=self._audio_offset_ms())
            # 进入 stopping：阻止重复取消；等待前端上报 play_cancelled/done
            if self.play_state.get("state") == "playing":
                self.play_state["state"] = "stopping"
            self._two_stage_active = False
            self._two_stage_armed_at = None
            self._defense_event("barge_in", {"barge_ms": barge_ms})
            await self._emit({"type": "whisper_cancel", "reason": "barge",
                              "barge_ms": barge_ms,
                              "server_timing": server_timing,
                              "audio_offset_ms": self._audio_offset_ms()})

    async def _tick(self) -> None:
        now = self._now()
        if self.started and not self.paused and not self.finished:
            await self._finalize_if_quiet(now)
        vad_active = self._vad_active(now) if (self.started and not self.paused and not self.finished) else False

        await self._barge_step(now)

        if self.started and not self.paused and not self.finished:
            no_prog = max(0.0, now - self.last_progress_at)
            quiet_for = now - self.last_substantive_voice_at
            threshold = float(self.config["threshold"])
            can_trigger = (
                self.config["whisper_enabled"]
                and not self.holding
                and not self.whisper_pending
                and self.started
                and not self.paused
                and not self.finished
                and self.phase == "presentation"
                and self.aligner.pos < self.script.total_chars
            )
            if self._stall_evaluator is not None:
                if can_trigger:
                    decision = self._stall_evaluator.evaluate(self._build_stall_features(now, no_prog, vad_active))
                    dec_dict = decision.to_dict()
                    self._stall_last_decision = dec_dict
                    self._stall_timeline.append({
                        "t": round(now, 3), "no_prog": round(no_prog, 3), "action": decision.action,
                        "should_trigger": decision.should_trigger,
                        "effective_threshold": decision.effective_threshold,
                        "reasons": list(decision.reasons),
                        "visual_feedback": decision.visual_feedback,
                    })
                    if decision.should_trigger:
                        self._schedule_whisper(
                            now, no_prog, threshold_override=decision.effective_threshold,
                            stall_decision=dec_dict,
                        )
                else:
                    self._stall_last_decision = {
                        "policy": self.stall_policy_name, "action": "idle", "should_trigger": False,
                        "effective_threshold": float(self.config["threshold"]),
                        "score": 0.0, "reasons": ["can_trigger_false"], "warnings": [],
                        "visual_feedback": None, "diagnostics": {},
                    }
            elif can_trigger and no_prog >= threshold:
                cue_index = self.script.cue_index_at(self.aligner.pos)
                repeat_ok = True
                # 同一轮停顿里，提示的可能是“下一句”（和当前所在句不同），
                # 所以冷却与次数上限必须按“本轮停顿”判断，不能拿提示句和当前句比较；
                # 否则跨句提示每次 tick 都会重新触发，耳语不断从头重播。
                if self.whispered_in_excursion and self.last_whisper_time is not None:
                    cooldown = whisper_repeat_gap(threshold, self.last_whisper)
                    if (now - self.last_whisper_time) < cooldown:
                        repeat_ok = False
                    if self.cue_whisper_count >= int(self.config["repeat_limit"]):
                        repeat_ok = False
                elif self.last_whisper is not None and self.last_whisper_cue == cue_index:
                    # 保险：状态未标记为同一轮时，同一句也不要在冷却内重复
                    cooldown = whisper_repeat_gap(threshold, self.last_whisper)
                    if (now - (self.last_whisper_time or 0.0)) < cooldown:
                        repeat_ok = False
                    if self.cue_whisper_count >= int(self.config["repeat_limit"]):
                        repeat_ok = False
                # 没有新的有意义识别结果，且真正安静下来才提示；
                # 若识别持续吐字（正在改口），最多多等 VOICE_GRACE_CAP 秒后强制兜底。
                voice_quiet = quiet_for >= QUIET_GRACE and (not vad_active or quiet_for >= 0.8)
                voice_capped = no_prog >= threshold + VOICE_GRACE_CAP
                if repeat_ok and (voice_quiet or voice_capped):
                    self._schedule_whisper(now, no_prog)
        else:
            no_prog = 0.0

        status = self._compute_status(now, no_prog, vad_active)
        elapsed = (now - self.started_at) if (self.started and self.started_at is not None) else 0.0
        hold_seconds = (now - self.hold_started_at) if (self.holding and self.hold_started_at is not None) else 0.0
        tick_msg = {
            "type": "tick",
            "t": round(now, 3),
            "stall_seconds": round(no_prog, 2),
            "threshold": float(self.config["threshold"]),
            "vad": bool(vad_active),
            "status": status,
            "whisper_pending": self.whisper_pending,
            "elapsed_seconds": round(elapsed, 1),
            "hold_seconds": round(hold_seconds, 1),
            "ready_for_prompt": bool(self.whispered_in_excursion),
        }
        if self._stall_evaluator is not None:
            tick_msg["stall_policy"] = self.stall_policy_name
            tick_msg["stall_decision"] = self._stall_last_decision
            if self._stall_last_decision and self._stall_last_decision.get("visual_feedback"):
                tick_msg["visual_feedback"] = self._stall_last_decision.get("visual_feedback")
        await self._emit(tick_msg)

    # ------------------------------------------------------------------ 快照
    def _heard_text(self) -> str:
        parts = self.heard[-12:]
        if self.partial:
            parts = parts + [self.partial]
        text = " ".join(p for p in parts if p)
        if len(text) > 260:
            text = "…" + text[-260:]
        return text

    def _stats_snapshot(self, now: float) -> dict:
        st = self.stats

        def avg(values: list) -> Optional[int]:
            return int(sum(values) / len(values)) if values else None

        if self.started:
            end = self.ended_at if (self.finished and self.ended_at is not None) else now
            duration = max(0.0, end - (self.started_at or end))
        else:
            duration = 0.0
        pos = self.aligner.pos
        completed = sum(1 for c in self.script.cues if c.char_end <= pos)
        return {
            "duration_seconds": round(duration, 1),
            "progress": round(self.script.overall_progress_at(pos), 4),
            "cues_completed": completed,
            "total_cues": len(self.script.cues),
            "whisper_count": st["whisper_count"],
            "resume_count": st["resume_count"],
            "asr_chars": st["asr_chars"],
            "jump_count": st["jump_count"],
            "restart_count": st["restart_count"],
            "total_stalled_seconds": round(st["total_stalled_seconds"], 1),
            "last_asr_ms": st["asr_ms"][-1] if st["asr_ms"] else None,
            "avg_asr_ms": avg(st["asr_ms"]),
            "max_asr_ms": max(st["asr_ms"]) if st["asr_ms"] else None,
            "realtime_skipped": int(st.get("realtime_skipped", 0)),
            "audio_inflight_max": int(getattr(self, "_audio_inflight_max", 0)),
            "hotword_fixes": int(st.get("hotword_fixes", 0)),
            "semantic_jumps": int(st.get("semantic_jumps", 0)),
            "speaker_rejected": int(st.get("speaker_rejected", 0)),
            "last_response_ms": st["response_ms"][-1] if st["response_ms"] else None,
            "avg_response_ms": avg(st["response_ms"]),
            "last_lead_ms": st["lead_ms"][-1] if st["lead_ms"] else None,
            "avg_lead_ms": avg(st["lead_ms"]),
            "last_resume_ms": st["resume_ms"][-1] if st["resume_ms"] else None,
            "fastest_resume_ms": min(st["resume_ms"]) if st["resume_ms"] else None,
            "avg_resume_ms": avg(st["resume_ms"]),
        }

    async def send_state(self) -> None:
        now = self._now()
        pos = self.aligner.pos
        cue_index = self.script.cue_index_at(pos)
        state = {
            "type": "session_state",
            "session_id": self.id,
            "script_id": self.script.id,
            "started": self.started,
            "paused": self.paused,
            "holding": self.holding,
            "finished": self.finished,
            "config": dict(self.config),
            "align": {
                "pos": pos,
                "cue_index": cue_index,
                "cue_offset": max(0, pos - self.script.cues[cue_index].char_start) if self.script.cues else 0,
                "cue_progress": round(self.script.cue_progress_at(pos), 4),
                "overall_progress": round(self.script.overall_progress_at(pos), 4),
                "total_chars": self.script.total_chars,
            },
            "total_chars": self.script.total_chars,
            "cues": [{"index": c.index, "paragraph": c.paragraph, "text": c.text,
                      "char_start": c.char_start, "char_end": c.char_end} for c in self.script.cues],
            "heard": self._heard_text(),
            "partial": self.partial,
            # 只有仍处于“卡顿等接话”的这次停顿里才把上一句耳语视为有效显示；
            # 一旦讲者重新开口 / 跳稿 / 重来，旧耳语立即失效，避免状态同步把它复活。
            "last_whisper": self.last_whisper if self.whispered_in_excursion else None,
            "whisper_pending": self.whisper_pending,
            "events": list(self.events),
            "stats": self._stats_snapshot(now),
            "stall_seconds": round(max(0.0, now - self.last_progress_at), 2) if (self.started and not self.paused and not self.finished) else 0.0,
            "speaker": (self.speaker_gate.state_dict() if self.speaker_gate is not None
                        else {"enabled": False, "status": "disabled", "enrolled": False}),
            "models": {
                "asr": self.engine.info.to_dict(),
                "tts": {"available": self.tts.available, "voices": self.tts.voices},
                "llm": self.llm.status(),
            },
            "phase": self.phase,
            "audio_offset_ms": self._audio_offset_ms(),
            "play_state": dict(self.play_state),
            "defense_id": self.defense_id,
            "echo_suspect_count": self._echo_suspect_count,
            "stall_policy": dict(self.stall_policy_info),
            "at": int(time.time() * 1000),
        }
        await self._emit(state)

    def initial_state(self) -> dict:
        # 给 WS 连接最初的欢迎包（同步构造）
        pos = self.aligner.pos
        ci = self.script.cue_index_at(pos)
        return {
            "type": "session_state",
            "session_id": self.id,
            "script_id": self.script.id,
            "started": False,
            "paused": False,
            "holding": False,
            "finished": False,
            "config": dict(self.config),
            "align": {
                "pos": 0,
                "cue_index": ci,
                "cue_offset": 0,
                "cue_progress": 0.0,
                "overall_progress": 0.0,
                "total_chars": self.script.total_chars,
            },
            "total_chars": self.script.total_chars,
            "cues": [{"index": c.index, "paragraph": c.paragraph, "text": c.text,
                      "char_start": c.char_start, "char_end": c.char_end} for c in self.script.cues],
            "heard": "",
            "partial": "",
            "last_whisper": None,
            "whisper_pending": False,
            "events": [],
            "stats": self._stats_snapshot(self._now() if self._has_loop() else 0.0),
            "stall_seconds": 0.0,
            "speaker": (self.speaker_gate.state_dict() if self.speaker_gate is not None
                        else {"enabled": False, "status": "disabled", "enrolled": False}),
            "models": {
                "asr": self.engine.info.to_dict(),
                "tts": {"available": self.tts.available, "voices": self.tts.voices},
                "llm": self.llm.status(),
            },
            "stall_policy": dict(self.stall_policy_info),
            "at": int(time.time() * 1000),
        }

    @staticmethod
    def _has_loop() -> bool:
        try:
            asyncio.get_running_loop()
            return True
        except RuntimeError:
            return False
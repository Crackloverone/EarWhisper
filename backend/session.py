"""单次提词会话：音频 -> VAD/流式 ASR -> 模糊对齐 -> 卡顿检测 -> 耳语提示 -> 恢复识别。

所有状态变更都会通过事件推送给前端：
session_state / tick / asr / align / jump / whisper / whisper_cancel / resume / command / event
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections import deque
from difflib import SequenceMatcher
from typing import Any, Awaitable, Callable, Optional

import numpy as np

from .aligner import AlignResult, ScriptAligner
from .asr import SileroVAD, SpeechEngine
from .config import DEFAULT_VOICE, VOICE_PROFILES, settings
from .hotwords import build_hotword_bias
from .recite_coach import (
    COACH_STAGE_META,
    generate_semantic_cues_async,
    has_hesitation,
    plan_coach_levels,
    role_based_cue,
)
from .brain_coach import (
    BRAIN_PERSONAS,
    BrainCard,
    BrainChoice,
    lookahead_candidates,
    rule_brain_card,
    select_brain_hint,
)
from .llm import Hint, LLMService
from .script_model import ScriptModel, normalize_for_script, normalize_text
from .lang import detect_script_language, detect_text_language, is_english_dominant
from .semantic import SemanticMatcher
from .speaker import SpeakerGate, SpeakerVerifier
from .tts import TTSService
from . import overlap as _overlap_preload  # noqa: F401  主线程模块导入时预载 onnxruntime，避免运行期音频线程懒加载 DLL
from .self_test import (
    SemanticStallDetector, build_cue_outline, build_self_test_snapshot,
    choose_ladder_step, compute_self_test_score, is_meaningful_qa_text,
    match_slots, next_ladder_level,
)
from .policy_bandit import PolicyLearner
from .training_store import TrainingStore, read_accepted_defense_corrections

SAMPLE_RATE = 16000
VAD_FRAME = 512
TICK_INTERVAL = 0.10
QUIET_GRACE = 0.32          # 最后一个“有意义的词”之后至少安静这么久才提示
VOICE_GRACE_CAP = 1.6       # 即使识别一直在吐字，超过阈值这么久无新进度也强制提示
ACTIVE_VAD_HOLD = 0.36      # VAD 活跃保持时间
MAX_ALIGN_CHARS = 260
MAX_REPEATS_PER_CUE = 3
DEFAULT_REPEATS_PER_CUE = 2
# 同一轮停顿里两次耳语之间的最小间隔：至少让上一句耳语完整播完，再留一点反应时间。
# 否则长句会被冷却时间提前打断、不断从开头重播，听起来像反复卡在第一个字。
MIN_WHISPER_REPEAT_GAP = 4.2
_SPEECH_CHARS_PER_SEC = 4.5
_REPEAT_AUDIO_GUARD = 0.8

# 使用场景：演讲/汇报提词 vs 背诵助记
SCENE_MODES = ("speech", "defense", "recite")
RECITE_DEFAULT_THRESHOLD = 1.5
RECITE_FIRST_UNITS = 3     # 第一次提醒：只给开头 3 个字/词作为引子
RECITE_SECOND_UNITS = 8    # 第三次机会前（最多提醒 3 次时）补充到 8 个字/词
RECITE_FULL_UNITS = 999    # 最后一次提醒：补齐当前句剩余全文

# 语音助手：唤醒词“小爱同学”，唤醒后支持重新开始 / 从 XXX 开始 / 暂停 / 跳过等
WAKE_WORD = "小爱同学"
WAKE_ALIASES = (
    "小爱同学", "小艾同学", "小爱同雪", "小艾同雪",
    "小爱童鞋", "小艾童鞋", "小哎同学", "小哎同雪",
    "爱同学", "艾同学", "哎同学", "菜同学", "赖同学",
    "小爱",
)
# 背诵模式解码期热词：让流式模型优先正确识别唤醒词和常用指令，减少“小爱同学曾/提示意”这类截断误识
WAKE_DECODER_TERMS = (
    "小爱同学", "爱同学", "小艾同学", "开始背诵", "背诵开始", "背诵暂停", "暂停背诵", "继续", "暂停", "提示一下", "提醒一下", "提醒", "重新开始", "下一句", "上一句",
)
_TONGXUE_CACHE: dict[str, bool] = {}
_AI4_CHAR_CACHE: dict[str, bool] = {}
_PINYIN_SEQ_CACHE: dict[str, tuple[str, ...]] = {}
_WAKE_PREFIX_FILLERS = set("嗯啊呃额哎唉欸诶喂你好那个这那好请")
_WAKE_LEAD_FILLERS = (
    "那个", "现在", "麻烦", "帮我", "给我", "请", "把", "嗯", "啊", "呃", "额", "诶", "欸", "那", "好",
)
VOICE_COMMAND_GRACE = 1.0
_WAKE_ARMED_WINDOW = 8.0
_ASSISTANT_EXACT_ACTIONS: list[tuple[str, tuple[str, ...]]] = [
    ("restart_all", ("重新开始", "从头开始", "从头再来", "从头来", "重头开始", "回到开头", "从开头开始", "从现在开始")),
    ("restart_cue", ("重来", "重讲", "重说", "再来一遍", "再讲一遍", "重来一遍", "重来这句", "重讲这句", "重新讲这句")),
    ("pause", (
        "暂停", "背诵暂停", "暂停背诵", "暂停背", "暂停演讲", "暂停提词",
        "停止背诵", "背诵停止", "停止背", "停止演讲", "停止提词", "结束背诵", "背诵结束",
        "先停一下", "停一下", "停下", "停止", "停", "别说了", "别背了", "不背了",
    )),
    ("resume", ("开始背诵", "背诵开始", "开始背", "开始讲", "开始演讲", "开始提词", "开始", "开讲", "继续", "继续背诵", "继续背", "恢复背诵", "恢复演讲", "恢复提词", "接着讲", "继续讲", "继续提词", "接着来")),
    ("prev", ("上一句", "上一段", "前一句", "回到上一句")),
    ("skip", ("跳过", "下一句", "下一段", "下一部分", "下一个", "跳到下一段", "往后跳", "跳过这句", "跳过这段")),
    ("hint", ("提示一下", "提示", "提醒一下", "提醒", "提醒我一下", "提醒我", "再提示一遍", "再提示一下", "给点提示", "给我点提示", "帮我提示", "该说什么", "接下来是什么")),
]

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _parse_cn_number(text: str) -> Optional[int]:
    s = (text or "").strip()
    if not s:
        return None
    if s.isdigit():
        try:
            return int(s)
        except ValueError:
            return None
    total, num = 0, 0
    for ch in s:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch == "十":
            total += (num or 1) * 10
            num = 0
        elif ch == "百":
            total += (num or 1) * 100
            num = 0
        else:
            return None
    return total + num


def _is_ai4_char(ch: str) -> bool:
    """判断单字常用读音是否满足「(声母 +) ai、第四声」，例如 爱/艾/赖/菜/蔡/太/代/在。"""
    if ch in _AI4_CHAR_CACHE:
        return _AI4_CHAR_CACHE[ch]
    ok = False
    try:
        from pypinyin import Style, lazy_pinyin
        tones = lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
        if tones:
            py = str(tones[0]).lower()
            if py.endswith("4"):
                base = py[:-1]
                ok = len(base) >= 2 and base.endswith("ai")
    except Exception:
        ok = False
    _AI4_CHAR_CACHE[ch] = ok
    return ok


def _is_tongxue_pair(pair: str) -> bool:
    """判断两字是否为「同学 / 同雪 / 童鞋 / 童学 / 通学」等 t óng x ué 同音组合。"""
    if len(pair) != 2:
        return False
    if pair in ("同学", "同雪", "童鞋", "童学", "通学", "铜学", "同血", "彤学"):
        return True
    cached = _TONGXUE_CACHE.get(pair)
    if cached is not None:
        return cached
    ok = _pinyin_sequence(pair) == ("tong", "xue")
    if len(_TONGXUE_CACHE) > 1024:
        _TONGXUE_CACHE.clear()
    _TONGXUE_CACHE[pair] = ok
    return ok


def _pinyin_sequence(text: str) -> tuple[str, ...]:
    """无声调拼音序列，用于唤醒指令的同音容错（提示意≈提示一下、重新开≈重新开始）。"""
    key = normalize_text(text)
    if not key:
        return ()
    cached = _PINYIN_SEQ_CACHE.get(key)
    if cached is not None:
        return cached
    seq: tuple[str, ...] = ()
    try:
        from pypinyin import lazy_pinyin
        seq = tuple(str(x).lower() for x in lazy_pinyin(key, errors="ignore") if str(x).strip())
    except Exception:
        seq = ()
    if len(_PINYIN_SEQ_CACHE) > 4096:
        _PINYIN_SEQ_CACHE.clear()
    _PINYIN_SEQ_CACHE[key] = seq
    return seq


def _is_wake_head_char(ch: str) -> bool:
    if ch in ("小", "我"):
        return True
    seq = _pinyin_sequence(ch)
    return bool(seq) and seq[0] == "xiao"


def _fuzzy_wake_at(norm: str, idx: int) -> str:
    """匹配唤醒词变体：
    1) 「小/晓/笑/肖… + 任意 (X+ai) 第四声 + 同学/同雪/童鞋…」（兼容流式截断 小爱同/小爱）；
    2) 「我爱同学」这类离线/合成音误识；
    3) 首字被麦吞掉或误识时的 3 字「(X+ai) 第四声 + tóng xué」，如 爱同学 / 菜同学 / 赖同学 / 蔡同学 / 太同学 / 爱同雪。"""
    if idx < 0 or idx + 1 >= len(norm):
        return ""
    first = norm[idx]
    ch1 = norm[idx + 1]
    if first == "我":
        # 离线/合成音常把“小爱同学”识别成“我爱同学”；只认完整四字，避免“我爱…”误唤醒
        if ch1 != "爱" or not _is_tongxue_pair(norm[idx + 2:idx + 4]):
            return ""
        return norm[idx:idx + 4]
    if first == "小" or _is_wake_head_char(first):
        if _is_ai4_char(ch1):
            tail = norm[idx + 2:]
            if len(tail) >= 2 and _is_tongxue_pair(tail[:2]):
                return norm[idx:idx + 4]
            if tail.startswith("同"):
                return norm[idx:idx + 3]
            return norm[idx:idx + 2]
    # 3 字兜底：蓝牙/降噪吞掉首字「小」或首字拉偏时，识别到「爱同学 / 菜同学 / 赖同学…」也立即触发
    if idx + 3 <= len(norm) and _is_ai4_char(first) and _is_tongxue_pair(norm[idx + 1:idx + 3]):
        return norm[idx:idx + 3]
    return ""


def _strip_wake_prefix(text: str, anywhere: bool = False) -> Optional[tuple[str, str]]:
    """识别唤醒词；返回 (唤醒词, 剩余指令文本)。支持口头前缀和多种同音误识别。
    anywhere=True 时允许唤醒词前面带有上一句 ASR 残留文本（流式未及时端点），只在末尾 96 字内查找。"""
    norm = normalize_text(text)
    if not norm:
        return None
    if anywhere and len(norm) > 96:
        norm = norm[-96:]

    def prefix_ok(prefix: str) -> bool:
        if anywhere:
            return True
        return len(prefix) <= 4 and all(ch in _WAKE_PREFIX_FILLERS for ch in prefix)

    raw_hits: list[tuple[int, str]] = []
    if anywhere:
        for alias in WAKE_ALIASES:
            start = 0
            while True:
                pos = norm.find(alias, start)
                if pos < 0:
                    break
                if prefix_ok(norm[:pos]):
                    raw_hits.append((pos, alias))
                start = pos + 1
        for idx, ch in enumerate(norm):
            if not (_is_wake_head_char(ch) or _is_ai4_char(ch)):
                continue
            hit = _fuzzy_wake_at(norm, idx)
            if hit and prefix_ok(norm[:idx]):
                raw_hits.append((idx, hit))
    else:
        for alias in WAKE_ALIASES:
            pos = norm.find(alias, 0, 6)
            if pos >= 0 and prefix_ok(norm[:pos]):
                raw_hits.append((pos, alias))
        for idx in range(0, min(5, max(0, len(norm) - 2) + 1)):
            ch = norm[idx]
            if not (_is_wake_head_char(ch) or _is_ai4_char(ch)):
                continue
            hit = _fuzzy_wake_at(norm, idx)
            if hit and prefix_ok(norm[:idx]):
                raw_hits.append((idx, hit))

    if not raw_hits:
        return None
    # 同一唤醒词跨度内（相同结束位置）保留最长的（如「小爱同学」优于同位置的「爱同学」）；
    # 不同位置的多次唤醒按结束位置靠后优先（最新喊出的那次优先）
    by_end: dict[int, tuple[int, str]] = {}
    for pos, hit in raw_hits:
        end = pos + len(hit)
        prev = by_end.get(end)
        if prev is None or len(hit) > len(prev[1]):
            by_end[end] = (pos, hit)
    best_end = max(by_end.keys())
    best_pos, best_hit = by_end[best_end]
    return best_hit, norm[best_end:]


def _fuzzy_action_by_pinyin(core: str) -> Optional[str]:
    """唤醒词之后的指令做无声调拼音匹配，容忍 ASR 少最后一字/同音错字。"""
    cs = _pinyin_sequence(core)
    if not cs or len(cs) < 2:
        return None
    best: Optional[tuple[int, str]] = None
    for action, phrases in _ASSISTANT_EXACT_ACTIONS:
        for phrase in phrases:
            ps = _pinyin_sequence(phrase)
            if not ps or len(ps) < 2:
                continue
            score = 0
            if cs == ps:
                score = 100 + len(ps)
            elif len(cs) < len(ps) and len(ps) - len(cs) <= 1 and len(cs) >= 3 and cs == ps[:len(cs)]:
                # 末尾截断：提示意(ti shi yi) → 提示一下(ti shi yi xia)；重新开 → 重新开始
                score = 80 + len(cs)
            if not score and len(cs) == len(ps) == 2 and cs[1] == ps[1]:
                sim = SequenceMatcher(None, "".join(cs), "".join(ps)).ratio()
                if sim >= 0.62:
                    score = int(sim * 60)
            if score and (best is None or score > best[0]):
                best = (score, action)
    return best[1] if best else None


def _parse_assistant_action(rest: str) -> Optional[dict]:
    if not rest:
        return None
    # 口语尾缀可能叠加（例如「……开始吧，谢谢」），反复剥到稳定为止
    core = rest
    for _ in range(2):
        stripped = re.sub(r"(?:吧|呀|啊|哦|嘛|呢|啦|哈|好不好|行吗|可以吗|好吗|谢谢你|谢谢)$", "", core) or core
        if stripped == core:
            break
        core = stripped
    for action, phrases in _ASSISTANT_EXACT_ACTIONS:
        for phrase in phrases:
            np_ = normalize_text(phrase)
            if core == np_ or rest == np_:
                return {"action": action}
    # “从 XXX 开始 / 从 XXX 讲起 / 从 XXX 那里开始 / 跳到 XXX / 回到 XXX”
    patterns = (
        r"^(?:从|由)(.+?)(?:开始背诵|开始被送|开始背送|开始讲起|开始背起|开始讲|开始说|开始背|开始|讲起|说起|背起|背诵|被送)$",
        r"^(?:从)(.+?)(?:那里|那儿|这里|这儿)(?:开始背诵|开始被送|开始背|开始讲|开始|讲起|说起|背起)?$",
        r"^(?:跳转到|跳到|转到|回到|定位到|翻到|去)(.+?)(?:那里|那儿|这里|这儿)?$",
        # 流式 ASR 有时会吞掉末尾“开始”：小爱同学，从第五段 → 直接按序号定位
        r"^(?:从|由)(第[0-9零一二两三四五六七八九十百]+个?(?:句|段|部分|节|条|页|章))$",
    )
    for pat in patterns:
        m = re.match(pat, core)
        if not m:
            continue
        query = (m.group(1) or "").strip()
        query = re.sub(r"(?:那里|那儿|这里|这儿|那一句|这一句|那句|这句|那一段|这一段)$", "", query) or query
        if not query or query in ("头", "开头", "开始"):
            return {"action": "restart_all"}
        return {"action": "seek", "query": query}
    fuzzy_action = _fuzzy_action_by_pinyin(core)
    if fuzzy_action:
        return {"action": fuzzy_action}
    return None


def _parse_armed_command(text: str) -> Optional[dict]:
    """已先喊过唤醒词后，紧跟着说出的纯指令（无需再次喊“小爱同学”）。"""
    cur = normalize_text(text)
    if not cur:
        return None
    candidates = [cur]
    for _ in range(3):
        filler = next((f for f in _WAKE_LEAD_FILLERS if cur.startswith(f) and len(cur) > len(f)), None)
        if not filler:
            break
        cur = cur[len(filler):]
        candidates.append(cur)
    for cand in candidates:
        parsed = _parse_assistant_action(cand)
        if parsed:
            parsed.update({"wake": "小爱同学", "wake_used": True, "armed": True, "raw": text, "norm": normalize_text(text)})
            return parsed
    return None


def detect_wake_command(text: str, allow_bare: bool = False, anywhere: bool = False) -> Optional[dict]:
    """识别带唤醒词“小爱同学”的语音指令；没有唤醒词或没有匹配到动作时返回 None。
    anywhere=True 支持从带上一句残留的流式文本中定位唤醒词。"""
    stripped = _strip_wake_prefix(text, anywhere=anywhere)
    if not stripped:
        return None
    wake, rest = stripped
    rest = (rest or "").strip()
    if not rest:
        if not allow_bare:
            return None
        # 只喊唤醒词：先回应并在短时间内等待后续指令（“从第五段开始”）
        return {"action": "wake", "wake": wake, "wake_used": True, "raw": text, "norm": normalize_text(text)}
    candidates = [rest]
    cur = rest
    for _ in range(3):
        filler = next((f for f in _WAKE_LEAD_FILLERS if cur.startswith(f) and len(cur) > len(f)), None)
        if not filler:
            break
        cur = cur[len(filler):]
        candidates.append(cur)
    for cand in candidates:
        parsed = _parse_assistant_action(cand)
        if parsed:
            parsed.update({"wake": wake, "wake_used": True, "raw": text, "norm": normalize_text(text)})
            return parsed
    return None


def resolve_seek_target(script: ScriptModel, query: str) -> Optional[dict]:
    """把“从 XXX 开始”里的 XXX 解析成脚本句子：支持第 N 句/第 N 段与内容关键词模糊匹配。"""
    q = normalize_text(query or "")
    if not q:
        return None
    cues = getattr(script, "cues", []) or []
    if not cues:
        return None
    # 1) 序号：第 2 句 / 第三段 / 第二部分 / 第 4 句
    m = re.match(r"^第?([0-9零一二两三四五六七八九十百]+)(个?(?:句|段|部分|节|条|页|章))$", q)
    if m:
        num = _parse_cn_number(m.group(1))
        unit = m.group(2)
        if not num or num < 1:
            return None
        is_para = any(u in unit for u in ("段", "部分", "页", "节", "章"))
        if is_para:
            paragraphs = sorted({int(c.paragraph) for c in cues})
            if len(paragraphs) > 1:
                if num > len(paragraphs):
                    return None
                target_p = paragraphs[num - 1]
                idx = next((c.index for c in cues if int(c.paragraph) == target_p), None)
                if idx is None:
                    return None
                return {
                    "cue_index": int(idx),
                    "score": 1.0,
                    "method": "ordinal",
                    "query": query,
                    "ack": f"好的，从第{num}段开始",
                }
            if num > len(cues):
                return None
            idx = num - 1
        else:
            if num > len(cues):
                return None
            idx = num - 1
        label = "段" if is_para and len({int(c.paragraph) for c in cues}) > 1 else "句"
        return {
            "cue_index": int(idx),
            "score": 1.0,
            "method": "ordinal",
            "query": query,
            "ack": f"好的，从第{num}{label}开始",
        }
    # 2) 内容关键词：先在句中找原文子串；找不到再做滑窗近似匹配（容忍 ASR 小误差）
    q_len = len(q)
    best_idx: Optional[int] = None
    best_score = 0.0
    for c in cues:
        cn = c.norm or ""
        if not cn:
            continue
        pos = cn.find(q)
        if pos >= 0:
            score = 0.96 + min(0.03, (q_len / max(1, len(cn))) * 0.03) + (0.01 if pos == 0 else 0.0)
        elif q_len >= 3:
            if len(cn) <= q_len + 4:
                ratio = SequenceMatcher(None, q, cn).ratio()
            else:
                ratio = 0.0
                for start in range(0, len(cn) - q_len + 1):
                    r = SequenceMatcher(None, q, cn[start:start + q_len]).ratio()
                    if r > ratio:
                        ratio = r
                    if ratio >= 0.98:
                        break
            score = ratio * 0.90
        else:
            continue
        if score > best_score + 0.01 or (
            abs(score - best_score) <= 0.01 and score > 0 and (best_idx is None or c.index < best_idx)
        ):
            best_score, best_idx = score, c.index
    threshold = 0.90 if q_len <= 2 else 0.56
    if best_idx is None or best_score < threshold:
        return None
    return {
        "cue_index": int(best_idx),
        "score": round(float(best_score), 3),
        "method": "content",
        "query": query,
        "ack": "好的，从这一句开始",
    }


def whisper_repeat_gap(threshold: float, whisper: Optional[dict] = None) -> float:
    gap = max(MIN_WHISPER_REPEAT_GAP, float(threshold) * 2.1)
    if whisper:
        norm_len = len(normalize_text(whisper.get("text") or ""))
        if norm_len > 0:
            # 按中文播报语速估算音频长度，再留 0.8s 给讲者接上
            gap = max(gap, min(12.0, norm_len / _SPEECH_CHARS_PER_SEC + _REPEAT_AUDIO_GUARD))
    return gap

_FILLER_RE = re.compile(r"(嗯+|啊+|呃+|额+|哦+|噢+|唔+|唉+|哎+|那个|这个|就是|然后|那什么|怎么说呢|嗯呐)+")
_FIXED_UNIT_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
    r"|[0-9][0-9,]*(?:\.[0-9]+)?"
    r"|[A-Za-z]+(?:['’\-][A-Za-z0-9]+)*"
)
HINT_MODES = ("resume_stop", "fixed", "next_words", "word_by_word", "adaptive")
LLM_MODES = ("auto", "script", "ollama", "api", "condensed", "brain")
# 直接从原稿截取、不走大模型的提示模式（固定字数 / 只提示接下来 N 词 / 卡顿逐词 / 语速自适应）
SCRIPT_DIRECT_MODES = ("fixed", "next_words", "word_by_word", "adaptive")
MIN_HINT_CHARS = 1
MAX_HINT_CHARS = 60
WORD_BY_WORD_CHUNK = 2     # 逐词模式：每次停顿/重复提醒只推进 2 个单位（中文 2 字 / 英文 2 词）
NOMINAL_RATE_ZH = 4.5      # 中文正常语速（规范化字符/秒）
NOMINAL_RATE_EN = 13.0     # 英文正常语速（规范化字符/秒）


def count_fixed_units(text: str) -> int:
    """固定提示字数计数：中文按字、英文按词（不把标点和空格算进去）。"""
    return len(_FIXED_UNIT_RE.findall(text or ""))


def truncate_fixed_hint(text: str, limit: int) -> str:
    """从原稿开头截取固定提示长度，不截断英文单词，也不留下悬空标点。"""
    raw = (text or "").strip()
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 16
    limit = max(1, limit)
    matches = list(_FIXED_UNIT_RE.finditer(raw))
    if len(matches) <= limit:
        return raw
    end = matches[limit - 1].end()
    return raw[:end].rstrip(" \t\r\n,，、;；:：")


def slice_fixed_units(text: str, offset: int, limit: int) -> str:
    """按单位（中文按字、英文按词）从第 offset 个单位起截取 limit 个单位，用于逐词推进提示。"""
    raw = (text or "").strip()
    matches = list(_FIXED_UNIT_RE.finditer(raw))
    try:
        offset = max(0, int(offset))
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        offset, limit = 0, 2
    if offset >= len(matches):
        return ""
    start = matches[offset].start()
    end = matches[min(len(matches) - 1, offset + limit - 1)].end()
    return raw[start:end].strip(" \t\r\n,，、;；:：")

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


def _coerce_bool(val, default: bool = True) -> bool:
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("false", "0", "no", "off", ""):
            return False
        if s in ("true", "1", "yes", "on"):
            return True
        return default
    if val is None:
        return default
    return bool(val)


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
        self.user_id = ""  # 当前会话绑定的登录用户 id（由 start 消息携带的有效 token 解析，匿名则为空）
        self.script = script
        self.script_language = detect_script_language(getattr(script, "raw_text", "") or getattr(script, "norm", ""))
        # 英文/中英双语稿自动走双语流式模型；纯中文稿继续走轻量中文 Zipformer
        self.asr_lang = "bilingual" if self.script_language in ("en", "mixed") else "zh"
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
        self.training_db: Optional[TrainingStore] = None
        self._policy_learners: dict[str, PolicyLearner] = {}
        self._local_hw_cue_index: int = -1

        self.config: dict[str, Any] = {
            "threshold": float(settings.default_threshold),
            "llm_mode": settings.default_llm_mode if settings.default_llm_mode in LLM_MODES else "auto",
            "voice": settings.default_voice if settings.default_voice in VOICE_PROFILES else DEFAULT_VOICE,
            "speed": 0,
            "whisper_enabled": True,
            "repeat_limit": DEFAULT_REPEATS_PER_CUE,
            "hint_mode": settings.default_hint_mode if settings.default_hint_mode in HINT_MODES else "resume_stop",
            "hint_chars": max(MIN_HINT_CHARS, min(MAX_HINT_CHARS, int(settings.default_hint_chars))),
            "scene_mode": settings.default_scene_mode if settings.default_scene_mode in SCENE_MODES else "speech",
            "recite_reminder_mode": "passive",
            "recite_strategy": "coach",
            "recite_eval_mode": "key_points",
            "recite_llm_score": True,
            "brain_persona": "warm",
            "brain_paraphrase_ok": True,
            "brain_rescue_ok": True,
            "speaker_enabled": bool(settings.speaker_enabled),
            "speaker_threshold": float(settings.speaker_threshold),
            "self_test": False,
            "self_test_stall_threshold": 1.6,
            "self_test_auto_policy": True,
            "self_test_teacher_close": True,
            "self_test_ladder": True,
            "barge_in_enabled": True,
            "align_strict_jump": False,
            "local_hotwords": False,
            "asr_second_pass_gated": True,
            "speaker_relative_margin": 0.0,
            "wake_two_stage": True,
            # v1.8.0 新技术开关
            "kws_enabled": bool(getattr(settings, "kws_enabled", True)),
            "kws_custom_keywords": str(getattr(settings, "kws_custom_keywords", "") or ""),
            "stall_fusion_enabled": bool(getattr(settings, "stall_fusion_enabled", True)),
            "overlap_guard_enabled": bool(getattr(settings, "overlap_guard_enabled", True)),
            "sensevoice_enabled": bool(getattr(settings, "sensevoice_enabled", True)),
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
        if self.speaker_gate is not None:
            # 英文/双语稿使用中文训练的声纹模型，阈值按稿本语言自适应放宽
            self.speaker_gate.set_language(self.script_language)
        if config:
            self._merge_config(config)
        self.aligner.set_recite_strict(self._scene_mode() == "recite")
        self._reset_self_test_tracking()
        self._apply_tech_toggles()
        self._last_lookahead_key: Optional[tuple] = None
        self._condensed_task: Optional[asyncio.Task] = None
        self._brain_task: Optional[asyncio.Task] = None
        self._decoder_hotwords_cache: Optional[str] = None
        self._last_wake_probe: str = ""
        self._primary_conf_cache: tuple[str, bool] = ("", False)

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
            # 性能可观测：对齐/光标更新耗时、提示出声耗时、双引擎备路解码次数、音素/擦边统计
            "align_ms": [],
            "e2e_ms": [],
            "play_ms": [],
            "alt_decodes": 0,
            "phonetic_matches": 0,
            "speaker_borderline": 0,
            "barge_in_count": 0,
            "qa_captured": 0,
            "asr_second_pass_skipped": 0,
            "cpu_percent": None,
            "kws_hits": 0,
            "kws_dedup_skipped": 0,
            "overlap_guard_events": 0,
            "fusion_stall_hits": 0,
        }
        # v1.8.0：KWS 快通道 / 声学融合 / 重叠语音 / SenseVoice 运行时状态
        self._kws = None
        self._kws_built = False
        self._kws_init_task: Optional[asyncio.Task] = None
        self._kws_action_times: dict[str, float] = {}
        self._end_phrase_last_emit_at: float = -10.0
        self._fusion_analyzer = None
        self._last_fusion_info: Optional[dict[str, Any]] = None
        self._fusion_last_run_at: float = 0.0
        self._tech_audio_buf = np.zeros(0, dtype=np.float32)
        self._overlap_last_info: Optional[dict[str, Any]] = None
        self._overlap_active_prev = False
        self._overlap_last_count_at = -10.0
        self._overlap_last_check_at = 0.0
        self._kws_sig = None
        self._emotion_last_info: Optional[dict[str, Any]] = None
        self._emotion_timeline: list[dict[str, Any]] = []
        self._emotion_last_sample_at = 0.0
        # 性能观测：进程 CPU 采样器（psutil 可用时）
        self._psutil_proc = None
        self._cpu_sample_at = 0.0
        try:
            import psutil
            self._psutil_proc = psutil.Process()
            self._psutil_proc.cpu_percent(interval=None)
        except Exception:
            self._psutil_proc = None
        # 语速估计（规范化字符/秒，指数滑动平均），用于“语速自适应提示长度”
        self._speech_rate_ema: Optional[float] = None
        self._last_rate_at: Optional[float] = None

        # 运行时状态
        self.started = False
        self.paused = False
        # 语音唤醒暂停后的待机监听：麦克风不关，只识别「小爱同学，继续/重新开始…」等唤醒指令
        self.voice_standby = False
        self.holding = False
        self.finished = False
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self.hold_started_at: Optional[float] = None
        self.last_progress_at: float = 0.0
        self.last_substantive_voice_at: float = -1e9
        self.last_vad_activity: float = -1e9
        self._last_asr_change_at: float = 0.0
        self.excursion_start: float = 0.0
        # 语音指令执行后的卡顿保护期：这段时间内不计卡顿、不触发耳语
        self.command_grace_until: float = 0.0
        # 只喊“小爱同学”后的短暂跟随指令窗口
        self.wake_armed_until: float = 0.0

        self.partial = ""
        self.align_committed = ""
        self.heard: list[str] = []

        # 背诵教练与整篇评分追踪（不受 self.heard 30 条截断影响）
        self.recite_scorer: Optional[Any] = None
        self._recite_utterances: list[str] = []
        self._recite_spoken_by_cue: dict[int, list[str]] = {}
        self._recite_cue_stats: dict[int, dict[str, Any]] = {}
        self._recite_touched_cues: set[int] = set()
        self._semantic_cues: dict[int, str] = {}
        self._semantic_cues_task: Optional[asyncio.Task] = None
        self._semantic_cues_for_script: Optional[str] = None
        self._last_filler_at: float = -1e9
        self._coach_hesitating: bool = False
        self._recite_score_fired_start: Optional[float] = None
        self._last_hint_dep_level: int = 0

        self.asr_stream = None
        self.asr_stream_alt = None
        self._ensemble_source = "primary"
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

    # ------------------------------------------------------------------ 脱稿自测与数据闭环
    def _self_test_active(self) -> bool:
        return self._scene_mode() == "speech" and bool(self.config.get("self_test"))

    def _reset_self_test_tracking(self) -> None:
        self._st_outlines: list[dict] = [
            build_cue_outline(c.text or "", lang=self.script_language) for c in (self.script.cues or [])
        ]
        self._st_covered: dict[int, set[int]] = {}
        self._st_cue_stats: dict[int, dict[str, int]] = {}
        self._st_spoken_buffer: str = ""
        self._st_stall_detector = SemanticStallDetector()
        self._st_open_stall_id: Optional[int] = None
        self._st_open_stall_mono: float = 0.0
        self._st_last_whisper_stall_id: Optional[int] = None
        self._st_last_hint_strategy: str = ""
        self._st_pending_policy_strategy: Optional[str] = None
        self._st_ladder_level: int = 0
        self._st_progressed_since_hint: bool = False
        self._st_barge_in_count: int = 0
        self._st_self_recoveries: int = 0
        self._st_hint_resumed: int = 0
        self._st_stall_seconds_total: float = 0.0
        self._st_resume_samples_ms: list[int] = []
        self._st_ladder_sum: int = 0
        self._st_ladder_n: int = 0
        self._st_other_audio: list[np.ndarray] = []
        self._st_other_audio_len: int = 0
        self._st_other_speaking: bool = False
        self._st_other_last_voiced_at: float = -1e9
        self._st_teacher_close_grace_until: float = 0.0
        self._st_qa_count: int = 0
        self._tts_playing_until: float = 0.0
        self._training_started_for: Optional[float] = None
        self._training_finalized_for: Optional[float] = None
        self._training_scene: str = self._scene_mode()
        self._custom_terms_loaded_at: float = 0.0

    def _policy_learner(self, context_key: str = "self_test") -> PolicyLearner:
        key = str(context_key or "self_test")
        if key not in self._policy_learners:
            self._policy_learners[key] = PolicyLearner(self.training_db, context_key=key)
        self._policy_learners[key].store = self.training_db
        return self._policy_learners[key]

    def _apply_tech_toggles(self) -> None:
        st_on = self._self_test_active()
        try:
            self.aligner.confirm_all_jumps = bool(self.config.get("align_strict_jump")) or st_on
        except Exception:
            pass
        if self.speaker_gate is not None:
            m = float(self.config.get("speaker_relative_margin") or 0.0)
            if st_on and m <= 0.0 and not bool(self.config.get("speaker_margin_custom")):
                m = 0.06
            self.speaker_gate.set_relative_margin(m)
            self.speaker_gate.set_progress_gated_update(st_on or m > 0)
        self._decoder_hotwords_cache = None

    def _ensure_custom_terms_loaded(self, now: float) -> None:
        if self.hotwords is None or self.training_db is None:
            return
        if now - self._custom_terms_loaded_at < 60.0 and self._custom_terms_loaded_at > 0:
            return
        self._custom_terms_loaded_at = now
        try:
            pairs = list(self.training_db.term_corrections(min_count=1))[:80]
            try:
                extra = read_accepted_defense_corrections()[:60]
                pairs.extend(extra)
            except Exception:
                pass
            self.hotwords.set_custom_corrections(pairs)
        except Exception:
            pass

    def _self_test_remaining_text(self, cue_index: int, pos: int) -> str:
        try:
            rem = self.script.remaining_text(int(cue_index), int(pos))
            if rem:
                return rem
        except Exception:
            pass
        c = self.script.cues[int(cue_index)]
        off = max(0, min(len(c.norm), int(pos) - int(c.char_start)))
        return c.norm[off:]

    def _self_test_hint_plan(self, trigger_cue: int, anchor_pos: int, is_repeat: bool) -> dict[str, Any]:
        ci = max(0, min(len(self.script.cues) - 1, int(trigger_cue)))
        cue = self.script.cues[ci]
        meta = self._st_outlines[ci] if ci < len(self._st_outlines) else build_cue_outline(cue.text)
        covered_set = self._st_covered.get(ci, set())
        covered = [i in covered_set for i in range(len(meta["slots"]))]
        lv = next_ladder_level(self._st_ladder_level, self._st_progressed_since_hint)
        self._st_progressed_since_hint = False

        # 策略自学习候选：防依赖轻提示 vs 桥接 vs 已就绪的 condense/brain vs 原句兜底
        candidates = ["ladder_keywords", "ladder_bridge"]
        brain_usable = bool(self._brain_enabled() and not is_repeat)
        cond_text = ""
        if not is_repeat and self._condensed_enabled():
            try:
                cond_text = self._condensed_hint_text(trigger_cue, pos=anchor_pos) or ""
            except Exception:
                cond_text = ""
        if brain_usable:
            candidates.append("brain")
        if cond_text:
            candidates.append("condensed")
        candidates.append("script_direct")

        auto_policy = bool(self.config.get("self_test_auto_policy", True))
        explore_roll = (hash((self.id, self._st_ladder_sum, ci)) % 1000) / 1000.0
        strategy = self._policy_learner("self_test").choose(candidates, explore_roll=explore_roll) if auto_policy else (
            "ladder_bridge" if lv >= 3 else "ladder_keywords"
        )

        label = ""
        kind = ""
        text = ""
        ladder_level = lv
        if strategy == "ladder_bridge":
            lv_target = max(3, min(4, max(3, lv)))
            plan = choose_ladder_step(lv_target, cue.text, self._self_test_remaining_text(ci, anchor_pos),
                                      meta["outline"], meta["slots"], covered)
            text, ladder_level, label, kind = plan["text"], plan["ladder_level"], plan["label"], plan["kind"]
        elif strategy == "ladder_keywords":
            lv_target = max(1, min(2, lv))
            plan = choose_ladder_step(lv_target, cue.text, self._self_test_remaining_text(ci, anchor_pos),
                                      meta["outline"], meta["slots"], covered)
            text, ladder_level, label, kind = plan["text"], plan["ladder_level"], plan["label"], plan["kind"]
        elif strategy == "condensed" and cond_text:
            text = cond_text
            label = "精炼关键词"
            kind = "condensed"
            ladder_level = 2
        elif strategy == "brain" and brain_usable:
            # 返回特殊标记，由 _generate_whisper 的 brain 分支执行（这里提前给非空占位不行，直接生成 brain choice）
            return {"brain": True, "strategy": "brain", "ladder_level": 0, "label": "搭档提示"}
        else:
            strategy = "script_direct"
            lv_target = 5
            plan = choose_ladder_step(lv_target, cue.text, self._self_test_remaining_text(ci, anchor_pos),
                                      meta["outline"], meta["slots"], covered)
            text, ladder_level, label, kind = plan["text"], plan["ladder_level"], plan["label"], plan["kind"]

        if not text:
            text = cue.text
            ladder_level = 5
            label = label or "原句兜底"
            kind = kind or "full"
            strategy = "script_direct"

        self._st_ladder_level = int(ladder_level)
        self._st_last_hint_strategy = strategy
        st_c = self._st_cue_stats.setdefault(ci, {"stalls": 0, "whispers": 0, "ladder_level": 0})
        st_c["ladder_level"] = max(int(st_c.get("ladder_level", 0)), int(ladder_level))
        self._st_ladder_sum += int(ladder_level)
        self._st_ladder_n += 1
        return {"text": text, "strategy": strategy, "label": label or "提示阶梯", "kind": kind,
                "ladder_level": int(ladder_level), "brain": False}

    def _self_test_observe_utterance(self, text: str, now: float, pos_after: Optional[int] = None) -> None:
        if not self._self_test_active() or not text:
            return
        text = text.strip()
        if not text:
            return
        self._st_stall_detector.observe(text, now)
        self._st_spoken_buffer = (self._st_spoken_buffer + text)[-900:]
        pos = self.aligner.pos if pos_after is None else int(pos_after)
        ci = self.script.cue_index_at(pos) if self.script.cues else 0
        for check_ci in (ci - 1, ci):
            if check_ci < 0 or check_ci >= len(self._st_outlines):
                continue
            slot_norms = self._st_outlines[check_ci]["slot_norms"]
            flags = match_slots(slot_norms, self._st_spoken_buffer[-600:])
            hit_set = self._st_covered.setdefault(check_ci, set())
            for idx, ok in enumerate(flags):
                if ok:
                    hit_set.add(idx)

    def _general_training_on_progress(self, res: AlignResult, now: float, had_whisper: bool) -> None:
        """非自测（普通演讲 / 背诵 / 答辩）的纯统计回调：只做槽位覆盖与接回记录，绝不干预提词时机。"""
        try:
            text = res.matched_text or self.partial or ""
            if text:
                self._st_spoken_buffer = (self._st_spoken_buffer + text)[-900:]
            pos = int(res.pos if res.pos is not None else self.aligner.pos)
            ci = self.script.cue_index_at(pos) if self.script.cues else 0
            for check_ci in (ci - 1, ci):
                if check_ci < 0 or check_ci >= len(self._st_outlines):
                    continue
                slot_norms = self._st_outlines[check_ci]["slot_norms"]
                flags = match_slots(slot_norms, self._st_spoken_buffer[-600:])
                hit_set = self._st_covered.setdefault(check_ci, set())
                for idx, ok in enumerate(flags):
                    if ok:
                        hit_set.add(idx)
        except Exception:
            pass
        if self._st_open_stall_id is None:
            return
        whisper_pos = int(self.last_whisper.get("anchor_pos") or 0) if isinstance(self.last_whisper, dict) else 0
        advanced = int(res.pos or 0) > whisper_pos
        delay_ok = self.last_whisper_time is None or (now - self.last_whisper_time) >= 0.3
        if not (advanced and delay_ok):
            return
        stall_ms = int(max(0.0, now - self._st_open_stall_mono) * 1000)
        if self._st_open_stall_had_whisper:
            self._st_hint_resumed += 1
            self._st_resume_samples_ms.append(stall_ms)
            self._st_resume_samples_ms = self._st_resume_samples_ms[-60:]
            if self.training_db is not None:
                try:
                    self.training_db.close_stall(self._st_open_stall_id, True, None, stall_ms)
                except Exception:
                    pass
        else:
            self._st_self_recoveries += 1
            if self.training_db is not None:
                try:
                    self.training_db.close_stall(self._st_open_stall_id, True, None, stall_ms, self_recovered=True)
                except Exception:
                    pass
        self._st_stall_seconds_total += stall_ms / 1000.0
        self._st_open_stall_id = None
        self._st_open_stall_mono = 0.0

    def _st_eval_semantic(self, now: float, no_prog_s: float) -> dict[str, Any]:
        th = float(self.config.get("self_test_stall_threshold") or 1.6)
        out = self._st_stall_detector.evaluate(now, no_prog_s, min_stall_s=max(0.75, th * 0.55))
        # v1.8.0 声学-文本多模态融合第四补充信号：
        # S_stall 超阈值 且 游标无进展超阈值 时才纳入，防止把正常说话中的短语气词误判为卡壳
        if self.config.get("stall_fusion_enabled", True):
            fus = self._last_fusion_info
            if fus and fus.get("model_kind") != "disabled" and no_prog_s >= max(0.95, th * 0.6):
                out["fusion_s_stall"] = fus.get("s_stall")
                out["fusion_p_hesitate"] = fus.get("p_hesitate")
                out["fusion_rho_filler"] = fus.get("rho_filler")
                out["fusion_model"] = fus.get("model_kind")
                if fus.get("fused_hit"):
                    reasons = list(out.get("reasons") or [])
                    if "acoustic_fusion" not in reasons:
                        reasons.append("acoustic_fusion")
                        prev_first = len(out["reasons"])
                        out["reasons"] = reasons
                        out["semantic_stall"] = True
                        if prev_first == 0:
                            self.stats["fusion_stall_hits"] = int(self.stats.get("fusion_stall_hits", 0)) + 1
        return out

    def _emotion_summary_for_review(self) -> dict[str, Any]:
        timeline = list(self._emotion_timeline)
        counts: dict[str, int] = {}
        for item in timeline:
            lbl = item.get("emotion_label_zh") or "未知"
            counts[lbl] = counts.get(lbl, 0) + 1
        from .emotion import soft_pace_factor

        code = (self._emotion_last_info or {}).get("emotion", "") if self._emotion_last_info else ""
        return {
            "enabled": bool(self.config.get("sensevoice_enabled", True)),
            "available": bool((self._emotion_last_info or {}).get("available", False)),
            "latest": self._emotion_last_info,
            "timeline": timeline[-12:],
            "label_counts": counts,
            "soft_pace_factor": soft_pace_factor(code or ""),
            "note": "情绪/事件标签来自 SenseVoice 声学模型，为粗粒度参考与语速软权重，不作硬触发依据",
        }

    def _self_test_snapshot_or_none(self) -> Optional[dict[str, Any]]:
        if not self._self_test_active() or not self.script.cues:
            return None
        ci = self.script.cue_index_at(self.aligner.pos)
        snap = build_self_test_snapshot(
            self.script.cues, str(self.script.id or ""), self.aligner.pos, ci,
            {k: sorted(v) for k, v in self._st_covered.items()},
            self._st_cue_stats,
        )
        snap["emotion"] = self._emotion_summary_for_review()
        snap["stall_fusion"] = {
            "enabled": bool(self.config.get("stall_fusion_enabled", True)),
            "hits": int(self.stats.get("fusion_stall_hits", 0)),
            "s_stall": (self._last_fusion_info or {}).get("s_stall", 0.0),
            "p_hesitate": (self._last_fusion_info or {}).get("p_hesitate", 0.0),
            "rho_filler": (self._last_fusion_info or {}).get("rho_filler", 0.0),
            "model_kind": (self._last_fusion_info or {}).get("model_kind", "heuristic"),
            "threshold": float(settings.stall_fusion_threshold),
        }
        return snap

    def _public_cues(self) -> list[dict[str, Any]]:
        if self._self_test_active():
            # 后端级真遮稿：开启自测时不再把完整原句下发给客户端
            return [{"index": c.index, "paragraph": c.paragraph, "text": "",
                     "char_start": c.char_start, "char_end": c.char_end} for c in self.script.cues]
        return [{"index": c.index, "paragraph": c.paragraph, "text": c.text,
                 "char_start": c.char_start, "char_end": c.char_end} for c in self.script.cues]

    def _st_ensure_open_stall(self, now: float, info: Optional[dict[str, Any]] = None) -> None:
        if self.training_db is None:
            return
        if self._st_open_stall_id is not None:
            return
        info = info or self._st_eval_semantic(now, max(0.0, now - self.last_progress_at))
        reasons = info.get("reasons") or []
        has_fus = "acoustic_fusion" in reasons
        if "filler" in reasons and "loop" in reasons:
            reason = "filler+loop"
        elif "filler" in reasons:
            reason = "filler+acoustic" if has_fus else "filler"
        elif "loop" in reasons:
            reason = "loop+acoustic" if has_fus else "loop"
        elif has_fus:
            reason = "acoustic_fusion"
        elif reasons:
            reason = str(reasons[0])
        else:
            reason = "silence"
        try:
            ci = self.script.cue_index_at(self.aligner.pos)
            started_off = max(0.0, now - float(self.started_at or now))
            st_id = self.training_db.record_stall(
                self.id, ci, self.aligner.pos, started_off, reason,
                float(info.get("filler_ratio") or 0.0), float(info.get("repetition_ratio") or 0.0),
                float(info.get("no_progress_s") or 0.0),
            )
            self._st_open_stall_id = st_id
            self._st_open_stall_mono = now
            self._st_last_whisper_stall_id = st_id
            st_c = self._st_cue_stats.setdefault(ci, {"stalls": 0, "whispers": 0, "ladder_level": 0})
            st_c["stalls"] = int(st_c.get("stalls", 0)) + 1
        except Exception:
            pass

    def _training_on_start(self) -> None:
        if self.training_db is None:
            return
        try:
            if self._training_started_for is not None and self._training_finalized_for != self._training_started_for:
                self._training_finalize(force_all=True)
            scene = self._scene_mode()
            if scene not in ("speech", "recite", "defense"):
                scene = "speech"
            self._training_scene = scene
            slot_total = sum(len(o["slots"]) for o in self._st_outlines)
            wall_now = time.time()
            self._training_wall_start = wall_now
            self.training_db.start_session(
                self.id, str(self.script.id or ""), str(getattr(self.script, "title", "") or ""),
                ("self_test" if self._self_test_active() else scene),
                str(self.config.get("llm_mode") or "script"),
                wall_now,
                len(self.script.cues), slot_total, user_id=str(getattr(self, "user_id", "") or ""),
            )
            self._training_started_for = self.started_at
            self._training_finalized_for = None
            self._ensure_custom_terms_loaded(self._now())
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("training start_session failed: %s", exc)

    def _training_on_whisper(self, whisper: dict, st_plan: Optional[dict]) -> None:
        now = self._now()
        text_len = len(normalize_text(whisper.get("text") or ""))
        est_dur = max(1.6, min(9.5, text_len / 4.5 + 0.7))
        self._tts_playing_until = max(self._tts_playing_until, now + est_dur)
        if self.speaker_gate is not None:
            try:
                self.speaker_gate.note_playback()
            except Exception:
                pass

        if self.training_db is None:
            return
        try:
            strategy = (st_plan or {}).get("strategy") or str(whisper.get("provider") or "")
            # 若上一条自学习提示超过 10 秒仍未接回（本次又触发新提示），记一次未接回
            prev_strat = self._st_pending_policy_strategy
            if prev_strat and self.last_whisper_time is not None and (now - self.last_whisper_time) > 10.0 and prev_strat != strategy:
                self._policy_learner("self_test").record(prev_strat, False)
                self._st_pending_policy_strategy = None
            stall_id = self._st_open_stall_id
            if stall_id is None:
                if self._self_test_active():
                    self._st_ensure_open_stall(now)
                else:
                    # 普通演讲 / 背诵 / 答辩：耳语触发时也建立卡壳明细用于追踪接回，纯记录不影响提词时机
                    no_prog = max(0.0, now - float(getattr(self, "last_progress_at", now) or now))
                    info = {
                        "reasons": ["manual"] if whisper.get("manual_hint") else ["silence"],
                        "filler_ratio": 0.0, "repetition_ratio": 0.0, "no_progress_s": no_prog,
                    }
                    self._st_ensure_open_stall(now, info=info)
                stall_id = self._st_open_stall_id
            if stall_id is not None:
                self._st_open_stall_had_whisper = True
            ci = int(whisper.get("trigger_cue_index") or 0)
            ladder_lv = int((st_plan or {}).get("ladder_level") or whisper.get("ladder_level") or 0)
            bound = self.training_db.attach_whisper(
                stall_id, str(whisper.get("id") or ""), ci, whisper.get("text") or "",
                str(whisper.get("provider") or ""), strategy,
                str((st_plan or {}).get("kind") or ""), ladder_lv, session_id=self.id,
            )
            self._st_last_whisper_stall_id = bound
            st_c = self._st_cue_stats.setdefault(ci, {"stalls": 0, "whispers": 0, "ladder_level": 0})
            st_c["whispers"] = int(st_c.get("whispers", 0)) + 1
            if strategy in ("ladder_keywords", "ladder_bridge", "condensed", "brain", "script_direct"):
                self._st_pending_policy_strategy = strategy
        except Exception:
            pass

    def _self_test_on_progress(self, res: AlignResult, now: float, had_whisper: bool) -> None:
        if self.speaker_gate is not None:
            try:
                self.speaker_gate.note_progress()
            except Exception:
                pass
        if not self._self_test_active():
            self._general_training_on_progress(res, now, had_whisper)
            return
        # 更新槽位覆盖（把最新 partial/final 文本与当前位置前后句比对）
        try:
            self._self_test_observe_utterance(res.matched_text or self.partial or "", now)
        except Exception:
            pass
        stall_ms = int(max(0.0, now - self._st_open_stall_mono) * 1000) if self._st_open_stall_mono else 0
        if self._st_open_stall_id is not None:
            if had_whisper and self.last_whisper_time is not None:
                rms = int(max(0, (now - self.last_whisper_time) * 1000))
                self._st_hint_resumed += 1
                self._st_resume_samples_ms.append(rms)
                self._st_resume_samples_ms = self._st_resume_samples_ms[-60:]
                if self.training_db is not None:
                    try:
                        self.training_db.close_stall(self._st_open_stall_id, True, rms, stall_ms)
                    except Exception:
                        pass
                strat = self._st_pending_policy_strategy or self._st_last_hint_strategy
                if strat:
                    self._policy_learner("self_test").record(strat, True)
                self._st_pending_policy_strategy = None
            else:
                self._st_self_recoveries += 1
                if self.training_db is not None:
                    try:
                        self.training_db.close_stall(self._st_open_stall_id, True, None, stall_ms, self_recovered=True)
                    except Exception:
                        pass
            self._st_stall_seconds_total += stall_ms / 1000.0
        else:
            if had_whisper and self.last_whisper_time is not None:
                rms = int(max(0, (now - self.last_whisper_time) * 1000))
                self._st_hint_resumed += 1
                self._st_resume_samples_ms.append(rms)
                strat = self._st_pending_policy_strategy or self._st_last_hint_strategy
                if strat:
                    self._policy_learner("self_test").record(strat, True)
                self._st_pending_policy_strategy = None
        self._st_open_stall_id = None
        self._st_open_stall_mono = 0.0
        self._st_progressed_since_hint = True

        self._maybe_refresh_local_hotwords()

    def _maybe_refresh_local_hotwords(self) -> None:
        if not (self.config.get("local_hotwords") or self._self_test_active()):
            return
        if self.partial or self.asr_stream is None or not self.script.cues:
            return
        try:
            ci = self.script.cue_index_at(self.aligner.pos)
        except Exception:
            return
        if self._local_hw_cue_index < 0:
            self._local_hw_cue_index = ci
            return
        if abs(ci - self._local_hw_cue_index) >= 2:
            self._decoder_hotwords_cache = None
            try:
                self.asr_stream = self._new_engine_stream()
                self._local_hw_cue_index = ci
            except Exception:
                pass

    def _training_finalize(self, force_all: bool = False) -> None:
        if self.training_db is None:
            return
        start_at = self.started_at
        if not start_at and self._training_started_for:
            start_at = self._training_started_for
        if not start_at:
            return
        scene = self._training_scene if getattr(self, "_training_scene", "") in ("speech", "recite", "defense") else self._scene_mode()
        st_active = self._self_test_active() and scene == "speech"
        if not force_all and self._training_finalized_for == start_at:
            return
        end_mono = float(self.ended_at or self._now())
        dur = max(0.0, end_mono - float(start_at))
        whisper_cnt = int(self.stats.get("whisper_count", 0))
        # 误触开始不足 1 秒且没有任何耳语/停顿互动的空场不写入复盘，避免污染均分
        if dur < 1.0 and whisper_cnt == 0 and not self._st_open_stall_id:
            self._training_finalized_for = start_at
            return
        dur = max(0.5, dur)
        # 闭合仍挂着的 open stall 与未结算策略
        if self._st_open_stall_id is not None:
            try:
                dur_ms = int(max(0.0, self._now() - self._st_open_stall_mono) * 1000)
                self.training_db.close_stall(self._st_open_stall_id, False, None, dur_ms)
                self._st_stall_seconds_total += dur_ms / 1000.0
            except Exception:
                pass
            self._st_open_stall_id = None
        if self._st_pending_policy_strategy:
            self._policy_learner("self_test").record(self._st_pending_policy_strategy, False)
            self._st_pending_policy_strategy = None

        slot_total = sum(len(o["slots"]) for o in self._st_outlines)
        slot_hit = sum(len(v) for v in self._st_covered.values())
        reached_cue = min(len(self.script.cues) - 1, self.script.cue_index_at(self.aligner.pos)) if self.script.cues else 0
        prog_ratio = float(self.script.overall_progress_at(self.aligner.pos)) if self.script.cues else 0.0
        mean_resume = (sum(self._st_resume_samples_ms) / len(self._st_resume_samples_ms) / 1000.0) if self._st_resume_samples_ms else 0.0
        avg_ladder = (self._st_ladder_sum / self._st_ladder_n) if self._st_ladder_n else 0.0
        cue_denom = max(1.0, float(reached_cue + 1))
        indep_factor = max(0.25, 1.0 - min(0.75, (whisper_cnt / cue_denom) * 0.45))
        cov_metric = max(prog_ratio, (slot_hit / slot_total) if slot_total else 0.0)
        process_score = round(max(5.0, min(100.0, 100.0 * (0.75 * cov_metric + 0.25 * prog_ratio) * indep_factor)), 1)
        if st_active:
            score = compute_self_test_score(
                slot_total, slot_hit, dur, self._st_stall_seconds_total,
                whisper_cnt, self._st_self_recoveries, self._st_hint_resumed, prog_ratio,
            )
            mode_val, score_kind = "self_test", "self_test"
        else:
            score = process_score
            mode_val = scene
            score_kind = "recite_process" if scene == "recite" else "process"
        summary = {
            "barge_in_count": self._st_barge_in_count,
            "qa_count": self._st_qa_count,
            "ladder_level_total": self._st_ladder_sum,
            "stall_seconds_total": round(self._st_stall_seconds_total, 2),
            "mode": mode_val,
            "scene_mode": scene,
            "self_test": bool(st_active),
            "score_kind": score_kind,
        }
        wall_end = time.time()
        wall_start = float(getattr(self, "_training_wall_start", 0.0) or max(1_700_000_000.0, wall_end - dur))
        try:
            self.training_db.finalize_session({
                "id": self.id, "script_id": str(self.script.id or ""),
                "script_title": str(getattr(self.script, "title", "") or ""),
                "mode": mode_val, "llm_mode": str(self.config.get("llm_mode") or "script"),
                "started_at": wall_start,
                "ended_at": wall_end, "duration_s": round(dur, 2),
                "reached_cue": reached_cue, "progress_ratio": round(prog_ratio, 4),
                "whisper_count": whisper_cnt,
                "stall_count": sum(int(v.get("stalls", 0)) for v in self._st_cue_stats.values()),
                "self_recoveries": self._st_self_recoveries, "hint_resumed": self._st_hint_resumed,
                "resume_count": int(self.stats.get("resume_count", 0)),
                "slot_total": slot_total, "slot_hit": slot_hit,
                "barge_in_count": self._st_barge_in_count, "qa_count": self._st_qa_count,
                "stall_seconds_total": round(self._st_stall_seconds_total, 2),
                "mean_resume_s": round(mean_resume, 3), "avg_ladder_level": round(avg_ladder, 2),
                "score": score,
                "summary": summary,
            })
            # 句级熟练度更新（自测更新完整槽位掌握度；演讲/答辩/背诵有效练习均按句级卡壳/耳语更新记忆债与间隔）
            try:
                from .training_store import FOCUS_META as _FOCUS_META
            except Exception:
                _FOCUS_META = {}
            fmeta = _FOCUS_META.get(str(self.script.id or ""))
            uid_val = str(getattr(self, "user_id", "") or "")
            out_sid = str(self.script.id or "")
            idx_map = None
            if fmeta:
                if uid_val and fmeta.get("user_id") and uid_val != str(fmeta.get("user_id")):
                    fmeta = None
                else:
                    out_sid = str(fmeta.get("origin_script_id") or out_sid)
                    idx_map = fmeta.get("idx_map") or {}

            def _remap(d_in: dict) -> dict:
                if idx_map is None:
                    return {int(k): v for k, v in d_in.items() if 0 <= int(k) <= reached_cue}
                out = {}
                for k, v in d_in.items():
                    ki = int(k)
                    if 0 <= ki <= reached_cue and ki in idx_map:
                        out[int(idx_map[ki])] = v
                return out

            if st_active:
                cue_previews = {i: o["outline"] for i, o in enumerate(self._st_outlines)}
                cue_stalls = {i: int(v.get("stalls", 0)) for i, v in self._st_cue_stats.items()}
                cue_hints = {i: int(v.get("whispers", 0)) for i, v in self._st_cue_stats.items()}
                cue_sh = {i: len(v) for i, v in self._st_covered.items()}
                cue_st = {i: len(self._st_outlines[i]["slots"]) for i in range(len(self._st_outlines))}
                touched = {i: 1 for i in range(max(0, reached_cue + 1))}
                self.training_db.update_mastery_for_session(
                    out_sid,
                    _remap({i: cue_previews.get(i, "") for i in touched}),
                    _remap({i: cue_sh.get(i, 0) for i in touched}),
                    _remap({i: cue_st.get(i, 0) for i in touched}),
                    _remap({i: cue_stalls.get(i, 0) for i in touched}),
                    _remap({i: cue_hints.get(i, 0) for i in touched}),
                    {int(k): 0 for k in _remap({i: 0 for i in touched}).keys()},
                    user_id=uid_val,
                )
            elif reached_cue >= 0 and float(dur or 0.0) >= 5.0:
                cue_previews = {i: str(getattr(c, "text", "") or "")[:80] for i, c in enumerate(self.script.cues[: reached_cue + 1])}
                cue_stalls = {i: int(v.get("stalls", 0)) for i, v in self._st_cue_stats.items()}
                cue_hints = {i: int(v.get("whispers", 0)) for i, v in self._st_cue_stats.items()}
                touched = {i: 1 for i in range(reached_cue + 1)}
                self.training_db.update_mastery_for_session(
                    out_sid,
                    _remap(cue_previews),
                    _remap({i: 0 for i in touched}),
                    _remap({i: 0 for i in touched}),
                    _remap({i: cue_stalls.get(i, 0) for i in touched}),
                    _remap({i: cue_hints.get(i, 0) for i in touched}),
                    {int(k): 0 for k in _remap({i: 0 for i in touched}).keys()},
                    user_id=uid_val,
                )
            self._training_finalized_for = start_at
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("training finalize_session failed: %s", exc)

    # ---------------------- 耳语打断 barge-in 与场外老师提问采集 ----------------------
    async def _barge_in_whisper(self, reason: str = "barge_in") -> bool:
        now = self._now()
        wid = (self.last_whisper or {}).get("id")
        active = bool(now < self._tts_playing_until) or bool(self.whispered_in_excursion and self.last_whisper_time and (now - self.last_whisper_time) < 5.0)
        self._tts_playing_until = 0.0
        self.whisper_generation += 1
        self.whisper_pending = False
        if reason == "barge_in" and active:
            self._st_barge_in_count += 1
            self.stats["barge_in_count"] = int(self.stats.get("barge_in_count", 0)) + 1
            if self.last_whisper is not None:
                self.last_whisper["barged_in"] = True
            if self.training_db is not None and wid:
                try:
                    self.training_db.mark_barge_in(str(wid))
                except Exception:
                    pass
        if not active and reason == "teacher_close":
            return False
        ev = None
        if reason == "barge_in":
            ev = self._add_event("barge_in", "本人插话 · 耳语立即停止", "你开口接话时立即停止播报，后续讲述正常录入")
        elif reason == "teacher_close":
            ev = self._add_event("speaker", "场外发言 · 自动闭耳语", "检测到老师或他人说话，耳语自动静音且不采集他人内容")
            self._st_teacher_close_grace_until = max(self._st_teacher_close_grace_until, now + 2.2)
        await self._emit({
            "type": "whisper_cancel",
            "reason": reason,
            "whisper_id": wid,
            "event": ev,
            "stats": self._stats_snapshot(now),
        })
        return True

    async def _maybe_barge_in_whisper(self, text: str, now: float) -> bool:
        if not self.config.get("barge_in_enabled", True):
            return False
        if self.paused or self.finished or not self.started:
            return False
        active = bool(now < self._tts_playing_until) or bool(
            self.whispered_in_excursion and self.last_whisper_time and (now - self.last_whisper_time) < 3.5
        )
        if not active:
            return False
        norm = normalize_text(text or "")
        if len(norm) < 3 or self._is_pure_filler_text(text):
            return False
        w_norm = normalize_text((self.last_whisper or {}).get("text") or "")
        # 防耳语回声自打断：识别内容若只是耳语播报文本自身的一部分（回声），不算本人插话
        if w_norm and norm in w_norm:
            return False
        return await self._barge_in_whisper("barge_in")

    def _self_test_track_other_sync(self, samples: np.ndarray, res: dict, now: float) -> tuple[bool, Optional[tuple[np.ndarray, float]]]:
        """同步收集非讲者音频片段；返回 (是否当前处于非讲者发言, 是否攒够一段待转写音频)。"""
        if not self._self_test_active():
            return False, None
        gate = self.speaker_gate
        if gate is None or not gate.enrolled:
            return False, None
        is_reject_now = res.get("speaker_event") == "rejected" or res.get("action") in ("reject", "drop")
        is_other_window = self._st_other_speaking or is_reject_now or (gate.status == "rejected" and res.get("voiced"))
        ready_chunk: Optional[tuple[np.ndarray, float]] = None
        if is_other_window and (res.get("voiced") or is_reject_now or (self._st_other_speaking and (now - self._st_other_last_voiced_at) < 0.8)):
            self._st_other_speaking = True
            if res.get("voiced") or is_reject_now:
                self._st_other_last_voiced_at = now
            if samples is not None and len(samples) and self._st_other_audio_len < 16000 * 25:
                self._st_other_audio.append(np.asarray(samples, dtype=np.float32).copy())
                self._st_other_audio_len += int(samples.size)
        if self._st_other_speaking and (now - self._st_other_last_voiced_at) > 0.75 and self._st_other_audio:
            audio = np.concatenate(self._st_other_audio) if len(self._st_other_audio) > 1 else self._st_other_audio[0]
            dur = max(0.1, len(audio) / 16000.0)
            self._st_other_audio = []
            self._st_other_audio_len = 0
            self._st_other_speaking = False
            ready_chunk = (audio, dur)
        return is_other_window, ready_chunk

    async def _transcribe_other_qa(self, audio: np.ndarray, dur: float) -> None:
        try:
            if dur < 0.55 or audio is None or len(audio) < 6400:
                return
            text = ""
            info = getattr(self.engine, "info", None)
            if hasattr(self.engine, "refine") and (info is None or getattr(info, "final_ready", True)):
                try:
                    text = await asyncio.to_thread(self.engine.refine, audio, "", lang=self.asr_lang)
                except TypeError:
                    text = await asyncio.to_thread(self.engine.refine, audio, "")
                except Exception:
                    text = ""
            text = (text or "").strip()
            if not is_meaningful_qa_text(text):
                return
            cue_idx = self.script.cue_index_at(self.aligner.pos) if self.script.cues else 0
            kws = []
            if cue_idx < len(self._st_outlines):
                kws = [s for s in self._st_outlines[cue_idx]["slots"] if normalize_text(s) in normalize_text(text)]
            item_id = None
            if self.training_db is not None:
                try:
                    item_id = self.training_db.add_qa_item(
                        self.id, str(self.script.id or ""), cue_idx, text,
                        speaker="other", duration_s=round(dur, 2),
                        source="offline_refine", linked_keywords=kws,
                    )
                except Exception:
                    item_id = None
            self._st_qa_count += 1
            self.stats["qa_captured"] = int(self.stats.get("qa_captured", 0)) + 1
            ev = self._add_event("qa", "已记录场外提问", text[:80], cue_index=cue_idx)
            await self._emit({
                "type": "qa_captured",
                "item": {
                    "id": item_id, "question_text": text, "cue_index": cue_idx,
                    "duration_s": round(dur, 2), "linked_keywords": kws,
                },
                "event": ev,
                "stats": self._stats_snapshot(self._now()),
            })
        except Exception:
            pass

    # ---------------------- 技术开关辅助：二遍门控 / 两阶段唤醒 / 人工纠错反哺 ----------------------
    def _should_skip_second_pass(self, text: str) -> bool:
        if not self.config.get("asr_second_pass_gated", True):
            return False
        if self._is_standby_listening() or self._scene_mode() == "recite":
            return False
        ns = normalize_text(text or "")
        if len(ns) < 8:
            return False
        for token in ("小爱", "小艾", "小赖", "小菜", "爱同学", "提醒", "暂停", "继续背", "重来", "跳过",
                      "下一段", "上一段", "到此结束", "演讲到此", "汇报到此", "开始背"):
            if token in (text or ""):
                return False
        try:
            s_score, s_fuzzy, _ = self.aligner.score_text(text, around=self.aligner.pos, use_pinyin=False)
        except Exception:
            return False
        return bool(s_fuzzy >= 0.84 and s_score >= max(36, int(len(ns) * 5.0)))

    def _wake_prefix_only(self, text: str) -> bool:
        try:
            stripped = _strip_wake_prefix(text, anywhere=True)
        except Exception:
            stripped = None
        if not stripped:
            return False
        _wake, rest = stripped
        rest_norm = normalize_text(rest or "")
        if not rest_norm:
            return True
        rem = re.sub(r"(嗯+|啊+|呃+|那个|就是|然后|哎+|哦+)", "", rest_norm)
        return len(rem) == 0

    # ------------------------------------------------------------------ 配置
    def _merge_config(self, data: dict) -> None:
        cfg = self.config
        if "threshold" in data:
            try:
                target_scene = data.get("scene_mode") if data.get("scene_mode") in SCENE_MODES else cfg.get("scene_mode")
                target_strategy = data.get("recite_strategy") if data.get("recite_strategy") in ("coach", "legacy") else cfg.get("recite_strategy")
                hi = 6.0 if (target_scene == "recite" and target_strategy != "legacy") else 4.0
                cfg["threshold"] = max(1.0, min(hi, round(float(data["threshold"]), 2)))
            except (TypeError, ValueError):
                pass
        if "llm_mode" in data and data["llm_mode"] in LLM_MODES:
            cfg["llm_mode"] = data["llm_mode"]
        if "brain_persona" in data and data["brain_persona"] in BRAIN_PERSONAS:
            cfg["brain_persona"] = data["brain_persona"]
        if "brain_paraphrase_ok" in data:
            cfg["brain_paraphrase_ok"] = _coerce_bool(data["brain_paraphrase_ok"], True)
        if "brain_rescue_ok" in data:
            cfg["brain_rescue_ok"] = _coerce_bool(data["brain_rescue_ok"], True)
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
                cfg["repeat_limit"] = max(1, min(MAX_REPEATS_PER_CUE, int(data["repeat_limit"])))
            except (TypeError, ValueError):
                pass
        if "hint_mode" in data and data["hint_mode"] in HINT_MODES:
            cfg["hint_mode"] = data["hint_mode"]
        if "hint_chars" in data:
            try:
                cfg["hint_chars"] = max(MIN_HINT_CHARS, min(MAX_HINT_CHARS, int(round(float(data["hint_chars"])))))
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
        if "scene_mode" in data and data["scene_mode"] in SCENE_MODES:
            cfg["scene_mode"] = data["scene_mode"]
            if hasattr(self, "aligner") and hasattr(self.aligner, "set_recite_strict"):
                self.aligner.set_recite_strict(cfg["scene_mode"] == "recite")
            if data["scene_mode"] == "recite" and "repeat_limit" not in data and int(cfg.get("repeat_limit") or 0) == 2:
                cfg["repeat_limit"] = 3
            if self.speaker_gate is not None:
                # 所有场景（含背诵）统一要求稿件对齐后再自动锁定声纹（已预录声纹档案不受影响），避免倒计时/杂音污染声纹
                self.speaker_gate.set_require_script_match(bool(settings.speaker_require_script_match))
        if "self_test" in data:
            cfg["self_test"] = _coerce_bool(data["self_test"], False)
        if "self_test_stall_threshold" in data:
            try:
                cfg["self_test_stall_threshold"] = max(1.0, min(4.0, float(data["self_test_stall_threshold"])))
            except (TypeError, ValueError):
                pass
        for _bk in ("self_test_auto_policy", "self_test_teacher_close", "self_test_ladder",
                    "barge_in_enabled", "align_strict_jump", "local_hotwords",
                    "asr_second_pass_gated", "wake_two_stage"):
            if _bk in data:
                cfg[_bk] = _coerce_bool(data[_bk], bool(cfg.get(_bk, True)))
        if "speaker_relative_margin" in data:
            try:
                cfg["speaker_relative_margin"] = max(0.0, min(0.3, float(data["speaker_relative_margin"])))
            except (TypeError, ValueError):
                pass
        if "recite_reminder_mode" in data and data["recite_reminder_mode"] in ("passive", "active"):
            cfg["recite_reminder_mode"] = data["recite_reminder_mode"]
        if any(k in data for k in (
            "self_test", "align_strict_jump", "speaker_relative_margin", "local_hotwords",
        )):
            self._apply_tech_toggles()
        if "recite_strategy" in data and data["recite_strategy"] in ("coach", "legacy"):
            cfg["recite_strategy"] = data["recite_strategy"]
        if "recite_eval_mode" in data and data["recite_eval_mode"] in ("key_points", "strict"):
            cfg["recite_eval_mode"] = data["recite_eval_mode"]
        if "recite_llm_score" in data:
            cfg["recite_llm_score"] = bool(data["recite_llm_score"])
        for _bk in ("kws_enabled", "stall_fusion_enabled", "overlap_guard_enabled", "sensevoice_enabled"):
            if _bk in data:
                cfg[_bk] = _coerce_bool(data[_bk], bool(cfg.get(_bk, True)))
                # 同步到全局 settings，供模块内默认读取保持一致
                try:
                    setattr(settings, _bk, bool(cfg[_bk]))
                except Exception:
                    pass
        if "kws_enabled" in data and not bool(cfg.get("kws_enabled")):
            self._kws_built = False  # 下次关闭旧实例；再次开启时异步重载
        if "kws_custom_keywords" in data:
            raw_kw = data.get("kws_custom_keywords")
            cfg["kws_custom_keywords"] = str(raw_kw or "").replace("，", ",")[:200]
            settings.kws_custom_keywords = cfg["kws_custom_keywords"]

    def _scene_mode(self) -> str:
        mode = str(self.config.get("scene_mode") or "speech")
        return mode if mode in SCENE_MODES else "speech"

    def _recite_reminder_mode(self) -> str:
        """背诵提醒方式：passive=卡顿超阈值自动提醒（默认）；active=仅「小爱同学，提醒」触发。"""
        mode = str(self.config.get("recite_reminder_mode") or "passive").strip().lower()
        return "active" if mode == "active" else "passive"

    def _recite_coach_active(self) -> bool:
        """是否启用背诵记忆教练阶梯（默认开启；legacy 保留旧“3字→8字→整句”）。"""
        return self._scene_mode() == "recite" and str(self.config.get("recite_strategy") or "coach") == "coach"

    # ------------------------------------------------------------------ 背诵记忆教练数据与评分入口
    def _reset_recite_tracking(self) -> None:
        self._recite_utterances = []
        self._recite_spoken_by_cue = {}
        self._recite_cue_stats = {}
        self._recite_touched_cues = set()
        self._last_filler_at = -1e9
        self._coach_hesitating = False
        self._recite_score_fired_start = None

    def _is_pure_filler_text(self, text: str) -> bool:
        norm = normalize_text(text)
        if not norm:
            return True
        stripped = re.sub(r"(嗯+|啊+|呃+|额+|唔+|噢+|哦+|唉+|哎+|那个|就是|这个|然后|那什么|怎么说呢)", "", norm)
        return not stripped

    def _record_recite_utterance(self, text: str, before_cue: int, now: float) -> None:
        """记录真实用户发言：全量转写累积 + 按句归属；纯语气词只记犹豫时间不当作背诵内容。"""
        if self._scene_mode() != "recite" or not text:
            return
        text = text.strip()
        if not text:
            return
        self._recite_utterances.append(text)
        if len(self._recite_utterances) > 600:
            self._recite_utterances = self._recite_utterances[-600:]
        if has_hesitation(text):
            self._last_filler_at = now
        if self._is_pure_filler_text(text):
            return
        if not self.script.cues:
            return
        ci = max(0, min(len(self.script.cues) - 1, int(before_cue)))
        self._recite_spoken_by_cue.setdefault(ci, []).append(text)
        self._recite_touched_cues.add(ci)

    def build_recite_snapshot(self) -> dict[str, Any]:
        """同步深拷贝当前背诵快照，供后台评分任务独立使用（不跨协程读可变 session 字段）。"""
        now = self._now()
        start_t = self.started_at if self.started_at is not None else now
        end_t = self.ended_at if self.ended_at is not None else now
        sep = "。" if self.script_language == "zh" else " "
        return {
            "session_id": self.id,
            "started_at": float(self.started_at or 0.0),
            "script": self.script,
            "script_id": str(getattr(self.script, "id", "") or ""),
            "script_lang": self.script_language,
            "full_transcript": sep.join(self._recite_utterances),
            "spoken_by_cue": {int(k): list(v) for k, v in self._recite_spoken_by_cue.items()},
            "cue_stats": {int(k): dict(v) for k, v in self._recite_cue_stats.items()},
            "touched_cues": set(self._recite_touched_cues),
            "eval_mode": str(self.config.get("recite_eval_mode") or "key_points"),
            "use_llm": bool(self.config.get("recite_llm_score", True)),
            "duration_seconds": max(0.0, end_t - start_t),
            "stats": self._stats_snapshot(now),
        }

    async def _push_recite_score_event(self, payload: dict) -> None:
        await self._emit(payload)

    def _maybe_trigger_recite_score(self, force: bool = False) -> Optional[str]:
        """在手动结束、自动跟到稿末、跳句到稿末三处统一触发；同一次开讲只触发一次。"""
        if self._scene_mode() != "recite" or self.recite_scorer is None:
            return None
        if not self.started_at:
            return None
        if not force and self._recite_score_fired_start == self.started_at:
            return None
        self._recite_score_fired_start = self.started_at
        try:
            return self.recite_scorer.start_score(self, push=self._push_recite_score_event, force=force)
        except Exception:
            return None

    def _ensure_recite_prepare(self) -> None:
        """开讲背诵时后台预生成：语义线索（coach 阶梯用）与得分要点（评分服务缓存）。"""
        if self._scene_mode() != "recite":
            return
        scorer = self.recite_scorer
        if scorer is not None and hasattr(scorer, "prepare_key_points_async"):
            async def _kp() -> None:
                try:
                    await scorer.prepare_key_points_async(self.script)
                except Exception:
                    pass
            try:
                asyncio.create_task(_kp())
            except Exception:
                pass
        if not self._recite_coach_active():
            return
        sid = str(getattr(self.script, "id", "") or "")
        if self._semantic_cues_for_script == sid and self._semantic_cues:
            return
        complete = getattr(self.llm, "complete", None)
        if not callable(complete):
            return
        if self._semantic_cues_task is not None and not self._semantic_cues_task.done():
            return
        self._semantic_cues_for_script = sid
        self._semantic_cues = {}
        texts = [c.text for c in self.script.cues]

        async def _on_batch(batch: dict[int, str]) -> None:
            if not self.closed:
                self._semantic_cues.update(batch)

        async def _run_prep() -> None:
            try:
                await generate_semantic_cues_async(
                    self.llm, texts, lang=self.script_language, batch_size=8,
                    timeout_s=24.0, on_batch=_on_batch,
                )
            except Exception:
                pass

        try:
            self._semantic_cues_task = asyncio.create_task(_run_prep())
        except Exception:
            self._semantic_cues_task = None

    def _detect_wake(self, text: str, allow_bare: bool = False, anywhere: bool = False) -> Optional[dict]:
        """语音唤醒（小爱同学）仅在背诵模式生效，演讲/答辩模式不响应唤醒词。
        anywhere=True 可从流式 ASR 残留的前文里定位唤醒词，避免上一句未端点时唤醒词不在开头。"""
        if self._scene_mode() != "recite":
            return None
        return detect_wake_command(text, allow_bare=allow_bare, anywhere=anywhere)

    async def set_config(self, data: dict) -> None:
        prev_voice = self.config.get("voice")
        prev_speed = self.config.get("speed")
        prev_scene = self._scene_mode()
        prev_reminder = self._recite_reminder_mode()
        prev_llm_mode = self.config.get("llm_mode")
        prev_hint_mode = self.config.get("hint_mode")
        prev_brain_persona = self.config.get("brain_persona")
        prev_brain_para = bool(self.config.get("brain_paraphrase_ok", True))
        prev_brain_rescue = bool(self.config.get("brain_rescue_ok", True))
        self._merge_config(data or {})
        mode_changed = self._scene_mode() != prev_scene
        reminder_changed = self._recite_reminder_mode() != prev_reminder
        condensed_config_changed = (
            self.config.get("llm_mode") != prev_llm_mode
            or self.config.get("hint_mode") != prev_hint_mode
            or mode_changed
        )
        brain_config_changed = (
            self.config.get("llm_mode") != prev_llm_mode
            or mode_changed
            or self.config.get("brain_persona") != prev_brain_persona
            or bool(self.config.get("brain_paraphrase_ok", True)) != prev_brain_para
            or bool(self.config.get("brain_rescue_ok", True)) != prev_brain_rescue
        )
        if self._scene_mode() != "recite" and self.voice_standby:
            self.voice_standby = False
        if mode_changed:
            # 场景切换后清掉上一场景的耳语与背诵档位，避免旧提示串场
            self.whisper_generation += 1
            self.whisper_pending = False
            self.last_whisper = None
            self.last_whisper_time = None
            self.last_whisper_cue = None
            self.cue_whisper_count = 0
            self.whispered_in_excursion = False
            self.partial = ""
            # 场景切换会改变解码热词（背诵模式额外带唤醒词/指令偏置），必须重建流
            self._decoder_hotwords_cache = None
            if hasattr(self, "_reset_audio_pipeline"):
                self._reset_audio_pipeline(keep_pos=True)
            elif hasattr(self, "_reset_utt_buffers"):
                self._reset_utt_buffers(reset_stream=True)
        elif reminder_changed:
            # 主动/被动提醒切换：作废已排队的旧模式耳语，并从当前时刻重新计时，
            # 避免刚切回被动就被旧的卡顿时长立刻触发。
            self._cancel_pending(emit=True)
            self.last_whisper = None
            self.last_whisper_time = None
            self.last_whisper_cue = None
            self.cue_whisper_count = 0
            self.whispered_in_excursion = False
            if self._scene_mode() == "recite":
                now = self._now()
                self.last_progress_at = now
                self.excursion_start = now
        if condensed_config_changed:
            self._last_lookahead_key = None
            if self._condensed_enabled():
                self._ensure_condensed_prepare()
            else:
                self._cancel_condensed_prepare()
            if self.started and not self.finished:
                self._schedule_lookahead()
        if brain_config_changed:
            self._last_lookahead_key = None
            if self._brain_enabled():
                self._ensure_brain_prepare()
            else:
                self._cancel_brain_prepare()
            if self.started and not self.finished:
                self._schedule_lookahead(force=True)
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

    async def remember_speaker(self) -> None:
        """快捷“重新记住我的声音”：不依赖预录档案，立即用接下来的语音重新注册本场声纹。"""
        if self.speaker_gate is None:
            return
        if not self.speaker_gate.available:
            await self.send_state()
            return
        if not self.speaker_gate.enabled:
            self.config["speaker_enabled"] = True
            self.speaker_gate.set_enabled(True)
        self.speaker_gate.remember()
        self._speaker_snapshot = self._take_speaker_snapshot()
        self._add_event("speaker", "正在重新记住你的声音", "继续按稿件朗读约 2 秒，系统会用新声纹替换旧声纹")
        await self.send_state()

    async def record_playback(self, whisper_id: Optional[str] = None, client_ms: Optional[float] = None,
                             duration_ms: Optional[float] = None) -> None:
        """前端上报“提示音频真正开始播放”，用于统计触发提示→出声延迟并维护播报打断窗口。"""
        w = self.last_whisper
        if not w:
            return
        if whisper_id and w.get("id") and whisper_id != w.get("id"):
            return
        try:
            latency = None
            if client_ms is not None:
                latency = int(max(0.0, float(client_ms)))
            elif w.get("emitted_at"):
                latency = int(max(0, time.time() * 1000 - float(w.get("emitted_at"))))
            if latency is None:
                return
            self.stats["play_ms"].append(latency)
            self.stats["play_ms"] = self.stats["play_ms"][-50:]
            w["played_ms"] = latency
            est_ms = float(duration_ms) if isinstance(duration_ms, (int, float)) and duration_ms > 0 else max(1600.0, len(normalize_text(w.get("text") or "")) * 240.0 + 800.0)
            self._tts_playing_until = self._now() + min(15.0, est_ms / 1000.0)
            if self.speaker_gate is not None:
                try:
                    self.speaker_gate.note_playback()
                except Exception:
                    pass
        except Exception:
            pass

    # ------------------------------------------------------------------ 精炼关键词提词
    def _condensed_enabled(self) -> bool:
        """精炼关键词模式只接管演讲提词的“随讲停止”链路；背诵与固定字数等直提模式保持原样。"""
        return (
            self._scene_mode() != "recite"
            and str(self.config.get("llm_mode") or "") == "condensed"
            and str(self.config.get("hint_mode") or "resume_stop") not in SCRIPT_DIRECT_MODES
        )

    def _condensed_hint_text(self, cue_index: int, pos: Optional[int] = None) -> Optional[str]:
        if not self._condensed_enabled():
            return None
        fn = getattr(self.llm, "condensed_hint", None)
        if not callable(fn):
            return None
        try:
            text = fn(self.script, cue_index, pos=pos)
        except Exception:
            return None
        return str(text).strip() if text else None

    def _ensure_condensed_prepare(self) -> None:
        if self.closed or not self._condensed_enabled() or not self.script.cues:
            return
        if not callable(getattr(self.llm, "prepare_condensed_hints", None)):
            return
        task = self._condensed_task
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._condensed_task = loop.create_task(self._prepare_condensed_worker())

    def _cancel_condensed_prepare(self) -> None:
        task = self._condensed_task
        if task is not None and not task.done():
            task.cancel()
        self._condensed_task = None

    def _on_condensed_progress(self, _done: int, _total: int) -> None:
        if self.closed or not self._condensed_enabled():
            return
        self._last_lookahead_key = None
        if self.started and not self.finished and not self.paused:
            self._schedule_lookahead()

    async def _prepare_condensed_worker(self) -> None:
        try:
            await self.llm.prepare_condensed_hints(self.script, progress_cb=self._on_condensed_progress)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self.closed:
                self._add_event("llm_condensed", "关键词提词未就绪", f"暂时回退原句直提：{exc}")
            return
        if self.closed or not self._condensed_enabled():
            return
        self._add_event("llm_condensed", "关键词提词已就绪", "已按段落预生成精炼关键词，卡顿时直接提示，不用现场等模型")
        self._last_lookahead_key = None
        if self.started and not self.finished and not self.paused:
            self._schedule_lookahead()

    # ------------------------------------------------------------------ 提词大脑 · 私人表达搭档
    def _brain_enabled(self) -> bool:
        """提词大脑是否接管核心提词（用户显式选 llm_mode=brain 时演讲/背诵/答辩陈述均生效）。"""
        return str(self.config.get("llm_mode") or "") == "brain"

    def _brain_persona(self) -> str:
        p = str(self.config.get("brain_persona") or "warm")
        return p if p in BRAIN_PERSONAS else "warm"

    def _brain_card_for(self, cue_index: int) -> BrainCard:
        fn = getattr(self.llm, "brain_card", None)
        if callable(fn):
            try:
                card = fn(self.script, cue_index)
                if isinstance(card, BrainCard):
                    return card
            except Exception:
                pass
        cues = self.script.cues
        ci = max(0, min(len(cues) - 1, int(cue_index))) if cues else 0
        text = cues[ci].text if cues else ""
        prev_t = cues[ci - 1].text if ci > 0 else ""
        next_t = cues[ci + 1].text if ci + 1 < len(cues) else ""
        return rule_brain_card(ci, text, prev_t, next_t, lang="en" if self.script_language == "en" else "zh")

    def _brain_status_snapshot(self) -> dict:
        fn = getattr(self.llm, "brain_status", None)
        if callable(fn):
            try:
                st = dict(fn(self.script) or {})
                st.setdefault("total", len(self.script.cues))
                st.setdefault("ready", 0)
                st.setdefault("model", "")
                st.setdefault("finished", False)
                st.setdefault("running", False)
                return st
            except Exception:
                pass
        return {"ready": 0, "total": len(self.script.cues), "model": "", "finished": False, "running": False}

    def _brain_choice_for(self, trigger_cue: int, target_idx: int, anchor_pos: int,
                          stall_seconds: float = 0.0, is_repeat: bool = False,
                          manual: bool = False) -> tuple[BrainChoice, BrainCard]:
        card = self._brain_card_for(target_idx)
        attempt = int(self.cue_whisper_count or 0) if self.whispered_in_excursion else 0
        lang = "en" if self.script_language == "en" else "zh"
        heard_tail = " ".join(str(x) for x in (self.heard[-2:] if self.heard else []))
        choice = select_brain_hint(
            card,
            script=self.script,
            brain_card_fn=self._brain_card_for,
            pos=int(anchor_pos),
            partial=str(self.partial or ""),
            heard_tail=heard_tail,
            attempt=attempt,
            stall_seconds=float(stall_seconds),
            is_repeat=bool(is_repeat),
            manual=bool(manual),
            persona=self._brain_persona(),
            paraphrase_ok=bool(self.config.get("brain_paraphrase_ok", True)),
            rescue_ok=bool(self.config.get("brain_rescue_ok", True)),
            lang=lang,
        )
        return choice, card

    def _ensure_brain_prepare(self) -> None:
        if self.closed or not self._brain_enabled() or not self.script.cues:
            return
        if not callable(getattr(self.llm, "prepare_brain_cards", None)):
            return
        task = self._brain_task
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._brain_task = loop.create_task(self._prepare_brain_worker())

    def _cancel_brain_prepare(self) -> None:
        task = self._brain_task
        if task is not None and not task.done():
            task.cancel()
        self._brain_task = None

    def _on_brain_progress(self, ready: int, total: int) -> None:
        if self.closed:
            return
        self._last_lookahead_key = None
        if self._brain_enabled() and self.started and not self.finished and not self.paused:
            self._schedule_lookahead()
        try:
            loop = asyncio.get_running_loop()
            st = self._brain_status_snapshot()
            loop.create_task(self._emit({"type": "brain_progress", "brain_status": st}))
        except RuntimeError:
            pass

    async def _prepare_brain_worker(self) -> None:
        try:
            await self.llm.prepare_brain_cards(self.script, progress_cb=self._on_brain_progress)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self.closed:
                ev = self._add_event("brain", "搭档备课暂时失败", f"已先用本地规则搭档提示：{exc}")
                await self._emit({"type": "event", "event": ev, "brain_status": self._brain_status_snapshot()})
            return
        if self.closed or not self._brain_enabled():
            return
        st = self._brain_status_snapshot()
        if st.get("ready", 0) > 0:
            self._add_event(
                "brain", "提词大脑已就位",
                f"{st['ready']}/{st['total']} 句已备好画面/口语/救场搭档提示（{st.get('model') or '本地大模型'}），卡顿时直接接话不照念",
            )
        else:
            err = getattr(self.llm, "last_error", "") or "本地大模型暂未连接"
            self._add_event("brain", "搭档提示使用中（规则卡兜底）", f"{err}；提示已做非逐字要点加工，大模型就绪后自动升级")
        self._last_lookahead_key = None
        if self.started and not self.finished and not self.paused:
            self._schedule_lookahead(force=True)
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
        supports_spec_fn = getattr(self.tts, "supports_speculative", lambda v: False)
        cue_prog = self.script.cue_progress_at(pos)
        phase = 1 if cue_prog >= 0.45 else 0
        condensed = self._condensed_enabled()
        brain = self._brain_enabled()
        brain_extra_texts: list[str] = []
        planned: list[str] = []

        def _preview_for(cue_i: int, p: int) -> tuple[str, list[str]]:
            if condensed:
                t = self._condensed_hint_text(cue_i, pos=p)
                return (t or self.script.cues[cue_i].text), []
            if brain:
                card = self._brain_card_for(cue_i)
                persona = self._brain_persona()
                para_ok = bool(self.config.get("brain_paraphrase_ok", True))
                res_ok = bool(self.config.get("brain_rescue_ok", True))
                lang = "en" if self.script_language == "en" else "zh"
                choice = select_brain_hint(
                    card, script=self.script, brain_card_fn=self._brain_card_for,
                    pos=p, partial="", heard_tail="", attempt=0,
                    persona=persona, paraphrase_ok=para_ok, rescue_ok=res_ok, lang=lang,
                )
                first = (choice.text or "").strip() if choice else ""
                cands = lookahead_candidates(card, persona, para_ok, res_ok, lang)
                extras = [t for t in cands[1:] if t != first]
                return (first or self.script.cues[cue_i].text), extras
            return self.script.cues[cue_i].text, []

        if phase == 0:
            cur_text, cur_ex = _preview_for(ci, pos)
            planned.append(cur_text)
            brain_extra_texts.extend(cur_ex)
        for step in range(1, n_ahead + 1):
            nxt = ci + step
            if nxt < len(self.script.cues):
                nxt_text, nxt_ex = _preview_for(nxt, self.script.cue_start(nxt))
                planned.append(nxt_text)
                brain_extra_texts.extend(nxt_ex)
        planned_voices = [self._voice_for_text(t) for t in planned]
        all_spec = all(bool(supports_spec_fn(v)) for v in planned_voices) if planned_voices else True
        # 无独立保底声道的慢引擎（如小语 MeloTTS）只前瞻 1 句，避免主声道长队阻塞；Piper 双声道前瞻 2 句
        extra = n_ahead if all_spec else min(1, n_ahead)
        keep = (1 if phase == 0 else 0) + extra
        items = planned[:keep]
        voices = planned_voices[:keep]
        if brain and items:
            for t in brain_extra_texts[:3]:
                if t not in items:
                    items.append(t)
                    voices.append(self._voice_for_text(t))
        key = (ci, phase, voice, speed, tuple(voices), tuple(items))
        if not force and key == self._last_lookahead_key:
            return
        self._last_lookahead_key = key
        try:
            enqueuer(items, voice, speed, voices=voices)
        except TypeError:
            try:
                enqueuer(items, voice, speed)
            except Exception:
                pass
        except Exception:
            pass

    # ------------------------------------------------------------------ 发送
    async def _emit(self, payload: dict) -> None:
        if self.closed:
            return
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

    # ------------------------------------------------------------------ 生命周期
    async def start(self) -> None:
        now = self._now()
        self.whisper_generation += 1
        self.paused = False
        self.voice_standby = False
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
        self.command_grace_until = 0.0
        self.wake_armed_until = 0.0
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
        self.aligner.reset(0)
        if hasattr(self.aligner, "set_recite_strict"):
            self.aligner.set_recite_strict(self._scene_mode() == "recite")
        self.align_committed = ""
        if self.speaker_gate is not None:
            self.speaker_gate.set_enabled(bool(self.config.get("speaker_enabled", True)))
            self.speaker_gate.set_threshold(float(self.config.get("speaker_threshold", settings.speaker_threshold)))
            self.speaker_gate.set_language(self.script_language)
            self.speaker_gate.set_require_script_match(bool(settings.speaker_require_script_match))
            self.speaker_gate.reset()
        self._speaker_snapshot = self._take_speaker_snapshot()
        self._semantic_generation += 1
        self._semantic_busy = False
        self._last_lookahead_key = None
        self._decoder_hotwords_cache = None
        self._speech_rate_ema = None
        self._last_rate_at = None
        self._reset_audio_pipeline()
        enabled_langs = [s.strip() for s in str(getattr(settings, "semantic_enabled_langs", "zh")).split(",") if s.strip()]
        if self.semantic is not None and settings.semantic_enabled and self.script_language in enabled_langs:
            try:
                import threading

                def _prep_semantic() -> None:
                    try:
                        if self.script_language != "zh":
                            warm = getattr(self.semantic, "warm_multilingual", None)
                            if callable(warm):
                                warm()
                        self.semantic.prepare(self.script, self.script_language)
                    except Exception:
                        pass

                threading.Thread(target=_prep_semantic, daemon=True, name="semantic-prepare").start()
            except Exception:
                pass
        self._reset_recite_tracking()
        self._reset_self_test_tracking()
        self._training_on_start()
        self._ensure_condensed_prepare()
        self._ensure_brain_prepare()
        self._ensure_recite_prepare()
        self._schedule_lookahead(cue_index=0, force=True)
        if self.speaker_gate is not None and self.speaker_gate.enabled and self.speaker_gate.enroll_source == "profile":
            self._add_event("speaker", "已加载预录声纹", "开场即锁定本人声音，自动忽略主持人和现场旁人")
        self._add_event("start", "开始提词", "正在监听你的讲述，停顿超过阈值才会开口")
        await self.send_state()

    async def pause(self) -> None:
        if not self.started or self.finished or self.paused:
            return
        self.paused = True
        # 背诵模式暂停后仍保持音频接收与唤醒监听：小爱同学不依赖手动继续按钮即可恢复
        self.voice_standby = self._scene_mode() == "recite"
        self.holding = False
        self.hold_started_at = None
        self._cancel_pending(emit=False)
        self.partial = ""
        self.align_committed = ""
        self._decoder_hotwords_cache = None
        self._reset_audio_pipeline(keep_pos=True)
        self._add_event(
            "pause",
            "暂停背诵",
            "已暂停耳语提醒，仍可语音唤醒：小爱同学，开始背诵 / 继续 / 从第 N 句开始" if self.voice_standby else "已暂停监听与提示",
        )
        await self.send_state()

    async def resume(self) -> None:
        if not self.started or self.finished or not self.paused:
            return
        now = self._now()
        self.paused = False
        self.voice_standby = False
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
        self._decoder_hotwords_cache = None
        self._reset_audio_pipeline(keep_pos=True)
        self._ensure_condensed_prepare()
        self._ensure_brain_prepare()
        self._schedule_lookahead(force=True)
        self._add_event("resume_session", "继续提词", "已恢复监听")
        await self.send_state()

    def _is_standby_listening(self) -> bool:
        """是否处于语音待机监听（背诵暂停待机，或背诵模式开讲前等待“小爱同学，开始背诵”）。"""
        return bool(self.voice_standby and (self.paused or not self.started or self.finished))

    async def enter_standby(self, config: Optional[dict] = None) -> None:
        """进入背诵模式语音待机：未点“开始背诵”前也监听「小爱同学」唤醒指令。"""
        if self.closed:
            return
        if config:
            self._merge_config(config)
        if self._scene_mode() != "recite":
            return
        if self.started and not self.paused and not self.finished:
            return
        self.voice_standby = True
        self.partial = ""
        self._last_asr_change_at = 0.0
        self._decoder_hotwords_cache = None
        self._reset_audio_pipeline(keep_pos=True)
        await self.send_state()

    async def exit_standby(self) -> None:
        """退出未开讲前的语音待机。"""
        if self.closed:
            return
        if self.voice_standby and (not self.started or self.finished):
            self.voice_standby = False
            self.partial = ""
            self._decoder_hotwords_cache = None
            self._reset_audio_pipeline(keep_pos=True)
            await self.send_state()

    def _reset_stats(self) -> None:
        cpu = self.stats.get("cpu_percent")
        self.stats = {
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
            "align_ms": [],
            "e2e_ms": [],
            "play_ms": [],
            "alt_decodes": 0,
            "phonetic_matches": 0,
            "speaker_borderline": 0,
            "barge_in_count": 0,
            "qa_captured": 0,
            "asr_second_pass_skipped": 0,
            "cpu_percent": cpu,
        }

    async def stop(self, reset: bool = False) -> None:
        if reset:
            # 先结算当前场次再清空 started_at / scene_mode，防止切场景丢记录
            self._training_finalize(force_all=True)
            was_active = bool(self.started and not self.finished)
            self.started = False
            self.finished = False
            self.paused = False
            self.voice_standby = False
            self.holding = False
            self.hold_started_at = None
            self.started_at = None
            self.ended_at = None
            self.last_whisper = None
            self.last_whisper_time = None
            self.last_whisper_cue = None
            self.cue_whisper_count = 0
            self.whispered_in_excursion = False
            self.trigger_count = 0
            self.wake_armed_until = 0.0
            self.partial = ""
            self.align_committed = ""
            self.heard = []
            self._reset_recite_tracking()
            self._reset_stats()
            self._cancel_pending(emit=False)
            self.aligner.reset(0)
            if hasattr(self.aligner, "set_recite_strict"):
                self.aligner.set_recite_strict(self._scene_mode() == "recite")
            self._decoder_hotwords_cache = None
            self._reset_audio_pipeline(keep_pos=False)
            if was_active:
                self._add_event("finish", "切换场景 · 自动结束", "检测到切换到其他场景，已自动结束当前会话")
            await self.send_state()
            return
        if not self.started or self.finished:
            return
        now = self._now()
        self.finished = True
        self.paused = False
        self.voice_standby = False
        self.holding = False
        self.hold_started_at = None
        self.ended_at = now
        self._cancel_pending(emit=False)
        self._reset_audio_pipeline(keep_pos=True)
        self._training_finalize()
        self._add_event("finish", "本次提词结束", f"共触发 {self.stats['whisper_count']} 次耳语")
        await self.send_state()
        if not reset:
            self._maybe_trigger_recite_score()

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

    async def restart_from_start(self, kind: str = "restart_all") -> None:
        res = self.aligner.seek_cue(0, 0)
        await self._after_manual_jump(res, kind, "已回到第 1 句，从开头重新开始")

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
        self._semantic_generation += 1
        self._semantic_busy = False
        self._speech_rate_ema = None
        self._last_rate_at = None
        self.partial = ""
        self.align_committed = ""
        self._decoder_hotwords_cache = None
        self._reset_audio_pipeline(keep_pos=True)
        if self.started:
            self.last_progress_at = now
            self.last_substantive_voice_at = now - 100.0
            self.last_vad_activity = now - 100.0
            self.excursion_start = now
            if kind == "skip":
                self.stats["jump_count"] += 1
            elif kind in ("restart", "restart_all"):
                self.stats["restart_count"] += 1
        if res.finished and self.started:
            self.finished = True
            self.paused = False
            self.voice_standby = False
            self.ended_at = now
            detail = "已到稿末，本次提词完成"
        elif self.started:
            self.finished = False
            self._schedule_lookahead(cue_index=res.cue_index, force=True)
        title = {
            "skip": "跳过这一段",
            "restart": "回到句首",
            "restart_all": "重新开始",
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
        if res.finished and self.started:
            self._maybe_trigger_recite_score()

    # ------------------------------------------------------------------ 音频管线
    def _decoder_hotwords(self) -> str:
        """把稿本热词原词表编码成解码期 hotwords 字符串（会话内缓存一次）。

        - 背诵待机（未开背/暂停待机）：只注入唤醒词与语音指令热词，避免稿件正文词抢占 beam；
        - 背诵进行中：仅保留「小爱同学」1 个唤醒词，把其余 47 个热词位全部留给稿本正文，防止短指令词拉偏识别；
        - 演讲/答辩：全部热词位留给稿本正文。
        """
        if self._decoder_hotwords_cache is not None:
            return self._decoder_hotwords_cache
        encoded = ""
        try:
            if getattr(settings, "asr_hotwords_decode", True) and callable(getattr(self.engine, "encode_hotwords", None)):
                phrases: list[str] = []
                seen: set[str] = set()
                budget = 48
                if self._is_standby_listening():
                    for term in WAKE_DECODER_TERMS:
                        if term not in seen:
                            seen.add(term)
                            phrases.append(term)
                else:
                    local_hw = bool(self.config.get("local_hotwords")) or self._self_test_active()
                    if self.hotwords is not None and local_hw and self._scene_mode() != "recite":
                        self._ensure_custom_terms_loaded(self._now())
                        base_phrases = list(self.hotwords.local_decoder_terms(self.aligner.pos, budget))
                        self._local_hw_cue_index = self.script.cue_index_at(self.aligner.pos)
                    else:
                        base_phrases = list(self.hotwords.decoder_terms(budget)) if self.hotwords is not None else []
                    if self._scene_mode() == "recite":
                        for wake_term in (WAKE_WORD, "爱同学"):
                            if wake_term not in seen:
                                seen.add(wake_term)
                                phrases.append(wake_term)
                    for term in base_phrases:
                        if len(phrases) >= budget:
                            break
                        if term not in seen:
                            seen.add(term)
                            phrases.append(term)
                boosts = {}
                for t in getattr(self.hotwords, "_custom_boost_terms", [])[:12]:
                    boosts[t] = 2.2
                try:
                    encoded = self.engine.encode_hotwords(phrases[:budget], self.asr_lang, boosts=boosts or None) or ""
                except TypeError:
                    encoded = self.engine.encode_hotwords(phrases[:budget], self.asr_lang) or ""
        except Exception:
            encoded = ""
        self._decoder_hotwords_cache = encoded
        return encoded

    def _new_engine_stream(self):
        fn = getattr(self.engine, "new_stream", None)
        if not callable(fn):
            return None
        hw = self._decoder_hotwords()
        if hw:
            try:
                return fn(lang=self.asr_lang, hotwords=hw)
            except TypeError:
                pass
        try:
            return fn(lang=self.asr_lang)
        except TypeError:
            return fn()

    def _new_alt_engine_stream(self):
        # 双引擎只为英文/双语稿启用：纯中文稿不创建备路，避免白耗 CPU
        if self.asr_lang != "bilingual" or not getattr(settings, "asr_ensemble_enabled", True):
            return None
        fn = getattr(self.engine, "new_alt_stream", None)
        if not callable(fn):
            return None
        try:
            return fn()
        except Exception:
            return None

    def _primary_confident(self, text: str) -> bool:
        """主引擎当前识别是否与稿本足够贴合（高置信）；低置信时才按需解码备路。"""
        norm = normalize_text(text)
        if len(norm) < 2:
            return False
        if self._primary_conf_cache[0] == norm:
            return self._primary_conf_cache[1]
        try:
            score, fuzzy, _ = self.aligner.score_text(
                text, around=self.aligner.pos, use_pinyin=(self.script_language == "zh"), ahead=260
            )
        except Exception:
            score, fuzzy = 0, 0.0
        ok = fuzzy >= 0.58 and score >= 24
        self._primary_conf_cache = (norm, ok)
        return ok

    def _engine_accept_alt_on_demand(self, samples: np.ndarray, decode: bool) -> str:
        """双引擎按需备路：高置信只塞缓冲不解码，低置信才解码追帧。"""
        if self.asr_stream_alt is None:
            return ""
        if decode:
            fn_decode = getattr(self.engine, "decode_alt_stream", None)
            if callable(fn_decode):
                fn_accept_only = getattr(self.engine, "accept_alt_waveform", None)
                if callable(fn_accept_only):
                    try:
                        fn_accept_only(self.asr_stream_alt, samples)
                    except Exception:
                        pass
                try:
                    self.stats["alt_decodes"] = int(self.stats.get("alt_decodes", 0)) + 1
                    return fn_decode(self.asr_stream_alt) or ""
                except Exception:
                    return ""
            return self._engine_accept_alt(samples)
        fn_accept_only = getattr(self.engine, "accept_alt_waveform", None)
        if callable(fn_accept_only):
            try:
                fn_accept_only(self.asr_stream_alt, samples)
            except Exception:
                pass
        return ""

    def _engine_accept_alt(self, samples: np.ndarray) -> str:
        fn = getattr(self.engine, "accept_and_decode_alt", None)
        if not callable(fn) or self.asr_stream_alt is None:
            return ""
        try:
            return fn(self.asr_stream_alt, samples) or ""
        except Exception:
            return ""

    def _engine_accept(self, samples: np.ndarray) -> tuple[str, bool]:
        fn = self.engine.accept_and_decode
        try:
            return fn(self.asr_stream, samples, lang=self.asr_lang)
        except TypeError:
            return fn(self.asr_stream, samples)

    def _engine_reset_stream(self) -> None:
        if self.asr_stream_alt is not None:
            fn_alt = getattr(self.engine, "reset_stream_alt", None)
            if callable(fn_alt):
                try:
                    fn_alt(self.asr_stream_alt)
                except Exception:
                    pass
        if self.asr_stream is None:
            return
        fn = getattr(self.engine, "reset_stream", None)
        if not callable(fn):
            return
        try:
            fn(self.asr_stream, lang=self.asr_lang)
        except TypeError:
            fn(self.asr_stream)
        except Exception:
            pass

    def _voice_for_text(self, text: str) -> str:
        """双语稿本按句自动切换音色：英文句子优先用双语/英文音色，中文句子沿用当前音色。"""
        configured = str(self.config.get("voice") or DEFAULT_VOICE)
        if not settings.bilingual_auto_voice:
            return configured
        if not is_english_dominant(text or ""):
            return configured
        available = list(getattr(self.tts, "voices", []) or [])
        # 后续若安装英文 Piper 音色，只要 voice id 以 en_ 开头就会优先使用
        en_voice = next((v for v in available if str(v).startswith("en_")), None)
        if en_voice:
            return en_voice
        if "xiaoyu" in available:  # 本地 MeloTTS zh_en 自带英文朗读
            return "xiaoyu"
        return configured

    def _tts_wait_for(self, voice: str) -> float:
        supports = getattr(self.tts, "supports_speculative", None)
        if callable(supports):
            try:
                if supports(voice):
                    return 1.15
            except Exception:
                pass
        return 1.15 if voice == "xiaoya" else 2.3

    def _reset_audio_pipeline(self, keep_pos: bool = True) -> None:
        self.asr_stream = self._new_engine_stream()
        self.asr_stream_alt = self._new_alt_engine_stream()
        if self.asr_stream is not None and not keep_pos:
            self._engine_reset_stream()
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

    def _whisper_echo_window(self, now: float) -> bool:
        """提词播报窗口内（含起播延迟与尾音）为答辩汇报阶段放宽声纹门控。

        本地回声抑制仍有残余时，播报声与讲者结束语混在同一个 0.7s 声纹探针窗口里，
        容易把本人误判成“其他人”并丢弃整段音频，导致播报期间说结束语无法触发。
        """
        if self._scene_mode() != "defense" or not self.whispered_in_excursion:
            return False
        if self.last_whisper_time is None:
            return False
        text = str((self.last_whisper or {}).get("text") or "")
        # 粗略按语速估计播报时长，给 TTS 起播排队和扬声器尾音留足余量
        span = max(4.0, min(14.0, len(text) * 0.35 + 3.0))
        return 0.0 <= (now - self.last_whisper_time) <= span

    def _process_audio_sync(self, samples: np.ndarray, now: float) -> dict:
        """在工作线程里跑 VAD + 声纹门控 + 流式 ASR，避免 ONNX 推理阻塞事件循环。"""
        # 1) VAD：按 512 样本分帧
        if self._vad_buf.size:
            buf = np.concatenate((self._vad_buf, samples))
        else:
            buf = samples
        pos = 0
        voiced = False
        while len(buf) - pos >= VAD_FRAME:
            frame = buf[pos:pos + VAD_FRAME]
            pos += VAD_FRAME
            try:
                prob, self._vad_state = self.vad.prob(frame, self._vad_state)
            except Exception:
                prob = 1.0 if float(np.sqrt(np.mean(frame ** 2))) > 0.02 else 0.0
            self._vad_probs.append(prob)
            if prob >= settings.vad_threshold:
                self.last_vad_activity = now
                voiced = True
        # VAD 帧是 512 样本（32ms）、音频块是 20ms；短块跨帧时用最近概率兜底判断有声
        if not voiced and self._vad_probs and self._vad_probs[-1] >= settings.vad_threshold:
            voiced = True
        self._vad_buf = buf[pos:].copy() if pos < len(buf) else np.zeros(0, dtype=np.float32)

        # 2) 声纹门控：开局记录讲者声纹，之后非讲者声音不送入 ASR
        # 语音待机（小爱暂停）时不做声纹拒绝，保证任何情况下都能听到唤醒恢复指令
        gate_event = None
        similarity = None
        chunks: list[np.ndarray] = []
        standby_listening = self._is_standby_listening()
        whisper_echo = self._whisper_echo_window(now)
        if self.speaker_gate is not None and not standby_listening and not whisper_echo:
            g = self.speaker_gate.feed(samples, voiced)
            action = g.get("action")
            gate_event = g.get("event")
            similarity = g.get("similarity")
            if action == "reject":
                self._engine_reset_stream()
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

        # 3) 流式 ASR（只喂通过声纹门控的音频）；英文/双语稿备路引擎按低置信度按需解码
        text, alt_text, endpoint = "", "", False
        accepted: list[np.ndarray] = []
        if self.asr_stream is not None and self.engine.info.asr_ready:
            for chunk in chunks:
                text, endpoint = self._engine_accept(chunk)
                if self.asr_stream_alt is not None:
                    low_conf = not self._primary_confident(text)
                    alt_text = self._engine_accept_alt_on_demand(chunk, decode=low_conf) or alt_text
                accepted.append(chunk)
        return {
            "text": text, "alt_text": alt_text, "endpoint": bool(endpoint), "accepted": accepted,
            "speaker_event": gate_event, "similarity": similarity,
            "voiced": bool(voiced), "action": "pass",
        }

    # ---------------------- v1.8.0 KWS / 声学融合 / 重叠保护 / 情绪采样 ----------------------
    def _get_fusion_analyzer(self):
        if self._fusion_analyzer is None:
            from .acoustic_stall import StallFusionAnalyzer

            self._fusion_analyzer = StallFusionAnalyzer()
        return self._fusion_analyzer

    def _kws_signature(self) -> tuple:
        return (
            bool(self.config.get("kws_enabled", True)),
            str(self.config.get("kws_custom_keywords") or settings.kws_custom_keywords or ""),
        )

    def _init_kws_sync(self):
        from .kws import KeywordDetector

        if not self.config.get("kws_enabled", True):
            if self._kws is not None:
                try:
                    self._kws.close()
                except Exception:
                    pass
                self._kws = None
            self._kws_built = True
            return None
        sig = self._kws_signature()
        if self._kws is not None and getattr(self, "_kws_sig", None) == sig:
            return self._kws
        if self._kws is not None:
            try:
                self._kws.close()
            except Exception:
                pass
            self._kws = None
        det = KeywordDetector(
            custom_keywords=sig[1],
            num_threads=int(settings.kws_num_threads),
            keywords_threshold=float(settings.kws_keywords_threshold),
            keywords_score=float(settings.kws_keywords_score),
            num_trailing_blanks=int(settings.kws_num_trailing_blanks),
            cooldown_s=float(settings.kws_cooldown_s),
            auto_start=False,
        )
        det.start()
        self._kws = det
        self._kws_sig = sig
        self._kws_built = True
        return det

    async def _dispatch_kws_hits(self, now: float) -> None:
        det = self._kws
        if det is None or not getattr(det, "available", False):
            return
        try:
            hits = det.drain()
        except Exception:
            return
        if not hits:
            return
        cooldown = float(settings.kws_cooldown_s)
        for hit in hits:
            kw = str(hit.get("keyword") or "").strip()
            kind = str(hit.get("kind") or "custom")
            action = str(hit.get("action") or "custom_event")
            if not kw:
                continue
            # 动作级去重（与 ASR 文本指令共享 _kws_action_times）
            last_act = self._kws_action_times.get(action, -100.0)
            if now - last_act < cooldown and kind != "custom_event":
                self.stats["kws_dedup_skipped"] = int(self.stats.get("kws_dedup_skipped", 0)) + 1
                continue
            if kind == "end_phrase":
                self._kws_action_times[action] = now
                self.stats["kws_hits"] = int(self.stats.get("kws_hits", 0)) + 1
                if now - self._end_phrase_last_emit_at < 3.0:
                    continue
                self._end_phrase_last_emit_at = now
                try:
                    self._cancel_pending(emit=False)
                except Exception:
                    pass
                await self._barge_in_whisper("kws_end_phrase")
                self.last_whisper = None
                self.whispered_in_excursion = False
                self.command_grace_until = max(self.command_grace_until, now + 3.0)
                self.last_progress_at = now
                ev = self._add_event(
                    "command", "KWS 快通道 · 检出收束结束语",
                    f"独立声学关键词通道直接命中「{kw}」（无需等待 ASR 成句），已停止当前播报并发出收束信号",
                )
                await self._emit({
                    "type": "end_phrase_kws",
                    "phrase": kw,
                    "keyword": kw,
                    "source": "kws",
                    "event": ev,
                    "stats": self._stats_snapshot(now),
                })
            elif kind == "wake":
                # 沿用既有唤醒规则：仅在背诵场景或语音待机监听时响应“小爱同学”
                in_wake_scope = self._scene_mode() == "recite" or self._is_standby_listening() or bool(self.voice_standby)
                if in_wake_scope and now >= float(self.wake_armed_until or 0.0):
                    self._kws_action_times[action] = now
                    self.stats["kws_hits"] = int(self.stats.get("kws_hits", 0)) + 1
                    await self._handle_voice_command({"action": "wake", "wake": kw}, kw)
            elif action in ("restart_cue", "skip", "prev", "pause", "resume", "hint", "restart_all"):
                self._kws_action_times[action] = now
                self.stats["kws_hits"] = int(self.stats.get("kws_hits", 0)) + 1
                ev = self._add_event("command", f"KWS 快通道 · 自定义指令「{kw}」",
                                     f"声学关键词通道命中「{kw}」，直接执行 {action}")
                await self._emit({"type": "event", "event": ev, "stats": self._stats_snapshot(now)})
                await self._handle_voice_command(action, kw)
            else:
                self.stats["kws_hits"] = int(self.stats.get("kws_hits", 0)) + 1
                ev = self._add_event("command", f"KWS 关键词命中 · {kw}",
                                     f"开放词表 KWS 检出用户自定义关键词「{kw}」（仅提示不触发危险动作）")
                await self._emit({"type": "kws_hit", "keyword": kw, "event": ev, "stats": self._stats_snapshot(now)})

    async def _periodic_tech_observe(self, now: float, no_prog: float, vad_active: bool) -> None:
        """每 ~0.6s 在 tick 上异步跑融合特征、每 ~0.75s 跑重叠保护、每 ~8s 采样 SenseVoice 情绪参考。"""
        if not self.started or self.paused or self.finished or self.closed:
            return
        active_audio = self._tech_audio_buf[-int(SAMPLE_RATE * 3.5):]

        # 1) 声学-文本融合（自测或开启了融合配置时）
        if self.config.get("stall_fusion_enabled", True) and (self._self_test_active() or len(active_audio) >= SAMPLE_RATE):
            if now - self._fusion_last_run_at >= 0.6:
                self._fusion_last_run_at = now
                win_text = (self._st_spoken_buffer[-80:] if self._self_test_active() else "") + (self.partial or "")
                stalled = bool(no_prog >= 1.0)
                try:
                    self._last_fusion_info = await asyncio.to_thread(
                        self._get_fusion_analyzer().analyze,
                        active_audio, win_text,
                        cursor_stalled=stalled, vad_active=bool(vad_active), sample_rate=SAMPLE_RATE, no_progress_s=no_prog,
                    )
                except Exception:
                    pass

        # 2) 重叠语音保护（师生同时说话/多人抢话）
        if self.config.get("overlap_guard_enabled", True) and (now - self._overlap_last_check_at >= 0.75):
            self._overlap_last_check_at = now
            ov_buf = self._tech_audio_buf[-int(SAMPLE_RATE * 4.0):]
            if ov_buf.size >= int(SAMPLE_RATE * 1.2) and float(np.sqrt(np.mean(ov_buf ** 2))) >= 0.005:
                try:
                    from .overlap import OverlapSpeechAnalyzer

                    ov = await asyncio.to_thread(
                        OverlapSpeechAnalyzer.instance().analyze, ov_buf, SAMPLE_RATE,
                        float(settings.overlap_threshold),
                    )
                    self._overlap_last_info = ov
                    if ov.get("available") and ov.get("overlap_active"):
                        self.last_substantive_voice_at = now
                        if now - self._overlap_last_count_at >= 3.0:
                            self._overlap_last_count_at = now
                            self.stats["overlap_guard_events"] = int(self.stats.get("overlap_guard_events", 0)) + 1
                        # 高重叠且正在播报/等待耳语时自动闭耳语（填补声纹门控在耳语回声窗口被绕过的盲区）
                        if (
                            float(ov.get("overlap_frame_ratio", 0.0)) >= 0.35
                            and (now < self._tts_playing_until or self.whisper_pending or self.whispered_in_excursion)
                            and self._scene_mode() in ("speech", "defense")
                            and self.config.get("self_test_teacher_close", True)
                        ):
                            await self._barge_in_whisper("teacher_close")
                except Exception:
                    pass

        # 3) SenseVoice 情绪与语音事件（粗粒度参考，不作硬触发）
        if self.config.get("sensevoice_enabled", True) and (now - self._emotion_last_sample_at >= 8.0):
            if active_audio.size >= int(SAMPLE_RATE * 1.5) and float(np.sqrt(np.mean(active_audio ** 2))) >= 0.006:
                self._emotion_last_sample_at = now
                try:
                    from .emotion import SenseVoiceEmotionAnalyzer

                    emo = await asyncio.to_thread(SenseVoiceEmotionAnalyzer.instance().analyze, active_audio, SAMPLE_RATE)
                    if emo.get("available"):
                        self._emotion_last_info = emo
                        self._emotion_timeline.append({
                            "t_offset": round(max(0.0, now - float(self.started_at or now)), 1),
                            "emotion": emo.get("emotion", ""),
                            "emotion_label_zh": emo.get("emotion_label_zh", ""),
                            "event_label_zh": emo.get("event_label_zh", ""),
                        })
                        self._emotion_timeline = self._emotion_timeline[-24:]
                except Exception:
                    pass

    async def feed_audio(self, pcm: bytes) -> None:
        standby_listening = self._is_standby_listening()
        if self.closed or (not standby_listening and (not self.started or self.finished or self.paused)):
            return
        if not pcm:
            return
        if len(pcm) % 2 == 1:
            pcm = pcm[:-1]
        try:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        except Exception:
            return
        if samples.size == 0:
            return
        now = self._now()
        # 环形缓冲供声学融合/重叠保护/情绪参考共享（保留最近 4 秒）
        self._tech_audio_buf = np.concatenate([self._tech_audio_buf, samples])[-int(SAMPLE_RATE * 4):]

        # KWS 开放词表快通道：独立线程声学解码，不占主 ASR 协程；首次后台异步加载
        if self.config.get("kws_enabled", True):
            if self._kws is None and not self._kws_built:
                if self._kws_init_task is None or self._kws_init_task.done():
                    self._kws_built = True  # 防止重复建任务；_init_kws_sync 内部失败也会把 _kws 留 None
                    self._kws_built = False
                    async def _init_bg():
                        try:
                            await asyncio.to_thread(self._init_kws_sync)
                        except Exception:
                            self._kws_built = True
                    self._kws_init_task = asyncio.create_task(_init_bg())
            elif self._kws is not None:
                try:
                    self._kws.feed(samples)
                    if getattr(self, "_kws_sig", None) != self._kws_signature():
                        if self._kws_init_task is None or self._kws_init_task.done():
                            async def _rebuild_kw():
                                try:
                                    await asyncio.to_thread(self._init_kws_sync)
                                except Exception:
                                    pass
                            self._kws_init_task = asyncio.create_task(_rebuild_kw())
                except Exception:
                    pass
        elif self._kws is not None and getattr(self, "_kws_sig", (True, ""))[0] != bool(self.config.get("kws_enabled")):
            # 开关切换时按需重建
            self._kws_built = False

        if self._utt_started_at is None:
            self._utt_started_at = now

        t0 = time.perf_counter()
        res = await asyncio.to_thread(self._process_audio_sync, samples, now)
        dec_ms = int((time.perf_counter() - t0) * 1000)
        self.stats["asr_ms"].append(dec_ms)
        if len(self.stats["asr_ms"]) > 200:
            self.stats["asr_ms"] = self.stats["asr_ms"][-200:]
        await self._dispatch_kws_hits(now)

        if standby_listening:
            # 待机监听只跑识别与唤醒词，不记进度、不计声纹、不触发卡顿或耳语。
            # 仍需累积本句音频，端点时交给离线 Paraformer 二次识别，避免流式吞字导致「继续/暂停」听不出来。
            accepted = res.get("accepted") or []
            for chunk in accepted:
                if chunk is None or not len(chunk):
                    continue
                self._utt_audio.append(chunk)
                self._utt_audio_len += int(chunk.size)
                if self._utt_audio_len > 16000 * 20:
                    while self._utt_audio and self._utt_audio_len > 16000 * 15:
                        old = self._utt_audio.pop(0)
                        self._utt_audio_len -= int(old.size)
            await self._on_asr_update(res.get("text", ""), bool(res.get("endpoint")), now, alt_text=res.get("alt_text", ""))
            return

        speaker_event = res.get("speaker_event")
        accepted = res.get("accepted") or []
        other_win, ready_qa = self._self_test_track_other_sync(samples, res, now)
        if ready_qa is not None:
            audio_q, dur_q = ready_qa
            try:
                asyncio.create_task(self._transcribe_other_qa(audio_q, dur_q))
            except Exception:
                pass
        if speaker_event == "rejected":
            if self._self_test_active() and self.config.get("self_test_teacher_close", True):
                await self._barge_in_whisper("teacher_close")
            await self._handle_speaker_rejected(res.get("similarity"))
            return
        if other_win and self._self_test_active() and self.config.get("self_test_teacher_close", True):
            if now < self._tts_playing_until or self.whispered_in_excursion:
                await self._barge_in_whisper("teacher_close")
            if not accepted:
                # 非讲者持续发声期间：不喂入本人讲稿识别缓存，但仍推进 teacher_close 保护
                self.last_substantive_voice_at = now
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

        elif speaker_event == "uncertain":
            # 擦边相似：不判成别人、不回滚进度，只记一次计数
            self.stats["speaker_borderline"] = int(self.stats.get("speaker_borderline", 0)) + 1

        t_align0 = time.perf_counter()
        await self._on_asr_update(res.get("text", ""), bool(res.get("endpoint")), now, alt_text=res.get("alt_text", ""))
        align_ms = int((time.perf_counter() - t_align0) * 1000)
        self.stats["align_ms"].append(align_ms)
        if len(self.stats["align_ms"]) > 200:
            self.stats["align_ms"] = self.stats["align_ms"][-200:]
        self.stats["e2e_ms"].append(dec_ms + align_ms)
        if len(self.stats["e2e_ms"]) > 200:
            self.stats["e2e_ms"] = self.stats["e2e_ms"][-200:]
        if speaker_event in ("enrolled", "accepted", "window_ok", "uncertain"):
            self._speaker_snapshot = self._take_speaker_snapshot()

    def _apply_hotwords(self, text: str, pos: Optional[int] = None) -> tuple[str, bool]:
        if not text or self.hotwords is None:
            return text, False
        try:
            cue = self.script.cue_index_at(int(pos)) if pos is not None else -1
        except Exception:
            cue = -1
        key = (text, cue)
        cached = self._hw_cache.get(key)
        if cached is not None:
            return cached
        out, changed = self.hotwords.correct_with_flag(text, pos)
        if changed:
            self.stats["hotword_fixes"] = int(self.stats.get("hotword_fixes", 0)) + 1
        self._hw_cache[key] = (out, changed)
        if len(self._hw_cache) > 256:
            for k in list(self._hw_cache.keys())[:64]:
                self._hw_cache.pop(k, None)
        return out, changed

    def _select_ensemble(self, primary_raw: str, alt_raw: str) -> str:
        """双语稿双引擎候选择优：按与当前稿本位置的贴合度打分，带滞回避免来回抖动。"""
        pos = int(self.aligner.pos)
        primary, _ = self._apply_hotwords(primary_raw, pos)
        if not alt_raw or alt_raw.strip() == primary_raw.strip():
            return primary
        alt, _ = self._apply_hotwords(alt_raw, pos)
        if not primary:
            return alt or primary
        if not alt or alt == primary:
            return primary
        try:
            p_score, p_fuzzy, _ = self.aligner.score_text(primary, around=pos, use_pinyin=False)
            a_score, a_fuzzy, _ = self.aligner.score_text(alt, around=pos, use_pinyin=False)
        except Exception:
            return primary
        # 当前来源有 6 分滞回优势；只有另一路明显更贴合稿本才切换
        margin = 6 if self._ensemble_source == "primary" else -6
        if a_score + margin > p_score or (a_score == p_score and a_fuzzy > p_fuzzy + 0.08 and margin < 0):
            self._ensemble_source = "alt"
            return alt
        self._ensemble_source = "primary"
        return primary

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
        # 新的一轮识别必须以“本轮真实检测到语音活动”为前提才允许按静音收句，
        # 否则 VAD 尚未命中时（如英文 TTS/轻声起句）去抖收句会把一句话拦腰截断。
        self.last_vad_activity = self._now() - 100.0
        self._last_asr_change_at = 0.0
        self._pending_partial = ""
        self._pending_partial_count = 0
        self._last_applied_partial_norm = ""
        self._ensemble_source = "primary"
        self._primary_conf_cache = ("", False)
        self._last_wake_probe = ""
        if reset_stream and not self.closed:
            self._engine_reset_stream()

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
        snap = self._speaker_snapshot
        sim = float(similarity or 0.0)
        threshold = float(self.speaker_gate.threshold) if self.speaker_gate is not None else 0.0
        # 只有“明显不是本人”的拒绝才回滚进度；擦边误判（口音/语调波动）只丢弃当前半句，
        # 防止中文讲稿读到 25% 时因为声纹相似度短暂偏低被拉回 20%。
        clear_other = threshold <= 0.0 or sim < threshold * float(getattr(settings, "speaker_soft_ratio", 0.78))
        if self.script_language != "zh" or not clear_other:
            self.partial = ""
        elif snap is not None:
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

    async def _offline_refined_text(self, streaming_text: str) -> str:
        """端点离线 Paraformer 重解当前句，返回原始二次识别文本（不做稿本筛选，唤醒指令优先使用）。"""
        text = (streaming_text or "").strip()
        if not settings.asr_second_pass:
            return ""
        if not text and not (self._is_standby_listening() and self._utt_audio_len >= 6400):
            return ""
        info = getattr(self.engine, "info", None)
        if not (info is not None and getattr(info, "final_ready", False)):
            return ""
        if not self._utt_audio or not hasattr(self.engine, "refine"):
            return ""
        if self._should_skip_second_pass(text):
            self.stats["asr_second_pass_skipped"] = int(self.stats.get("asr_second_pass_skipped", 0)) + 1
            return ""
        try:
            audio = np.concatenate(self._utt_audio)
            # 去掉首尾静音再送离线模型：端点等待的尾部静音/上一句残留会影响 Paraformer，trim 后更稳定
            frame = 320  # 20ms @16k
            if audio.size >= frame * 4:
                rms = np.sqrt(np.mean(audio[: (audio.size // frame) * frame].reshape(-1, frame) ** 2, axis=1))
                peak = float(np.max(rms)) if rms.size else 0.0
                if peak > 0.004:
                    thresh = max(0.0025, min(0.02, peak * 0.06))
                    voiced = np.where(rms >= thresh)[0]
                    if voiced.size:
                        start = max(0, int(voiced[0]) * frame - frame * 2)
                        end = min(audio.size, (int(voiced[-1]) + 1) * frame + frame * 5)
                        audio = audio[start:end]
            try:
                refined = await asyncio.to_thread(self.engine.refine, audio, text, lang=self.asr_lang)
            except TypeError:
                refined = await asyncio.to_thread(self.engine.refine, audio, text)
            return (refined or "").strip()
        except Exception:
            return ""

    def _choose_refined_text(self, streaming_text: str, refined: str) -> str:
        """按稿本匹配度决定是否用离线二次结果替换流式结果（普通稿件内容路径）。"""
        text = (streaming_text or "").strip()
        refined = (refined or "").strip()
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

    async def _refine_utterance(self, streaming_text: str) -> str:
        """端点两遍识别：离线 Paraformer 重解当前句，再按稿本匹配度择优融合。"""
        refined = await self._offline_refined_text(streaming_text)
        return self._choose_refined_text(streaming_text, refined)

    async def _try_voice_assistant(self, text: str, allow_bare: bool, now: float, anywhere: bool = False) -> bool:
        """先查唤醒指令，再查已唤醒窗口内的跟随指令；命中即执行并返回 True。"""
        text = (text or "").strip()
        if not text:
            return False
        wake_cmd = self._detect_wake(text, allow_bare=allow_bare, anywhere=anywhere)
        if wake_cmd:
            await self._handle_voice_command(wake_cmd, text)
            return True
        if now < self.wake_armed_until:
            armed = _parse_armed_command(text)
            if armed:
                self.wake_armed_until = 0.0
                await self._handle_voice_command(armed, text)
                return True
        return False

    async def _finalize_utterance(self, streaming_text: str) -> None:
        streaming_text = (streaming_text or "").strip()
        refined_raw = await self._offline_refined_text(streaming_text)
        # 唤醒指令必须在稿本匹配筛选与热词纠错之前判断：
        # 流式 14M 模型常吞掉指令末尾（提示意/重新开/从第五段），离线 Paraformer 的完整结果才是可靠输入。
        for candidate in (refined_raw, streaming_text):
            if candidate and await self._try_voice_assistant(candidate, allow_bare=True, now=self._now(), anywhere=True):
                self.partial = ""
                self._reset_utt_buffers(reset_stream=True)
                return
        final_text = self._choose_refined_text(streaming_text, refined_raw)
        final_text, _ = self._apply_hotwords(final_text, self.aligner.pos)
        self.partial = ""
        if final_text:
            cmd = detect_voice_command(final_text)
            if cmd:
                await self._handle_voice_command(cmd, final_text)
                self._reset_utt_buffers(reset_stream=True)
                return
            before_cue = self.script.cue_index_at(self.aligner.pos) if self.script.cues else 0
            self._record_recite_utterance(final_text, before_cue, self._now())
            self.align_committed = (self.align_committed + final_text)[-MAX_ALIGN_CHARS:]
            self.heard.append(final_text)
            if len(self.heard) > 30:
                self.heard = self.heard[-30:]
            self.stats["asr_chars"] += len(normalize_text(final_text))
            await self._emit({
                "type": "asr",
                "heard": self._heard_text(),
                "partial": "",
                "final": final_text,
            })
        self._reset_utt_buffers(reset_stream=True)

    async def _on_asr_update(self, text: str, endpoint: bool, now: float, alt_text: str = "") -> None:
        raw_text = (text or "").strip()
        alt_raw = (alt_text or "").strip()
        prev_partial = self.partial
        if self._is_standby_listening():
            # 待机时流式仍可能吞字：更新 partial 与刷新时间，端点或静音超时用离线二次识别查唤醒/指令
            stream_text = raw_text or prev_partial
            if raw_text and raw_text != prev_partial:
                self.partial = raw_text
                self._last_asr_change_at = now
            if endpoint:
                refined = await self._offline_refined_text(stream_text)
                for candidate in (refined, stream_text, alt_raw):
                    if candidate and await self._try_voice_assistant(candidate, allow_bare=True, now=now, anywhere=True):
                        return
            else:
                probe = raw_text + "\x1f" + alt_raw
                if probe != getattr(self, "_last_wake_probe", ""):
                    self._last_wake_probe = probe
                    for candidate in (raw_text, alt_raw):
                        if candidate and await self._try_voice_assistant(candidate, allow_bare=False, now=now, anywhere=True):
                            return
            if endpoint:
                self.partial = ""
                self._reset_utt_buffers(reset_stream=True)
            return

        # 先对原始流式结果查唤醒：必须在热词纠错/稿本双引擎择优之前，
        # 且允许唤醒词前面带上一句未端点的残留文本（anywhere=True）。
        # v1.8.0 结束语双保险：答辩汇报阶段 ASR partial 一旦出现收束短语立即发出 end_phrase_detected
        # （不等 partial 稳定帧数或端点，避免提词播报同时说话时文本端点延迟导致漏触发）。
        if self._scene_mode() == "defense" and (raw_text or alt_raw):
            from .defense_flow import detect_end_phrase

            for cand_end in (raw_text, alt_raw):
                hit_end = detect_end_phrase(cand_end) if cand_end else ""
                if hit_end and now - self._end_phrase_last_emit_at >= 3.0:
                    self._end_phrase_last_emit_at = now
                    ev_end = self._add_event(
                        "command", "ASR 快检 · 识别到收束结束语",
                        f"实时识别流提前命中「{hit_end}」，立即通知答辩流程进入提问环节",
                    )
                    await self._emit({
                        "type": "end_phrase_detected",
                        "phrase": hit_end,
                        "source": "asr",
                        "event": ev_end,
                        "stats": self._stats_snapshot(now),
                    })
                    break
        probe = raw_text + "\x1f" + alt_raw
        if probe != getattr(self, "_last_wake_probe", ""):
            self._last_wake_probe = probe
            for candidate in (raw_text, alt_raw):
                if candidate and await self._try_voice_assistant(candidate, allow_bare=False, now=now, anywhere=True):
                    return
            # 两阶段唤醒预激活：流式 partial 只听到“小爱/小艾同学”等孤立唤醒前缀时，
            # 静默开启 2 秒跟随指令窗口（不回应播报、不执行任何动作），2 秒内须跟有效指令动词才生效
            if self.config.get("wake_two_stage", True) and self._scene_mode() == "recite":
                for candidate in (raw_text, alt_raw):
                    if candidate and self._wake_prefix_only(candidate):
                        self.wake_armed_until = max(float(self.wake_armed_until or 0.0), now + 2.0)
                        break

        text = self._select_ensemble(raw_text, alt_raw)
        changed = text != self.partial

        if changed and text:
            await self._maybe_barge_in_whisper(text, now)
            if await self._try_voice_assistant(text, allow_bare=False, now=now, anywhere=True):
                return
            cmd = detect_voice_command(text)
            if cmd:
                await self._handle_voice_command(cmd, text)
                return

        if changed:
            if text:
                if self._partial_stable_ready(text, endpoint):
                    self.partial = text
                    if has_hesitation(text):
                        self._last_filler_at = now
                    self._last_asr_change_at = now
                    self._last_applied_partial_norm = normalize_text(text)
                    self._pending_partial = ""
                    self._pending_partial_count = 0
                    if is_substantive(text):
                        self.last_substantive_voice_at = now
                    self._self_test_observe_utterance(text, now)
                    # 实时 partial 必须同步给上层：答辩模式据此在提词播报/长句未端点时
                    # 也能第一时间识别结束语并切入提问，而不必等整句静音收句。
                    await self._emit({"type": "asr", "heard": self._heard_text(), "partial": self.partial})
                    await self._apply_alignment(self.align_committed + self.partial, "asr")
            else:
                self.partial = ""
            # 空结果：不推进，也不重置任何计时

        if endpoint:
            # 先把当前端点的完整识别结果复核、提交，再重置流；
            # 若引擎在端点帧返回空文本，仍要用端点前保留的 partial 做二次识别，不能把它清掉。
            final_text = text or prev_partial
            await self._finalize_utterance(final_text)

    async def sim_text(self, text: str, final: bool = True) -> None:
        """演示/测试用：直接注入一段“识别结果”，不经过麦克风。"""
        standby_listening = self._is_standby_listening()
        if self.closed or (not standby_listening and (not self.started or self.finished)):
            return
        if self.paused or standby_listening:
            # 语音待机时只接受唤醒指令（例如「小爱同学，开始背诵 / 继续」），普通文本忽略
            if not standby_listening:
                return
            text = (text or "").strip()
            if not text:
                return
            wake_cmd = self._detect_wake(text, allow_bare=True, anywhere=True)
            if wake_cmd:
                await self._handle_voice_command(wake_cmd, text)
                return
            if self._now() < self.wake_armed_until:
                armed = _parse_armed_command(text)
                if armed:
                    self.wake_armed_until = 0.0
                    await self._handle_voice_command(armed, text)
            return
        now = self._now()
        text = (text or "").strip()
        if not text:
            return
        wake_cmd = self._detect_wake(text, allow_bare=True, anywhere=True)
        if wake_cmd:
            await self._handle_voice_command(wake_cmd, text)
            return
        if now < self.wake_armed_until:
            armed = _parse_armed_command(text)
            if armed:
                self.wake_armed_until = 0.0
                await self._handle_voice_command(armed, text)
                return
        cmd = detect_voice_command(text)
        if cmd:
            await self._handle_voice_command(cmd, text)
            return
        if final:
            await self._maybe_barge_in_whisper(text, now)
            before_cue = self.script.cue_index_at(self.aligner.pos) if self.script.cues else 0
            self._self_test_observe_utterance(text, now)
            self._record_recite_utterance(text, before_cue, now)
            self.partial = ""
            self.align_committed = (self.align_committed + text)[-MAX_ALIGN_CHARS:]
            self.heard.append(text)
            if len(self.heard) > 30:
                self.heard = self.heard[-30:]
            self.stats["asr_chars"] += len(normalize_text(text))
            if is_substantive(text):
                self.last_substantive_voice_at = now
            await self._emit({"type": "asr", "heard": self._heard_text(), "partial": "", "final": text})
            await self._apply_alignment(self.align_committed, "sim")
        else:
            self.partial = text
            if has_hesitation(text):
                self._last_filler_at = now
            if is_substantive(text):
                self.last_substantive_voice_at = now
            self._self_test_observe_utterance(text, now)
            await self._emit({"type": "asr", "heard": self._heard_text(), "partial": self.partial})
            await self._apply_alignment(self.align_committed + self.partial, "sim")
        self.last_substantive_voice_at = now

    def sim_settle(self) -> None:
        """演示用：模拟一句话说完后的自然安静（让“改口/卡顿”能立刻触发）。"""
        now = self._now()
        self.last_substantive_voice_at = min(self.last_substantive_voice_at, now - QUIET_GRACE - 0.05)
        self.last_vad_activity = now - 100.0

    async def _emit_assistant_ack(self, action: str, ack_text: str) -> None:
        """唤醒指令的短语音确认：合成成功后前端立刻播放，不占用耳语状态。"""
        voice = self._voice_for_text(ack_text)
        speed = int(self.config.get("speed") or 0)
        audio_url = None
        audio_key = None
        tts_ms = 0
        if getattr(self.tts, "available", False):
            ts = time.perf_counter()
            try:
                audio_path = await self.tts.ensure_async(
                    ack_text, voice, speed, timeout=min(1.6, self._tts_wait_for(voice)), priority=0, lane="main"
                )
            except TypeError:
                try:
                    audio_path = await self.tts.ensure_async(ack_text, voice, speed, timeout=1.4)
                except Exception:
                    audio_path = None
            except Exception:
                audio_path = None
            tts_ms = int((time.perf_counter() - ts) * 1000)
            if audio_path:
                try:
                    audio_url = self.tts.url_for(ack_text, voice, speed)
                    audio_key = self.tts.cache_key(ack_text, voice, speed)
                except Exception:
                    audio_url = None
                    audio_key = None
        try:
            await self._emit({
                "type": "assistant",
                "action": action,
                "text": ack_text,
                "audio_url": audio_url,
                "audio_key": audio_key,
                "voice": voice,
                "speed": speed,
                "tts_ms": tts_ms,
                "at": int(time.time() * 1000),
            })
        except Exception:
            pass

    async def _handle_voice_command(self, cmd, text: str) -> None:
        wake = isinstance(cmd, dict)
        if wake and self._scene_mode() != "recite":
            return
        legacy_cmd: Optional[str]
        if wake:
            action = str(cmd.get("action") or "")
            query = str(cmd.get("query") or "")
            legacy_cmd = None
        else:
            legacy_cmd = str(cmd)
            action = {"stop": "pause", "restart": "restart_cue"}.get(legacy_cmd, legacy_cmd)
            query = ""
        # 记录最近文本指令执行时间，供 KWS 快通道去重，避免 ASR 与声学通道重复执行同一指令
        try:
            self._kws_action_times[action] = self._now()
        except Exception:
            pass
        prefix = "小爱同学 · " if wake else "语音指令："

        # 语音待机（小爱暂停）中说「从第三段开始 / 重新开始 / 提示一下…」：先自动恢复监听再执行
        if self.paused and self.voice_standby and action in ("seek", "restart_all", "restart_cue", "skip", "prev", "hint"):
            await self.resume()

        pre_start_standby = bool(self.voice_standby and (not self.started or self.finished))

        async def _emit_command(action_name: str, ev: dict, ack: Optional[str] = None, **extra) -> None:
            now_cmd = self._now()
            # 背诵模式与小爱同学对话/执行指令后：取消旧耳语并给予足够覆盖小爱播报时长的静默保护期，避免小爱语音与耳返互相打架
            if wake and action_name != "hint":
                self._cancel_pending(emit=True)
                self.last_whisper = None
                self.last_whisper_time = None
                self.last_whisper_cue = None
                self.cue_whisper_count = 0
                self.whispered_in_excursion = False
                if action_name == "wake":
                    grace_sec = max(VOICE_COMMAND_GRACE, _WAKE_ARMED_WINDOW)
                elif ack:
                    grace_sec = max(4.0, len(ack) / 3.5 + 2.5)
                else:
                    grace_sec = max(VOICE_COMMAND_GRACE, 2.5)
                self.command_grace_until = max(self.command_grace_until, now_cmd + grace_sec)
                self.last_progress_at = now_cmd
                self.excursion_start = now_cmd
            payload = {
                "type": "command",
                "command": legacy_cmd or action_name,
                "action": action_name,
                "wake": wake,
                "wake_word": cmd.get("wake") if wake else None,
                "text": text,
                "event": ev,
                "stats": self._stats_snapshot(self._now()),
            }
            payload.update(extra)
            await self._emit(payload)
            if wake and ack:
                asyncio.create_task(self._emit_assistant_ack(action_name, ack))
            self.partial = ""
            self._reset_utt_buffers(reset_stream=True)

        if action == "wake":
            self.wake_armed_until = self._now() + _WAKE_ARMED_WINDOW
            ev = self._add_event("command", f"{prefix}已唤醒", f"识别到「{text}」，等待后续指令")
            ack = "我在，请说开始背诵或从哪里开始" if pre_start_standby else "我在，请说从哪里开始"
            await _emit_command("wake", ev, ack)
            return

        if action == "pause":
            if pre_start_standby:
                ev = self._add_event("command", f"{prefix}待机中", f"识别到「{text}」，当前尚未开始背诵")
                await _emit_command("pause", ev, "还没开始背诵，说开始背诵就能开背", standby=True)
                return
            ev = self._add_event("command", f"{prefix}暂停" if wake else "语音指令：停",
                                 f"识别到「{text}」，已暂停提醒" + ("，仍保持语音待机监听" if self._scene_mode() == "recite" else ""))
            standby = bool(wake) or self._scene_mode() == "recite"
            self.paused = True
            self.voice_standby = standby
            self.holding = False
            self.hold_started_at = None
            self.partial = ""
            self.align_committed = ""
            self._cancel_pending(emit=True)
            self._decoder_hotwords_cache = None
            self._reset_audio_pipeline(keep_pos=True)
            await _emit_command("pause", ev, "好的，已暂停，随时叫我开始背诵" if standby else "好的，已暂停", standby=standby)
            await self.send_state()
            return

        if action == "resume":
            if pre_start_standby:
                await self.start()
                ev = self._add_event("command", f"{prefix}开始背诵", f"识别到「{text}」，已自动开始背诵")
                await _emit_command("resume", ev, "好的，开始背诵")
                return
            was_paused = bool(self.paused)
            if was_paused:
                await self.resume()
            started_wording = any(k in (text or "") for k in ("开始", "开讲"))
            ev = self._add_event("command", f"{prefix}开始背诵" if (wake and started_wording) else (f"{prefix}继续" if wake else "语音指令：继续"),
                                 f"识别到「{text}」，已恢复监听" if was_paused else f"识别到「{text}」，当前已在监听")
            await _emit_command("resume", ev, "好的，开始背诵" if started_wording else "好的，继续")
            return

        if action == "seek":
            self.wake_armed_until = 0.0
            target = resolve_seek_target(self.script, query)
            if not target:
                ev = self._add_event("command", f"{prefix}没找到",
                                     f"没有找到「{query}」对应的内容，请换一种说法")
                await _emit_command("seek_failed", ev, "没有找到这一句，请再说一次", query=query)
                return
            if pre_start_standby:
                await self.start()
            idx = int(target["cue_index"])
            snippet = (self.script.cues[idx].text or "").strip()
            if len(snippet) > 26:
                snippet = snippet[:26] + "…"
            res = self.aligner.seek_cue(idx, 0)
            await self._after_manual_jump(res, "seek", f"语音定位：从第 {idx + 1} 句开始 · {snippet}")
            ev = self._add_event("command", f"{prefix}从第 {idx + 1} 句开始",
                                 f"识别到「{text}」→ 定位第 {idx + 1} 句「{snippet}」")
            await _emit_command("seek", ev, target.get("ack") or "好的，从这一句开始",
                                cue_index=idx, query=query)
            return

        if action == "hint":
            if not self.started or self.finished:
                ev = self._add_event("command", f"{prefix}提示一下", "还没开始或已经结束，暂时不需要提示")
                await _emit_command("hint", ev, "还没有开始背诵" if wake else None)
                return
            if self.paused:
                ev = self._add_event("command", f"{prefix}提示一下", "当前已暂停，先说“继续”再提示")
                await _emit_command("hint", ev, "当前已暂停")
                return
            if not self.config.get("whisper_enabled", True):
                ev = self._add_event("command", f"{prefix}提示一下", "耳语提示已关闭，可在设置中重新打开")
                await _emit_command("hint", ev, "耳语提示已关闭")
                return
            now = self._now()
            # 主动要求“提示一下”是显式指令，不受上一条语音指令的卡顿保护期限制
            self.command_grace_until = 0.0
            self._cancel_pending(emit=False)
            self.holding = False
            self.hold_started_at = None
            self._schedule_whisper(now, max(0.0, now - self.last_progress_at), manual=True)
            active_mode = self._scene_mode() == "recite" and self._recite_reminder_mode() == "active"
            detail = (
                f"主动提醒模式：识别到「{text}」，提示接下来未背诵部分"
                if active_mode else f"识别到「{text}」，已按你的要求立即提示"
            )
            ev = self._add_event("command", f"{prefix}提示一下", detail)
            await _emit_command("hint", ev, None)
            return

        if action == "restart_all":
            if pre_start_standby:
                await self.start()
            else:
                await self.restart_from_start(kind="restart_all")
            ev = self._add_event("command", f"{prefix}重新开始", f"识别到「{text}」，已回到第 1 句")
            await _emit_command("restart_all", ev, "好的，重新开始", cue_index=0)
            return

        if action == "restart_cue":
            await self.restart_cue(kind="restart")
            ev = self._add_event("command", f"{prefix}重来这句" if wake else "语音指令：重来",
                                 f"识别到「{text}」")
            await _emit_command("restart_cue", ev, "好的，重来这句")
            return

        if action == "skip":
            await self.skip_cue(kind="skip")
            ev = self._add_event("command", f"{prefix}下一句" if wake else "语音指令：跳过",
                                 f"识别到「{text}」")
            await _emit_command("skip", ev, "好的，下一句" if wake else None)
            return

        if action == "prev":
            await self.step_cue(-1)
            ev = self._add_event("command", f"{prefix}上一句", f"识别到「{text}」")
            await _emit_command("prev", ev, "好的，上一句")
            return

        ev = self._add_event("command", f"{prefix}未识别", f"收到「{text}」，但没有匹配到可执行操作")
        await _emit_command("unknown", ev, None)

    # ------------------------------------------------------------------ 对齐与恢复
    async def _apply_alignment(self, full_text: str, source: str) -> None:
        if self.closed or not self.started or self.paused or self.finished:
            return
        old_pos = self.aligner.pos
        old_cue = self.script.cue_index_at(old_pos)
        res = self.aligner.update(full_text)
        now = self._now()
        if res.changed:
            if getattr(res, "method", "char") == "phonetic":
                self.stats["phonetic_matches"] = int(self.stats.get("phonetic_matches", 0)) + 1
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
        """字面/拼音/音素对齐找不到位置时，异步用本地多语言语义向量召回“当前位置附近”的候选。
        仅低置信度触发；字面证据优先，英文/双语稿只做保守的局部前向召回，模型不可用时安全跳过。
        """
        if self.semantic is None or not settings.semantic_enabled:
            return
        enabled_langs = [s.strip() for s in str(getattr(settings, "semantic_enabled_langs", "zh,en,mixed")).split(",") if s.strip()]
        if self.script_language not in enabled_langs:
            return
        if self.closed or not self.started or self.paused or self.finished:
            return
        norm_text = normalize_text(full_text)
        # 重复刚说过的话（稿子前后有同词/同句）不做语义向前跳，避免把复述误判成跳到后文
        if self.aligner.recent_echo_ratio(norm_text[-60:], old_pos) >= 0.62:
            return
        if self.script_language == "zh":
            if len(norm_text) < 6:
                return
            query = norm_text[-48:]
        else:
            # 英文/双语稿用原始文本做多语言向量查询（保留词序与标点语义）；至少 3 个词 / 10 个字符
            if len(norm_text) < 10 or len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", full_text or "")) < 3:
                return
            # 字面证据优先级：若字面/音素当前已能较贴合稿本，只是还没推进，不用语义跳
            try:
                lit_score, lit_fuzzy, _ = self.aligner.score_text(
                    full_text, around=old_pos, use_pinyin=False, ahead=260
                )
            except Exception:
                lit_score, lit_fuzzy = 0, 0.0
            if lit_score >= 32 and lit_fuzzy >= 0.55:
                return
            query = (full_text or "").strip()[-240:]
        if (now - self._last_semantic_at) < 0.7 or self._semantic_busy:
            return
        self._last_semantic_at = now
        self._semantic_busy = True
        gen = self._semantic_generation
        asyncio.create_task(self._run_semantic_fallback(query, old_pos, old_cue, source, gen))

    def _schedule_seek_task(self, coro):
        return asyncio.create_task(coro)

    async def _run_semantic_fallback(self, query: str, old_pos: int, old_cue: int, source: str, gen: int) -> None:
        try:
            try:
                matches = await asyncio.to_thread(self.semantic.match, query, self.script, 12, self.script_language)
            except TypeError:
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
        # 语义兜底只负责“原地改口后往前后跟 1 句左右”，不做远距离瞬移：
        # 远跳必须靠字面/关键词锚点或手动跳过，避免把 20% 处与 70% 处相似的句子误判为跳稿。
        is_zh = self.script_language == "zh"
        if self._scene_mode() == "recite":
            # 背诵模式语义兜底最多只允许顺移到紧邻下一句，杜绝因后文主题相似而跨段远跳
            max_steps = 1
            max_chars = 120
        else:
            max_steps = 6 if is_zh else 3
            max_chars = 240 if is_zh else 280
        for step in range(1, max_steps + 1):
            idx = old_cue + step
            if idx >= len(self.script.cues):
                break
            cue = self.script.cues[idx]
            if cue.char_start - old_pos <= 0 or cue.char_start - old_pos > max_chars:
                continue
            if meta_re.search(cue.text or ""):
                continue
            score = scores.get(idx, 0.0)
            if is_zh:
                need = threshold + 0.025 * (step - 1)
                if score < need:
                    continue
                if step == 1:
                    if score < cur_best - 0.02:
                        continue
                elif score < cur_best:
                    continue
            else:
                # 英文/多语言向量：要求更高置信 + 明显优于当前已讲区域，且同一时间只允许前移 1 句更稳
                need = threshold + 0.06 + 0.03 * (step - 1)
                if score < need:
                    continue
                if score < cur_best:
                    continue
                if step > 1 and score < max(threshold + 0.12, cur_best + 0.05):
                    # 跨多句（漏一大块）必须显著更像、置信更高，否则优先选择最近的下一句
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
        # 一旦用户开口推进正文，立即结束小爱对话保护期与等待窗口，恢复正常卡顿守护
        if self.command_grace_until > now:
            self.command_grace_until = 0.0
        if self.wake_armed_until > now:
            self.wake_armed_until = 0.0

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
            hint_mode = self.config.get("hint_mode", "resume_stop")
            recite_mode = self._scene_mode() == "recite"
            keep_fixed_reading = (not recite_mode) and hint_mode == "fixed"
            ev = self._add_event(
                "resume",
                "恢复讲述 · 固定提示读完" if keep_fixed_reading else ("恢复背诵 · 耳语收起" if recite_mode else "恢复讲述 · 耳语收起"),
                (
                    f"停顿 {total_stall_ms / 1000:.1f} 秒后接上，固定字数提示会继续读完"
                    if keep_fixed_reading
                    else (
                        f"停顿 {total_stall_ms / 1000:.1f} 秒后接上，继续按记忆往下背"
                        if recite_mode
                        else f"停顿 {total_stall_ms / 1000:.1f} 秒后接上，提词用了 {inferred_resume_ms / 1000:.1f} 秒"
                    )
                ),
                cue_index=res.cue_index,
            )
            await self._emit({
                "type": "resume",
                "had_whisper": True,
                "hint_mode": "recite" if recite_mode else hint_mode,
                "scene_mode": self._scene_mode(),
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
        self._self_test_on_progress(res, now, had_whisper)
        if res.finished:
            self._training_finalize()
        # 滑动前瞻预合成：趁讲者平稳讲述时在后台预合成下 1–2 句，卡壳时直接命中缓存
        if not res.finished:
            self._schedule_lookahead(cue_index=res.cue_index)

        auto_event = None
        if res.jump == "skip":
            self.stats["jump_count"] += 1
            auto_event = self._add_event("skip", "自动跳稿 · 已重新对齐", f"跟到了第 {res.cue_index + 1} 句")
        elif res.jump == "restart":
            self.stats["restart_count"] += 1
            auto_event = self._add_event("restart", "识别到重讲 · 已回到句首", f"第 {res.cue_index + 1} 句")

        self.last_progress_at = now
        self.excursion_start = now
        self.last_substantive_voice_at = max(self.last_substantive_voice_at, now - 0.15)
        # 语速估计（规范化字符/秒）：用于“语速自适应提示长度”
        if res.delta > 0:
            elapsed_rate = now - self._last_rate_at if self._last_rate_at is not None else 0.5
            if elapsed_rate > 0.15:
                inst_rate = max(0.5, min(30.0, float(res.delta) / elapsed_rate))
                self._speech_rate_ema = (
                    inst_rate if self._speech_rate_ema is None
                    else (0.80 * self._speech_rate_ema + 0.20 * inst_rate)
                )
            self._last_rate_at = now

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
            "self_test": self._self_test_snapshot_or_none(),
            "at": int(time.time() * 1000),
        })
        if auto_unhold or res.finished or res.jump in ("skip", "restart"):
            await self.send_state()
        if res.finished:
            self._maybe_trigger_recite_score()

    # ------------------------------------------------------------------ 卡顿检测与耳语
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
        coach_recite = self._recite_coach_active()
        threshold = float(self.config["threshold"])
        if self.whispered_in_excursion and self.last_whisper_time and (now - self.last_whisper_time) < 6.0:
            return "whispering"
        if self._scene_mode() == "recite" and self._recite_reminder_mode() == "active":
            # 主动提醒不自动倒计时催提示，界面保持“聆听中”，只有唤醒指令才触发耳语。
            return "speaking" if vad_active else "tracking"
        if coach_recite and getattr(self, "_coach_hesitating", False):
            # 犹豫延长保护中：界面显示“思考回忆中”，避免用户以为系统即将报答案
            return "thinking"
        if no_prog >= threshold * 0.55:
            if vad_active:
                return "adjusting"
            return "stalling"
        if no_prog < 0.6 or vad_active:
            return "speaking"
        return "tracking"

    def _schedule_whisper(self, now: float, no_prog: float, manual: bool = False) -> None:
        threshold = float(self.config["threshold"])
        cue_index = self.script.cue_index_at(self.aligner.pos)
        anchor_pos = self.aligner.pos
        anchor_progress_t = max(self.last_progress_at, float(getattr(self, "command_grace_until", 0.0) or 0.0))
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
            manual=manual,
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
        if next_cue and (self.script.cue_progress_at(anchor_pos) >= 0.86 or len(normalize_for_script(remaining, self.script.language)) <= 3):
            return next_cue.index, (next_cue.text.strip() or next_cue.text)
        return cue.index, (remaining.strip() or cue.text.strip())

    def _fixed_hint_text(self, trigger_cue: int, anchor_pos: int, limit: int,
                             cross_cue: bool = True, offset: int = 0) -> tuple[int, str]:
        """从当前卡住的位置起，按原稿顺序取满 N 个单位（不够时可跨到下一句续取）；
        给定 offset 时从第 offset 个单位开始取，用于“卡顿逐词提示”逐步推进。"""
        target_idx, base = self._resolve_target_local(trigger_cue, anchor_pos)
        combined = (base or "").strip()
        next_idx = target_idx + 1
        need_units = int(limit) + max(0, int(offset))
        if cross_cue:
            while count_fixed_units(combined) < need_units and next_idx < len(self.script.cues):
                nxt = (self.script.cues[next_idx].text or "").strip()
                if nxt:
                    sep = " " if (combined and combined[-1].isascii() and combined[-1].isalnum()
                                  and nxt[0].isascii() and nxt[0].isalnum()) else ""
                    combined = combined + sep + nxt
                next_idx += 1
        if offset and offset > 0:
            out = slice_fixed_units(combined, offset, limit)
            if out:
                return target_idx, out
        return target_idx, truncate_fixed_hint(combined, limit)

    def _adaptive_hint_units(self, base_chars: int) -> int:
        """按讲者最近语速自适应提示长度：快语速多提示一点、慢语速少提示一点。"""
        nominal = NOMINAL_RATE_ZH if self.script_language == "zh" else NOMINAL_RATE_EN
        rate = self._speech_rate_ema if self._speech_rate_ema else nominal
        factor = max(0.60, min(1.40, float(rate) / float(nominal)))
        units = int(round(max(1, int(base_chars)) * factor))
        return max(MIN_HINT_CHARS, min(MAX_HINT_CHARS, units))

    def _recite_hint_text(self, trigger_cue: int, anchor_pos: int, repeat_limit: int = 2):
        """背诵提示入口：coach 走四级脚手架；legacy 走经典首字阶梯。统一返回 7 元组。"""
        if not self._recite_coach_active():
            out = self._recite_hint_text_legacy(trigger_cue, anchor_pos, min(3, int(repeat_limit or DEFAULT_REPEATS_PER_CUE)))
            self._last_hint_dep_level = {1: 2, 2: 3, 3: 4}.get(int(out[3]), 2)
            return out

        levels = plan_coach_levels(repeat_limit)
        count = int(self.cue_whisper_count) if self.whispered_in_excursion else 0
        key = levels[min(count, len(levels) - 1)]
        stage_num, label, dep_level = COACH_STAGE_META[key]
        self._last_hint_dep_level = dep_level
        attempt = min(len(levels), count + 1)
        max_attempts = len(levels)

        if key == "semantic":
            target_idx, _base = self._resolve_target_local(trigger_cue, anchor_pos)
            if not self.script.cues:
                return 0, "", 0, stage_num, label, attempt, max_attempts
            target_idx = max(0, min(len(self.script.cues) - 1, int(target_idx)))
            sem = (self._semantic_cues.get(target_idx) or "").strip()
            if not sem:
                t_cue = self.script.cues[target_idx].text
                p_txt = self.script.cues[target_idx - 1].text if target_idx > 0 else ""
                n_txt = self.script.cues[target_idx + 1].text if target_idx + 1 < len(self.script.cues) else ""
                sem = role_based_cue(t_cue, p_txt, n_txt, index=target_idx, total=len(self.script.cues))
            return target_idx, sem, count_fixed_units(sem), stage_num, label, attempt, max_attempts

        units_map = {"first": RECITE_FIRST_UNITS, "more": RECITE_SECOND_UNITS, "full": RECITE_FULL_UNITS}
        units = units_map.get(key, RECITE_FULL_UNITS)
        target_idx, text = self._fixed_hint_text(trigger_cue, anchor_pos, units, cross_cue=False)
        if not text:
            target_idx, text = self._resolve_target_local(trigger_cue, anchor_pos)
        hint_units = count_fixed_units(text) if key == "full" else units
        return target_idx, text, hint_units, stage_num, label, attempt, max_attempts

    def _recite_hint_text_legacy(self, trigger_cue: int, anchor_pos: int, repeat_limit: int = 2):
        """经典背诵助记：同一处卡顿按“首字引子 → 补充更多 → 完整句”逐级放宽提示。
        默认最多提醒 2 次时：首 3 字/词 → 完整句；设置 3 次时：3 → 8 → 完整句。
        """
        repeat_limit = max(1, min(3, int(repeat_limit or DEFAULT_REPEATS_PER_CUE)))
        count = int(self.cue_whisper_count) if self.whispered_in_excursion else 0
        attempt = min(repeat_limit, count + 1)
        if repeat_limit <= 1:
            units: Optional[int] = None
            stage, label = 3, "完整句"
        elif count == 0:
            units = RECITE_FIRST_UNITS
            stage, label = 1, "首字引子"
        elif count == 1 and repeat_limit >= 3:
            units = RECITE_SECOND_UNITS
            stage, label = 2, "补充更多"
        else:
            units = None
            stage, label = 3, "完整句"
        limit = RECITE_FULL_UNITS if units is None else units
        target_idx, text = self._fixed_hint_text(trigger_cue, anchor_pos, limit, cross_cue=False)
        if not text:
            target_idx, text = self._resolve_target_local(trigger_cue, anchor_pos)
        hint_units = units if units is not None else count_fixed_units(text)
        return target_idx, text, hint_units, stage, label, attempt, repeat_limit

    async def _generate_whisper(self, gen: int, anchor_pos: int, anchor_progress_t: float,
                                threshold_at_trigger: float, trigger_cue: int,
                                triggered_at: float, triggered_wall: int,
                                due_at: Optional[float] = None,
                                is_repeat: bool = False,
                                manual: bool = False) -> None:
        t0 = time.perf_counter()
        cfg = dict(self.config)
        speed = int(cfg["speed"])
        scene_mode = self._scene_mode()
        recite_mode = scene_mode == "recite"
        hint_mode = "recite" if recite_mode else str(cfg.get("hint_mode") or "resume_stop")
        # 显式选择「提词大脑·灵魂搭档」后不再被场景或直提/自测阶梯静默切回原句（背诵模式同样由搭档接管）
        brain_active = str(cfg.get("llm_mode") or "") == "brain"
        direct_mode = (not brain_active) and (recite_mode or hint_mode in SCRIPT_DIRECT_MODES)
        condensed_active = (
            not direct_mode
            and not brain_active
            and scene_mode != "recite"
            and str(cfg.get("llm_mode") or "") == "condensed"
        )
        st_plan: Optional[dict[str, Any]] = None
        if (self._self_test_active() and not recite_mode and not brain_active
                and hint_mode not in SCRIPT_DIRECT_MODES and bool(cfg.get("self_test_ladder", True))):
            try:
                st_plan = self._self_test_hint_plan(trigger_cue, anchor_pos, is_repeat)
            except Exception:
                st_plan = None
            if st_plan and st_plan.get("brain"):
                brain_active = True
                direct_mode = False
                st_plan = None
            elif st_plan and st_plan.get("text"):
                direct_text = st_plan["text"]
                direct_mode = True
        brain_label = ""
        brain_kind = ""
        brain_note = ""
        brain_llm_flag = False
        hint: Optional[Hint] = None
        hint_units: Optional[int] = None
        recite_stage: Optional[int] = None
        recite_label = ""
        recite_attempt: Optional[int] = None
        recite_max_attempts: Optional[int] = None
        recite_dep_level = 0
        if recite_mode and not brain_active:
            target_idx, direct_text, hint_units, recite_stage, recite_label, recite_attempt, recite_max_attempts = (
                self._recite_hint_text(trigger_cue, anchor_pos, int(cfg.get("repeat_limit") or DEFAULT_REPEATS_PER_CUE))
            )
            recite_dep_level = int(self._last_hint_dep_level or 0)
        elif brain_active:
            # 大脑模式接管核心提词：不受固定字数/逐词等直提模式限制
            target_idx, direct_text = self._resolve_target_local(trigger_cue, anchor_pos)
            hint_units = None
        elif hint_mode == "fixed":
            hint_units = int(cfg.get("hint_chars") or 16)
            target_idx, direct_text = self._fixed_hint_text(trigger_cue, anchor_pos, hint_units)
        elif hint_mode == "next_words":
            # 只提示接下来 N 个词/字（不跨到下一句，随讲停止）
            hint_units = int(cfg.get("hint_chars") or 16)
            target_idx, direct_text = self._fixed_hint_text(trigger_cue, anchor_pos, hint_units, cross_cue=False)
        elif hint_mode == "word_by_word":
            # 卡顿逐词提示：同一次停顿内重复提醒时向后推进，不反复念同一个词
            hint_units = WORD_BY_WORD_CHUNK
            offset = (self.cue_whisper_count if self.whispered_in_excursion else 0) * WORD_BY_WORD_CHUNK
            target_idx, direct_text = self._fixed_hint_text(
                trigger_cue, anchor_pos, hint_units, cross_cue=True, offset=offset
            )
        elif hint_mode == "adaptive":
            # 语速自适应提示长度：按讲者最近语速动态决定提示多少个单位
            hint_units = self._adaptive_hint_units(int(cfg.get("hint_chars") or 16))
            target_idx, direct_text = self._fixed_hint_text(trigger_cue, anchor_pos, hint_units)
        else:
            target_idx, direct_text = self._resolve_target_local(trigger_cue, anchor_pos)
        if st_plan and st_plan.get("text"):
            direct_text = st_plan["text"]
            direct_mode = True
        if not direct_text:
            direct_text = (self.script.cues[trigger_cue].text or "").strip()
        direct_voice = self._voice_for_text(direct_text)
        voice = direct_voice
        tts_wait = self._tts_wait_for(direct_voice)
        final_voice = direct_voice
        audio_path = None
        tts_ms = 0
        tts_cached = False
        parallel_used = False

        can_parallel = False
        if settings.llm_parallel and not direct_mode and not condensed_active and not brain_active and cfg["llm_mode"] != "script":
            supports = getattr(self.tts, "supports_speculative", None)
            if callable(supports):
                try:
                    can_parallel = bool(supports(direct_voice))
                except Exception:
                    can_parallel = False

        if can_parallel:
            parallel_used = True
            direct_was_cached = bool(getattr(self.tts, "is_cached", lambda *a: False)(direct_text, direct_voice, speed))
            # 1) 立刻在保底声道合成原句（若已被滑动前瞻预合成，立刻命中磁盘缓存）
            fallback_task = asyncio.create_task(
                self.tts.ensure_async(direct_text, direct_voice, speed, timeout=tts_wait, priority=0, lane="spec")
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
                # LLM 在预算内返回了不同改写：按改写句语言选音色，在主声道合成；超时退回已就绪原句
                voice = self._voice_for_text(hint.text)
                hint_wait = self._tts_wait_for(voice)
                hint_was_cached = bool(getattr(self.tts, "is_cached", lambda *a: False)(hint.text, voice, speed))
                ts = time.perf_counter()
                try:
                    audio_path = await self.tts.ensure_async(
                        hint.text, voice, speed, timeout=min(hint_wait, 0.70), priority=0, lane="main"
                    )
                except Exception:
                    audio_path = None
                tts_ms = int((time.perf_counter() - ts) * 1000)
                if audio_path is None:
                    audio_path = await fallback_task
                    tts_cached = bool(audio_path and direct_was_cached)
                    final_voice = direct_voice
                    hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                                fallback_reason="改写语音未在预算内合成，已播原句保底",
                                target_cue=target_idx, latency_ms=hint.latency_ms)
                else:
                    tts_cached = bool(hint_was_cached)
                    final_voice = voice
            else:
                # LLM 没返回 / 返回的就是原句 → 直接用保底声道音频
                ts = time.perf_counter()
                try:
                    audio_path = await fallback_task
                except Exception:
                    audio_path = None
                tts_ms = int((time.perf_counter() - ts) * 1000)
                tts_cached = bool(audio_path and direct_was_cached)
                final_voice = direct_voice
                if hint is None:
                    hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                                fallback_reason="使用原句保底", target_cue=target_idx)
                else:
                    hint.text = direct_text
        else:
            if direct_mode:
                # 直接截取原稿的提示模式（固定字数 / 接下来 N 词 / 逐词 / 语速自适应）：
                # 不经过大模型，保证长度准确、出声更快
                hint = Hint(
                    text=direct_text,
                    provider=("self-test" if st_plan else "script"),
                    model="",
                    latency_ms=0,
                    grounded=True,
                    fallback=False,
                    fallback_reason="",
                    target_cue=target_idx,
                )
            elif brain_active:
                # 提词大脑：预生成搭档提词卡 + 现场状态路由，零模型同步等待；未命中预合成时 TTS 立即补合
                self._ensure_brain_prepare()
                stall_now = max(0.0, self._now() - anchor_progress_t)
                try:
                    choice, bcard = self._brain_choice_for(
                        trigger_cue, target_idx, anchor_pos,
                        stall_seconds=stall_now, is_repeat=is_repeat, manual=manual,
                    )
                    model_name = ""
                    model_fn = getattr(self.llm, "brain_model_for", None)
                    if callable(model_fn):
                        try:
                            model_name = str(model_fn(self.script) or "")
                        except Exception:
                            model_name = ""
                    hint = Hint(
                        text=choice.text,
                        provider="brain",
                        model=model_name if bcard.enriched else "",
                        latency_ms=0,
                        grounded=True,
                        fallback=bool(choice.fallback),
                        fallback_reason=str(choice.fallback_reason or ""),
                        target_cue=choice.target_cue,
                    )
                    brain_label = choice.label + ("" if bcard.enriched else "（要点）")
                    brain_kind = choice.kind
                    brain_note = choice.note
                    brain_llm_flag = bool(bcard.enriched)
                    target_idx = choice.target_cue
                    if recite_mode:
                        # 背诵场景计入独立性评分：画面/思路线索视为线索级，口语接话/后半句接应视为接话级
                        kind_dep = {
                            "image": 2, "bridge": 2, "core_idea": 2, "inspire": 2,
                            "next_bridge": 2, "catch_up": 2,
                            "paraphrase": 3, "landing": 3, "rescue": 3,
                            "fallback_script": 4,
                        }
                        recite_dep_level = kind_dep.get(choice.kind, 2)
                        recite_label = brain_label
                        recite_stage = recite_dep_level
                        max_att = max(1, int(cfg.get("repeat_limit") or 3))
                        cur_cnt = int(self.cue_whisper_count) if self.whispered_in_excursion else 0
                        recite_attempt = min(max_att, cur_cnt + 1)
                        recite_max_attempts = max_att
                except Exception as exc:
                    hint = Hint(text=direct_text, provider="script-fallback", fallback=True,
                                fallback_reason=f"搭档提示异常，已用原句保底：{exc}", target_cue=target_idx)
                    brain_label = "原句保底"
                    brain_note = str(exc)
            elif condensed_active:
                # 精炼关键词模式：开讲前已按段落/句子由大模型预生成并校验，
                # 卡顿时直接查缓存，不现场等待模型；尚未生成的部分先用原句保底。
                condensed_text = self._condensed_hint_text(target_idx, pos=anchor_pos)
                if condensed_text:
                    model_name = ""
                    model_fn = getattr(self.llm, "condensed_model_for", None)
                    if callable(model_fn):
                        try:
                            model_name = str(model_fn(self.script) or "")
                        except Exception:
                            model_name = ""
                    hint = Hint(
                        text=condensed_text,
                        provider="llm-condensed",
                        model=model_name,
                        latency_ms=0,
                        grounded=True,
                        fallback=False,
                        fallback_reason="",
                        target_cue=target_idx,
                    )
                else:
                    hint = Hint(
                        text=direct_text,
                        provider="script-fallback",
                        fallback=True,
                        fallback_reason="关键词提示未就绪或已讲完，先用原句保底",
                        target_cue=target_idx,
                    )
                    self._ensure_condensed_prepare()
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
            voice = self._voice_for_text(hint.text)
            final_voice = voice
            tts_wait = self._tts_wait_for(voice)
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
        audio_url = self.tts.url_for(hint.text, final_voice, int(cfg["speed"])) if audio_path else None
        audio_key = (self.tts.cache_key(hint.text, final_voice, int(cfg["speed"])) if audio_path else None)

        whisper = {
            "id": "w_" + uuid.uuid4().hex[:10],
            "trigger_cue_index": trigger_cue,
            "cue_index": cue_for_whisper,
            "cue_text": self.script.cues[cue_for_whisper].text,
            "text": hint.text,
            "hint_mode": hint_mode,
            "scene_mode": scene_mode,
            "hint_chars": int(cfg.get("hint_chars") or 16),
            "hint_units": hint_units,
            "recite_stage": recite_stage,
            "recite_label": recite_label,
            "recite_attempt": recite_attempt,
            "recite_max_attempts": recite_max_attempts,
            "adaptive_rate": round(float(self._speech_rate_ema), 2) if (hint_mode == "adaptive" and self._speech_rate_ema) else None,
            "provider": hint.provider,
            "model": hint.model,
            "fallback": hint.fallback,
            "fallback_reason": hint.fallback_reason,
            "grounded": hint.grounded,
            "audio_url": audio_url,
            "audio_key": audio_key,
            "voice": final_voice,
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
            "brain_kind": brain_kind or None,
            "brain_label": brain_label or None,
            "brain_note": brain_note or None,
            "brain_persona": self._brain_persona() if brain_active else None,
            "brain_llm": brain_llm_flag if brain_active else None,
            "ladder_level": (st_plan or {}).get("ladder_level") if st_plan else None,
            "ladder_label": (st_plan or {}).get("label") if st_plan else None,
            "hint_strategy": (st_plan or {}).get("strategy") if st_plan else hint.provider,
            "self_test": bool(self._self_test_active()),
        }

        self.whisper_pending = False
        self.last_whisper = whisper
        self.last_whisper_time = now
        self._training_on_whisper(whisper, st_plan)
        self.last_whisper_cue = cue_for_whisper
        self.cue_whisper_count += 1
        self.whispered_in_excursion = True
        self.excursion_start = anchor_progress_t
        if recite_mode:
            cs_key = max(0, min(len(self.script.cues) - 1, int(target_idx if target_idx is not None else cue_for_whisper)))
            cst = self._recite_cue_stats.setdefault(cs_key, {})
            prev_wc = int(cst.get("whisper_count") or 0)
            cst["whisper_count"] = prev_wc + 1
            if manual:
                cst["manual_hints"] = int(cst.get("manual_hints") or 0) + 1
            if recite_dep_level >= int(cst.get("max_dep_level") or 0):
                cst["max_dep_level"] = recite_dep_level
                cst["max_stage_label"] = recite_label or ""
            if prev_wc == 0 or not cst.get("first_hint_stall_seconds"):
                cst["first_hint_stall_seconds"] = float(stall_seconds)
            cst["max_stall_seconds"] = max(float(cst.get("max_stall_seconds") or 0.0), float(stall_seconds))
            whisper["recite_dep_level"] = recite_dep_level
            whisper["hint_role"] = recite_label or ""

        self.stats["whisper_count"] += 1
        if not is_repeat:
            # 只有同一轮停顿里的首次提词才计入“判定→出声”响应指标
            self.stats["response_ms"].append(decision_ms)
            self.stats["response_ms"] = self.stats["response_ms"][-50:]
            self.stats["lead_ms"].append(int(stall_seconds * 1000))
            self.stats["lead_ms"] = self.stats["lead_ms"][-50:]

        source_label = "Qwen 智能提句" if hint.provider == "llm" else ("原句直提" if hint.provider == "script" else "原句兜底")
        if hint.provider == "self-test" and st_plan:
            source_label = f"脱稿自测 · {st_plan.get('label') or '防依赖阶梯'}"
        if hint.provider == "llm-condensed":
            source_label = "关键词精炼提词"
        if hint.provider == "brain":
            source_label = f"提词大脑 · {brain_label or '搭档提示'}"
        if hint.provider == "script":
            source_label = {
                "fixed": "固定字数直提",
                "next_words": "接下来 N 词直提",
                "word_by_word": "逐词提示",
                "adaptive": "语速自适应直提",
            }.get(hint_mode, "原句直提")
        if recite_mode and hint.provider != "brain":
            source_label = f"背诵提示 · {recite_label or '原句直提'}"
        whisper["source_label"] = source_label
        whisper["manual_hint"] = bool(manual)
        if is_repeat:
            if recite_mode and hint.provider != "brain":
                ev = self._add_event(
                    "whisper", f"背诵再提醒 · 第 {cue_for_whisper + 1} 句",
                    f"仍没接上，停顿 {stall_seconds:.1f} 秒，{recite_label}（第 {recite_attempt}/{recite_max_attempts} 次）· {source_label}",
                    text=hint.text,
                )
            elif hint.provider == "brain":
                ev = self._add_event(
                    "whisper", f"搭档再提醒 · {brain_label or '提示'} · 第 {cue_for_whisper + 1} 句",
                    f"停顿 {stall_seconds:.1f} 秒，{brain_note or source_label} · {decision_ms}ms 出声",
                    text=hint.text,
                )
            else:
                ev = self._add_event(
                    "whisper", f"耳语再提醒 · 第 {cue_for_whisper + 1} 句",
                    f"仍没接上，停顿 {stall_seconds:.1f} 秒，{decision_ms}ms 内再次轻声提醒 · {source_label}",
                    text=hint.text,
                )
        else:
            if recite_mode and hint.provider != "brain":
                ev = self._add_event(
                    "whisper", f"背诵提醒 · 第 {cue_for_whisper + 1} 句",
                    f"停顿 {stall_seconds:.1f} 秒，{recite_label}（第 {recite_attempt}/{recite_max_attempts} 次）· {source_label}",
                    text=hint.text,
                )
            elif hint.provider == "brain":
                ev = self._add_event(
                    "whisper", f"搭档提示 · {brain_label or '提词大脑'} · 第 {cue_for_whisper + 1} 句",
                    f"停顿 {stall_seconds:.1f} 秒，{brain_note or '搭档在耳边点拨思路'} · {decision_ms}ms 出声",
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
        try:
            self._training_finalize(force_all=True)
        except Exception:
            pass
        self.closed = True
        try:
            if self._kws is not None:
                self._kws.close()
                self._kws = None
        except Exception:
            pass
        self.whisper_generation += 1
        self.whisper_pending = False
        self._cancel_condensed_prepare()
        self._cancel_brain_prepare()
        if self._semantic_cues_task is not None:
            self._semantic_cues_task.cancel()
            self._semantic_cues_task = None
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
        # VAD 在本轮从未命中（时间戳仍是重置时的 now-100）：不凭静音收句，
        # 交给流式引擎端点或后续真实语音活动判断，避免英文句首被过早截断。
        if (now - self.last_vad_activity) >= 90.0:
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
        if self.asr_lang == "bilingual":
            # 双语/英文稿的流式 partial 刷新粒度更粗（约 0.5s），静音收句窗口适当放大，
            # 给半句一个自然完成的机会，避免在英文逗号停顿处被拦腰截断。
            silence_needed = max(silence_needed, 0.9)
        if (now - self.last_vad_activity) < silence_needed:
            return
        # 识别文本仍在持续刷新时，说明说话还在继续（VAD 对英文/轻声可能漏检），
        # 不能仅凭 VAD 静音把一句话中途截断；文本停更超过静音窗口才收句。
        if self._last_asr_change_at <= 0.0 or (now - self._last_asr_change_at) < silence_needed:
            return
        final_text = self.partial.strip()
        await self._finalize_utterance(final_text)

    async def _finalize_standby_if_quiet(self, now: float) -> None:
        """语音待机中说话停顿超过静音窗口时主动用离线 Paraformer 收句，避免苦等流式端点。
        若已识别出完整唤醒词（小爱同学 / 爱同学 / 菜同学 / 赖同学），缩短静音等待窗口以更快应答。"""
        if not self._is_standby_listening():
            return
        stream_text = self.partial.strip()
        if self._utt_audio_len < 6400 and not stream_text:
            return
        bare_wake_ready = False
        if stream_text:
            stripped = _strip_wake_prefix(stream_text, anywhere=True)
            if stripped and len(stripped[0]) >= 3 and not stripped[1]:
                bare_wake_ready = True
        vad_wait = 0.30 if bare_wake_ready else 0.55
        asr_wait = 0.25 if bare_wake_ready else 0.45
        if (now - self.last_vad_activity) < vad_wait:
            return
        if self._last_asr_change_at > 0.0 and (now - self._last_asr_change_at) < asr_wait:
            return
        refined = await self._offline_refined_text(stream_text)
        for candidate in (refined, stream_text):
            if candidate and await self._try_voice_assistant(candidate, allow_bare=True, now=now, anywhere=True):
                self.partial = ""
                self._reset_utt_buffers(reset_stream=True)
                return
        self.partial = ""
        self._reset_utt_buffers(reset_stream=True)

    async def _tick(self) -> None:
        now = self._now()
        if self._is_standby_listening():
            await self._finalize_standby_if_quiet(now)
        elif self.started and not self.paused and not self.finished:
            await self._finalize_if_quiet(now)
        vad_active = self._vad_active(now) if (self.started and not self.paused and not self.finished) else False
        if self.started and not self.paused and not self.finished:
            cmd_grace = float(getattr(self, "command_grace_until", 0.0) or 0.0)
            wake_window = float(getattr(self, "wake_armed_until", 0.0) or 0.0)
            grace_until = max(cmd_grace, wake_window)
            grace_active = now < grace_until
            if grace_until and not grace_active and self.last_progress_at < grace_until:
                # 保护期结束：把卡顿计时起点顺延到保护期终点，再开始累计
                self.last_progress_at = grace_until
                self.excursion_start = max(self.excursion_start, grace_until)
            anchor_progress_t = max(self.last_progress_at, grace_until) if grace_until else self.last_progress_at
            no_prog = 0.0 if grace_active else max(0.0, now - anchor_progress_t)
            quiet_for = now - max(self.last_substantive_voice_at, grace_until if grace_until else -1e9)
            coach_recite = self._recite_coach_active()
            threshold = float(self.config["threshold"])
            auto_reminder = not (
                self._scene_mode() == "recite" and self._recite_reminder_mode() == "active"
            )
            # 犹豫词保护：用户说“嗯/那个/让我想想”时大脑正在主动提取记忆，延长保护不打断
            hesitating_now = bool((now - self._last_filler_at) <= 1.1 or has_hesitation(self.partial))
            hesitation_protect = bool(coach_recite and auto_reminder and hesitating_now and no_prog < threshold + 2.8)
            self._coach_hesitating = hesitation_protect
            can_trigger = (
                auto_reminder
                and self.config["whisper_enabled"]
                and not self.holding
                and not self.whisper_pending
                and self.started
                and not self.paused
                and not self.finished
                and not grace_active
                and not hesitation_protect
                and now >= float(getattr(self, "_st_teacher_close_grace_until", 0.0) or 0.0)
                and self.aligner.pos < self.script.total_chars
            )
            trigger_th = float(self.config.get("self_test_stall_threshold") or threshold) if self._self_test_active() else threshold
            if can_trigger and no_prog >= trigger_th:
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
                st_info = None
                st_semantic_ok = False
                if self._self_test_active():
                    anchor_no_prog = max(0.0, now - max(self.last_progress_at, float(getattr(self, "command_grace_until", 0.0) or 0.0)))
                    st_info = self._st_eval_semantic(now, anchor_no_prog)
                    # 三信号语义卡壳：水词填充或绕圈重复时，即使还没静音（还在说“那个/就是”）也可触发，不被 voice_quiet 挡住
                    st_semantic_ok = bool(st_info.get("semantic_stall")) and st_info.get("no_progress_s", 0.0) >= max(0.75, trigger_th * 0.6)
                if repeat_ok and (voice_quiet or voice_capped or st_semantic_ok):
                    if self._self_test_active():
                        self._st_ensure_open_stall(now, st_info)
                    self._schedule_whisper(now, no_prog)
        else:
            no_prog = 0.0
            self._coach_hesitating = False
            threshold = float(self.config["threshold"])

        await self._periodic_tech_observe(now, no_prog, vad_active)
        status = self._compute_status(now, no_prog, vad_active)
        elapsed = (now - self.started_at) if (self.started and self.started_at is not None) else 0.0
        hold_seconds = (now - self.hold_started_at) if (self.holding and self.hold_started_at is not None) else 0.0
        # 每 ~1 秒采样一次本进程 CPU 占用，供延迟看板显示
        if self._psutil_proc is not None and (now - self._cpu_sample_at) >= 1.0:
            try:
                self.stats["cpu_percent"] = round(float(self._psutil_proc.cpu_percent(interval=None)), 1)
            except Exception:
                self._psutil_proc = None
            self._cpu_sample_at = now
        await self._emit({
            "type": "tick",
            "t": round(now, 3),
            "stall_seconds": round(no_prog, 2),
            "threshold": float(threshold),
            "vad": bool(vad_active),
            "status": status,
            "whisper_pending": self.whisper_pending,
            "elapsed_seconds": round(elapsed, 1),
            "hold_seconds": round(hold_seconds, 1),
            "ready_for_prompt": bool(self.whispered_in_excursion),
            "perf": {
                "last_asr_ms": self.stats["asr_ms"][-1] if self.stats["asr_ms"] else None,
                "last_align_ms": self.stats["align_ms"][-1] if self.stats.get("align_ms") else None,
                "last_play_ms": self.stats["play_ms"][-1] if self.stats.get("play_ms") else None,
                "cpu_percent": self.stats.get("cpu_percent"),
                "alt_decodes": int(self.stats.get("alt_decodes", 0)),
                "phonetic_matches": int(self.stats.get("phonetic_matches", 0)),
            },
        })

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
            "last_align_ms": st["align_ms"][-1] if st.get("align_ms") else None,
            "avg_align_ms": avg(st.get("align_ms") or []),
            "last_e2e_ms": st["e2e_ms"][-1] if st.get("e2e_ms") else None,
            "avg_e2e_ms": avg(st.get("e2e_ms") or []),
            "last_play_ms": st["play_ms"][-1] if st.get("play_ms") else None,
            "avg_play_ms": avg(st.get("play_ms") or []),
            "cpu_percent": st.get("cpu_percent"),
            "alt_decodes": int(st.get("alt_decodes", 0)),
            "phonetic_matches": int(st.get("phonetic_matches", 0)),
            "speaker_borderline": int(st.get("speaker_borderline", 0)),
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
            "kws_hits": int(st.get("kws_hits", 0)),
            "kws_dedup_skipped": int(st.get("kws_dedup_skipped", 0)),
            "kws": (self._kws.status() if self._kws is not None else {
                "available": False, "enabled": bool(self.config.get("kws_enabled", True)), "loaded": False,
            }),
            "overlap_guard": {
                "enabled": bool(self.config.get("overlap_guard_enabled", True)),
                "events": int(st.get("overlap_guard_events", 0)),
                "last": self._overlap_last_info,
            },
            "stall_fusion": {
                "enabled": bool(self.config.get("stall_fusion_enabled", True)),
                "hits": int(st.get("fusion_stall_hits", 0)),
                "last_s_stall": (self._last_fusion_info or {}).get("s_stall") if self._last_fusion_info else None,
                "s_stall": (self._last_fusion_info or {}).get("s_stall", 0.0) if self._last_fusion_info else 0.0,
                "p_hesitate": (self._last_fusion_info or {}).get("p_hesitate", 0.0) if self._last_fusion_info else 0.0,
                "rho_filler": (self._last_fusion_info or {}).get("rho_filler", 0.0) if self._last_fusion_info else 0.0,
                "model_kind": (self._last_fusion_info or {}).get("model_kind", "heuristic") if self._last_fusion_info else "heuristic",
            },
        }

    async def send_state(self) -> None:
        now = self._now()
        pos = self.aligner.pos
        cue_index = self.script.cue_index_at(pos)
        state = {
            "type": "session_state",
            "session_id": self.id,
            "round_started_at": self.started_at,
            "script_id": self.script.id,
            "language": self.script_language,
            "asr_lang": self.asr_lang,
            "scene_mode": self._scene_mode(),
            "started": self.started,
            "paused": self.paused,
            "voice_standby": self.voice_standby,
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
            "cues": self._public_cues(),
            "self_test": self._self_test_snapshot_or_none(),
            "heard": self._heard_text(),
            "partial": self.partial,
            # 只有仍处于“卡顿等接话”的这次停顿里才把上一句耳语视为有效显示；
            # 一旦讲者重新开口 / 跳稿 / 重来，旧耳语立即失效，避免状态同步把它复活。
            "last_whisper": self.last_whisper if self.whispered_in_excursion else None,
            "whisper_pending": self.whisper_pending,
            "brain_status": self._brain_status_snapshot(),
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
            "language": self.script_language,
            "asr_lang": self.asr_lang,
            "scene_mode": self._scene_mode(),
            "started": False,
            "paused": False,
            "voice_standby": False,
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
            "cues": self._public_cues(),
            "self_test": self._self_test_snapshot_or_none(),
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
            "at": int(time.time() * 1000),
        }

    @staticmethod
    def _has_loop() -> bool:
        try:
            asyncio.get_running_loop()
            return True
        except RuntimeError:
            return False

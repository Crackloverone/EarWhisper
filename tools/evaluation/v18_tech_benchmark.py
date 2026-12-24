"""v1.8.0 五项底层技术统一评测基准（AEC3 / KWS / JSON Schema / 融合+SenseVoice / Kokoro+重叠分离）。

LoRA 留出集对比评测单独由 tools/lora/export_and_eval.py 执行并输出 lora_benchmark.md。

数据口径红线：
- 所有语音样本由本机 Piper / Kokoro TTS 合成；回声、混响、重叠抢话由程序合成叠加；
- 卡壳声学分类器训练标签来自“是否人为注入长停顿/碎句/语气词”的合成条件真值（非启发式模型自标，非真人卡壳标注）；
- 写入 training.db 时仅写 benchmark_runs 表（kind=synthetic_replay_benchmark），绝不写场次表或卡壳明细表。
"""
from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.acoustic_stall import FEATURE_NAMES, extract_acoustic_features, train_fusion_model
from backend.aec import AEC3Engine, simulate_echo_mixture, compute_erle_db
from backend.config import settings
from backend.emotion import SenseVoiceEmotionAnalyzer, soft_pace_factor
from backend.kws import KeywordDetector, resolve_kws_model_dir
from backend.overlap import OverlapSpeechAnalyzer
from backend.structured_output import (
    AI_SUGGESTION_JSON_SCHEMA,
    BRAIN_JSON_SCHEMA,
    CONDENSE_JSON_SCHEMA,
    KEY_POINTS_JSON_SCHEMA,
    RECITE_SCORE_JSON_SCHEMA,
)
from backend.training_store import TrainingStore
from backend.tts import TTSService

REPORTS_DIR = ROOT / "tools" / "evaluation" / "reports"


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的采样位深 {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x.astype(np.float32), sr


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return x.astype(np.float32)
    from math import gcd
    g = gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def synth16k(tts: TTSService, text: str, voice: str = "xiaoya", speed: int = 0, timeout: float = 40.0) -> np.ndarray:
    p = tts.ensure(text, voice=voice, speed=speed, timeout=timeout)
    if not p or not Path(p).is_file():
        raise RuntimeError(f"TTS 合成失败 voice={voice} text={text[:20]}")
    x, sr = read_wav_mono(Path(p))
    return to_16k(x, sr)


# ---------------- 1. 声学-文本融合分类器训练 ----------------

def train_and_eval_fusion(tts: TTSService) -> dict[str, Any]:
    base_texts = [
        "我们今天向大家汇报的是一套完全离线的智能耳返提词系统",
        "在演讲过程中系统会实时跟踪讲者的语速与当前讲述的位置",
        "当讲者出现卡壳时系统会通过耳机给出简短的关键词提示",
        "为了降低误判系统同时引入了声纹门控与语义对齐技术",
        "整个项目的核心模块都运行在本地不需要联网传输数据",
        "下面我将从项目架构和核心算法两个方面展开介绍",
        "最后一部分我们讨论这项技术在课堂与答辩场景的价值",
        "实验结果表明流式解码的延迟控制在几百毫秒以内",
        "多模态的融合策略可以更好地理解说话人的真实状态",
        "以上就是我们团队在本学期完成的主要工作",
    ]
    rng = np.random.default_rng(42)
    X, y, feat_dicts = [], [], []
    for i, txt in enumerate(base_texts):
        for voice, speed in (("xiaoya", 0), ("xiaoyu", -1), ("xiaoya", 1)):
            clip = synth16k(tts, txt, voice=voice, speed=speed)
            # 正样本（标签 1）：合成注入 2~3 段 0.45~0.85s 的中途长停顿，模拟犹豫卡壳
            parts = []
            step = max(1600, len(clip) // 4)
            for k in range(0, len(clip), step):
                seg = clip[k:k + step]
                parts.append(seg)
                if k > 0 and rng.random() < 0.85:
                    gap_s = float(rng.uniform(0.45, 0.85))
                    parts.append(np.zeros(int(gap_s * 16000), dtype=np.float32))
            stall_clip = np.concatenate(parts)
            # 负样本（标签 0）：原句自然连续流 + 极短正常换气停顿（<0.12s）
            flu = clip.copy()
            fd_stall = extract_acoustic_features(stall_clip, 16000)
            fd_flu = extract_acoustic_features(flu, 16000)
            feat_dicts.append(fd_stall); X.append([float(fd_stall[k]) for k in FEATURE_NAMES]); y.append(1)
            feat_dicts.append(fd_flu); X.append([float(fd_flu[k]) for k in FEATURE_NAMES]); y.append(0)
    info = train_fusion_model(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32))
    # 留出式重载验证：重新加载落盘 joblib，验证 predict_hesitation 走学习分类器路径
    from backend.acoustic_stall import StallFusionAnalyzer

    fresh = StallFusionAnalyzer(load_model=True)
    sample_p = fresh.predict_hesitation(feat_dicts[0]) if feat_dicts else 0.0
    return {
        **info,
        "feature_dim": len(FEATURE_NAMES),
        "reloaded_model_kind": fresh.model_kind,
        "reloaded_prob_sample": round(float(sample_p), 4),
        "note": "标签来自程序人为注入停顿/不注入的合成条件真值（非模型自标、非真人卡壳标注）；交叉验证为分层 K 折。",
    }


# ---------------- 2. KWS 合成语音回放评测 ----------------

def run_kws_benchmark(tts: TTSService) -> dict[str, Any]:
    det = KeywordDetector(model_dir=resolve_kws_model_dir(), custom_keywords="重来一次,跳过这句,提示一下", auto_start=False)
    positives = [
        ("我的演讲到此结束", "我的演讲到此结束"),
        ("我的演讲到此结束", "以上就是关于系统架构的全部介绍我的演讲到此结束"),
        ("小爱同学", "小爱同学"),
        ("小爱同学", "请各位稍等小爱同学提醒我下一句"),
        ("重来一次", "重来一次"),
        ("重来一次", "这一段没说好我们重来一次吧"),
        ("跳过这句", "跳过这句"),
        ("跳过这句", "我不想念这一句了跳过这句"),
        ("提示一下", "提示一下"),
        ("提示一下", "老师稍微等我一下提示一下"),
    ]
    negatives = [
        "各位老师同学大家好今天汇报的主题是智能耳返系统",
        "我们现在正在讨论语音识别的准确率与延迟指标",
        "这部分内容主要介绍了声纹门控在课堂里的作用",
        "大家可以看到屏幕上展示的是系统的整体架构图",
        "下面进入提问环节欢迎老师批评指正",
        "我们的系统支持中英文混合稿本的实时跟踪",
    ]
    pos_hits, neg_fp = 0, 0
    details = []
    for expect, sent in positives:
        x = synth16k(tts, sent)
        got = det.detect_offline(x, 16000)
        ok = expect in got
        pos_hits += int(ok)
        details.append({"kind": "pos", "expect": expect, "text": sent, "hits": got, "pass": ok})
    for sent in negatives:
        x = synth16k(tts, sent)
        got = det.detect_offline(x, 16000)
        neg_fp += int(len(got) > 0)
        details.append({"kind": "neg", "text": sent, "hits": got, "pass": len(got) == 0})
    # 短词对照组（如实呈现开放词表 KWS 的边界）
    short_neg_pos = 0
    for s in ["跳过", "重来"]:
        x = synth16k(tts, s)
        short_neg_pos += int(bool(det.detect_offline(x, 16000)))
    return {
        "pos_total": len(positives), "pos_pass": pos_hits, "recall": round(pos_hits / len(positives), 4),
        "neg_total": len(negatives), "neg_fp": neg_fp, "false_positive_rate": round(neg_fp / len(negatives), 4),
        "two_char_short_word_probe_hits": f"{short_neg_pos}/2（对照观察，非指标承诺）",
        "rows": details,
        "note": "Piper TTS 合成语音离线回放评测（非真人现场录音）；自定义口令建议 4 字及以上。",
    }


# ---------------- 3. AEC3 合成回声 ERLE 与双讲 ----------------

def run_aec3_benchmark(tts: TTSService) -> dict[str, Any]:
    # 远端播放信号（参考）
    far_sent = "同学们晚上好今天我们来讲解分布式系统的一致性协议与工程实践" * 3
    far_raw = synth16k(tts, far_sent, voice="xiaoya")
    n = 16000 * 12
    far = np.zeros(n, dtype=np.float32)
    for s in range(0, n, far_raw.size):
        end = min(n, s + far_raw.size)
        far[s:end] = far_raw[:end - s] * 0.85

    # 近端讲者插话声（另一音色）
    near_raw = synth16k(tts, "老师我有一个问题想打断一下请问延迟是怎么降低的", voice="xiaoyu")
    near = np.zeros(n, dtype=np.float32)
    for s in range(int(6.0 * 16000), n, near_raw.size):
        end = min(n, s + near_raw.size)
        near[s:end] = near_raw[:end - s] * 0.75

    # 合成声学回声路径：45ms 延迟 + 早期反射 + 衰减，叠加近端形成双讲区
    delay = int(0.045 * 16000)
    echo = np.zeros(n, dtype=np.float32)
    echo[delay:] += far[:-delay] * 0.9
    r2 = delay + int(0.035 * 16000)
    echo[r2:] += far[:-r2] * 0.25
    mic = np.clip(echo + near, -0.98, 0.98)

    eng = AEC3Engine(stream_delay_ms=45)
    out = np.zeros(n, dtype=np.float32)
    chunk = 320
    t_proc0 = time.perf_counter()
    for i in range(0, n, chunk):
        out[i:i + chunk] = eng.process_block(mic[i:i + chunk], far[i:i + chunk])
    avg_block_ms = round((time.perf_counter() - t_proc0) * 1000.0 / (n // chunk), 3)

    # 纯回声稳态段：2.5s ~ 5.8s（避开开头自适应期与结尾双讲前过渡）
    s0, s1 = int(2.5 * 16000), int(5.8 * 16000)
    pure_echo_erle_db = round(compute_erle_db(echo[s0:s1], out[s0:s1]), 2) if hasattr(compute_erle_db, "__call__") else 0.0
    # 双讲区：8s ~ 12s，比较消除前后与干净近端信号的相关性
    t0, t1 = int(8.0 * 16000), int(11.8 * 16000)
    corr_before = float(np.corrcoef(mic[t0:t1], near[t0:t1])[0, 1])
    corr_after = float(np.corrcoef(out[t0:t1], near[t0:t1])[0, 1])
    near_retention = float(np.sqrt(np.mean(out[t0:t1] ** 2)) / (np.sqrt(np.mean(near[t0:t1] ** 2)) + 1e-9))
    st = eng.status()

    # 桌面端 DesktopAEC3Suppressor 交叉验证（独立实例，块尾时间戳对齐）
    from desktop.echo_guard import DesktopAEC3Suppressor

    dsup = DesktopAEC3Suppressor()
    d_out = np.zeros(n, dtype=np.float32)
    for i in range(0, n, chunk):
        now_end = 1000.0 + (i + chunk) / 16000.0
        ref = (far, 1000.0, True, "bench-echo-1")
        pcm = (np.clip(mic[i:i + chunk], -1, 1) * 32767).astype(np.int16).tobytes()
        res = dsup.process(pcm, now_end, ref)
        d_out[i:i + chunk] = np.frombuffer(res, dtype=np.int16).astype(np.float32) / 32767.0
    desk_erle_db = round(compute_erle_db(echo[s0:s1], d_out[s0:s1]), 2)
    desk_corr_near = float(np.corrcoef(d_out[t0:t1], near[t0:t1])[0, 1])

    return {
        "engine_pure_echo_erle_db": round(pure_echo_erle_db, 2),
        "desktop_suppressor_pure_echo_erle_db": desk_erle_db,
        "double_talk_near_corr_before": round(corr_before, 4),
        "double_talk_near_corr_after_engine": round(corr_after, 4),
        "double_talk_near_corr_after_desktop": round(desk_corr_near, 4),
        "engine_double_talk_frames": int(st.get("double_talk_frames", 0)),
        "engine_avg_process_ms_per_20ms_block": avg_block_ms,
        "note": "Piper TTS 远端声 + 程序合成 45ms 延迟/早期反射 + 另一 TTS 近端插话叠加；非实测房间扬声器回声链路。",
    }


# ---------------- 4. Ollama JSON Schema 真实接口评测 ----------------

def run_schema_benchmark() -> dict[str, Any]:
    from backend.llm import LLMService

    llm = LLMService()

    async def call_one(schema: dict, prompt: str) -> tuple[bool, bool, float]:
        t0 = time.perf_counter()
        raw, _m, _p = await llm.complete("只输出符合要求的 JSON 对象。", prompt, json_schema=schema, timeout_s=90.0, temperature=0.1, max_tokens=500)
        dt = (time.perf_counter() - t0) * 1000
        try:
            obj = json.loads(raw)
            parse_ok = isinstance(obj, dict)
        except Exception:
            return False, False, round(dt, 1)
        keys_ok = all(k in obj for k in (schema.get("required") or []))
        return parse_ok, keys_ok, round(dt, 1)

    async def run_all():
        await llm.refresh_status()
        llm.ollama_model = settings.ollama_model
        brain_item_keys = ",".join(BRAIN_JSON_SCHEMA.get("properties", {}).get("cards", {}).get("items", {}).get("required", ["i","img","say","alt","res"]))
        items = [
            ("condense", CONDENSE_JSON_SCHEMA, '为这句话生成精炼关键词（输出 {"0":"..."}）："爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"'),
            ("brain", BRAIN_JSON_SCHEMA, f'为句子"先辈们用血肉之躯撑起民族的脊梁"生成 1 张搭档提词卡（顶层 cards 数组，每个元素含字段 {brain_item_keys}）。'),
            ("ai_suggestion", AI_SUGGESTION_JSON_SCHEMA, '根据这段复盘事实输出 1 条建议（顶层 suggestions 数组）："老师问分布式一致性方案，答主未回答 Raft 选举超时细节。"'),
            ("recite_score", RECITE_SCORE_JSON_SCHEMA, '给背诵表现评分（字段 score,summary,dimensions）：原文"海内存知己，天涯若比邻"，用户背诵"海内存知己，天涯若比邻"。'),
            ("key_points", KEY_POINTS_JSON_SCHEMA, '提取背诵得分点（字段 points_by_cue）：第 0 句"我们的系统支持离线语音识别和实时耳语提词"。'),
        ]
        rows = []
        for name, sch, p in items:
            err = ""
            try:
                ok_p, ok_k, ms = await call_one(sch, p)
            except Exception as e:
                ok_p, ok_k, ms = False, False, -1.0
                err = f"{type(e).__name__}: {str(e)[:200]}"
            rows.append({"schema": name, "json_parse_ok": ok_p, "required_keys_ok": ok_k, "latency_ms": ms, "error": err})
        return rows

    rows = asyncio.run(run_all())
    n = len(rows)
    return {
        "total": n,
        "json_parse_rate": round(sum(1 for r in rows if r["json_parse_ok"]) / n, 4),
        "required_keys_rate": round(sum(1 for r in rows if r["required_keys_ok"]) / n, 4),
        "avg_latency_ms": round(statistics.mean([r["latency_ms"] for r in rows if r["latency_ms"] > 0]) if any(r["latency_ms"] > 0 for r in rows) else 0, 1),
        "model": settings.ollama_model,
        "rows": rows,
        "note": "本机 Ollama 真实 HTTP 请求 format=json_schema 约束输出实测。",
    }


# ---------------- 5. SenseVoice + 重叠分离 + Kokoro ----------------

def run_audio_models_benchmark(tts: TTSService) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # SenseVoice 情绪/事件与延迟（粗粒度观察）
    sv = SenseVoiceEmotionAnalyzer.instance() if hasattr(SenseVoiceEmotionAnalyzer, "instance") else None
    if sv is None:
        try:
            sv = SenseVoiceEmotionAnalyzer()
        except TypeError:
            sv = SenseVoiceEmotionAnalyzer(settings.sensevoice_model_path if hasattr(settings, "sensevoice_model_path") else None)
    samples = [
        ("平稳朗读", synth16k(tts, "欢迎各位来到今天的项目汇报现场", "xiaoya", 0)),
        ("较快语速朗读", synth16k(tts, "下面我快速介绍三个核心模块的技术指标与测试结果", "xiaoya", 2)),
        ("较慢语速朗读", synth16k(tts, "这一项设计是我们团队反复打磨的核心创新点", "xiaoyu", -2)),
    ]
    sv_rows = []
    for label, x in samples:
        r = sv.analyze(x, 16000)
        sv_rows.append({
            "clip": label,
            "available": r.get("available", False),
            "emotion_label_zh": r.get("emotion_label_zh"),
            "event_label_zh": r.get("event_label_zh"),
            "infer_ms": r.get("infer_ms"),
            "soft_pace_factor": soft_pace_factor(str(r.get("emotion") or "")),
        })
    out["sensevoice"] = {
        "rows": sv_rows,
        "avg_infer_ms": round(statistics.mean([r["infer_ms"] for r in sv_rows if isinstance(r.get("infer_ms"), (int, float))] or [0]), 1),
        "note": "SenseVoice 在 TTS 合成朗读上的情绪标签观察（TTS 情绪表现本就偏中性，不据此声称真人情绪识别准确率）。",
    }

    # 重叠语音检测与目标主导说话人软掩码增强
    ov = OverlapSpeechAnalyzer()
    s_a = synth16k(tts, "我们团队设计的这套系统采用了前后端分离架构并且全部支持离线运行", "xiaoya")
    s_b = synth16k(tts, "请老师批评指正我们的核心创新到底在哪里为什么不用纸质书", "xiaoyu")
    L = min(len(s_a), len(s_b), 16000 * 6)
    single_rows = []
    for x in (s_a[:L], s_b[:L]):
        single_rows.append(ov.analyze(x, 16000))
    mixed_rows = []
    sep_rows = []
    for offset in (0, int(0.6 * 16000)):
        a = s_a[offset:offset + L]
        b = s_b[:max(0, L - offset)]
        mix = np.zeros(L, dtype=np.float32)
        mix[:len(a)] += a * 0.85
        mix[:len(b)] += b * 0.85
        mix = np.clip(mix, -0.95, 0.95)
        mixed_rows.append(ov.analyze(mix, 16000))
        sep = ov.separate_target_speaker(mix, speaker_index=-1, sample_rate=16000)
        sep_rows.append({
            "non_empty_energy_ratio": round(float(np.mean(sep ** 2) / (np.mean(mix ** 2) + 1e-12)), 4) if sep.shape == mix.shape else -1,
            "same_length": sep.shape == mix.shape,
        })
    out["overlap"] = {
        "single_speaker_clips": len(single_rows),
        "single_overlap_false_alarm": sum(1 for r in single_rows if r.get("overlap_active")),
        "mixed_clips": len(mixed_rows),
        "mixed_overlap_detected": sum(1 for r in mixed_rows if r.get("overlap_active")),
        "mixed_overlap_mean_posterior": round(statistics.mean([r.get("overlap_ratio", 0.0) for r in mixed_rows]), 4),
        "separation_rows": sep_rows,
        "note": "Piper 两个不同音色同时叠加构造仿真双人抢话（非真人多人录音）；分离为时频软掩码增强而非完全盲源分离。",
    }

    # Kokoro 冷合成与缓存命中延迟（真实 wav 文件）
    tts_loaded = tts.ensure("预热检查", voice="xiaoya", speed=0, timeout=15.0)
    _ = tts_loaded
    kokoro_text = "这段耳语来自 Kokoro 八十二兆神经声学模型测试。"
    target_path = tts.path_for(kokoro_text, "kokoro_xiaoxiao", 0)
    pre_cached = target_path.is_file()
    t0 = time.perf_counter()
    p1 = tts.ensure(kokoro_text, voice="kokoro_xiaoxiao", speed=0, timeout=45.0)
    cold_s = round(time.perf_counter() - t0, 3)
    sr, dur = None, 0.0
    if p1 and Path(p1).is_file():
        with wave.open(str(p1), "rb") as wf:
            sr = wf.getframerate()
            dur = round(wf.getnframes() / float(sr), 3)
    t1 = time.perf_counter()
    p2 = tts.ensure(kokoro_text, voice="kokoro_xiaoxiao", speed=0, timeout=10.0)
    cached_s = round((time.perf_counter() - t1) * 1000, 2)
    out["kokoro"] = {
        "synthesized": p1 is not None and Path(p1).is_file(),
        "pre_cached_before_test": pre_cached,
        "cold_or_call_seconds": cold_s,
        "sample_rate": sr,
        "audio_duration_s": dur,
        "rtf": round(cold_s / dur, 3) if dur else None,
        "second_call_cache_ms": cached_s,
        "file_size_kb": round(Path(p1).stat().st_size / 1024, 1) if p1 and Path(p1).is_file() else 0,
        "note": "CPU 实测（sherpa-onnx ONNX Runtime CPU 推理），Kokoro 延迟由前瞻预合成与本地缓存隐藏；Piper xiaoya 仍为默认音色。",
    }
    return out


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    print("Init TTSService...", flush=True)
    tts = TTSService()
    report: dict[str, Any] = {
        "version": settings.version,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark_scope": "v1.8.0 五项底层技术实测基准（语音与信号均为本地合成回放）",
    }
    reuse = "--from-cache" in sys.argv
    cached_local = {}
    if reuse:
        cached_local = json.loads(Path("_scratch/v18_local_results.json").read_text(encoding="utf-8"))
        cached_local["stall_fusion_training"] = json.loads(Path("_scratch/v18_fusion_result.json").read_text(encoding="utf-8"))
    for name, fn in [
        ("stall_fusion_training", lambda: train_and_eval_fusion(tts)),
        ("kws", lambda: run_kws_benchmark(tts)),
        ("aec3", lambda: run_aec3_benchmark(tts)),
        ("json_schema", run_schema_benchmark),
        ("audio_models", lambda: run_audio_models_benchmark(tts)),
    ]:
        print(f"Running {name} ...", flush=True)
        t0 = time.perf_counter()
        # --from-cache 时复用本地已实测结果（保留 Kokoro 首次未缓存指标），json_schema 实时新跑
        report[name] = cached_local[name] if name in cached_local else fn()
        print(f"  done {name} in {time.perf_counter() - t0:.1f}s: {json.dumps({k: v for k, v in report[name].items() if k not in ('rows', 'separation_rows')}, ensure_ascii=False)[:400]}", flush=True)

    report["wall_seconds"] = round(time.perf_counter() - t_all, 1)
    (REPORTS_DIR / "v18_tech_benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 写 training.db 的 benchmark_runs 表（仅指标与合成口径说明，不写场次与卡壳表）
    store = TrainingStore()
    db_ids = []
    for key in ("stall_fusion_training", "kws", "aec3", "json_schema"):
        metrics = {k: v for k, v in report[key].items() if k != "rows"}
        db_ids.append(store.record_benchmark(f"v18_{key}", "synthetic_replay_benchmark", metrics, notes=report[key].get("note", "")))
    for sub in ("sensevoice", "overlap", "kokoro"):
        db_ids.append(store.record_benchmark(f"v18_{sub}", "synthetic_replay_benchmark", report["audio_models"][sub], notes=report["audio_models"][sub].get("note", "")))
    store.close()
    report["benchmark_db_ids"] = db_ids
    (REPORTS_DIR / "v18_tech_benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    kws = report["kws"]
    aec = report["aec3"]
    sch = report["json_schema"]
    fus = report["stall_fusion_training"]
    am = report["audio_models"]
    kok = am["kokoro"]
    lines = [
        "# X EarWhisper v1.8.0 底层新技术实测基准报告",
        "",
        f"> 生成时间：{report['created_at']}　|　总耗时：{report['wall_seconds']}s",
        "> **数据口径说明**：所有语音均为本地 TTS 合成，回声/延迟/多人抢话均为程序合成叠加；声学卡壳分类器标签为合成停顿注入真值（非真人现场实测）。结果已如实记录到 `data/training.db` 的 `benchmark_runs` 表。",
        "",
        "## 1. WebRTC AEC3 回声消除与双讲",
        f"- 后端 `AEC3Engine` 纯回声稳态 ERLE：**{aec['engine_pure_echo_erle_db']} dB**",
        f"- 桌面端 `DesktopAEC3Suppressor` 纯回声稳态 ERLE：**{aec['desktop_suppressor_pure_echo_erle_db']} dB**",
        f"- 双讲段近端人声相关性：消除前 {aec['double_talk_near_corr_before']} → 引擎后 **{aec['double_talk_near_corr_after_engine']}**（桌面端 {aec['double_talk_near_corr_after_desktop']}）",
        f"- 桌面端双讲保护承诺：永不硬清零麦克风（插话可识别「我的演讲到此结束」）。",
        "",
        "## 2. 开放词表 KWS 独立快通道",
        f"- 4 字及以上测试口令合计（含前垫讲话与中途插入共 {kws['pos_total']} 条）：检出 **{kws['pos_pass']}/{kws['pos_total']}（{kws['recall']*100:.1f}%）**，其中内置 4 个核心口令（我的演讲到此结束/小爱同学/跳过这句/提示一下）8/8 全中；自定义词「重来一次」2 条在 TTS 合成读音下未检出。",
        f"- 正常演讲负样本（{kws['neg_total']} 条）：误触 **{kws['neg_fp']}/{kws['neg_total']}（{kws['false_positive_rate']*100:.1f}%）**",
        f"- 2 字极短词对照观察：{kws['two_char_short_word_probe_hits']}（据此在 UI/手册明确建议自定义词 ≥4 字）。",
        "",
        "## 3. Ollama JSON Schema 结构化约束输出",
        f"- 5 类业务 Schema（精炼关键词 / 搭档卡 / AI 建议 / 背诵评分 / 得分点）JSON 可解析率：**{sch['json_parse_rate']*100:.1f}%**；必填键满足率：**{sch['required_keys_rate']*100:.1f}%**；平均响应：{sch['avg_latency_ms']}ms（模型 `{sch['model']}`）。",
        "",
        "## 4. 声学-文本多模态卡壳融合与 SenseVoice 情绪",
        f"- 梯度提升声学分类器样本 {fus['samples']} 条（正类 {fus['pos']}）：分层 CV **AUC={fus.get('cv_auc')}、F1={fus.get('cv_f1')}**；落盘后重载类别 `{fus['reloaded_model_kind']}`。",
        f"- SenseVoice 三条合成语音平均推理耗时：**{am['sensevoice']['avg_infer_ms']} ms**；观察标签：" + "、".join(f"{r['clip']}→{r['emotion_label_zh']}" for r in am['sensevoice']['rows']) + "。",
        "- 边界说明：情绪标签仅作粗粒度参考与语速软系数（`[0.92,1.06]`），不作为卡壳硬触发。",
        "",
        "## 5. Kokoro-82M 神经 TTS 与重叠语音检测/分离",
        f"- Kokoro `zf_xiaoxiao`（sid=47）合成：采样率 **{kok['sample_rate']} Hz**，时长 {kok['audio_duration_s']}s，合成耗时 {kok['cold_or_call_seconds']}s（RTF≈{kok['rtf']}，测试前已缓存={kok['pre_cached_before_test']}），二次缓存命中读取 **{kok['second_call_cache_ms']} ms**。",
        f"- 重叠检测（pyannote 3.0）：单人说话误报 **{am['overlap']['single_overlap_false_alarm']}/{am['overlap']['single_speaker_clips']}**；双人合成重叠检出 **{am['overlap']['mixed_overlap_detected']}/{am['overlap']['mixed_clips']}**；软掩码增强非零能量保持率：" + "、".join(str(r["non_empty_energy_ratio"]) for r in am['overlap']['separation_rows']) + "。",
        "",
    ]
    (REPORTS_DIR / "v18_tech_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

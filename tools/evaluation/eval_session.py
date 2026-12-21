# -*- coding: utf-8 -*-
"""EarWhisper 会话状态机评测：卡壳触发/取消/恢复/重复提醒/hold/暂停/跳稿（逻辑层，无音频）。

复用 tests/conftest.py 的轻量替身（不加载任何模型），通过 sim_text 注入识别文本，
度量：触发准确率、误触发、漏触发、decision_ms（判定→出声，逻辑层）、
恢复延迟（重新开口→resume 事件，后端侧）、重复提醒冷却。

用法:
    python eval_session.py
输出: eval_out/session_eval.json + 控制台摘要
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("EAR_WHISPER_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import conftest  # noqa: E402  （DummyEngine/DummyTTS/DummyLLM 夹具）
from conftest import make_harness  # noqa: E402

OUT = HERE.parents[1] / "benchmarks" / "results" / "session_eval.json"
TH = 1.5  # 本轮统一阈值（真实默认 2.0；逻辑等价）


async def s1_trigger_and_target():
    """S1 句内卡壳：讲句 0 前半（5 字）→ 安静 → 提示该句剩余部分（设计行为）。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    w = await h.wait_type("whisper", timeout=5.0)
    ok = w is not None
    return {"ok": ok,
            "target_cue": w.get("cue_index") if w else None, "expect_target_cue": 0,
            "target_ok": bool(w and w.get("cue_index") == 0
                              and (w.get("text") or "").startswith("我是今天的答辩人")),
            "decision_ms": w.get("decision_ms") if w else None,
            "stall_seconds": w.get("stall_seconds") if w else None,
            "text": (w.get("text") or "")[:20] if w else ""}


async def s1b_sentence_end_targets_next():
    """S1b 句末停顿：讲完整句 0 → 停顿 → 直接提示下一句（句 1）。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好我是今天的答辩人", True)  # 整句 0
    s.sim_settle()
    w = await h.wait_type("whisper", timeout=5.0)
    return {"ok": bool(w and w.get("cue_index") == 1),
            "target_cue": w.get("cue_index") if w else None, "expect_target_cue": 1,
            "decision_ms": w.get("decision_ms") if w else None,
            "text": (w.get("text") or "")[:20] if w else ""}


async def s2_no_early_trigger():
    """S2 未到阈值不触发：安静 0.9s（阈值 1.5s）。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    w = await h.wait_type("whisper", timeout=0.9)
    return {"ok": w is None}


async def s3_resume_cancels_pending():
    """S3 生成中恢复：慢 LLM（0.6s）挂起时重新开口 → whisper_cancel、无过期耳语。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"},
                     llm=conftest.DummyLLM(delay=0.6))
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    await asyncio.sleep(TH + 0.2)          # 已触发、LLM 挂起中（pending）
    await s.sim_text("我是今天的答辩人", True)  # 重新开口 → 进度 → 取消
    await asyncio.sleep(2.0)
    kinds = [m.get("type") for m in h.events]
    cancelled = "whisper_cancel" in kinds
    no_stale = not any(m.get("type") == "whisper" for m in h.events)
    return {"ok": cancelled and no_stale, "cancelled": cancelled, "no_stale_whisper": no_stale}


async def s4_resume_after_whisper():
    """S4 耳语播放中恢复：resume 事件 + 后端恢复延迟（开口→事件，逻辑层）。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    await h.wait_type("whisper", timeout=5.0)
    t0 = time.perf_counter()
    await s.sim_text("我是今天的答辩人", True)
    r = await h.wait_type("resume", timeout=2.0)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {"ok": r is not None, "resume_latency_ms": latency_ms,
            "had_whisper": bool(r and r.get("had_whisper"))}


async def s5_repeat_cooldown():
    """S5 同轮停顿重复提醒：第一次后按冷却（≥4.2s）再提醒，且不超限。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 2, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    w1 = await h.wait_type("whisper", timeout=5.0)
    t1 = time.perf_counter()
    w2 = await h.wait_type("whisper", timeout=7.0, where=lambda m: m.get("is_repeat"))
    gap = (time.perf_counter() - t1) if w2 else None
    w3 = await h.wait_type("whisper", timeout=2.0, where=lambda m: bool(m.get("is_repeat")) and m.get("id") != (w2 or {}).get("id"))
    return {"ok": bool(w1 and w2 and not w3), "first": bool(w1), "repeat": bool(w2),
            "no_third": w3 is None, "repeat_gap_s": round(gap, 2) if gap else None,
            "repeat_decision_ms": w2.get("decision_ms") if w2 else None}


async def s6_hold_suppress():
    """S6 hold 抑制：手动停一下期间绝不触发；解除后恢复计时。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    await s.set_hold(True)
    w_during = await h.wait_type("whisper", timeout=2.5)
    await s.set_hold(False)
    w_after = await h.wait_type("whisper", timeout=5.0)
    return {"ok": w_during is None and w_after is not None,
            "suppressed_during_hold": w_during is None, "triggered_after_unhold": w_after is not None}


async def s7_pause_and_stop():
    """S7 暂停/结束：期间与结束后都不再触发。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    await s.pause()
    w1 = await h.wait_type("whisper", timeout=2.5)
    await s.resume()
    await s.sim_text("我是今天的答辩人", True)
    s.sim_settle()
    await s.stop()
    w2 = await h.wait_type("whisper", timeout=2.5)
    return {"ok": w1 is None and w2 is None, "paused_suppressed": w1 is None, "stopped_suppressed": w2 is None}


async def s9_jump_clears_whisper():
    """S9 跳稿重置：耳语后跳段 → 旧耳语失效；随后新位置的再次卡壳触发的是新耳语。"""
    h = make_harness(config={"threshold": TH, "repeat_limit": 2, "llm_mode": "script"})
    s, _ = h.session, h.events
    await s.start()
    await s.sim_text("各位老师好", True)
    s.sim_settle()
    w1 = await h.wait_type("whisper", timeout=5.0)
    await s.sim_text("现有的屏幕提词器需要一直盯着屏幕眼神会飘", True)  # 跳稿到句 4
    a = await h.wait_type("align", timeout=2.0, where=lambda m: m.get("jump") == "skip")
    # 跳稿后用户可见状态应已清空（whispered_in_excursion 复位；last_whisper 内部字段保留但消费路径均有守卫）
    cleared = not s.whispered_in_excursion
    w2 = await h.wait_type("whisper", timeout=5.0, where=lambda m: (w1 or {}).get("id") != m.get("id"))
    new_pos_whisper = bool(w2 and w2.get("cue_index", -1) > (w1 or {}).get("cue_index", -1))
    return {"ok": bool(w1 and a and cleared and new_pos_whisper),
            "jumped": a.get("cue_index") if a else None,
            "old_whisper_cleared": cleared,
            "new_whisper_at_new_pos": new_pos_whisper,
            "new_whisper_cue": w2.get("cue_index") if w2 else None}


async def s11_decision_distribution():
    """S11 decision_ms 分布：8 次独立卡壳触发。"""
    rows = []
    for _ in range(8):
        h = make_harness(config={"threshold": TH, "repeat_limit": 1, "llm_mode": "script"})
        s, _ = h.session, h.events
        await s.start()
        await s.sim_text("各位老师好", True)
        s.sim_settle()
        w = await h.wait_type("whisper", timeout=5.0)
        if w:
            rows.append({"decision_ms": w.get("decision_ms"), "compute_ms": w.get("compute_ms"),
                         "stall_seconds": w.get("stall_seconds")})
    return {"ok": len(rows) == 8, "n": len(rows), "rows": rows}


async def main():
    t0 = time.time()
    results = {}
    for name, fn in [("S1_stall_trigger", s1_trigger_and_target),
                     ("S1b_sentence_end_targets_next", s1b_sentence_end_targets_next),
                     ("S2_no_early_trigger", s2_no_early_trigger),
                     ("S3_resume_cancels_pending", s3_resume_cancels_pending),
                     ("S4_resume_after_whisper", s4_resume_after_whisper),
                     ("S5_repeat_cooldown", s5_repeat_cooldown),
                     ("S6_hold_suppress", s6_hold_suppress),
                     ("S7_pause_and_stop", s7_pause_and_stop),
                     ("S9_jump_clears_whisper", s9_jump_clears_whisper),
                     ("S11_decision_distribution", s11_decision_distribution)]:
        try:
            results[name] = await fn()
        except Exception as exc:
            results[name] = {"ok": False, "error": str(exc)}
        print(f"{name}: ok={results[name].get('ok')}  { {k: v for k, v in results[name].items() if k not in ('ok', 'rows')} }")

    report = {"threshold": TH, "elapsed_s": round(time.time() - t0, 1),
              "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "scenarios": results}
    if results.get("S11_decision_distribution", {}).get("rows"):
        dms = [r["decision_ms"] for r in results["S11_decision_distribution"]["rows"]]
        dms.sort()
        report["decision_ms_stats"] = {"mean": round(sum(dms) / len(dms), 1),
                                       "p95": dms[int(len(dms) * 0.95) - 1], "max": dms[-1], "min": dms[0]}
        print(f"\ndecision_ms(逻辑层): {report['decision_ms_stats']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n详细结果: {OUT}  (总耗时 {report['elapsed_s']}s)")


if __name__ == "__main__":
    asyncio.run(main())

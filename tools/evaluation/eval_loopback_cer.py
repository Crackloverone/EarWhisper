# -*- coding: utf-8 -*-
"""TTS→ASR 环路 CER 基线：小雅音色合成示例稿 → 真实流式 ASR 引擎识别 → 字错误率。

性质：干净合成语音环路基线（无噪声/无口音），是当前无真人录音条件下
唯一可自动测量的 ASR 指标；不代表真人表现（真人 CER 采集方案见审计报告任务四）。

用法:
    python eval_loopback_cer.py [--script sample-defense] [--cues 10]
依赖: 环境变量 EAR_MODELS_DIR 指向模型目录（默认 D:\\my-coding-projects\\earwhisper-models）
输出: eval_out/loopback_cer.json + 控制台摘要
"""
import argparse
import json
import os
import sys
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("EAR_WHISPER_ROOT", str(Path(__file__).resolve().parents[2])))
os.environ.setdefault("EAR_MODELS_DIR", str(ROOT / "models"))
sys.path.insert(0, str(ROOT))

from backend.asr import get_engine  # noqa: E402
from backend.tts import get_tts  # noqa: E402
from backend.script_model import SAMPLE_SCRIPTS, build_script, normalize_text  # noqa: E402

OUT = HERE.parents[1] / "benchmarks" / "results" / "loopback_cer.json"


def wav_to_16k_mono(path):
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if wf.getnchannels() > 1:  # noqa: F821  (wf 作用域在上文)
        x = x.reshape(-1, wf.getnchannels()).mean(axis=1)  # noqa: F821
    if sr != 16000:
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def cer(ref, hyp):
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return 0.0 if not h else float("inf")
    prev = list(range(len(h) + 1))
    for i, c1 in enumerate(r, 1):
        cur = [i]
        for j, c2 in enumerate(h, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if c1 == c2 else 1)))
        prev = cur
    return prev[-1] / len(r)


def transcribe_stream(engine, x):
    """把整段 16k 浮点音频喂进一个新的流式识别流，返回最终文本。"""
    st = engine.online.create_stream()
    text = ""
    for off in range(0, len(x), 3200):
        try:
            text, _ep = engine.accept_and_decode(st, x[off:off + 3200])
        except Exception:
            break
    try:
        engine.reset_stream(st)
    except Exception:
        pass
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default="sample-defense")
    ap.add_argument("--cues", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    engine = get_engine()
    tts = get_tts()
    print(f"engine: asr_ready={engine.info.asr_ready} ({engine.info.asr_model}) | "
          f"tts_available={tts.available} ({tts.engine_label})")
    if not engine.info.asr_ready or not tts.available:
        print("模型不可用，退出"); sys.exit(1)

    item = next(s for s in SAMPLE_SCRIPTS if s["id"] == args.script)
    sc = build_script(item["text"], title=item["title"], scene=item["scene"],
                      source="sample", script_id=item["id"])
    cues = sc.cues[: args.cues] if args.cues else sc.cues

    rows = []
    for cue in cues:
        try:
            path = tts.ensure(cue.text, "xiaoya", 0, timeout=15.0)
            if path is None:
                rows.append({"cue": cue.index, "error": "tts 合成失败"}); continue
            x = wav_to_16k_mono(path)
            hyp = transcribe_stream(engine, x)
            e = cer(cue.text, hyp)
            rows.append({"cue": cue.index, "ref": normalize_text(cue.text),
                         "hyp": normalize_text(hyp or ""), "cer": round(e, 4),
                         "ref_len": len(normalize_text(cue.text))})
            print(f"cue {cue.index:02d}: CER={e:.3f}  ref[{len(normalize_text(cue.text))}]={normalize_text(cue.text)[:16]}…")
            print(f"         hyp={normalize_text(hyp or '')[:24]}…" if hyp else "         hyp=<空>")
        except Exception as exc:
            rows.append({"cue": cue.index, "error": str(exc)})

    valid = [r for r in rows if "cer" in r]
    weighted = sum(r["cer"] * r["ref_len"] for r in valid) / max(1, sum(r["ref_len"] for r in valid))
    report = {"script": args.script, "n_cues": len(cues), "valid": len(valid),
              "weighted_cer": round(weighted, 4),
              "mean_cer": round(sum(r["cer"] for r in valid) / len(valid), 4) if valid else None,
              "elapsed_s": round(time.time() - t0, 1),
              "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n加权 CER = {weighted:.4f}（{len(valid)}/{len(cues)} 句，耗时 {report['elapsed_s']}s）")
    print(f"详细结果: {OUT}")


if __name__ == "__main__":
    main()

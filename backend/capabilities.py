"""能力自检：探测各 AI 能力的 configured / available / active 状态与降级原因。

设计约束：
- 轻量：只做 importlib 探测、文件存在性检查与内存状态读取，不加载模型、不执行推理；
- 文件系统探测结果缓存 30 秒，避免每个 /api/health 请求反复 stat；
- jieba 分词功能自检首次执行（构建词典约 1s），结果进程内永久缓存；
- 不因 import 成功就宣称启用：关键能力带功能自检（如 pinyin_of 实际返回值）。
"""
from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path


def find_spec(name: str):
    """便于测试 monkeypatch 的探测入口。"""
    return importlib.util.find_spec(name)


_NON_ASCII = None


def has_non_ascii(text: str) -> bool:
    global _NON_ASCII
    if _NON_ASCII is None:
        import re
        _NON_ASCII = re.compile(r"[^\x00-\x7F]")
    return bool(_NON_ASCII.search(str(text)))


class _FsCache:
    """文件系统探测缓存（TTL 30s）。"""

    def __init__(self, ttl: float = 30.0):
        self._lock = threading.Lock()
        self._data = None
        self._at = 0.0
        self._ttl = ttl

    def get(self, builder):
        now = time.time()
        with self._lock:
            if self._data is not None and now - self._at < self._ttl:
                return self._data
        data = builder()
        with self._lock:
            self._data = data
            self._at = time.time()
        return data


_fs_cache = _FsCache()
_jieba_ok: dict = {"checked": False, "ok": False}
_jieba_lock = threading.Lock()


def _jieba_functional() -> bool:
    with _jieba_lock:
        if not _jieba_ok["checked"]:
            try:
                import jieba
                jieba.setLogLevel(30)
                tokens = list(jieba.cut("自检功能"))
                _jieba_ok["ok"] = len(tokens) > 0
            except Exception:
                _jieba_ok["ok"] = False
            _jieba_ok["checked"] = True
        return _jieba_ok["ok"]


def probe_pinyin() -> dict:
    """拼音容错对齐能力（backend/aligner.py 使用，无独立开关）。"""
    configured = True
    available = find_spec("pypinyin") is not None
    active = False
    reason = ""
    if available:
        try:
            from .aligner import pinyin_of
            active = bool(pinyin_of("视"))
            if not active:
                reason = "功能自检失败：pypinyin 已安装但 pinyin_of('视') 返回空"
        except Exception as exc:
            reason = f"功能自检异常：{exc}"
    else:
        reason = "缺少依赖 pypinyin：同音字容错对齐将静默降级为纯字面对齐（requirements.txt 已声明，请 pip install）"
    return {"configured": configured, "available": available, "active": active, "reason": reason}


def probe_hotwords_cn() -> dict:
    """中文热词纠错能力（backend/hotwords.py，依赖 jieba）。"""
    from .config import settings
    configured = bool(settings.hotwords_enabled)
    available = find_spec("jieba") is not None
    active = False
    reason = ""
    if available:
        active = configured and _jieba_functional()
        if not active and configured:
            reason = "jieba 分词自检失败"
    else:
        reason = "缺少依赖 jieba：中文热词同音纠错失效（英文术语纠错不受影响）"
    return {"configured": configured, "available": available, "active": active, "reason": reason}


def probe_models() -> dict:
    """模型目录与必要文件探测（含非 ASCII 路径提示）。"""
    from .config import settings

    def build():
        mdir = Path(settings.models_dir)
        rows = {}
        asr_dir = mdir / "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"
        asr_files = [asr_dir / n for n in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")]
        rows["asr"] = {"dir": str(asr_dir), "ok": all(p.exists() for p in asr_files)}
        vad = mdir / "silero_vad.onnx"
        rows["vad"] = {"path": str(vad), "ok": vad.exists()}
        piper = Path(settings.tts_piper_dir)
        rows["piper"] = {
            "dir": str(piper),
            "ok": all((piper / n).exists() for n in
                      ("zh_CN-xiao_ya-medium.onnx", "lexicon.txt", "tokens.txt", "date.fst")),
        }
        melo = Path(settings.tts_model_dir)
        rows["melo"] = {
            "dir": str(melo),
            "ok": (melo / "model.onnx").exists() and (melo / "lexicon.txt").exists()
                  and (melo / "tokens.txt").exists() and (melo / "dict").exists(),
        }
        final_dir = Path(settings.asr_final_dir)
        rows["second_pass"] = {
            "dir": str(final_dir),
            "ok": ((final_dir / "model.onnx").exists() or (final_dir / "model.int8.onnx").exists())
                  and (final_dir / "tokens.txt").exists(),
        }
        speaker_model = Path(settings.speaker_model)
        rows["speaker"] = {"path": str(speaker_model), "ok": speaker_model.exists()}
        semantic_dir = Path(settings.semantic_model_dir)
        rows["semantic"] = {
            "dir": str(semantic_dir),
            "ok": (semantic_dir / "config.json").exists() and (semantic_dir / "model.safetensors").exists(),
        }
        # 非 ASCII 路径提示（kaldifst 已知限制，影响 Piper/Melo 的 .fst 读取）
        path_warnings = []
        for key, name in (("models_dir", str(settings.models_dir)), ("tts_piper_dir", str(settings.tts_piper_dir)),
                          ("tts_model_dir", str(settings.tts_model_dir))):
            if has_non_ascii(name):
                path_warnings.append(
                    f"{key} 路径含非 ASCII 字符（{name}）：sherpa-onnx 内置 kaldifst 可能无法打开 .fst 文件，"
                    f"神经语音会加载失败。建议设置 EAR_MODELS_DIR / EAR_TTS_PIPER_DIR / EAR_TTS_MODEL_DIR 指向纯英文路径"
                )
        return {"files": rows, "path_warnings": path_warnings}

    return _fs_cache.get(build)


def probe_all(engine=None, tts=None, semantic=None, speaker=None) -> dict:
    """汇总全部能力状态。engine/tts/semantic/speaker 为运行中单例（app.state），
    传 None 时对应能力仅报告配置与文件层状态。"""
    from .config import settings

    models = probe_models()
    out = {"pinyin": probe_pinyin(), "hotwords_cn": probe_hotwords_cn(),
           "models": models}

    # --- ASR / VAD / 两遍识别 ---
    asr = {"configured": True, "available": False, "active": False, "reason": ""}
    vad = {"configured": True, "available": False, "active": False, "reason": ""}
    second = {"configured": bool(settings.asr_second_pass),
              "available": False, "active": False, "reason": ""}
    if not models["files"]["asr"]["ok"]:
        asr["reason"] = f"模型文件缺失：{models['files']['asr']['dir']}"
    if not models["files"]["vad"]["ok"]:
        vad["reason"] = "模型文件缺失：silero_vad.onnx（将降级为能量阈值 VAD）"
    if engine is not None:
        info = getattr(engine, "info", None)
        if info is not None:
            asr["available"] = bool(getattr(info, "asr_ready", False))
            asr["active"] = asr["available"]
            if not asr["available"] and not asr["reason"]:
                asr["reason"] = getattr(info, "error", "") or "ASR 引擎未加载"
            vad["available"] = bool(getattr(info, "vad_ready", False))
            vad["active"] = vad["available"]
            second["available"] = bool(getattr(info, "final_ready", False))
            second["active"] = second["available"] and second["configured"]
    if second["configured"] and not second["available"] and not second["reason"]:
        second["reason"] = (f"模型文件缺失：{models['files']['second_pass']['dir']}"
                            if not models["files"]["second_pass"]["ok"] else "离线复核模型未加载")
    out["asr"], out["vad"], out["second_pass"] = asr, vad, second

    # --- TTS ---
    tts_st = {"configured": True, "available": False, "active": False, "reason": ""}
    if not (models["files"]["piper"]["ok"] or models["files"]["melo"]["ok"]):
        tts_st["reason"] = "神经语音模型文件缺失（Piper/Melo 均未找到），将退回浏览器语音合成"
    if tts is not None:
        tts_st["available"] = bool(getattr(tts, "available", False))
        tts_st["active"] = tts_st["available"]
        if not tts_st["available"]:
            tts_st["reason"] = getattr(tts, "error", "") or tts_st["reason"] or "TTS 未就绪"
    if not tts_st["available"] and models["path_warnings"]:
        tts_st["reason"] = (tts_st["reason"] + "；" if tts_st["reason"] else "") + models["path_warnings"][0]
    out["tts"] = tts_st

    # --- 语义兜底 ---
    sem = {"configured": bool(settings.semantic_enabled), "available": False, "active": False, "reason": ""}
    if not models["files"]["semantic"]["ok"]:
        sem["reason"] = f"模型文件缺失：{models['files']['semantic']['dir']}"
    if find_spec("torch") is None or find_spec("transformers") is None:
        sem["reason"] = (sem["reason"] + "；" if sem["reason"] else "") + "缺少可选依赖 torch/transformers"
    if semantic is not None:
        sem["available"] = bool(getattr(semantic, "available", False))
    sem["active"] = sem["available"] and sem["configured"]
    out["semantic"] = sem

    # --- 声纹门控 ---
    spk = {"configured": bool(settings.speaker_enabled), "available": False, "active": False, "reason": ""}
    if not models["files"]["speaker"]["ok"]:
        spk["reason"] = f"模型文件缺失：{models['files']['speaker']['path']}"
    if speaker is not None:
        spk["available"] = bool(getattr(speaker, "available", False))
    spk["active"] = spk["available"] and spk["configured"]
    out["speaker"] = spk

    return out


def summary_lines(caps: dict) -> list[str]:
    """启动日志用：每行一个能力状态 + 全部警告。"""
    names = {"asr": "流式 ASR", "vad": "VAD", "tts": "神经语音 TTS", "pinyin": "拼音容错对齐",
             "hotwords_cn": "中文热词纠错", "semantic": "语义兜底", "speaker": "声纹门控",
             "second_pass": "两遍识别复核"}
    lines = []
    for key, name in names.items():
        st = caps.get(key, {})
        mark = "启用" if st.get("active") else ("可用" if st.get("available") else "未启用")
        lines.append(f"  [{mark:>4}] {name}")
    for w in caps.get("models", {}).get("path_warnings", []):
        lines.append(f"  [警告] {w}")
    for key in ("pinyin", "hotwords_cn", "semantic", "speaker", "second_pass", "asr", "tts"):
        st = caps.get(key, {})
        if st.get("reason") and not st.get("active"):
            lines.append(f"  [原因] {names.get(key, key)}：{st['reason']}")
    return lines

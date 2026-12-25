"""全局配置：全部通过环境变量或 .env 覆盖，默认零配置即可运行。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_dotenv(ROOT_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# 耳语音色：本地神经语音（sherpa-onnx，离线、接近真人）
# - xiaoya：Piper 中文女声，合成约 0.3–0.5s，作为默认音色保证提示及时
# - xiaoyu：MeloTTS 中文女声，更细腻，合成约 0.8–1.2s
VOICE_PROFILES = {
    "xiaoya": {
        "id": "xiaoya",
        "name": "小雅",
        "style": "清柔女声",
        "desc": "快速神经语音，自然清晰，卡顿时几乎立刻开口",
        "engine": "piper",
        "subdir": "vits-piper-zh_CN-xiao_ya-medium",
        "model_file": "zh_CN-xiao_ya-medium.onnx",
        "speaker_id": 0,
        "base_speed": 1.0,
        "threads": 4,
    },
    "xiaoyu": {
        "id": "xiaoyu",
        "name": "小语",
        "style": "自然女声",
        "desc": "MeloTTS 神经语音，语气更细腻、更像真人；单句合成略慢（约 1.5–2 秒）",
        "engine": "melo",
        "subdir": "vits-melo-tts-zh_en",
        "model_file": "model.onnx",
        "speaker_id": 0,
        "base_speed": 1.0,
        "threads": 8,
    },
    "en_lessac": {
        "id": "en_lessac",
        "name": "Lessac",
        "style": "英文自然女声",
        "desc": "Piper 英文神经语音，朗读英文地道自然；双语/英文稿本的英文句子会自动使用",
        "engine": "piper_en",
        "subdir": "vits-piper-en_US-lessac-medium",
        "model_file": "en_US-lessac-medium.onnx",
        "speaker_id": 0,
        "base_speed": 1.0,
        "threads": 4,
    },
    # Kokoro-82M：82M 参数轻量神经语音，自然度显著高于 Piper；缺模型时自动回退 Piper
    "kokoro_xiaoxiao": {
        "id": "kokoro_xiaoxiao",
        "name": "小晓 · Kokoro",
        "style": "Kokoro 清甜女声",
        "desc": "Kokoro-82M 新一代神经音色，语调更自然有温度；模型未就绪时自动回退小雅",
        "engine": "kokoro",
        "subdir": "kokoro-int8-multi-lang-v1_0",
        "model_file": "model.int8.onnx",
        "voice_name": "zf_xiaoxiao",
        "speaker_id": 47,
        "base_speed": 1.0,
        "threads": 8,
    },
    "kokoro_heart": {
        "id": "kokoro_heart",
        "name": "Heart · Kokoro",
        "style": "Kokoro 英文自然女声",
        "desc": "Kokoro-82M 英文旗舰音色 af_heart，适合英文与双语演讲耳语",
        "engine": "kokoro",
        "subdir": "kokoro-int8-multi-lang-v1_0",
        "model_file": "model.int8.onnx",
        "voice_name": "af_heart",
        "speaker_id": 3,
        "base_speed": 1.0,
        "threads": 4,
    },
}
DEFAULT_VOICE = "xiaoya"


@dataclass
class Settings:
    root_dir: Path = ROOT_DIR
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("EAR_DATA_DIR", str(ROOT_DIR / "data"))))
    frontend_dist: Path = field(default_factory=lambda: Path(os.getenv("EAR_FRONTEND_DIST", str(ROOT_DIR / "frontend" / "dist"))))

    host: str = field(default_factory=lambda: os.getenv("EAR_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("EAR_PORT", 8000))

    # ASR / VAD
    asr_num_threads: int = field(default_factory=lambda: _env_int("EAR_ASR_THREADS", 2))
    asr_rule1_silence: float = field(default_factory=lambda: _env_float("EAR_ASR_ENDPOINT_SILENCE", 1.2))
    asr_rule2_silence: float = field(default_factory=lambda: _env_float("EAR_ASR_RULE2_SILENCE", 0.65))
    vad_threshold: float = field(default_factory=lambda: _env_float("EAR_VAD_THRESHOLD", 0.45))
    vad_lookback_frames: int = field(default_factory=lambda: _env_int("EAR_VAD_LOOKBACK", 6))
    # 两遍识别：端点用离线 Paraformer 复核当前句，再按稿本匹配度择优融合（不劣化英文术语）
    asr_second_pass: bool = field(default_factory=lambda: os.getenv("EAR_ASR_SECOND_PASS", "1") not in ("0", "false", "False"))
    asr_final_threads: int = field(default_factory=lambda: _env_int("EAR_ASR_FINAL_THREADS", 4))
    asr_final_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_ASR_FINAL_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "sherpa-onnx-paraformer-zh-small-2024-03-09"),
    )))
    # 双语语音识别：英文/中英混合稿本自动切换到本地双语流式模型
    asr_bilingual_enabled: bool = field(default_factory=lambda: os.getenv("EAR_ASR_BILINGUAL_ENABLED", "1") not in ("0", "false", "False"))
    asr_bilingual_threads: int = field(default_factory=lambda: _env_int("EAR_ASR_BILINGUAL_THREADS", 2))
    asr_bilingual_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_ASR_BILINGUAL_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"),
    )))
    asr_bilingual_fallback_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_ASR_BILINGUAL_FALLBACK_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "sherpa-onnx-streaming-paraformer-bilingual-zh-en"),
    )))
    # 英文/双语稿双引擎融合：Zipformer 主引擎 + Paraformer 备路，仅在低置信度时按需解码备路
    asr_ensemble_enabled: bool = field(default_factory=lambda: os.getenv("EAR_ASR_ENSEMBLE", "1") not in ("0", "false", "False"))
    # 解码期热词偏置：transducer 使用 modified_beam_search + per-stream hotwords（中文/双语稿本自动生效）
    asr_hotwords_decode: bool = field(default_factory=lambda: os.getenv("EAR_ASR_HOTWORDS_DECODE", "1") not in ("0", "false", "False"))
    asr_beam_size: int = field(default_factory=lambda: max(1, min(8, _env_int("EAR_ASR_BEAM_SIZE", 4))))
    asr_hotwords_score: float = field(default_factory=lambda: _env_float("EAR_ASR_HOTWORDS_SCORE", 1.2))
    # 双语稿本：英文句子自动使用英文音色（MeloTTS zh_en / 后续可替换英文 Piper）
    bilingual_auto_voice: bool = field(default_factory=lambda: os.getenv("EAR_BILINGUAL_AUTO_VOICE", "1") not in ("0", "false", "False"))
    # 不稳定 partial 需要连续确认的帧数（单调增长仍即时生效，不额外加延迟）
    asr_stable_frames: int = field(default_factory=lambda: max(1, _env_int("EAR_ASR_STABLE_FRAMES", 2)))
    # 脚本热词纠错与语义召回兜底
    hotwords_enabled: bool = field(default_factory=lambda: os.getenv("EAR_HOTWORDS", "1") not in ("0", "false", "False"))
    semantic_enabled: bool = field(default_factory=lambda: os.getenv("EAR_SEMANTIC", "1") not in ("0", "false", "False"))
    semantic_model_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_SEMANTIC_MODEL_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "bge-small-zh-v1.5"),
    )))
    semantic_threshold: float = field(default_factory=lambda: _env_float("EAR_SEMANTIC_THRESHOLD", 0.62))
    # 英文/双语稿语义兜底：优先使用本地 Ollama 的 bge-m3 多语言向量（无则安全跳过，绝不乱跳）
    semantic_multilingual_model: str = field(default_factory=lambda: os.getenv("EAR_SEMANTIC_MULTILINGUAL_MODEL", "bge-m3"))
    semantic_ollama_timeout_ms: int = field(default_factory=lambda: _env_int("EAR_SEMANTIC_OLLAMA_TIMEOUT_MS", 1800))
    semantic_enabled_langs: str = field(default_factory=lambda: os.getenv("EAR_SEMANTIC_LANGS", "zh,en,mixed"))
    # 声纹门控：开局自动记录讲者声纹，非讲者声音不进入 ASR/对齐
    speaker_enabled: bool = field(default_factory=lambda: os.getenv("EAR_SPEAKER_ENABLED", "1") not in ("0", "false", "False"))
    speaker_model: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_SPEAKER_MODEL",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"),
    )))
    speaker_threshold: float = field(default_factory=lambda: _env_float("EAR_SPEAKER_THRESHOLD", 0.36))
    # 英文/双语稿：中文训练的声纹模型遇到英文口音/语调时相似度会波动，自动使用更宽松的阈值
    speaker_threshold_en: float = field(default_factory=lambda: _env_float("EAR_SPEAKER_THRESHOLD_EN", 0.30))
    speaker_lang_factor_en: float = field(default_factory=lambda: _env_float("EAR_SPEAKER_LANG_FACTOR_EN", 0.86))
    # 擦边相似（阈值 * soft_ratio 以上但未达阈值）只当作半句不确定，不拒绝、不回滚进度
    speaker_soft_ratio: float = field(default_factory=lambda: _env_float("EAR_SPEAKER_SOFT_RATIO", 0.78))
    speaker_enroll_seconds: float = field(default_factory=lambda: _env_float("EAR_SPEAKER_ENROLL_SECONDS", 2.0))
    speaker_probe_seconds: float = field(default_factory=lambda: _env_float("EAR_SPEAKER_PROBE_SECONDS", 0.7))
    speaker_num_threads: int = field(default_factory=lambda: _env_int("EAR_SPEAKER_THREADS", 2))
    # 防开场误录：静默自动注册声纹前，要求至少先对齐到稿件开头（预录档案不受此限）
    speaker_require_script_match: bool = field(default_factory=lambda: os.getenv("EAR_SPEAKER_REQUIRE_SCRIPT_MATCH", "1") not in ("0", "false", "False"))

    # 默认提词参数
    default_threshold: float = field(default_factory=lambda: _env_float("EAR_STALL_THRESHOLD", 2.0))
    default_voice: str = field(default_factory=lambda: os.getenv("EAR_VOICE", DEFAULT_VOICE))
    default_llm_mode: str = field(default_factory=lambda: os.getenv("EAR_LLM_MODE", "auto"))
    # 提示模式：resume_stop = 讲者重新开口即停止当前耳语；fixed = 固定提示字数，开口后仍把这段读完
    default_hint_mode: str = field(default_factory=lambda: os.getenv("EAR_HINT_MODE", "resume_stop"))
    default_hint_chars: int = field(default_factory=lambda: _env_int("EAR_HINT_CHARS", 16))
    # 使用场景：speech = 演讲/汇报提词；recite = 背诵助记（稿件已收起，卡顿时递进提示）
    default_scene_mode: str = field(default_factory=lambda: os.getenv("EAR_SCENE_MODE", "speech"))

    # 本地神经语音合成（sherpa-onnx + Piper / MeloTTS）
    tts_model_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_TTS_MODEL_DIR", str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "vits-melo-tts-zh_en")
    )))
    tts_piper_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_TTS_PIPER_DIR", str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "vits-piper-zh_CN-xiao_ya-medium")
    )))
    tts_num_threads: int = field(default_factory=lambda: _env_int("EAR_TTS_THREADS", 8))
    # 并行保底声道：Piper 额外克隆一份轻量引擎专门合成“原句保底”，与 LLM 改写声道互不阻塞
    tts_speculative_lane: bool = field(default_factory=lambda: os.getenv("EAR_TTS_SPECULATIVE", "1") not in ("0", "false", "False"))
    # 滑动前瞻预合成：讲到当前句时后台预合成后续若干句，卡壳时直接命中缓存 (<50ms)
    tts_lookahead_cues: int = field(default_factory=lambda: max(0, min(5, _env_int("EAR_TTS_LOOKAHEAD_CUES", 2))))
    # TTS 磁盘缓存 LRU 上限
    tts_cache_max_files: int = field(default_factory=lambda: max(20, _env_int("EAR_TTS_CACHE_MAX_FILES", 500)))
    tts_cache_max_mb: int = field(default_factory=lambda: max(10, _env_int("EAR_TTS_CACHE_MAX_MB", 200)))

    # Ollama 本地模型
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
    ollama_timeout_ms: int = field(default_factory=lambda: _env_int("EAR_LLM_TIMEOUT_MS", 800))
    llm_prewarm: bool = field(default_factory=lambda: os.getenv("EAR_LLM_PREWARM", "1") not in ("0", "false", "False"))
    # 卡顿时 LLM 与保底原句并行：LLM 只在这个预算内返回才采用改写句，否则直接播原句
    llm_parallel: bool = field(default_factory=lambda: os.getenv("EAR_LLM_PARALLEL", "1") not in ("0", "false", "False"))
    llm_parallel_ms: int = field(default_factory=lambda: _env_int("EAR_LLM_PARALLEL_MS", 260))

    # OpenAI 兼容 API（可选）
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "").rstrip("/"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", ""))

    # Ollama JSON Schema 结构化约束输出（第一层格式约束；语义护栏仍由业务解析器执行）
    llm_json_schema_enabled: bool = field(default_factory=lambda: os.getenv("EAR_LLM_JSON_SCHEMA", "1") not in ("0", "false", "False"))

    # P0-1 WebRTC AEC3 回声消除 + 双讲检测（桌面端外放耳语时保持收音并支持打断）
    aec3_enabled: bool = field(default_factory=lambda: os.getenv("EAR_AEC3_ENABLED", "1") not in ("0", "false", "False"))
    aec3_stream_delay_ms: int = field(default_factory=lambda: _env_int("EAR_AEC3_STREAM_DELAY_MS", 0))
    aec3_double_talk_ratio: float = field(default_factory=lambda: _env_float("EAR_AEC3_DT_RATIO", 0.38))
    aec3_min_speech_prob: float = field(default_factory=lambda: _env_float("EAR_AEC3_MIN_SPEECH_PROB", 0.45))

    # P0-2 开放词表 KWS 独立关键词检测通道（不依赖流式 ASR 转写文本的命令快通道）
    kws_enabled: bool = field(default_factory=lambda: os.getenv("EAR_KWS_ENABLED", "1") not in ("0", "false", "False"))
    kws_model_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_KWS_MODEL_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"),
    )))
    kws_custom_keywords: str = field(default_factory=lambda: os.getenv("EAR_KWS_CUSTOM_KEYWORDS", ""))
    kws_num_threads: int = field(default_factory=lambda: max(1, _env_int("EAR_KWS_THREADS", 1)))
    kws_keywords_threshold: float = field(default_factory=lambda: _env_float("EAR_KWS_THRESHOLD", 0.25))
    kws_keywords_score: float = field(default_factory=lambda: _env_float("EAR_KWS_SCORE", 1.0))
    kws_num_trailing_blanks: int = field(default_factory=lambda: max(1, _env_int("EAR_KWS_TRAILING_BLANKS", 1)))
    kws_cooldown_s: float = field(default_factory=lambda: _env_float("EAR_KWS_COOLDOWN_S", 1.6))
    kws_require_asr_confirm_en: bool = field(default_factory=lambda: os.getenv("EAR_KWS_CONFIRM_EN", "1") not in ("0", "false", "False"))

    # P1-4 声学-文本多模态卡壳融合 + SenseVoice 情绪/事件特征
    stall_fusion_enabled: bool = field(default_factory=lambda: os.getenv("EAR_STALL_FUSION", "1") not in ("0", "false", "False"))
    stall_fusion_model_path: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_STALL_FUSION_MODEL",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "stall_fusion_clf.joblib"),
    )))
    stall_fusion_threshold: float = field(default_factory=lambda: _env_float("EAR_STALL_FUSION_THRESHOLD", 0.62))
    sensevoice_enabled: bool = field(default_factory=lambda: os.getenv("EAR_SENSEVOICE_ENABLED", "1") not in ("0", "false", "False"))
    sensevoice_model_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_SENSEVOICE_MODEL_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "sense-voice-int8"),
    )))
    sensevoice_num_threads: int = field(default_factory=lambda: max(1, _env_int("EAR_SENSEVOICE_THREADS", 2)))

    # P2-6 Kokoro-82M TTS 与 pyannote 重叠语音检测/说话人分离
    tts_kokoro_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_TTS_KOKORO_DIR",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "kokoro-int8-multi-lang-v1_0"),
    )))
    overlap_guard_enabled: bool = field(default_factory=lambda: os.getenv("EAR_OVERLAP_GUARD", "1") not in ("0", "false", "False"))
    pyannote_model_path: Path = field(default_factory=lambda: Path(os.getenv(
        "EAR_PYANNOTE_MODEL",
        str(Path(os.getenv("EAR_MODELS_DIR", str(ROOT_DIR / "models"))) / "pyannote-segmentation-3-0" / "model.int8.onnx"),
    )))
    overlap_threshold: float = field(default_factory=lambda: _env_float("EAR_OVERLAP_THRESHOLD", 0.45))
    overlap_window_ms: int = field(default_factory=lambda: _env_int("EAR_OVERLAP_WINDOW_MS", 4000))
    # P1-5 LoRA 领域微调模型（在 Ollama 中注册的模型名，留空=不使用；不存在时自动回退默认模型）
    lora_model_name: str = field(default_factory=lambda: os.getenv("EAR_LORA_MODEL", ""))
    lora_tasks_enabled: bool = field(default_factory=lambda: os.getenv("EAR_LORA_TASKS_ENABLED", "1") not in ("0", "false", "False"))

    # 离线识别不可用时是否允许纯文本演示（仍会加载模型）
    version: str = "2.1.0"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
(settings.data_dir / "audio").mkdir(parents=True, exist_ok=True)
(settings.data_dir / "cache").mkdir(parents=True, exist_ok=True)

# 启动时把环境中的变量同步回 settings 字段（便于实例化后修改）
for _name in (
    "ollama_base_url", "ollama_model", "ollama_timeout_ms", "default_threshold",
    "default_voice", "default_llm_mode", "default_hint_mode", "default_hint_chars", "default_scene_mode",
    "openai_base_url", "openai_api_key", "openai_model",
):
    _val = os.getenv("EAR_SETTINGS_" + _name.upper())
    if _val is not None and hasattr(settings, _name):
        _cur = getattr(settings, _name)
        try:
            setattr(settings, _name, type(_cur)(_val) if not isinstance(_cur, bool) else _val not in ("0", "false", "False"))
        except Exception:
            pass
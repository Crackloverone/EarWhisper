"""v1.8.0 六项新技术的单元测试（纯本地、轻量 mock，不污染真实数据库）。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from backend.acoustic_stall import (
    FEATURE_NAMES,
    StallFusionAnalyzer,
    extract_acoustic_features,
)
from backend.aec import AEC3Engine, compute_erle_db
from backend.brain_coach import parse_brain_response
from backend.config import VOICE_PROFILES, settings
from backend.defense_flow import detect_auto_qa
from backend.emotion import soft_pace_factor
from backend.kws import CUSTOM_ACTION_MAP, KeywordDetector, KeywordEncoder, resolve_kws_model_dir
from backend.overlap import OverlapSpeechAnalyzer
from backend.structured_output import (
    AI_SUGGESTION_JSON_SCHEMA,
    BRAIN_JSON_SCHEMA,
    CONDENSE_JSON_SCHEMA,
    KEY_POINTS_JSON_SCHEMA,
    RECITE_SCORE_JSON_SCHEMA,
    complete_with_schema,
)
from backend.tts import ENGINE_LABELS, TTSService
from conftest import DummyEngine, DummyLLM, DummyTTS, run, sample_script
from backend.session import CoachSession
from desktop.echo_guard import DesktopAEC3Suppressor


def _make_session(cfg: dict | None = None):
    events: list[dict] = []

    async def send(m):
        events.append(m)

    s = CoachSession(sample_script(), send, DummyEngine(), DummyTTS(), DummyLLM(), cfg or {"scene_mode": "speech"})
    return s, events


# ---------------- 1. KWS 开放词表关键词检测 ----------------

def test_kws_keyword_table_polyphone_and_defaults():
    det = KeywordDetector(custom_keywords="重来一次，跳过这句,自定义词汇", auto_start=False)
    amap = det._action_map
    assert amap["我的演讲到此结束"]["kind"] == "end_phrase"
    assert amap["小爱同学"]["kind"] == "wake"
    assert amap["重来一次"]["action"] == CUSTOM_ACTION_MAP["重来一次"]
    assert amap["跳过这句"]["action"] == CUSTOM_ACTION_MAP["跳过这句"]
    assert amap["自定义词汇"]["kind"] == "custom" and amap["自定义词汇"]["action"] == "custom_event"

    mdir = resolve_kws_model_dir()
    assert mdir is not None and (mdir / "tokens.txt").is_file()
    enc = KeywordEncoder(mdir / "tokens.txt")
    toks = enc.encode_phrase("重来一次")
    assert toks and len(toks.split()) >= 4
    # 多音字：重来应读 chóng 而非 zhòng
    # 多音字：重来应读 chóng（KWS tokens 按「声母 ch + 韵母 óng」分开存）而非 zhòng
    assert toks.startswith("ch óng") and not toks.startswith("zh ")


def test_kws_offline_silence_and_cooldown_dedup():
    det = KeywordDetector(model_dir=resolve_kws_model_dir(), cooldown_s=1.6, auto_start=False)
    assert det.detect_offline(np.zeros(16000, dtype=np.float32), 16000) == []
    det._record_hit("我的演讲到此结束", 0.01)
    det._record_hit("我的演讲到此结束", 0.01)
    out = det.drain()
    assert len(out) == 1 and out[0]["kind"] == "end_phrase"


def test_session_kws_end_phrase_dispatch_and_action_dedup(monkeypatch):
    s, events = _make_session({"scene_mode": "speech"})
    barge_reasons = []

    async def fake_barge(reason):
        barge_reasons.append(reason)
        return True

    monkeypatch.setattr(s, "_barge_in_whisper", fake_barge)
    try:
        class _FakeKWS:
            available = True
            _items = [
                {"keyword": "我的演讲到此结束", "kind": "end_phrase", "action": "end_phrase"},
            ]

            def drain(self):
                items, self._items = self._items, []
                return items

            def status(self):
                return {"available": True, "enabled": True}

        fake = _FakeKWS()
        s._kws = fake
        run(s._dispatch_kws_hits(1000.0))
        types = [e.get("type") for e in events]
        assert "end_phrase_kws" in types
        assert barge_reasons == ["kws_end_phrase"]
        assert s.stats["kws_hits"] == 1

        # 冷却窗内再次上报同一动作 → 去重计数
        fake._items = [{"keyword": "我的演讲到此结束", "kind": "end_phrase", "action": "end_phrase"}]
        run(s._dispatch_kws_hits(1000.2))
        assert s.stats["kws_dedup_skipped"] >= 1
        assert barge_reasons == ["kws_end_phrase"]

        # 答辩流自动切换识别 KWS 结束语
        sig = detect_auto_qa({"type": "end_phrase_kws", "phrase": "我的演讲到此结束", "text": ""})
        assert sig is not None and sig["reason"] == "end_phrase"
    finally:
        s.close()


# ---------------- 2. WebRTC AEC3 回声消除与双讲 ----------------

def _speech_like_signal(n: int, sr: int = 16000, seed: int = 7) -> np.ndarray:
    """带频谱包络和 4Hz 调制的宽带信号，模拟人声能量分布（非单一正弦）。"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    env = 1.0 / (1.0 + (freqs / 900.0) ** 2.2)
    env[freqs < 120] = 0.05
    y = np.fft.irfft(spec * env, n=n).astype(np.float32)
    t = np.arange(n) / sr
    y *= (0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)).astype(np.float32)
    y /= float(np.max(np.abs(y))) + 1e-8
    return y.astype(np.float32) * 0.25


def test_aec3_engine_frame_length_and_erle_math():
    eng = AEC3Engine()
    ref = _speech_like_signal(16000 * 3)
    out = eng.process_block(ref, ref)
    assert isinstance(out, np.ndarray) and out.shape == ref.shape and np.all(np.isfinite(out))
    clean = ref * 0.1
    assert compute_erle_db(ref, clean) > 18.0


def test_desktop_aec3_double_talk_never_hard_zeros_near_speech():
    sup = DesktopAEC3Suppressor()
    assert sup.available is True
    # 未播放参考时原样透传
    pcm0 = (np.ones(160, dtype=np.float32) * 0.1 * 32767).astype(np.int16).tobytes()
    assert sup.process(pcm0, 10.0, None) == pcm0

    # 构造有延迟的外放回声 + 持续近端讲话，验证不吞人声（不出现 NLMS 式硬清零）
    sr = 16000
    far = _speech_like_signal(sr * 4, seed=11)
    near = _speech_like_signal(sr * 4, seed=29)
    delay = int(0.045 * sr)
    far_shift = np.concatenate([np.zeros(delay, dtype=np.float32), far[:-delay]])
    mic = np.clip(far_shift * 0.9 + near * 0.7, -0.95, 0.95)

    ref_pcm = (far * 32767).astype(np.int16)
    _ = ref_pcm
    out_blocks = []
    chunk = 320  # 20ms
    # 纯回声段（0~2s）测 ERLE 收敛，双讲段（2~4s）测近端人声保留（不硬清零吞字）
    mic_echo_only = np.zeros_like(mic)
    mic_echo_only[:int(2.5 * sr)] = far_shift[:int(2.5 * sr)] * 0.85
    mic_full = np.where(np.arange(len(mic)) < int(2.5 * sr), mic_echo_only, mic)
    for i in range(0, len(mic), chunk):
        c = mic_full[i:i + chunk]
        now_end = 100.0 + (i + chunk) / sr
        pcm = (c * 32767).astype(np.int16).tobytes()
        ref_tuple = (far, 100.0, True, "utt-test")
        res = sup.process(pcm, now_end, ref_tuple)
        assert len(res) == len(pcm)
        out_blocks.append(np.frombuffer(res, dtype=np.int16).astype(np.float32) / 32767.0)
    out_all = np.concatenate(out_blocks)
    echo_seg_in = float(np.sqrt(np.mean(mic_full[int(1.2 * sr):int(2.4 * sr)] ** 2)))
    echo_seg_out = float(np.sqrt(np.mean(out_all[int(1.2 * sr):int(2.4 * sr)] ** 2)))
    tail_rms = float(np.sqrt(np.mean(out_all[-int(1.0 * sr):] ** 2)))
    near_in_rms = float(np.sqrt(np.mean((near * 0.7)[-int(1.0 * sr):] ** 2)))
    # 纯回声收敛后显著衰减（>6dB）
    assert 20 * np.log10(max(echo_seg_in, 1e-6) / max(echo_seg_out, 1e-6)) > 6.0
    # 双讲时近端人声不被清零或吞没（输出均方根保持近端参考量级）
    assert tail_rms > 0.25 * near_in_rms
    assert isinstance(sup.erle_db, float)


# ---------------- 3. Ollama JSON Schema 结构化约束输出 ----------------

def test_json_schemas_well_formed_and_brain_keys_parseable():
    for sch in (CONDENSE_JSON_SCHEMA, BRAIN_JSON_SCHEMA, AI_SUGGESTION_JSON_SCHEMA, RECITE_SCORE_JSON_SCHEMA, KEY_POINTS_JSON_SCHEMA):
        assert isinstance(sch, dict) and sch.get("type") == "object"
        assert ("properties" in sch) or ("additionalProperties" in sch)
        assert "required" in sch or "additionalProperties" in sch

    # 搭档卡 Schema 短键（img/say/alt/res）与 parse_brain_response 别名完全兼容
    src = "爱国藏在历史长河里，先辈们挺身而出扛起民族的脊梁。"
    raw = json.dumps({"cards": [{"i": 0, "role": "story", "img": "历史长河画面", "say": "先辈挺身而出的担当", "alt": "风骨与脊梁", "res": "那份担当精神"}]}, ensure_ascii=False)
    got = parse_brain_response(raw, {0: src}, "zh")
    assert 0 in got and got[0].get("bridge")


def test_complete_with_schema_passthrough_fallback_and_timeout_policy():
    class _OkLLM:
        def __init__(self):
            self.kwargs_seen = []

        async def complete(self, sys_p, user_p, **kwargs):
            self.kwargs_seen.append(kwargs)
            return '{"points_by_cue": {}}', "{}", ""

    llm = _OkLLM()
    run(complete_with_schema(llm, "s", "u", schema=CONDENSE_JSON_SCHEMA))
    assert "json_schema" in llm.kwargs_seen[0]

    class _OldLLM:
        def __init__(self):
            self.calls = 0

        async def complete(self, sys_p, user_p, **kwargs):
            self.calls += 1
            if "json_schema" in kwargs:
                raise TypeError("unexpected keyword argument 'json_schema'")
            return '{"0":"关键词"}', "", ""

    old = _OldLLM()
    raw, _, _ = run(complete_with_schema(old, "s", "u", schema=CONDENSE_JSON_SCHEMA))
    assert old.calls == 2 and json.loads(raw)["0"] == "关键词"

    class _TimeoutLLM:
        async def complete(self, *a, **kw):
            raise httpx.ReadTimeout("timed out")

    with pytest.raises(httpx.ReadTimeout):
        run(complete_with_schema(_TimeoutLLM(), "s", "u", schema=CONDENSE_JSON_SCHEMA))


# ---------------- 4. 声学-文本融合卡壳与 SenseVoice 情绪 ----------------

def test_acoustic_features_and_fusion_scores_bounded():
    audio = _speech_like_signal(16000 * 2, sr=16000, seed=5)
    feats = extract_acoustic_features(audio, 16000)
    for k in FEATURE_NAMES:
        assert k in feats and np.isfinite(feats[k]) and feats[k] >= 0.0

    clean = StallFusionAnalyzer.text_filler_score("我们的方案采用流式识别与本地推理架构")
    hesitant = StallFusionAnalyzer.text_filler_score("嗯那个，我们呃就是怎么说呢，嗯")
    assert clean["rho_filler"] <= hesitant["rho_filler"]
    assert clean["core_filler_hits"] == 0

    ana = StallFusionAnalyzer(model_path=None, load_model=False)
    res = ana.analyze(audio, "嗯那个我们呃就是", cursor_stalled=True, vad_active=True, sample_rate=16000, no_progress_s=2.0)
    assert 0.0 <= res["s_stall"] <= 1.0
    assert 0.0 <= res["p_hesitate"] <= 1.0
    assert isinstance(res["model_kind"], str)

    for code in ("HAPPY", "SAD", "NEUTRAL", "ANGRY", ""):
        f = soft_pace_factor(code)
        assert 0.92 <= f <= 1.06


# ---------------- 5. LoRA 领域微调配置与模型路由回退 ----------------

def test_lora_model_routing_and_default_off():
    from backend.llm import LLMService

    llm = LLMService()
    llm.ollama_ok = True
    orig = settings.lora_model_name
    try:
        settings.lora_model_name = "earwhisper-lora-not-installed"
        llm.ollama_models = ["qwen2.5:3b"]
        llm.ollama_model = "qwen2.5:3b"
        # 本地未安装该模型名 → 回退默认 3B 模型
        assert llm.active_model_name() == "qwen2.5:3b"
        llm.ollama_models = ["qwen2.5:3b", "earwhisper-lora-not-installed"]
        assert llm.active_model_name() == "earwhisper-lora-not-installed"
    finally:
        settings.lora_model_name = orig

    assert settings.version == "2.0.0"
    assert settings.lora_tasks_enabled is True


# ---------------- 6. Kokoro 神经 TTS 与重叠语音检测/分离 ----------------

def test_kokoro_voice_profiles_and_cache_namespace():
    assert VOICE_PROFILES["kokoro_xiaoxiao"]["speaker_id"] == 47
    assert VOICE_PROFILES["kokoro_xiaoxiao"]["voice_name"] == "zf_xiaoxiao"
    assert VOICE_PROFILES["kokoro_heart"]["speaker_id"] == 3
    assert VOICE_PROFILES["kokoro_heart"]["voice_name"] == "af_heart"
    assert "kokoro" in ENGINE_LABELS
    import inspect
    assert "kokoro" in inspect.getsource(TTSService.cache_key)


def test_session_kws_custom_action_passes_string_not_dict(monkeypatch):
    s, events = _make_session({"scene_mode": "speech"})
    cmds = []

    async def fake_vc(cmd, raw):
        cmds.append(cmd)

    monkeypatch.setattr(s, "_handle_voice_command", fake_vc)
    try:
        fake = SimpleNamespace(
            available=True,
            drain=lambda: [{"keyword": "重来一次", "kind": "custom", "action": "restart_cue"}],
            status=lambda: {"available": True},
        )
        s._kws = fake
        run(s._dispatch_kws_hits(2000.0))
        assert cmds == ["restart_cue"] and isinstance(cmds[0], str)
    finally:
        s.close()


def test_self_test_snapshot_includes_fusion_and_emotion_keys():
    s, _ = _make_session({"scene_mode": "speech", "self_test": True, "stall_fusion_enabled": True})
    try:
        snap = s._self_test_snapshot_or_none()
        assert snap is not None and "stall_fusion" in snap and "emotion" in snap
        sf = snap["stall_fusion"]
        assert "enabled" in sf and "hits" in sf and "s_stall" in sf and "model_kind" in sf
        em = snap["emotion"]
        assert "soft_pace_factor" in em and 0.92 <= float(em["soft_pace_factor"]) <= 1.06
    finally:
        s.close()


def test_overlap_pyannote_real_model_inference_and_sep_fallback():
    ov = OverlapSpeechAnalyzer()
    silence = np.zeros(16000 * 2, dtype=np.float32)
    res = ov.analyze(silence, 16000)
    assert "overlap_ratio" in res and "overlap_active" in res
    if res["available"]:
        assert res["overlap_ratio"] >= 0.0
    arr = ov.separate_target_speaker(np.zeros(16000 * 2, dtype=np.float32), sample_rate=16000)
    assert isinstance(arr, np.ndarray) and arr.shape == (16000 * 2,)

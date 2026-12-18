"""滑动前瞻预合成（Lookahead Pre-TTS）与 TTS 磁盘缓存 LRU 淘汰测试。"""
import asyncio
import os
import time
from pathlib import Path

from backend.script_model import build_script
from backend.session import CoachSession
from backend.tts import TTSService
from conftest import DummyEngine, DummyLLM, run


def _write_wav(path: Path, size_bytes: int, mtime: float) -> None:
    path.write_bytes(b"RIFF" + b"\x00" * max(64, size_bytes - 4))
    os.utime(path, (mtime, mtime))


def test_tts_cache_lru_evicts_oldest_files_by_count_and_size(tmp_path):
    svc = TTSService(audio_dir=tmp_path, max_cache_files=3, max_cache_mb=1, load_engines=False)
    now = time.time()
    for i in range(5):
        _write_wav(tmp_path / f"f{i}.wav", 1024, now - 100 + i * 10)

    stats = svc.cache_stats()
    assert stats["files"] == 5

    res = svc.evict_cache(force=True)
    assert res["removed_files"] == 2
    remaining = sorted(p.name for p in tmp_path.glob("*.wav"))
    assert remaining == ["f2.wav", "f3.wav", "f4.wav"]

    # 按字节上限淘汰：设置 2048 字节上限（用内部属性模拟小容量），只保留最新 2 个
    svc.max_cache_bytes = 2200
    res2 = svc.evict_cache(force=True)
    assert res2["removed_files"] == 1
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == ["f3.wav", "f4.wav"]

    cleared = svc.clear_cache()
    assert cleared["removed_files"] == 2
    assert cleared["cache"]["files"] == 0


def test_tts_lookahead_cancels_stale_jobs_and_selects_lane(tmp_path):
    svc = TTSService(audio_dir=tmp_path, max_cache_files=50, max_cache_mb=50, load_engines=False)
    # 注入轻量虚拟引擎（不启动工作线程，直接检查优先队列与取消状态）
    svc.available = True
    svc._engines = {
        "piper": {"tts": object(), "tts_spec": object(), "sample_rate": 22050, "label": "Piper"},
        "melo": {"tts": object(), "tts_spec": None, "sample_rate": 24000, "label": "Melo"},
    }

    # 1) Piper（小雅）走 spec 声道
    n1 = svc.enqueue_lookahead(["第一句", "第二句"], voice="xiaoya", speed=0)
    assert n1 == 2
    assert len(svc._heap_spec) == 2
    assert len(svc._heap) == 0

    # 2) 跳稿后更新窗口：旧的“第一句”“第二句”应被取消，只保留新窗口
    n2 = svc.enqueue_lookahead(["第五句", "第六句"], voice="xiaoya", speed=0)
    assert n2 == 2
    active_texts = sorted(j.text for j in svc._jobs.values() if j.state == "pending")
    assert active_texts == ["第五句", "第六句"]

    # 3) MeloTTS（小语）无 spec 声道，走 main 声道且 priority=2（低于实时耳语 priority=0）
    n3 = svc.enqueue_lookahead(["小语下一句"], voice="xiaoyu", speed=0)
    assert n3 == 1
    prio, _seq, job = svc._heap[-1]
    assert prio == 2
    assert job.lane == "main"
    assert job.text == "小语下一句"


class RecordingLookaheadTTS:
    """模拟支持滑动前瞻与缓存命中的 TTS 服务。"""

    def __init__(self, audio_dir: Path):
        self.audio_dir = audio_dir
        self.available = True
        self.voices = ["xiaoya", "xiaoyu"]
        self.error = None
        self.lookahead_calls = []
        self.cached_texts = set()

    def supports_speculative(self, voice: str) -> bool:
        return voice == "xiaoya"

    def cache_key(self, text: str, voice: str = "xiaoya", speed: int = 0) -> str:
        return f"k{abs(hash((text, voice, speed))) % 1000000:06d}"

    def url_for(self, text: str, voice: str = "xiaoya", speed: int = 0) -> str:
        return f"/api/audio/{self.cache_key(text, voice, speed)}.wav"

    def is_cached(self, text: str, voice: str = "xiaoya", speed: int = 0) -> bool:
        return (text.strip(), voice, speed) in self.cached_texts

    def enqueue_lookahead(self, texts, voice: str = "xiaoya", speed: int = 0) -> int:
        self.lookahead_calls.append((list(texts), voice, speed))
        for t in texts:
            self.cached_texts.add((t.strip(), voice, speed))
            p = self.audio_dir / f"{self.cache_key(t, voice, speed)}.wav"
            p.write_bytes(b"RIFF" + b"\x00" * 64)
        return len(texts)

    async def ensure_async(self, text: str, voice: str = "xiaoya", speed: int = 0,
                           timeout: float = 8.0, priority: int = 0, lane: str = "main"):
        p = self.audio_dir / f"{self.cache_key(text, voice, speed)}.wav"
        if not p.exists():
            await asyncio.sleep(0.05)
            p.write_bytes(b"RIFF" + b"\x00" * 64)
        return p


def test_session_lookahead_prewarms_melotts_and_hits_cache_under_50ms(tmp_path):
    script = build_script("各位老师好，我是今天的答辩人。下面我汇报系统设计。第三句是实验结果。")
    tts = RecordingLookaheadTTS(tmp_path)

    async def scene():
        events = []

        async def send(m):
            events.append(m)

        s = CoachSession(
            script, send, DummyEngine(), tts, DummyLLM(delay=0.0),
            {"threshold": 1.0, "llm_mode": "script", "voice": "xiaoyu", "repeat_limit": 1},
        )
        s.start_ticker()
        try:
            await s.start()
            # 启动时即应前瞻预合成（小语 MeloTTS 预合成当前句 + 下 1 句）
            assert len(tts.lookahead_calls) >= 1
            first_texts, first_voice, _ = tts.lookahead_calls[0]
            assert first_voice == "xiaoyu"
            assert script.cues[0].text in first_texts
            assert script.cues[1].text in first_texts

            # 讲完第 1 句后卡顿，应直接命中前瞻缓存，<50ms 出声
            await s.sim_text("各位老师好我是今天的答辩人", final=True)
            s.sim_settle()
            deadline = time.monotonic() + 3.0
            whisper = None
            while time.monotonic() < deadline:
                found = [e for e in events if e.get("type") == "whisper"]
                if found:
                    whisper = found[-1]
                    break
                await asyncio.sleep(0.03)
            assert whisper is not None
            assert whisper["text"] == script.cues[1].text
            assert whisper["tts_cached"] is True
            assert whisper["tts_ms"] < 50
        finally:
            s.close()

    run(scene())

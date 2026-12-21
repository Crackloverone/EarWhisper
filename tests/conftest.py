"""pytest 公共夹具：不加载大模型，用轻量替身覆盖对齐、卡顿检测与协议逻辑。"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.llm import Hint  # noqa: E402
from backend.script_model import SAMPLE_SCRIPTS, build_script, normalize_text  # noqa: E402
from backend.session import CoachSession  # noqa: E402


class DummyInfo:
    asr_ready = False
    asr_model = "dummy"
    asr_type = "none"
    vad_ready = False
    error = ""

    def to_dict(self):
        return {"asr_ready": False, "asr_model": "dummy", "asr_type": "none", "vad_ready": False, "error": ""}


class DummyEngine:
    vad = None
    info = DummyInfo()

    def new_stream(self):
        return object()

    def reset_stream(self, stream):
        pass

    def accept_and_decode(self, stream, samples):
        return "", False


class DummyTTS:
    available = False
    voices = []
    error = None

    def path_for(self, text, voice="xiaoyu", speed=0):
        return Path(__file__).with_name("_never_exists_.wav")

    def cache_key(self, text, voice="xiaoyu", speed=0):
        return "dummykey"

    def url_for(self, text, voice="xiaoyu", speed=0):
        return None

    async def ensure_async(self, text, voice="xiaoyu", speed=0, timeout=8.0, priority=0, lane="main"):
        return None

    def ensure(self, text, voice="xiaoyu", speed=0, timeout=8.0, priority=0, lane="main"):
        return None

    def close(self):
        pass


class DummyLLM:
    """不联网的提词替身：按真实规则从当前句剩余文本 / 下一句里取提词。"""

    def __init__(self, delay=0.02, provider="script"):
        self.delay = delay
        self.provider = provider
        self.calls = []

    async def suggest(self, script, cue_index, pos, mode="auto", timeout_ms=None):
        self.calls.append((cue_index, pos))
        if self.delay:
            await asyncio.sleep(self.delay)
        ci = max(0, min(len(script.cues) - 1, cue_index))
        cue = script.cues[ci]
        next_cue = script.cues[ci + 1] if ci + 1 < len(script.cues) else None
        remaining = script.remaining_text(ci, pos)
        progress = script.cue_progress_at(pos)
        if next_cue and (progress >= 0.86 or len(normalize_text(remaining)) <= 3):
            target = next_cue
            text = next_cue.text
        else:
            target = cue
            text = (remaining or cue.text).strip()
        return Hint(text=text, provider=self.provider, model="dummy", latency_ms=5,
                    grounded=True, fallback=False, fallback_reason="", target_cue=target.index)

    def status(self):
        return {
            "available": False,
            "providers": [],
            "ollama": {"available": False, "model": "", "models": [], "prewarmed": False, "warming": False},
            "api": {"available": False, "base_url": "", "model": ""},
            "timeout_ms": 800,
            "error": "",
        }

    async def refresh_status(self):
        pass

    async def close(self):
        pass


def sample_script():
    item = SAMPLE_SCRIPTS[0]
    return build_script(item["text"], title=item["title"], scene=item["scene"], source="sample", script_id=item["id"])


def cue_norm(script, index):
    return script.cues[index].norm


class SessionHarness:
    def __init__(self, session, events):
        self.session = session
        self.events = events

    def of(self, kind):
        return [m for m in self.events if m.get("type") == kind]

    async def wait(self, predicate, timeout=5.0, interval=0.03):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate(self)
            if value:
                return value
            await asyncio.sleep(interval)
        return predicate(self)

    async def wait_type(self, kind, timeout=5.0, where=None):
        def check(h):
            found = [m for m in h.of(kind) if (where(m) if where else True)]
            return found[-1] if found else None
        return await self.wait(check, timeout=timeout)


def make_harness(config=None, llm=None, script=None):
    script = script or sample_script()
    events = []

    async def send(message):
        events.append(message)

    cfg = {
        "threshold": 1.5,
        "llm_mode": "script",
        "voice": "xiaoyu",
        "speed": 0,
        "whisper_enabled": True,
        "repeat_limit": 1,
    }
    if config:
        cfg.update(config)
    session = CoachSession(script, send, DummyEngine(), DummyTTS(), llm or DummyLLM(delay=0.02), cfg)
    session.start_ticker()
    return SessionHarness(session, events)


@pytest.fixture
def harness_factory():
    created = []

    def _factory(config=None, llm=None, script=None):
        h = make_harness(config=config, llm=llm, script=script)
        created.append(h)
        return h

    yield _factory
    for h in created:
        h.session.close()


def run(coro):
    return asyncio.run(coro)
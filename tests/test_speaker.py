"""声纹门控测试：开局记录讲者声纹，非讲者声音不进入识别与对齐。"""
import asyncio
import numpy as np

from backend.script_model import build_script
from backend.session import CoachSession
from backend.speaker import SpeakerGate
from conftest import DummyTTS, DummyLLM, DummyInfo, run


class FakeVerifier:
    """用音量区分两个“说话人”：小音量=讲者，大音量=其他人。"""
    available = True

    def embed(self, samples):
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return None
        v = np.array([1.0, 0.0] if float(np.mean(x)) < 0.15 else [0.0, 1.0], dtype=np.float32)
        return v

    def status(self):
        return {"enabled": True, "available": True}


class FakeVadEngine:
    class Info:
        asr_ready = True
        asr_model = "fake"
        asr_type = "fake"
        vad_ready = False
        error = ""
        final_ready = False

        def to_dict(self):
            return {"asr_ready": True, "asr_model": "fake", "asr_type": "fake", "vad_ready": False, "error": ""}

    vad = None
    info = Info()

    def __init__(self):
        self.fed = []
        self.streams = 0

    def new_stream(self):
        self.streams += 1
        return object()

    def reset_stream(self, stream):
        pass

    def accept_and_decode(self, stream, samples):
        amp = float(np.mean(np.abs(samples)))
        self.fed.append(round(amp, 3))
        if amp >= 0.15:
            # 其他人在说稿本里后面才会出现的内容；若门控失效会错误推进
            return "首先我想请大家想象一个场景", False
        return "各位老师好我是今天的答辩人", False


def _pcm(amp, n=320):
    return (np.full(n, amp * 32767.0, dtype=np.float32)).astype("<i2").tobytes()


def test_speaker_gate_enrolls_rejects_and_replays():
    gate = SpeakerGate(FakeVerifier(), threshold=0.36, enroll_seconds=0.5, probe_seconds=0.35)
    user = np.full(800, 0.05, dtype=np.float32)
    other = np.full(800, 0.25, dtype=np.float32)

    actions = [gate.feed(user, True)["action"] for _ in range(10)]
    assert actions == ["pass"] * 10
    assert gate.enrolled and gate.status == "verified"
    assert gate.voiceprint is not None

    # 同一讲者继续：每 0.35s 窗口校验通过
    evs = [gate.feed(user, True) for _ in range(7)]
    assert any(e["event"] == "window_ok" for e in evs)
    assert gate.status == "verified"

    # 其他人出现：满一个窗口后被拒绝；后续小声/大声都 drop
    evs = [gate.feed(other, True) for _ in range(7)]
    assert any(e["action"] == "reject" for e in evs)
    assert gate.status == "rejected"
    assert gate.rejected_count == 1
    assert gate.feed(other, True)["action"] == "drop"

    # 讲者回来：攒满一个窗口后返回 replay，把这段补送 ASR
    evs = [gate.feed(user, True) for _ in range(7)]
    replay = [e for e in evs if e["action"] == "replay"]
    assert len(replay) == 1
    assert gate.status == "verified"
    buf = replay[0]["samples"]
    assert buf.size >= gate.probe_target
    assert float(np.mean(buf)) < 0.15


def test_session_ignores_other_speaker_and_rolls_back_progress():
    script = build_script("各位老师好，我是今天的答辩人。首先，我想请大家想象一个场景。第三句用来确认进度不会被非讲者推进。")

    async def scene():
        events = []

        async def send(m):
            events.append(m)

        engine = FakeVadEngine()
        s = CoachSession(script, send, engine, DummyTTS(), DummyLLM(), {"voice": "xiaoya", "llm_mode": "script"},
                         speaker=FakeVerifier())
        await s.start()
        try:
            # 开局约 2 秒讲者本人语音：静默完成声纹登记，并正常进入识别/对齐
            for _ in range(105):
                await s.feed_audio(_pcm(0.05))
            assert s.speaker_gate.enrolled is True
            assert s.aligner.pos > 0
            pos_after_enroll = s.aligner.pos

            # 另一个人说了一句稿本后面的内容：窗口满 0.7s 后应被拒绝并回滚
            fed_before_other = len(engine.fed)
            for _ in range(35):
                await s.feed_audio(_pcm(0.25))
            await asyncio.sleep(0.05)
            assert s.stats["speaker_rejected"] >= 1
            assert s.aligner.pos == pos_after_enroll, "非讲者声音推进的进度必须被回滚"
            assert s.partial == ""
            assert any(ev.get("kind") == "speaker" and "忽略" in ev.get("title", "") for ev in s.events)

            # 被拒绝之后继续说话：音频不再送入 ASR
            fed_after_reject = len(engine.fed)
            assert fed_after_reject <= fed_before_other + 35
            for _ in range(20):
                await s.feed_audio(_pcm(0.25))
            assert len(engine.fed) == fed_after_reject, "门控拒绝期间不得再喂 ASR"

            # 停顿约 0.5 秒后讲者回来：清空混合窗口，重新攒满 0.7s 后匹配成功并补送 ASR
            for _ in range(25):
                await s.feed_audio(_pcm(0.0))
            for _ in range(36):
                await s.feed_audio(_pcm(0.05))
            await asyncio.sleep(0.05)
            assert s.speaker_gate.status == "verified"
            assert any(ev.get("type") == "speaker" and ev.get("accepted") is True for ev in events)
            assert len(engine.fed) > fed_after_reject
        finally:
            s.close()

    run(scene())
"""背压保护与音频序号完整性测试（Round 4.1 任务二故障注入）。

覆盖：ASR 处理慢于输入、实时处理队列达到容量、磁盘写入失败/延迟、
重复音频帧、音频序号缺失。所有丢失必须可检测、可定位、可统计。
"""
import asyncio
import json
import struct
import time

import pytest

from backend.recorder import SessionRecorder
from conftest import make_harness


def pcm_frame(value=100):
    return struct.pack("<" + "h" * 320, *([value] * 320))


class TestRealtimeBackpressure:
    def test_slow_asr_skips_realtime_but_keeps_timeline(self):
        """ASR 处理速度低于输入：实时识别跳过（计数），时间轴样本计数不受影响。"""
        async def run():
            h = make_harness(config={"threshold": 1.5, "repeat_limit": 1, "llm_mode": "script"})
            s = h.session
            # 放慢处理：每帧 30ms（输入 20ms → 并发喂入时积压持续增长）
            orig = s._process_audio_sync
            def slow_proc(samples, now):
                time.sleep(0.03)
                return orig(samples, now)
            s._process_audio_sync = slow_proc
            await s.start()
            # 并发喂入 150 帧（模拟洪泛：WS 逐帧到达时在途处理未完成）
            await asyncio.gather(*[s.feed_audio(pcm_frame()) for _ in range(150)])
            assert s.audio_offset_samples == 150 * 320, "时间轴计数不得受背压影响"
            skipped = s.stats.get("realtime_skipped", 0)
            assert skipped > 0, "处理积压时应跳过识别（背压生效）"
            assert s._audio_inflight <= 25, "在途帧数应受上限约束"
            s.close()
        asyncio.run(run())


class TestRecorderSeqTracking:
    def test_duplicate_frames_counted_and_skipped(self, tmp_path):
        rec = SessionRecorder("bp1", tmp_path, enabled=True)
        rec.start()
        for seq in range(10):
            rec.feed(pcm_frame(), seq)
        rec.feed(pcm_frame(), 5)                      # 重复帧
        rec.feed(pcm_frame(), 3)                      # 再次重复
        st = rec.finalize()
        assert st["total_samples"] == 10 * 320, "重复帧不得重复写入"
        manifest = json.loads((tmp_path / "defense" / "bp1" / "manifest.json").read_text("utf-8"))
        assert manifest["duplicates"] == 2
        reasons = [m["reason"] for m in manifest["markers"]]
        assert reasons.count("duplicate_frame_seq_5") == 1

    def test_missing_frames_record_gap(self, tmp_path):
        rec = SessionRecorder("bp2", tmp_path, enabled=True)
        rec.start()
        for seq in range(10):
            rec.feed(pcm_frame(), seq)
        rec.feed(pcm_frame(), 15)                     # 缺 10..14（5 帧）
        st = rec.finalize()
        manifest = json.loads((tmp_path / "defense" / "bp2" / "manifest.json").read_text("utf-8"))
        missing = [g for g in manifest["gaps"] if "missing_frames" in g["reason"]]
        assert len(missing) == 1
        assert missing[0]["reason"] == "missing_frames_5"
        assert missing[0]["start_sample"] == 10 * 320
        assert missing[0]["end_sample"] == 15 * 320
        assert st["total_samples"] == 11 * 320
        # 统计口径修正：缺号样本计入时间轴占位，不压缩后续定位
        assert manifest["received_samples"] == 11 * 320
        assert manifest["missing_samples"] == 5 * 320
        assert manifest["timeline_samples"] == 16 * 320
        assert st["timeline_samples"] == 16 * 320

    def test_unit_sample_start_is_contiguous_across_mb_boundary(self, tmp_path):
        """统计口径修正：1MB 写单元按 640B 整帧触发（实际 1,048,960B = 524,480 样本），
        manifest 的 sample_start 必须是已写累计样本数，而非 seq × 524,288。"""
        rec = SessionRecorder("bp_units", tmp_path, enabled=True)
        rec.start()
        for seq in range(2000):                       # 2000 × 320 = 640,000 样本 > 1 个写单元
            rec.feed(pcm_frame(), seq)
            if seq % 10 == 9:                     # 给写线程追赶时间，避免触发队列满丢弃
                time.sleep(0.002)
        rec.finalize()
        manifest = json.loads((tmp_path / "defense" / "bp_units" / "manifest.json").read_text("utf-8"))
        units = manifest["units"]
        assert len(units) == 2
        assert units[0]["sample_start"] == 0
        assert units[1]["sample_start"] == units[0]["sample_count"]
        assert sum(u["sample_count"] for u in units) == manifest["total_samples"] == 2000 * 320

    def test_reconnect_with_seq_restart_not_treated_as_duplicates(self, tmp_path):
        """断线重连后前端采集器重建、序号从 0 重新计数：
        新序号纪元不得被误判为重复帧丢弃，并留下 seq_epoch_reset 标记。"""
        rec = SessionRecorder("bp_reconn", tmp_path, enabled=True)
        rec.start()
        for seq in range(10):
            rec.feed(pcm_frame(), seq)
        rec.mark_disconnect()
        rec.mark_reconnect()
        for seq in range(0, 5):                       # 新采集器序号重新从 0 开始
            rec.feed(pcm_frame(), seq)
        st = rec.finalize()
        manifest = json.loads((tmp_path / "defense" / "bp_reconn" / "manifest.json").read_text("utf-8"))
        assert st["total_samples"] == 15 * 320, "重连后的 5 帧必须被写入，不得计为重复帧"
        assert manifest["duplicates"] == 0
        reasons = [m["reason"] for m in manifest["markers"]]
        assert "seq_epoch_reset_to_0" in reasons
        assert manifest["timeline_samples"] == 15 * 320

    def test_out_of_order_frames_treated_as_duplicates(self, tmp_path):
        rec = SessionRecorder("bp3", tmp_path, enabled=True)
        rec.start()
        for seq in range(10):
            rec.feed(pcm_frame(), seq)
        rec.feed(pcm_frame(), 8)                      # 乱序晚到 → 重复
        rec.finalize()
        manifest = json.loads((tmp_path / "defense" / "bp3" / "manifest.json").read_text("utf-8"))
        assert manifest["duplicates"] == 1

    def test_legacy_frames_without_seq_not_tracked(self, tmp_path):
        rec = SessionRecorder("bp4", tmp_path, enabled=True)
        rec.start()
        for _ in range(5):
            rec.feed(pcm_frame())                     # 无序号（旧协议）
        st = rec.finalize()
        assert st["total_samples"] == 5 * 320
        manifest = json.loads((tmp_path / "defense" / "bp4" / "manifest.json").read_text("utf-8"))
        assert manifest["duplicates"] == 0 and manifest["gaps"] == []


class TestRecorderFaultInjection:
    def test_write_failure_records_gap(self, tmp_path, monkeypatch):
        rec = SessionRecorder("fi1", tmp_path, enabled=True)
        rec.start()
        rec.feed(pcm_frame())
        # 写盘失败注入：把 flush 的写文件换成抛异常
        def boom(self, data):
            raise OSError("disk full")
        monkeypatch.setattr("backend.recorder.Path.write_bytes", boom)
        # 凑满 1MB 触发一次 flush（快速灌 2000 帧）
        for seq in range(2000):
            rec.feed(pcm_frame(), seq)
        st = rec.finalize()
        manifest = json.loads((tmp_path / "defense" / "fi1" / "manifest.json").read_text("utf-8"))
        assert manifest["write_errors"] >= 1, "写盘失败必须计数"
        assert any("write_failed" in g["reason"] for g in manifest["gaps"]), \
            "写盘失败必须记录缺失区间"

    def test_queue_full_drops_are_recorded(self, tmp_path, monkeypatch):
        """写入线程变慢 → 有界队列满 → 丢弃帧显式记录缺口。"""
        rec = SessionRecorder("fi2", tmp_path, enabled=True)
        rec.start()
        from backend import recorder as recorder_mod
        orig_append = recorder_mod.SessionRecorder._append
        def slow_append(self, pcm):
            time.sleep(0.005)
            return orig_append(self, pcm)
        monkeypatch.setattr(recorder_mod.SessionRecorder, "_append", slow_append)
        for seq in range(600):                        # 600 × 20ms = 12 秒音频 > 队列容量
            rec.feed(pcm_frame(), seq)
        st = rec.finalize()
        manifest = json.loads((tmp_path / "defense" / "fi2" / "manifest.json").read_text("utf-8"))
        assert manifest["dropped_frames"] >= 1, "队列满丢弃必须计数"
        assert any("write_queue_full" in g["reason"] for g in manifest["gaps"]), \
            "队列满丢弃必须记录缺失区间"
        assert manifest["total_samples"] < 600 * 320, "被丢弃的帧不得计入已保存样本"

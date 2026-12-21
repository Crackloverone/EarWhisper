"""全程录音器（Round 4 Phase 6 / 统一时间轴基础设施）。

设计约束（任务书 4.3 / 12）：
- 录音分支位于一切实时过滤（VAD / 声纹门控 / 讲稿对齐 / 阶段）之前，
  由 ws_session 在收到原始音频帧的第一时间调用 feed()；
- 独立写线程 + 有界队列：写盘不阻塞实时 ASR 主路径；队列满时显式计数
  （背压可观测），绝不静默丢弃（丢弃即记录缺口区间）；
- 分块持久化：1MB 写单元（PCM16/16k 单声道）+ 序号 + sha256 + 样本区间清单；
  正常结束封成标准 WAV；异常中断保留已写数据并记录 manifest 状态；
- 音频采样位置（sample_index）是统一时间轴的主定位依据。
"""
from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
import wave
from pathlib import Path

_log = logging.getLogger("earwhisper")
if not _log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s earwhisper: %(message)s"))
    _log.addHandler(_h)

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPWIDTH = 2                      # 16-bit PCM
WRITE_UNIT = 1024 * 1024           # 1MB 写单元
_QUEUE_MAX = 256                   # 有界队列（256 × 640B ≈ 160KB，约 8 秒音频）


class SessionRecorder:
    """单场答辩的全程录音。生命周期独立于 WebSocket 连接（断线不丢已写数据）。"""

    def __init__(self, session_id: str, root: Path, enabled: bool = True):
        self.session_id = session_id
        self.dir = Path(root) / "defense" / session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.enabled = bool(enabled)
        self.status = "created"
        self.started_at: float | None = None
        self.ended_at: float | None = None

        # 时间轴与完整性统计
        self.total_samples = 0        # 成功入队并写入的累计样本数
        self.received_samples = 0     # 实际收到的样本数（含被丢弃帧，不含缺号帧）
        self.missing_samples = 0      # 序号缺号推断出的缺失样本数（占位推进时间轴）
        self.gaps: list[dict] = []    # [{start_sample, end_sample, reason}]（时间轴坐标）
        self.duplicates = 0
        self.write_errors = 0
        self.dropped_frames = 0
        self.dropped_samples = 0
        self._written_samples = 0     # 已成功写入分片的累计样本数（= WAV 内偏移坐标）

        self._seq = 0
        self._buf = bytearray()
        self._manifest: list[dict] = []
        self._markers: list[dict] = []     # 非样本类时间轴标记（断线/恢复等）
        # 音频帧序号跟踪（前端采集阶段生成，随 WS 帧传输）：
        # 重复帧计数并跳过；缺号按缺失区间记录（可检测、可定位、可统计）
        self._next_seq: int | None = None
        self._seq_epoch_reset_allowed = False   # 重连后允许客户端序号从 0 重新计数
        self._lock = threading.Lock()
        self._queue: "queue.Queue[bytes | None]" = queue.Queue(maxsize=_QUEUE_MAX)
        self._closed = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"rec-{session_id[:8]}")
        self._thread.start()

    # ------------------------------------------------------------------ 采集入口
    def feed(self, pcm: bytes, seq: int | None = None) -> None:
        """每帧原始音频第一时间调用（任何实时过滤之前）。
        seq：前端采集阶段生成的帧序号（无序号时为 None，跳过序号跟踪）。"""
        if not self.enabled or self._closed or not pcm:
            return
        if len(pcm) % 2 == 1:
            pcm = pcm[:-1]
        with self._lock:
            if seq is not None and self._next_seq is not None:
                if seq < self._next_seq:
                    if self._seq_epoch_reset_allowed:
                        # 断线重连后前端会新建采集器，帧序号从 0 重新开始：
                        # 这是新的序号纪元，不能把所有帧误判为重复帧丢弃。
                        self._seq_epoch_reset_allowed = False
                        self._markers.append({"sample": self.timeline_samples,
                                              "reason": f"seq_epoch_reset_to_{seq}",
                                              "wall_ms": int(time.time() * 1000)})
                    else:
                        # 重复帧/乱序帧：计数并跳过（不重复写入）
                        self.duplicates += 1
                        self._markers.append({"sample": self.timeline_samples,
                                              "reason": f"duplicate_frame_seq_{seq}",
                                              "wall_ms": int(time.time() * 1000)})
                        return
                elif seq > self._next_seq:
                    # 缺号：帧在客户端或传输中丢失 → 记录缺失区间并推进时间轴占位
                    missing_frames = seq - self._next_seq
                    spf = len(pcm) // 2
                    start = self.timeline_samples
                    self.missing_samples += missing_frames * spf
                    self.gaps.append({
                        "start_sample": start,
                        "end_sample": start + missing_frames * spf,
                        "reason": f"missing_frames_{missing_frames}",
                    })
            if seq is not None:
                self._next_seq = seq + 1
            self.received_samples += len(pcm) // 2
        try:
            self._queue.put_nowait(pcm)
        except queue.Full:
            # 背压：显式记录缺口，不静默丢弃
            with self._lock:
                self.dropped_frames += 1
                self.dropped_samples += len(pcm) // 2
                start = self.timeline_samples - len(pcm) // 2
                self.gaps.append({
                    "start_sample": start, "end_sample": start + len(pcm) // 2,
                    "reason": "write_queue_full",
                })
            _log.warning("录音队列积压，丢弃 %d 样本（已记录缺口）", len(pcm) // 2)

    # ------------------------------------------------------------------ 写线程
    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:                       # 哨兵：finalize/abort
                break
            try:
                self._append(item)
            except Exception as exc:               # 写线程异常绝不能终止线程
                with self._lock:
                    self.write_errors += 1
                _log.warning("录音写入异常：%s", exc)

    def _append(self, pcm: bytes) -> None:
        self._buf.extend(pcm)
        with self._lock:
            self.total_samples += len(pcm) // 2
        if len(self._buf) >= WRITE_UNIT:
            self._flush_unit()

    @property
    def timeline_samples(self) -> int:
        """音频时间轴位置（样本）：实际收到样本 + 序号缺号占位样本。
        断线/缺帧后的定位以此为准；WAV 内偏移以 manifest 各 unit 的 sample_start 为准。"""
        return self.received_samples + self.missing_samples

    def _flush_unit(self) -> None:
        data = bytes(self._buf)
        if not data:
            return
        with self._lock:
            seq = self._seq
            self._seq += 1
        path = self.dir / f"{seq:06d}.pcm"
        sha = hashlib.sha256(data).hexdigest()[:16]
        sample_count = len(data) // SAMPWIDTH
        # 修正（Round 4 统计口径审计）：sample_start 必须是已成功写入的累计样本数，
        # 不能再用 seq * (WRITE_UNIT/2)。写单元按整帧（640B）触发 ≥1MB，
        # 实际每个满单元为 1,048,960B（524,480 样本），旧公式每单元漂移 192 样本。
        with self._lock:
            sample_start = self._written_samples
        try:
            path.write_bytes(data)
        except Exception as exc:                     # 任何写盘异常都记录缺口并丢弃缓冲，
            # 避免无限重试与缓冲区无限增长（错误已计数、缺口可定位）
            with self._lock:
                self.write_errors += 1
                self.gaps.append({"start_sample": sample_start,
                                  "end_sample": sample_start + sample_count,
                                  "reason": f"write_failed:{exc}"})
            _log.warning("录音写盘失败：%s", exc)
            self._buf = bytearray()
            return
        with self._lock:
            self._manifest.append({
                "seq": seq, "path": path.name, "sample_start": sample_start,
                "sample_count": sample_count, "sha256": sha,
                "wall_ms": int(time.time() * 1000),
            })
            self._written_samples += sample_count
        self._buf = bytearray()

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        with self._lock:
            if self.status != "created":
                return
            self.status = "recording" if self.enabled else "disabled"
            self.started_at = time.time()

    def finalize(self) -> dict:
        """正常结束：写入剩余缓冲、封 WAV、保存清单。禁用录音直接标记 disabled。"""
        with self._lock:
            if self._closed:
                return self.status_dict()
            self._closed = True
            if not self.enabled:
                self.status = "disabled"
            else:
                self.status = "finalizing"
        self._queue.put(None)
        self._thread.join(timeout=30)
        if not self.enabled:
            self._save_manifest(status="disabled")
            return self.status_dict()
        try:
            self._flush_unit()                       # 剩余缓冲
            wav_path = self._seal_wav()
            with self._lock:
                self.status = "completed"
                self.ended_at = time.time()
            self._save_manifest(status="completed", wav=wav_path.name)
        except Exception as exc:
            with self._lock:
                self.status = "failed"
                self.ended_at = time.time()
            self._save_manifest(status="failed", error=str(exc))
            _log.warning("录音封尾失败：%s", exc)
        return self.status_dict()

    def abort(self) -> dict:
        """异常中断：保留已写数据，manifest 标记 interrupted。"""
        with self._lock:
            if self._closed:
                return self.status_dict()
            self._closed = True
            self.status = "interrupted"
            self.ended_at = time.time()
        self._queue.put(None)
        self._thread.join(timeout=30)
        try:
            self._flush_unit()
        except Exception:
            pass
        self._save_manifest(status="interrupted")
        return self.status_dict()

    def _seal_wav(self) -> Path:
        """把已写 PCM 分片按序拼接为标准 WAV（流式拷贝，不整场入内存）。"""
        wav_path = self.dir / "recording.wav"
        with self._lock:
            units = sorted(self._manifest, key=lambda m: m["seq"])
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPWIDTH)
            wf.setframerate(SAMPLE_RATE)
            for m in units:
                p = self.dir / m["path"]
                if p.exists():
                    with open(p, "rb") as f:
                        while True:
                            chunk = f.read(256 * 1024)
                            if not chunk:
                                break
                            wf.writeframes(chunk)
        return wav_path

    def mark_disconnect(self) -> None:
        """WS 断开：在时间轴上打标记（已写数据不受影响，重连后可继续喂）。"""
        with self._lock:
            self._markers.append({"sample": self.timeline_samples,
                                  "reason": "ws_disconnected",
                                  "wall_ms": int(time.time() * 1000)})

    def mark_reconnect(self) -> None:
        with self._lock:
            self._markers.append({"sample": self.timeline_samples,
                                  "reason": "ws_reconnected",
                                  "wall_ms": int(time.time() * 1000)})
            # 前端断线后会停止采集，重新开始采集时帧序号从 0 开始；
            # 允许新序号纪元，避免把重连后的帧全部误判为重复帧。
            self._seq_epoch_reset_allowed = True

    def _save_manifest(self, status: str, wav: str = "", error: str = "") -> None:
        with self._lock:
            payload = {
                "session_id": self.session_id,
                "status": status,
                "sample_rate": SAMPLE_RATE,
                "channels": CHANNELS,
                "sampwidth": SAMPWIDTH,
                "received_samples": self.received_samples,
                "missing_samples": self.missing_samples,
                "timeline_samples": self.timeline_samples,
                "total_samples": self.total_samples,
                "duration_ms": int(self.total_samples / SAMPLE_RATE * 1000),
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "wav": wav,
                "error": error,
                "gaps": self.gaps,
                "markers": self._markers,
                "duplicates": self.duplicates,
                "write_errors": self.write_errors,
                "dropped_frames": self.dropped_frames,
                "dropped_samples": self.dropped_samples,
                "units": self._manifest,
            }
        (self.dir / "manifest.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def status_dict(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled, "status": self.status,
                "session_id": self.session_id,
                "received_samples": self.received_samples,
                "missing_samples": self.missing_samples,
                "timeline_samples": self.timeline_samples,
                "total_samples": self.total_samples,
                "duration_ms": int(self.total_samples / SAMPLE_RATE * 1000),
                "units": len(self._manifest),
                "gaps": len(self.gaps),
                "write_errors": self.write_errors,
                "dropped_frames": self.dropped_frames,
                "queue_size": self._queue.qsize(),
            }

    def wav_path(self) -> Path | None:
        p = self.dir / "recording.wav"
        return p if p.exists() else None

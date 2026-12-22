# -*- coding: utf-8 -*-
"""离线转写任务管理器：持久化队列、独立子进程、实时优先、取消/重试/幂等、事务导入。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .offline_core import (
    DEFAULT_MODELS_ROOT, DEFAULT_WORKER_PYTHON, OFFLINE_FAKE_WORKER, OFFLINE_WORKER,
    WORKER_TIMEOUT_S, OfflineError, ROLES, SAMPLE_RATE, TimelineMap,
    build_offline_config, config_digest, model_revision_for, now_ts, validate_recording,
)
from .offline_edit import OfflineEditMixin
from .offline_correction import OfflineCorrectionMixin
from .offline_review import OfflineReviewMixin

_log = logging.getLogger("earwhisper.offline")
if not _log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(levelname)s earwhisper-offline: %(message)s"))
    _log.addHandler(h)


class OfflineManager(OfflineEditMixin, OfflineCorrectionMixin, OfflineReviewMixin):
    def __init__(self, defense_mgr, *, models_root: Path | None = None,
                 worker_python: str | None = None, fake: bool | None = None,
                 auto_start: bool = False, realtime_active_fn=None, num_threads: int = 4,
                 speaker_enabled: bool = True, punc_enabled: bool = False,
                 speaker_threshold: float = 0.70):
        self.mgr = defense_mgr
        self.audio_root = Path(defense_mgr.data_root) / "defense"
        self.models_root = Path(models_root) if models_root else DEFAULT_MODELS_ROOT
        self.worker_python = worker_python or DEFAULT_WORKER_PYTHON
        if fake is None:
            fake = os.getenv("EARWHISPER_OFFLINE_TEST_FAKE", "") == "1"
        self.fake_mode = bool(fake)
        self.config = build_offline_config(
            self.models_root, num_threads=num_threads, speaker_enabled=speaker_enabled,
            punc_enabled=punc_enabled, speaker_threshold=speaker_threshold)
        self.model_revision = "earwhisper-r5-test-fake-adapter" if self.fake_mode else model_revision_for(self.config)
        self.config["model_revision"] = self.model_revision
        self.config_digest = config_digest(self.config)
        self.realtime_active_fn = realtime_active_fn or (lambda: False)
        self.poll_interval = 0.25
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc_lock = threading.Lock()
        self._current_proc: subprocess.Popen | None = None
        self._current_job_id: str | None = None
        self._realtime_paused = False
        self.ensure_schema()
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ 基础设施
    def _lock(self):
        return self.mgr._lock

    def _conn(self) -> sqlite3.Connection:
        return self.mgr._conn

    def _jobs_dir(self) -> Path:
        p = Path(self.mgr.data_root) / "offline" / "jobs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def ensure_schema(self) -> None:
        """幂等建表/补列，兼容旧库副本（不修改既有表数据）。"""
        from . import defense as _defense
        with self._lock():
            conn = self._conn()
            conn.executescript(_defense._SCHEMA)
            for table in ("offline_segment_edits", "offline_speaker_edits"):
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if cols and "reverted" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN reverted INTEGER NOT NULL DEFAULT 0")
            conn.commit()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._recover_on_startup()
        self._thread = threading.Thread(target=self._loop, name="offline-worker-loop", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 6.0) -> None:
        self._stop.set()
        self._cancel_current_process(grace=1.5)
        if self._thread:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _recover_on_startup(self) -> None:
        """重启后：遗留 processing 任务标记为中断失败（可重试），queued 任务继续排队。"""
        now = now_ts()
        with self._lock():
            conn = self._conn()
            rows = conn.execute("SELECT job_id, session_id FROM offline_jobs WHERE status='processing'").fetchall()
            for r in rows:
                conn.execute(
                    "UPDATE offline_jobs SET status='failed', stage='failed', error_code='interrupted_restart',"
                    " error_message=?, finished_at=?, updated_at=?, worker_pid=NULL WHERE job_id=?",
                    ("服务重启导致离线转写中断，可点击重试", now, now, r["job_id"]))
                self._sync_session_offline_status(conn, r["session_id"])
            conn.commit()

    def capability(self) -> dict:
        asr_path = Path(self.config.get("asr_model") or "")
        tokens_path = Path(self.config.get("tokens") or "")
        vad_path = Path(self.config.get("vad_model") or "")
        speaker_path = Path(self.config.get("speaker_model") or "")
        models = {
            "paraformer": {"name": "Sherpa-ONNX Paraformer-small (zh)", "path": str(asr_path),
                           "exists": asr_path.exists() and tokens_path.exists()},
            "vad": {"name": "Silero VAD", "path": str(vad_path), "exists": vad_path.exists()},
            "campplus": {"name": "ERes2Net 声纹", "path": str(speaker_path), "exists": speaker_path.exists()},
        }
        if self.fake_mode:
            return {"available": True, "code": "test_fake_adapter", "fake_adapter": True,
                    "warning": "测试替身适配器：仅用于自动化测试，不代表真实模型推理结果",
                    "python": sys.executable, "models_root": str(self.models_root),
                    "model_revision": self.model_revision, "config_digest": self.config_digest,
                    "models": models}
        frozen = bool(getattr(sys, "frozen", False))
        # 打包版由 exe 自身以 --offline-worker 运行，无需外部 Python。
        py_ok = True if frozen else Path(self.worker_python).exists()
        required = ("paraformer", "vad", "campplus")
        required_ok = all(models[k]["exists"] for k in required)
        missing = [k for k in ("paraformer", "vad", "campplus") if not models[k]["exists"]]
        available = py_ok and required_ok
        code = "ok" if available else ("worker_python_missing" if not py_ok else "model_unavailable")
        msg = "离线转写模型就绪（本地 sherpa-onnx）" if available else f"离线转写不可用：缺少 {', '.join(missing) or 'worker Python'}"
        return {"available": available, "code": code, "fake_adapter": False, "message": msg,
                "python": sys.executable if frozen else self.worker_python, "models_root": str(self.models_root),
                "model_revision": self.model_revision, "config_digest": self.config_digest,
                "models": models}

    def _require_available(self) -> None:
        cap = self.capability()
        if not cap["available"]:
            raise OfflineError("model_unavailable", cap.get("message") or "离线转写模型不可用", 503)

    # ------------------------------------------------------------------ 任务创建/查询/取消/重试
    def _job_key(self, session_id: str, audio_digest: str) -> str:
        raw = f"{session_id}|{audio_digest}|{self.model_revision}|{self.config_digest}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _sync_session_offline_status(self, conn, session_id: str) -> None:
        row = conn.execute(
            "SELECT status FROM offline_jobs WHERE session_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (session_id,)).fetchone()
        conn.execute("UPDATE defense_sessions SET offline_status=? WHERE session_id=?",
                     (row["status"] if row else "not_requested", session_id))

    def _job_to_dict(self, job: dict, *, include_run: bool = True) -> dict:
        out = {
            "job_id": job["job_id"], "run_id": job["run_id"], "session_id": job["session_id"],
            "status": job["status"], "stage": job["stage"], "progress": round(float(job["progress"] or 0.0), 4),
            "attempt": job["attempt"], "cancelled": bool(job["cancelled"]),
            "error_code": job.get("error_code"), "error_message": job.get("error_message"),
            "created_at": job["created_at"], "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"), "updated_at": job.get("updated_at"),
            "audio_digest": job.get("audio_digest"), "model_revision": job.get("model_revision"),
        }
        if include_run:
            run = self._conn().execute(
                "SELECT run_id, version_no, session_id, created_at, completed_at, speaker_status, summary_json"
                " FROM offline_runs WHERE run_id=?", (job["run_id"],)).fetchone()
            if run:
                try:
                    summary = json.loads(run["summary_json"] or "{}")
                except Exception:
                    summary = {}
                out["run"] = {"run_id": run["run_id"], "version_no": run["version_no"],
                              "session_id": run["session_id"], "created_at": run["created_at"],
                              "completed_at": run["completed_at"], "speaker_status": run["speaker_status"],
                              "summary": {k: summary.get(k) for k in ("segment_count", "char_count", "speech_ms",
                                                                        "rtf", "speaker", "quality", "audio", "fake_adapter") if k in summary}}
        return out

    def start_transcribe(self, session_id: str, *, force_rerun: bool = False,
                         fake_delay_s: float | None = None, fake_fail: str | None = None) -> dict:
        """创建/复用离线转写任务；同会话同音频同模型配置重复点击返回原任务。"""
        session = self.mgr.get_session(session_id)
        if session is None:
            raise OfflineError("session_not_found", "会话不存在", 404)
        if session["session_status"] in ("created", "active", "finalizing"):
            raise OfflineError("session_active", "答辩会话尚未结束，暂不能离线转写", 409)
        if session["recording_status"] in ("recording", "finalizing"):
            raise OfflineError("recording_active", "录音仍在写入，暂不能离线转写", 409)
        if session["recording_status"] == "disabled":
            raise OfflineError("recording_disabled", "该会话未开启录音，无法离线转写", 409)
        self._require_available()
        info = validate_recording(self.audio_root / session_id)
        job_key = self._job_key(session_id, info["audio_digest"])
        with self._lock():
            conn = self._conn()
            active = conn.execute(
                "SELECT * FROM offline_jobs WHERE job_key=? AND status IN ('queued','processing')"
                " ORDER BY created_at DESC LIMIT 1", (job_key,)).fetchone()
            if active:
                if force_rerun:
                    raise OfflineError("job_in_progress", "已有离线转写任务进行中，请先取消或等待完成", 409)
                d = self._job_to_dict(dict(active))
                d["deduplicated"] = True
                return d
            if not force_rerun:
                latest_done = conn.execute(
                    "SELECT * FROM offline_jobs WHERE job_key=? AND status='completed'"
                    " ORDER BY created_at DESC LIMIT 1", (job_key,)).fetchone()
                if latest_done:
                    d = self._job_to_dict(dict(latest_done))
                    d["deduplicated"] = True
                    return d
            attempt = 1
            prev = conn.execute("SELECT MAX(attempt) AS a FROM offline_jobs WHERE job_key=?", (job_key,)).fetchone()
            if prev and prev["a"]:
                attempt = int(prev["a"]) + 1
            now = now_ts()
            job_id = "job_" + uuid.uuid4().hex[:12]
            run_id = "run_" + uuid.uuid4().hex[:12]
            cfg = dict(self.config)
            # 汇报阶段从主讲人语音中锁定的声纹：离线阶段用于区分主讲人（学生）与其他发言者（评委）
            try:
                sess_cfg = json.loads(session.get("model_config") or "{}")
            except Exception:
                sess_cfg = {}
            pv = sess_cfg.get("presenter_embedding") if isinstance(sess_cfg, dict) else None
            if isinstance(pv, list) and len(pv) >= 32:
                try:
                    cfg["presenter_embedding"] = [float(x) for x in pv]
                    cfg["presenter_threshold"] = float(sess_cfg.get("presenter_threshold") or 0.42)
                except Exception:
                    pass
            if self.fake_mode:
                if fake_delay_s is not None:
                    cfg["fake_delay_s"] = float(fake_delay_s)
                if fake_fail:
                    cfg["fake_fail"] = fake_fail
            conn.execute(
                "INSERT INTO offline_jobs (job_id, job_key, session_id, run_id, status, stage, progress,"
                " attempt, cancelled, created_at, updated_at, audio_digest, model_revision, config_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, job_key, session_id, run_id, "queued", "queued", 0.0, attempt, 0, now, now,
                 info["audio_digest"], self.model_revision, json.dumps(cfg, ensure_ascii=False)))
            self._sync_session_offline_status(conn, session_id)
            conn.commit()
            job = conn.execute("SELECT * FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
            d = self._job_to_dict(dict(job))
            d["deduplicated"] = False
            return d

    def get_job(self, job_id: str) -> dict | None:
        with self._lock():
            row = self._conn().execute("SELECT * FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                return None
            d = self._job_to_dict(dict(row))
            d["realtime_deferred"] = bool(self._realtime_paused) and self._current_job_id == job_id
            return d

    def list_jobs(self, session_id: str) -> list[dict]:
        with self._lock():
            rows = self._conn().execute(
                "SELECT * FROM offline_jobs WHERE session_id=? ORDER BY created_at DESC, rowid DESC",
                (session_id,)).fetchall()
            return [self._job_to_dict(dict(r), include_run=False) for r in rows]

    def cancel_job(self, job_id: str) -> dict:
        with self._lock():
            conn = self._conn()
            row = conn.execute("SELECT * FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                raise OfflineError("job_not_found", "离线任务不存在", 404)
            if row["status"] in ("completed", "failed", "cancelled"):
                return self._job_to_dict(dict(row))
            conn.execute("UPDATE offline_jobs SET cancelled=1, updated_at=? WHERE job_id=?", (now_ts(), job_id))
            conn.commit()
        for _ in range(40):
            time.sleep(0.1)
            cur = self.get_job(job_id)
            if cur and cur["status"] == "cancelled":
                return cur
        return self.get_job(job_id) or {}

    def retry_job(self, job_id: str) -> dict:
        with self._lock():
            row = self._conn().execute("SELECT * FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                raise OfflineError("job_not_found", "离线任务不存在", 404)
            session_id, status = row["session_id"], row["status"]
        if status not in ("failed", "cancelled"):
            return self.get_job(job_id) or {}
        return self.start_transcribe(session_id, force_rerun=False)

    def cancel_for_session(self, session_id: str) -> None:
        with self._lock():
            rows = self._conn().execute(
                "SELECT job_id FROM offline_jobs WHERE session_id=? AND status IN ('queued','processing')",
                (session_id,)).fetchall()
        for r in rows:
            self.cancel_job(r["job_id"])

    def _cancel_current_process(self, grace: float = 2.0) -> None:
        with self._proc_lock:
            proc, job_id = self._current_proc, self._current_job_id
        if not proc:
            return
        try:
            if job_id:
                (self._jobs_dir() / job_id / "control.json").write_text(
                    json.dumps({"cancel": True, "pause": False}), encoding="utf-8")
        except Exception:
            pass
        try:
            proc.wait(timeout=grace)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass

    # ------------------------------------------------------------------ 调度循环
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._next_queued_job()
                if job is None:
                    self._stop.wait(self.poll_interval)
                    continue
                if bool(self.realtime_active_fn()):
                    self._mark_waiting_realtime(job["job_id"])
                    self._stop.wait(0.5)
                    continue
                self._execute_job(job)
            except Exception as exc:
                _log.exception("离线调度循环异常: %s", exc)
                self._stop.wait(0.5)

    def _next_queued_job(self) -> dict | None:
        with self._lock():
            row = self._conn().execute(
                "SELECT * FROM offline_jobs WHERE status='queued' ORDER BY created_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def _mark_waiting_realtime(self, job_id: str) -> None:
        with self._lock():
            conn = self._conn()
            conn.execute("UPDATE offline_jobs SET stage='waiting_realtime', updated_at=?"
                         " WHERE job_id=? AND status='queued' AND stage!='waiting_realtime'", (now_ts(), job_id))
            conn.commit()

    def _update_job(self, job_id: str, **fields) -> None:
        if not fields:
            return
        fields["updated_at"] = now_ts()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock():
            self._conn().execute(f"UPDATE offline_jobs SET {cols} WHERE job_id=?", (*fields.values(), job_id))
            self._conn().commit()

    @staticmethod
    def _job_control(ctrl_path: Path, pause: bool, cancel: bool = False) -> None:
        try:
            ctrl_path.write_text(json.dumps({"cancel": bool(cancel), "pause": bool(pause)}), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------ 子进程执行
    def _execute_job(self, job: dict) -> None:
        job_id, run_id, session_id = job["job_id"], job["run_id"], job["session_id"]
        attempt = int(job["attempt"] or 1)
        job_dir = self._jobs_dir() / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        ctrl_path, out_path = job_dir / "control.json", job_dir / "result.json"
        prog_path, cfg_path, log_path = job_dir / "progress.json", job_dir / "config.json", job_dir / "worker.log"
        self._job_control(ctrl_path, False, False)
        for p in (out_path, prog_path):
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        with self._lock():
            conn = self._conn()
            cur = conn.execute(
                "UPDATE offline_jobs SET status='processing', stage='starting', progress=0.01,"
                " started_at=?, finished_at=NULL, error_code=NULL, error_message=NULL, worker_pid=NULL, updated_at=?"
                " WHERE job_id=? AND status='queued' AND cancelled=0",
                (now_ts(), now_ts(), job_id))
            if cur.rowcount == 0:
                conn.commit()
                return
            conn.commit()
            self._sync_session_offline_status(conn, session_id)
            conn.commit()
        try:
            if self.mgr.get_session(session_id) is None:
                self._finish_failed(job_id, session_id, "session_deleted", "会话已删除，任务取消", attempt)
                return
            info = validate_recording(self.audio_root / session_id)
        except OfflineError as exc:
            self._finish_failed(job_id, session_id, exc.code, exc.message, attempt)
            return
        cfg = json.loads(job.get("config_json") or "{}")
        cfg["model_revision"] = job.get("model_revision") or self.model_revision
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env.update({
            "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "MODELSCOPE_CACHE": str(Path(self.mgr.data_root) / "offline" / "model_cache_empty"),
            "OMP_NUM_THREADS": str(cfg.get("num_threads", 4)),
            "MKL_NUM_THREADS": str(cfg.get("num_threads", 4)),
            "OPENBLAS_NUM_THREADS": str(cfg.get("num_threads", 4)),
        })
        if self.fake_mode:
            env["EARWHISPER_OFFLINE_TEST_FAKE"] = "1"
            python_exe, worker_script = sys.executable, OFFLINE_FAKE_WORKER
            worker_base = [python_exe, "-u", str(worker_script)]
        elif getattr(sys, "frozen", False):
            # 打包版桌面端没有独立的 python.exe / 磁盘上的 worker.py：由 exe 自己以 worker 模式运行
            worker_base = [sys.executable, "--offline-worker"]
        else:
            python_exe, worker_script = self.worker_python, OFFLINE_WORKER
            worker_base = [python_exe, "-u", str(worker_script)]
        cmd = worker_base + ["--wav", str(info["wav_path"]),
                             "--config", str(cfg_path), "--output", str(out_path),
                             "--control", str(ctrl_path), "--progress", str(prog_path)]
        t0 = time.time()
        creationflags = 0x08000000 if os.name == "nt" else 0
        logf = open(log_path, "wb")
        try:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    cwd=str(Path(__file__).resolve().parent.parent), env=env,
                                    creationflags=creationflags)
        except Exception as exc:
            logf.close()
            self._finish_failed(job_id, session_id, "worker_spawn_failed", f"无法启动离线 worker：{exc}", attempt)
            return
        with self._proc_lock:
            self._current_proc, self._current_job_id = proc, job_id
        self._update_job(job_id, worker_pid=proc.pid)
        last_prog, paused, cancel_seen, timed_out, last_rt = 0.0, False, False, False, None
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                now = time.time()
                if not cancel_seen:
                    with self._lock():
                        row = self._conn().execute(
                            "SELECT cancelled FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
                    if row is None or int(row["cancelled"]) == 1:
                        cancel_seen = True
                        self._job_control(ctrl_path, False, True)
                if not cancel_seen:
                    rt = bool(self.realtime_active_fn())
                    if rt != last_rt:
                        last_rt = rt
                        self._job_control(ctrl_path, rt, False)
                    if rt and not paused:
                        paused = True
                        self._realtime_paused = True
                        self._update_job(job_id, stage="paused_for_realtime")
                    elif not rt and paused:
                        paused = False
                        self._realtime_paused = False
                        self._update_job(job_id, stage="resuming_after_realtime")
                if now - last_prog >= 0.35:
                    last_prog = now
                    try:
                        p = json.loads(prog_path.read_text(encoding="utf-8"))
                        fields = {"progress": max(0.01, min(0.99, float(p.get("progress", 0.0))))}
                        if not paused and not cancel_seen:
                            fields["stage"] = str(p.get("stage") or "processing")
                        self._update_job(job_id, **fields)
                    except Exception:
                        pass
                if now - t0 > WORKER_TIMEOUT_S:
                    timed_out = True
                    self._job_control(ctrl_path, False, True)
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        proc.kill()
                    break
                time.sleep(0.2)
            try:
                rc = proc.wait(timeout=3.0)
            except Exception:
                rc = proc.poll()
        finally:
            with self._proc_lock:
                self._current_proc, self._current_job_id = None, None
            self._realtime_paused = False
            try:
                logf.close()
            except Exception:
                pass
        with self._lock():
            row = self._conn().execute("SELECT * FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return
        if int(row["cancelled"]) == 1 or cancel_seen:
            self._finish_cancelled(job_id, row["session_id"], attempt)
            return
        if timed_out:
            self._finish_failed(job_id, session_id, "timeout", f"离线转写超时（>{int(WORKER_TIMEOUT_S)}s）", attempt,
                                detail={"log_tail": self._tail_log(log_path)})
            return
        result = None
        try:
            if out_path.exists():
                result = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            result = {"status": "error", "error_code": "result_json_corrupt", "error_message": str(exc)}
        if rc == 0 and isinstance(result, dict) and result.get("status") == "ok":
            try:
                self._import_result(job_id, run_id, session_id, info, job, cfg, result, proc.pid)
            except OfflineError as exc:
                self._finish_failed(job_id, session_id, exc.code, exc.message, attempt)
            except Exception as exc:
                _log.exception("导入离线结果失败: %s", exc)
                self._finish_failed(job_id, session_id, "result_import_failed", f"{type(exc).__name__}: {exc}", attempt)
            return
        if isinstance(result, dict) and result.get("status") == "error":
            self._finish_failed(job_id, session_id, str(result.get("error_code") or "worker_failed"),
                                str(result.get("error_message") or ""), attempt,
                                detail={"log_tail": self._tail_log(log_path), "rc": rc,
                                        "traceback": str(result.get("traceback") or "")[:2000]})
            return
        self._finish_failed(job_id, session_id, "worker_failed", f"离线 worker 异常退出（code={rc}）", attempt,
                            detail={"log_tail": self._tail_log(log_path), "rc": rc})

    @staticmethod
    def _tail_log(path: Path, limit: int = 1500) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace")[-limit:]
        except Exception:
            return ""

    def _finish_failed(self, job_id: str, session_id: str, code: str, message: str, attempt: int,
                       detail: dict | None = None) -> None:
        now = now_ts()
        with self._lock():
            conn = self._conn()
            cur = conn.execute(
                "UPDATE offline_jobs SET status='failed', stage='failed', error_code=?, error_message=?,"
                " finished_at=?, updated_at=?, worker_pid=NULL, result_json=?"
                " WHERE job_id=? AND status='processing' AND attempt=? AND cancelled=0",
                (code, (message or "")[:1000], now, now, json.dumps(detail or {}, ensure_ascii=False), job_id, attempt))
            if cur.rowcount:
                self._sync_session_offline_status(conn, session_id)
            conn.commit()

    def _finish_cancelled(self, job_id: str, session_id: str, attempt: int) -> None:
        now = now_ts()
        with self._lock():
            conn = self._conn()
            conn.execute(
                "UPDATE offline_jobs SET status='cancelled', stage='cancelled', cancelled=1, finished_at=?,"
                " updated_at=?, worker_pid=NULL WHERE job_id=? AND status IN ('queued','processing')",
                (now, now, job_id))
            self._sync_session_offline_status(conn, session_id)
            conn.commit()

    def _import_result(self, job_id: str, run_id: str, session_id: str, info: dict, job: dict,
                       cfg: dict, result: dict, pid: int | None) -> None:
        """事务导入：任何异常/取消/会话删除都不得留下半成品转写版本。"""
        tm: TimelineMap = info["timeline_map"]
        now = now_ts()
        segments_in = result.get("segments") or []
        speaker_in = result.get("speaker") or {}
        clusters = speaker_in.get("clusters") or []
        with self._lock():
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_job = conn.execute(
                    "SELECT status, cancelled, attempt FROM offline_jobs WHERE job_id=?", (job_id,)).fetchone()
                cur_sess = conn.execute(
                    "SELECT session_id FROM defense_sessions WHERE session_id=?", (session_id,)).fetchone()
                if cur_job is None or cur_sess is None:
                    raise OfflineError("session_deleted", "会话已删除，丢弃离线结果", 409)
                if int(cur_job["cancelled"]) == 1 or cur_job["status"] != "processing":
                    raise OfflineError("job_cancelled", "任务已取消或状态已变化，丢弃离线结果", 409)
                prev = conn.execute(
                    "SELECT COALESCE(MAX(version_no), 0) AS v FROM offline_runs WHERE session_id=?",
                    (session_id,)).fetchone()
                version_no = int(prev["v"]) + 1 if prev else 1
                model_rev = str(cfg.get("model_revision") or self.model_revision)
                inserted = 0
                flag_counts: dict[str, int] = {}
                speech_ms = 0
                char_count = 0
                used_clusters: set[str] = set()
                for s in segments_in:
                    try:
                        ws = max(0, min(int(s.get("wav_start_sample")), tm.wav_total_samples))
                        we = max(ws, min(int(s.get("wav_end_sample")), tm.wav_total_samples))
                    except Exception:
                        continue
                    if we <= ws:
                        continue
                    tl_s, tl_e = tm.map_segment(ws, we)
                    if tl_e <= tl_s:
                        continue
                    seg_index = inserted
                    seg_id = f"{run_id}_s{seg_index:03d}"
                    flags = [str(f) for f in (s.get("quality_flags") or [])]
                    if any(tl_s < g["end_sample"] and tl_e > g["start_sample"] for g in tm.gaps):
                        flags.append("spans_timeline_gap")
                    cluster = str(s["speaker_cluster"]) if s.get("speaker_cluster") else None
                    if cluster is None and "speaker_uncertain" not in flags:
                        flags.append("speaker_unknown")
                    if cluster:
                        used_clusters.add(cluster)
                    try:
                        score = float(s["speaker_score"]) if s.get("speaker_score") is not None else None
                    except Exception:
                        score = None
                    text_raw = str(s.get("raw_text") or s.get("text") or "")
                    asr_text = str(s.get("asr_text") or s.get("text") or "")
                    time_source = str(s.get("time_source") or "vad_segment")
                    role = str(s.get("role") or "unknown")
                    role_source = str(s.get("role_source") or "none") if role != "unknown" else "none"
                    conn.execute(
                        "INSERT INTO offline_segments (segment_id, run_id, session_id, seg_index, source_track,"
                        " start_sample, end_sample, wav_start_sample, wav_end_sample, start_ms, end_ms,"
                        " time_source, asr_text, raw_text, speaker_cluster, role, role_source, quality_flags,"
                        " model_revision, speaker_score) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (seg_id, run_id, session_id, seg_index, "offline", tl_s, tl_e, ws, we,
                         int(round(tl_s * 1000.0 / SAMPLE_RATE)), int(round(tl_e * 1000.0 / SAMPLE_RATE)),
                         time_source, asr_text, text_raw, cluster, role, role_source,
                         json.dumps(flags, ensure_ascii=False), model_rev, score))
                    inserted += 1
                    for f in flags:
                        flag_counts[f] = flag_counts.get(f, 0) + 1
                    speech_ms += int(round((tl_e - tl_s) * 1000.0 / SAMPLE_RATE))
                    char_count += len("".join(text_raw.split()))
                if inserted == 0:
                    raise OfflineError("empty_transcript", "离线识别未产生任何可用语音段", 422)
                cluster_meta = []
                cluster_role_map: dict[str, tuple[str, str, str | None, float | None]] = {}
                for c in clusters:
                    cid = str(c.get("cluster_id") or "")
                    if not cid:
                        continue
                    c_role = str(c.get("role") or "unknown")
                    c_src = str(c.get("role_source") or "none") if c_role != "unknown" else "none"
                    c_name = c.get("display_name")
                    c_name = str(c_name) if c_name else None
                    try:
                        c_sim = float(c["presenter_similarity"]) if c.get("presenter_similarity") is not None else None
                    except Exception:
                        c_sim = None
                    cluster_role_map[cid] = (c_role, c_src, c_name, c_sim)
                    c_verified = 1 if (c_role != "unknown" and c.get("verified", c_src in ("voiceprint", "manual", "verified"))) else 0
                    conn.execute(
                        "INSERT OR IGNORE INTO offline_speakers (run_id, session_id, cluster_id, display_name,"
                        " role, role_source, merged_into, verified, similarity, created_at, updated_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, session_id, cid, c_name, c_role, c_src, None, c_verified, c_sim, now, now))
                    cluster_meta.append({"cluster_id": cid, "members": c.get("members") or [],
                                         "centroid": c.get("centroid") or [],
                                         "duration_ms": c.get("duration_ms") or 0,
                                         "role": c_role, "role_source": c_src,
                                         "verified": bool(c_verified),
                                         "display_name": c_name, "presenter_similarity": c_sim})
                for cid in sorted(used_clusters):
                    c_role, c_src, c_name, c_sim = cluster_role_map.get(cid, ("unknown", "none", None, None))
                    conn.execute(
                        "INSERT OR IGNORE INTO offline_speakers (run_id, session_id, cluster_id, display_name,"
                        " role, role_source, merged_into, verified, similarity, created_at, updated_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, session_id, cid, c_name, c_role, c_src, None, 0, c_sim, now, now))
                spk_status = str(speaker_in.get("status") or ("completed" if used_clusters else "failed"))
                flagged = conn.execute(
                    "SELECT COUNT(*) AS c FROM offline_segments WHERE run_id=? AND quality_flags != '[]'",
                    (run_id,)).fetchone()
                summary = {
                    "run_id": run_id, "session_id": session_id, "version_no": version_no, "job_id": job_id,
                    "audio": {
                        "wav_samples": info["wav_samples"], "wav_duration_ms": info["wav_duration_ms"],
                        "timeline_samples": tm.timeline_total_samples,
                        "timeline_duration_ms": int(round(tm.timeline_total_samples * 1000.0 / SAMPLE_RATE)),
                        "audio_digest": info["audio_digest"], "wav_file": info["wav_path"].name,
                        "global_flags": info["global_flags"], "warnings": info["warnings"],
                        "timeline": tm.to_dict(), "unmapped_tail_samples": info.get("unmapped_tail_samples", 0),
                    },
                    "segment_count": inserted, "speech_ms": speech_ms, "char_count": char_count,
                    "vad_segment_count": int((result.get("vad") or {}).get("segment_count") or 0),
                    "speaker": {
                        "status": spk_status, "engine": speaker_in.get("engine") or "cam++",
                        "model_file": speaker_in.get("model_file") or "",
                        "embedding_count": speaker_in.get("embedding_count") or 0,
                        "threshold": speaker_in.get("threshold"), "max_speakers": speaker_in.get("max_speakers"),
                        "cluster_count": len(cluster_meta) if cluster_meta else len(used_clusters),
                        "cluster_count_raw": int(speaker_in.get("cluster_count_raw") or len(cluster_meta)),
                        "raw_clusters": [{
                            "cluster_id": str(c.get("cluster_id") or ""),
                            "members": c.get("members") or [],
                            "duration_ms": c.get("duration_ms") or 0,
                        } for c in (speaker_in.get("raw_clusters") or clusters)],
                        "short_segment_merges": speaker_in.get("short_segment_merges") or [],
                        "clusters": cluster_meta, "error": speaker_in.get("error") or "",
                        "presenter": speaker_in.get("presenter") or {"available": False, "detected": False},
                    },
                    "punctuation": result.get("punctuation") or {}, "vad": result.get("vad") or {},
                    "engine": result.get("engine") or {}, "models": result.get("models") or {},
                    "timings": result.get("timings") or {}, "peak_memory_mb": result.get("peak_memory_mb", 0),
                    "rtf": (result.get("timings") or {}).get("rtf"),
                    "quality": {"segment_flag_counts": flag_counts,
                                "flagged_segments": int(flagged["c"] if flagged else 0)},
                    "fake_adapter": bool(self.fake_mode or (result.get("engine") or {}).get("fake_adapter")),
                    "model_revision": model_rev, "config_digest": self.config_digest,
                    "created_at": now, "completed_at": now,
                    "worker": {"pid": pid, "script": "offline_fake_worker.py" if self.fake_mode else "offline_worker.py"},
                }
                stored_cfg = {k: v for k, v in cfg.items() if not k.startswith("fake_")}
                conn.execute(
                    "INSERT INTO offline_runs (run_id, job_id, session_id, version_no, audio_digest, audio_path,"
                    " model_revision, config_json, config_digest, speaker_status, summary_json, created_at, completed_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, job_id, session_id, version_no, info["audio_digest"], info["wav_path"].name, model_rev,
                     json.dumps(stored_cfg, ensure_ascii=False), self.config_digest, spk_status,
                     json.dumps(summary, ensure_ascii=False), now, now))
                conn.execute(
                    "UPDATE offline_jobs SET status='completed', stage='done', progress=1.0, cancelled=0,"
                    " error_code=NULL, error_message=NULL, finished_at=?, updated_at=?, worker_pid=NULL,"
                    " result_json=? WHERE job_id=? AND status='processing' AND cancelled=0",
                    (now, now, json.dumps({"run_id": run_id, "version_no": version_no}, ensure_ascii=False), job_id))
                self._sync_session_offline_status(conn, session_id)
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
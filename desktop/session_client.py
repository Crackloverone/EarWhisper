"""EarWhisper 原生客户端协议层：本地 HTTP API 与 WebSocket 实时会话。"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import quote

import requests
from PyQt5.QtCore import QObject, QThread, pyqtSignal


class ApiError(RuntimeError):
    """本地服务返回的可读错误。"""


class ApiClient:
    """本地 FastAPI 服务的 HTTP 封装；无状态，可在任意线程调用。"""

    def __init__(self, port: int, host: str = "127.0.0.1"):
        self.host = host
        self.port = int(port)
        self.base_url = f"http://{host}:{self.port}"
        self._local = threading.local()
        self._sessions: list[requests.Session] = []
        self._sessions_lock = threading.Lock()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._local.session = sess
            with self._sessions_lock:
                self._sessions.append(sess)
        return sess

    def close(self) -> None:
        with self._sessions_lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for sess in sessions:
            try:
                sess.close()
            except Exception:
                pass

    def _request(self, method: str, path: str, *, timeout: float = 15.0, **kwargs: Any) -> Any:
        url = self.base_url + path
        try:
            response = self._session().request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as exc:
            raise ApiError(f"无法连接本地服务：{exc}") from exc
        if response.status_code >= 400:
            detail = ""
            try:
                payload = response.json()
                detail = str(payload.get("detail") or payload.get("message") or "")
            except Exception:
                detail = (response.text or "").strip()[:300]
            raise ApiError(detail or f"请求失败（HTTP {response.status_code}）")
        content_type = response.headers.get("content-type", "")
        if "application/json" in content_type:
            return response.json()
        return response.content

    # ------------------------------------------------------------------ 基础
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health", timeout=6.0)

    def samples(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/api/samples")
        return list(payload.get("samples") or [])

    def refresh_llm(self) -> dict[str, Any]:
        return self._request("POST", "/api/llm/refresh", timeout=20.0)

    # ------------------------------------------------------------------ 稿本
    def list_scripts(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/api/scripts")
        return list(payload.get("scripts") or [])

    def get_script(self, script_id: str) -> dict[str, Any]:
        payload = self._request("GET", f"/api/scripts/{quote(str(script_id), safe='')}")
        return dict(payload.get("script") or {})

    def create_script(self, title: str, text: str, scene: str = "自定义") -> dict[str, Any]:
        payload = self._request("POST", "/api/scripts", json={"title": title, "text": text, "scene": scene})
        return dict(payload.get("script") or {})

    def update_script(self, script_id: str, title: str, text: str, scene: str = "自定义") -> dict[str, Any]:
        payload = self._request(
            "PUT",
            f"/api/scripts/{quote(str(script_id), safe='')}",
            json={"title": title, "text": text, "scene": scene},
        )
        return dict(payload.get("script") or {})

    def delete_script(self, script_id: str) -> bool:
        payload = self._request("DELETE", f"/api/scripts/{quote(str(script_id), safe='')}")
        return bool(payload.get("ok"))

    # ------------------------------------------------------------------ 背诵评分
    def recite_score(self, session_id: str, started_at: Optional[float] = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if started_at is not None:
            params["started_at"] = float(started_at)
        return self._request(
            "GET",
            f"/api/recite/sessions/{quote(str(session_id), safe='')}/score",
            params=params or None,
            timeout=10.0,
        )

    def trigger_recite_score(self, session_id: str, started_at: Optional[float] = None,
                             force: bool = False) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if started_at is not None:
            params["started_at"] = float(started_at)
        if force:
            params["force"] = "true"
        return self._request(
            "POST",
            f"/api/recite/sessions/{quote(str(session_id), safe='')}/score",
            params=params or None,
            timeout=15.0,
        )

    # ------------------------------------------------------------------ TTS
    def prewarm(self, script_id: str, voice: str, speed: int) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/tts/prewarm",
            json={"script_id": script_id, "voice": voice, "speed": int(speed)},
            timeout=10.0,
        )

    def tts_preview(self, voice: str, speed: int = 0) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/tts/preview",
            params={"voice": voice, "speed": int(speed)},
            timeout=25.0,
        )

    def tts_say(self, text: str, voice: str = "xiaoya", speed: int = 0, priority: int = 0) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/tts/say",
            params={"text": str(text), "voice": voice, "speed": int(speed), "priority": int(priority)},
            timeout=20.0,
        )

    def tts_cache_stats(self) -> dict[str, Any]:
        return self._request("GET", "/api/tts/cache")

    def clear_tts_cache(self) -> dict[str, Any]:
        return self._request("POST", "/api/tts/cache/clear", timeout=30.0)

    def fetch_audio(self, url_or_key: str) -> bytes:
        if not url_or_key:
            raise ApiError("音频地址为空")
        if str(url_or_key).startswith(("http://", "https://")):
            url = str(url_or_key)
        elif str(url_or_key).startswith("/"):
            url = self.base_url + str(url_or_key)
        elif str(url_or_key).startswith("/api/audio/"):
            url = self.base_url + str(url_or_key)
        else:
            url = self.base_url + f"/api/audio/{url_or_key}.wav"
        try:
            response = self._session().get(url, timeout=10.0)
        except requests.RequestException as exc:
            raise ApiError(f"获取音频失败：{exc}") from exc
        if response.status_code >= 400:
            raise ApiError(f"音频尚未生成（HTTP {response.status_code}）")
        return response.content

    # ------------------------------------------------------------------ 声纹
    def speaker_profile(self) -> dict[str, Any]:
        return self._request("GET", "/api/speaker/profile")

    def enroll_speaker(self, pcm: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/speaker/enroll",
            data=pcm,
            headers={"Content-Type": "application/octet-stream"},
            timeout=30.0,
        )

    def clear_speaker_profile(self) -> dict[str, Any]:
        return self._request("DELETE", "/api/speaker/profile", timeout=15.0)

    # ------------------------------------------------------------------ 答辩 / 离线复盘
    def defense_sessions(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/api/defense/sessions")
        return list(payload.get("sessions") or [])

    def offline_capability(self) -> dict[str, Any]:
        return self._request("GET", "/api/offline/capability")

    def offline_transcribe(self, session_id: str, force_rerun: bool = False) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/offline/sessions/{quote(str(session_id), safe='')}/transcribe",
            json={"force_rerun": bool(force_rerun)},
            timeout=30.0,
        )

    def offline_job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/offline/jobs/{quote(str(job_id), safe='')}")

    def offline_transcript(self, session_id: str, run_id: str = "") -> dict[str, Any]:
        params = {"run_id": run_id} if run_id else None
        return self._request("GET", f"/api/offline/sessions/{quote(str(session_id), safe='')}/transcript",
                             params=params)

    def offline_generate_review(self, run_id: str, force_rerun: bool = False) -> dict[str, Any]:
        return self._request("POST", f"/api/offline/runs/{quote(str(run_id), safe='')}/review",
                             json={"force_rerun": bool(force_rerun)}, timeout=120.0)

    def offline_generate_minutes(self, run_id: str, force: bool = False) -> dict[str, Any]:
        return self._request("POST", f"/api/offline/runs/{quote(str(run_id), safe='')}/minutes",
                             json={"force": bool(force)}, timeout=120.0)

    def offline_get_minutes(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/offline/runs/{quote(str(run_id), safe='')}/minutes")


class SessionClient(QObject):
    """WebSocket 实时会话客户端：独立线程收发，线程安全地发送 JSON / 二进制 PCM。"""

    connected = pyqtSignal(str)
    disconnected = pyqtSignal(str)
    message = pyqtSignal(dict)

    def __init__(self, port: int, host: str = "127.0.0.1", parent: Optional[QObject] = None):
        super().__init__(parent)
        self.host = host
        self.port = int(port)
        self._script_id = ""
        self._ws = None
        self._connected = False
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._last_error = ""

    @property
    def script_id(self) -> str:
        return self._script_id

    @property
    def is_connected(self) -> bool:
        return bool(self._connected)

    def start(self, script_id: str) -> None:
        self._script_id = str(script_id or "")
        if self._thread is not None and self._thread.is_alive():
            self._close_current_ws()
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="earwhisper-ws", daemon=True)
        self._thread.start()

    def switch_script(self, script_id: str) -> None:
        self._script_id = str(script_id or "")
        self._close_current_ws()
        self._connected = False
        if self._thread is None or not self._thread.is_alive():
            self.start(self._script_id)

    def stop(self) -> None:
        self._stop.set()
        self._close_current_ws()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        self._connected = False

    def _close_current_ws(self) -> None:
        with self._state_lock:
            ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def send_json(self, payload: dict[str, Any]) -> bool:
        with self._send_lock:
            ws = self._ws
            if ws is None or not self._connected:
                return False
            try:
                ws.send(json.dumps(payload, ensure_ascii=False))
                return True
            except Exception:
                return False

    def send_audio(self, pcm: bytes) -> bool:
        if not pcm:
            return False
        with self._send_lock:
            ws = self._ws
            if ws is None or not self._connected:
                return False
            try:
                ws.send_binary(pcm)
                return True
            except Exception:
                return False

    def _url(self, script_id: str) -> str:
        return f"ws://{self.host}:{self.port}/ws/session?script_id={quote(script_id, safe='')}"

    def _run(self) -> None:
        import websocket

        while not self._stop.is_set():
            script_id = self._script_id
            if not script_id:
                time.sleep(0.15)
                continue
            ws = None
            notified_error = ""
            try:
                ws = websocket.create_connection(
                    self._url(script_id),
                    timeout=5.0,
                    enable_multithread=True,
                    suppress_origin=True,
                )
                ws.settimeout(1.0)
                with self._state_lock:
                    self._ws = ws
                self._connected = True
                self._last_error = ""
                self.connected.emit(script_id)
                while not self._stop.is_set() and script_id == self._script_id:
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    except Exception as exc:
                        notified_error = str(exc) or "连接已断开"
                        break
                    if raw is None:
                        notified_error = "连接已断开"
                        break
                    if isinstance(raw, (bytes, bytearray)):
                        raw = raw.decode("utf-8", errors="ignore")
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(msg, dict):
                        self.message.emit(msg)
            except Exception as exc:
                notified_error = str(exc) or "无法连接本地服务"
            finally:
                with self._state_lock:
                    if self._ws is ws:
                        self._ws = None
                was_connected = self._connected
                self._connected = False
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
                if not self._stop.is_set() and script_id == self._script_id and was_connected:
                    self.disconnected.emit(notified_error or self._last_error or "连接已断开")
            if not self._stop.is_set():
                time.sleep(1.2)


class AsyncTask(QThread):
    """把阻塞 HTTP / TTS / 录音任务放到工作线程，结果回到 Qt 主线程。"""

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn: Callable[[], Any], parent: Optional[QObject] = None):
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:  # noqa: D401
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001 - 直接转成界面可读错误
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(result)
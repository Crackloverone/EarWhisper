"""EarWhisper 原生桌面端答辩模式弹窗：全程录音 → 离线转写 → 声纹区分 → 纪要纠错。"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from .session_client import ApiClient, AsyncTask

PHASE_LABELS = [
    ("presentation", "学生汇报"),
    ("qa", "老师提问"),
    ("feedback", "建议点评"),
]


def _hint(text: str, obj: str = "SmallMuted", wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName(obj)
    label.setWordWrap(wrap)
    return label


def _button(text: str, variant: Optional[str] = None) -> QPushButton:
    btn = QPushButton(text)
    if variant:
        btn.setProperty("variant", variant)
    btn.setCursor(Qt.PointingHandCursor)
    return btn


def format_minutes_text(data: dict[str, Any]) -> str:
    """把结构化答辩纪要转成原生窗口可读文本。"""
    if not data or data.get("status") == "not_generated":
        return "尚未生成答辩纪要。"
    lines: list[str] = []
    summary = str(data.get("summary") or "").strip()
    if summary:
        lines.extend(["【摘要】", summary, ""])
    corrections = data.get("corrections") or []
    if corrections:
        lines.append("【术语与纠错】")
        for item in corrections:
            if isinstance(item, dict):
                before = str(item.get("before") or "")
                after = str(item.get("after") or "")
                reason = str(item.get("reason") or "")
                lines.append(f"· {before} → {after}" + (f"（{reason}）" if reason else ""))
        lines.append("")
    presentation = data.get("presentation") or []
    if presentation:
        lines.append("【汇报内容】")
        for item in presentation:
            lines.append(f"· {item}")
        lines.append("")
    questions = data.get("questions") or []
    if questions:
        lines.append("【老师提问】")
        for q in questions:
            if isinstance(q, dict):
                who = str(q.get("speaker") or "").strip()
                qtext = str(q.get("question") or "").strip()
                answer = str(q.get("answer") or "").strip()
                lines.append(f"· {('[' + who + '] ') if who else ''}{qtext}")
                if answer:
                    lines.append(f"  回答：{answer}")
            else:
                lines.append(f"· {q}")
        lines.append("")
    suggestions = data.get("suggestions") or []
    if suggestions:
        lines.append("【建议点评】")
        for item in suggestions:
            lines.append(f"· {item}")
        lines.append("")
    todos = data.get("todos") or []
    if todos:
        lines.append("【待办】")
        for item in todos:
            lines.append(f"· {item}")
        lines.append("")
    model = str(data.get("model") or "").strip()
    if data.get("llm_used"):
        lines.append(f"—— 由本地大模型纠错润色（{model or 'LLM'}）——")
    else:
        detail = str(data.get("error") or "").strip()
        lines.append("—— 规则兜底整理" + (f"（{detail}）" if detail else "") + " ——")
    return "\n".join(lines).strip()


class DefenseDialog(QDialog):
    """答辩模式原生弹窗：一键录音、阶段标记、结束自动生成智能纪要。"""

    def __init__(self, api: ApiClient, script_id: str, script_title: str,
                 send_json: Callable[[dict[str, Any]], bool],
                 is_connected: Callable[[], bool],
                 start_mic: Callable[[], bool],
                 stop_mic: Callable[[], None],
                 parent: Optional[QWidget] = None,
                 attached: bool = False):
        super().__init__(parent)
        self.api = api
        self.script_id = script_id
        self.script_title = script_title
        self._send_json = send_json
        self._is_connected = is_connected
        self._start_mic = start_mic
        self._stop_mic = stop_mic
        self._attached = bool(attached)
        self._tasks: list[AsyncTask] = []
        self._sid = ""
        self._recording = False
        self._starting = False
        self._ending = False
        self._started_at = 0.0
        self._closing = False
        self._cues: list[dict[str, Any]] = []
        self._align: dict[str, Any] = {}
        self._whisper_text = ""
        self._presenter_locked = False
        self.setWindowTitle("答辩模式 · X EarWhisper")
        self.resize(780, 680)
        self.setMinimumSize(680, 560)
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._tick)
        self._build_ui()
        self._update_buttons()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)
        root.addWidget(_hint("DEFENSE MODE", "Kicker", wrap=False))
        title = QLabel("答辩模式 · 全程录音与智能纪要")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        root.addWidget(title)
        root.addWidget(_hint(
            f"《{self.script_title}》 · 一键开始录音，结束自动离线转写、区分学生与评委，并结合答辩稿生成结构化纪要。"
        ))

        card = QFrame()
        card.setObjectName("Card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(16, 14, 16, 14)
        cv.setSpacing(10)
        self.consent_cb = QCheckBox("已获得现场录音授权，同意保存本次答辩音频用于本地复盘")
        self.consent_cb.setChecked(True)
        self.consent_cb.stateChanged.connect(lambda _v: self._update_buttons())
        cv.addWidget(self.consent_cb)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(_hint("当前阶段", "SmallMuted", wrap=False))
        self.phase_combo = QComboBox()
        for _pid, label in PHASE_LABELS:
            self.phase_combo.addItem(label)
        self.phase_combo.currentIndexChanged.connect(self._on_phase_changed)
        row.addWidget(self.phase_combo)
        row.addStretch(1)
        self.timer_label = QLabel("00:00")
        self.timer_label.setStyleSheet("font-size: 20px; font-weight: 700; color: #1f1b16;")
        row.addWidget(self.timer_label)
        cv.addLayout(row)
        self.status_label = _hint("准备就绪：点击「开始答辩录音」")
        cv.addWidget(self.status_label)
        self.voiceprint_label = _hint("主讲人声纹：汇报中逐步建模，自动确认为学生")
        cv.addWidget(self.voiceprint_label)
        self.prompt_label = QLabel("演讲稿提词：开始汇报后与演讲模式同步对齐，停顿自动耳语提示")
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setStyleSheet(
            "background: #fffaf3; border: 1px solid #e8d9c4; border-radius: 10px; padding: 10px 12px;"
            " font-size: 14px; line-height: 1.6; color: #2a241c;")
        self.prompt_label.setMinimumHeight(58)
        cv.addWidget(self.prompt_label)
        self.whisper_label = QLabel("")
        self.whisper_label.setWordWrap(True)
        self.whisper_label.setStyleSheet(
            "background: #1f1c18; color: #fff3e0; border-radius: 10px; padding: 9px 12px; font-size: 13px;")
        self.whisper_label.setVisible(False)
        cv.addWidget(self.whisper_label)
        btns = QHBoxLayout()
        btns.setSpacing(10)
        self.start_btn = _button("开始答辩录音", "primary")
        self.start_btn.clicked.connect(self._start_recording)
        self.stop_btn = _button("结束并生成纪要", "dark")
        self.stop_btn.clicked.connect(self._stop_recording)
        self.latest_btn = _button("读取最近一次纪要")
        self.latest_btn.clicked.connect(self._load_latest)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        btns.addWidget(self.latest_btn)
        btns.addStretch(1)
        cv.addLayout(btns)
        root.addWidget(card)

        root.addWidget(_hint("答辩纪要", "Kicker", wrap=False))
        self.minutes_view = QTextEdit()
        self.minutes_view.setReadOnly(True)
        self.minutes_view.setPlaceholderText("答辩结束后将在这里显示：摘要、术语纠错、汇报内容、老师提问、建议点评与待办。")
        self.minutes_view.setMinimumHeight(260)
        root.addWidget(self.minutes_view, 1)

        foot = QHBoxLayout()
        foot.addWidget(_hint("录音仅保存在本机；离线转写与大模型纠错不联网。"))
        foot.addStretch(1)
        close_btn = _button("关闭")
        close_btn.clicked.connect(self.reject)
        foot.addWidget(close_btn)
        root.addLayout(foot)

    # ------------------------------------------------------------------ 状态与录音
    @property
    def is_recording(self) -> bool:
        return bool(self._recording or self._starting)

    def attach_session(self, sid: str, phase: str, started_at: float,
                       presenter: Optional[dict[str, Any]] = None) -> None:
        """接管主窗口已开启的答辩录音（汇报已结束，进入提问/点评环节，不重复开麦）。"""
        self._attached = True
        self._sid = str(sid or "")
        self._recording = True
        self._starting = False
        self._ending = False
        self._started_at = float(started_at or time.time())
        self.consent_cb.setChecked(True)
        self._timer.start()
        self._tick()
        idx = next((i for i, (pid, _label) in enumerate(PHASE_LABELS) if pid == (phase or "qa")), 1)
        self.phase_combo.blockSignals(True)
        self.phase_combo.setCurrentIndex(idx)
        self.phase_combo.blockSignals(False)
        self._update_prompt()
        if isinstance(presenter, dict) and presenter.get("locked"):
            self._presenter_locked = True
            self.voiceprint_label.setText("主讲人声纹：已建立（主讲人自动确认为学生，评委为教师）")
            self.voiceprint_label.setStyleSheet("color: #2f6b3f;")
        else:
            self.voiceprint_label.setText("主讲人声纹：沿用汇报阶段模型，自动区分学生与评委")
        self._set_status("答辩提问与点评 · 录音继续中，结束后自动生成纪要", "ok")
        self._update_buttons()

    def _update_buttons(self) -> None:
        consent = self.consent_cb.isChecked()
        self.start_btn.setEnabled(consent and not self._attached and not self._recording and not self._starting and not self._ending)
        self.stop_btn.setEnabled(self._recording and not self._ending)
        self.latest_btn.setEnabled(not self._recording and not self._ending and not self._starting)
        self.phase_combo.setEnabled(self._recording and not self._ending)

    def _set_status(self, text: str, tone: str = "normal") -> None:
        color = {"error": "#b3261e", "ok": "#2f6b3f", "warn": "#8a5a00"}.get(tone, "#6b6257")
        self.status_label.setStyleSheet(f"color: {color};")
        self.status_label.setText(text)

    def _tick(self) -> None:
        if not self._recording or not self._started_at:
            return
        secs = int(time.time() - self._started_at)
        self.timer_label.setText(f"{secs // 60:02d}:{secs % 60:02d}")

    def _start_recording(self) -> None:
        if self._recording or self._starting:
            return
        if not self.consent_cb.isChecked():
            self._set_status("请先勾选录音授权", "error")
            return
        if not self._is_connected():
            self._set_status("本地服务尚未连接，请稍等重连后再开始录音", "error")
            return
        if not self._start_mic():
            self._set_status("麦克风没有打开，无法开始答辩录音", "error")
            return
        self._starting = True
        self._ending = False
        self._sid = ""
        self._cues = []
        self._align = {}
        self._whisper_text = ""
        self._presenter_locked = False
        self.minutes_view.clear()
        self.timer_label.setText("00:00")
        self.voiceprint_label.setText("主讲人声纹：汇报中逐步建模，自动确认为学生")
        self.voiceprint_label.setStyleSheet("")
        self.whisper_label.setVisible(False)
        self.whisper_label.setText("")
        self.prompt_label.setText("演讲稿提词：开始汇报后与演讲模式同步对齐，停顿自动耳语提示")
        payload = {
            "type": "defense_session",
            "action": "start",
            "title": self.script_title,
            "recording_enabled": True,
            "consent_ok": True,
        }
        if not self._send_json(payload):
            self._starting = False
            self._stop_mic()
            self._set_status("与本地服务的连接已断开，无法开始录音", "error")
            self._update_buttons()
            return
        self.phase_combo.setCurrentIndex(0)
        self._set_status("正在启动录音…", "warn")
        self._update_buttons()

    def handle_state(self, msg: dict[str, Any]) -> None:
        if msg.get("presenter_voiceprint") and (msg.get("presenter_voiceprint") or {}).get("locked"):
            self._presenter_locked = True
            self.voiceprint_label.setText("主讲人声纹：已建立（主讲人自动确认为学生，评委为教师）")
            self.voiceprint_label.setStyleSheet("color: #2f6b3f;")
        if msg.get("auto") and msg.get("message") and self._recording:
            self._set_status(str(msg.get("message")), "ok")
            self._update_prompt()
        if msg.get("ended"):
            self._ending = False
            self._recording = False
            self._starting = False
            self._stop_mic()
            self._timer.stop()
            sid = str(msg.get("session_id") or self._sid)
            self._sid = sid
            dur_ms = int(msg.get("duration_ms") or 0)
            if not sid:
                self._set_status("结束录音失败：没有返回会话编号", "error")
                self._update_buttons()
                return
            if dur_ms < 500:
                self._set_status(f"录音时长过短（{dur_ms} ms），可重新开始一轮完整答辩", "warn")
                self._update_buttons()
                return
            self._set_status("录音已保存，正在离线转写并生成答辩纪要…", "warn")
            self._run_pipeline(sid)
            self._update_buttons()
            return
        if msg.get("error"):
            self._starting = False
            self._set_status(str(msg.get("error")), "error")
            self._update_buttons()
            return
        sid = str(msg.get("session_id") or "")
        if sid and not self._recording and not self._ending:
            self._sid = sid
            self._recording = True
            self._starting = False
            self._started_at = time.time()
            self._timer.start()
            phase = str(msg.get("phase") or "presentation")
            idx = next((i for i, (pid, _label) in enumerate(PHASE_LABELS) if pid == phase), 0)
            self.phase_combo.blockSignals(True)
            self.phase_combo.setCurrentIndex(idx)
            self.phase_combo.blockSignals(False)
            self._update_prompt()
            self._set_status("正在录音 · 可随时切换阶段，结束后自动生成纪要", "ok")
            self._update_buttons()
        elif sid and self._recording:
            phase = str(msg.get("phase") or "")
            idx = next((i for i, (pid, _label) in enumerate(PHASE_LABELS) if pid == phase), -1)
            if idx >= 0:
                self.phase_combo.blockSignals(True)
                self.phase_combo.setCurrentIndex(idx)
                self.phase_combo.blockSignals(False)
                self._update_prompt()

    def handle_session_message(self, msg: dict[str, Any]) -> None:
        """接收汇报阶段与演讲模式一致的提词器实时消息（session_state/align/whisper）。"""
        if not self._recording:
            return
        mtype = str(msg.get("type") or "")
        if mtype == "session_state":
            if isinstance(msg.get("cues"), list) and msg.get("cues"):
                self._cues = list(msg.get("cues") or [])
            if isinstance(msg.get("align"), dict):
                self._align = dict(msg.get("align") or {})
            self._update_prompt()
        elif mtype == "align":
            self._align = {k: msg.get(k) for k in (
                "pos", "cue_index", "cue_offset", "cue_progress", "overall_progress", "finished")}
            if not self._whisper_text:
                self._update_prompt()
        elif mtype == "whisper":
            self._whisper_text = str(msg.get("text") or "")
            if self._whisper_text:
                self.whisper_label.setText(f"耳返提词（{'再次提醒' if msg.get('is_repeat') else '轻声提示'}）：{self._whisper_text}")
                self.whisper_label.setVisible(True)
        elif mtype in ("whisper_cancel", "resume", "jump"):
            self._whisper_text = ""
            self.whisper_label.setVisible(False)
            self._update_prompt()

    def _update_prompt(self) -> None:
        if not self._cues:
            return
        try:
            idx = int(self._align.get("cue_index") or 0)
        except Exception:
            idx = 0
        idx = max(0, min(len(self._cues) - 1, idx))
        cur = str((self._cues[idx] or {}).get("text") or "")
        nxt = str((self._cues[idx + 1] or {}).get("text") or "") if idx + 1 < len(self._cues) else ""
        prog = int(round(max(0.0, min(1.0, float(self._align.get("overall_progress") or 0.0))) * 100))
        phase = str(self._phase_id() or "presentation")
        if phase != "presentation":
            self.prompt_label.setText("已进入答辩提问/点评环节：按汇报阶段逐步建模的主讲人声纹，自动确认主讲人为学生、其他发言人为评委，记录与纪要分别标注。")
            return
        text = f"【当前句 {idx + 1}/{len(self._cues)} · 进度 {prog}%】{cur}"
        if nxt:
            text += f"\n【下一句】{nxt}"
        self.prompt_label.setText(text)

    def _phase_id(self) -> str:
        pid, _label = PHASE_LABELS[self.phase_combo.currentIndex()] if self.phase_combo.currentIndex() >= 0 else ("presentation", "")
        return pid

    def _on_phase_changed(self, index: int) -> None:
        if not self._recording or self._ending or index < 0:
            return
        phase = PHASE_LABELS[index][0]
        self._send_json({"type": "defense_session", "action": "phase", "phase": phase})

    def _stop_recording(self) -> None:
        if not self._recording or self._ending:
            return
        self._ending = True
        self._timer.stop()
        if not self._send_json({"type": "defense_session", "action": "end"}):
            self._ending = False
            self._recording = False
            self._stop_mic()
            self._set_status("与本地服务的连接已断开，无法结束录音", "error")
            self._update_buttons()
            return
        self._set_status("正在收尾保存音频…", "warn")
        self._update_buttons()

    # ------------------------------------------------------------------ 离线链路
    def _run_pipeline(self, sid: str, refresh_after: bool = False) -> None:
        def _work() -> dict[str, Any]:
            job = self.api.offline_transcribe(sid)
            while job and job.get("status") in ("queued", "processing"):
                time.sleep(0.9)
                job = self.api.offline_job(str(job.get("job_id") or ""))
            if not job or job.get("status") != "completed":
                raise RuntimeError(str((job or {}).get("error_message") or "离线转写未完成"))
            tr = self.api.offline_transcript(sid, str(job.get("run_id") or ""))
            rid = str(tr.get("selected_run_id") or job.get("run_id") or "")
            if not rid:
                raise RuntimeError("转写完成但没有生成版本")
            try:
                self.api.offline_generate_review(rid)
            except Exception:
                pass
            minutes = self.api.offline_generate_minutes(rid, False)
            if not minutes or minutes.get("status") == "not_generated":
                minutes = self.api.offline_get_minutes(rid)
            return {"minutes": minutes or {}, "run_id": rid}

        def _ok(result: Any) -> None:
            if self._closing:
                return
            data = (result or {}).get("minutes") or {}
            self.minutes_view.setPlainText(format_minutes_text(data))
            self._set_status("答辩纪要已生成，可继续查看或复制到复盘文档", "ok")
            self._update_buttons()

        def _fail(message: str) -> None:
            if self._closing:
                return
            self._set_status(f"处理失败：{message}", "error")
            self._update_buttons()

        self._set_status("正在离线转写 → 声纹区分 → 生成答辩纪要…", "warn")
        task = AsyncTask(_work, self)
        task.succeeded.connect(_ok)
        task.failed.connect(_fail)
        self._tasks.append(task)
        task.start()

    def _load_latest(self) -> None:
        def _work() -> dict[str, Any]:
            sessions = self.api.defense_sessions()
            for item in sessions:
                sid = str(item.get("id") or item.get("session_id") or "")
                if not sid or str(item.get("session_status") or "") != "completed":
                    continue
                try:
                    tr = self.api.offline_transcript(sid)
                except Exception:
                    continue
                rid = str(tr.get("selected_run_id") or "")
                if not rid:
                    runs = tr.get("runs") or []
                    if runs:
                        rid = str((runs[0] or {}).get("run_id") or "")
                if not rid:
                    continue
                minutes = self.api.offline_get_minutes(rid)
                if not minutes or minutes.get("status") == "not_generated":
                    minutes = self.api.offline_generate_minutes(rid, False)
                return {"minutes": minutes or {}, "run_id": rid}
            return {"minutes": {}, "run_id": ""}

        def _ok(result: Any) -> None:
            if self._closing:
                return
            data = (result or {}).get("minutes") or {}
            if not data or data.get("status") == "not_generated":
                self.minutes_view.setPlainText("还没有已完成的答辩记录。")
                self._set_status("尚未找到历史答辩纪要", "warn")
            else:
                self.minutes_view.setPlainText(format_minutes_text(data))
                self._set_status("已读取最近一次答辩纪要", "ok")
            self._update_buttons()

        def _fail(message: str) -> None:
            if self._closing:
                return
            self._set_status(f"读取失败：{message}", "error")
            self._update_buttons()

        self._set_status("正在读取最近一次答辩纪要…", "warn")
        self._update_buttons()
        task = AsyncTask(_work, self)
        task.succeeded.connect(_ok)
        task.failed.connect(_fail)
        self._tasks.append(task)
        task.start()

    # ------------------------------------------------------------------ 关闭
    def reject(self) -> None:
        if self._recording and not self._ending:
            answer = QMessageBox.question(
                self, "正在录音", "答辩录音仍在进行，关闭窗口将结束录音并保存已录内容，确定关闭吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
            self._ending = True
            self._send_json({"type": "defense_session", "action": "end"})
        self._recording = False
        self._starting = False
        self._ending = False
        self._timer.stop()
        self._stop_mic()
        super().reject()

    def done(self, result: int) -> None:
        self._closing = True
        self._timer.stop()
        super().done(result)
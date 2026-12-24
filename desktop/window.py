"""EarWhisper 原生桌面客户端主窗口（纯 PyQt5 控件，不嵌入任何 WebView）。"""
from __future__ import annotations

import ctypes
import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from PyQt5.QtCore import QEvent, QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QShortcut, QSizePolicy, QSlider, QSplitter, QStackedWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

from .audio import MicCapture, SoundPlayer
from .echo_guard import DesktopEchoSuppressor, DesktopAEC3Suppressor
from .media_keys import MediaKeyListener, action_for_appcommand, WM_APPCOMMAND
from .dialogs import (
    HINT_MODES, SCENES, ScriptEditorDialog, SettingsDialog, ShortcutsDialog,
    SummaryDialog, _button, _hint, format_ms,
)
from .defense_dialog import DefenseDialog
from .session_client import ApiClient, ApiError, AsyncTask, SessionClient
from .theme import ACCENT, ACCENT_DARK, DANGER, SAGE, apply_ui_scale, set_style_property

DEFAULT_CONFIG: dict[str, Any] = {
    "threshold": 2.0,
    "llm_mode": "auto",
    "voice": "xiaoya",
    "speed": 0,
    "whisper_enabled": True,
    "repeat_limit": 2,
    "hint_mode": "resume_stop",
    "hint_chars": 16,
    "scene_mode": "speech",
    "recite_reminder_mode": "passive",
    "recite_strategy": "coach",
    "recite_eval_mode": "key_points",
    "recite_llm_score": True,
    "brain_persona": "warm",
    "brain_paraphrase_ok": True,
    "brain_rescue_ok": True,
    "speaker_enabled": True,
    "speaker_threshold": 0.36,
    "kws_enabled": True,
    "kws_custom_keywords": "",
    "stall_fusion_enabled": True,
    "overlap_guard_enabled": True,
    "sensevoice_enabled": True,
}

DEFAULT_UI: dict[str, Any] = {
    "auto_whisper": True,
    "demo_mode": False,
    "recite_veil": True,
    "start_countdown": 3,
    "echo_guard": True,
    "echo_mode": "aec3",
    "ui_scale": 1.0,
    "whisper_volume": 0.85,
    "whisper_pan": "both",
    "mic_device": None,
    "output_device": None,
    "last_script_id": "",
}

HINT_MODE_IDS = [m[0] for m in HINT_MODES]
SCENE_MODE_IDS = ["speech", "recite", "defense"]
RECITE_REMINDER_IDS = ["passive", "active"]
RECITE_STRATEGY_IDS = ["coach", "legacy"]
RECITE_EVAL_MODE_IDS = ["key_points", "strict"]
BRAIN_PERSONA_IDS = ["warm", "coach", "eloquent"]
VALID_VOICES = {"xiaoya", "xiaoyu", "en_lessac"}
LEGACY_VOICES = {"huihui", "kangkang", "yaoyao"}

STATUS_META: dict[str, tuple[str, str]] = {
    "idle": ("准备就绪", "idle"),
    "speaking": ("正在聆听", "ok"),
    "tracking": ("正在聆听", "ok"),
    "stalling": ("卡顿计时中", "warn"),
    "adjusting": ("正在识别改口 · 先不打扰", "warm"),
    "thinking": ("正在组织提词", "warm"),
    "whispering": ("耳语已送达", "fire"),
    "paused": ("已暂停耳语", "idle"),
    "holding": ("我自己停一下", "warm"),
    "finished": ("演讲完成", "ok"),
}

CMD_LABELS = {
    "pause": "暂停",
    "resume": "继续",
    "skip": "跳过",
    "next": "下一句",
    "prev": "上一句",
    "restart": "重来这句",
    "restart_cue": "重来这句",
    "restart_all": "从头开始",
    "seek": "定位",
    "seek_failed": "未找到",
    "hint": "提示一下",
}


def _fmt_clock(seconds: float) -> str:
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        total = 0
    return f"{total // 60:02d}:{total % 60:02d}"


def _fmt_ms(value: Any) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if num >= 1000:
        return f"{num / 1000:.1f}s"
    return f"{int(round(num))} ms"


def _fmt_estimate(seconds: Any) -> str:
    try:
        total = max(0, int(round(float(seconds or 0))))
    except (TypeError, ValueError):
        total = 0
    if total <= 0:
        return "约 1 分钟"
    if total < 60:
        return f"约 {total} 秒"
    return f"约 {int(round(total / 60.0))} 分钟"


def _spoken_raw_prefix_len(text: str, consumed: int) -> int:
    """按规范化字符数粗略估算原文已讲到第几个字符。"""
    text = text or ""
    consumed = max(0, int(consumed or 0))
    if consumed <= 0 or not text:
        return 0
    if consumed >= len(text) * 2:
        return len(text)
    count = 0
    for idx, ch in enumerate(text):
        if ch.isalnum():
            if count >= consumed:
                return idx
            count += 1
    return len(text) if count <= consumed else 0


class MicMeter(QWidget):
    """右栏「实时听到」标题旁的 8 格麦克风电平条。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._level = 0.0
        self.setFixedSize(76, 16)
        self.setToolTip("麦克风输入电平")

    def set_level(self, level: float) -> None:
        try:
            value = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            value = 0.0
        if abs(value - self._level) < 0.01:
            return
        self._level = value
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        heights = [4, 5, 6, 8, 9, 11, 12, 14]
        for i, h in enumerate(heights):
            on = self._level > (i + 0.5) / 8.0
            if on:
                color = QColor("#d76038") if i >= 6 else QColor("#4d7b68")
            else:
                color = QColor(23, 22, 18, 30)
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            x = i * 9
            painter.drawRoundedRect(x, 16 - h, 4, h, 2, 2)
        painter.end()


class WaveBars(QWidget):
    """耳返卡底部装饰波形。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(20)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        n = 34
        width = max(1, self.width())
        slot = width / float(n)
        bar_w = max(2.0, slot - 3.0)
        for i in range(n):
            h = int(5 + ((i * 37) % 17))
            alpha = 82 if i % 5 == 0 else 56
            painter.setBrush(QColor(242, 195, 107, alpha))
            x = int(i * slot)
            painter.drawRoundedRect(x, 20 - h, max(2, int(bar_w)), h, 2, 2)
        painter.end()


class CueItem(QFrame):
    """左侧提词台里的单个提示句。"""

    clicked = pyqtSignal(int)

    def __init__(self, cue: dict[str, Any], language: str = "zh", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.cue = cue
        self.language = language
        self.index = int(cue.get("index") or 0)
        self._state = "todo"
        self._sig: tuple[Any, ...] = ()
        self.setObjectName("CueItem")
        self.setProperty("state", "todo")
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(9, 8, 9, 9)
        layout.setSpacing(7)
        self.index_label = QLabel(f"{self.index + 1:02d}")
        self.index_label.setObjectName("CueIndex")
        self.index_label.setFixedWidth(24)
        self.index_label.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        layout.addWidget(self.index_label, 0, Qt.AlignTop)
        self.text_label = QLabel("")
        self.text_label.setObjectName("CueText")
        self.text_label.setWordWrap(True)
        self.text_label.setTextFormat(Qt.PlainText)
        self.text_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout.addWidget(self.text_label, 1)
        self.set_cue_state("todo", 0)

    def set_cue_state(self, state: str, consumed: int = 0) -> None:
        text = str(self.cue.get("text") or "")
        consumed = max(0, min(len(text), int(consumed or 0)))
        sig = (state, consumed, text)
        if sig == self._sig:
            return
        self._sig = sig
        if state != self._state:
            self._state = state
            set_style_property(self, "state", state)
        if state == "current" and consumed > 0:
            cut = _spoken_raw_prefix_len(text, consumed)
            prefix = html.escape(text[:cut])
            rest = html.escape(text[cut:])
            self.text_label.setTextFormat(Qt.RichText)
            self.text_label.setText(
                f'<span style="color:#9a9384;font-weight:400;">{prefix}</span>'
                f'<span style="color:#fff8ee;font-weight:600;">{rest}</span>'
            )
        else:
            self.text_label.setTextFormat(Qt.PlainText)
            self.text_label.setText(text)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.index)
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    """EarWhisper 原生提词台窗口。"""

    def __init__(self, port: int, layout: dict[str, Any], health: Optional[dict[str, Any]] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.port = int(port)
        self.layout = dict(layout or {})
        self.health: dict[str, Any] = dict(health or {})
        self.api = ApiClient(self.port)
        self._session_id: str = ""
        self._round_started_at: Optional[float] = None
        self._recite_score_state: dict[str, Any] = {"status": "idle", "report": None, "history": [], "message": ""}
        self._active_summary_dialog: Optional[SummaryDialog] = None
        self.data_dir = Path(self.layout.get("data_dir") or ".")
        self.settings_path = self.data_dir / "gui_settings.json"

        self.samples: list[dict[str, Any]] = []
        self.scripts: list[dict[str, Any]] = []
        self.script: Optional[dict[str, Any]] = None
        self._scene_scripts: dict[str, Optional[dict[str, Any]]] = {
            "speech": None,
            "recite": None,
            "defense": None,
        }
        self.cues: list[dict[str, Any]] = []
        self.cue_items: list[CueItem] = []

        self.session: dict[str, Any] = self._empty_session({})
        self.tick: dict[str, Any] = {
            "status": "idle", "stall_seconds": 0.0, "vad": False, "elapsed_seconds": 0.0,
            "hold_seconds": 0.0, "whisper_pending": False, "ready_for_prompt": False, "perf": {},
        }
        self.resume_info: Optional[dict[str, Any]] = None
        self.connected = False
        self._ws_script_id = ""
        self._pending_start = False
        self._fullscreen = False
        self._muted = False
        self._veil_visible = False
        self._veil_custom = False
        self._requesting_mic = False
        self._auto_summary_shown = False
        self._scene_switch_guard_until = 0.0
        self._echo_guard_until = 0.0
        self._summary_open = False
        self._summarizing = False
        self._tasks: list[AsyncTask] = []
        self._closing = False
        self._current_cue_scrolled = -1
        self._last_assistant: Optional[dict[str, Any]] = None
        self._whisper_recv: tuple[str, float] = ("", 0.0)
        self._whisper_generation = 0
        self._assistant_generation = 0
        self._events_sig: tuple[Any, ...] = ()
        self._last_cue_index = -1
        self._mic_level = 0.0
        self._defense_dialog: Optional[DefenseDialog] = None
        self._defense_attached = False
        self._defense_sid = ""
        self._defense_phase = "presentation"
        self._defense_started_at = 0.0
        self._defense_presenter: Optional[dict[str, Any]] = None
        self._bootstrap_tries = 0
        self._countdown_left = 0
        self._countdown_voice_gen = 0
        self._countdown_step_seq = 0
        self._countdown_total = 0
        self._countdown_action: Optional[Callable[[], None]] = None
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(1000)
        self._countdown_timer.timeout.connect(self._on_countdown_tick)
        self._countdown_warm_timer = QTimer(self)
        self._countdown_warm_timer.setSingleShot(True)
        self._countdown_warm_timer.setInterval(140)
        self._countdown_warm_timer.timeout.connect(self._on_countdown_warm_timeout)
        self._countdown_warm_args: Optional[tuple[int, str, int]] = None

        self._load_settings()
        self._ui_scale = self._normalize_ui_scale(self.ui_prefs.get("ui_scale", 1.0))
        self.ui_prefs["ui_scale"] = self._ui_scale
        self._apply_app_ui_scale()

        self.setWindowTitle("X EarWhisper · 原生桌面版")
        self._set_window_icon()
        self.setMinimumSize(1240, 720)
        self._size_and_center()

        self.player = SoundPlayer(self)
        self.echo_suppressor = DesktopEchoSuppressor()
        self.aec3_suppressor: Optional[DesktopAEC3Suppressor] = None
        self.mic = MicCapture(self)
        self.ws = SessionClient(self.port, parent=self)
        self.media_keys = MediaKeyListener(self)
        self._last_media_key_at = 0.0

        self._build_ui()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._bind_audio_and_ws()
        self._build_shortcuts()
        self._apply_player_options()
        self._apply_scene_visuals()
        self._apply_ui_scale_visuals()
        self._refresh_zoom_controls()
        self._update_controls()
        self._render_whisper()
        self._render_metrics()
        self._render_events()
        self._render_assistant()

        QTimer.singleShot(0, self._bootstrap)

    # ------------------------------------------------------------------ 设置与窗口
    def _load_settings(self) -> None:
        raw: dict[str, Any] = {}
        try:
            if self.settings_path.is_file():
                raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(raw.get("config") if isinstance(raw.get("config"), dict) else {})
        ui = dict(DEFAULT_UI)
        ui.update(raw.get("ui") if isinstance(raw.get("ui"), dict) else {})
        if raw.get("last_script_id") and not ui.get("last_script_id"):
            ui["last_script_id"] = str(raw.get("last_script_id"))

        # 规范化
        _scene_init = cfg.get("scene_mode") if cfg.get("scene_mode") in SCENE_MODE_IDS else "speech"
        _strat_init = cfg.get("recite_strategy") if cfg.get("recite_strategy") in ("coach", "legacy") else "coach"
        _thr_hi_init = 6.0 if (_scene_init == "recite" and _strat_init != "legacy") else 4.0
        try:
            cfg["threshold"] = max(1.0, min(_thr_hi_init, round(float(cfg.get("threshold")), 1)))
        except (TypeError, ValueError):
            cfg["threshold"] = 2.0
        if cfg.get("llm_mode") not in ("auto", "brain", "condensed", "script", "ollama", "api"):
            cfg["llm_mode"] = "auto"
        if str(cfg.get("voice")) in LEGACY_VOICES or not cfg.get("voice"):
            cfg["voice"] = "xiaoya"
        try:
            cfg["speed"] = int(cfg.get("speed") if int(cfg.get("speed")) in (-1, 0, 1) else 0)
        except (TypeError, ValueError):
            cfg["speed"] = 0
        cfg["whisper_enabled"] = bool(cfg.get("whisper_enabled", True))
        try:
            cfg["repeat_limit"] = max(1, min(3, int(cfg.get("repeat_limit") or 2)))
        except (TypeError, ValueError):
            cfg["repeat_limit"] = 2
        if cfg.get("hint_mode") not in HINT_MODE_IDS:
            cfg["hint_mode"] = "resume_stop"
        try:
            cfg["hint_chars"] = max(1, min(60, int(round(float(cfg.get("hint_chars") or 16)))))
        except (TypeError, ValueError):
            cfg["hint_chars"] = 16
        if cfg.get("scene_mode") not in SCENE_MODE_IDS:
            cfg["scene_mode"] = "speech"
        if cfg.get("recite_reminder_mode") not in RECITE_REMINDER_IDS:
            cfg["recite_reminder_mode"] = "passive"
        if cfg.get("recite_strategy") not in RECITE_STRATEGY_IDS:
            cfg["recite_strategy"] = "coach"
        if cfg.get("recite_eval_mode") not in RECITE_EVAL_MODE_IDS:
            cfg["recite_eval_mode"] = "key_points"
        cfg["recite_llm_score"] = bool(cfg.get("recite_llm_score", True))
        if cfg.get("brain_persona") not in BRAIN_PERSONA_IDS:
            cfg["brain_persona"] = "warm"
        cfg["brain_paraphrase_ok"] = bool(cfg.get("brain_paraphrase_ok", True))
        cfg["brain_rescue_ok"] = bool(cfg.get("brain_rescue_ok", True))
        cfg["speaker_enabled"] = bool(cfg.get("speaker_enabled", True))
        try:
            cfg["speaker_threshold"] = max(0.20, min(0.60, round(float(cfg.get("speaker_threshold") or 0.36), 2)))
        except (TypeError, ValueError):
            cfg["speaker_threshold"] = 0.36
        self.config = cfg

        ui["auto_whisper"] = bool(ui.get("auto_whisper", True))
        ui["demo_mode"] = bool(ui.get("demo_mode", False))
        ui["recite_veil"] = bool(ui.get("recite_veil", True))
        try:
            ui["ui_scale"] = max(0.8, min(2.0, round(float(ui.get("ui_scale", 1.0) or 1.0), 2)))
        except (TypeError, ValueError):
            ui["ui_scale"] = 1.0
        try:
            ui["start_countdown"] = max(0, min(10, int(round(float(ui.get("start_countdown", 3) or 0)))))
        except (TypeError, ValueError):
            ui["start_countdown"] = 3
        try:
            ui["whisper_volume"] = max(0.0, min(1.0, float(ui.get("whisper_volume", 0.85))))
        except (TypeError, ValueError):
            ui["whisper_volume"] = 0.85
        if ui.get("whisper_pan") not in ("left", "both", "right"):
            ui["whisper_pan"] = "both"
        for key in ("mic_device", "output_device"):
            val = ui.get(key)
            if val in ("", None):
                ui[key] = None
            else:
                try:
                    ui[key] = int(val)
                except (TypeError, ValueError):
                    ui[key] = None
        ui["last_script_id"] = str(ui.get("last_script_id") or "")
        self.ui_prefs = ui

    def _save_settings(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            payload = {"config": self.config, "ui": self.ui_prefs, "saved_at": time.time()}
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.settings_path)
        except Exception:
            pass

    # ------------------------------------------------------------------ 界面缩放
    UI_SCALE_MIN = 0.8
    UI_SCALE_MAX = 2.0
    UI_SCALE_STEP = 0.1

    @classmethod
    def _normalize_ui_scale(cls, value: Any) -> float:
        try:
            scale = float(value)
        except (TypeError, ValueError):
            scale = 1.0
        # 吸附到 5% 档位，按钮与快捷键缩放结果稳定可预期
        scale = round(scale / 0.05) * 0.05
        return round(max(cls.UI_SCALE_MIN, min(cls.UI_SCALE_MAX, scale)), 2)

    def _px(self, value: float) -> int:
        """布局固定像素（顶栏高度、图标等不随阅读字号缩放，避免小屏布局溢出）。"""
        return max(1, int(round(float(value))))

    def _font_px(self, value: float) -> int:
        """随界面缩放变化的阅读字号（px）。"""
        scale = float(getattr(self, "_ui_scale", 1.0) or 1.0)
        return max(1, int(round(float(value) * scale)))

    def _apply_app_ui_scale(self) -> None:
        app = QApplication.instance()
        if app is not None:
            apply_ui_scale(app, self._ui_scale)

    def _apply_ui_scale_visuals(self) -> None:
        """同步随缩放变化的阅读字号与固定布局尺寸。"""
        if hasattr(self, "header_bar"):
            self.header_bar.setFixedHeight(self._px(64))
        if hasattr(self, "header_sep"):
            self.header_sep.setFixedHeight(self._px(26))
        if hasattr(self, "brand_icon_label"):
            self.brand_icon_label.setFixedSize(self._px(34), self._px(34))
            pix = getattr(self, "_brand_icon_pix", None)
            if isinstance(pix, QPixmap) and not pix.isNull():
                side = self._px(32)
                self.brand_icon_label.setPixmap(pix.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            if self.brand_icon_label.text() == "EW":
                self.brand_icon_label.setStyleSheet(
                    f"background:{ACCENT}; color:#fff8ef; border-radius:{self._px(10)}px; "
                    f"font-weight:800; font-size:{self._font_px(12)}px;"
                )
        if hasattr(self, "veil_title"):
            self.veil_title.setStyleSheet(
                f"font-size: {self._font_px(21)}px; font-weight: 700; color: #1f1b16; background: transparent;"
            )
        if hasattr(self, "cd_kicker"):
            self.cd_kicker.setStyleSheet(
                f"font-size: {self._font_px(12)}px; font-weight: 700; letter-spacing: {self._font_px(1)}px; "
                "color: #9a6a2f; background: transparent;"
            )
        if hasattr(self, "countdown_number"):
            self.countdown_number.setStyleSheet(
                f"font-size: {self._font_px(88)}px; font-weight: 800; color: #20180f; background: transparent;"
            )
        if hasattr(self, "cd_title"):
            self.cd_title.setStyleSheet(
                f"font-size: {self._font_px(18)}px; font-weight: 700; color: #2a2117; background: transparent;"
            )
        if hasattr(self, "whisper_text"):
            self._render_whisper()
        if hasattr(self, "stage_prev_text"):
            self.stage_prev_text.setMaximumHeight(max(54, self._font_px(54)))
        if hasattr(self, "stage_prev_wrap"):
            # 放大阅读字号后「上一句」优先级最低，小屏高度紧张时自动收起，保证主句与控制坞完整可见
            self.stage_prev_wrap.setVisible(self._ui_scale <= 1.05)
        if hasattr(self, "stage_next_text"):
            self.stage_next_text.setMaximumHeight(max(72, self._font_px(72)))
        if hasattr(self, "script_combo"):
            self.script_combo.setMinimumWidth(self._px(128))
            self.script_combo.setMaximumWidth(self._px(178))
        if hasattr(self, "stage_stack"):
            try:
                self._render_stage_hint()
            except Exception:
                pass

    def _refresh_zoom_controls(self) -> None:
        label = f"{int(round(self._ui_scale * 100))}%"
        if hasattr(self, "zoom_label_btn"):
            self.zoom_label_btn.setText(label)
            self.zoom_label_btn.setToolTip(f"当前界面字号缩放 {label}；点击恢复 100%（Ctrl+0）")
        if hasattr(self, "zoom_out_btn"):
            self.zoom_out_btn.setEnabled(self._ui_scale > self.UI_SCALE_MIN + 1e-6)
        if hasattr(self, "zoom_in_btn"):
            self.zoom_in_btn.setEnabled(self._ui_scale < self.UI_SCALE_MAX - 1e-6)

    def set_ui_scale(self, scale: Any, *, save: bool = True) -> None:
        new_scale = self._normalize_ui_scale(scale)
        if abs(new_scale - self._ui_scale) < 1e-6:
            return
        self._ui_scale = new_scale
        self.ui_prefs["ui_scale"] = new_scale
        self._apply_app_ui_scale()
        self._apply_ui_scale_visuals()
        self._refresh_zoom_controls()
        if save:
            self._save_settings()

    def zoom_in(self) -> None:
        cur = float(self._ui_scale)
        self.set_ui_scale(min(self.UI_SCALE_MAX, cur + self.UI_SCALE_STEP))

    def zoom_out(self) -> None:
        cur = float(self._ui_scale)
        self.set_ui_scale(max(self.UI_SCALE_MIN, cur - self.UI_SCALE_STEP))

    def reset_zoom(self) -> None:
        self.set_ui_scale(1.0)

    def _set_window_icon(self) -> None:
        candidates = [
            Path(self.layout.get("app_dir") or ".") / "desktop" / "icon.ico",
            Path(__file__).resolve().parent / "icon.ico",
            Path(__file__).resolve().parent / "icon.png",
        ]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.insert(0, Path(meipass) / "desktop" / "icon.ico")
        for path in candidates:
            if path.is_file():
                self.setWindowIcon(QIcon(str(path)))
                return

    def _size_and_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1480, 900)
            return
        avail = screen.availableGeometry()
        width = min(1560, max(1260, avail.width() - 80))
        height = min(940, max(740, avail.height() - 80))
        self.resize(min(width, avail.width()), min(height, avail.height()))
        frame = self.frameGeometry()
        frame.moveCenter(avail.center())
        self.move(frame.topLeft())

    # ------------------------------------------------------------------ UI 构建
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("RootWidget")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        body = QWidget()
        body.setObjectName("BodyArea")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(18, 14, 18, 16)
        body_layout.setSpacing(0)
        root.addWidget(body, 1)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(7)
        body_layout.addWidget(self.splitter)
        self.splitter.addWidget(self._build_cue_panel())
        self.splitter.addWidget(self._build_center_column())
        self.splitter.addWidget(self._build_right_column())
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([252, 800, 342])

        self.toast_label = QLabel(central)
        self.toast_label.setObjectName("ToastLabel")
        self.toast_label.setAlignment(Qt.AlignCenter)
        self.toast_label.setVisible(False)
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self.toast_label.hide)

        # 初始刷新
        self._sync_header_scripts()
        self._refresh_health_derived()

    def _brand_icon(self) -> QWidget:
        icon_label = QLabel()
        self.brand_icon_label = icon_label
        icon_label.setFixedSize(self._px(34), self._px(34))
        icon_paths = [
            Path(__file__).resolve().parent / "icon.png",
            Path(self.layout.get("app_dir") or ".") / "desktop" / "icon.png",
        ]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            icon_paths.insert(0, Path(meipass) / "desktop" / "icon.png")
        pix = QPixmap()
        for path in icon_paths:
            if path.is_file() and pix.load(str(path)):
                self._brand_icon_pix = pix
                side = self._px(32)
                icon_label.setPixmap(pix.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                break
        if pix.isNull():
            icon_label.setText("EW")
            icon_label.setAlignment(Qt.AlignCenter)
            icon_label.setStyleSheet(
                f"background:{ACCENT}; color:#fff8ef; border-radius:{self._px(10)}px; "
                f"font-weight:800; font-size:{self._px(12)}px;"
            )
        return icon_label

    def _build_header(self) -> QWidget:
        """顶栏：品牌 + 稿本标题/场景 + 状态与工具（对齐 Web 的 console-top）。"""
        header = QFrame()
        self.header_bar = header
        header.setObjectName("HeaderBar")
        header.setFixedHeight(self._px(64))
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 7, 18, 7)
        layout.setSpacing(9)

        layout.addWidget(self._brand_icon())

        brand = QVBoxLayout()
        brand.setSpacing(0)
        brand_title = QLabel("X EarWhisper")
        brand_title.setObjectName("BrandTitle")
        brand_sub = QLabel("原生桌面端")
        brand_sub.setObjectName("BrandSub")
        brand.addWidget(brand_title)
        brand.addWidget(brand_sub)
        layout.addLayout(brand)

        sep = QFrame()
        self.header_sep = sep
        sep.setFrameShape(QFrame.VLine)
        sep.setObjectName("TopDivider")
        sep.setFixedHeight(self._px(26))
        layout.addWidget(sep)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.top_script_title = QLabel("正在加载稿本…")
        self.top_script_title.setObjectName("TopTitle")
        self.top_script_title.setMinimumWidth(120)
        title_col.addWidget(self.top_script_title)
        sub_row = QHBoxLayout()
        sub_row.setSpacing(6)
        self.scene_chip = _button("演讲提词", "chip")
        self.scene_chip.setToolTip("切换使用场景（B）")
        self.scene_chip.clicked.connect(self.switch_scene)
        sub_row.addWidget(self.scene_chip)
        self.top_meta_label = QLabel("0 句")
        self.top_meta_label.setObjectName("SmallMuted")
        sub_row.addWidget(self.top_meta_label)
        self.speaker_chip = QLabel("声纹待锁定")
        self.speaker_chip.setObjectName("TopSub")
        sub_row.addWidget(self.speaker_chip)
        sub_row.addStretch(1)
        title_col.addLayout(sub_row)
        layout.addLayout(title_col, 1)

        self.edit_btn = _button("编辑", "ghost", "sm")
        self.edit_btn.setToolTip("编辑当前稿本")
        self.edit_btn.clicked.connect(self.open_edit_script)
        layout.addWidget(self.edit_btn)

        self.script_combo = QComboBox()
        self.script_combo.setMinimumWidth(128)
        self.script_combo.setMaximumWidth(178)
        self.script_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.script_combo.setToolTip("切换稿本（Ctrl+O）")
        self.script_combo.currentIndexChanged.connect(self._on_script_combo_changed)
        layout.addWidget(self.script_combo)

        self.new_btn = _button("＋ 新建", "ghost", "sm")
        self.new_btn.setToolTip("新建稿本（Ctrl+N）")
        self.new_btn.clicked.connect(self.open_new_script)
        layout.addWidget(self.new_btn)
        self.delete_btn = _button("删除", "ghost", "sm")
        self.delete_btn.setToolTip("删除当前自定义稿本")
        self.delete_btn.clicked.connect(self.delete_current_script)
        layout.addWidget(self.delete_btn)

        self.conn_label = QLabel("连接中…")
        self.conn_label.setObjectName("StatusPill")
        self.conn_label.setProperty("tone", "warn")
        layout.addWidget(self.conn_label)

        self.model_chip = QLabel("原句直提")
        self.model_chip.setObjectName("TopModel")
        layout.addWidget(self.model_chip)

        offline = QLabel("本地离线")
        self.offline_label = offline
        offline.setObjectName("TopOffline")
        layout.addWidget(offline)

        self.shortcuts_btn = _button("快捷键 ?", "ghost", "sm")
        self.shortcuts_btn.setToolTip("查看快捷键（? / F1）")
        self.shortcuts_btn.clicked.connect(self.open_shortcuts)
        layout.addWidget(self.shortcuts_btn)
        self.settings_btn = _button("设置", "ghost", "sm")
        self.settings_btn.setToolTip("打开设置（Ctrl+,）")
        self.settings_btn.clicked.connect(self.open_settings)
        layout.addWidget(self.settings_btn)
        self.fullscreen_btn = _button("全屏 F", "ghost", "sm")
        self.fullscreen_btn.setToolTip("切换全屏（F）")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        layout.addWidget(self.fullscreen_btn)
        return header

    def _build_cue_panel(self) -> QWidget:
        """左栏：独立提词稿列表（对齐 Web 的 cue-panel）。"""
        panel = QFrame()
        panel.setObjectName("CuePanel")
        panel.setMinimumWidth(220)
        panel.setMaximumWidth(318)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        head = QFrame()
        head.setObjectName("CueHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(15, 13, 15, 11)
        hl.setSpacing(8)
        left_col = QVBoxLayout()
        left_col.setSpacing(3)
        self.cue_kicker = QLabel("提词稿")
        self.cue_kicker.setObjectName("PanelKicker")
        self.cue_summary = QLabel("0 句 · 按段落")
        self.cue_summary.setObjectName("CueSummary")
        self.cue_summary.setWordWrap(True)
        left_col.addWidget(self.cue_kicker)
        left_col.addWidget(self.cue_summary)
        hl.addLayout(left_col, 1)
        self.cue_badge = QLabel("0%")
        self.cue_badge.setObjectName("CueBadge")
        hl.addWidget(self.cue_badge, 0, Qt.AlignTop)
        layout.addWidget(head)

        self.cue_scroll = QScrollArea()
        self.cue_scroll.setWidgetResizable(True)
        self.cue_scroll.setFrameShape(QFrame.NoFrame)
        self.cue_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cue_host = QWidget()
        self.cue_layout = QVBoxLayout(self.cue_host)
        self.cue_layout.setContentsMargins(8, 6, 8, 12)
        self.cue_layout.setSpacing(2)
        self.cue_empty_label = _hint("选择稿本后，这里会显示逐句提词稿。", "Muted")
        self.cue_empty_label.setAlignment(Qt.AlignCenter)
        self.cue_layout.addWidget(self.cue_empty_label)
        self.cue_layout.addStretch(1)
        self.cue_scroll.setWidget(self.cue_host)
        layout.addWidget(self.cue_scroll, 1)

        self.cue_foot = QLabel("开始提词后，可以点句子手动定位")
        self.cue_foot.setObjectName("CueFoot")
        self.cue_foot.setAlignment(Qt.AlignCenter)
        self.cue_foot.setWordWrap(True)
        layout.addWidget(self.cue_foot)
        return panel

    def _build_center_column(self) -> QWidget:
        """中栏：舞台 + 演示注入条 + 控制坞（对齐 Web 的 col-center）。"""
        center = QWidget()
        col = QVBoxLayout(center)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(11)

        stage = QFrame()
        stage.setObjectName("StageCard")
        self.stage_card = stage
        sl = QVBoxLayout(stage)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        col.addWidget(stage, 1)

        # 舞台头部
        head = QFrame()
        head.setObjectName("StageHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(22, 14, 22, 11)
        hl.setSpacing(14)
        left_col = QVBoxLayout()
        left_col.setSpacing(3)
        self.stage_kicker = QLabel("提词台")
        self.stage_kicker.setObjectName("StageKicker")
        self.script_title_label = QLabel("正在加载稿本…")
        self.script_title_label.setObjectName("StageTitle")
        left_col.addWidget(self.stage_kicker)
        left_col.addWidget(self.script_title_label)
        hl.addLayout(left_col, 1)

        right_row = QHBoxLayout()
        right_row.setSpacing(10)
        self.status_pill = QLabel("准备就绪")
        self.status_pill.setObjectName("StatusPill")
        self.status_pill.setProperty("tone", "idle")
        right_row.addWidget(self.status_pill, 0, Qt.AlignVCenter)
        self.veil_toggle_btn = _button("遮住稿件", "chip")
        self.veil_toggle_btn.setToolTip("背诵模式可随时查看或重新遮住稿件")
        self.veil_toggle_btn.clicked.connect(self.toggle_veil)
        self.veil_toggle_btn.setVisible(False)
        right_row.addWidget(self.veil_toggle_btn, 0, Qt.AlignVCenter)

        self.defense_workbench_btn = _button("答辩工作台 · 记录", "chip")
        self.defense_workbench_btn.setToolTip("打开答辩工作台，查看历史答辩录音、离线转写、复盘与纪要")
        self.defense_workbench_btn.clicked.connect(self._open_defense_workbench_records)
        self.defense_workbench_btn.setVisible(False)
        right_row.addWidget(self.defense_workbench_btn, 0, Qt.AlignVCenter)

        self.pick_script_btn = _button("选择稿件", "soft")
        self.pick_script_btn.setToolTip("从「我的稿本」或「系统示例稿」中为当前场景选择一篇稿件（Ctrl+O）")
        self.pick_script_btn.clicked.connect(self._focus_script_combo)
        self.pick_script_btn.setVisible(True)
        right_row.addWidget(self.pick_script_btn, 0, Qt.AlignVCenter)

        self.progress_label = QLabel("第 1 / 1 句 · 0%")
        self.progress_label.setObjectName("StageCount")
        self.progress_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        right_row.addWidget(self.progress_label, 0, Qt.AlignVCenter)

        overall_col = QVBoxLayout()
        overall_col.setSpacing(4)
        self.overall_label = QLabel("整体进度 0%")
        self.overall_label.setObjectName("SmallMuted")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setFixedWidth(116)
        overall_col.addWidget(self.overall_label)
        overall_col.addWidget(self.progress_bar)
        right_row.addLayout(overall_col)
        hl.addLayout(right_row)
        sl.addWidget(head)

        # 舞台主体 / 遮稿页
        self.stage_stack = QStackedWidget()
        self.stage_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sl.addWidget(self.stage_stack, 1)

        body_page = QWidget()
        self.body_page = body_page
        bl = QVBoxLayout(body_page)
        bl.setContentsMargins(24, 14, 24, 10)
        bl.setSpacing(10)

        prev_wrap = QWidget()
        self.stage_prev_wrap = prev_wrap
        prev_box = QVBoxLayout(prev_wrap)
        prev_box.setContentsMargins(0, 0, 0, 0)
        prev_box.setSpacing(4)
        prev_label = QLabel("上一句")
        prev_label.setObjectName("StageLabel")
        self.stage_prev_text = QLabel("这是开场第一句，从你开口的那刻开始跟读。")
        self.stage_prev_text.setObjectName("StagePrevText")
        self.stage_prev_text.setWordWrap(True)
        self.stage_prev_text.setMaximumHeight(54)
        prev_box.addWidget(prev_label)
        prev_box.addWidget(self.stage_prev_text)
        bl.addWidget(prev_wrap)

        cur = QFrame()
        cur.setObjectName("StageCur")
        cl = QVBoxLayout(cur)
        cl.setContentsMargins(18, 8, 4, 8)
        cl.setSpacing(6)
        cur_head = QHBoxLayout()
        cur_head.setSpacing(8)
        self.stage_cur_label = QLabel("● 正在跟读")
        self.stage_cur_label.setObjectName("StageCurLabel")
        cur_head.addWidget(self.stage_cur_label)
        cur_head.addStretch(1)
        self.stage_cur_count = QLabel("已讲 0 / 0 字")
        self.stage_cur_count.setObjectName("StageLabelCount")
        cur_head.addWidget(self.stage_cur_count)
        cl.addLayout(cur_head)
        self.stage_cur_text = QLabel("选择稿本后，这里会显示当前要讲的句子。")
        self.stage_cur_text.setObjectName("StageCurText")
        self.stage_cur_text.setWordWrap(True)
        self.stage_cur_text.setTextFormat(Qt.RichText)
        self.stage_cur_text.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.stage_cur_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stage_cur_text.setMinimumHeight(120)
        cl.addWidget(self.stage_cur_text, 1)
        bl.addWidget(cur, 1)

        next_box = QVBoxLayout()
        next_box.setSpacing(4)
        next_label = QLabel("下一句 · 只有卡壳时才会从耳机里提醒")
        next_label.setObjectName("StageLabel")
        self.stage_next_text = QLabel("")
        self.stage_next_text.setObjectName("StageNextText")
        self.stage_next_text.setWordWrap(True)
        self.stage_next_text.setMaximumHeight(72)
        next_box.addWidget(next_label)
        next_box.addWidget(self.stage_next_text)
        bl.addLayout(next_box)
        self.stage_stack.addWidget(body_page)

        veil_page = QWidget()
        veil_layout = QVBoxLayout(veil_page)
        veil_layout.setContentsMargins(30, 20, 30, 24)
        veil_layout.addStretch(1)
        veil_card = QFrame()
        veil_card.setObjectName("VeilCard")
        vc = QVBoxLayout(veil_card)
        vc.setContentsMargins(28, 26, 28, 26)
        vc.setSpacing(10)
        self.veil_title = QLabel("稿件已遮住")
        self.veil_title.setAlignment(Qt.AlignCenter)
        self.veil_title.setStyleSheet(
            f"font-size: {self._font_px(21)}px; font-weight: 700; color: #1f1b16; background: transparent;"
        )
        vc.addWidget(self.veil_title)
        veil_desc = _hint(
            "按记忆往下背，卡顿时耳朵里会先给一点引子。\n需要看稿时点上方「显示稿件」。",
            "Muted",
        )
        veil_desc.setAlignment(Qt.AlignCenter)
        vc.addWidget(veil_desc)
        show_btn = _button("显示稿件", "soft")
        show_btn.clicked.connect(self.toggle_veil)
        vc.addWidget(show_btn, 0, Qt.AlignCenter)
        veil_layout.addWidget(veil_card)
        veil_layout.addStretch(1)
        self.stage_stack.addWidget(veil_page)
        self.veil_page = veil_page

        countdown_page = QWidget()
        countdown_layout = QVBoxLayout(countdown_page)
        countdown_layout.setContentsMargins(30, 20, 30, 24)
        countdown_layout.addStretch(1)
        countdown_card = QFrame()
        countdown_card.setObjectName("VeilCard")
        cc = QVBoxLayout(countdown_card)
        cc.setContentsMargins(28, 26, 28, 26)
        cc.setSpacing(8)
        self.cd_kicker = QLabel("准备开讲")
        self.cd_kicker.setAlignment(Qt.AlignCenter)
        self.cd_kicker.setStyleSheet(
            f"font-size: {self._font_px(12)}px; font-weight: 700; letter-spacing: {self._font_px(1)}px; "
            "color: #9a6a2f; background: transparent;"
        )
        cc.addWidget(self.cd_kicker)
        self.countdown_number = QLabel("3")
        self.countdown_number.setAlignment(Qt.AlignCenter)
        self.countdown_number.setStyleSheet(
            f"font-size: {self._font_px(88)}px; font-weight: 800; color: #20180f; background: transparent;"
        )
        cc.addWidget(self.countdown_number)
        self.cd_title = QLabel("倒计时结束后自动开始")
        self.cd_title.setAlignment(Qt.AlignCenter)
        self.cd_title.setStyleSheet(
            f"font-size: {self._font_px(18)}px; font-weight: 700; color: #2a2117; background: transparent;"
        )
        cc.addWidget(self.cd_title)
        self.countdown_desc = _hint("", "Muted")
        self.countdown_desc.setAlignment(Qt.AlignCenter)
        cc.addWidget(self.countdown_desc)
        countdown_layout.addWidget(countdown_card)
        countdown_layout.addStretch(1)
        self.stage_stack.addWidget(countdown_page)
        self.countdown_page = countdown_page

        # 舞台底部提示条
        foot = QFrame()
        foot.setObjectName("StageFoot")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(22, 8, 22, 8)
        fl.setSpacing(12)
        self.stage_live_hint = QLabel("● 准备就绪")
        self.stage_live_hint.setObjectName("StageLiveHint")
        self.stage_live_hint.setProperty("live", "false")
        fl.addWidget(self.stage_live_hint)
        fl.addStretch(1)
        self.stage_foot_tip = QLabel("戴好耳机，点「开始提词」；不用盯着屏幕，正常讲就好。")
        self.stage_foot_tip.setObjectName("StageFootTip")
        fl.addWidget(self.stage_foot_tip, 1)

        # 界面缩放控件（Ctrl+- / Ctrl+= / Ctrl+0，或按住 Ctrl 滚动鼠标滚轮）
        zoom_box = QHBoxLayout()
        zoom_box.setContentsMargins(0, 0, 0, 0)
        zoom_box.setSpacing(4)
        self.zoom_out_btn = _button("A−", "chip")
        self.zoom_out_btn.setToolTip("缩小界面（Ctrl+- / Ctrl+滚轮）")
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        zoom_box.addWidget(self.zoom_out_btn)
        self.zoom_label_btn = _button("100%", "chip")
        self.zoom_label_btn.setToolTip("当前界面缩放 100%；点击恢复默认（Ctrl+0）")
        self.zoom_label_btn.clicked.connect(self.reset_zoom)
        zoom_box.addWidget(self.zoom_label_btn)
        self.zoom_in_btn = _button("A＋", "chip")
        self.zoom_in_btn.setToolTip("放大界面（Ctrl+= / Ctrl+滚轮）")
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        zoom_box.addWidget(self.zoom_in_btn)
        fl.addLayout(zoom_box)
        sl.addWidget(foot)

        # 演示注入条
        self.demo_frame = QFrame()
        self.demo_frame.setObjectName("DemoStrip")
        demo_layout = QVBoxLayout(self.demo_frame)
        demo_layout.setContentsMargins(13, 10, 13, 10)
        demo_layout.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setSpacing(7)
        demo_badge = QLabel("演示注入")
        demo_badge.setObjectName("DemoBadge")
        row1.addWidget(demo_badge)
        self.demo_hint = _hint("无需真实麦克风，点一下模拟你说出的内容", "SmallMuted", wrap=False)
        row1.addWidget(self.demo_hint)
        row1.addStretch(1)
        self.demo_speak_btn = _button("讲一句", "soft", "sm")
        self.demo_speak_btn.setToolTip("把当前句的一小段模拟成你刚说出的话")
        self.demo_speak_btn.clicked.connect(self.sim_speak)
        self.demo_jump_btn = _button("跳稿", "soft", "sm")
        self.demo_jump_btn.clicked.connect(self.sim_jump)
        self.demo_para_btn = _button("改口", "soft", "sm")
        self.demo_para_btn.clicked.connect(self.sim_paraphrase)
        for btn in (self.demo_speak_btn, self.demo_jump_btn, self.demo_para_btn):
            row1.addWidget(btn)
        demo_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(5)
        wake_label = QLabel("小爱同学")
        wake_label.setObjectName("DemoVoiceLabel")
        row2.addWidget(wake_label)
        self.voice_hint_btn = _button("「提醒」", "chip")
        self.voice_hint_btn.clicked.connect(lambda: self.sim_voice("小爱同学，提醒"))
        self.voice_restart_all_btn = _button("「重新开始」", "chip")
        self.voice_restart_all_btn.clicked.connect(lambda: self.sim_voice("小爱同学，重新开始"))
        self.voice_seek_btn = _button("「从第三段开始」", "chip")
        self.voice_seek_btn.clicked.connect(lambda: self.sim_voice("小爱同学，从第三段开始"))
        self.voice_pause_btn = _button("「暂停」", "chip")
        self.voice_pause_btn.clicked.connect(lambda: self.sim_voice("小爱同学，暂停"))
        self.voice_resume_btn = _button("「继续」", "chip")
        self.voice_resume_btn.clicked.connect(lambda: self.sim_voice("小爱同学，继续"))
        for btn in (self.voice_hint_btn, self.voice_restart_all_btn, self.voice_seek_btn,
                    self.voice_pause_btn, self.voice_resume_btn):
            row2.addWidget(btn)
        row2.addStretch(1)
        demo_layout.addLayout(row2)
        col.addWidget(self.demo_frame)

        # 控制坞
        dock = QFrame()
        dock.setObjectName("ControlDock")
        dl = QHBoxLayout(dock)
        dl.setContentsMargins(13, 11, 13, 11)
        dl.setSpacing(12)

        primary_col = QVBoxLayout()
        primary_col.setSpacing(4)
        self.primary_btn = _button("开始提词（空格）", "primary", "lg")
        self.primary_btn.setMinimumWidth(138)
        self.primary_btn.clicked.connect(self.primary_action)
        primary_col.addWidget(self.primary_btn)
        self.finish_btn = _button("结束（Ctrl+Enter）", "ghost", "sm")
        self.finish_btn.setObjectName("DockEnd")
        self.finish_btn.clicked.connect(self.finish_session)
        primary_col.addWidget(self.finish_btn, 0, Qt.AlignHCenter)
        dl.addLayout(primary_col)

        gauge = QFrame()
        gauge.setObjectName("DockGauge")
        gauge.setProperty("state", "idle")
        self.dock_gauge = gauge
        gl = QVBoxLayout(gauge)
        gl.setContentsMargins(14, 7, 14, 7)
        gl.setSpacing(5)
        gt = QHBoxLayout()
        gt.setSpacing(6)
        g_label = QLabel("卡顿时长")
        g_label.setObjectName("DockGaugeLabel")
        gt.addWidget(g_label)
        self.stall_label = QLabel("0.0")
        self.stall_label.setObjectName("DockStall")
        gt.addWidget(self.stall_label)
        self.threshold_label = QLabel("阈值 2.0s")
        self.threshold_label.setObjectName("DockStallTotal")
        gt.addWidget(self.threshold_label)
        gt.addStretch(1)
        self.gauge_state_label = QLabel("待机")
        self.gauge_state_label.setObjectName("DockGaugeState")
        self.gauge_state_label.setProperty("state", "idle")
        gt.addWidget(self.gauge_state_label)
        gl.addLayout(gt)

        self.stall_bar = QProgressBar()
        self.stall_bar.setRange(0, 1000)
        self.stall_bar.setValue(0)
        self.stall_bar.setTextVisible(False)
        self.stall_bar.setFixedHeight(5)
        self.stall_bar.setProperty("level", "idle")
        gl.addWidget(self.stall_bar)

        slider_row = QHBoxLayout()
        slider_row.setSpacing(8)
        s_label = QLabel("修正阈值")
        s_label.setObjectName("SmallMuted")
        slider_row.addWidget(s_label)
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(10, 40)
        self.threshold_slider.setSingleStep(1)
        self.threshold_slider.setPageStep(1)
        self.threshold_slider.setValue(int(round(float(self.config.get("threshold") or 2.0) * 10)))
        self.threshold_slider.setFixedHeight(18)
        self.threshold_slider.setToolTip("拖动调整卡顿触发阈值（也可按 [ / ]）")
        self.threshold_slider.valueChanged.connect(self._on_threshold_slider)
        slider_row.addWidget(self.threshold_slider, 1)
        gl.addLayout(slider_row)
        dl.addWidget(gauge, 1)

        tools = QHBoxLayout()
        tools.setSpacing(5)
        self.prev_btn = _button("上一句\n←", "tool")
        self.prev_btn.setToolTip("回到上一句（←）")
        self.prev_btn.clicked.connect(lambda: self._send_control("prev"))
        tools.addWidget(self.prev_btn)
        self.hold_btn = _button("停一下\nH", "tool")
        self.hold_btn.setToolTip("我自己停一下：手动停顿期间不会触发耳语，再次开口自动恢复（H）")
        self.hold_btn.clicked.connect(self.toggle_hold)
        tools.addWidget(self.hold_btn)
        self.skip_btn = _button("跳过\nS", "tool")
        self.skip_btn.setToolTip("跳到下一句（也可以说「跳过」，快捷键 S）")
        self.skip_btn.clicked.connect(lambda: self._send_control("skip"))
        tools.addWidget(self.skip_btn)
        self.restart_btn = _button("重来\nR", "tool")
        self.restart_btn.setToolTip("回到当前句开头重讲（也可以说「重来」，快捷键 R）")
        self.restart_btn.clicked.connect(lambda: self._send_control("restart"))
        tools.addWidget(self.restart_btn)
        self.mute_btn = _button("静音\nM", "tool")
        self.mute_btn.setToolTip("静音耳机耳语（M）")
        self.mute_btn.clicked.connect(self.toggle_mute)
        tools.addWidget(self.mute_btn)
        self.replay_btn = _button("重播\nP", "tool")
        self.replay_btn.setToolTip("重播上一句耳语（P）")
        self.replay_btn.clicked.connect(self.replay_whisper)
        tools.addWidget(self.replay_btn)
        dl.addLayout(tools)

        col.addWidget(dock)
        return center

    def _build_right_column(self) -> QWidget:
        """右栏：耳返提示 + 迷你统计 + 延迟看板 + 实时听到 + 现场动态 + 语音助手。"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(318)
        scroll.setMaximumWidth(392)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 10)
        layout.setSpacing(10)

        # 耳返提示卡（深色）
        whisper_card = QFrame()
        whisper_card.setObjectName("WhisperCard")
        whisper_card.setMinimumHeight(224)
        wl = QVBoxLayout(whisper_card)
        wl.setContentsMargins(16, 13, 16, 10)
        wl.setSpacing(7)
        head = QHBoxLayout()
        head.setSpacing(8)
        brand = QLabel("耳返 · 耳边提示")
        brand.setObjectName("WhisperBrand")
        head.addWidget(brand)
        head.addStretch(1)
        self.whisper_badge = QLabel("待机")
        self.whisper_badge.setObjectName("StatusPill")
        self.whisper_badge.setProperty("tone", "idle")
        head.addWidget(self.whisper_badge)
        wl.addLayout(head)
        self.whisper_meta = QLabel("")
        self.whisper_meta.setObjectName("WhisperMeta")
        self.whisper_meta.setVisible(False)
        wl.addWidget(self.whisper_meta)
        self.whisper_text = QLabel("")
        self.whisper_text.setObjectName("WhisperText")
        self.whisper_text.setWordWrap(True)
        self.whisper_text.setMinimumHeight(84)
        self.whisper_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        wl.addWidget(self.whisper_text, 1)
        self.whisper_sub = _hint("", "SmallMuted")
        self.whisper_sub.setWordWrap(True)
        wl.addWidget(self.whisper_sub)
        wbtns = QHBoxLayout()
        wbtns.setSpacing(7)
        self.whisper_play_btn = _button("重播（P）", "whisper", "sm")
        self.whisper_play_btn.clicked.connect(self.replay_whisper)
        wbtns.addWidget(self.whisper_play_btn)
        self.stop_audio_btn = _button("停止播放", "whisperGhost", "sm")
        self.stop_audio_btn.clicked.connect(self.stop_audio)
        wbtns.addWidget(self.stop_audio_btn)
        wbtns.addStretch(1)
        wl.addLayout(wbtns)
        wl.addWidget(WaveBars())
        layout.addWidget(whisper_card)

        # 迷你统计
        stats_row = QHBoxLayout()
        stats_row.setSpacing(8)
        stat_defs = [
            ("讲述时长", "elapsed_label", "00:00"),
            ("识别字数", "mini_chars", "0 字"),
            ("耳语次数", "mini_whispers", "0 次"),
        ]
        for caption, attr, default in stat_defs:
            box = QFrame()
            box.setObjectName("MiniStat")
            bv = QVBoxLayout(box)
            bv.setContentsMargins(11, 8, 11, 9)
            bv.setSpacing(1)
            cap = QLabel(caption)
            cap.setObjectName("MiniStatLabel")
            val = QLabel(default)
            val.setObjectName("MiniStatValue")
            bv.addWidget(cap)
            bv.addWidget(val)
            setattr(self, attr, val)
            stats_row.addWidget(box, 1)
        layout.addLayout(stats_row)

        # 延迟看板
        perf_card = QFrame()
        perf_card.setObjectName("SideCard")
        pl = QVBoxLayout(perf_card)
        pl.setContentsMargins(14, 11, 14, 10)
        pl.setSpacing(5)
        phead = QHBoxLayout()
        phead.setSpacing(6)
        p_title = QLabel("延迟看板")
        p_title.setObjectName("SideTitle")
        phead.addWidget(p_title)
        phead.addStretch(1)
        cpu_cap = QLabel("进程 CPU")
        cpu_cap.setObjectName("PerfLabel")
        phead.addWidget(cpu_cap)
        self.metric_labels: dict[str, QLabel] = {}
        self.metric_avg_labels: dict[str, QLabel] = {}
        self.metric_labels["cpu"] = QLabel("—")
        self.metric_labels["cpu"].setObjectName("PerfCpu")
        phead.addWidget(self.metric_labels["cpu"])
        pl.addLayout(phead)

        perf_rows = [
            ("asr", "音频采集 → ASR", "last_asr_ms", "avg_asr_ms"),
            ("align", "识别 → 对齐/光标", "last_align_ms", "avg_align_ms"),
            ("e2e", "收音 → 对齐（端到端）", "last_e2e_ms", "avg_e2e_ms"),
            ("play", "触发提示 → 开始播放", "last_play_ms", "avg_play_ms"),
        ]
        self._perf_keys = perf_rows
        for key, caption, _last_key, _avg_key in perf_rows:
            row = QHBoxLayout()
            row.setSpacing(6)
            lab = QLabel(caption)
            lab.setObjectName("PerfLabel")
            row.addWidget(lab)
            row.addStretch(1)
            val = QLabel("—")
            val.setObjectName("PerfValue")
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(val)
            avg = QLabel("")
            avg.setObjectName("PerfAvg")
            avg.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            avg.setFixedWidth(58)
            row.addWidget(avg)
            self.metric_labels[key] = val
            self.metric_avg_labels[key] = avg
            pl.addLayout(row)

        self.metric_labels["alt"] = _hint("双引擎备路解码 0 次 · 音素推进 0 次", "SmallMuted")
        self.metric_labels["alt"].setWordWrap(True)
        pl.addWidget(self.metric_labels["alt"])
        foot2 = QHBoxLayout()
        foot2.setSpacing(6)
        self.perf_meta = _hint("实时刷新", "SmallMuted", wrap=False)
        foot2.addWidget(self.perf_meta)
        foot2.addStretch(1)
        self.metric_labels["response"] = _hint("响应均 —", "SmallMuted", wrap=False)
        foot2.addWidget(self.metric_labels["response"])
        self.metric_labels["resume"] = _hint("恢复均 —", "SmallMuted", wrap=False)
        foot2.addWidget(self.metric_labels["resume"])
        pl.addLayout(foot2)
        layout.addWidget(perf_card)

        # 实时听到
        heard_card = QFrame()
        heard_card.setObjectName("SideCard")
        hl = QVBoxLayout(heard_card)
        hl.setContentsMargins(14, 11, 14, 9)
        hl.setSpacing(6)
        hhead = QHBoxLayout()
        hhead.setSpacing(8)
        h_title = QLabel("实时听到")
        h_title.setObjectName("SideTitle")
        hhead.addWidget(h_title)
        hhead.addStretch(1)
        self.mic_meter = MicMeter()
        hhead.addWidget(self.mic_meter)
        hl.addLayout(hhead)
        heard_body = QFrame()
        heard_body.setObjectName("HeardBody")
        hb = QVBoxLayout(heard_body)
        hb.setContentsMargins(10, 8, 10, 8)
        hb.setSpacing(2)
        self.heard_text = QLabel("还没有听到你说话。")
        self.heard_text.setObjectName("HeardText")
        self.heard_text.setWordWrap(True)
        self.heard_text.setMinimumHeight(30)
        self.heard_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        hb.addWidget(self.heard_text)
        self.partial_text = QLabel("")
        self.partial_text.setObjectName("PartialText")
        self.partial_text.setWordWrap(True)
        hb.addWidget(self.partial_text)
        hl.addWidget(heard_body)
        self.mic_hint = _hint("麦克风待命", "SmallMuted")
        self.mic_hint.setWordWrap(True)
        hl.addWidget(self.mic_hint)
        layout.addWidget(heard_card)

        # 现场动态
        events_card = QFrame()
        events_card.setObjectName("SideCard")
        el = QVBoxLayout(events_card)
        el.setContentsMargins(14, 11, 14, 10)
        el.setSpacing(6)
        ehead = QHBoxLayout()
        ehead.setSpacing(6)
        e_title = QLabel("现场动态")
        e_title.setObjectName("SideTitle")
        ehead.addWidget(e_title)
        ehead.addStretch(1)
        self.events_count = _hint("", "SmallMuted", wrap=False)
        ehead.addWidget(self.events_count)
        el.addLayout(ehead)
        self.events_scroll = QScrollArea()
        self.events_scroll.setWidgetResizable(True)
        self.events_scroll.setFrameShape(QFrame.NoFrame)
        self.events_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.events_scroll.setMinimumHeight(130)
        self.events_scroll.setMaximumHeight(210)
        self.events_host = QWidget()
        self.events_layout = QVBoxLayout(self.events_host)
        self.events_layout.setContentsMargins(0, 2, 4, 0)
        self.events_layout.setSpacing(4)
        self.events_scroll.setWidget(self.events_host)
        el.addWidget(self.events_scroll)
        layout.addWidget(events_card)

        # 小爱同学（原生版保留的语音助手说明，收纳在右栏底部）
        assistant_card = QFrame()
        assistant_card.setObjectName("SideCard")
        al = QVBoxLayout(assistant_card)
        al.setContentsMargins(14, 10, 14, 10)
        al.setSpacing(5)
        ahead = QHBoxLayout()
        a_title = QLabel("小爱同学 · 语音助手")
        a_title.setObjectName("SideTitle")
        ahead.addWidget(a_title)
        ahead.addStretch(1)
        self.assistant_badge = QLabel("待命")
        self.assistant_badge.setObjectName("StatusPill")
        self.assistant_badge.setProperty("tone", "idle")
        ahead.addWidget(self.assistant_badge)
        al.addLayout(ahead)
        self.assistant_text = _hint(
            "唤醒词「小爱同学」。可说：重新开始、从第三段开始、从「研究背景」开始、提醒 / 提示一下、下一句、上一句、重来这句、暂停、继续。",
            "Muted",
        )
        self.assistant_text.setWordWrap(True)
        al.addWidget(self.assistant_text)
        self.assistant_last = _hint("最近指令：—", "SmallMuted")
        self.assistant_last.setWordWrap(True)
        al.addWidget(self.assistant_last)
        layout.addWidget(assistant_card)
        layout.addStretch(1)

        scroll.setWidget(content)
        return scroll

    # ------------------------------------------------------------------ 事件绑定
    def _bind_audio_and_ws(self) -> None:
        self.player.started.connect(self._on_player_started)
        self.player.finished.connect(self._on_player_finished)
        self.player.error.connect(self._on_player_error)
        self.mic.chunk.connect(self._on_mic_chunk)
        self.mic.level.connect(self._on_mic_level)
        self.mic.error.connect(self._on_mic_error)
        self.ws.connected.connect(self._on_ws_connected)
        self.ws.disconnected.connect(self._on_ws_disconnected)
        self.ws.message.connect(self._on_ws_message)
        self.media_keys.triggered.connect(self._on_media_key, Qt.QueuedConnection)
        self.media_keys.start()

    def _build_shortcuts(self) -> None:
        self._shortcuts: list[QShortcut] = []

        def sc(seq: str, handler, *, allow_in_popup: bool = False) -> QShortcut:
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.setContext(Qt.WindowShortcut)

            def _wrapped() -> None:
                if self._closing:
                    return
                if QApplication.activeModalWidget() is not None:
                    return
                focus = QApplication.focusWidget()
                if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit)):
                    return
                handler()

            shortcut.activated.connect(_wrapped)
            self._shortcuts.append(shortcut)
            return shortcut

        sc("Space", self._space_action)
        sc("S", lambda: self._send_control("skip", require_active=True))
        sc("R", lambda: self._send_control("restart", require_active=True))
        sc("Left", lambda: self._send_control("prev", require_active=True))
        sc("Right", lambda: self._send_control("next", require_active=True))
        sc("H", self.toggle_hold)
        sc("B", self.switch_scene)
        sc("D", self.switch_defense_scene)
        sc("[", lambda: self.adjust_threshold(-0.1))
        sc("]", lambda: self.adjust_threshold(0.1))
        sc("P", self.replay_whisper)
        sc("M", self.toggle_mute)
        sc("F", self.toggle_fullscreen)
        sc("Ctrl+,", self.open_settings)
        sc("?", self.open_shortcuts)
        sc("F1", self.open_shortcuts)
        for seq in ("Ctrl+Return", "Ctrl+Enter"):
            try:
                sc(seq, self.finish_session)
            except Exception:
                pass
        sc("Ctrl+N", self.open_new_script)
        sc("Ctrl+O", self._focus_script_combo)
        for seq, handler in (
            ("Ctrl+=", self.zoom_in),
            ("Ctrl++", self.zoom_in),
            ("Ctrl+Shift+=", self.zoom_in),
            ("Ctrl+-", self.zoom_out),
            ("Ctrl+0", self.reset_zoom),
        ):
            try:
                sc(seq, handler)
            except Exception:
                pass
        sc("Escape", self._on_escape)
        for btn in self.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.NoFocus)

    # ------------------------------------------------------------------ 提示与状态
    def show_toast(self, text: str, tone: str = "info") -> None:
        if not text or self._closing:
            return
        colors = {"ok": SAGE, "error": DANGER, "info": "#1f1b16", "warn": "#9c6a1d"}
        self.toast_label.setStyleSheet(
            f"background:{colors.get(tone, '#1f1b16')}; color:#fffaf2; border-radius:12px; "
            "padding:9px 16px; font-size:" + str(self._font_px(12)) + "px; font-weight:600;"
        )
        self.toast_label.setText(text)
        central = self.centralWidget()
        if central is not None:
            max_w = max(320, central.width() - 80)
            self.toast_label.setWordWrap(True)
            self.toast_label.setMaximumWidth(max_w)
            self.toast_label.adjustSize()
            w = min(self.toast_label.width(), max_w)
            h = self.toast_label.height()
            self.toast_label.setGeometry((central.width() - w) // 2, central.height() - h - 18, w, h)
        self.toast_label.raise_()
        self.toast_label.show()
        self._toast_timer.start(2800)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        """按住 Ctrl 滚动鼠标滚轮时缩放整个原生客户端界面。"""
        try:
            if (
                event.type() == QEvent.Wheel
                and (event.modifiers() & Qt.ControlModifier)
                and hasattr(obj, "window")
                and obj.window() is self
            ):
                delta = event.angleDelta().y()
                if delta > 0:
                    self.zoom_in()
                elif delta < 0:
                    self.zoom_out()
                return True
        except Exception:
            pass
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.toast_label.isVisible() and self.centralWidget() is not None:
            central = self.centralWidget()
            w = self.toast_label.width()
            h = self.toast_label.height()
            self.toast_label.move((central.width() - w) // 2, central.height() - h - 18)

    def _set_pill(self, label: QLabel, text: str, tone: str) -> None:
        label.setText(text)
        if label.property("tone") != tone:
            set_style_property(label, "tone", tone)

    # ------------------------------------------------------------------ 后端数据加载
    def _bootstrap(self) -> None:
        if self._closing:
            return
        self._set_conn_state("connecting", "正在加载…")
        self.primary_btn.setEnabled(False)

        def _work() -> dict[str, Any]:
            health = self.api.health()
            samples = self.api.samples()
            scripts = self.api.list_scripts()
            return {"health": health, "samples": samples, "scripts": scripts}

        def _ok(data: dict[str, Any]) -> None:
            self._bootstrap_tries = 0
            self.health = dict(data.get("health") or self.health)
            self.samples = list(data.get("samples") or [])
            self.scripts = list(data.get("scripts") or [])
            self._refresh_health_derived()
            # 启动进入提词台默认无稿子，由用户在提词台顶部下拉框按场景分别选择「我的稿子」或「系统示例稿」
            self._clear_loaded_script(save_to_scene=False, disconnect_ws=False)

        def _fail(message: str) -> None:
            self._bootstrap_tries += 1
            self._set_conn_state("closed", "本地服务异常")
            self.show_toast(f"加载本地数据失败：{message}", "error")
            if self._bootstrap_tries < 6 and not self._closing:
                QTimer.singleShot(1800, self._bootstrap)

        self._run(_work, _ok, _fail)

    def _all_script_metas(self) -> list[dict[str, Any]]:
        metas: list[dict[str, Any]] = []
        for s in self.samples:
            metas.append({
                "id": s.get("id"),
                "title": s.get("title") or "未命名示例",
                "source": "sample",
                "scene": s.get("scene") or "",
                "language": s.get("language") or "zh",
                "cue_count": s.get("cue_count"),
                "estimated_seconds": s.get("estimated_seconds"),
            })
        for s in self.scripts:
            metas.append({
                "id": s.get("id"),
                "title": s.get("title") or "未命名稿件",
                "source": s.get("source") or "custom",
                "scene": s.get("scene") or "自定义",
                "language": s.get("language") or "zh",
                "cue_count": s.get("cue_count"),
                "estimated_seconds": s.get("estimated_seconds"),
            })
        return metas

    def _script_meta(self, script_id: str) -> dict[str, Any]:
        for meta in self._all_script_metas():
            if meta.get("id") == script_id:
                return meta
        return {}

    def _sync_header_scripts(self) -> None:
        current_id = str((self.script or {}).get("id") or "")
        self.script_combo.blockSignals(True)
        self.script_combo.clear()
        self.script_combo.addItem("— 请选择稿件（未选稿） —", "")
        customs = [m for m in self._all_script_metas() if m.get("source") != "sample"]
        samples = [m for m in self._all_script_metas() if m.get("source") == "sample"]
        if customs:
            self.script_combo.insertSeparator(self.script_combo.count())
            for meta in customs:
                self.script_combo.addItem(f"我的 · {meta['title']}", meta["id"])
        if samples:
            self.script_combo.insertSeparator(self.script_combo.count())
            for meta in samples:
                self.script_combo.addItem(f"示例 · {meta['title']}", meta["id"])
        idx = self.script_combo.findData(current_id) if current_id else 0
        self.script_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.script_combo.blockSignals(False)
        self._update_script_buttons()

    def _update_script_buttons(self) -> None:
        script = self.script or {}
        active = self._session_active()
        has_script = bool(script.get("id"))
        is_custom = has_script and script.get("source") != "sample"
        self.edit_btn.setEnabled(has_script and not active)
        self.delete_btn.setEnabled(is_custom and not active)
        self.new_btn.setEnabled(not active and not self._requesting_mic)
        self.script_combo.setEnabled(not active)
        if hasattr(self, "pick_script_btn"):
            self.pick_script_btn.setVisible(not has_script)

    def _on_script_combo_changed(self, index: int) -> None:
        if index < 0:
            return
        script_id = str(self.script_combo.itemData(index) or "")
        cur_id = str((self.script or {}).get("id") or "")
        if script_id == cur_id:
            return
        if self._session_active():
            answer = QMessageBox.question(
                self, "切换稿本", "当前还有正在进行的提词会话，切换稿本会结束本次会话。是否继续？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self._sync_header_scripts()
                return
            self._abort_current_session()
        if not script_id:
            self._clear_loaded_script(save_to_scene=True)
            return
        self._select_script(script_id)

    def _clear_loaded_script(self, save_to_scene: bool = False, disconnect_ws: bool = True) -> None:
        """把当前场景切回「未选稿」状态（不预载稿本，三个场景稿本相互独立）。"""
        if self._countdown_left > 0:
            self._cancel_countdown(silent=True)
        self.mic.stop()
        self._set_mic_level(0.0)
        self.player.stop()
        self._whisper_generation += 1
        self._assistant_generation += 1
        if disconnect_ws:
            try:
                self.ws.stop()
            except Exception:
                pass
        self.connected = False
        self._ws_script_id = ""
        self.script = None
        self.cues = []
        if save_to_scene:
            mode = self.config.get("scene_mode") or "speech"
            self._scene_scripts[mode] = None
        self.session = self._empty_session({})
        self.tick = {
            "status": "idle", "stall_seconds": 0.0, "vad": False, "elapsed_seconds": 0.0,
            "hold_seconds": 0.0, "whisper_pending": False, "ready_for_prompt": False, "perf": {},
        }
        self.resume_info = None
        self._last_assistant = None
        self._last_cue_index = -1
        self._current_cue_scrolled = -1
        self._events_sig = ()
        mode_name = {"speech": "演讲", "recite": "背诵", "defense": "答辩"}.get(self.config.get("scene_mode") or "speech", "演讲")
        self.script_title_label.setText(f"未选择稿件（{mode_name}模式）")
        self.top_script_title.setText("未选择稿件")
        self.top_script_title.setToolTip("请在上方下拉框选择「我的稿本」或「系统示例稿」")
        self.top_meta_label.setText("各场景稿件独立")
        self.cue_summary.setText("尚未选择稿件")
        self._set_conn_state("connected", "待选稿件")
        self._build_cue_items()
        self._sync_header_scripts()
        self._apply_scene_visuals()
        self._render_stage()
        self._render_whisper()
        self._render_events()
        self._render_assistant()
        self._render_metrics()
        self._render_heard()
        self._update_progress()
        self._update_controls()
        self._set_status_from_state()

    def _select_script(self, script_id: str, force: bool = False) -> None:
        if not script_id:
            return
        if self._countdown_left > 0:
            self._cancel_countdown(silent=True)
        if self._session_active():
            if not force:
                self._sync_header_scripts()
                return
            self._abort_current_session()
        self.primary_btn.setEnabled(False)
        self.script_title_label.setText("正在加载稿本…")
        self.top_script_title.setText("正在加载稿本…")
        self.top_meta_label.setText("加载中…")
        self.cue_summary.setText("加载中…")
        self._set_pill(self.status_pill, "正在加载稿本…", "warm")
        self._set_conn_state("connecting", "连接中…")

        def _ok(script: dict[str, Any]) -> None:
            self._apply_loaded_script(script)

        def _fail(message: str) -> None:
            self.show_toast(f"加载稿本失败：{message}", "error")
            self._set_pill(self.status_pill, "稿本加载失败", "warn")
            self._sync_header_scripts()

        self._run(lambda: self.api.get_script(script_id), _ok, _fail)

    def _apply_loaded_script(self, script: dict[str, Any], save_to_scene: bool = True) -> None:
        self.script = dict(script or {})
        self.cues = list(self.script.get("cues") or [])
        script_id = str(self.script.get("id") or "")
        if save_to_scene:
            mode = self.config.get("scene_mode") or "speech"
            self._scene_scripts[mode] = dict(self.script)
        self.ui_prefs["last_script_id"] = script_id
        self._save_settings()
        self.health["script_language"] = self.script.get("language") or "zh"

        self.session = self._empty_session(self.script)
        self.tick = {
            "status": "idle", "stall_seconds": 0.0, "vad": False, "elapsed_seconds": 0.0,
            "hold_seconds": 0.0, "whisper_pending": False, "ready_for_prompt": False, "perf": {},
        }
        self.resume_info = None
        self._last_assistant = None
        self._last_cue_index = -1
        self._current_cue_scrolled = -1
        self._events_sig = ()
        self._ws_script_id = script_id
        self._auto_summary_shown = False
        self._scene_switch_guard_until = 0.0
        self._whisper_generation += 1
        self._assistant_generation += 1
        self.player.stop()

        title = str(self.script.get("title") or "未命名稿件")
        self.script_title_label.setText(title)
        self.top_script_title.setText(title)
        self.top_script_title.setToolTip(title)
        meta = f"{len(self.cues)} 句 · {_fmt_estimate(self.script.get('estimated_seconds'))}"
        self.top_meta_label.setText(meta)
        self.cue_summary.setText(f"{len(self.cues)} 句 · 按段落")
        self._build_cue_items()
        self._sync_header_scripts()
        self._apply_scene_visuals()
        self._render_stage()
        self._render_whisper()
        self._render_events()
        self._render_assistant()
        self._render_metrics()
        self._render_heard()
        self._update_progress()
        self._update_controls()
        self._refresh_health_derived()

        self._set_conn_state("connecting", "连接中…")
        self.ws.switch_script(script_id)
        QTimer.singleShot(0, self._render_stage)

    def _build_cue_items(self) -> None:
        while self.cue_layout.count():
            item = self.cue_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.cue_items = []
        language = str((self.script or {}).get("language") or "zh")
        if not self.cues:
            empty_msg = (
                "当前场景尚未选择稿件。\n请在顶部下拉框选择「我的稿子」或「系统示例稿」（Ctrl+O），三个场景的稿件相互独立。"
                if self.script is None
                else "这份稿本没有识别到可朗读的正文，请编辑稿本检查内容。"
            )
            self.cue_empty_label = _hint(empty_msg, "Muted")
            self.cue_empty_label.setAlignment(Qt.AlignCenter)
            self.cue_empty_label.setWordWrap(True)
            self.cue_layout.addWidget(self.cue_empty_label)
        else:
            last_para = -1
            for cue in self.cues:
                try:
                    para = int(cue.get("paragraph") or 0)
                except (TypeError, ValueError):
                    para = 0
                if para != last_para:
                    last_para = para
                    para_label = QLabel(f"第 {para + 1} 段")
                    para_label.setObjectName("CuePara")
                    self.cue_layout.addWidget(para_label)
                item = CueItem(cue, language)
                item.clicked.connect(self._seek_cue)
                self.cue_items.append(item)
                self.cue_layout.addWidget(item)
        self.cue_layout.addStretch(1)

    def _refresh_script_list_after_change(self, select_id: str) -> None:
        def _work() -> dict[str, Any]:
            return {"samples": self.api.samples(), "scripts": self.api.list_scripts(), "health": self.api.health()}

        def _ok(data: dict[str, Any]) -> None:
            self.samples = list(data.get("samples") or [])
            self.scripts = list(data.get("scripts") or [])
            self.health = dict(data.get("health") or self.health)
            self._sync_header_scripts()
            self._refresh_health_derived()
            if select_id:
                target = self.script_combo.findData(select_id)
                if target >= 0:
                    self.script_combo.blockSignals(True)
                    self.script_combo.setCurrentIndex(target)
                    self.script_combo.blockSignals(False)
                self._select_script(select_id, force=True)

        def _fail(message: str) -> None:
            self.show_toast(f"刷新稿本列表失败：{message}", "error")

        self._run(_work, _ok, _fail)

    # ------------------------------------------------------------------ 稿本编辑/删除
    def open_new_script(self) -> None:
        if self._guard_no_modal() or self._session_active():
            if self._session_active():
                self.show_toast("正在提词时不能新建稿本，请先结束本次会话。", "info")
            return
        dialog = ScriptEditorDialog(self.api, parent=self)
        if dialog.exec_() == QDialog.Accepted and dialog.result_script:
            new_id = str(dialog.result_script.get("id") or "")
            self.show_toast("稿本已保存", "ok")
            self._refresh_script_list_after_change(new_id)

    def open_edit_script(self) -> None:
        if self._guard_no_modal() or self._session_active():
            if self._session_active():
                self.show_toast("正在提词时不能编辑稿本，请先结束本次会话。", "info")
            return
        if not self.script:
            return
        dialog = ScriptEditorDialog(self.api, self.script, parent=self)
        if dialog.exec_() == QDialog.Accepted and dialog.result_script:
            new_id = str(dialog.result_script.get("id") or "")
            self.show_toast("稿本已更新", "ok")
            self._refresh_script_list_after_change(new_id)

    def delete_current_script(self) -> None:
        if self._guard_no_modal() or self._session_active() or not self.script:
            return
        script_id = str(self.script.get("id") or "")
        if not script_id or self.script.get("source") == "sample":
            self.show_toast("内置示例稿本不能删除，可编辑后另存为自定义稿本。", "info")
            return
        title = str(self.script.get("title") or "未命名稿件")
        answer = QMessageBox.question(
            self, "删除稿本", f"确定删除稿本《{title}》吗？删除后无法恢复。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.delete_btn.setEnabled(False)

        def _ok(_result: Any) -> None:
            self.show_toast("稿本已删除", "ok")
            self.script = None
            self._refresh_script_list_after_change("")

        def _fail(message: str) -> None:
            self.delete_btn.setEnabled(True)
            self.show_toast(f"删除失败：{message}", "error")

        self._run(lambda: self.api.delete_script(script_id), _ok, _fail)

    # ------------------------------------------------------------------ WebSocket
    def _set_conn_state(self, state: str, text: str) -> None:
        tone = "ok" if state == "connected" else ("warn" if state == "connecting" else "warn")
        self._set_pill(self.conn_label, text, tone)

    def _on_ws_connected(self, script_id: str) -> None:
        if self.script is None or script_id != str(self.script.get("id")):
            return
        self.connected = True
        self._ws_script_id = script_id
        self._set_conn_state("connected", "本地服务已连接")
        self.ws.send_json({"type": "config", "config": self._pick_server_config()})
        self._update_controls()
        if self._pending_start:
            self._pending_start = False
            QTimer.singleShot(80, self.start_session)
        else:
            QTimer.singleShot(120, self._sync_recite_standby)

    def _on_ws_disconnected(self, reason: str) -> None:
        self.connected = False
        self._set_conn_state("closed", "重连中…")
        self.mic.stop()
        self._set_mic_level(0.0)
        self.player.stop()
        self._set_pill(self.status_pill, "与本地服务的连接断开，正在重连…", "warn")
        self.mic_hint.setText("连接断开，麦克风已暂停")
        if self._defense_attached and self._defense_dialog is None:
            self._defense_attached = False
            self._defense_sid = ""
            self._defense_phase = "presentation"
            self._defense_started_at = 0.0
            self._defense_presenter = None
            self.session.update({"started": False, "finished": False, "paused": False,
                                 "voice_standby": False, "holding": False})
        if not self._closing:
            self.show_toast("与本地服务的连接断开，正在重连…", "warn")
        self._update_controls()

    def _on_ws_message(self, msg: dict[str, Any]) -> None:
        if not isinstance(msg, dict):
            return
        mtype = msg.get("type")
        if mtype in ("end_phrase_kws", "end_phrase_detected"):
            self.player.stop()
            phrase = str(msg.get("phrase") or "结束语")
            src_label = "KWS 声学快通道" if msg.get("source") == "kws" else "语音识别流"
            if not self._defense_attached:
                self.show_toast(f"{src_label}识别到「{phrase}」· 已停止耳语播报", "ok")
            if self._defense_dialog is not None:
                try:
                    self._defense_dialog.handle_session_message(msg)
                except Exception:
                    pass
            return
        if mtype == "defense_state":
            if not self._defense_attached and self._defense_dialog is None:
                return
            if msg.get("session_id"):
                self._defense_sid = str(msg.get("session_id") or "")
            phase = str(msg.get("phase") or "")
            if phase:
                self._defense_phase = phase
            vp = msg.get("presenter_voiceprint")
            if isinstance(vp, dict) and vp.get("locked"):
                self._defense_presenter = dict(vp)
            if msg.get("auto") and msg.get("message"):
                self.show_toast(str(msg.get("message")), "ok")
            if self._defense_dialog is not None:
                self._defense_dialog.handle_state(msg)
                return
            if msg.get("ended"):
                self._defense_phase = "ended"
                self.mic.stop()
                self._set_mic_level(0.0)
                self._open_defense_dialog(attached=True, initial_state=msg)
                return
            if phase in ("qa", "feedback"):
                if self._defense_dialog is None:
                    self._open_defense_dialog(attached=True, initial_state=msg)
            return
        if self._defense_dialog is not None and mtype in ("session_state", "align", "whisper", "whisper_cancel", "resume", "jump"):
            try:
                self._defense_dialog.handle_session_message(msg)
            except Exception:
                pass
        if mtype == "session_state":
            if msg.get("script_id") and self.script and str(msg.get("script_id")) != str(self.script.get("id")):
                return
            if msg.get("session_id"):
                self._session_id = str(msg.get("session_id"))
            if msg.get("round_started_at") is not None:
                self._round_started_at = float(msg.get("round_started_at"))
            self._apply_state(msg)
        elif mtype == "recite_score":
            self._handle_recite_score_ws(msg)
        elif mtype == "tick":
            self._apply_tick(msg)
        elif mtype == "asr":
            if "heard" in msg:
                self.session["heard"] = msg.get("heard") or ""
            if "partial" in msg:
                self.session["partial"] = msg.get("partial") or ""
            self._render_heard()
        elif mtype == "align":
            self._apply_align(msg)
        elif mtype == "whisper":
            self._apply_whisper(msg)
        elif mtype == "brain_progress":
            if isinstance(msg.get("brain_status"), dict):
                self.session["brain_status"] = dict(msg["brain_status"])
                self._refresh_health_derived()
        elif mtype == "whisper_cancel":
            self.session["whisper_pending"] = False
            try:
                self.player.stop()
            except Exception:
                pass
            self._render_whisper()
            self._update_controls()
        elif mtype == "resume":
            self._apply_resume(msg)
        elif mtype == "jump":
            self._apply_jump(msg)
        elif mtype == "speaker":
            share = dict(self.session.get("speaker") or {})
            share.update({k: msg.get(k) for k in ("enrolled", "similarity", "accepted", "status") if k in msg})
            if msg.get("accepted") is False:
                share["status"] = "rejected"
            elif msg.get("accepted") is True:
                share["status"] = "verified"
            self.session["speaker"] = share
            if msg.get("event"):
                self._prepend_event(msg["event"])
            if msg.get("stats"):
                self.session["stats"] = msg["stats"]
            self._render_speaker_chip()
            self._render_metrics()
            self._update_controls()
        elif mtype == "command":
            self._apply_command(msg)
        elif mtype == "assistant":
            self._apply_assistant(msg)
        elif mtype == "error":
            self.show_toast(str(msg.get("message") or "会话出现错误"), "error")

    def _apply_state(self, s: dict[str, Any]) -> None:
        prev_finished = bool(self.session.get("finished"))
        if time.monotonic() < getattr(self, "_scene_switch_guard_until", 0.0) and s.get("finished"):
            # 刚切换场景复位后收到滞后的旧 finished 状态包时，保持新场景初始待命状态
            s = dict(s)
            s["started"] = False
            s["finished"] = False
            s["paused"] = False
            s["voice_standby"] = False
            s["holding"] = False
            s["heard"] = ""
            s["partial"] = ""
            s["last_whisper"] = None
            s["whisper_pending"] = False
            s["align"] = {
                "pos": 0, "cue_index": 0, "cue_offset": 0,
                "cue_progress": 0.0, "overall_progress": 0.0,
                "total_chars": int((self.script or {}).get("total_chars") or 0),
            }
        prev_started = bool(self.session.get("started"))
        self.session["self_test"] = s.get("self_test")
        self.session["started"] = bool(s.get("started"))
        self.session["paused"] = bool(s.get("paused"))
        self.session["voice_standby"] = bool(s.get("voice_standby"))
        self.session["holding"] = bool(s.get("holding"))
        self.session["finished"] = bool(s.get("finished"))
        if isinstance(s.get("align"), dict):
            self.session["align"] = dict(s["align"])
        if "heard" in s:
            self.session["heard"] = s.get("heard") or ""
        if "partial" in s:
            self.session["partial"] = s.get("partial") or ""
        self.session["last_whisper"] = s.get("last_whisper")
        self.session["whisper_pending"] = bool(s.get("whisper_pending"))
        if isinstance(s.get("brain_status"), dict):
            self.session["brain_status"] = dict(s["brain_status"])
        if isinstance(s.get("events"), list):
            self.session["events"] = list(s.get("events") or [])
        if isinstance(s.get("stats"), dict):
            self.session["stats"] = dict(s["stats"])
        if isinstance(s.get("speaker"), dict):
            self.session["speaker"] = dict(s["speaker"])
        if isinstance(s.get("models"), dict):
            for key, value in s["models"].items():
                if key in ("asr", "tts", "llm"):
                    self.health.setdefault("models", {})[key] = value
        if "stall_seconds" in s:
            self.session["stall_seconds"] = s.get("stall_seconds")
        self.session["scene_mode"] = s.get("scene_mode") or self.session.get("scene_mode") or self.config.get("scene_mode")
        self.session["language"] = s.get("language") or self.session.get("language") or "zh"
        if s.get("finished") and s.get("started"):
            # 答辩汇报结束会切到提问/点评，但录音必须继续；只有普通提词结束才关麦
            if not self._defense_recording_active():
                self.mic.stop()
                self._set_mic_level(0.0)
            self.player.stop()
            if not self.resume_info:
                self.session["last_whisper"] = None
        self._render_stage()
        self._render_whisper()
        self._render_heard()
        self._render_events()
        self._render_metrics()
        self._render_speaker_chip()
        self._refresh_health_derived()
        self._update_progress()
        self._update_controls()
        self._set_status_from_state()
        if s.get("finished") and s.get("started"):
            self._maybe_show_summary()
        elif s.get("started") and not prev_started:
            self._auto_summary_shown = False
        self._scene_switch_guard_until = 0.0

    def _apply_tick(self, msg: dict[str, Any]) -> None:
        self.tick = {
            "status": msg.get("status") or "tracking",
            "stall_seconds": float(msg.get("stall_seconds") or 0.0),
            "vad": bool(msg.get("vad")),
            "elapsed_seconds": float(msg.get("elapsed_seconds") or 0.0),
            "hold_seconds": float(msg.get("hold_seconds") or 0.0),
            "whisper_pending": bool(msg.get("whisper_pending")),
            "ready_for_prompt": bool(msg.get("ready_for_prompt")),
            "threshold": msg.get("threshold"),
            "perf": dict(msg.get("perf") or {}),
        }
        if msg.get("status") == "thinking" or msg.get("whisper_pending"):
            self.session["whisper_pending"] = True
        else:
            self.session["whisper_pending"] = False
        self._render_metrics()
        self._render_whisper()
        self._update_progress()
        self._set_status_from_state()

    def _apply_align(self, msg: dict[str, Any]) -> None:
        align = dict(self.session.get("align") or {})
        for key in ("pos", "cue_index", "cue_offset", "cue_progress", "overall_progress", "total_chars"):
            if key in msg:
                align[key] = msg[key]
        align.setdefault("total_chars", (self.script or {}).get("total_chars") or 0)
        self.session["align"] = align
        if "self_test" in msg:
            self.session["self_test"] = msg.get("self_test")
        auto_jump = msg.get("jump") in ("skip", "restart")
        keep_fixed = (
            auto_jump
            and self.config.get("scene_mode") != "recite"
            and self.config.get("hint_mode") == "fixed"
            and self.player.playing
        )
        if auto_jump and not keep_fixed:
            self.player.stop()
            self._whisper_generation += 1
            self.resume_info = None
            self.session["last_whisper"] = None
        if msg.get("finished"):
            self.session["finished"] = True
            if not self._defense_recording_active():
                self.mic.stop()
                self._set_mic_level(0.0)
            if not keep_fixed:
                self.player.stop()
        if msg.get("stats"):
            self.session["stats"] = msg["stats"]
        if msg.get("event"):
            self._prepend_event(msg["event"])
        self._render_stage()
        self._render_whisper()
        self._render_metrics()
        self._update_progress()
        self._update_controls()
        self._set_status_from_state()
        if msg.get("finished"):
            self._maybe_show_summary()

    def _apply_whisper(self, msg: dict[str, Any]) -> None:
        w = {
            "id": msg.get("id"),
            "trigger_cue_index": msg.get("trigger_cue_index"),
            "cue_index": msg.get("cue_index"),
            "cue_text": msg.get("cue_text"),
            "text": msg.get("text") or "",
            "hint_mode": msg.get("hint_mode") or "resume_stop",
            "scene_mode": msg.get("scene_mode") or "speech",
            "hint_chars": msg.get("hint_chars"),
            "hint_units": msg.get("hint_units"),
            "recite_stage": msg.get("recite_stage"),
            "recite_label": msg.get("recite_label"),
            "recite_attempt": msg.get("recite_attempt"),
            "recite_max_attempts": msg.get("recite_max_attempts"),
            "provider": msg.get("provider"),
            "model": msg.get("model"),
            "fallback": msg.get("fallback"),
            "fallback_reason": msg.get("fallback_reason"),
            "grounded": msg.get("grounded"),
            "audio_url": msg.get("audio_url"),
            "audio_key": msg.get("audio_key"),
            "voice": msg.get("voice"),
            "speed": msg.get("speed"),
            "stall_seconds": msg.get("stall_seconds"),
            "threshold": msg.get("threshold"),
            "decision_ms": msg.get("decision_ms"),
            "is_repeat": bool(msg.get("is_repeat")),
            "brain_kind": msg.get("brain_kind"),
            "brain_label": msg.get("brain_label"),
            "brain_note": msg.get("brain_note"),
            "brain_llm": bool(msg.get("brain_llm")),
            "compute_ms": msg.get("compute_ms"),
            "llm_ms": msg.get("llm_ms"),
            "created_at": msg.get("created_at"),
            "emitted_at": msg.get("emitted_at"),
        }
        self.resume_info = None
        self.session["last_whisper"] = w
        self.session["whisper_pending"] = False
        if msg.get("event"):
            self._prepend_event(msg["event"])
        if msg.get("stats"):
            self.session["stats"] = msg["stats"]
        self._whisper_generation += 1
        self._render_whisper()
        self._render_events()
        self._render_metrics()
        self._update_controls()
        self._set_status_from_state()
        if self.ui_prefs.get("auto_whisper", True):
            self._play_whisper(w, manual=False)
        else:
            self.show_toast("耳语文字已送达（已关闭自动播放）", "info")

    def _apply_resume(self, msg: dict[str, Any]) -> None:
        fixed = self.config.get("scene_mode") != "recite" and self.config.get("hint_mode") == "fixed"
        still_playing = bool(
            fixed and self.player.playing and (
                not msg.get("whisper_id") or self.player.current_id == str(msg.get("whisper_id"))
            )
        )
        if msg.get("event"):
            self._prepend_event(msg["event"])
        if msg.get("stats"):
            self.session["stats"] = msg["stats"]
        self.session["whisper_pending"] = False
        if still_playing:
            self._render_events()
            self._render_metrics()
            self._update_controls()
            return
        self._whisper_generation += 1
        self.player.stop()
        self.session["last_whisper"] = None
        self.resume_info = {
            "resumed_after_ms": msg.get("resumed_after_ms"),
            "total_stall_ms": msg.get("total_stall_ms"),
            "cue_index": msg.get("cue_index"),
            "whisper_id": msg.get("whisper_id"),
            "at": msg.get("at"),
        }
        self._render_whisper()
        self._render_events()
        self._render_metrics()
        self._update_controls()

    def _apply_jump(self, msg: dict[str, Any]) -> None:
        self.player.stop()
        self._whisper_generation += 1
        self.resume_info = None
        self.session["last_whisper"] = None
        self.session["whisper_pending"] = False
        align = dict(self.session.get("align") or {})
        align["pos"] = msg.get("pos", align.get("pos", 0))
        align["cue_index"] = msg.get("cue_index", align.get("cue_index", 0))
        cues = self.cues
        ci = max(0, min(len(cues) - 1, int(align.get("cue_index") or 0))) if cues else 0
        if cues:
            c = cues[ci]
            span = max(1, int(c.get("char_end") or 1) - int(c.get("char_start") or 0))
            align["cue_offset"] = max(0, min(span, int(align.get("pos") or 0) - int(c.get("char_start") or 0)))
            align["cue_progress"] = max(0.0, min(1.0, float(align["cue_offset"]) / span))
            total = int((self.script or {}).get("total_chars") or 0)
            if total > 0:
                align["overall_progress"] = max(0.0, min(1.0, float(align.get("pos") or 0) / total))
        self.session["align"] = align
        if msg.get("event"):
            self._prepend_event(msg["event"])
        if msg.get("stats"):
            self.session["stats"] = msg["stats"]
        self._render_stage(scroll=True)
        self._render_whisper()
        self._render_events()
        self._render_metrics()
        self._update_progress()
        self._update_controls()

    def _apply_command(self, msg: dict[str, Any]) -> None:
        action = str(msg.get("action") or msg.get("command") or "")
        wake = bool(msg.get("wake"))
        if msg.get("event"):
            self._prepend_event(msg["event"])
        if msg.get("stats"):
            self.session["stats"] = msg["stats"]
        wake_prefix = "小爱同学：" if wake else ""
        label = CMD_LABELS.get(action, action)
        self.assistant_last.setText(f"最近指令：{wake_prefix}{str(msg.get('text') or label)} → {label}")
        self._set_pill(self.assistant_badge, "已响应", "ok")
        if wake and action != "hint":
            self.player.stop()
            self._whisper_generation += 1
            self.resume_info = None
            self.session["last_whisper"] = None
            self.session["whisper_pending"] = False
        if action in ("pause", "stop"):
            standby = bool(msg.get("standby", wake or self.config.get("scene_mode") == "recite"))
            self.session["paused"] = True
            self.session["voice_standby"] = standby
            self.session["holding"] = False
            self.session["whisper_pending"] = False
            self.player.stop()
            self._whisper_generation += 1
            if not standby:
                self.mic.stop()
                self._set_mic_level(0.0)
            self.show_toast(
                ("小爱同学：已暂停背诵，仍保持语音接收：说「小爱同学，开始背诵」或「继续」恢复" if self.config.get("scene_mode") == "recite" else "小爱同学：已暂停，说「小爱同学，继续」或「小爱同学，从第三段开始」恢复") if standby
                else ("小爱同学：已暂停监听" if wake else "已识别语音指令「停」，耳语已暂停"),
                "ok",
            )
            self._render_heard()
            self._render_whisper()
            self._update_controls()
            self._set_status_from_state()
        elif action == "resume":
            self.session["paused"] = False
            self.session["voice_standby"] = False
            if not self.ui_prefs.get("demo_mode") and self._session_active() and not self.mic.running:
                self._start_mic_capture()
            self.show_toast("小爱同学：已开始背诵" if "开始" in str(msg.get("text") or "") else "小爱同学：已恢复监听", "ok")
            self._render_heard()
            self._render_whisper()
            self._update_controls()
            self._set_status_from_state()
        elif action in ("skip", "next", "prev", "restart", "restart_cue", "restart_all", "seek", "hint"):
            self.session["paused"] = False
            self.session["voice_standby"] = False
            if action in ("skip", "next", "prev", "restart", "restart_cue", "restart_all", "seek"):
                self.player.stop()
                self._whisper_generation += 1
                self.resume_info = None
                self.session["last_whisper"] = None
            if not self.ui_prefs.get("demo_mode") and self.session.get("started") and not self.session.get("finished"):
                if not self.mic.running and action != "hint":
                    self._start_mic_capture()
            messages = {
                "skip": "小爱同学：已切到下一句" if wake else "已识别语音指令「跳过」",
                "next": "小爱同学：已切到下一句" if wake else "已识别语音指令「跳过」",
                "prev": "小爱同学：已回到上一句",
                "restart": "小爱同学：已回到当前句开头" if wake else "已识别语音指令「重来」",
                "restart_cue": "小爱同学：已回到当前句开头" if wake else "已识别语音指令「重来」",
                "restart_all": "小爱同学：已从开头重新开始",
                "seek": f"小爱同学：已定位到第 {int(msg.get('cue_index') or 0) + 1} 句",
                "hint": "小爱同学：正在准备提示…",
            }
            self.show_toast(messages.get(action, "指令已执行"), "ok")
            self._render_stage(scroll=True)
            self._render_whisper()
            self._render_events()
            self._render_metrics()
            self._update_progress()
            self._update_controls()
            self._set_status_from_state()
        elif action == "wake":
            self.show_toast("小爱同学：我在，请说从哪里开始", "ok")
            self._render_events()
            self._render_metrics()
            self._render_assistant()
        elif action == "seek_failed":
            self.show_toast("小爱同学：没有找到这一句，请换个说法", "info")
        self._render_events()
        self._render_metrics()
        self._render_assistant()

    def _apply_assistant(self, msg: dict[str, Any]) -> None:
        text = str(msg.get("text") or "")
        self._last_assistant = dict(msg)
        self.assistant_last.setText(f"小爱同学：{text}" if text else "小爱同学已响应")
        if text:
            self.assistant_text.setText(f"最近回应：「{text}」")
        self._assistant_generation += 1
        gen = self._assistant_generation
        audio_url = msg.get("audio_url") or msg.get("audio_key")
        if text and audio_url and self.ui_prefs.get("auto_whisper", True):
            at = msg.get("at") or int(time.time() * 1000)
            item_id = f"assistant-{at}"
            recv_at = time.perf_counter()

            def _ok(data: bytes) -> None:
                if gen != self._assistant_generation or self._closing:
                    return
                if not self.ui_prefs.get("auto_whisper", True):
                    return
                self.player.play_wav_bytes(data, item_id)

            def _fail(_message: str) -> None:
                # 助手口头回应缺失不阻塞主流程，界面已有文字
                pass

            self._run(lambda: self.api.fetch_audio(str(audio_url)), _ok, _fail)
        self._render_assistant()

    def _prepend_event(self, ev: Any) -> None:
        if not isinstance(ev, dict):
            return
        events = list(self.session.get("events") or [])
        ev_id = ev.get("id")
        if ev_id and any(isinstance(x, dict) and x.get("id") == ev_id for x in events):
            return
        events.insert(0, ev)
        self.session["events"] = events[:40]

    # ------------------------------------------------------------------ 会话控制
    def _session_active(self) -> bool:
        return bool(self.session.get("started") and not self.session.get("finished"))

    def _defense_recording_active(self) -> bool:
        """答辩录音是否正在进行（含汇报结束后的提问/点评阶段）。"""
        return bool(
            self._defense_attached
            or (self._defense_dialog is not None and self._defense_dialog.is_recording)
        )

    def _space_action(self) -> None:
        self.primary_action()

    def _on_media_key(self, action: str) -> None:
        """耳机播放 / 暂停媒体键：仅会话进行中响应，会话结束后交还系统。"""
        if self._closing or not self.connected or not self._session_active():
            return
        if self._defense_recording_active():
            if action in ("toggle", "pause"):
                self.show_toast("答辩录音进行中，耳机键不会中断录音", "info")
            return
        now = time.monotonic()
        if now - self._last_media_key_at < 0.28:
            return
        self._last_media_key_at = now
        paused = bool(self.session.get("paused"))
        if action == "pause":
            if not paused:
                self.pause_session()
                self.show_toast("耳机暂停键：已暂停", "info")
        elif action == "play":
            if paused:
                self.resume_session()
                self.show_toast("耳机播放键：已继续", "info")
        elif action == "toggle":
            if paused:
                self.resume_session()
                self.show_toast("耳机媒体键：已继续", "info")
            else:
                self.pause_session()
                self.show_toast("耳机媒体键：已暂停", "info")

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        mapping = {
            getattr(Qt, "Key_MediaTogglePlayPause", -1): "toggle",
            getattr(Qt, "Key_MediaPlay", -1): "play",
            getattr(Qt, "Key_MediaPause", -1): "pause",
        }
        action = mapping.get(key)
        if action and self._session_active():
            self._on_media_key(action)
            event.accept()
            return
        super().keyPressEvent(event)

    def nativeEvent(self, eventType, message):  # noqa: N802
        """兜底接收 Windows 通过 WM_APPCOMMAND 投递到当前窗口的媒体键。"""
        if sys.platform == "win32" and eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                from ctypes import wintypes

                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_APPCOMMAND:
                    command = (int(msg.lParam) >> 16) & 0x0FFF
                    action = action_for_appcommand(command)
                    if action and self._session_active():
                        self._on_media_key(action)
                        return True, 0
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def primary_action(self) -> None:
        if self.script is None:
            self._focus_script_combo()
            return
        s = self.session
        mode = self.config.get("scene_mode") or "speech"
        if mode == "defense" and self._defense_attached and not self._defense_dialog:
            if self._defense_phase != "presentation":
                return
            if not s.get("started"):
                self.start_session()
            elif not s.get("finished"):
                self._finish_defense_presentation()
            return
        if not s.get("started") or s.get("finished"):
            self.start_session()
        elif s.get("paused"):
            self.resume_session()
        else:
            self.pause_session()

    def _pick_server_config(self) -> dict[str, Any]:
        c = self.config
        scene = c.get("scene_mode") if c.get("scene_mode") in SCENE_MODE_IDS else "speech"
        strategy = c.get("recite_strategy") if c.get("recite_strategy") in RECITE_STRATEGY_IDS else "coach"
        thr_hi = 6.0 if (scene == "recite" and strategy != "legacy") else 4.0
        return {
            "threshold": max(1.0, min(thr_hi, float(c.get("threshold") or 2.0))),
            "llm_mode": c.get("llm_mode") or "auto",
            "voice": c.get("voice") or "xiaoya",
            "speed": int(c.get("speed") or 0),
            "whisper_enabled": bool(c.get("whisper_enabled", True)),
            "repeat_limit": int(c.get("repeat_limit") or 2),
            "hint_mode": c.get("hint_mode") if c.get("hint_mode") in HINT_MODE_IDS else "resume_stop",
            "hint_chars": max(1, min(60, int(c.get("hint_chars") or 16))),
            "scene_mode": scene,
            "recite_reminder_mode": c.get("recite_reminder_mode") if c.get("recite_reminder_mode") in RECITE_REMINDER_IDS else "passive",
            "recite_strategy": strategy,
            "recite_eval_mode": c.get("recite_eval_mode") if c.get("recite_eval_mode") in RECITE_EVAL_MODE_IDS else "key_points",
            "recite_llm_score": bool(c.get("recite_llm_score", True)),
            "brain_persona": c.get("brain_persona") if c.get("brain_persona") in BRAIN_PERSONA_IDS else "warm",
            "brain_paraphrase_ok": bool(c.get("brain_paraphrase_ok", True)),
            "brain_rescue_ok": bool(c.get("brain_rescue_ok", True)),
            "speaker_enabled": bool(c.get("speaker_enabled", True)),
            "speaker_threshold": max(0.20, min(0.60, float(c.get("speaker_threshold") or 0.36))),
            "self_test": bool(c.get("self_test", False)),
            "self_test_stall_threshold": max(1.0, min(4.0, float(c.get("self_test_stall_threshold") or 1.6))),
            "self_test_auto_policy": bool(c.get("self_test_auto_policy", True)),
            "self_test_teacher_close": bool(c.get("self_test_teacher_close", True)),
            "self_test_ladder": bool(c.get("self_test_ladder", True)),
            "barge_in_enabled": bool(c.get("barge_in_enabled", True)),
            "align_strict_jump": bool(c.get("align_strict_jump", False)),
            "local_hotwords": bool(c.get("local_hotwords", False)),
            "kws_enabled": bool(c.get("kws_enabled", True)),
            "kws_custom_keywords": str(c.get("kws_custom_keywords") or ""),
            "stall_fusion_enabled": bool(c.get("stall_fusion_enabled", True)),
            "overlap_guard_enabled": bool(c.get("overlap_guard_enabled", True)),
            "sensevoice_enabled": bool(c.get("sensevoice_enabled", True)),
        }

    def start_session(self) -> None:
        if self.script is None:
            self.show_toast("还没有可用的稿本", "error")
            return
        if not self.connected:
            self._pending_start = True
            self.show_toast("正在连接本地服务，连上后会自动开始提词", "info")
            return
        if self._countdown_left > 0:
            return
        try:
            seconds = max(0, min(10, int(round(float(self.ui_prefs.get("start_countdown", 3) or 0)))))
        except (TypeError, ValueError):
            seconds = 3
        if seconds > 0:
            self._begin_countdown(seconds, self._start_session_now)
            return
        self._start_session_now()

    def _start_session_now(self) -> None:
        if self.script is None:
            self.show_toast("还没有可用的稿本", "error")
            return
        if not self.connected:
            self._pending_start = True
            self.show_toast("正在连接本地服务，连上后会自动开始提词", "info")
            return
        self.player.stop()
        self._whisper_generation += 1
        self.resume_info = None
        self._auto_summary_shown = False
        self._scene_switch_guard_until = 0.0
        self._echo_guard_until = 0.0
        self._summary_open = False
        self._reset_recite_score_round()
        self._set_pill(self.status_pill, "正在开启…", "warm")
        self.primary_btn.setEnabled(False)
        is_defense = self.config.get("scene_mode") == "defense"
        if self.ui_prefs.get("demo_mode") and is_defense:
            self.show_toast("答辩模式需要真实麦克风录音，请先关闭演示模式再开始。", "info")
            self._update_controls()
            return

        if self.ui_prefs.get("demo_mode"):
            self.session.update({"started": True, "finished": False, "paused": False, "holding": False,
                                 "voice_standby": False, "whisper_pending": False})
            if not self.ws.send_json({"type": "start", "config": self._pick_server_config()}):
                self.show_toast("与本地服务的连接已断开，请稍后重试", "error")
                self._update_controls()
                return
            self.show_toast("演示模式已开始：用「讲一句 / 跳稿 / 改口」模拟讲述", "ok")
            self._render_heard()
            self._update_controls()
            self._set_status_from_state()
            return

        if not self._start_mic_capture():
            self.show_toast("麦克风没有打开，无法开始；可开启演示模式体验。", "error")
            return
        if is_defense:
            self._defense_attached = True
            self._defense_sid = ""
            self._defense_phase = "presentation"
            self._defense_started_at = time.time()
            self._defense_presenter = None
            payload = {
                "type": "defense_session",
                "action": "start",
                "title": str((self.script or {}).get("title") or "未命名答辩稿"),
                "recording_enabled": True,
                "consent_ok": True,
            }
        else:
            payload = {"type": "start", "config": self._pick_server_config()}
        if not self.ws.send_json(payload):
            self.mic.stop()
            self._set_mic_level(0.0)
            self._defense_attached = False
            self.show_toast("与本地服务的连接已断开，请稍后重试", "error")
            self._update_controls()
            return
        self.session.update({"started": True, "finished": False, "paused": False, "holding": False,
                             "voice_standby": False, "whisper_pending": False})
        self._render_heard()
        self._update_controls()
        self._set_status_from_state()

    # ------------------------------------------------------------------ 首次开讲倒计时
    def _countdown_voice_id(self) -> str:
        # 中文倒计时固定使用小雅（Piper 中文），避免单字/极短双字在 MeloTTS 下失真走调
        return "en_lessac" if str(self.config.get("voice") or "xiaoya") == "en_lessac" else "xiaoya"

    def _countdown_voice_text(self, n: int) -> str:
        if self._countdown_voice_id() == "en_lessac":
            return str(n)
        cn = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]
        return cn[n] if 0 <= n <= 10 else str(n)

    def _speak_countdown(self, text: str, gen: Optional[int] = None, seq: Optional[int] = None) -> None:
        if self._closing or not self.connected or not text:
            return
        voice = self._countdown_voice_id()
        speed = int(self.config.get("speed") or 0)

        def _work() -> Optional[bytes]:
            # 当前拍高优先级，确保不被预热请求挤到后面；等待超时也放宽一点
            res = self.api.tts_say(text, voice, speed, -2)
            if not isinstance(res, dict) or not res.get("ok") or not res.get("audio_url"):
                return None
            return self.api.fetch_audio(str(res.get("audio_url")))

        def _ok(data: Optional[bytes]) -> None:
            if not data or self._closing:
                return
            if gen is not None and gen != self._countdown_voice_gen:
                return
            # 每次数字推进都会更新 seq：晚到的旧数字直接丢弃，避免串音/错位
            if seq is not None and seq != self._countdown_step_seq:
                return
            self.player.play_wav_bytes(data, f"countdown-{time.time_ns()}")

        self._run(_work, _ok, on_err=lambda _m: None)

    def _prewarm_countdown_cues(self, seconds: int, voice: str, speed: int) -> None:
        """低优先级预热本次倒计时用到的数字与“开始”，不抢占当前拍。"""
        if self._closing or not self.connected or self._countdown_left <= 0:
            return
        labels = [self._countdown_voice_text(n) for n in range(1, int(seconds) + 1)]
        labels.append("Start" if voice == "en_lessac" else "开始")
        for label in dict.fromkeys(labels):
            self._run(
                lambda t=label: self.api.tts_say(t, voice, speed, 3),
                lambda _r: None,
                on_err=lambda _m: None,
            )

    def _on_countdown_warm_timeout(self) -> None:
        args = self._countdown_warm_args
        self._countdown_warm_args = None
        if args is not None:
            self._prewarm_countdown_cues(*args)

    def _begin_countdown(self, seconds: int, action: Callable[[], None]) -> None:
        if self.session.get("voice_standby") and not self.session.get("started"):
            self.session["voice_standby"] = False
            self.ws.send_json({"type": "standby", "on": False})
        self._countdown_total = int(seconds)
        self._countdown_left = int(seconds)
        self._countdown_action = action
        self._countdown_voice_gen += 1
        self._countdown_step_seq += 1
        gen = self._countdown_voice_gen
        seq = self._countdown_step_seq
        self.player.stop()
        self.countdown_number.setText(str(self._countdown_left))
        demo = "演示模式 · " if self.ui_prefs.get("demo_mode") else ""
        self.countdown_desc.setText(f"{demo}共 {self._countdown_total} 秒 · 倒计时结束后自动开始 · 按 Esc 可取消")
        self.stage_stack.setCurrentWidget(self.countdown_page)
        self._update_controls()
        self._set_status_from_state()
        self._countdown_timer.start()
        voice = self._countdown_voice_id()
        speed = int(self.config.get("speed") or 0)
        # 先播当前数字（高优先级），140ms 后再低优先级预热其余数字
        self._speak_countdown(self._countdown_voice_text(int(seconds)), gen, seq)
        self._countdown_warm_args = (int(seconds), voice, speed)
        self._countdown_warm_timer.start()

    def _on_countdown_tick(self) -> None:
        if self._countdown_left <= 0:
            self._countdown_timer.stop()
            return
        self._countdown_left -= 1
        gen = self._countdown_voice_gen
        self._countdown_step_seq += 1
        seq = self._countdown_step_seq
        # 到点立即停掉上一拍，避免数字拖尾重叠
        self.player.stop()
        if self._countdown_left > 0:
            self.countdown_number.setText(str(self._countdown_left))
            self._speak_countdown(self._countdown_voice_text(self._countdown_left), gen, seq)
            self._update_controls()
            self._set_status_from_state()
            return
        self._countdown_timer.stop()
        self._countdown_warm_timer.stop()
        self._countdown_warm_args = None
        self.countdown_number.setText("0")
        self._speak_countdown("Start" if str(self.config.get("voice") or "xiaoya") == "en_lessac" else "开始", gen, seq)
        action = self._countdown_action
        self._countdown_action = None
        self._countdown_left = 0
        self._countdown_total = 0
        self._restore_stage_view()
        self._update_controls()
        self._set_status_from_state()
        if action is not None:
            action()

    def _cancel_countdown(self, silent: bool = False) -> bool:
        if self._countdown_left <= 0 and not self._countdown_timer.isActive():
            return False
        self._countdown_timer.stop()
        self._countdown_warm_timer.stop()
        self._countdown_warm_args = None
        self._countdown_voice_gen += 1
        self._countdown_step_seq += 1
        self.player.stop()
        self._countdown_left = 0
        self._countdown_total = 0
        self._countdown_action = None
        self._restore_stage_view()
        self._update_controls()
        self._set_status_from_state()
        if not silent:
            self.show_toast("已取消倒计时", "info")
        return True

    def _restore_stage_view(self) -> None:
        mode = self.config.get("scene_mode") or "speech"
        if mode == "recite":
            self.stage_stack.setCurrentIndex(1 if self._veil_visible else 0)
        else:
            self.stage_stack.setCurrentIndex(0)

    def _open_defense_workbench_records(self) -> None:
        """从答辩提词台一键进入答辩工作台查看历史记录与复盘纪要。"""
        if self._defense_recording_active():
            self.show_toast("当前正在答辩汇报录音，请先点「结束汇报」进入答辩环节后再查看记录。", "info")
            return
        self._open_defense_dialog(attached=False)

    def _open_defense_dialog(self, attached: bool = False, initial_state: Optional[dict[str, Any]] = None) -> None:
        if self.script is None:
            self.show_toast("还没有可用的稿本", "error")
            return
        if not self.connected:
            self.show_toast("本地服务尚未连接，请稍等重连后再开始答辩录音", "info")
            return
        if self._defense_dialog is not None:
            if initial_state and attached:
                self._defense_dialog.handle_state(initial_state)
            return
        self.player.stop()
        self._whisper_generation += 1
        dialog = DefenseDialog(
            api=self.api,
            script_id=str(self.script.get("id") or ""),
            script_title=str(self.script.get("title") or "未命名答辩稿"),
            send_json=self.ws.send_json,
            is_connected=lambda: bool(self.connected),
            start_mic=self._defense_start_mic,
            stop_mic=self._defense_stop_mic,
            parent=self,
            attached=attached,
        )
        self._defense_dialog = dialog
        try:
            if attached and self._defense_sid and self._defense_phase in ("qa", "feedback"):
                dialog.attach_session(
                    self._defense_sid, self._defense_phase, self._defense_started_at,
                    presenter=self._defense_presenter,
                )
            if attached and initial_state:
                dialog.handle_state(initial_state)
            dialog.exec_()
        finally:
            self._defense_dialog = None
            self._defense_attached = False
            self._defense_sid = ""
            self._defense_phase = "presentation"
            self._defense_started_at = 0.0
            self._defense_presenter = None
            self._defense_stop_mic()
            self.session.update({"started": False, "finished": False, "paused": False,
                                 "voice_standby": False, "holding": False, "whisper_pending": False})
            self._update_controls()
            self._set_status_from_state()

    def _finish_defense_presentation(self) -> None:
        if not self.connected:
            self.show_toast("本地服务未连接，无法进入答辩环节", "error")
            return
        if not self._defense_attached or self._defense_phase != "presentation":
            return
        if self.ws.send_json({"type": "defense_session", "action": "phase", "phase": "qa"}):
            self.player.stop()
            self._whisper_generation += 1
            self.show_toast("已结束汇报，进入答辩提问与点评环节（录音继续）", "ok")
        else:
            self.show_toast("发送失败，请稍后重试", "error")

    def _defense_start_mic(self) -> bool:
        if self.ui_prefs.get("demo_mode"):
            self.show_toast("演示模式不采集麦克风，请先关闭演示模式再录制答辩。", "info")
            return False
        return self._start_mic_capture()

    def _defense_stop_mic(self) -> None:
        self.mic.stop()
        self._set_mic_level(0.0)

    def _start_mic_capture(self) -> bool:
        if self.ui_prefs.get("demo_mode"):
            return True
        device = self.ui_prefs.get("mic_device")
        try:
            dev = int(device) if device not in (None, "", -1) else None
        except (TypeError, ValueError):
            dev = None
        self._requesting_mic = True
        ok = self.mic.start(dev)
        self._requesting_mic = False
        if ok:
            if self.mic.used_fallback:
                self.show_toast(
                    f"上次选择的麦克风不可用，已自动切换到：{self.mic.device_name or '系统默认麦克风'}",
                    "info",
                )
            self._set_mic_hint()
            self._render_heard()
        return ok

    def pause_session(self) -> None:
        if not self._session_active():
            return
        if self.session.get("paused"):
            return
        if not self.connected:
            self.show_toast("本地服务未连接，暂时无法暂停", "error")
            return
        mode = self.config.get("scene_mode") or "speech"
        if mode == "defense" and self._defense_attached:
            self.show_toast("答辩录音进行中，请按空格结束汇报并进入答辩环节", "info")
            return
        if mode == "recite":
            # 背诵暂停不关麦：保持音频接收，小爱同学可随时唤醒继续
            self.session["paused"] = True
            self.session["voice_standby"] = True
            self.session["whisper_pending"] = False
            self.player.stop()
            self._whisper_generation += 1
            self.ws.send_json({"type": "pause"})
            self.show_toast("已暂停背诵，麦克风保持待机：说「小爱同学，开始背诵」即可继续", "ok")
            self._render_heard()
            self._render_whisper()
            self._update_controls()
            self._set_status_from_state()
            return
        self.session["paused"] = True
        self.session["voice_standby"] = False
        self.session["whisper_pending"] = False
        self.mic.stop()
        self._set_mic_level(0.0)
        self.player.stop()
        self._whisper_generation += 1
        self.ws.send_json({"type": "pause"})
        self._render_heard()
        self._render_whisper()
        self._update_controls()
        self._set_status_from_state()

    def resume_session(self) -> None:
        if not self.connected:
            self.show_toast("本地服务还没连上，请稍等", "error")
            return
        if not self._session_active():
            return
        was_standby = bool(self.session.get("voice_standby"))
        self.session["paused"] = False
        self.session["voice_standby"] = False
        self.ws.send_json({"type": "resume"})
        if not self.ui_prefs.get("demo_mode") and not was_standby and not self.mic.running:
            if not self._start_mic_capture():
                self.session["paused"] = True
                self.ws.send_json({"type": "pause"})
                self.show_toast("麦克风没有打开，已保持暂停", "error")
        self._render_heard()
        self._render_whisper()
        self._update_controls()
        self._set_status_from_state()

    def finish_session(self) -> None:
        if self._defense_recording_active():
            # 答辩汇报阶段按 Ctrl+Enter 与空格一致：进入答辩环节而不是结束录音
            if self._defense_phase == "presentation" and self._defense_dialog is None:
                self._finish_defense_presentation()
            return
        if not self._session_active() and not self.session.get("started"):
            self.show_toast("当前没有正在进行的提词会话。", "info")
            return
        if self.session.get("finished"):
            self._maybe_show_summary(force=True)
            return
        if not self.connected:
            self.show_toast("本地服务未连接，无法结束会话", "error")
            return
        self.mic.stop()
        self._set_mic_level(0.0)
        self.player.stop()
        self._whisper_generation += 1
        self.ws.send_json({"type": "stop"})

    def _abort_current_session(self) -> None:
        self.mic.stop()
        self.player.stop()
        self._whisper_generation += 1
        self.connected = False
        self._pending_start = False
        self.session = self._empty_session(self.script or {})
        self.resume_info = None
        self._update_controls()

    def _start_fresh_session(self) -> None:
        """从结算弹窗选择“从头再讲一遍”：重新开始会话并请求麦克风。"""
        if not self.connected:
            self._pending_start = True
            self.show_toast("正在连接本地服务，连上后会自动开始", "info")
            return
        if self._countdown_left > 0:
            return
        try:
            seconds = max(0, min(10, int(round(float(self.ui_prefs.get("start_countdown", 3) or 0)))))
        except (TypeError, ValueError):
            seconds = 3
        if seconds > 0:
            self._begin_countdown(seconds, self._start_fresh_session_now)
            return
        self._start_fresh_session_now()

    def _start_fresh_session_now(self) -> None:
        if not self.connected:
            self._pending_start = True
            self.show_toast("正在连接本地服务，连上后会自动开始", "info")
            return
        self.player.stop()
        self._whisper_generation += 1
        self.resume_info = None
        self._auto_summary_shown = False
        self._scene_switch_guard_until = 0.0
        self._echo_guard_until = 0.0
        self._summary_open = False
        self._reset_recite_score_round()
        if not self.ui_prefs.get("demo_mode"):
            if not self.mic.running:
                if not self._start_mic_capture():
                    self.show_toast("麦克风没有打开，无法重新开始", "error")
                    return
        if not self.ws.send_json({"type": "start", "config": self._pick_server_config()}):
            self.mic.stop()
            self.show_toast("与本地服务的连接已断开，请稍后重试", "error")
            self._update_controls()
            return
        self.session.update({"started": True, "finished": False, "paused": False, "holding": False,
                             "voice_standby": False, "whisper_pending": False})
        self._render_heard()
        self._update_controls()
        self._set_status_from_state()

    def toggle_hold(self) -> None:
        if not self._session_active() or self.session.get("paused"):
            return
        if not self.connected:
            return
        next_on = not bool(self.session.get("holding"))
        self.session["holding"] = next_on
        if next_on:
            self.player.stop()
            self._whisper_generation += 1
        self.ws.send_json({"type": "hold", "on": next_on})
        self._update_controls()
        self._set_status_from_state()

    def _send_control(self, action: str, require_active: bool = False) -> None:
        if not self.connected:
            self.show_toast("本地服务未连接，请稍候", "error")
            return
        if require_active and not self._session_active():
            return
        if not self.session.get("started") or self.session.get("finished"):
            if require_active:
                return
        if action in ("skip", "restart", "prev", "next"):
            self.player.stop()
            self._whisper_generation += 1
            self.resume_info = None
            self.session["last_whisper"] = None
        self.ws.send_json({"type": action})

    def sim_speak(self) -> None:
        if not self._session_active():
            return
        cues = self.cues
        if not cues:
            return
        align = self.session.get("align") or {}
        ci = max(0, min(len(cues) - 1, int(align.get("cue_index") or 0)))
        c = cues[ci]
        norm = str(c.get("norm") or "") or str(c.get("text") or "")
        offset = max(0, min(len(norm), int(align.get("cue_offset") or 0)))
        rest = norm[offset:] or norm
        text = rest[: min(9, len(rest))]
        if text:
            self._send_sim(text)

    def sim_jump(self) -> None:
        if not self._session_active() or not self.cues:
            return
        align = self.session.get("align") or {}
        ci = max(0, min(len(self.cues) - 1, int(align.get("cue_index") or 0)))
        target = min(len(self.cues) - 1, ci + 2)
        if target <= ci:
            self.show_toast("已经在最后一句了，可以点「重来」或「讲一句」收尾", "info")
            return
        text = str(self.cues[target].get("norm") or self.cues[target].get("text") or "")
        if len(text) < 14 and target + 1 < len(self.cues):
            nxt = str(self.cues[target + 1].get("norm") or self.cues[target + 1].get("text") or "")
            text += nxt[:10]
        self._send_sim(text)

    def sim_paraphrase(self) -> None:
        if not self._session_active() or not self.cues:
            return
        align = self.session.get("align") or {}
        ci = max(0, min(len(self.cues) - 1, int(align.get("cue_index") or 0)))
        c = self.cues[ci]
        norm = str(c.get("norm") or c.get("text") or "")
        if ci <= 1:
            alt = "今天我汇报的内容是深度学习驱动的智能耳返提词系统"
        elif ci == 2:
            alt = "我先给大家还原一个画面汇报到一半突然大脑一片空白"
        else:
            alt = f"其实{norm[2:]}" if len(norm) > 8 else norm
        self._send_sim(alt)

    def sim_voice(self, phrase: str) -> None:
        if not self._session_active():
            return
        self._send_sim(phrase)

    def _send_sim(self, text: str) -> None:
        if not self.connected:
            self.show_toast("本地服务还没连上，请稍等", "error")
            return
        if not self.ws.send_json({"type": "sim", "text": text, "final": True, "settle": True}):
            self.show_toast("发送演示文本失败", "error")

    def replay_whisper(self) -> None:
        w = self.session.get("last_whisper")
        if not w:
            self.show_toast("现在没有可重播的耳语提示", "info")
            return
        if not (w.get("audio_url") or w.get("audio_key")):
            self.show_toast("这条提示没有可用的音频", "info")
            return
        self._play_whisper(w, manual=True)

    def stop_audio(self) -> None:
        self._whisper_generation += 1
        self._assistant_generation += 1
        self.player.stop()
        self._render_whisper()

    # ------------------------------------------------------------------ 音频事件
    def _playback_reference(self) -> Optional[tuple[Any, ...]]:
        getter = getattr(self.player, "playback_reference", None)
        if not callable(getter):
            return None
        try:
            ref = getter()
        except Exception:
            return None
        if isinstance(ref, tuple) and len(ref) >= 3 and isinstance(ref[0], np.ndarray):
            return ref
        return None

    def _echo_clean_pcm(self, pcm: bytes) -> bytes:
        """播报期间保留真实麦克风：AEC3 优先（带双讲保护），NLMS 自适应滤波兜底，不吞讲者语音。"""
        if not self.ui_prefs.get("echo_guard", True):
            return pcm
        mode = str(self.ui_prefs.get("echo_mode") or "aec3").lower()
        if mode == "off":
            return pcm
        ref = self._playback_reference()
        if mode == "aec3":
            try:
                if self.aec3_suppressor is None:
                    self.aec3_suppressor = DesktopAEC3Suppressor()
                if self.aec3_suppressor.available and ref is not None:
                    return self.aec3_suppressor.process(pcm, time.monotonic(), ref)
            except Exception:
                pass
        if ref is None:
            return pcm
        try:
            return self.echo_suppressor.process(pcm, time.monotonic(), ref)
        except Exception:
            return pcm

    def _on_mic_chunk(self, pcm: bytes) -> None:
        if self._closing or not self.connected:
            return
        now = time.monotonic()
        echo_active = bool(
            self.ui_prefs.get("echo_guard", True)
            and (self.player.playing or now < self._echo_guard_until or self._countdown_left > 0)
        )
        if self._defense_attached or (self._defense_dialog is not None and self._defense_dialog.is_recording):
            # 答辩汇报阶段播耳返时做本地回声抑制并保留讲者原音，提问/点评阶段不播耳返直接全量原音
            if echo_active and self._defense_attached and self._defense_phase == "presentation":
                self.ws.send_audio(self._echo_clean_pcm(pcm))
                return
            self.ws.send_audio(pcm)
            return
        if self.ui_prefs.get("demo_mode"):
            return
        if self.session.get("voice_standby") and (not self.session.get("started") or self.session.get("finished") or self.session.get("paused")):
            # 待机唤醒期间也走 AEC3/NLMS 参考消除而非全零静音，避免把待机时说的指令一并吞掉
            self.ws.send_audio(self._echo_clean_pcm(pcm) if echo_active else pcm)
            return
        if not self.session.get("started") or self.session.get("finished"):
            return
        if self.session.get("paused") and not self.session.get("voice_standby"):
            return
        if echo_active:
            # 桌面端无浏览器 AEC：改用本地参考回声抑制，播报期间继续采集并可被随讲打断
            self.ws.send_audio(self._echo_clean_pcm(pcm))
            return
        self.ws.send_audio(pcm)

    def _on_mic_level(self, level: float) -> None:
        self._set_mic_level(level)

    def _set_mic_level(self, level: float) -> None:
        self._mic_level = max(0.0, min(1.0, float(level or 0.0)))
        self.mic_meter.set_level(self._mic_level)

    def _on_mic_error(self, message: str) -> None:
        self._requesting_mic = False
        self.show_toast(message, "error")
        self._render_heard()
        self._update_controls()

    def _on_player_started(self, item_id: str) -> None:
        self._echo_guard_until = max(self._echo_guard_until, time.monotonic() + 0.35)
        w = self.session.get("last_whisper") or {}
        if item_id and w.get("id") == item_id:
            rec_id, recv_at = self._whisper_recv
            client_ms = None
            if rec_id == item_id and recv_at > 0:
                client_ms = max(0, int(round((time.perf_counter() - recv_at) * 1000)))
            self.ws.send_json({"type": "playback", "whisper_id": item_id, "client_ms": client_ms})
        self._render_whisper()
        self._update_controls()

    def _on_player_finished(self, item_id: str) -> None:
        # 播完后保留 300ms 尾音保护，吸收扬声器/耳机残余回声与音频输出缓冲排空
        self._echo_guard_until = max(self._echo_guard_until, time.monotonic() + 0.30)
        self._render_whisper()
        self._update_controls()

    def _on_player_error(self, message: str) -> None:
        self.show_toast(message, "error")
        self._render_whisper()

    def _play_whisper(self, w: dict[str, Any], manual: bool = False) -> None:
        if not w:
            return
        if not manual and not self.ui_prefs.get("auto_whisper", True):
            return
        url = w.get("audio_url") or w.get("audio_key")
        if not url:
            self.show_toast("提示音频未生成，耳语文字已显示", "info")
            return
        item_id = str(w.get("id") or f"whisper-{w.get('emitted_at') or int(time.time() * 1000)}")
        gen = self._whisper_generation
        recv_at = time.perf_counter()
        self._whisper_recv = (item_id, recv_at)

        def _ok(data: bytes) -> None:
            if self._closing or gen != self._whisper_generation:
                return
            if not manual and not self.ui_prefs.get("auto_whisper", True):
                return
            current = self.session.get("last_whisper") or {}
            if not manual and current.get("id") and current.get("id") != w.get("id"):
                return
            if not self.player.play_wav_bytes(data, item_id):
                self.show_toast("耳语播放失败", "error")
            self._render_whisper()
            self._update_controls()

        def _fail(message: str) -> None:
            if gen != self._whisper_generation:
                return
            self.show_toast(f"获取提示音频失败：{message}", "error")
            self._render_whisper()

        self._run(lambda: self.api.fetch_audio(str(url)), _ok, _fail)

    def _apply_player_options(self) -> None:
        vol = 0.0 if self._muted else float(self.ui_prefs.get("whisper_volume", 0.85))
        pan = str(self.ui_prefs.get("whisper_pan") or "both")
        device = self.ui_prefs.get("output_device")
        self.player.set_options(volume=vol, pan=pan, device=device)
        if device is None or device == "" or device == -1:
            self.player.device = None

    def toggle_mute(self) -> None:
        self._muted = not self._muted
        self._apply_player_options()
        self.mute_btn.setText("取消静音（M）" if self._muted else "静音（M）")
        self.show_toast("已静音耳语，按 M 恢复" if self._muted else "已恢复耳语音量", "info")

    # ------------------------------------------------------------------ 配置/场景/阈值
    def _sync_recite_standby(self) -> None:
        """背诵模式未开讲时自动开启小爱语音待机，支持直接喊「小爱同学，开始背诵」开背。"""
        if self._closing or not self.connected or self.script is None:
            return
        if self._defense_attached or self._countdown_left > 0:
            return
        is_recite = (self.config.get("scene_mode") or "speech") == "recite"
        is_idle = (not self.session.get("started")) or bool(self.session.get("finished"))
        if is_recite and is_idle and not self.ui_prefs.get("demo_mode"):
            if not self.mic.running:
                if not self._start_mic_capture():
                    return
            if not self.session.get("voice_standby"):
                self.session["voice_standby"] = True
                self.ws.send_json({"type": "standby", "on": True, "config": self._pick_server_config()})
                self._set_mic_hint()
                self._set_status_from_state()
        elif not is_recite and is_idle and self.session.get("voice_standby"):
            self.session["voice_standby"] = False
            self.ws.send_json({"type": "standby", "on": False})
            if self.mic.running:
                self.mic.stop()
                self._set_mic_level(0.0)
            self._set_mic_hint()
            self._set_status_from_state()

    def _auto_end_active_scene_for_switch(self, prev_scene: str) -> str:
        """在当前场景正在进行或倒计时时切换到另一个场景，自动干净结束原场景。"""
        ended_kind = ""
        if self._countdown_left > 0:
            self._cancel_countdown(silent=True)
            ended_kind = "countdown"
        if self._defense_recording_active():
            self.mic.stop()
            self._set_mic_level(0.0)
            self.player.stop()
            self._whisper_generation += 1
            if self.connected:
                self.ws.send_json({"type": "defense_session", "action": "end", "reset": True})
            dlg = self._defense_dialog
            self._defense_dialog = None
            self._defense_attached = False
            self._defense_sid = ""
            self._defense_phase = "presentation"
            self._defense_started_at = 0.0
            self._defense_presenter = None
            if dlg is not None:
                try:
                    dlg.reject()
                except Exception:
                    pass
            self._scene_switch_guard_until = time.monotonic() + 1.5
            fresh = self._empty_session(self.script or {})
            fresh["speaker"] = self.session.get("speaker") or {}
            fresh["events"] = list(self.session.get("events") or [])
            self.session = fresh
            self.tick = {
                "status": "idle", "stall_seconds": 0.0, "vad": False,
                "elapsed_seconds": 0.0, "hold_seconds": 0.0,
                "whisper_pending": False, "ready_for_prompt": False, "perf": {},
            }
            self.resume_info = None
            return "defense"
        if self._session_active() or self.session.get("started") or self.session.get("voice_standby"):
            was_running = self._session_active()
            self._scene_switch_guard_until = time.monotonic() + 1.5
            self.mic.stop()
            self._set_mic_level(0.0)
            self.player.stop()
            self._whisper_generation += 1
            if self.connected:
                if was_running or self.session.get("started"):
                    self.ws.send_json({"type": "stop", "reset": True})
                elif self.session.get("voice_standby"):
                    self.ws.send_json({"type": "standby", "on": False})
            fresh = self._empty_session(self.script or {})
            fresh["speaker"] = self.session.get("speaker") or {}
            fresh["events"] = list(self.session.get("events") or [])
            self.session = fresh
            self.tick = {
                "status": "idle", "stall_seconds": 0.0, "vad": False,
                "elapsed_seconds": 0.0, "hold_seconds": 0.0,
                "whisper_pending": False, "ready_for_prompt": False, "perf": {},
            }
            self.resume_info = None
            if was_running:
                return prev_scene or "speech"
        return ended_kind

    def _apply_config_patch(self, patch: dict[str, Any]) -> None:
        if not patch:
            return
        prev_scene = self.config.get("scene_mode") or "speech"
        next_scene = patch.get("scene_mode") if patch.get("scene_mode") in SCENE_MODE_IDS else prev_scene
        if next_scene != prev_scene:
            self._auto_end_active_scene_for_switch(prev_scene)
        prev_voice = self.config.get("voice")
        prev_speed = self.config.get("speed")
        self.config.update(patch)
        # 规范化
        _scene_now = self.config.get("scene_mode") if self.config.get("scene_mode") in SCENE_MODE_IDS else "speech"
        _strat_now = patch.get("recite_strategy") if patch.get("recite_strategy") in RECITE_STRATEGY_IDS else self.config.get("recite_strategy")
        _thr_hi_now = 6.0 if (_scene_now == "recite" and _strat_now != "legacy") else 4.0
        try:
            self.config["threshold"] = max(1.0, min(_thr_hi_now, round(float(self.config.get("threshold") or 2.0), 1)))
        except (TypeError, ValueError):
            self.config["threshold"] = 2.0
        if self.config.get("hint_mode") not in HINT_MODE_IDS:
            self.config["hint_mode"] = "resume_stop"
        if self.config.get("scene_mode") not in SCENE_MODE_IDS:
            self.config["scene_mode"] = "speech"
        if self.config.get("recite_reminder_mode") not in RECITE_REMINDER_IDS:
            self.config["recite_reminder_mode"] = "passive"
        if self.config.get("recite_strategy") not in RECITE_STRATEGY_IDS:
            self.config["recite_strategy"] = "coach"
        if self.config.get("recite_eval_mode") not in RECITE_EVAL_MODE_IDS:
            self.config["recite_eval_mode"] = "key_points"
        self.config["recite_llm_score"] = bool(self.config.get("recite_llm_score", True))
        if self.config.get("llm_mode") not in ("auto", "brain", "condensed", "script", "ollama", "api"):
            self.config["llm_mode"] = "auto"
        if self.config.get("brain_persona") not in BRAIN_PERSONA_IDS:
            self.config["brain_persona"] = "warm"
        self.config["brain_paraphrase_ok"] = bool(self.config.get("brain_paraphrase_ok", True))
        self.config["brain_rescue_ok"] = bool(self.config.get("brain_rescue_ok", True))
        self.config["hint_chars"] = max(1, min(60, int(round(float(self.config.get("hint_chars") or 16)))))
        self.config["repeat_limit"] = max(1, min(3, int(self.config.get("repeat_limit") or 2)))
        self.config["speaker_threshold"] = max(0.20, min(0.60, round(float(self.config.get("speaker_threshold") or 0.36), 2)))
        self._save_settings()
        if self.connected:
            self.ws.send_json({"type": "config", "config": self._pick_server_config()})
        if not self.config.get("whisper_enabled", True):
            self.player.stop()
            self._whisper_generation += 1
        if self.config.get("scene_mode") != prev_scene:
            self._scene_scripts[prev_scene] = self.script
            next_mode = self.config.get("scene_mode") or "speech"
            self._veil_custom = False
            if self._countdown_left > 0:
                self._cancel_countdown(silent=True)
            next_script = self._scene_scripts.get(next_mode)
            cur_id = str((self.script or {}).get("id") or "")
            next_id = str((next_script or {}).get("id") or "")
            if next_script is None:
                if self.script is not None:
                    self._clear_loaded_script(save_to_scene=False)
                else:
                    mode_name = {"speech": "演讲", "recite": "背诵", "defense": "答辩"}.get(next_mode, "演讲")
                    self.script_title_label.setText(f"未选择稿件（{mode_name}模式）")
                    self._apply_scene_visuals()
                    self._render_stage(scroll=True)
            elif next_id != cur_id:
                self._apply_loaded_script(next_script, save_to_scene=False)
            else:
                self._apply_scene_visuals()
                self._sync_recite_standby()
                self._render_stage(scroll=True)
                self._render_heard()
                self._update_progress()
        if self.config.get("voice") != prev_voice or self.config.get("speed") != prev_speed:
            self._render_whisper()
            if self.script and self.script.get("id"):
                sid = str(self.script["id"])
                v = str(self.config.get("voice") or "xiaoya")
                spd = int(self.config.get("speed") or 0)
                self._run(lambda: self.api.prewarm_tts(sid, v, spd), lambda _r: None, lambda _m: None)
        self._render_speaker_chip()
        self._refresh_health_derived()
        self._update_controls()
        self._update_dock_gauge()
        self._render_stage_hint()
        self._render_whisper()
        self._render_metrics()
        self._set_status_from_state()

    def _apply_ui_patch(self, patch: dict[str, Any]) -> None:
        if not patch:
            return
        prev_demo = bool(self.ui_prefs.get("demo_mode"))
        prev_mic = self.ui_prefs.get("mic_device")
        prev_out = self.ui_prefs.get("output_device")
        prev_veil = bool(self.ui_prefs.get("recite_veil"))
        self.ui_prefs.update(patch)
        if "start_countdown" in patch:
            try:
                self.ui_prefs["start_countdown"] = max(0, min(10, int(round(float(self.ui_prefs.get("start_countdown") or 0)))))
            except (TypeError, ValueError):
                self.ui_prefs["start_countdown"] = 3
        if "whisper_volume" in patch:
            self.ui_prefs["whisper_volume"] = max(0.0, min(1.0, float(self.ui_prefs.get("whisper_volume") or 0.0)))
            self._muted = False
            self.mute_btn.setText("静音（M）")
        if self.ui_prefs.get("whisper_pan") not in ("left", "both", "right"):
            self.ui_prefs["whisper_pan"] = "both"
        for key in ("mic_device", "output_device"):
            val = self.ui_prefs.get(key)
            if val in ("", None):
                self.ui_prefs[key] = None
            else:
                try:
                    self.ui_prefs[key] = int(val)
                except (TypeError, ValueError):
                    self.ui_prefs[key] = None
        self._save_settings()
        self._apply_player_options()

        if "auto_whisper" in patch and not bool(self.ui_prefs.get("auto_whisper", True)):
            self.player.stop()
            self._whisper_generation += 1
        if "recite_veil" in patch and bool(patch.get("recite_veil")) != prev_veil:
            # 在设置中显式修改「背诵时遮住稿件」时应立即生效（覆盖之前单次临时点「显示稿件」的状态）
            self._veil_custom = False
            if self.config.get("scene_mode") == "recite":
                self._veil_visible = bool(patch.get("recite_veil"))
        if "demo_mode" in patch and bool(patch.get("demo_mode")) != prev_demo:
            if patch.get("demo_mode"):
                self.mic.stop()
                self._set_mic_level(0.0)
                if self.session.get("voice_standby"):
                    self.session["voice_standby"] = False
                    if self.connected:
                        self.ws.send_json({"type": "standby", "on": False})
                self.show_toast("已切到演示模式：点「开始提词」不需要麦克风", "ok")
            else:
                self.show_toast("已关闭演示模式，将使用真实麦克风", "info")
                if self._session_active() and not self.session.get("paused") and not self.mic.running:
                    self._start_mic_capture()
                else:
                    self._sync_recite_standby()
        if self.ui_prefs.get("mic_device") != prev_mic:
            if self.mic.running and not self.ui_prefs.get("demo_mode"):
                self.mic.stop()
                if self._start_mic_capture():
                    self.show_toast(f"已切换收音麦克风：{self.mic.device_name or '系统默认'}", "ok")
            self._set_mic_hint()
        if self.ui_prefs.get("output_device") != prev_out:
            self.player.stop()
            self._apply_player_options()
            self.show_toast("已切换耳语输出设备，下次播报立即生效", "ok")
        self._render_heard()
        self._apply_scene_visuals()
        self._render_stage()
        self._render_whisper()
        self._render_metrics()
        self._update_controls()
        self._set_status_from_state()

    def switch_scene(self) -> None:
        current = self.config.get("scene_mode") or "speech"
        if current == "defense":
            mode = "speech"
        elif current == "speech":
            mode = "recite"
        else:
            mode = "defense"
        if mode == current:
            return
        ended = self._auto_end_active_scene_for_switch(current)
        patch: dict[str, Any] = {"scene_mode": mode}
        if mode == "recite":
            if int(self.config.get("repeat_limit") or 2) == 2:
                patch["repeat_limit"] = 3
        self._apply_config_patch(patch)
        label = {"recite": "背诵助记", "defense": "答辩模式", "speech": "演讲提词"}[mode]
        if ended == "defense":
            self.show_toast(f"已自动结束当前答辩录制并保存，切换到{label}", "info")
        elif ended in ("speech", "recite"):
            prev_label = "背诵" if ended == "recite" else "演讲"
            self.show_toast(f"已自动结束当前{prev_label}，切换到{label}", "info")
        elif ended == "countdown":
            self.show_toast(f"已取消倒计时，切换到{label}", "info")
        else:
            self.show_toast(f"已切换到{label}", "ok")

    def switch_defense_scene(self) -> None:
        """D 键：进入 / 退出答辩模式（与 Web 端一致；进行中误切会自动结束原场景）。"""
        current = self.config.get("scene_mode") or "speech"
        mode = "speech" if current == "defense" else "defense"
        if mode == current:
            return
        ended = self._auto_end_active_scene_for_switch(current)
        self._apply_config_patch({"scene_mode": mode})
        label = "答辩模式" if mode == "defense" else "演讲提词"
        if ended == "defense":
            self.show_toast(f"已自动结束当前答辩录制并保存，切换到{label}", "info")
        elif ended in ("speech", "recite"):
            prev_label = "背诵" if ended == "recite" else "演讲"
            self.show_toast(f"已自动结束当前{prev_label}，切换到{label}", "info")
        elif ended == "countdown":
            self.show_toast(f"已取消倒计时，切换到{label}", "info")
        else:
            self.show_toast(f"已切换到{label}", "ok")

    def adjust_threshold(self, delta: float) -> None:
        current = float(self.config.get("threshold") or 2.0)
        new = round(max(1.0, min(4.0, current + delta)), 1)
        if abs(new - current) < 1e-6:
            self.show_toast("触发阈值已到边界（1.0–4.0 秒）", "info")
            return
        self._apply_config_patch({"threshold": new})
        self.show_toast(f"触发阈值：{new:.1f} 秒", "info")

    def _apply_scene_visuals(self) -> None:
        mode = self.config.get("scene_mode") or "speech"
        recite = mode == "recite"
        defense = mode == "defense"
        demo = bool(self.ui_prefs.get("demo_mode"))
        self.scene_chip.setText(
            "答辩模式 · B" if defense else ("背诵模式 · B" if recite else "演讲模式 · B")
        )
        if hasattr(self, "cue_kicker"):
            self.cue_kicker.setText("答辩稿" if defense else ("背诵稿" if recite else "提词稿"))
        if hasattr(self, "stage_kicker"):
            base = "答辩模式" if defense else ("背诵助记" if recite else "演讲提词")
            suffix = " · 提词台" if defense else " · 提词台"
            self.stage_kicker.setText(f"{base}{suffix}" + (" · 演示模式" if demo else ""))
        if hasattr(self, "stage_cur_label"):
            self.stage_cur_label.setText("● 答辩汇报 · 正在跟读" if defense else ("● 正在背诵" if recite else "● 正在跟读"))
        if hasattr(self, "cue_foot"):
            self.cue_foot.setText(
                "答辩汇报阶段与演讲模式同步提词；讲完最后一句或说出结束语会自动进入答辩提问与纪要复盘"
                if defense else (
                    "遮住稿件时按记忆背诵；需要看稿可点上方「显示稿件」"
                    if recite else "开始提词后，点任意一句，可直接从那里接着提"
                )
            )
        self.veil_toggle_btn.setVisible(recite)
        if hasattr(self, "defense_workbench_btn"):
            self.defense_workbench_btn.setVisible(defense)
        if hasattr(self, "countdown_page") and self._countdown_left > 0:
            self.stage_stack.setCurrentWidget(self.countdown_page)
        elif not recite:
            self._veil_visible = False
            self._veil_custom = False
            self.stage_stack.setCurrentIndex(0)
        else:
            if not self._veil_custom:
                self._veil_visible = bool(self.ui_prefs.get("recite_veil", True))
            self.stage_stack.setCurrentIndex(1 if self._veil_visible else 0)
            self.veil_toggle_btn.setText("显示稿件" if self._veil_visible else "遮住稿件")
        self.demo_frame.setVisible(demo)
        self.threshold_label.setText(f"阈值 {float(self.config.get('threshold') or 2.0):.1f}s")
        self.overall_label.setText(
            f"答辩进度 {int(round(float((self.session.get('align') or {}).get('overall_progress') or 0.0) * 100))}%"
            if defense else
            f"{'背诵' if recite else '整体'}进度 {int(round(float((self.session.get('align') or {}).get('overall_progress') or 0.0) * 100))}%"
        )
        self._update_dock_gauge()

    def toggle_veil(self) -> None:
        self._veil_visible = not self._veil_visible
        self._veil_custom = True
        self._apply_scene_visuals()
        self._render_stage()

    # ------------------------------------------------------------------ 设置/快捷键弹窗
    def _guard_no_modal(self) -> bool:
        return QApplication.activeModalWidget() is not None

    def open_settings(self) -> None:
        if self._guard_no_modal():
            return
        health = dict(self.health)
        health["script_language"] = (self.script or {}).get("language") or health.get("script_language") or "zh"
        health["brain_status"] = dict(self.session.get("brain_status") or {})
        dialog = SettingsDialog(self.api, self.config, self.ui_prefs, health, self.player, self.layout, self)
        dialog.configChanged.connect(self._apply_config_patch)
        dialog.uiChanged.connect(self._apply_ui_patch)
        dialog.wsAction.connect(self._handle_settings_ws_action)
        dialog.notify.connect(self.show_toast)
        dialog.speakerProfileChanged.connect(self._refresh_health_after_profile)
        dialog.exec_()
        # 关闭设置弹窗后兜底再同步一次服务端配置与本地持久化，确保所有刚改完的参数 100% 生效
        self._save_settings()
        self._apply_player_options()
        if self.connected:
            self.ws.send_json({"type": "config", "config": self._pick_server_config()})
        self._apply_scene_visuals()
        self._render_speaker_chip()
        self._render_stage()
        self._render_whisper()
        self._update_controls()

    def _handle_settings_ws_action(self, payload: dict[str, Any]) -> None:
        if not self.connected:
            self.show_toast("本地服务未连接，操作未发送", "error")
            return
        action = payload.get("type")
        if action == "speaker_remember":
            if self.ws.send_json(payload):
                self.show_toast("正在重新记住你的声音，继续读约 2 秒即可", "ok")
        elif action == "speaker_reset":
            if self.ws.send_json(payload):
                use_saved = bool(payload.get("use_saved_profile", True))
                self.show_toast("已请求按预录声纹重置" if use_saved else "已请求重置本场声纹", "ok")

    def _refresh_health_after_profile(self) -> None:
        def _ok(payload: dict[str, Any]) -> None:
            self.health = dict(payload or self.health)
            self.health["script_language"] = (self.script or {}).get("language") or self.health.get("script_language") or "zh"
            self._refresh_health_derived()

        self._run(lambda: self.api.health(), _ok, lambda _m: None)

    def open_shortcuts(self) -> None:
        if self._guard_no_modal():
            return
        ShortcutsDialog(self).exec_()

    def _focus_script_combo(self) -> None:
        if self.script_combo.isEnabled():
            self.script_combo.setFocus()
            self.script_combo.showPopup()

    def _on_escape(self) -> None:
        if self._cancel_countdown():
            return
        if self._fullscreen:
            self.toggle_fullscreen()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self._fullscreen = False
        else:
            self.showFullScreen()
            self._fullscreen = True
        self.fullscreen_btn.setText("退出全屏（F）" if self._fullscreen else "全屏（F）")

    # ------------------------------------------------------------------ 背诵评分状态管理
    def _reset_recite_score_round(self) -> None:
        self._round_started_at = None
        self._recite_score_state = {"status": "idle", "report": None, "history": [], "message": ""}

    def _sync_active_summary_dialog(self) -> None:
        dlg = self._active_summary_dialog
        if dlg is None:
            return
        st = self._recite_score_state or {}
        try:
            dlg.apply_recite_score(
                str(st.get("status") or "pending"),
                report=st.get("report"),
                history=st.get("history") or [],
                message=str(st.get("message") or ""),
                eval_mode=str(self.config.get("recite_eval_mode") or "key_points"),
            )
        except Exception:
            pass

    def _handle_recite_score_ws(self, msg: dict[str, Any]) -> None:
        if str(self.config.get("scene_mode") or "") != "recite":
            return
        msg_round = msg.get("started_at")
        if msg_round is None and isinstance(msg.get("report"), dict):
            msg_round = msg["report"].get("started_at")
        if msg_round is not None and self._round_started_at is not None:
            try:
                if abs(float(msg_round) - float(self._round_started_at)) > 1e-4:
                    return  # 上一轮迟到推送，忽略
            except (TypeError, ValueError):
                pass
        if msg_round is not None and self._round_started_at is None:
            try:
                self._round_started_at = float(msg_round)
            except (TypeError, ValueError):
                pass
        status = str(msg.get("status") or "")
        if status == "done" and isinstance(msg.get("report"), dict):
            self._recite_score_state = {
                "status": "done", "report": msg.get("report"),
                "history": msg.get("history") or [], "message": "",
            }
        elif status == "pending":
            cur = dict(self._recite_score_state or {})
            cur.update({"status": "pending", "message": ""})
            self._recite_score_state = cur
        elif status == "error":
            cur = dict(self._recite_score_state or {})
            if not cur.get("report"):
                cur["status"] = "error"
            cur["message"] = str(msg.get("message") or "评分任务异常")
            self._recite_score_state = cur
        self._sync_active_summary_dialog()

    def _poll_recite_score_once(self) -> None:
        st = self._recite_score_state or {}
        if st.get("status") == "done" and st.get("report"):
            return
        sid = str(self._session_id or self.session.get("session_id") or "")
        if not sid or self._closing:
            return
        rstart = self._round_started_at
        if getattr(self, "_recite_poll_busy", False):
            return
        self._recite_poll_busy = True

        def _done(res: Any) -> None:
            self._recite_poll_busy = False
            if not isinstance(res, dict):
                return
            status = str(res.get("status") or "none")
            cur_status = str((self._recite_score_state or {}).get("status") or "idle")
            if status == "done" and isinstance(res.get("report"), dict):
                self._recite_score_state = {
                    "status": "done", "report": res.get("report"),
                    "history": res.get("history") or [], "message": "",
                }
                self._sync_active_summary_dialog()
            elif status == "pending" and cur_status != "done":
                cur = dict(self._recite_score_state or {})
                cur["status"] = "pending"
                self._recite_score_state = cur
                self._sync_active_summary_dialog()
            elif status == "none" and not getattr(self, "_recite_score_trigger_sent", False):
                # 结束后迟迟查不到任务：后台补触发一次（服务层按轮次幂等）
                self._recite_score_trigger_sent = True

                def _fire() -> None:
                    self.api.trigger_recite_score(sid, rstart, False)

                self._run(_fire, lambda _r: None, lambda _e: None)

        def _fail(_msg: str) -> None:
            self._recite_poll_busy = False

        self._run(lambda: self.api.recite_score(sid, rstart), _done, _fail)

    def _retry_recite_score(self) -> None:
        sid = str(self._session_id or self.session.get("session_id") or "")
        if not sid:
            return
        rstart = self._round_started_at
        self._recite_score_state = {"status": "pending", "report": None, "history": [], "message": ""}
        self._sync_active_summary_dialog()
        self._run(
            lambda: self.api.trigger_recite_score(sid, rstart, True),
            lambda res: self._handle_recite_score_ws(res) if isinstance(res, dict) and res.get("status") != "none" else None,
            lambda _err: self._sync_active_summary_dialog(),
        )

    def _maybe_show_summary(self, force: bool = False) -> None:
        if self._summarizing or self._closing:
            return
        # 答辩录音进行中：汇报阶段与问答阶段均不弹出演讲总结框，由答辩弹窗呈现纪要与复盘
        if self._defense_attached or (self._defense_dialog is not None and self._defense_dialog.is_recording):
            return
        if str(self.config.get("scene_mode") or "") == "defense":
            return
        if not force and self._auto_summary_shown:
            return
        if not self.session.get("started") or not self.session.get("finished"):
            if not force:
                return
        self._auto_summary_shown = True
        self._summarizing = True
        stats = dict(self.session.get("stats") or {})
        title = str((self.script or {}).get("title") or "未命名稿件")
        scene_mode = str(self.config.get("scene_mode") or "speech")

        def _show() -> None:
            self._summarizing = False
            if self._closing:
                return
            self._recite_score_trigger_sent = False
            dialog = SummaryDialog(stats, title, scene_mode, self)
            self._active_summary_dialog = dialog
            poll_timer = QTimer(self)
            poll_timer.setInterval(2000)
            if scene_mode == "recite":
                dialog.set_retry_handler(self._retry_recite_score)
                self._sync_active_summary_dialog()
                poll_timer.timeout.connect(self._poll_recite_score_once)
                poll_timer.start()
            try:
                dialog.exec_()
            finally:
                poll_timer.stop()
                poll_timer.deleteLater()
                self._active_summary_dialog = None
            if dialog.restart_requested:
                self._start_fresh_session()

        QTimer.singleShot(180, _show)

    # ------------------------------------------------------------------ 渲染
    def _empty_session(self, script: dict[str, Any]) -> dict[str, Any]:
        cues = script.get("cues") or []
        return {
            "started": False,
            "paused": False,
            "voice_standby": False,
            "holding": False,
            "finished": False,
            "scene_mode": self.config.get("scene_mode") if hasattr(self, "config") else "speech",
            "language": script.get("language") or "zh",
            "align": {
                "pos": 0, "cue_index": 0, "cue_offset": 0, "cue_progress": 0.0,
                "overall_progress": 0.0, "total_chars": script.get("total_chars") or 0,
            },
            "heard": "",
            "partial": "",
            "last_whisper": None,
            "whisper_pending": False,
            "speaker": {"enabled": bool(self.config.get("speaker_enabled", True)) if hasattr(self, "config") else True,
                        "status": "idle", "enrolled": False},
            "events": [],
            "stats": {},
            "stall_seconds": 0.0,
        }

    def _render_stage(self, scroll: bool = False) -> None:
        self._apply_scene_visuals()
        recite = self.config.get("scene_mode") == "recite"
        if recite and self._veil_visible:
            self.stage_stack.setCurrentIndex(1)
        else:
            self.stage_stack.setCurrentIndex(0)
        align = self.session.get("align") or {}
        pos = int(align.get("pos") or 0)
        total_chars = int(align.get("total_chars") or (self.script or {}).get("total_chars") or 0)
        cue_index = int(align.get("cue_index") or 0)
        if self.cues:
            cue_index = max(0, min(len(self.cues) - 1, cue_index))
        st_snap = self.session.get("self_test") if isinstance(self.session.get("self_test"), dict) else None
        st_active = bool(st_snap and st_snap.get("enabled") and not recite)
        st_items = (st_snap.get("items") or []) if st_active else []
        current_item: Optional[CueItem] = None
        for idx, item in enumerate(self.cue_items):
            if not hasattr(item, "_orig_cue_text"):
                item._orig_cue_text = str(item.cue.get("text") or "")
            c = self.cues[idx]
            c_start = int(c.get("char_start") or 0)
            c_end = int(c.get("char_end") or 0)
            if st_active and idx < len(st_items):
                item.cue = dict(c, text=str(st_items[idx].get("outline") or "（论点大纲）"))
            else:
                item.cue = dict(c, text=item._orig_cue_text)
            if st_active:
                done_st = bool(st_items[idx].get("is_done")) if idx < len(st_items) else False
                if done_st:
                    item.set_cue_state("done", 0)
                elif idx == cue_index:
                    item.set_cue_state("current", 0)
                    current_item = item
                else:
                    item.set_cue_state("todo", 0)
            elif pos >= c_end and (pos > c_start or total_chars > 0):
                item.set_cue_state("done", 0)
            elif idx == cue_index and pos < c_end:
                consumed = max(0, int(align.get("cue_offset") or (pos - c_start)))
                item.set_cue_state("current", consumed)
                current_item = item
            else:
                item.set_cue_state("todo", 0)
        self._last_cue_index = cue_index
        self._render_stage_center(cue_index, pos)
        self._render_stage_hint()
        if current_item is not None and (scroll or self._current_cue_scrolled != cue_index):
            self._current_cue_scrolled = cue_index
            QTimer.singleShot(0, lambda item=current_item: self._scroll_to_cue(item))

    def _render_stage_center(self, cue_index: int, pos: int) -> None:
        recite = self.config.get("scene_mode") == "recite"
        st_snap = self.session.get("self_test") if isinstance(self.session.get("self_test"), dict) else None
        st_items = (st_snap.get("items") or []) if (st_snap and st_snap.get("enabled") and not recite) else []
        if st_items and self.cues:
            ci = max(0, min(len(st_items) - 1, int(cue_index or 0)))
            prev_o = f"上一论点：{st_items[ci - 1].get('outline')}" if ci > 0 else "脱稿自测已开始 · 请凭记忆讲出当前论点"
            cur_o = str(st_items[ci].get("outline") or "")
            next_o = f"下一论点：{st_items[ci + 1].get('outline')}" if ci + 1 < len(st_items) else "这是最后一个论点，讲完后自动进入复盘。"
            cov = float(st_snap.get("slot_coverage") or 0.0)
            self.stage_prev_text.setText(prev_o)
            self.stage_cur_text.setText(
                f'<span style="color:#1f1b16; font-weight:700;">{html.escape(cur_o)}</span>'
            )
            self.stage_cur_count.setText(
                f"脱稿自测遮稿 · 论点槽位覆盖 {st_snap.get('covered_slots', 0)}/{st_snap.get('total_slots', 0)}（{int(round(cov * 100))}%）· 开口接话立即停耳语"
            )
            self.stage_next_text.setText(next_o)
            return
        if not self.cues:
            self.stage_prev_text.setText("这是开场第一句，从你开口的那刻开始跟读。")
            self.stage_cur_text.setText("选择稿本后，这里会显示当前要讲的句子。")
            self.stage_next_text.setText("")
            self.stage_cur_count.setText(f"已{'背' if recite else '讲'} 0 / 0 字")
            return
        cues = self.cues
        ci = max(0, min(len(cues) - 1, int(cue_index or 0)))
        cur = cues[ci]
        prev_c = cues[ci - 1] if ci > 0 else None
        next_c = cues[ci + 1] if ci + 1 < len(cues) else None
        self.stage_prev_text.setText(str(prev_c.get("text") or "") if prev_c else "这是开场第一句，从你开口的那刻开始跟读。")
        text = str(cur.get("text") or "")
        norm = str(cur.get("norm") or "")
        norm_len = len(norm) if norm else len(re.sub(r"\s+", "", text))
        align = self.session.get("align") or {}
        try:
            consumed = int(align.get("cue_offset") or 0)
        except (TypeError, ValueError):
            consumed = 0
        if consumed <= 0 and ci == int(align.get("cue_index") or 0):
            try:
                consumed = max(0, int(pos) - int(cur.get("char_start") or 0))
            except (TypeError, ValueError):
                consumed = 0
        consumed = max(0, min(norm_len, consumed))
        self.stage_cur_count.setText(f"已{'背' if recite else '讲'} {consumed} / {norm_len} 字")
        cut = _spoken_raw_prefix_len(text, consumed) if consumed > 0 else 0
        cut = max(0, min(len(text), cut))
        active_idx = cut
        while active_idx < len(text) and text[active_idx].isspace():
            active_idx += 1
        prefix = html.escape(text[:cut])
        active = html.escape(text[active_idx:active_idx + 1]) if active_idx < len(text) else ""
        rest = html.escape(text[active_idx + 1:]) if active_idx < len(text) else ""
        parts: list[str] = []
        if prefix:
            parts.append(f'<span style="color:#b3ac9c; font-weight:400;">{prefix}</span>')
        if active:
            parts.append(
                f'<span style="color:#b64923; font-weight:700; background-color:#fbe7db;">{active}</span>'
            )
        if rest:
            parts.append(f'<span style="color:#1f1b16; font-weight:700;">{rest}</span>')
        parts.append('<span style="color:#d76038; font-weight:700;">▍</span>')
        self.stage_cur_text.setText("".join(parts))
        if next_c is not None:
            self.stage_next_text.setText(str(next_c.get("text") or ""))
        else:
            self.stage_next_text.setText(
                "背完当前这句，本次背诵就完成了。" if recite else "讲完当前这句，本次提词就完成了。"
            )

    def _render_stage_hint(self) -> None:
        s = self.session
        recite = self.config.get("scene_mode") == "recite"
        recite_active_reminder = recite and self.config.get("recite_reminder_mode") == "active"
        started = bool(s.get("started"))
        finished = bool(s.get("finished"))
        paused = bool(s.get("paused"))
        holding = bool(s.get("holding"))
        status = str(self.tick.get("status") or "tracking")
        live = False
        if not self.connected:
            hint = "正在连接本地服务…"
        elif not started:
            hint = "准备就绪"
        elif finished:
            hint = "本场已结束"
        elif paused:
            hint = "已暂停背诵，可以放心休息" if recite else "已暂停：评委提问时可以放心聊"
        elif holding:
            hint = "你自己按了停一下，不会被提示"
        elif s.get("whisper_pending") or status == "thinking":
            hint = "正在准备背诵提示…" if recite else "正在组织下一句"
            live = True
        elif status == "stalling":
            if recite_active_reminder:
                hint = "主动提醒模式：忘记时说「小爱同学，提醒」"
            else:
                hint = "卡住了？正在数停顿，马上给你一点提示…" if recite else "没听到新词，正在数卡顿时长…"
            live = True
        elif status == "adjusting":
            hint = "识别到你在换说法，先不打扰"
            live = True
        elif status == "whispering" or s.get("last_whisper"):
            hint = "耳语已送达，顺着引子往下接" if recite else "耳语已送达，等你接上"
            live = True
        elif recite_active_reminder:
            hint = "主动提醒待命 · 忘记时说「小爱同学，提醒」"
            live = True
        else:
            hint = "正在听你背 · 记住的部分自动跟上" if recite else "正在聆听 · 没有卡顿，耳语不出声"
            live = True
        self.stage_live_hint.setText("● " + hint)
        set_style_property(self.stage_live_hint, "live", "true" if live else "false")
        if not started:
            if recite:
                tip = (
                    "遮好稿件，点「开始背诵」；忘记时说「小爱同学，提醒」，不会自动打断。"
                    if recite_active_reminder
                    else "遮好稿件，点「开始背诵」；忘记时不用翻书，停住就会轻声提醒。"
                )
            else:
                tip = "戴好耳机，点「开始提词」；不用盯着屏幕，正常讲就好。"
        else:
            if recite:
                tip = (
                    "按记忆往下背；不会自动提醒，忘记时说「小爱同学，提醒」看接下来未背部分。"
                    if recite_active_reminder
                    else "按记忆往下背；停住超过阈值，耳朵里会按「首字引子 → 完整句」提醒"
                )
            else:
                tip = "听到新词就继续跟读；超过阈值没匹配到，耳朵里才会轻轻补一句"
        self.stage_foot_tip.setText(tip)

    def _scroll_to_cue(self, item: CueItem) -> None:
        try:
            if not self.cue_scroll.isVisible():
                return
            y = item.mapTo(self.cue_host, QPoint(0, 0)).y()
            bar = self.cue_scroll.verticalScrollBar()
            bar.setValue(max(0, y - 64))
        except Exception:
            pass

    def _update_progress(self) -> None:
        align = self.session.get("align") or {}
        total = len(self.cues)
        ci = max(0, min(max(0, total - 1), int(align.get("cue_index") or 0))) if total else 0
        pct = float(align.get("overall_progress") or 0.0) * 100.0
        pct_i = max(0, min(100, int(round(pct))))
        recite = self.config.get("scene_mode") == "recite"
        self.progress_label.setText(
            f'<span style="font-size:{self._font_px(23)}px; font-weight:800; color:#1f1b16;">{ci + 1:02d}</span>'
            f'<span style="font-size:{self._font_px(11)}px; color:#7b7164;"> / {max(1, total)} 句 · {pct_i}%</span>'
        )
        self.progress_bar.setValue(int(round(max(0.0, min(1.0, pct / 100.0)) * 1000)))
        self.overall_label.setText(f"{'背诵' if recite else '整体'}进度 {pct_i}%")
        if hasattr(self, "cue_badge"):
            self.cue_badge.setText(f"{pct_i}%")
        elapsed = float(self.tick.get("elapsed_seconds") or 0.0)
        if self.session.get("finished"):
            elapsed = float((self.session.get("stats") or {}).get("duration_seconds") or elapsed)
        self.elapsed_label.setText(_fmt_clock(elapsed))
        self._update_dock_gauge()
        self._render_stage_hint()

    def _update_dock_gauge(self) -> None:
        if not hasattr(self, "stall_label"):
            return
        s = self.session
        threshold = max(0.5, float(self.config.get("threshold") or 2.0))
        started = bool(s.get("started"))
        finished = bool(s.get("finished"))
        paused = bool(s.get("paused"))
        active = started and not paused and not finished
        active_recite_reminder = (
            self.config.get("scene_mode") == "recite"
            and self.config.get("recite_reminder_mode") == "active"
        )
        try:
            raw = float(self.tick.get("stall_seconds") or 0.0)
        except (TypeError, ValueError):
            raw = 0.0
        stall = raw if (active and not s.get("holding")) else 0.0
        if active_recite_reminder:
            ratio = 0.0
            hot = False
            warm = False
            level = "idle"
        else:
            ratio = max(0.0, min(1.0, stall / threshold))
            hot = ratio >= 0.98
            warm = ratio >= 0.55 and not hot
            level = "hot" if hot else ("warm" if warm else "idle")
        self.stall_label.setText(f"{stall:.1f}")
        self.stall_bar.setValue(int(round(ratio * 1000)))
        if active_recite_reminder:
            state = "主动提醒待命" if active else ("本场已结束" if (started and finished) else "待机")
        elif not active:
            state = "本场已结束" if (started and finished) else "待机"
        elif s.get("holding"):
            state = "手动停一下"
        elif hot:
            state = "正在准备提醒" if self.config.get("scene_mode") == "recite" else "已触发耳语"
        elif warm:
            state = "快到了"
        else:
            state = "闭麦监听"
        self.gauge_state_label.setText(state)
        for widget, prop, val in (
            (getattr(self, "dock_gauge", None), "state", level),
            (self.gauge_state_label, "state", level),
            (self.stall_bar, "level", level),
        ):
            if widget is not None and widget.property(prop) != val:
                set_style_property(widget, prop, val)
        self.threshold_label.setText("仅语音提醒" if active_recite_reminder else f"阈值 {threshold:.1f}s")
        slider = getattr(self, "threshold_slider", None)
        if slider is not None:
            slider.setEnabled(not active_recite_reminder)
            slider.setToolTip("主动提醒模式下不按停顿自动触发；说「小爱同学，提醒」获取提示" if active_recite_reminder else "拖动调整卡顿触发阈值（也可按 [ / ]）")
            if not slider.isSliderDown():
                slider.blockSignals(True)
                slider.setValue(int(round(threshold * 10)))
                slider.blockSignals(False)

    def _on_threshold_slider(self, value: int) -> None:
        new = round(max(1.0, min(4.0, float(value) / 10.0)), 1)
        current = float(self.config.get("threshold") or 2.0)
        if abs(new - current) < 1e-6:
            return
        self._apply_config_patch({"threshold": new})

    def _seek_cue(self, cue_index: int) -> None:
        if not self.cues or not self.connected:
            return
        if not self.session.get("started") or self.session.get("finished"):
            return
        idx = max(0, min(len(self.cues) - 1, int(cue_index)))
        self.player.stop()
        self._whisper_generation += 1
        self.resume_info = None
        self.session["last_whisper"] = None
        if self.ws.send_json({"type": "seek", "cue": idx}):
            self.show_toast(f"已定位到第 {idx + 1} 句", "info")

    def _update_controls(self) -> None:
        s = self.session
        started = bool(s.get("started"))
        paused = bool(s.get("paused"))
        finished = bool(s.get("finished"))
        holding = bool(s.get("holding"))
        active = started and not finished and not paused
        loaded = self.script is not None
        demo = bool(self.ui_prefs.get("demo_mode"))

        # 主按钮
        mode = self.config.get("scene_mode") or "speech"
        recite = mode == "recite"
        defense = mode == "defense"
        if self._countdown_left > 0:
            primary_text = f"准备开讲 · {self._countdown_left} 秒"
            primary_enabled = False
        elif not loaded:
            primary_text = "选择稿件开始"
            primary_enabled = True
        elif not started or finished:
            if finished:
                if defense:
                    primary_text = "汇报已结束，进入答辩中…"
                    primary_enabled = False
                else:
                    primary_text = "再背一次（空格）" if recite else "再讲一遍（空格）"
                    primary_enabled = True
            else:
                primary_text = "开始答辩（空格）" if defense else ("开始背诵（空格）" if recite else "开始提词（空格）")
                primary_enabled = True
        elif defense:
            primary_text = "结束汇报 · 进入答辩（空格）"
            primary_enabled = True
        elif paused:
            primary_text = "继续背诵（空格）" if recite else "继续提词（空格）"
            primary_enabled = True
        else:
            primary_text = "暂停（空格）"
            primary_enabled = True
        self.primary_btn.setText(primary_text)
        self.primary_btn.setEnabled(primary_enabled and not self._requesting_mic)
        self.primary_btn.setProperty("variant", "primary" if (defense and (not started or finished)) or not (started and not paused and not finished) else "dark")
        style = self.primary_btn.style()
        if style is not None:
            style.unpolish(self.primary_btn)
            style.polish(self.primary_btn)

        can_control = bool(started and not finished and self._session_active())
        for btn in (self.prev_btn, self.skip_btn, self.restart_btn, self.finish_btn):
            btn.setEnabled(can_control)
        self.hold_btn.setEnabled(can_control and not paused)
        self.hold_btn.setText("恢复跟随\nH" if holding else "停一下\nH")
        set_style_property(self.hold_btn, "active", "true" if holding else "false")
        self.replay_btn.setEnabled(bool(s.get("last_whisper")))
        if self.player.playing:
            self.replay_btn.setEnabled(True)
        self.mute_btn.setEnabled(True)
        self.mute_btn.setText("取消静音\nM" if self._muted else "静音\nM")
        self.whisper_play_btn.setEnabled(bool(s.get("last_whisper")))
        self.stop_audio_btn.setEnabled(self.player.playing)

        # 演示条按钮
        demo_active = bool(demo and self._session_active() and active)
        for btn in (self.demo_speak_btn, self.demo_jump_btn, self.demo_para_btn,
                    self.voice_hint_btn, self.voice_restart_all_btn, self.voice_seek_btn, self.voice_pause_btn):
            btn.setEnabled(demo_active)
        self.voice_resume_btn.setEnabled(bool(demo and started and not finished and paused))
        self.demo_frame.setVisible(demo)

        self.media_keys.set_enabled(bool(self.connected and started and not finished))

        self._update_script_buttons()
        self._set_status_from_state()
        self._render_stage_hint()

    def _set_status_from_state(self) -> None:
        s = self.session
        if self._countdown_left > 0:
            self._set_pill(self.status_pill, f"准备开讲 · {self._countdown_left} 秒", "warm")
            return
        if self._requesting_mic:
            self._set_pill(self.status_pill, "正在开启麦克风…", "warm")
            return
        if not self.connected:
            text = str(self.conn_label.text() or "连接中…")
            self._set_pill(self.status_pill, "正在连接本地服务…" if "加载" not in text and "连接中" in text else text, "warn")
            return
        if s.get("started"):
            if s.get("finished"):
                self._set_pill(self.status_pill, "背诵完成" if self.config.get("scene_mode") == "recite" else "演讲完成", "ok")
            elif s.get("paused"):
                if s.get("voice_standby"):
                    self._set_pill(self.status_pill, "小爱待机中 · 说「继续」恢复", "warn")
                else:
                    self._set_pill(self.status_pill, "已暂停耳语", "idle")
            elif s.get("holding"):
                self._set_pill(self.status_pill, "我自己停一下", "warm")
            else:
                status = str(self.tick.get("status") or "tracking")
                if self.session.get("whisper_pending") or status == "thinking":
                    self._set_pill(self.status_pill, "正在组织提词", "warm")
                else:
                    text, tone = STATUS_META.get(status, ("正在聆听", "ok"))
                    self._set_pill(self.status_pill, text, tone)
        else:
            if self.ui_prefs.get("demo_mode"):
                self._set_pill(self.status_pill, "演示模式 · 准备就绪", "idle")
            elif self.script is None:
                self._set_pill(self.status_pill, "正在加载稿本…", "warm")
            else:
                self._set_pill(self.status_pill, "准备就绪", "idle")

    def _render_heard(self) -> None:
        heard = str(self.session.get("heard") or "").strip()
        partial = str(self.session.get("partial") or "").strip()
        self.heard_text.setText(heard or "还没有听到你说话。")
        self.partial_text.setText(f"识别中：{partial}" if partial else "")
        self._set_mic_hint()

    def _set_mic_hint(self) -> None:
        s = self.session
        if self.ui_prefs.get("demo_mode"):
            self.mic_hint.setText("演示模式 · 不读取麦克风，使用下方「演示注入」模拟讲述")
        elif s.get("voice_standby") and (not s.get("started") or s.get("finished")):
            self.mic_hint.setText("小爱待机监听中 · 直接说「小爱同学，开始背诵」或「从第二段开始背」")
        elif self.mic.running:
            self.mic_hint.setText(
                f"正在采集 · {self.mic.device_name or '系统默认麦克风'} · 16kHz 单声道 · 每 40ms 上传一块"
            )
        elif s.get("started") and s.get("paused") and s.get("voice_standby"):
            self.mic_hint.setText("语音待机 · 说「小爱同学，继续」或「小爱同学，重新开始」恢复")
        elif s.get("started") and not s.get("finished") and s.get("paused"):
            self.mic_hint.setText("麦克风已暂停（按空格或点「继续」恢复）")
        elif s.get("finished"):
            self.mic_hint.setText("本次提词已结束，麦克风已关闭")
        else:
            self.mic_hint.setText("麦克风待命，点击「开始提词」后开启")

    def _render_whisper(self) -> None:
        s = self.session
        w = s.get("last_whisper")
        started = bool(s.get("started"))
        finished = bool(s.get("finished"))
        paused = bool(s.get("paused"))
        pending = bool(s.get("whisper_pending"))
        playing = bool(self.player.playing and w and self.player.current_id == str(w.get("id") or ""))

        if not started:
            badge, tone = "待机", "idle"
        elif finished:
            badge, tone = "已收起", "idle"
        elif pending:
            badge, tone = "正在组织…", "warm"
        elif w:
            if playing:
                badge, tone = "正在播放", "fire"
            elif not self.ui_prefs.get("auto_whisper", True):
                badge, tone = "文字提示", "fire"
            else:
                badge, tone = "已送达", "fire"
        elif paused:
            badge, tone = "已暂停", "idle"
        elif self.resume_info:
            badge, tone = "已收起", "idle"
        else:
            badge, tone = "安静监听中", "ok"
        self._set_pill(self.whisper_badge, badge, tone)

        self.whisper_meta.setVisible(bool(w))
        if w:
            mode = str(w.get("scene_mode") or self.config.get("scene_mode") or "speech")
            ci = int(w.get("cue_index") if w.get("cue_index") is not None else (w.get("trigger_cue_index") or 0))
            if mode == "recite":
                provider = f"背诵提示 · {w.get('recite_label') or '原句直提'}"
                if w.get("recite_attempt"):
                    provider += f" · 第 {w.get('recite_attempt')}/{w.get('recite_max_attempts') or 3} 次"
            elif w.get("provider") == "script" or not w.get("provider"):
                provider = {
                    "fixed": "固定字数直提",
                    "next_words": "接下来 N 词直提",
                    "word_by_word": "逐词提示",
                    "adaptive": "语速自适应直提",
                }.get(str(w.get("hint_mode") or self.config.get("hint_mode") or ""), "原句直提")
            elif w.get("provider") == "llm-condensed":
                provider = "关键词精炼提词"
            elif w.get("provider") == "brain":
                provider = f"提词大脑 · {w.get('brain_label') or '搭档提示'}"
            elif w.get("provider") == "llm":
                provider = "Qwen 智能提句"
            else:
                provider = "原句兜底"
            if w.get("is_repeat"):
                provider = "再提醒 · " + provider
            self.whisper_meta.setText(f"第 {ci + 1} 句 · {provider}")
            self.whisper_text.setStyleSheet(
                f"font-size: {self._font_px(19)}px; font-weight: 700; color: #fff8ee; background: transparent;"
            )
            self.whisper_text.setText(str(w.get("text") or ""))
            sub_parts = []
            if w.get("stall_seconds") is not None:
                sub_parts.append(f"停顿 {float(w.get('stall_seconds') or 0):.1f} 秒")
            if w.get("decision_ms") is not None:
                sub_parts.append(f"判定 {int(w.get('decision_ms') or 0)} ms")
            if w.get("compute_ms") is not None:
                sub_parts.append(f"生成 {int(w.get('compute_ms') or 0)} ms")
            if playing:
                sub_parts.append("正在播放")
            elif w.get("audio_url") or w.get("audio_key"):
                sub_parts.append("重播按 P")
            else:
                sub_parts.append("无可用音频")
            if w.get("provider") == "brain" and w.get("brain_note"):
                base_sub = " · ".join(sub_parts[:2])
                self.whisper_sub.setText(str(w["brain_note"]) + (f"  ·  {base_sub}" if base_sub else ""))
                self.whisper_sub.setToolTip(str(w.get("brain_note")))
            else:
                self.whisper_sub.setText(" · ".join(sub_parts) if sub_parts else "耳语已送达")
                self.whisper_sub.setToolTip("")
        else:
            self.whisper_meta.setText("")
            if pending:
                text = "正在组织下一句提示…"
                style = f"font-size: {self._font_px(16)}px; font-weight: 600; color: #f2c36b; background: transparent;"
                sub = "正在从原稿或本地模型生成简短提示，请稍候。"
            elif not started:
                text = "准备好后点击「开始提词」。\n平时保持安静，只有卡顿才在耳机里轻声提醒下一句。"
                style = f"font-size: {self._font_px(16)}px; font-weight: 600; color: #e7dfd0; background: transparent;"
                sub = "耳语只占据你的耳朵，不打断眼神和现场交流。"
            elif finished:
                text = "本次提词已结束。"
                style = f"font-size: {self._font_px(17)}px; font-weight: 600; color: #e7dfd0; background: transparent;"
                sub = "最后一句已经背完，耳语自动收起。" if self.config.get("scene_mode") == "recite" else "稿子的最后一句已经讲完，耳语自动收起。"
            elif paused:
                text = "已暂停监听。"
                style = f"font-size: {self._font_px(17)}px; font-weight: 600; color: #e7dfd0; background: transparent;"
                sub = "小爱待机中，说「小爱同学，继续」即可恢复。" if s.get("voice_standby") else "按空格或点「继续」恢复监听。"
            elif self.resume_info:
                text = "耳语已收起。"
                style = f"font-size: {self._font_px(17)}px; font-weight: 600; color: #e7dfd0; background: transparent;"
                resumed = self.resume_info.get("resumed_after_ms")
                total_stall = self.resume_info.get("total_stall_ms")
                sub = "你重新开口的那一刻，耳语自动收起，不抢话。"
                if total_stall is not None:
                    sub = f"上次停顿 {float(total_stall) / 1000.0:.1f} 秒，重新开口后 {float(resumed or 0) / 1000.0:.1f} 秒收起。"
            else:
                text = "安静监听中。"
                style = f"font-size: {self._font_px(17)}px; font-weight: 600; color: #a8d3b8; background: transparent;"
                if self.config.get("scene_mode") == "recite":
                    sub = "卡顿时会按「3 字 → 8 字 → 完整句子」递进提示，最多 3 次。"
                else:
                    hm = str(self.config.get("hint_mode") or "resume_stop")
                    label = next((m[1] for m in HINT_MODES if m[0] == hm), "随讲停止")
                    sub = f"当前提示策略：{label} · 停顿超过 {float(self.config.get('threshold') or 2.0):.1f} 秒触发。"
            self.whisper_text.setStyleSheet(style)
            self.whisper_text.setText(text)
            self.whisper_sub.setText(sub)
        has_w = bool(w)
        self.whisper_play_btn.setEnabled(has_w)
        self.stop_audio_btn.setEnabled(self.player.playing)

    @staticmethod
    def _event_tone(kind: Any) -> str:
        k = str(kind or "")
        if k == "whisper":
            return "fire"
        if k in ("resume", "finish", "unhold"):
            return "ok"
        if k in ("skip", "restart", "seek", "command", "hold"):
            return "warm"
        return "gray"

    def _render_events(self) -> None:
        events = [e for e in (self.session.get("events") or []) if isinstance(e, dict)]
        sig = tuple(e.get("id") for e in events)
        if sig == self._events_sig:
            self.events_count.setText(f"{len(events)} 条" if events else "")
            return
        self._events_sig = sig
        self.events_count.setText(f"{len(events)} 条" if events else "")
        while self.events_layout.count():
            item = self.events_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if not events:
            empty = _hint("开始后，耳语、恢复、跳稿和语音指令都会按时间记录在这里。", "SmallMuted")
            empty.setWordWrap(True)
            self.events_layout.addWidget(empty)
            self.events_layout.addStretch(1)
            return
        for ev in events[:16]:
            try:
                t = time.strftime("%H:%M:%S", time.localtime(float(ev.get("t") or 0) / 1000.0))
            except Exception:
                t = "--:--:--"
            box = QFrame()
            box.setObjectName("EventRow")
            bl = QHBoxLayout(box)
            bl.setContentsMargins(2, 4, 2, 4)
            bl.setSpacing(7)
            dot = QLabel("●")
            dot.setObjectName("EventDot")
            dot.setProperty("tone", self._event_tone(ev.get("kind")))
            dot.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
            dot.setFixedWidth(10)
            bl.addWidget(dot)
            copy = QVBoxLayout()
            copy.setSpacing(1)
            title = QLabel(str(ev.get("title") or "动态"))
            title.setObjectName("EventTitle")
            title.setWordWrap(True)
            copy.addWidget(title)
            detail = str(ev.get("detail") or "").strip()
            if detail:
                dlabel = QLabel(detail)
                dlabel.setObjectName("EventDetail")
                dlabel.setWordWrap(True)
                copy.addWidget(dlabel)
            bl.addLayout(copy, 1)
            tlabel = QLabel(t)
            tlabel.setObjectName("EventTime")
            tlabel.setAlignment(Qt.AlignTop | Qt.AlignRight)
            bl.addWidget(tlabel)
            self.events_layout.addWidget(box)
        self.events_layout.addStretch(1)
        self.events_scroll.verticalScrollBar().setValue(0)

    def _render_metrics(self) -> None:
        stats = self.session.get("stats") or {}
        perf = self.tick.get("perf") or {}

        def pick(key: str) -> Any:
            if key in perf and perf.get(key) is not None:
                return perf.get(key)
            return stats.get(key)

        for key, _caption, last_key, avg_key in getattr(self, "_perf_keys", []):
            self.metric_labels[key].setText(_fmt_ms(pick(last_key)))
            avg_val = stats.get(avg_key)
            if avg_val is None:
                avg_val = perf.get(avg_key)
            try:
                self.metric_avg_labels[key].setText(f"均 {int(round(float(avg_val)))}" if avg_val is not None else "")
            except (TypeError, ValueError):
                self.metric_avg_labels[key].setText("")
        cpu = pick("cpu_percent")
        try:
            cpu_text = f"{float(cpu):.0f}%" if cpu is not None else "—"
        except (TypeError, ValueError):
            cpu_text = "—"
        self.metric_labels["cpu"].setText(cpu_text)
        alt = int(pick("alt_decodes") or 0)
        phon = int(pick("phonetic_matches") or 0)
        borderline = int(pick("speaker_borderline") or 0)
        alt_text = f"双引擎备路解码 {alt} 次 · 音素推进 {phon} 次"
        if borderline:
            alt_text += f" · 声纹擦边放行 {borderline} 次"
        self.metric_labels["alt"].setText(alt_text)
        self.metric_labels["response"].setText(f"响应均 {_fmt_ms(stats.get('avg_response_ms'))}")
        self.metric_labels["resume"].setText(f"恢复均 {_fmt_ms(stats.get('avg_resume_ms'))}")
        whispers = int(stats.get("whisper_count") or 0)
        meta_extra = f"耳语 {whispers} 次 · 接话 {int(stats.get('resume_count') or 0)} 次"
        _bits = []
        if int(stats.get("kws_hits") or 0):
            _bits.append(f"KWS 命中 {int(stats.get('kws_hits') or 0)}")
        _sf = stats.get("stall_fusion") or {}
        if self.session.get("self_test") and _sf.get("s_stall") is not None:
            _bits.append(f"融合卡壳 {int(round(float(_sf.get('s_stall') or 0.0) * 100))}%")
        _emo_zh = (((self.session.get("self_test") or {}).get("emotion") or {}).get("latest") or {}).get("emotion_label_zh")
        if self.session.get("self_test") and _emo_zh:
            _bits.append(f"语气 {_emo_zh}(参考)")
        if _bits:
            meta_extra += " · " + " · ".join(_bits)
        self.perf_meta.setText(meta_extra)
        self.mini_chars.setText(f"{int(stats.get('asr_chars') or 0)} 字")
        self.mini_whispers.setText(f"{whispers} 次")
        self.mini_whispers.setProperty("fire", "true" if whispers > 0 else "false")
        style = self.mini_whispers.style()
        if style is not None:
            style.unpolish(self.mini_whispers)
            style.polish(self.mini_whispers)

    def _render_assistant(self) -> None:
        if self._last_assistant and self._last_assistant.get("text"):
            if self.assistant_badge.property("tone") == "idle":
                self._set_pill(self.assistant_badge, "已响应", "ok")
        self._update_progress()

    def _render_speaker_chip(self) -> None:
        speaker = self.session.get("speaker") or {}
        if not self.config.get("speaker_enabled", True):
            text = "声纹关闭"
        elif speaker.get("enabled") is False:
            text = "声纹关闭"
        elif speaker.get("available") is False:
            text = "声纹未就绪"
        elif speaker.get("status") == "rejected":
            text = "已忽略非本人声音"
        elif speaker.get("status") == "verified" or speaker.get("enrolled"):
            text = "声纹已锁定"
        else:
            text = "声纹待锁定"
        sim = speaker.get("last_similarity") if "last_similarity" in speaker else speaker.get("similarity")
        tip = "声纹门控：非讲者声音不会推进进度"
        if sim is not None:
            tip += f"（最近相似度 {float(sim):.2f}）"
        self.speaker_chip.setText(text)
        self.speaker_chip.setToolTip(tip)

    def _refresh_health_derived(self) -> None:
        models = self.health.get("models") or {}
        llm = models.get("llm") or {}
        ollama = llm.get("ollama") or {}
        mode = str(self.config.get("llm_mode") or "auto")
        if mode == "script":
            model_text = "原句直提"
        elif mode == "brain":
            st = self.session.get("brain_status") or {}
            total = int(st.get("total") or 0)
            ready = int(st.get("ready") or 0)
            if ollama.get("available"):
                model_text = f"灵魂搭档 · 本地 {ollama.get('model') or 'qwen'}" + (f"（备课 {ready}/{total}）" if st.get("running") and total else "")
            elif (llm.get("api") or {}).get("available"):
                model_text = "灵魂搭档 · 云端 API"
            else:
                model_text = "灵魂搭档 · 要点兜底"
        elif mode == "condensed":
            if ollama.get("available"):
                model_text = f"关键词提词 · 本地 {ollama.get('model') or 'qwen'}"
            elif (llm.get("api") or {}).get("available"):
                model_text = "关键词提词 · 云端 API"
            else:
                model_text = "关键词提词 · 原句保底"
        elif mode == "api":
            model_text = "云端 API"
        elif ollama.get("available"):
            model_text = f"本地 {ollama.get('model') or 'qwen'}" + (" · 预热中" if ollama.get("warming") else "")
        else:
            model_text = "原句兜底"
        self.model_chip.setText(model_text)
        self._render_speaker_chip()

    # ------------------------------------------------------------------ 工具
    def _run(self, fn, on_ok, on_err=None) -> None:
        if self._closing:
            return
        task = AsyncTask(fn, self)
        self._tasks.append(task)

        def _ok(result: Any) -> None:
            on_ok(result)

        def _fail(message: str) -> None:
            if on_err:
                on_err(message)
            else:
                self.show_toast(message, "error")

        task.succeeded.connect(_ok)
        task.failed.connect(_fail)
        task.finished.connect(lambda: self._tasks.remove(task) if task in self._tasks else None)
        task.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        try:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
        except Exception:
            pass
        self._save_settings()
        try:
            self.media_keys.stop()
        except Exception:
            pass
        try:
            self.mic.stop()
        except Exception:
            pass
        try:
            self.player.stop()
        except Exception:
            pass
        try:
            self.ws.stop()
        except Exception:
            pass
        try:
            self.api.close()
        except Exception:
            pass
        for task in list(self._tasks):
            try:
                task.wait()
            except Exception:
                pass
        super().closeEvent(event)
"""EarWhisper 原生桌面客户端主窗口（纯 PyQt5 控件，不嵌入任何 WebView）。"""
from __future__ import annotations

import ctypes
import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

from PyQt5.QtCore import QEvent, QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QIcon, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QShortcut, QSizePolicy, QSplitter, QStackedWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

from .audio import MicCapture, SoundPlayer
from .media_keys import MediaKeyListener, action_for_appcommand, WM_APPCOMMAND
from .dialogs import (
    HINT_MODES, SCENES, ScriptEditorDialog, SettingsDialog, ShortcutsDialog,
    SummaryDialog, _button, _hint, format_ms,
)
from .session_client import ApiClient, ApiError, AsyncTask, SessionClient
from .theme import ACCENT, ACCENT_DARK, DANGER, SAGE, set_style_property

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
    "speaker_enabled": True,
    "speaker_threshold": 0.36,
}

DEFAULT_UI: dict[str, Any] = {
    "auto_whisper": True,
    "demo_mode": False,
    "recite_veil": True,
    "whisper_volume": 0.85,
    "whisper_pan": "both",
    "mic_device": None,
    "output_device": None,
    "last_script_id": "",
}

HINT_MODE_IDS = [m[0] for m in HINT_MODES]
SCENE_MODE_IDS = ["speech", "recite"]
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


class CueItem(QFrame):
    """左侧提词台里的单个提示句。"""

    def __init__(self, cue: dict[str, Any], language: str = "zh", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.cue = cue
        self.language = language
        self.index = int(cue.get("index") or 0)
        self._state = "todo"
        self._sig: tuple[Any, ...] = ()
        self.setObjectName("CueItem")
        self.setProperty("state", "todo")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)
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
                f'<span style="color:#a79a89;font-weight:400;">{prefix}</span>'
                f'<span style="color:#1f1b16;font-weight:600;">{rest}</span>'
            )
        else:
            self.text_label.setTextFormat(Qt.PlainText)
            self.text_label.setText(text)


class MainWindow(QMainWindow):
    """EarWhisper 原生提词台窗口。"""

    def __init__(self, port: int, layout: dict[str, Any], health: Optional[dict[str, Any]] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.port = int(port)
        self.layout = dict(layout or {})
        self.health: dict[str, Any] = dict(health or {})
        self.api = ApiClient(self.port)
        self.data_dir = Path(self.layout.get("data_dir") or ".")
        self.settings_path = self.data_dir / "gui_settings.json"

        self.samples: list[dict[str, Any]] = []
        self.scripts: list[dict[str, Any]] = []
        self.script: Optional[dict[str, Any]] = None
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
        self._bootstrap_tries = 0

        self._load_settings()

        self.setWindowTitle("耳语提词 · 原生桌面版")
        self._set_window_icon()
        self.setMinimumSize(1180, 720)
        self._size_and_center()

        self.player = SoundPlayer(self)
        self.mic = MicCapture(self)
        self.ws = SessionClient(self.port, parent=self)
        self.media_keys = MediaKeyListener(self)
        self._last_media_key_at = 0.0

        self._build_ui()
        self._bind_audio_and_ws()
        self._build_shortcuts()
        self._apply_player_options()
        self._apply_scene_visuals()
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
        try:
            cfg["threshold"] = max(1.0, min(4.0, round(float(cfg.get("threshold")), 1)))
        except (TypeError, ValueError):
            cfg["threshold"] = 2.0
        if cfg.get("llm_mode") not in ("auto", "script", "ollama", "api"):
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
            cfg["hint_chars"] = max(4, min(30, int(round(float(cfg.get("hint_chars") or 16)))))
        except (TypeError, ValueError):
            cfg["hint_chars"] = 16
        if cfg.get("scene_mode") not in SCENE_MODE_IDS:
            cfg["scene_mode"] = "speech"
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
            self.resize(1360, 860)
            return
        avail = screen.availableGeometry()
        width = min(1480, max(1180, avail.width() - 100))
        height = min(920, max(720, avail.height() - 90))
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
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(18, 14, 18, 12)
        body_layout.setSpacing(0)
        root.addWidget(body, 1)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(10)
        body_layout.addWidget(self.splitter)
        self.splitter.addWidget(self._build_left_column())
        self.splitter.addWidget(self._build_right_column())
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([800, 430])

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

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(64)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 8, 18, 8)
        layout.setSpacing(10)

        icon_label = QLabel()
        icon_label.setFixedSize(38, 38)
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
                icon_label.setPixmap(pix.scaled(36, 36, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                break
        if pix.isNull():
            icon_label.setText("EW")
            icon_label.setAlignment(Qt.AlignCenter)
            icon_label.setStyleSheet(
                f"background:{ACCENT}; color:#fff8ef; border-radius:10px; font-weight:800; font-size:13px;"
            )
        layout.addWidget(icon_label)

        brand = QVBoxLayout()
        brand.setSpacing(0)
        brand_title = QLabel("EarWhisper")
        brand_title.setObjectName("BrandTitle")
        brand_sub = QLabel("原生桌面端 · 只听耳朵的提词助手")
        brand_sub.setObjectName("BrandSub")
        brand.addWidget(brand_title)
        brand.addWidget(brand_sub)
        layout.addLayout(brand)
        layout.addSpacing(6)

        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #e6dccd;")
        sep.setFixedHeight(28)
        layout.addWidget(sep)

        self.script_combo = QComboBox()
        self.script_combo.setMinimumWidth(220)
        self.script_combo.setMaximumWidth(330)
        self.script_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.script_combo.setToolTip("切换稿本（Ctrl+O）")
        self.script_combo.currentIndexChanged.connect(self._on_script_combo_changed)
        layout.addWidget(self.script_combo)

        self.new_btn = _button("新建", "ghost", "sm")
        self.new_btn.setToolTip("新建稿本（Ctrl+N）")
        self.new_btn.clicked.connect(self.open_new_script)
        layout.addWidget(self.new_btn)
        self.edit_btn = _button("编辑", "ghost", "sm")
        self.edit_btn.setToolTip("编辑当前稿本")
        self.edit_btn.clicked.connect(self.open_edit_script)
        layout.addWidget(self.edit_btn)
        self.delete_btn = _button("删除", "ghost", "sm")
        self.delete_btn.setToolTip("删除当前自定义稿本")
        self.delete_btn.clicked.connect(self.delete_current_script)
        layout.addWidget(self.delete_btn)

        layout.addStretch(1)

        self.conn_label = QLabel("连接中…")
        self.conn_label.setObjectName("StatusPill")
        self.conn_label.setProperty("tone", "warn")
        layout.addWidget(self.conn_label)

        self.settings_btn = _button("设置", "ghost", "sm")
        self.settings_btn.setToolTip("打开设置（Ctrl+,）")
        self.settings_btn.clicked.connect(self.open_settings)
        layout.addWidget(self.settings_btn)
        self.shortcuts_btn = _button("快捷键 ?", "ghost", "sm")
        self.shortcuts_btn.clicked.connect(self.open_shortcuts)
        layout.addWidget(self.shortcuts_btn)
        self.fullscreen_btn = _button("全屏（F）", "ghost", "sm")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        layout.addWidget(self.fullscreen_btn)
        return header

    def _build_left_column(self) -> QWidget:
        left = QWidget()
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        stage = QFrame()
        stage.setObjectName("StageCard")
        self.stage_card = stage
        sl = QVBoxLayout(stage)
        sl.setContentsMargins(18, 14, 18, 14)
        sl.setSpacing(10)
        layout.addWidget(stage, 1)

        # 顶部状态行
        top = QHBoxLayout()
        top.setSpacing(8)
        self.status_pill = QLabel("准备就绪")
        self.status_pill.setObjectName("StatusPill")
        self.status_pill.setProperty("tone", "idle")
        top.addWidget(self.status_pill)
        self.progress_label = QLabel("第 1 / 1 句 · 0%")
        self.progress_label.setObjectName("ProgressLabel")
        top.addWidget(self.progress_label)
        self.elapsed_label = QLabel("00:00")
        self.elapsed_label.setObjectName("Mono")
        top.addWidget(self.elapsed_label)
        top.addStretch(1)
        self.threshold_label = QLabel("阈值 2.0s")
        self.threshold_label.setObjectName("SmallMuted")
        top.addWidget(self.threshold_label)
        self.scene_chip = _button("演讲提词", "chip")
        self.scene_chip.setToolTip("切换使用场景（B）")
        self.scene_chip.clicked.connect(self.switch_scene)
        top.addWidget(self.scene_chip)
        self.veil_toggle_btn = _button("显示稿件", "chip")
        self.veil_toggle_btn.setToolTip("背诵模式可随时查看或重新遮住稿件")
        self.veil_toggle_btn.clicked.connect(self.toggle_veil)
        self.veil_toggle_btn.setVisible(False)
        top.addWidget(self.veil_toggle_btn)
        sl.addLayout(top)

        # 稿本标题行
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        self.script_title_label = QLabel("正在加载稿本…")
        self.script_title_label.setStyleSheet("font-size: 19px; font-weight: 700; color: #1f1b16;")
        title_row.addWidget(self.script_title_label, 1)
        self.speaker_chip = QLabel("声纹待锁定")
        self.speaker_chip.setObjectName("SmallMuted")
        title_row.addWidget(self.speaker_chip)
        self.model_chip = QLabel("原句直提")
        self.model_chip.setObjectName("SmallMuted")
        title_row.addWidget(self.model_chip)
        sl.addLayout(title_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        sl.addWidget(self.progress_bar)

        # 提词台主体：稿件列表 / 背诵遮罩
        self.stage_stack = QStackedWidget()
        self.stage_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sl.addWidget(self.stage_stack, 1)

        self.cue_scroll = QScrollArea()
        self.cue_scroll.setWidgetResizable(True)
        self.cue_scroll.setFrameShape(QFrame.NoFrame)
        self.cue_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cue_host = QWidget()
        self.cue_layout = QVBoxLayout(self.cue_host)
        self.cue_layout.setContentsMargins(2, 4, 8, 16)
        self.cue_layout.setSpacing(4)
        self.cue_empty_label = _hint("选择稿本后，这里会显示逐句提词稿。", "Muted")
        self.cue_empty_label.setAlignment(Qt.AlignCenter)
        self.cue_layout.addWidget(self.cue_empty_label)
        self.cue_layout.addStretch(1)
        self.cue_scroll.setWidget(self.cue_host)
        self.stage_stack.addWidget(self.cue_scroll)

        veil_page = QWidget()
        veil_layout = QVBoxLayout(veil_page)
        veil_layout.setContentsMargins(30, 20, 30, 20)
        veil_layout.addStretch(1)
        veil_card = QFrame()
        veil_card.setObjectName("SoftCard")
        vc = QVBoxLayout(veil_card)
        vc.setContentsMargins(28, 26, 28, 26)
        vc.setSpacing(10)
        veil_title = QLabel("背诵模式 · 稿件已遮住")
        veil_title.setAlignment(Qt.AlignCenter)
        veil_title.setStyleSheet("font-size: 21px; font-weight: 700; color: #1f1b16;")
        vc.addWidget(veil_title)
        veil_desc = _hint(
            "凭记忆往下背，卡顿时耳机里会递进提示：\n先给开头 3 个字，再补到 8 个字，最后一次补齐当前整句。\n需要看稿时点下方按钮或顶部「显示稿件」。",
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

        # 控制按钮第一行
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.primary_btn = _button("开始提词（空格）", "primary", "lg")
        self.primary_btn.setMinimumWidth(166)
        self.primary_btn.clicked.connect(self.primary_action)
        ctrl.addWidget(self.primary_btn)
        self.prev_btn = _button("上一句（←）")
        self.prev_btn.clicked.connect(lambda: self._send_control("prev"))
        ctrl.addWidget(self.prev_btn)
        self.skip_btn = _button("跳过（S）")
        self.skip_btn.clicked.connect(lambda: self._send_control("skip"))
        ctrl.addWidget(self.skip_btn)
        self.restart_btn = _button("重来（R）")
        self.restart_btn.clicked.connect(lambda: self._send_control("restart"))
        ctrl.addWidget(self.restart_btn)
        self.hold_btn = _button("停一下（H）")
        self.hold_btn.clicked.connect(self.toggle_hold)
        ctrl.addWidget(self.hold_btn)
        self.finish_btn = _button("结束（Ctrl+Enter）", "danger")
        self.finish_btn.clicked.connect(self.finish_session)
        ctrl.addWidget(self.finish_btn)
        ctrl.addStretch(1)
        self.mute_btn = _button("静音（M）", "ghost")
        self.mute_btn.clicked.connect(self.toggle_mute)
        ctrl.addWidget(self.mute_btn)
        self.replay_btn = _button("重播（P）", "ghost")
        self.replay_btn.clicked.connect(self.replay_whisper)
        ctrl.addWidget(self.replay_btn)
        sl.addLayout(ctrl)

        # 演示注入条
        self.demo_frame = QFrame()
        self.demo_frame.setObjectName("SoftCard")
        demo_layout = QVBoxLayout(self.demo_frame)
        demo_layout.setContentsMargins(12, 9, 12, 9)
        demo_layout.setSpacing(7)
        row1 = QHBoxLayout()
        row1.setSpacing(7)
        row1.addWidget(_hint("演示注入", "CardTitle", wrap=False))
        self.demo_speak_btn = _button("讲一句", "soft", "sm")
        self.demo_speak_btn.setToolTip("把当前句的一小段模拟成你刚说出的话")
        self.demo_speak_btn.clicked.connect(self.sim_speak)
        self.demo_jump_btn = _button("跳稿", "soft", "sm")
        self.demo_jump_btn.clicked.connect(self.sim_jump)
        self.demo_para_btn = _button("改口", "soft", "sm")
        self.demo_para_btn.clicked.connect(self.sim_paraphrase)
        for btn in (self.demo_speak_btn, self.demo_jump_btn, self.demo_para_btn):
            row1.addWidget(btn)
        row1.addStretch(1)
        row1.addWidget(_hint("无需真实麦克风，直接验证对齐与耳语链路", "SmallMuted", wrap=False))
        demo_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(7)
        wake_label = _hint("小爱同学", "CardTitle", wrap=False)
        row2.addWidget(wake_label)
        self.voice_hint_btn = _button("「提示一下」", "chip")
        self.voice_hint_btn.clicked.connect(lambda: self.sim_voice("小爱同学，提示一下"))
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
        sl.addWidget(self.demo_frame)

        return left

    def _build_right_column(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(360)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 12)
        layout.setSpacing(12)

        # 耳返提示卡
        whisper_card = QFrame()
        whisper_card.setObjectName("Card")
        wl = QVBoxLayout(whisper_card)
        wl.setContentsMargins(16, 14, 16, 14)
        wl.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_hint("耳返提示", "Kicker", wrap=False))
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
        self.whisper_text.setMinimumHeight(72)
        self.whisper_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        wl.addWidget(self.whisper_text)
        self.whisper_sub = _hint("", "SmallMuted")
        wl.addWidget(self.whisper_sub)
        wbtns = QHBoxLayout()
        wbtns.setSpacing(8)
        self.whisper_play_btn = _button("重播（P）", "soft", "sm")
        self.whisper_play_btn.clicked.connect(self.replay_whisper)
        wbtns.addWidget(self.whisper_play_btn)
        self.stop_audio_btn = _button("停止播放", "ghost", "sm")
        self.stop_audio_btn.clicked.connect(self.stop_audio)
        wbtns.addWidget(self.stop_audio_btn)
        wbtns.addStretch(1)
        wl.addLayout(wbtns)
        layout.addWidget(whisper_card)

        # 小爱同学卡
        assistant_card = QFrame()
        assistant_card.setObjectName("Card")
        al = QVBoxLayout(assistant_card)
        al.setContentsMargins(16, 13, 16, 13)
        al.setSpacing(7)
        ahead = QHBoxLayout()
        ahead.addWidget(_hint("小爱同学 · 语音助手", "Kicker", wrap=False))
        ahead.addStretch(1)
        self.assistant_badge = QLabel("待命")
        self.assistant_badge.setObjectName("StatusPill")
        self.assistant_badge.setProperty("tone", "idle")
        ahead.addWidget(self.assistant_badge)
        al.addLayout(ahead)
        self.assistant_text = _hint(
            "唤醒词「小爱同学」。可说：重新开始、从第三段开始、从「研究背景」开始、提示一下、下一句、上一句、重来这句、暂停、继续。",
            "Muted",
        )
        al.addWidget(self.assistant_text)
        self.assistant_last = _hint("最近指令：—", "SmallMuted")
        al.addWidget(self.assistant_last)
        layout.addWidget(assistant_card)

        # 实时听到卡
        heard_card = QFrame()
        heard_card.setObjectName("Card")
        hl = QVBoxLayout(heard_card)
        hl.setContentsMargins(16, 13, 16, 13)
        hl.setSpacing(7)
        hhead = QHBoxLayout()
        hhead.addWidget(_hint("实时听到", "Kicker", wrap=False))
        hhead.addStretch(1)
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedSize(84, 6)
        hhead.addWidget(self.level_bar)
        hl.addLayout(hhead)
        self.heard_text = QLabel("还没有听到你说话。")
        self.heard_text.setObjectName("HeardText")
        self.heard_text.setWordWrap(True)
        self.heard_text.setMinimumHeight(42)
        self.heard_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        hl.addWidget(self.heard_text)
        self.partial_text = QLabel("")
        self.partial_text.setObjectName("PartialText")
        self.partial_text.setWordWrap(True)
        hl.addWidget(self.partial_text)
        self.mic_hint = _hint("麦克风待命", "SmallMuted")
        hl.addWidget(self.mic_hint)
        layout.addWidget(heard_card)

        # 现场动态卡
        events_card = QFrame()
        events_card.setObjectName("Card")
        el = QVBoxLayout(events_card)
        el.setContentsMargins(16, 13, 16, 13)
        el.setSpacing(7)
        ehead = QHBoxLayout()
        ehead.addWidget(_hint("现场动态", "Kicker", wrap=False))
        ehead.addStretch(1)
        self.events_count = _hint("", "SmallMuted", wrap=False)
        ehead.addWidget(self.events_count)
        el.addLayout(ehead)
        self.events_scroll = QScrollArea()
        self.events_scroll.setWidgetResizable(True)
        self.events_scroll.setFrameShape(QFrame.NoFrame)
        self.events_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.events_scroll.setMinimumHeight(150)
        self.events_scroll.setMaximumHeight(190)
        self.events_host = QWidget()
        self.events_layout = QVBoxLayout(self.events_host)
        self.events_layout.setContentsMargins(0, 0, 6, 0)
        self.events_layout.setSpacing(7)
        self.events_scroll.setWidget(self.events_host)
        el.addWidget(self.events_scroll)
        layout.addWidget(events_card)

        # 性能卡
        perf_card = QFrame()
        perf_card.setObjectName("Card")
        pl = QVBoxLayout(perf_card)
        pl.setContentsMargins(16, 13, 16, 13)
        pl.setSpacing(8)
        phead = QHBoxLayout()
        phead.addWidget(_hint("延迟与性能", "Kicker", wrap=False))
        phead.addStretch(1)
        self.perf_meta = _hint("实时刷新", "SmallMuted", wrap=False)
        phead.addWidget(self.perf_meta)
        pl.addLayout(phead)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.metric_labels: dict[str, QLabel] = {}
        metrics = [
            ("asr", "音频→ASR"),
            ("align", "识别→对齐"),
            ("e2e", "收音→对齐"),
            ("play", "提示→播放"),
            ("cpu", "进程 CPU"),
            ("alt", "备路 / 音素"),
            ("response", "响应（均）"),
            ("resume", "恢复（均）"),
        ]
        for idx, (key, caption) in enumerate(metrics):
            box = QFrame()
            box.setObjectName("SoftCard")
            bv = QVBoxLayout(box)
            bv.setContentsMargins(10, 7, 10, 7)
            bv.setSpacing(2)
            val = QLabel("—")
            val.setStyleSheet("font-size: 14px; font-weight: 700; color: #1f1b16;")
            bv.addWidget(val)
            bv.addWidget(_hint(caption, "SmallMuted", wrap=False))
            self.metric_labels[key] = val
            grid.addWidget(box, idx // 2, idx % 2)
        pl.addLayout(grid)
        layout.addWidget(perf_card)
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
            "padding:9px 16px; font-size:12px; font-weight:600;"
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
            self._sync_header_scripts()
            self._refresh_health_derived()
            candidates = [m["id"] for m in self._all_script_metas()]
            target = self.ui_prefs.get("last_script_id") or ""
            if target not in candidates:
                target = candidates[0] if candidates else ""
            if target:
                self._select_script(target, force=True)
            else:
                self.show_toast("没有可用稿本，请点击「新建」创建一份讲稿。", "info")
                self.primary_btn.setEnabled(False)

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
        current_id = str((self.script or {}).get("id") or self.ui_prefs.get("last_script_id") or "")
        self.script_combo.blockSignals(True)
        self.script_combo.clear()
        samples = [m for m in self._all_script_metas() if m.get("source") == "sample"]
        customs = [m for m in self._all_script_metas() if m.get("source") != "sample"]
        for meta in samples:
            self.script_combo.addItem(f"示例 · {meta['title']}", meta["id"])
        if samples and customs:
            self.script_combo.insertSeparator(self.script_combo.count())
        for meta in customs:
            self.script_combo.addItem(f"我的 · {meta['title']}", meta["id"])
        if current_id:
            idx = self.script_combo.findData(current_id)
            if idx >= 0:
                self.script_combo.setCurrentIndex(idx)
        self.script_combo.blockSignals(False)
        self._update_script_buttons()

    def _update_script_buttons(self) -> None:
        script = self.script or {}
        active = self._session_active()
        is_custom = bool(script.get("id")) and script.get("source") != "sample"
        self.edit_btn.setEnabled(bool(script.get("id")) and not active)
        self.delete_btn.setEnabled(is_custom and not active)
        self.new_btn.setEnabled(not active and not self._requesting_mic)
        self.script_combo.setEnabled(not active)

    def _on_script_combo_changed(self, index: int) -> None:
        if index < 0:
            return
        script_id = str(self.script_combo.itemData(index) or "")
        if not script_id or (self.script and script_id == str(self.script.get("id"))):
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
        self._select_script(script_id)

    def _select_script(self, script_id: str, force: bool = False) -> None:
        if not script_id:
            return
        if self._session_active():
            if not force:
                self._sync_header_scripts()
                return
            self._abort_current_session()
        self.primary_btn.setEnabled(False)
        self.script_title_label.setText("正在加载稿本…")
        self._set_pill(self.status_pill, "正在加载稿本…", "warm")
        self._set_conn_state("connecting", "连接中…")

        def _ok(script: dict[str, Any]) -> None:
            self._apply_loaded_script(script)

        def _fail(message: str) -> None:
            self.show_toast(f"加载稿本失败：{message}", "error")
            self._set_pill(self.status_pill, "稿本加载失败", "warn")
            self._sync_header_scripts()

        self._run(lambda: self.api.get_script(script_id), _ok, _fail)

    def _apply_loaded_script(self, script: dict[str, Any]) -> None:
        self.script = dict(script or {})
        self.cues = list(self.script.get("cues") or [])
        script_id = str(self.script.get("id") or "")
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
        self._whisper_generation += 1
        self._assistant_generation += 1
        self.player.stop()

        self.script_title_label.setText(str(self.script.get("title") or "未命名稿件"))
        self._build_cue_items()
        self._sync_header_scripts()
        self._apply_scene_visuals()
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
            self.cue_empty_label = _hint("这份稿本没有识别到可朗读的正文，请编辑稿本检查内容。", "Muted")
            self.cue_empty_label.setAlignment(Qt.AlignCenter)
            self.cue_layout.addWidget(self.cue_empty_label)
        else:
            for cue in self.cues:
                item = CueItem(cue, language)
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

    def _on_ws_disconnected(self, reason: str) -> None:
        self.connected = False
        self._set_conn_state("closed", "重连中…")
        self.mic.stop()
        self._set_mic_level(0.0)
        self.player.stop()
        self._set_pill(self.status_pill, "与本地服务的连接断开，正在重连…", "warn")
        self.mic_hint.setText("连接断开，麦克风已暂停")
        if not self._closing:
            self.show_toast("与本地服务的连接断开，正在重连…", "warn")
        self._update_controls()

    def _on_ws_message(self, msg: dict[str, Any]) -> None:
        if not isinstance(msg, dict):
            return
        mtype = msg.get("type")
        if mtype == "session_state":
            if msg.get("script_id") and self.script and str(msg.get("script_id")) != str(self.script.get("id")):
                return
            self._apply_state(msg)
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
        elif mtype == "whisper_cancel":
            self.session["whisper_pending"] = False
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
        prev_started = bool(self.session.get("started"))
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
            self.mic.stop()
            self.player.stop()
            self._set_mic_level(0.0)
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
        if action in ("pause", "stop"):
            standby = bool(wake and msg.get("standby", True) is not False)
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
                "小爱同学：已暂停，说「小爱同学，继续」或「小爱同学，从第三段开始」恢复" if wake and standby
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
            self.show_toast("小爱同学：已恢复监听", "ok")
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

    def _space_action(self) -> None:
        self.primary_action()

    def _on_media_key(self, action: str) -> None:
        """耳机播放 / 暂停媒体键：仅会话进行中响应，会话结束后交还系统。"""
        if self._closing or not self.connected or not self._session_active():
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
        s = self.session
        if not s.get("started") or s.get("finished"):
            self.start_session()
        elif s.get("paused"):
            self.resume_session()
        else:
            self.pause_session()

    def _pick_server_config(self) -> dict[str, Any]:
        c = self.config
        return {
            "threshold": max(1.0, min(4.0, float(c.get("threshold") or 2.0))),
            "llm_mode": c.get("llm_mode") or "auto",
            "voice": c.get("voice") or "xiaoya",
            "speed": int(c.get("speed") or 0),
            "whisper_enabled": bool(c.get("whisper_enabled", True)),
            "repeat_limit": int(c.get("repeat_limit") or 2),
            "hint_mode": c.get("hint_mode") if c.get("hint_mode") in HINT_MODE_IDS else "resume_stop",
            "hint_chars": max(4, min(30, int(c.get("hint_chars") or 16))),
            "scene_mode": c.get("scene_mode") if c.get("scene_mode") in SCENE_MODE_IDS else "speech",
            "speaker_enabled": bool(c.get("speaker_enabled", True)),
            "speaker_threshold": max(0.20, min(0.60, float(c.get("speaker_threshold") or 0.36))),
        }

    def start_session(self) -> None:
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
        self._summary_open = False
        self._set_pill(self.status_pill, "正在开启…", "warm")
        self.primary_btn.setEnabled(False)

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
            self.show_toast("麦克风没有打开，无法开始提词；可开启演示模式体验。", "error")
            return
        if not self.ws.send_json({"type": "start", "config": self._pick_server_config()}):
            self.mic.stop()
            self._set_mic_level(0.0)
            self.show_toast("与本地服务的连接已断开，请稍后重试", "error")
            self._update_controls()
            return
        self.session.update({"started": True, "finished": False, "paused": False, "holding": False,
                             "voice_standby": False, "whisper_pending": False})
        self._render_heard()
        self._update_controls()
        self._set_status_from_state()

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
        self.player.stop()
        self._whisper_generation += 1
        self.resume_info = None
        self._auto_summary_shown = False
        self._summary_open = False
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
    def _on_mic_chunk(self, pcm: bytes) -> None:
        if self._closing or not self.connected or self.ui_prefs.get("demo_mode"):
            return
        if not self.session.get("started") or self.session.get("finished"):
            return
        if self.session.get("paused") and not self.session.get("voice_standby"):
            return
        self.ws.send_audio(pcm)

    def _on_mic_level(self, level: float) -> None:
        self._set_mic_level(level)

    def _set_mic_level(self, level: float) -> None:
        self._mic_level = max(0.0, min(1.0, float(level or 0.0)))
        self.level_bar.setValue(int(round(self._mic_level * 100)))

    def _on_mic_error(self, message: str) -> None:
        self._requesting_mic = False
        self.show_toast(message, "error")
        self._render_heard()
        self._update_controls()

    def _on_player_started(self, item_id: str) -> None:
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
    def _apply_config_patch(self, patch: dict[str, Any]) -> None:
        if not patch:
            return
        prev_scene = self.config.get("scene_mode")
        prev_voice = self.config.get("voice")
        prev_speed = self.config.get("speed")
        self.config.update(patch)
        # 规范化
        try:
            self.config["threshold"] = max(1.0, min(4.0, round(float(self.config.get("threshold") or 2.0), 1)))
        except (TypeError, ValueError):
            self.config["threshold"] = 2.0
        if self.config.get("hint_mode") not in HINT_MODE_IDS:
            self.config["hint_mode"] = "resume_stop"
        if self.config.get("scene_mode") not in SCENE_MODE_IDS:
            self.config["scene_mode"] = "speech"
        self.config["hint_chars"] = max(4, min(30, int(round(float(self.config.get("hint_chars") or 16)))))
        self.config["repeat_limit"] = max(1, min(3, int(self.config.get("repeat_limit") or 2)))
        self.config["speaker_threshold"] = max(0.20, min(0.60, round(float(self.config.get("speaker_threshold") or 0.36), 2)))
        self._save_settings()
        if self.connected:
            self.ws.send_json({"type": "config", "config": self._pick_server_config()})
        if not self.config.get("whisper_enabled", True):
            self.player.stop()
            self._whisper_generation += 1
        if self.config.get("scene_mode") != prev_scene:
            self._veil_custom = False
            self._apply_scene_visuals()
            if self._session_active():
                self._render_stage(scroll=True)
        if self.config.get("voice") != prev_voice or self.config.get("speed") != prev_speed:
            self._render_whisper()
        self._refresh_health_derived()
        self._update_controls()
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

        if "recite_veil" in patch and bool(patch.get("recite_veil")) != prev_veil:
            if self.config.get("scene_mode") == "recite" and not self._veil_custom:
                self._veil_visible = bool(patch.get("recite_veil"))
        if "demo_mode" in patch and bool(patch.get("demo_mode")) != prev_demo:
            if patch.get("demo_mode"):
                self.mic.stop()
                self._set_mic_level(0.0)
                if self._session_active():
                    self.session["voice_standby"] = False
                self.show_toast("已切到演示模式：点「开始提词」不需要麦克风", "ok")
            else:
                self.show_toast("已关闭演示模式，将使用真实麦克风", "info")
                if self._session_active() and not self.session.get("paused") and not self.mic.running:
                    self._start_mic_capture()
        if self.ui_prefs.get("mic_device") != prev_mic or self.ui_prefs.get("output_device") != prev_out:
            if self.mic.running and not self.ui_prefs.get("demo_mode"):
                was_running = True
                self.mic.stop()
                if was_running:
                    self._start_mic_capture()
        self._render_heard()
        self._apply_scene_visuals()
        self._render_stage()
        self._update_controls()
        self._set_status_from_state()

    def switch_scene(self) -> None:
        mode = "recite" if self.config.get("scene_mode") != "recite" else "speech"
        patch: dict[str, Any] = {"scene_mode": mode}
        if mode == "recite":
            if float(self.config.get("threshold") or 2.0) > 1.6:
                patch["threshold"] = 1.5
            if int(self.config.get("repeat_limit") or 2) == 2:
                patch["repeat_limit"] = 3
        self._apply_config_patch(patch)
        self.show_toast("已切换到背诵助记模式" if mode == "recite" else "已切换到演讲提词模式", "ok")

    def adjust_threshold(self, delta: float) -> None:
        current = float(self.config.get("threshold") or 2.0)
        new = round(max(1.0, min(4.0, current + delta)), 1)
        if abs(new - current) < 1e-6:
            self.show_toast("触发阈值已到边界（1.0–4.0 秒）", "info")
            return
        self._apply_config_patch({"threshold": new})
        self.show_toast(f"触发阈值：{new:.1f} 秒", "info")

    def _apply_scene_visuals(self) -> None:
        recite = self.config.get("scene_mode") == "recite"
        self.scene_chip.setText("背诵助记" if recite else "演讲提词")
        self.veil_toggle_btn.setVisible(recite)
        if not recite:
            self._veil_visible = False
            self._veil_custom = False
            self.stage_stack.setCurrentIndex(0)
        else:
            if not self._veil_custom:
                self._veil_visible = bool(self.ui_prefs.get("recite_veil", True))
            self.stage_stack.setCurrentIndex(1 if self._veil_visible else 0)
            self.veil_toggle_btn.setText("显示稿件" if self._veil_visible else "遮住稿件")
        self.demo_frame.setVisible(bool(self.ui_prefs.get("demo_mode")))
        self.threshold_label.setText(f"阈值 {float(self.config.get('threshold') or 2.0):.1f}s")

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
        dialog = SettingsDialog(self.api, self.config, self.ui_prefs, health, self.player, self.layout, self)
        dialog.configChanged.connect(self._apply_config_patch)
        dialog.uiChanged.connect(self._apply_ui_patch)
        dialog.wsAction.connect(self._handle_settings_ws_action)
        dialog.notify.connect(self.show_toast)
        dialog.speakerProfileChanged.connect(self._refresh_health_after_profile)
        dialog.exec_()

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

    def _maybe_show_summary(self, force: bool = False) -> None:
        if self._summarizing or self._closing:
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
            dialog = SummaryDialog(stats, title, scene_mode, self)
            dialog.exec_()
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
        current_item: Optional[CueItem] = None
        for idx, item in enumerate(self.cue_items):
            c = self.cues[idx]
            c_start = int(c.get("char_start") or 0)
            c_end = int(c.get("char_end") or 0)
            if pos >= c_end and (pos > c_start or total_chars > 0):
                item.set_cue_state("done", 0)
            elif idx == cue_index and pos < c_end:
                consumed = max(0, int(align.get("cue_offset") or (pos - c_start)))
                item.set_cue_state("current", consumed)
                current_item = item
            else:
                item.set_cue_state("todo", 0)
        self._last_cue_index = cue_index
        if current_item is not None and (scroll or self._current_cue_scrolled != cue_index):
            self._current_cue_scrolled = cue_index
            QTimer.singleShot(0, lambda item=current_item: self._scroll_to_cue(item))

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
        self.progress_label.setText(f"第 {ci + 1} / {max(1, total)} 句 · {pct:.0f}%")
        self.progress_bar.setValue(int(round(max(0.0, min(1.0, pct / 100.0)) * 1000)))
        elapsed = float(self.tick.get("elapsed_seconds") or 0.0)
        if self.session.get("finished"):
            elapsed = float((self.session.get("stats") or {}).get("duration_seconds") or elapsed)
        self.elapsed_label.setText(_fmt_clock(elapsed))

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
        if not loaded:
            primary_text = "开始提词（空格）"
            primary_enabled = False
        elif not started or finished:
            primary_text = "再讲一遍（空格）" if finished else "开始提词（空格）"
            primary_enabled = True
        elif paused:
            primary_text = "继续（空格）"
            primary_enabled = True
        else:
            primary_text = "暂停（空格）"
            primary_enabled = True
        self.primary_btn.setText(primary_text)
        self.primary_btn.setEnabled(primary_enabled and not self._requesting_mic)

        can_control = bool(started and not finished and self._session_active())
        for btn in (self.prev_btn, self.skip_btn, self.restart_btn, self.finish_btn):
            btn.setEnabled(can_control)
        self.hold_btn.setEnabled(can_control and not paused)
        self.hold_btn.setText("恢复跟随（H）" if holding else "停一下（H）")
        if holding:
            self.hold_btn.setProperty("variant", "soft")
        else:
            self.hold_btn.setProperty("variant", "")
        style = self.hold_btn.style()
        if style is not None:
            style.unpolish(self.hold_btn)
            style.polish(self.hold_btn)
        self.replay_btn.setEnabled(bool(s.get("last_whisper")))
        if self.player.playing:
            self.replay_btn.setEnabled(True)
        self.mute_btn.setEnabled(True)
        self.mute_btn.setText("取消静音（M）" if self._muted else "静音（M）")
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

    def _set_status_from_state(self) -> None:
        s = self.session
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
        elif self.mic.running:
            self.mic_hint.setText("正在采集 · 16kHz 单声道 · 每 40ms 上传一块")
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
            elif w.get("provider") == "llm":
                provider = "Qwen 智能提句"
            else:
                provider = "原句兜底"
            if w.get("is_repeat"):
                provider = "再提醒 · " + provider
            self.whisper_meta.setText(f"第 {ci + 1} 句 · {provider}")
            self.whisper_text.setStyleSheet("font-size: 20px; font-weight: 600; color: #1f1b16;")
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
            self.whisper_sub.setText(" · ".join(sub_parts) if sub_parts else "耳语已送达")
        else:
            self.whisper_meta.setText("")
            if pending:
                text = "正在组织下一句提示…"
                style = "font-size: 16px; font-weight: 500; color: #b64923;"
                sub = "正在从原稿或本地模型生成简短提示，请稍候。"
            elif not started:
                text = "准备好后点击「开始提词」。\n平时保持安静，只有卡顿才在耳机里轻声提醒下一句。"
                style = "font-size: 15px; font-weight: 500; color: #7b7164;"
                sub = "耳语只占据你的耳朵，不打断眼神和现场交流。"
            elif finished:
                text = "本次提词已结束。"
                style = "font-size: 16px; font-weight: 500; color: #7b7164;"
                sub = "最后一句已经背完，耳语自动收起。" if self.config.get("scene_mode") == "recite" else "稿子的最后一句已经讲完，耳语自动收起。"
            elif paused:
                text = "已暂停监听。"
                style = "font-size: 16px; font-weight: 500; color: #7b7164;"
                sub = "小爱待机中，说「小爱同学，继续」即可恢复。" if s.get("voice_standby") else "按空格或点「继续」恢复监听。"
            elif self.resume_info:
                text = "耳语已收起。"
                style = "font-size: 16px; font-weight: 500; color: #7b7164;"
                resumed = self.resume_info.get("resumed_after_ms")
                total_stall = self.resume_info.get("total_stall_ms")
                sub = "你重新开口的那一刻，耳语自动收起，不抢话。"
                if total_stall is not None:
                    sub = f"上次停顿 {float(total_stall) / 1000.0:.1f} 秒，重新开口后 {float(resumed or 0) / 1000.0:.1f} 秒收起。"
            else:
                text = "安静监听中。"
                style = "font-size: 16px; font-weight: 500; color: #4d7b68;"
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
            self.events_layout.addWidget(empty)
            self.events_layout.addStretch(1)
            return
        for ev in events[:16]:
            try:
                t = time.strftime("%H:%M:%S", time.localtime(float(ev.get("t") or 0) / 1000.0))
            except Exception:
                t = "--:--:--"
            box = QFrame()
            box.setObjectName("SoftCard")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 7, 10, 7)
            bl.setSpacing(2)
            top = QHBoxLayout()
            top.setSpacing(6)
            title = QLabel(str(ev.get("title") or "动态"))
            title.setObjectName("EventTitle")
            title.setWordWrap(True)
            top.addWidget(title, 1)
            tlabel = QLabel(t)
            tlabel.setObjectName("EventTime")
            top.addWidget(tlabel)
            bl.addLayout(top)
            detail = str(ev.get("detail") or "").strip()
            if detail:
                dlabel = QLabel(detail)
                dlabel.setObjectName("EventDetail")
                dlabel.setWordWrap(True)
                bl.addWidget(dlabel)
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

        self.metric_labels["asr"].setText(_fmt_ms(pick("last_asr_ms")))
        self.metric_labels["align"].setText(_fmt_ms(pick("last_align_ms")))
        self.metric_labels["e2e"].setText(_fmt_ms(pick("last_e2e_ms")))
        self.metric_labels["play"].setText(_fmt_ms(pick("last_play_ms")))
        cpu = pick("cpu_percent")
        try:
            cpu_text = f"{float(cpu):.0f}%" if cpu is not None else "—"
        except (TypeError, ValueError):
            cpu_text = "—"
        self.metric_labels["cpu"].setText(cpu_text)
        alt = int(pick("alt_decodes") or 0)
        phon = int(pick("phonetic_matches") or 0)
        self.metric_labels["alt"].setText(f"{alt} / {phon}")
        self.metric_labels["response"].setText(_fmt_ms(stats.get("avg_response_ms")))
        self.metric_labels["resume"].setText(_fmt_ms(stats.get("avg_resume_ms")))
        self.perf_meta.setText(
            f"耳语 {int(stats.get('whisper_count') or 0)} 次 · 接话 {int(stats.get('resume_count') or 0)} 次"
        )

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
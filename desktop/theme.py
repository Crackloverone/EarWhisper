"""EarWhisper 原生桌面端视觉主题（暖纸色 + 橙调耳语气质，对齐 Web 提词台）。"""
from __future__ import annotations

import re

from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication, QWidget

BG = "#f4efe6"
SURFACE = "#fffdf8"
SURFACE_ALT = "#faf5ec"
INK = "#1f1b16"
MUTED = "#7b7164"
FAINT = "#a39889"
LINE = "#e6dccd"
LINE_SOFT = "#efe7da"
ACCENT = "#d76038"
ACCENT_DARK = "#b64923"
ACCENT_SOFT = "#fbe7db"
GOLD = "#f2c36b"
SAGE = "#4d7b68"
SAGE_SOFT = "#e6f0ea"
WARN = "#9c6a1d"
WARN_SOFT = "#f8edd7"
DANGER = "#b8483a"
DANGER_SOFT = "#faeae6"

FONT_FAMILY = '"Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif'
MONO_FAMILY = '"Cascadia Mono", Consolas, "Courier New", monospace'
SERIF_FAMILY = '"Noto Serif SC", "Songti SC", "SimSun", Georgia, serif'

_QSS_TEMPLATE = f"""
* {{
    font-family: {FONT_FAMILY};
    color: {INK};
    outline: 0;
}}
QMainWindow, QDialog, QWidget#RootWidget, QWidget#BodyArea {{
    background: {BG};
}}
QWidget {{
    font-size: 13px;
}}

/* ---------------- 顶栏 ---------------- */
QFrame#HeaderBar {{
    background: #fbf9f4;
    border: none;
    border-bottom: 1px solid {LINE};
}}
QFrame#TopDivider {{
    color: {LINE};
    background: {LINE};
    max-width: 1px;
}}
QLabel#BrandTitle {{
    font-size: 16px;
    font-weight: 800;
    color: {INK};
}}
QLabel#BrandSub {{
    font-size: 9px;
    color: {MUTED};
}}
QLabel#TopTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {INK};
}}
QLabel#TopSub {{
    font-size: 10px;
    color: {MUTED};
}}
QLabel#TopModel {{
    font-size: 11px;
    color: #4c463b;
    background: rgba(23, 22, 18, 12);
    border: 1px solid {LINE};
    border-radius: 11px;
    padding: 4px 9px;
}}
QLabel#TopOffline {{
    font-size: 11px;
    color: #57624f;
    background: #e3efe4;
    border: 1px solid #cfe0d1;
    border-radius: 11px;
    padding: 4px 9px;
}}

/* ---------------- 卡片容器 ---------------- */
QFrame#Card {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 16px;
}}
QFrame#SoftCard {{
    background: {SURFACE_ALT};
    border: 1px solid {LINE_SOFT};
    border-radius: 12px;
}}
QFrame#CuePanel {{
    background: #fbf9f4;
    border: 1px solid {LINE};
    border-radius: 20px;
}}
QFrame#CueHead {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {LINE};
}}
QLabel#PanelKicker {{
    font-size: 10px;
    font-weight: 700;
    color: {ACCENT_DARK};
    letter-spacing: 1px;
}}
QLabel#CueSummary {{
    font-size: 13px;
    font-weight: 600;
    color: #3c352b;
}}
QLabel#CueBadge {{
    font-size: 12px;
    font-weight: 700;
    color: {INK};
    background: #efe9dd;
    border-radius: 11px;
    padding: 4px 9px;
}}
QLabel#CuePara {{
    padding: 9px 7px 3px 7px;
    font-size: 10px;
    font-weight: 600;
    color: {FAINT};
}}
QLabel#CueFoot {{
    padding: 7px 10px;
    border-top: 1px solid {LINE};
    background: #f6f2ea;
    font-size: 10px;
    color: {FAINT};
}}
QFrame#CueItem {{
    background: transparent;
    border: none;
    border-radius: 12px;
}}
QFrame#CueItem:hover {{
    background: rgba(23, 22, 18, 12);
}}
QFrame#CueItem[state="current"] {{
    background: {INK};
    border: none;
}}
QFrame#CueItem QLabel#CueText {{
    color: #554f43;
    font-size: 12px;
    font-weight: 400;
}}
QFrame#CueItem[state="done"] QLabel#CueText {{
    color: #b3ac9c;
    font-size: 12px;
}}
QFrame#CueItem[state="current"] QLabel#CueText {{
    color: #f5efe2;
    font-size: 13px;
    font-weight: 600;
}}
QLabel#CueIndex {{
    color: {FAINT};
    font-size: 10px;
    font-weight: 700;
    font-family: {MONO_FAMILY};
}}
QFrame#CueItem[state="current"] QLabel#CueIndex {{
    color: {GOLD};
    font-weight: 700;
}}
QFrame#StageCard {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 24px;
}}
QFrame#StageHead {{
    background: transparent;
    border: none;
    border-bottom: 1px solid rgba(23, 22, 18, 18);
}}
QLabel#StageKicker {{
    font-size: 10px;
    font-weight: 700;
    color: {ACCENT_DARK};
    letter-spacing: 1px;
}}
QLabel#StageTitle {{
    font-size: 17px;
    font-weight: 700;
    color: {INK};
}}
QLabel#StageCount {{
    color: {MUTED};
}}
QFrame#StageCur {{
    background: transparent;
    border: none;
    border-left: 3px solid #e7a184;
}}
QLabel#StageLabel {{
    font-size: 10px;
    font-weight: 600;
    color: {FAINT};
    letter-spacing: 1px;
}}
QLabel#StageCurLabel {{
    font-size: 11px;
    font-weight: 700;
    color: {ACCENT_DARK};
}}
QLabel#StageLabelCount {{
    font-size: 11px;
    color: {FAINT};
}}
QLabel#StagePrevText {{
    font-family: {SERIF_FAMILY};
    font-size: 14px;
    color: #969080;
}}
QLabel#StageNextText {{
    font-family: {SERIF_FAMILY};
    font-size: 14px;
    color: #9b9484;
}}
QLabel#StageCurText {{
    font-family: {SERIF_FAMILY};
    font-size: 28px;
    font-weight: 700;
    color: {INK};
    background: transparent;
}}
QFrame#StageFoot {{
    background: #f6f2ea;
    border: none;
    border-top: 1px solid rgba(23, 22, 18, 14);
}}
QLabel#StageLiveHint {{
    font-size: 11px;
    font-weight: 600;
    color: {MUTED};
}}
QLabel#StageLiveHint[live="true"] {{
    color: #2f6e48;
}}
QLabel#StageFootTip {{
    font-size: 11px;
    color: {FAINT};
}}
QFrame#VeilCard {{
    background: {SURFACE_ALT};
    border: 1px solid {LINE_SOFT};
    border-radius: 18px;
}}

/* ---------------- 演示注入条 ---------------- */
QFrame#DemoStrip {{
    background: {SURFACE_ALT};
    border: 1px solid {LINE};
    border-radius: 16px;
}}
QLabel#DemoBadge {{
    color: {ACCENT_DARK};
    background: {ACCENT_SOFT};
    border-radius: 10px;
    padding: 3px 8px;
    font-size: 10px;
    font-weight: 700;
}}
QLabel#DemoVoiceLabel {{
    font-size: 10px;
    font-weight: 700;
    color: {MUTED};
}}

/* ---------------- 控制坞 ---------------- */
QFrame#ControlDock {{
    background: #fbf9f4;
    border: 1px solid {LINE};
    border-radius: 20px;
}}
QFrame#DockGauge {{
    background: #f4efe5;
    border: 1px solid rgba(23, 22, 18, 14);
    border-radius: 15px;
}}
QFrame#DockGauge[state="warm"] {{
    background: #fbf1df;
    border: 1px solid #e9c98f;
}}
QFrame#DockGauge[state="hot"] {{
    background: #fbe6db;
    border: 1px solid #f0b198;
}}
QLabel#DockGaugeLabel {{
    font-size: 11px;
    font-weight: 600;
    color: {MUTED};
}}
QLabel#DockStall {{
    font-size: 24px;
    font-weight: 800;
    color: {INK};
}}
QFrame#DockGauge[state="warm"] QLabel#DockStall {{
    color: #b97a14;
}}
QFrame#DockGauge[state="hot"] QLabel#DockStall {{
    color: {ACCENT_DARK};
}}
QLabel#DockStallTotal {{
    font-size: 11px;
    color: {MUTED};
}}
QLabel#DockGaugeState {{
    font-size: 10px;
    font-weight: 600;
    color: {MUTED};
    background: rgba(23, 22, 18, 14);
    border-radius: 10px;
    padding: 3px 8px;
}}
QLabel#DockGaugeState[state="warm"] {{
    background: #f6e3bd;
    color: #8a611a;
}}
QLabel#DockGaugeState[state="hot"] {{
    background: {ACCENT};
    color: #fff8f2;
}}

/* ---------------- 右栏：耳返卡（深色） ---------------- */
QFrame#WhisperCard {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1d1b16, stop:1 #13120f);
    border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 20px;
}}
QFrame#WhisperCard QLabel {{
    color: #cfc8b9;
    background: transparent;
}}
QLabel#WhisperBrand {{
    font-size: 11px;
    font-weight: 600;
    color: #c8c1b3;
}}
QFrame#WhisperCard QLabel#WhisperMeta {{
    font-size: 11px;
    font-weight: 700;
    color: {GOLD};
}}
QFrame#WhisperCard QLabel#WhisperText {{
    font-size: 19px;
    font-weight: 700;
    color: #fff8ee;
}}
QFrame#WhisperCard QLabel#SmallMuted {{
    font-size: 11px;
    color: #a9a294;
}}
QFrame#WhisperCard QLabel#StatusPill {{
    background: rgba(255, 255, 255, 22);
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 3px 8px;
    font-size: 10px;
    font-weight: 600;
    color: #cfc8b9;
}}
QFrame#WhisperCard QLabel#StatusPill[tone="ok"] {{
    background: rgba(77, 150, 103, 46);
    color: #a8d8b6;
}}
QFrame#WhisperCard QLabel#StatusPill[tone="warm"] {{
    background: rgba(236, 174, 69, 40);
    color: #f1c98a;
}}
QFrame#WhisperCard QLabel#StatusPill[tone="fire"] {{
    background: {GOLD};
    color: #2a1a0d;
}}
QFrame#WhisperCard QLabel#StatusPill[tone="warn"] {{
    background: rgba(236, 174, 69, 40);
    color: #f1c98a;
}}

/* ---------------- 右栏：迷你统计 / 侧栏卡片 ---------------- */
QFrame#MiniStat {{
    background: #fbf9f4;
    border: 1px solid {LINE};
    border-radius: 15px;
}}
QLabel#MiniStatLabel {{
    font-size: 10px;
    color: {MUTED};
}}
QLabel#MiniStatValue {{
    font-size: 17px;
    font-weight: 800;
    color: {INK};
}}
QLabel#MiniStatValue[fire="true"] {{
    color: {ACCENT_DARK};
}}
QFrame#SideCard {{
    background: #fbf9f4;
    border: 1px solid {LINE};
    border-radius: 18px;
}}
QLabel#SideTitle {{
    font-size: 11px;
    font-weight: 700;
    color: #3c352b;
}}
QLabel#PerfLabel {{
    font-size: 11px;
    color: {MUTED};
}}
QLabel#PerfValue {{
    font-size: 11px;
    font-weight: 700;
    color: {INK};
}}
QLabel#PerfAvg {{
    font-size: 10px;
    color: {FAINT};
}}
QLabel#PerfCpu {{
    font-size: 11px;
    font-weight: 700;
    color: {INK};
}}
QFrame#HeardBody {{
    background: #f4efe5;
    border: 1px solid rgba(23, 22, 18, 12);
    border-radius: 11px;
}}
QFrame#HeardBody QLabel {{
    background: transparent;
}}
QLabel#HeardText {{
    font-size: 12px;
    color: {INK};
}}
QLabel#PartialText {{
    font-size: 12px;
    font-weight: 600;
    color: {ACCENT_DARK};
}}
QFrame#EventRow {{
    background: transparent;
    border: none;
}}
QLabel#EventDot {{
    font-size: 9px;
    color: {FAINT};
}}
QLabel#EventDot[tone="fire"] {{ color: {ACCENT}; }}
QLabel#EventDot[tone="ok"] {{ color: #4d9667; }}
QLabel#EventDot[tone="warm"] {{ color: #d8921f; }}
QLabel#EventDot[tone="gray"] {{ color: {FAINT}; }}

/* ---------------- 通用文本 ---------------- */
QLabel#Kicker {{
    font-size: 10px;
    font-weight: 700;
    color: {MUTED};
}}
QLabel#CardTitle {{
    font-size: 13px;
    font-weight: 700;
    color: {INK};
}}
QLabel#Muted {{
    color: {MUTED};
    font-size: 12px;
}}
QLabel#SmallMuted {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel#Mono {{
    font-family: {MONO_FAMILY};
    font-size: 11px;
    color: {MUTED};
}}
QLabel#StatusPill {{
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
    background: #efe9dd;
    color: #5a5346;
    border: 1px solid transparent;
}}
QLabel#StatusPill[tone="ok"] {{
    background: {SAGE_SOFT};
    color: #2f6e48;
}}
QLabel#StatusPill[tone="warn"] {{
    background: {WARN_SOFT};
    color: #845a12;
}}
QLabel#StatusPill[tone="fire"] {{
    background: {ACCENT};
    color: #fff8f2;
}}
QLabel#StatusPill[tone="warm"] {{
    background: {ACCENT_SOFT};
    color: {ACCENT_DARK};
}}
QLabel#WhisperText {{
    font-size: 19px;
    font-weight: 700;
    color: #fff8ee;
}}
QLabel#WhisperMeta {{
    font-size: 11px;
    color: {GOLD};
    font-weight: 700;
}}
QLabel#BigNumber {{
    font-size: 26px;
    font-weight: 700;
    color: {INK};
}}
QLabel#ProgressLabel {{
    font-size: 12px;
    font-weight: 600;
    color: {ACCENT_DARK};
}}
QLabel#EventTitle {{
    font-size: 11px;
    font-weight: 600;
    color: {INK};
}}
QLabel#EventDetail {{
    font-size: 10px;
    color: {MUTED};
}}
QLabel#EventTime {{
    font-size: 9px;
    color: {FAINT};
    font-family: {MONO_FAMILY};
}}
QLabel#ToastLabel {{
    background: {INK};
    color: #fffaf2;
    border-radius: 12px;
    padding: 9px 16px;
    font-size: 12px;
    font-weight: 600;
}}

/* ---------------- 按钮 ---------------- */
QPushButton {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 6px 12px;
    color: {INK};
    font-size: 13px;
}}
QPushButton:hover {{
    background: #f7efe2;
    border-color: #d9cbb9;
}}
QPushButton:pressed {{
    background: #efe3d3;
}}
QPushButton:disabled {{
    color: #b8ac9c;
    background: #f5efe6;
    border-color: #ece2d4;
}}
QPushButton[variant="primary"] {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
    color: #fffaf5;
    font-weight: 700;
}}
QPushButton[variant="primary"]:hover {{
    background: #c9552e;
    border-color: #c9552e;
}}
QPushButton[variant="primary"]:pressed {{
    background: {ACCENT_DARK};
}}
QPushButton[variant="primary"]:disabled {{
    background: #edcdbb;
    border-color: #edcdbb;
    color: #fff8f0;
}}
QPushButton[variant="dark"] {{
    background: {INK};
    border: 1px solid {INK};
    color: #fff8ee;
    font-weight: 700;
}}
QPushButton[variant="dark"]:hover {{
    background: #2f2921;
    border-color: #2f2921;
}}
QPushButton[variant="soft"] {{
    background: {ACCENT_SOFT};
    border: 1px solid #f2d2bf;
    color: {ACCENT_DARK};
    font-weight: 600;
}}
QPushButton[variant="soft"]:hover {{
    background: #f8dccb;
}}
QPushButton[variant="soft"]:disabled {{
    background: #f6ece3;
    border-color: #efe2d6;
    color: #c5b3a2;
}}
QPushButton[variant="ghost"] {{
    background: transparent;
    border: 1px solid transparent;
    color: {MUTED};
}}
QPushButton[variant="ghost"]:hover {{
    background: #f1e8db;
    color: {INK};
}}
QPushButton[variant="danger"] {{
    background: {DANGER_SOFT};
    border: 1px solid #f0cfc8;
    color: {DANGER};
}}
QPushButton[variant="danger"]:hover {{
    background: #f5dcd6;
}}
QPushButton[variant="chip"] {{
    background: #f6efe3;
    border: 1px solid #ecdfce;
    border-radius: 12px;
    padding: 3px 9px;
    font-size: 10.5px;
    font-weight: 600;
    color: #5d5448;
}}
QPushButton[variant="chip"]:hover {{
    background: #efe2d0;
}}
QPushButton[variant="chip"][active="true"] {{
    background: {ACCENT_SOFT};
    border-color: #eebfa6;
    color: {ACCENT_DARK};
}}
QPushButton[variant="chip"]:disabled {{
    color: #bfb3a3;
    background: #faf6ef;
    border-color: #f0e7da;
}}
QPushButton[variant="tool"] {{
    min-width: 50px;
    padding: 7px 5px;
    border-radius: 13px;
    border: 1px solid {LINE};
    background: transparent;
    color: #5f594c;
    font-size: 10px;
    font-weight: 600;
}}
QPushButton[variant="tool"]:hover {{
    background: {SURFACE};
    border-color: #d9cbb9;
    color: {INK};
}}
QPushButton[variant="tool"][active="true"] {{
    background: #fbe6c9;
    border-color: #e9c27a;
    color: #7d5514;
}}
QPushButton[variant="tool"]:disabled {{
    color: #c3b8a8;
    background: transparent;
    border-color: #eee4d6;
}}
QPushButton[variant="whisper"] {{
    background: rgba(245, 240, 230, 20);
    border: 1px solid rgba(245, 240, 230, 56);
    border-radius: 13px;
    color: #f5efe2;
    font-size: 11px;
    font-weight: 600;
    padding: 5px 11px;
}}
QPushButton[variant="whisper"]:hover {{
    background: {ACCENT};
    border-color: {ACCENT};
}}
QPushButton[variant="whisperGhost"] {{
    background: transparent;
    border: 1px solid transparent;
    color: #a9a294;
    font-size: 11px;
    padding: 5px 8px;
}}
QPushButton[variant="whisperGhost"]:hover {{
    color: #f5efe2;
    background: rgba(245, 240, 230, 20);
}}
QFrame#WhisperCard QPushButton:disabled {{
    background: rgba(245, 240, 230, 8);
    border-color: rgba(245, 240, 230, 20);
    color: #6f695d;
}}
QPushButton[size="sm"] {{
    padding: 4px 9px;
    font-size: 11px;
    border-radius: 9px;
}}
QPushButton[size="lg"] {{
    padding: 11px 18px;
    font-size: 13px;
    font-weight: 700;
    border-radius: 16px;
}}
QPushButton#DockEnd {{
    padding: 3px 8px;
    font-size: 10px;
    color: {MUTED};
}}

/* ---------------- 输入与表单 ---------------- */
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 9px;
    padding: 6px 10px;
    color: {INK};
    selection-background-color: {ACCENT_SOFT};
    selection-color: {INK};
}}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox {{
    padding-right: 24px;
    min-height: 22px;
    font-size: 11px;
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 4px;
    selection-background-color: {ACCENT_SOFT};
    selection-color: {INK};
    outline: 0;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 16px;
    border: none;
    background: transparent;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: #e9dfd1;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
    background: {SURFACE};
    border: 2px solid {ACCENT};
}}
QSlider::handle:horizontal:hover {{
    background: {ACCENT_SOFT};
}}
QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {INK};
    font-size: 13px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid #d4c4b1;
    background: {SURFACE};
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
}}
QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 9px;
    border: 1px solid #d4c4b1;
    background: {SURFACE};
}}
QRadioButton::indicator:checked {{
    border: 4px solid {ACCENT};
    background: {SURFACE};
}}
QTabWidget::pane {{
    border: none;
    background: transparent;
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 8px 14px;
    margin-right: 4px;
    color: {MUTED};
    font-size: 13px;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    color: {ACCENT_DARK};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover {{
    color: {INK};
}}
QGroupBox {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 14px;
    margin-top: 16px;
    padding: 16px 16px 14px 16px;
    font-size: 13px;
    font-weight: 700;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: 2px;
    padding: 0 4px;
    background: {BG};
    color: {MUTED};
}}

/* ---------------- 滚动条 / 进度条 / 提示 ---------------- */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #d9ccba;
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #c7b6a1;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #d9ccba;
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QProgressBar {{
    border: none;
    background: #ece2d4;
    border-radius: 2px;
    height: 5px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 2px;
}}
QProgressBar[level="idle"]::chunk {{
    background: {INK};
}}
QProgressBar[level="warm"]::chunk {{
    background: #e39a24;
}}
QProgressBar[level="hot"]::chunk {{
    background: {ACCENT};
}}
QToolTip {{
    background: {INK};
    color: #fffaf2;
    border: none;
    padding: 5px 8px;
    font-size: 11px;
}}
QSplitter::handle {{
    background: transparent;
    width: 7px;
}}
QMenu {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 6px;
}}
QMenu::item {{
    padding: 6px 18px;
    border-radius: 6px;
}}
QMenu::item:selected {{
    background: {ACCENT_SOFT};
    color: {ACCENT_DARK};
}}
QListWidget {{
    background: transparent;
    border: none;
    outline: 0;
}}
QListWidget::item {{
    border-radius: 10px;
    padding: 8px 10px;
    color: {INK};
}}
QListWidget::item:hover {{
    background: #f5eee2;
}}
QListWidget::item:selected {{
    background: {ACCENT_SOFT};
    color: {ACCENT_DARK};
}}
"""

QSS = _QSS_TEMPLATE

# 缩放聚焦“阅读内容”字号（大字提词/耳返/稿件列表/实时听到等），顶栏、控制坞、侧栏看板保持固定尺寸，
# 这样在小屏（1280×800 等）上放大字号也不会造成按钮截断或三栏溢出；
# 注意 Qt QSS 的 px 必须是整数，_scale_px_value 会四舍五入
_SCALABLE_SELECTOR_RE = re.compile(
    r"#(?P<name>StageCurText|StagePrevText|StageNextText|StageCurLabel|StageLabel|StageLabelCount|"
    r"CueText|CueIndex|CueSummary|CuePara|CueBadge|CueFoot|"
    r"WhisperText|WhisperMeta|WhisperBrand|HeardText|PartialText|"
    r"EventTitle|EventDetail|EventTime|PanelKicker|SideTitle)\b"
)
_SCALABLE_QSS_PROPS = {"font-size", "letter-spacing"}
_BLOCK_RE = re.compile(r"(?P<selector>[^{}]+)\{(?P<body>[^{}]*)\}")
_DECL_RE = re.compile(r"(?P<prop>[a-zA-Z-]+)\s*:\s*(?P<val>[^;{}]+);")
_PX_RE = re.compile(r"(?<![\w.-])(-?\d+(?:\.\d+)?)px")


def _scale_px_value(value: str, scale: float) -> str:
    def repl(match: re.Match) -> str:
        num = float(match.group(1))
        if abs(num) < 1e-9:
            return "0px"
        scaled = num * scale
        # Qt QSS 的 px 只接受整数；四舍五入且至少 1px，避免出现非法 QSS 被 Qt 整体忽略
        px = max(1, int(round(scaled)))
        return f"{px}px"
    return _PX_RE.sub(repl, value)


def build_qss(scale: float = 1.0) -> str:
    """按界面缩放比例生成 QSS（1.0 时返回原始模板，仅阅读内容字号随缩放变化）。"""
    try:
        factor = float(scale)
    except (TypeError, ValueError):
        factor = 1.0
    if abs(factor - 1.0) < 1e-4:
        return _QSS_TEMPLATE
    factor = max(0.7, min(2.0, factor))

    def scale_decl(match: re.Match) -> str:
        prop = match.group("prop").strip()
        if prop not in _SCALABLE_QSS_PROPS:
            return match.group(0)
        val = _scale_px_value(match.group("val"), factor)
        return f"{prop}: {val};"

    def scale_block(match: re.Match) -> str:
        selector = match.group("selector")
        if not _SCALABLE_SELECTOR_RE.search(selector):
            return match.group(0)
        body = _DECL_RE.sub(scale_decl, match.group("body"))
        return f"{selector}{{{body}}}"

    return _BLOCK_RE.sub(scale_block, _QSS_TEMPLATE)


def apply_theme(app: QApplication, scale: float = 1.0) -> None:
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei UI")
    try:
        factor = max(0.7, min(2.0, float(scale)))
    except (TypeError, ValueError):
        factor = 1.0
    font.setPointSizeF(10.0 * factor)
    app.setFont(font)
    app.setStyleSheet(build_qss(factor))


def apply_ui_scale(app: QApplication, scale: float) -> None:
    """运行时切换界面缩放：只更新全局字体与 QSS，不重建窗口。"""
    apply_theme(app, scale)


def set_style_property(widget: QWidget, name: str, value: str) -> None:
    """修改动态属性并刷新 QSS。"""
    widget.setProperty(name, value)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
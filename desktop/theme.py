"""EarWhisper 原生桌面端视觉主题（暖纸色 + 橙调耳语气质）。"""
from __future__ import annotations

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
SAGE = "#4d7b68"
SAGE_SOFT = "#e6f0ea"
WARN = "#9c6a1d"
WARN_SOFT = "#f8edd7"
DANGER = "#b8483a"
DANGER_SOFT = "#faeae6"

FONT_FAMILY = '"Microsoft YaHei UI", "Segoe UI", "PingFang SC", sans-serif'
MONO_FAMILY = '"Cascadia Mono", Consolas, "Courier New", monospace'

QSS = f"""
* {{
    font-family: {FONT_FAMILY};
    color: {INK};
    outline: 0;
}}
QMainWindow, QDialog, QWidget#RootWidget {{
    background: {BG};
}}
QWidget {{
    font-size: 13px;
}}
QFrame#HeaderBar {{
    background: {SURFACE};
    border: none;
    border-bottom: 1px solid {LINE};
}}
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
QFrame#StageCard {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 18px;
}}
QFrame#CueItem {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 12px;
}}
QFrame#CueItem[state="current"] {{
    background: {ACCENT_SOFT};
    border: 1px solid #f1cdb8;
}}
QFrame#CueItem[state="done"] {{
    background: transparent;
}}
QFrame#CueItem[state="current"] QLabel#CueText {{
    color: {INK};
    font-size: 19px;
    font-weight: 600;
}}
QFrame#CueItem QLabel#CueText {{
    color: #5b5348;
    font-size: 15px;
}}
QFrame#CueItem[state="done"] QLabel#CueText {{
    color: {FAINT};
    font-size: 15px;
}}
QLabel#CueIndex {{
    color: {FAINT};
    font-size: 11px;
    font-family: {MONO_FAMILY};
}}
QFrame#CueItem[state="current"] QLabel#CueIndex {{
    color: {ACCENT_DARK};
    font-weight: 600;
}}
QLabel#BrandTitle {{
    font-size: 17px;
    font-weight: 700;
    color: {INK};
}}
QLabel#BrandSub {{
    font-size: 10px;
    color: {MUTED};
}}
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
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
    background: {SURFACE_ALT};
    color: {MUTED};
    border: 1px solid {LINE};
}}
QLabel#StatusPill[tone="ok"] {{
    background: {SAGE_SOFT};
    color: {SAGE};
    border: 1px solid #cde0d5;
}}
QLabel#StatusPill[tone="warn"] {{
    background: {WARN_SOFT};
    color: {WARN};
    border: 1px solid #ecd9b2;
}}
QLabel#StatusPill[tone="fire"] {{
    background: {ACCENT_SOFT};
    color: {ACCENT_DARK};
    border: 1px solid #f1cdb8;
}}
QLabel#StatusPill[tone="warm"] {{
    background: {ACCENT_SOFT};
    color: {ACCENT_DARK};
    border: 1px solid #f1cdb8;
}}
QLabel#WhisperText {{
    font-size: 20px;
    font-weight: 600;
    color: {INK};
    line-height: 1.5;
}}
QLabel#WhisperMeta {{
    font-size: 11px;
    color: {ACCENT_DARK};
    font-weight: 600;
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
QLabel#HeardText {{
    font-size: 13px;
    color: {INK};
}}
QLabel#PartialText {{
    font-size: 13px;
    color: {ACCENT_DARK};
}}
QLabel#EventTitle {{
    font-size: 12px;
    font-weight: 600;
    color: {INK};
}}
QLabel#EventDetail {{
    font-size: 11px;
    color: {MUTED};
}}
QLabel#EventTime {{
    font-size: 10px;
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
QPushButton {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 7px 14px;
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
    border-radius: 13px;
    padding: 4px 11px;
    font-size: 11px;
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
QPushButton[size="sm"] {{
    padding: 4px 10px;
    font-size: 12px;
    border-radius: 9px;
}}
QPushButton[size="lg"] {{
    padding: 11px 22px;
    font-size: 14px;
    font-weight: 700;
    border-radius: 12px;
}}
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
    padding-right: 26px;
    min-height: 24px;
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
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
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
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
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #d9ccba;
    border-radius: 4px;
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
    height: 8px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #d9ccba;
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QProgressBar {{
    border: none;
    background: #ece2d4;
    border-radius: 3px;
    height: 6px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 3px;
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
    width: 10px;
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


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei UI")
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(QSS)


def set_style_property(widget: QWidget, name: str, value: str) -> None:
    """修改动态属性并刷新 QSS。"""
    widget.setProperty(name, value)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
"""EarWhisper 原生桌面端弹窗：稿本编辑、设置、快捷键、结算。"""
from __future__ import annotations

from typing import Any, Callable, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
    QRadioButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

from .audio import list_audio_devices, record_pcm_clip
from .session_client import ApiClient, AsyncTask
from .theme import ACCENT, MUTED, set_style_property

VOICES = [
    {"id": "xiaoya", "name": "小雅", "style": "清柔女声", "desc": "快速神经语音，自然清晰，卡顿时几乎立刻开口"},
    {"id": "xiaoyu", "name": "小语", "style": "自然女声", "desc": "MeloTTS 神经语音，语气更细腻；配合前瞻预合成也能秒级开口"},
    {"id": "en_lessac", "name": "Lessac", "style": "英文自然女声", "desc": "English Piper 神经语音，朗读英文地道自然；双语稿英文句会自动切换"},
]

HINT_MODES = [
    ("resume_stop", "随讲停止", "重新开口后立刻停止当前提示（当前方案）"),
    ("fixed", "固定字数", "每次提示从卡住位置起按原稿顺序念满设定字数；中文按字、英文按词，字数可直接自定义（1–60）"),
]

SCENES = ["答辩", "致辞", "面试", "汇报", "背诵", "自定义"]


def _hint(text: str, obj: str = "SmallMuted", wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName(obj)
    label.setWordWrap(wrap)
    return label


def _button(text: str, variant: Optional[str] = None, size: Optional[str] = None) -> QPushButton:
    btn = QPushButton(text)
    if variant:
        btn.setProperty("variant", variant)
    if size:
        btn.setProperty("size", size)
    btn.setCursor(Qt.PointingHandCursor)
    return btn


def _card(layout: QVBoxLayout, margins: int = 16, spacing: int = 10) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    inner = QVBoxLayout(frame)
    inner.setContentsMargins(margins, margins, margins, margins)
    inner.setSpacing(spacing)
    layout.addWidget(frame)
    return frame


def _clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
        else:
            child = item.layout()
            if child is not None:
                _clear_layout(child)


class ScriptEditorDialog(QDialog):
    """新建 / 编辑稿本。内置样稿编辑时自动另存为自定义稿本。"""

    def __init__(self, api: ApiClient, script: Optional[dict[str, Any]] = None,
                 force_new: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.api = api
        self.script = script or {}
        self.force_new = bool(force_new or (script or {}).get("source") == "sample")
        self.result_script: Optional[dict[str, Any]] = None
        self._tasks: list[AsyncTask] = []
        self.setWindowTitle("编辑稿本" if script and not self.force_new else "新建稿本")
        self.resize(760, 620)
        self.setMinimumSize(640, 500)
        self._build_ui()
        self._fill()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        title = QLabel("另存为新稿本" if self.script and self.force_new else ("编辑稿本" if self.script else "新建稿本"))
        title.setStyleSheet("font-size: 20px; font-weight: 700;")
        root.addWidget(title)
        root.addWidget(_hint("保存后系统会自动按句拆分为提词提示句，英文与中英双语稿本会自动启用双语识别。"))

        card = QFrame()
        card.setObjectName("Card")
        form = QVBoxLayout(card)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        row = QHBoxLayout()
        row.setSpacing(10)
        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        title_col.addWidget(_hint("标题", "CardTitle", wrap=False))
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("例如：毕业答辩 · 开场陈述")
        title_col.addWidget(self.title_edit)
        row.addLayout(title_col, 3)

        scene_col = QVBoxLayout()
        scene_col.setSpacing(4)
        scene_col.addWidget(_hint("场景", "CardTitle", wrap=False))
        self.scene_combo = QComboBox()
        self.scene_combo.setEditable(True)
        self.scene_combo.addItems(SCENES)
        scene_col.addWidget(self.scene_combo)
        row.addLayout(scene_col, 1)
        form.addLayout(row)

        form.addWidget(_hint("正文", "CardTitle", wrap=False))
        self.text_edit = QTextEdit()
        self.text_edit.setAcceptRichText(False)
        self.text_edit.setPlaceholderText("把演讲稿或背诵材料粘贴到这里，空行分段。\n\n支持中文、英文与中英双语；$500、20%、C++ 等符号会按口播读法规范化对齐。")
        form.addWidget(self.text_edit, 1)

        footer_row = QHBoxLayout()
        self.counter_label = _hint("0 字", "SmallMuted", wrap=False)
        footer_row.addWidget(self.counter_label)
        footer_row.addStretch(1)
        self.status_label = _hint("", "SmallMuted", wrap=False)
        footer_row.addWidget(self.status_label)
        form.addLayout(footer_row)
        root.addWidget(card, 1)

        actions = QHBoxLayout()
        actions.addStretch(1)
        self.cancel_btn = _button("取消")
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn = _button("保存稿本", "primary")
        self.save_btn.clicked.connect(self._save)
        actions.addWidget(self.cancel_btn)
        actions.addWidget(self.save_btn)
        root.addLayout(actions)

        self.text_edit.textChanged.connect(self._update_counter)

    def _fill(self) -> None:
        if not self.script:
            return
        title = str(self.script.get("title") or "")
        if self.force_new and self.script.get("source") == "sample":
            title = f"{title}（我的副本）"
        self.title_edit.setText(title)
        self.scene_combo.setCurrentText(str(self.script.get("scene") or "自定义"))
        self.text_edit.setPlainText(str(self.script.get("raw_text") or ""))
        self._update_counter()

    def _update_counter(self) -> None:
        text = self.text_edit.toPlainText()
        chars = len("".join(text.split()))
        paras = len([p for p in text.splitlines() if p.strip()])
        self.counter_label.setText(f"{chars} 字 · {paras} 段")

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.save_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(not busy)
        self.title_edit.setEnabled(not busy)
        self.scene_combo.setEnabled(not busy)
        self.text_edit.setEnabled(not busy)
        self.status_label.setText(message)

    def _run(self, fn: Callable[[], Any], on_ok: Callable[[Any], None], on_err: Optional[Callable[[str], None]] = None) -> None:
        task = AsyncTask(fn, self)
        self._tasks.append(task)

        def _ok(result: Any) -> None:
            on_ok(result)

        def _fail(message: str) -> None:
            if on_err:
                on_err(message)
            else:
                QMessageBox.warning(self, "操作失败", message)

        task.succeeded.connect(_ok)
        task.failed.connect(_fail)
        task.finished.connect(lambda: self._tasks.remove(task) if task in self._tasks else None)
        task.start()

    def _save(self) -> None:
        title = self.title_edit.text().strip() or "未命名稿件"
        scene = self.scene_combo.currentText().strip() or "自定义"
        text = self.text_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "稿本内容不能为空", "请先输入要讲的正文。")
            self.text_edit.setFocus()
            return
        self._set_busy(True, "正在保存并拆分提示句…")
        script_id = str(self.script.get("id") or "")
        if script_id and not self.force_new:
            fn = lambda: self.api.update_script(script_id, title, text, scene)
        else:
            fn = lambda: self.api.create_script(title, text, scene)

        def _done(script: dict) -> None:
            self._set_busy(False, "")
            self.result_script = script
            self.accept()

        def _error(message: str) -> None:
            self._set_busy(False, "保存失败")
            QMessageBox.warning(self, "保存失败", message)

        self._run(fn, _done, _error)

    def closeEvent(self, event) -> None:  # noqa: N802
        for task in list(self._tasks):
            task.wait(2500)
        super().closeEvent(event)


class SettingsDialog(QDialog):
    """原生设置面板：所有修改即时生效并持久化。"""

    configChanged = pyqtSignal(dict)
    uiChanged = pyqtSignal(dict)
    wsAction = pyqtSignal(dict)
    notify = pyqtSignal(str, str)
    speakerProfileChanged = pyqtSignal()

    def __init__(self, api: ApiClient, config: dict[str, Any], ui_prefs: dict[str, Any],
                 health: dict[str, Any], player: Any, layout: dict[str, Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.api = api
        self.config = dict(config)
        self.ui_prefs = dict(ui_prefs)
        self.health = dict(health or {})
        self.player = player
        self.layout = layout
        self._tasks: list[AsyncTask] = []
        self._devices: dict[str, Any] = {"inputs": [], "outputs": []}
        self._updating = False
        self.setWindowTitle("设置 · EarWhisper")
        self.resize(860, 700)
        self.setMinimumSize(760, 620)
        self._build_ui()
        self._load_devices()
        self._update_voice_desc()
        self._update_hint_controls()
        self._update_speaker_ui()
        self._refresh_model_summary()
        self._refresh_cache_stats()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)
        head = QHBoxLayout()
        title = QLabel("设置")
        title.setStyleSheet("font-size: 21px; font-weight: 700;")
        head.addWidget(title)
        head.addStretch(1)
        root.addLayout(head)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_prompt_tab(), "提词与场景")
        self.tabs.addTab(self._build_voice_tab(), "耳语与音色")
        self.tabs.addTab(self._build_speaker_tab(), "声纹与模型")
        self.tabs.addTab(self._build_device_tab(), "麦克风与设备")

        footer = QHBoxLayout()
        footer.addWidget(_hint("所有改动即时保存并同步到当前会话。快捷键：空格 开始/暂停 · B 切换场景 · [ ] 调阈值", "SmallMuted"))
        footer.addStretch(1)
        close_btn = _button("完成", "primary")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _scroll_tab(self) -> tuple[QWidget, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 12, 10, 16)
        layout.setSpacing(14)
        scroll.setWidget(content)
        return scroll, layout

    def _build_prompt_tab(self) -> QWidget:
        scroll, layout = self._scroll_tab()

        # 使用场景
        group = QGroupBox("使用场景")
        g = QVBoxLayout(group)
        g.setSpacing(8)
        row = QHBoxLayout()
        self.scene_speech = QRadioButton("演讲提词")
        self.scene_recite = QRadioButton("背诵助记")
        self.scene_defense = QRadioButton("答辩模式")
        row.addWidget(self.scene_speech)
        row.addSpacing(18)
        row.addWidget(self.scene_recite)
        row.addSpacing(18)
        row.addWidget(self.scene_defense)
        row.addStretch(1)
        g.addLayout(row)
        self.scene_desc = _hint("")
        g.addWidget(self.scene_desc)
        self.recite_veil_cb = QCheckBox("背诵时遮住稿件（按记忆背诵，可随时点「显示稿件」查看）")
        self.recite_veil_cb.toggled.connect(lambda v: self._emit_ui({"recite_veil": bool(v)}))
        g.addWidget(self.recite_veil_cb)
        reminder_row = QHBoxLayout()
        reminder_row.addWidget(_hint("背诵提醒方式", "CardTitle", wrap=False))
        reminder_row.addStretch(1)
        self.recite_reminder_combo = QComboBox()
        self.recite_reminder_combo.addItem("被动提醒 · 超过阈值自动提示", "passive")
        self.recite_reminder_combo.addItem("主动提醒 · 说「小爱同学，提醒」才提示", "active")
        self.recite_reminder_combo.currentIndexChanged.connect(self._on_recite_reminder_changed)
        self.recite_reminder_combo.setMinimumWidth(280)
        reminder_row.addWidget(self.recite_reminder_combo)
        g.addLayout(reminder_row)
        self.recite_reminder_desc = _hint("")
        g.addWidget(self.recite_reminder_desc)
        self.scene_speech.toggled.connect(self._on_scene_toggled)
        self.scene_recite.toggled.connect(self._on_scene_toggled)
        self.scene_defense.toggled.connect(self._on_scene_toggled)
        layout.addWidget(group)

        # 触发阈值
        group = QGroupBox("耳语触发阈值")
        g = QVBoxLayout(group)
        g.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_hint("停顿超过该时长才触发耳语提示", "Muted"))
        head.addStretch(1)
        self.threshold_value = QLabel("2.0 s")
        self.threshold_value.setStyleSheet(f"color: {ACCENT}; font-size: 17px; font-weight: 700;")
        head.addWidget(self.threshold_value)
        g.addLayout(head)
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(10, 40)  # 1.0s - 4.0s，步长 0.1s
        self.threshold_slider.setSingleStep(1)
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        g.addWidget(self.threshold_slider)
        ticks = QHBoxLayout()
        for text in ("1.0s 更敏感", "1.5s 背诵推荐", "2.0s 推荐", "2.5s 更克制", "4.0s"):
            ticks.addWidget(_hint(text, "SmallMuted", wrap=False))
        ticks.addStretch(1)
        g.addLayout(ticks)
        g.addWidget(_hint("最低可设 1.0 秒：适合背诵和节奏较快的演讲；1.0 秒内短暂换气可能更容易触发提示。", "SmallMuted"))
        layout.addWidget(group)

        # 首次开讲倒计时
        group = QGroupBox("首次开讲倒计时")
        g = QVBoxLayout(group)
        g.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_hint("点开始演讲 / 背诵后先倒计时，再自动开启麦克风", "Muted"))
        head.addStretch(1)
        self.countdown_value = QLabel("3 秒")
        self.countdown_value.setStyleSheet(f"color: {ACCENT}; font-size: 17px; font-weight: 700;")
        head.addWidget(self.countdown_value)
        g.addLayout(head)
        self.countdown_slider = QSlider(Qt.Horizontal)
        self.countdown_slider.setRange(0, 10)
        self.countdown_slider.setSingleStep(1)
        self.countdown_slider.setPageStep(1)
        self.countdown_slider.valueChanged.connect(self._on_countdown_changed)
        g.addWidget(self.countdown_slider)
        ticks = QHBoxLayout()
        for text in ("0 秒立即开始", "3 秒推荐", "10 秒从容准备"):
            ticks.addWidget(_hint(text, "SmallMuted", wrap=False))
        ticks.addStretch(1)
        g.addLayout(ticks)
        g.addWidget(_hint("每次重新开讲都会生效；倒计时期间显示并语音播报数字，可按 Esc 或点「取消倒计时」中止。", "SmallMuted"))
        layout.addWidget(group)

        # 提示策略
        group = QGroupBox("提示策略与提醒次数")
        g = QVBoxLayout(group)
        g.setSpacing(10)
        mode_row = QHBoxLayout()
        mode_row.addWidget(_hint("提示模式", "CardTitle", wrap=False))
        mode_row.addStretch(1)
        self.hint_mode_combo = QComboBox()
        for mode_id, label, _ in HINT_MODES:
            self.hint_mode_combo.addItem(label, mode_id)
        self.hint_mode_combo.currentIndexChanged.connect(self._on_hint_mode_changed)
        self.hint_mode_combo.setMinimumWidth(190)
        mode_row.addWidget(self.hint_mode_combo)
        g.addLayout(mode_row)
        self.hint_mode_desc = _hint("")
        g.addWidget(self.hint_mode_desc)

        hint_len_row = QHBoxLayout()
        hint_len_row.addWidget(_hint("固定提示字数（可自定义 1–60）", "CardTitle", wrap=False))
        hint_len_row.addStretch(1)
        self.hint_chars_spin = QSpinBox()
        self.hint_chars_spin.setRange(1, 60)
        self.hint_chars_spin.setSingleStep(1)
        self.hint_chars_spin.setSuffix(" 字 / 词")
        self.hint_chars_spin.setMinimumWidth(110)
        self.hint_chars_spin.valueChanged.connect(self._on_hint_chars_spin_changed)
        hint_len_row.addWidget(self.hint_chars_spin)
        self.hint_chars_value = self.hint_chars_spin
        g.addLayout(hint_len_row)
        self.hint_chars_slider = QSlider(Qt.Horizontal)
        self.hint_chars_slider.setRange(1, 60)
        self.hint_chars_slider.valueChanged.connect(self._on_hint_chars_changed)
        g.addWidget(self.hint_chars_slider)
        ticks = QHBoxLayout()
        for text in ("1 极简", "16 推荐", "60 完整"):
            ticks.addWidget(_hint(text, "SmallMuted", wrap=False))
        ticks.addStretch(1)
        g.addLayout(ticks)

        repeat_row = QHBoxLayout()
        repeat_row.addWidget(_hint("同一轮停顿最多提醒", "CardTitle", wrap=False))
        repeat_row.addStretch(1)
        self.repeat_combo = QComboBox()
        self.repeat_combo.addItem("1 次 · 克制", 1)
        self.repeat_combo.addItem("2 次 · 推荐", 2)
        self.repeat_combo.addItem("3 次 · 背诵推荐", 3)
        self.repeat_combo.currentIndexChanged.connect(self._on_repeat_changed)
        repeat_row.addWidget(self.repeat_combo)
        g.addLayout(repeat_row)
        self.whisper_enabled_cb = QCheckBox("启用耳语提示（关闭后只跟踪进度、不出声，适合彩排走位）")
        self.whisper_enabled_cb.toggled.connect(lambda v: self._emit_config({"whisper_enabled": bool(v)}))
        g.addWidget(self.whisper_enabled_cb)
        layout.addWidget(group)
        layout.addStretch(1)
        return scroll

    def _build_voice_tab(self) -> QWidget:
        scroll, layout = self._scroll_tab()

        group = QGroupBox("耳语音色与听感")
        g = QVBoxLayout(group)
        g.setSpacing(10)
        row = QHBoxLayout()
        row.addWidget(_hint("音色", "CardTitle", wrap=False))
        row.addStretch(1)
        self.voice_combo = QComboBox()
        self._fill_voices()
        self.voice_combo.currentIndexChanged.connect(self._on_voice_changed)
        self.voice_combo.setMinimumWidth(210)
        row.addWidget(self.voice_combo)
        self.speed_combo = QComboBox()
        self.speed_combo.addItem("稍慢", -1)
        self.speed_combo.addItem("标准", 0)
        self.speed_combo.addItem("稍快", 1)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        row.addWidget(self.speed_combo)
        self.preview_btn = _button("试听", "soft", "sm")
        self.preview_btn.clicked.connect(self._preview_voice)
        row.addWidget(self.preview_btn)
        g.addLayout(row)
        self.voice_desc = _hint("")
        g.addWidget(self.voice_desc)
        g.addWidget(_hint("耳语版通常比正常语速略慢一点更清楚；双语稿英文句会自动切换英文音色。", "SmallMuted"))

        self.auto_whisper_cb = QCheckBox("自动播放耳语（关闭后只在右侧显示提示文字，点「重播」才出声）")
        self.auto_whisper_cb.toggled.connect(lambda v: self._emit_ui({"auto_whisper": bool(v)}))
        g.addWidget(self.auto_whisper_cb)
        layout.addWidget(group)

        group = QGroupBox("音量与声道")
        g = QVBoxLayout(group)
        g.setSpacing(10)
        vol_row = QHBoxLayout()
        vol_row.addWidget(_hint("耳语音量", "CardTitle", wrap=False))
        vol_row.addStretch(1)
        self.volume_value = QLabel("85%")
        self.volume_value.setStyleSheet(f"color: {ACCENT}; font-weight: 700;")
        vol_row.addWidget(self.volume_value)
        g.addLayout(vol_row)
        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        g.addWidget(self.volume_slider)
        pan_row = QHBoxLayout()
        pan_row.addWidget(_hint("播放声道", "CardTitle", wrap=False))
        pan_row.addStretch(1)
        self.pan_combo = QComboBox()
        self.pan_combo.addItem("仅左耳", "left")
        self.pan_combo.addItem("双耳", "both")
        self.pan_combo.addItem("仅右耳", "right")
        self.pan_combo.currentIndexChanged.connect(self._on_pan_changed)
        pan_row.addWidget(self.pan_combo)
        g.addLayout(pan_row)
        g.addWidget(_hint("戴双耳时只让一只耳听提词，另一只耳留给现场；单耳佩戴请选择对应的那一侧。", "SmallMuted"))
        layout.addWidget(group)
        layout.addStretch(1)
        return scroll

    def _build_speaker_tab(self) -> QWidget:
        scroll, layout = self._scroll_tab()

        group = QGroupBox("声纹门控 · 只跟随你自己的声音")
        g = QVBoxLayout(group)
        g.setSpacing(10)
        self.speaker_status_label = _hint("", "Muted")
        g.addWidget(self.speaker_status_label)
        self.speaker_enable_cb = QCheckBox("启用人声门控：非讲者声音不推进进度，避免旁人或主持人插话误触发")
        self.speaker_enable_cb.toggled.connect(lambda v: self._emit_config({"speaker_enabled": bool(v)}))
        g.addWidget(self.speaker_enable_cb)
        th_row = QHBoxLayout()
        th_row.addWidget(_hint("相似度阈值", "CardTitle", wrap=False))
        th_row.addStretch(1)
        self.speaker_threshold_value = QLabel("0.36")
        self.speaker_threshold_value.setStyleSheet(f"color: {ACCENT}; font-weight: 700;")
        th_row.addWidget(self.speaker_threshold_value)
        g.addLayout(th_row)
        self.speaker_threshold_slider = QSlider(Qt.Horizontal)
        self.speaker_threshold_slider.setRange(20, 60)
        self.speaker_threshold_slider.valueChanged.connect(self._on_speaker_threshold_changed)
        g.addWidget(self.speaker_threshold_slider)
        ticks = QHBoxLayout()
        for text in ("0.20 宽松", "0.36 推荐", "0.60 严格"):
            ticks.addWidget(_hint(text, "SmallMuted", wrap=False))
        ticks.addStretch(1)
        g.addLayout(ticks)
        self.speaker_note = _hint("")
        g.addWidget(self.speaker_note)

        btns = QHBoxLayout()
        self.remember_btn = _button("重新记住我的声音", "soft", "sm")
        self.remember_btn.setToolTip("不依赖预录档案，立即用接下来的语音重新注册本场声纹")
        self.remember_btn.clicked.connect(self._remember_speaker)
        self.reset_saved_btn = _button("按预录声纹重置", None, "sm")
        self.reset_saved_btn.clicked.connect(lambda: self.wsAction.emit({"type": "speaker_reset", "use_saved_profile": True}))
        self.reset_live_btn = _button("重置本场声纹", None, "sm")
        self.reset_live_btn.clicked.connect(lambda: self.wsAction.emit({"type": "speaker_reset", "use_saved_profile": False}))
        btns.addWidget(self.remember_btn)
        btns.addWidget(self.reset_saved_btn)
        btns.addWidget(self.reset_live_btn)
        btns.addStretch(1)
        g.addLayout(btns)

        profile_btns = QHBoxLayout()
        self.enroll_btn = _button("录入 3 秒预录声纹", "soft", "sm")
        self.enroll_btn.clicked.connect(self._enroll_speaker)
        self.clear_profile_btn = _button("清除预录声纹", "danger", "sm")
        self.clear_profile_btn.clicked.connect(self._clear_profile)
        profile_btns.addWidget(self.enroll_btn)
        profile_btns.addWidget(self.clear_profile_btn)
        profile_btns.addStretch(1)
        g.addLayout(profile_btns)
        self.enroll_status = _hint("预录声纹会保存在本机 data/speaker_profile.json，开场即锁定本人声音；不预录也可在朗读第 2 秒左右自动记住声音。", "SmallMuted")
        g.addWidget(self.enroll_status)
        layout.addWidget(group)

        group = QGroupBox("提词大脑")
        g = QVBoxLayout(group)
        g.setSpacing(8)
        brain_row = QHBoxLayout()
        brain_row.addWidget(_hint("提示句生成方式", "CardTitle", wrap=False))
        brain_row.addStretch(1)
        self.llm_combo = QComboBox()
        self.llm_combo.addItem("自动（优先本地 LLM，失败原句直提）", "auto")
        self.llm_combo.addItem("本地 Ollama", "ollama")
        self.llm_combo.addItem("云端 API", "api")
        self.llm_combo.addItem("原句直提（最快）", "script")
        self.llm_combo.currentIndexChanged.connect(self._on_llm_changed)
        self.llm_combo.setMinimumWidth(250)
        brain_row.addWidget(self.llm_combo)
        self.refresh_llm_btn = _button("重新检测本地模型", None, "sm")
        self.refresh_llm_btn.clicked.connect(self._refresh_llm)
        brain_row.addWidget(self.refresh_llm_btn)
        g.addLayout(brain_row)
        self.llm_status_label = _hint("", "SmallMuted")
        g.addWidget(self.llm_status_label)
        layout.addWidget(group)

        group = QGroupBox("本地链路与模型状态")
        g = QVBoxLayout(group)
        g.setSpacing(6)
        self.model_grid = QGridLayout()
        self.model_grid.setHorizontalSpacing(18)
        self.model_grid.setVerticalSpacing(6)
        g.addLayout(self.model_grid)
        layout.addWidget(group)
        layout.addStretch(1)
        return scroll

    def _build_device_tab(self) -> QWidget:
        scroll, layout = self._scroll_tab()

        group = QGroupBox("音频设备")
        g = QVBoxLayout(group)
        g.setSpacing(10)
        self.device_status = _hint("", "SmallMuted")
        g.addWidget(self.device_status)
        in_row = QHBoxLayout()
        in_row.addWidget(_hint("收音麦克风", "CardTitle", wrap=False))
        in_row.addStretch(1)
        self.mic_combo = QComboBox()
        self.mic_combo.setMinimumWidth(320)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_changed)
        in_row.addWidget(self.mic_combo)
        g.addLayout(in_row)
        out_row = QHBoxLayout()
        out_row.addWidget(_hint("耳语输出耳机", "CardTitle", wrap=False))
        out_row.addStretch(1)
        self.output_combo = QComboBox()
        self.output_combo.setMinimumWidth(320)
        self.output_combo.currentIndexChanged.connect(self._on_output_changed)
        out_row.addWidget(self.output_combo)
        g.addLayout(out_row)
        refresh_row = QHBoxLayout()
        refresh_row.addWidget(_hint("修改设备后立即生效；正在收音时会先停止，再按新设备重新开始。", "SmallMuted"))
        refresh_row.addStretch(1)
        refresh_btn = _button("刷新设备列表", None, "sm")
        refresh_btn.clicked.connect(self._load_devices)
        refresh_row.addWidget(refresh_btn)
        g.addLayout(refresh_row)
        self.echo_guard_cb = QCheckBox("耳返播报期间智能防回声（推荐开启：继续采集随讲语音，同时抑制播放回声自触发）")
        self.echo_guard_cb.setToolTip("播报时不再把麦克风整段静音，而是用本地参考回声抑制抵消耳返漏音，讲者开口即可被打断和识别")
        self.echo_guard_cb.toggled.connect(lambda v: self._emit_ui({"echo_guard": bool(v)}))
        g.addWidget(self.echo_guard_cb)
        layout.addWidget(group)

        group = QGroupBox("演示与本地数据")
        g = QVBoxLayout(group)
        g.setSpacing(10)
        self.demo_mode_cb = QCheckBox("启用演示注入（提词台显示「讲一句 / 跳稿 / 改口」与小爱同学指令按钮，无需真实麦克风收音）")
        self.demo_mode_cb.toggled.connect(lambda v: self._emit_ui({"demo_mode": bool(v)}))
        g.addWidget(self.demo_mode_cb)
        g.addWidget(_hint("演示注入会把模拟文本当成真实识别结果送入对齐与提词链路，适合答辩现场演示和投屏排障。", "SmallMuted"))

        self.runtime_info_label = _hint("", "SmallMuted")
        g.addWidget(self.runtime_info_label)
        cache_row = QHBoxLayout()
        self.cache_label = _hint("TTS 缓存：读取中…", "SmallMuted")
        cache_row.addWidget(self.cache_label)
        cache_row.addStretch(1)
        refresh_cache_btn = _button("刷新", None, "sm")
        refresh_cache_btn.clicked.connect(self._refresh_cache_stats)
        clear_cache_btn = _button("清理缓存", "danger", "sm")
        clear_cache_btn.clicked.connect(self._clear_cache)
        cache_row.addWidget(refresh_cache_btn)
        cache_row.addWidget(clear_cache_btn)
        g.addLayout(cache_row)
        layout.addWidget(group)
        layout.addStretch(1)
        return scroll

    # ------------------------------------------------------------------ 数据填充
    def _fill_voices(self) -> None:
        voices = []
        tts = (self.health.get("models") or {}).get("tts") or {}
        raw_voices = tts.get("voices") or []
        if isinstance(raw_voices, list) and raw_voices:
            for item in raw_voices:
                if isinstance(item, dict) and item.get("id"):
                    voices.append(item)
                elif isinstance(item, str):
                    match = next((v for v in VOICES if v["id"] == item), None)
                    voices.append(match or {"id": item, "name": item, "style": "", "desc": ""})
        if not voices:
            voices = list(VOICES)
        # 保证三个常见音色都在列表中
        known = {str(v.get("id")) for v in voices}
        for fallback in VOICES:
            if fallback["id"] not in known:
                voices.append(dict(fallback))
        self._voices = voices
        self.voice_combo.blockSignals(True)
        self.voice_combo.clear()
        for voice in voices:
            label = f"{voice.get('name') or voice.get('id')} · {voice.get('style') or ''}".strip(" ·")
            self.voice_combo.addItem(label, str(voice.get("id")))
        idx = self.voice_combo.findData(str(self.config.get("voice") or "xiaoya"))
        if idx < 0:
            idx = 0
        self.voice_combo.setCurrentIndex(idx)
        self.voice_combo.blockSignals(False)

    def _sync_controls(self) -> None:
        """用 self.config / self.ui_prefs 刷新所有控件初始值。"""
        self._updating = True
        c = self.config
        u = self.ui_prefs
        scene = str(c.get("scene_mode") or "speech")
        self.scene_speech.setChecked(scene == "speech")
        self.scene_recite.setChecked(scene == "recite")
        self.scene_defense.setChecked(scene == "defense")
        self.recite_veil_cb.setChecked(bool(u.get("recite_veil", True)))
        self.recite_veil_cb.setEnabled(scene == "recite")
        reminder = str(c.get("recite_reminder_mode") or "passive")
        ridx = self.recite_reminder_combo.findData(reminder)
        self.recite_reminder_combo.setCurrentIndex(ridx if ridx >= 0 else 0)
        self.recite_reminder_combo.setEnabled(scene == "recite")
        self._update_recite_reminder_desc()
        self.threshold_slider.setValue(int(round(float(c.get("threshold") or 2.0) * 10)))
        self.threshold_value.setText(f"{float(c.get('threshold') or 2.0):.1f} s")
        cd = max(0, min(10, int(round(float(u.get("start_countdown", 3) or 0)))))
        self.countdown_slider.setValue(cd)
        self.countdown_value.setText(f"{cd} 秒")
        mode = str(c.get("hint_mode") or "resume_stop")
        midx = self.hint_mode_combo.findData(mode)
        self.hint_mode_combo.setCurrentIndex(midx if midx >= 0 else 0)
        hint_val = max(1, min(60, int(c.get("hint_chars") or 16)))
        self.hint_chars_slider.setValue(hint_val)
        self.hint_chars_spin.setValue(hint_val)
        ridx = self.repeat_combo.findData(int(c.get("repeat_limit") or 2))
        self.repeat_combo.setCurrentIndex(ridx if ridx >= 0 else 1)
        self.whisper_enabled_cb.setChecked(bool(c.get("whisper_enabled", True)))
        idx = self.voice_combo.findData(str(c.get("voice") or "xiaoya"))
        if idx >= 0:
            self.voice_combo.setCurrentIndex(idx)
        sidx = self.speed_combo.findData(int(c.get("speed") or 0))
        self.speed_combo.setCurrentIndex(sidx if sidx >= 0 else 1)
        self.auto_whisper_cb.setChecked(bool(u.get("auto_whisper", True)))
        self.volume_slider.setValue(int(round(float(u.get("whisper_volume", 0.85)) * 100)))
        self.volume_value.setText(f"{int(round(float(u.get('whisper_volume', 0.85)) * 100))}%")
        pidx = self.pan_combo.findData(str(u.get("whisper_pan") or "both"))
        self.pan_combo.setCurrentIndex(pidx if pidx >= 0 else 1)
        self.speaker_enable_cb.setChecked(bool(c.get("speaker_enabled", True)))
        self.speaker_threshold_slider.setValue(int(round(float(c.get("speaker_threshold") or 0.36) * 100)))
        self.speaker_threshold_value.setText(f"{float(c.get('speaker_threshold') or 0.36):.2f}")
        lidx = self.llm_combo.findData(str(c.get("llm_mode") or "auto"))
        self.llm_combo.setCurrentIndex(lidx if lidx >= 0 else 0)
        self.demo_mode_cb.setChecked(bool(u.get("demo_mode", False)))
        if hasattr(self, "echo_guard_cb"):
            self.echo_guard_cb.setChecked(bool(u.get("echo_guard", True)))
        self._updating = False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._load_devices()
        self._sync_controls()
        self._update_scene_desc()
        self._update_recite_reminder_desc()
        self._update_hint_controls()
        self._update_voice_desc()
        self._update_speaker_ui()
        self._refresh_model_summary()
        self._refresh_runtime_info()

    # ------------------------------------------------------------------ 配置事件
    def _emit_config(self, patch: dict[str, Any]) -> None:
        if self._updating:
            return
        self.config.update(patch)
        self.configChanged.emit(dict(patch))

    def _emit_ui(self, patch: dict[str, Any]) -> None:
        if self._updating:
            return
        self.ui_prefs.update(patch)
        self.uiChanged.emit(dict(patch))

    def _on_scene_toggled(self, checked: bool) -> None:
        if self._updating or not checked:
            return
        if self.scene_defense.isChecked():
            mode = "defense"
        elif self.scene_recite.isChecked():
            mode = "recite"
        else:
            mode = "speech"
        patch: dict[str, Any] = {"scene_mode": mode}
        if mode == "recite":
            if int(self.config.get("repeat_limit") or 2) == 2:
                patch["repeat_limit"] = 3
        self.config.update(patch)
        self.configChanged.emit(dict(patch))
        self.recite_veil_cb.setEnabled(mode == "recite")
        self.recite_reminder_combo.setEnabled(mode == "recite")
        self._sync_controls()
        self._update_scene_desc()
        self._update_recite_reminder_desc()
        self._update_hint_controls()

    def _update_scene_desc(self) -> None:
        if self.scene_defense.isChecked():
            self.scene_desc.setText("答辩模式：一键开始全程录音，结束时自动离线转写、声纹区分学生与评委，并结合答辩稿生成结构化答辩纪要。")
        elif self.scene_recite.isChecked():
            self.scene_desc.setText("遮稿背诵：按「3 字 → 8 字 → 完整句子」递进提示，第三次提醒补齐当前句。")
        else:
            self.scene_desc.setText("看稿跟读：实时对齐稿件，停顿超过阈值时轻声提示下一句，重新开口后自动收起耳语。")

    def _update_recite_reminder_desc(self) -> None:
        mode = str(self.recite_reminder_combo.currentData() or "passive")
        if mode == "active":
            self.recite_reminder_desc.setText(
                "主动提醒：关闭自动卡顿提示，不会在停顿时主动出声；只有说「小爱同学，提醒」（或先喊「小爱同学」再说「提醒」）才提示接下来未背诵部分。"
            )
        else:
            self.recite_reminder_desc.setText(
                "被动提醒：停顿超过阈值自动轻声提醒；也可以随时说「小爱同学，提醒」手动获取提示。"
            )

    def _on_recite_reminder_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        mode = str(self.recite_reminder_combo.itemData(index) or "passive")
        self._emit_config({"recite_reminder_mode": mode})
        self._update_recite_reminder_desc()

    def _on_threshold_changed(self, value: int) -> None:
        seconds = round(value / 10.0, 1)
        self.threshold_value.setText(f"{seconds:.1f} s")
        self._emit_config({"threshold": seconds})

    def _on_countdown_changed(self, value: int) -> None:
        seconds = max(0, min(10, int(value)))
        self.countdown_value.setText(f"{seconds} 秒")
        self._emit_ui({"start_countdown": seconds})

    def _on_hint_mode_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        mode = str(self.hint_mode_combo.itemData(index) or "resume_stop")
        self._emit_config({"hint_mode": mode})
        self._update_hint_controls()

    def _update_hint_controls(self) -> None:
        mode = str(self.hint_mode_combo.currentData() or "resume_stop")
        meta = next((m for m in HINT_MODES if m[0] == mode), HINT_MODES[0])
        self.hint_mode_desc.setText(meta[2])
        uses_len = mode == "fixed"
        self.hint_chars_slider.setEnabled(uses_len)
        self.hint_chars_spin.setEnabled(uses_len)
        self.hint_chars_slider.setToolTip(
            "固定提示字数：中文按字、英文按词，从卡住位置起念满设定长度；即使重新开口也会读完。" if uses_len else ""
        )

    def _on_hint_chars_changed(self, value: int) -> None:
        value = max(1, min(60, int(value)))
        if self.hint_chars_spin.value() != value:
            self.hint_chars_spin.blockSignals(True)
            self.hint_chars_spin.setValue(value)
            self.hint_chars_spin.blockSignals(False)
        if self._updating:
            return
        self._emit_config({"hint_chars": int(value)})

    def _on_hint_chars_spin_changed(self, value: int) -> None:
        value = max(1, min(60, int(value)))
        if self.hint_chars_slider.value() != value:
            self.hint_chars_slider.blockSignals(True)
            self.hint_chars_slider.setValue(value)
            self.hint_chars_slider.blockSignals(False)
        if self._updating:
            return
        self._emit_config({"hint_chars": int(value)})

    def _hint_unit(self) -> str:
        return "字 / 词"

    def _on_repeat_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_config({"repeat_limit": int(self.repeat_combo.itemData(index) or 2)})

    def _on_voice_changed(self, index: int) -> None:
        if index < 0 or self._updating:
            return
        self._emit_config({"voice": str(self.voice_combo.itemData(index) or "xiaoya")})
        self._update_voice_desc()

    def _update_voice_desc(self) -> None:
        voice_id = str(self.voice_combo.currentData() or "xiaoya")
        meta = next((v for v in VOICES if v["id"] == voice_id), None)
        self.voice_desc.setText((meta or {}).get("desc") or "使用本地神经语音合成耳语提示。")

    def _on_speed_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_config({"speed": int(self.speed_combo.itemData(index) or 0)})

    def _preview_voice(self) -> None:
        voice = str(self.voice_combo.currentData() or "xiaoya")
        speed = int(self.speed_combo.currentData() or 0)
        self.preview_btn.setEnabled(False)
        self.preview_btn.setText("合成中…")

        def _fail(message: str) -> None:
            self.preview_btn.setEnabled(True)
            self.preview_btn.setText("试听")
            self.notify.emit(f"试听失败：{message}", "error")

        def _ok(result: dict) -> None:
            self.preview_btn.setEnabled(True)
            self.preview_btn.setText("试听")
            if not result.get("ok") or not result.get("audio_url"):
                self.notify.emit(str(result.get("error") or "本地语音合成暂不可用"), "error")
                return
            try:
                data = self.api.fetch_audio(str(result["audio_url"]))
            except Exception as exc:
                self.notify.emit(f"获取试听音频失败：{exc}", "error")
                return
            self.player.play_wav_bytes(data, f"preview-{voice}-{speed}")
            self.notify.emit("正在试听当前音色", "ok")

        self._run(lambda: self.api.tts_preview(voice, speed), _ok, _fail)

    def _on_volume_changed(self, value: int) -> None:
        self.volume_value.setText(f"{value}%")
        self._emit_ui({"whisper_volume": round(value / 100.0, 2)})

    def _on_pan_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_ui({"whisper_pan": str(self.pan_combo.itemData(index) or "both")})

    def _on_speaker_threshold_changed(self, value: int) -> None:
        th = round(value / 100.0, 2)
        self.speaker_threshold_value.setText(f"{th:.2f}")
        self._emit_config({"speaker_threshold": th})
        self._update_speaker_ui()

    def _on_llm_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_config({"llm_mode": str(self.llm_combo.currentData() or "auto")})

    # ------------------------------------------------------------------ 声纹
    def _speaker_model(self) -> dict[str, Any]:
        models = self.health.get("models") or {}
        return dict(models.get("speaker") or {})

    def _update_speaker_ui(self) -> None:
        model = self._speaker_model()
        available = bool(model.get("available"))
        profile = dict(model.get("profile") or {})
        has_profile = bool(profile.get("has_profile"))
        self.speaker_enable_cb.setEnabled(available)
        self.speaker_threshold_slider.setEnabled(available)
        self.remember_btn.setEnabled(available)
        self.reset_saved_btn.setEnabled(available)
        self.reset_live_btn.setEnabled(available)
        self.enroll_btn.setEnabled(available)
        self.clear_profile_btn.setEnabled(available and has_profile)
        script_lang = str((self.health.get("script_language") or "")).lower()
        if not available:
            self.speaker_status_label.setText("本地声纹模型未就绪：安装并下载 3D-Speaker 模型后可用于多人场景防误录。")
            self.speaker_note.setText("未检测到声纹模型时，该功能自动停用，不影响提词主流程。")
            return
        if has_profile:
            dur = float(profile.get("duration_seconds") or 0.0)
            self.speaker_status_label.setText(f"预录声纹已就绪（约 {dur:.1f} 秒样本），开场将直接锁定你的声音。")
        else:
            self.speaker_status_label.setText("声纹模型已就绪：尚未预录，开场朗读约 2 秒后自动记住你的声音。")
        adaptive = script_lang in ("en", "mixed")
        base = float(self.config.get("speaker_threshold") or 0.36)
        if adaptive:
            self.speaker_note.setText(f"英文 / 双语稿自适应阈值 ≈ {base * 0.86:.2f}（基础 {base:.2f}）；擦边相似只视为本半句不确定，不回滚已读进度。")
        else:
            self.speaker_note.setText("非讲者声音不会推进进度；阈值越高过滤越严格，建议 0.36。")

    def _remember_speaker(self) -> None:
        self.wsAction.emit({"type": "speaker_remember"})
        self.notify.emit("正在重新记住你的声音，继续按稿件朗读约 2 秒", "ok")

    def _enroll_speaker(self) -> None:
        device = self.ui_prefs.get("mic_device")
        try:
            dev = int(device) if device not in (None, "", -1) else None
        except (TypeError, ValueError):
            dev = None
        self.enroll_btn.setEnabled(False)
        self.enroll_btn.setText("正在录音 3 秒…")
        self.enroll_status.setText("请对着麦克风清晰朗读约 2–3 秒，正在采集声纹…")

        # 录音完成后把状态切到接口上传阶段
        def _recorded(pcm: bytes) -> None:
            self.enroll_btn.setText("正在提取声纹…")
            self.enroll_status.setText("正在提取并保存本机声纹档案…")

            def _uploaded(result: dict) -> None:
                self.enroll_btn.setEnabled(True)
                self.enroll_btn.setText("录入 3 秒预录声纹")
                self.enroll_status.setText("个人声纹已录制并保存，开场将直接锁定本人声音。")
                self.notify.emit("个人声纹已录制并保存，开场将直接锁定本人声音", "ok")
                self.speakerProfileChanged.emit()
                self._refresh_health()
                try:
                    self.wsAction.emit({"type": "speaker_reset", "use_saved_profile": True})
                except Exception:
                    pass

            def _upload_failed(message: str) -> None:
                self.enroll_btn.setEnabled(True)
                self.enroll_btn.setText("录入 3 秒预录声纹")
                self.enroll_status.setText(f"声纹保存失败：{message}")
                self.notify.emit(f"声纹保存失败：{message}", "error")

            self._run(lambda: self.api.enroll_speaker(pcm), _uploaded, _upload_failed)

        def _record_failed(message: str) -> None:
            self.enroll_btn.setEnabled(True)
            self.enroll_btn.setText("录入 3 秒预录声纹")
            self.enroll_status.setText(f"录音失败：{message}")
            self.notify.emit(f"声纹录音失败：{message}", "error")

        self._run(lambda: record_pcm_clip(dev, 3.0), _recorded, _record_failed)

    def _clear_profile(self) -> None:
        answer = QMessageBox.question(self, "清除预录声纹", "确定清除本机保存的预录声纹吗？之后开场会改用朗读自动记住声音。",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self.clear_profile_btn.setEnabled(False)

        def _ok(result: dict) -> None:
            self.enroll_status.setText("预录声纹已清除，开场将改用读稿自动锁定模式。")
            self.notify.emit("已清除预录声纹", "ok")
            self.speakerProfileChanged.emit()
            self._refresh_health()
            self.wsAction.emit({"type": "speaker_reset", "use_saved_profile": False})

        def _fail(message: str) -> None:
            self.clear_profile_btn.setEnabled(True)
            self.notify.emit(f"清除失败：{message}", "error")

        self._run(lambda: self.api.clear_speaker_profile(), _ok, _fail)

    # ------------------------------------------------------------------ 模型与设备
    def _refresh_model_summary(self) -> None:
        self._refresh_health()

    def _refresh_health(self) -> None:
        def _ok(payload: dict) -> None:
            self.health = dict(payload or {})
            self._fill_model_grid()
            self._update_speaker_ui()
            self._update_voice_summary()

        self._run(lambda: self.api.health(), _ok, lambda msg: self._fill_model_grid())

    def _fill_model_grid(self) -> None:
        _clear_layout(self.model_grid)
        models = self.health.get("models") or {}
        asr = models.get("asr") or {}
        tts = models.get("tts") or {}
        llm = models.get("llm") or {}
        ollama = llm.get("ollama") or {}
        speaker = models.get("speaker") or {}
        semantic = models.get("semantic") or {}
        asr_text = str(asr.get("asr_model") or asr.get("name") or "加载中")
        tts_text = "本地神经语音" if tts.get("available") else "不可用"
        llm_text = f"Ollama · {ollama.get('model')}" if ollama.get("available") else "未连接，原句兜底"
        speaker_text = "可用" if speaker.get("available") else "未启用"
        semantic_text = "可用" if semantic.get("available") else "未启用"
        rows = [
            ("流式 ASR", asr_text),
            ("VAD 断句", "Silero VAD · 512 帧"),
            ("耳语 TTS", tts_text),
            ("提词 LLM", llm_text),
            ("声纹门控", speaker_text),
            ("语义兜底", semantic_text),
        ]
        for idx, (key, value) in enumerate(rows):
            k = _hint(key, "SmallMuted", wrap=False)
            v = QLabel(value)
            v.setWordWrap(True)
            self.model_grid.addWidget(k, idx // 2, (idx % 2) * 2)
            self.model_grid.addWidget(v, idx // 2, (idx % 2) * 2 + 1)
        self.model_grid.setColumnStretch(1, 1)
        self.model_grid.setColumnStretch(3, 1)
        self.llm_status_label.setText(
            "本地 Ollama 已就绪，可生成更自然的提示句；不可用时自动使用原句直提，不影响实时性。"
            if ollama.get("available")
            else "未检测到可用的 Ollama 模型：当前将使用原句直提（本地、零延迟）。可点「重新检测本地模型」。"
        )

    def _update_voice_summary(self) -> None:
        # 保留当前选择；仅当健康信息提供了新音色列表且当前列表为空时补全
        if not getattr(self, "_voices", None):
            self._fill_voices()

    def _refresh_llm(self) -> None:
        self.refresh_llm_btn.setEnabled(False)
        self.refresh_llm_btn.setText("检测中…")

        def _finished(result: Any) -> None:
            self.refresh_llm_btn.setEnabled(True)
            self.refresh_llm_btn.setText("重新检测本地模型")
            self.notify.emit("已重新检测本地模型", "ok")

        def _failed(message: str) -> None:
            self.refresh_llm_btn.setEnabled(True)
            self.refresh_llm_btn.setText("重新检测本地模型")
            self.notify.emit(f"检测失败：{message}", "error")

        # 先刷新状态再重新获取 health，确保界面上显示最新结果
        def _work() -> dict:
            self.api.refresh_llm()
            return self.api.health()

        def _done(payload: dict) -> None:
            self.health = dict(payload or {})
            self._fill_model_grid()
            self._update_speaker_ui()
            _finished(payload)

        self._run(_work, _done, _failed)

    def _refresh_health_only(self, payload: dict) -> None:
        self.health = dict(payload or {})
        self._fill_model_grid()
        self._update_speaker_ui()

    def _load_devices(self) -> None:
        self.device_status.setText("正在读取本地音频设备…")
        data = list_audio_devices()
        self._devices = data
        inputs = data.get("inputs") or []
        outputs = data.get("outputs") or []
        def_in_id = data.get("default_input")
        def_out_id = data.get("default_output")
        def_in = next((d for d in inputs if d.get("index") == def_in_id), None)
        def_out = next((d for d in outputs if d.get("index") == def_out_id), None)
        if data.get("error"):
            self.device_status.setText(str(data["error"]))
        else:
            self.device_status.setText(
                f"检测到 {len(inputs)} 个本地麦克风、{len(outputs)} 个输出设备；「智能默认」会自动避开 GVAUDIO 等虚拟声卡，也可手动指定具体设备。"
            )
        self._updating = True
        self.mic_combo.clear()
        def_in_label = f"智能默认麦克风（当前：{def_in['name']}）" if def_in else "智能默认麦克风"
        self.mic_combo.addItem(def_in_label, None)
        for dev in inputs:
            tag = " [虚拟]" if dev.get("virtual") else ""
            self.mic_combo.addItem(f"{dev['name']}{tag}  ({dev['samplerate']} Hz)", int(dev["index"]))
        self.output_combo.clear()
        def_out_label = f"智能默认输出设备（当前：{def_out['name']}）" if def_out else "智能默认输出设备"
        self.output_combo.addItem(def_out_label, None)
        for dev in outputs:
            tag = " [虚拟]" if dev.get("virtual") else ""
            self.output_combo.addItem(f"{dev['name']}{tag}  ({dev['samplerate']} Hz)", int(dev["index"]))
        mic_value = self.ui_prefs.get("mic_device")
        mic_idx = self.mic_combo.findData(int(mic_value)) if isinstance(mic_value, int) or (isinstance(mic_value, str) and mic_value.isdigit()) else 0
        self.mic_combo.setCurrentIndex(mic_idx if mic_idx >= 0 else 0)
        out_value = self.ui_prefs.get("output_device")
        out_idx = self.output_combo.findData(int(out_value)) if isinstance(out_value, int) or (isinstance(out_value, str) and out_value.isdigit()) else 0
        self.output_combo.setCurrentIndex(out_idx if out_idx >= 0 else 0)
        self._updating = False

    def _on_mic_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_ui({"mic_device": self.mic_combo.itemData(index)})

    def _on_output_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_ui({"output_device": self.output_combo.itemData(index)})

    def _refresh_cache_stats(self) -> None:
        def _ok(payload: dict) -> None:
            cache = payload.get("cache") or {}
            files = int(cache.get("files") or 0)
            mb = float(cache.get("total_mb") or 0.0)
            limit = int(cache.get("max_files") or 0)
            max_mb = float(cache.get("max_mb") or 0.0)
            self.cache_label.setText(f"TTS 缓存：{files} 条 / {mb:.1f} MB" + (f"（上限 {limit} 条 / {max_mb:.0f} MB）" if limit else ""))

        def _fail(_: str) -> None:
            self.cache_label.setText("TTS 缓存：读取失败")

        self._run(lambda: self.api.tts_cache_stats(), _ok, _fail)

    def _clear_cache(self) -> None:
        def _ok(payload: dict) -> None:
            removed = int(payload.get("removed_files") or 0)
            freed = float(payload.get("freed_mb") or 0.0)
            self.notify.emit(
                f"已清理 {removed} 条缓存音频，释放 {freed:.1f} MB" if removed else "音频缓存本来就是空的",
                "ok",
            )
            self._refresh_cache_stats()

        self._run(lambda: self.api.clear_tts_cache(), _ok, lambda msg: self.notify.emit(f"清理缓存失败：{msg}", "error"))

    def _refresh_runtime_info(self) -> None:
        port = getattr(self.api, "port", "")
        data_dir = self.layout.get("data_dir", "")
        version = str(self.health.get("version") or "—")
        self.runtime_info_label.setText(
            f"本地端口：{port} · 后端版本：{version}\n数据目录：{data_dir}\n原生客户端直接通过本机接口连接语音引擎，不嵌入任何网页控件。"
        )

    # ------------------------------------------------------------------ 线程池
    def _run(self, fn: Callable[[], Any], on_ok: Callable[[Any], None],
             on_err: Optional[Callable[[str], None]] = None) -> None:
        task = AsyncTask(fn, self)
        self._tasks.append(task)

        def _ok(result: Any) -> None:
            on_ok(result)

        def _fail(message: str) -> None:
            if on_err:
                on_err(message)
            else:
                self.notify.emit(message, "error")

        task.succeeded.connect(_ok)
        task.failed.connect(_fail)
        task.finished.connect(lambda: self._tasks.remove(task) if task in self._tasks else None)
        task.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        for task in list(self._tasks):
            try:
                task.wait(3500)
            except Exception:
                pass
        super().closeEvent(event)


class ShortcutsDialog(QDialog):
    """快捷键速查表。"""

    SHORTCUTS = [
        ("空格", "开始提词 / 暂停 / 继续；答辩汇报阶段按空格结束汇报并进入答辩环节"),
        ("S", "跳过当前句"),
        ("R", "重来当前句"),
        ("← / →", "上一句 / 下一句"),
        ("H", "我自己停一下（按住式静默，再按恢复）"),
        ("B", "循环切换 演讲提词 / 背诵助记 / 答辩模式"),
        ("D", "进入 / 退出答辩模式"),
        ("[ / ]", "触发阈值减 / 加 0.1 秒"),
        ("P", "重播上一条耳语提示"),
        ("M", "静音 / 恢复耳语音量"),
        ("F", "进入 / 退出全屏"),
        ("Ctrl + ,", "打开设置"),
        ("?", "打开快捷键速查"),
        ("Ctrl + N", "新建稿本"),
        ("Ctrl + O", "打开稿本库 / 切换稿本"),
        ("Ctrl + Enter", "结束本次提词并查看小结；答辩汇报阶段进入答辩环节"),
        ("Ctrl + = / - / 0", "放大 / 缩小 / 重置界面缩放（也可按住 Ctrl 滚动鼠标滚轮）"),
        ("Esc", "退出全屏或关闭弹窗"),
        ("耳机暂停键", "暂停 / 继续提词与背诵（蓝牙耳机媒体键；答辩录音中不会中断录音）"),
    ]

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("快捷键 · EarWhisper")
        self.resize(620, 640)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)
        title = QLabel("快捷键")
        title.setStyleSheet("font-size: 21px; font-weight: 700;")
        root.addWidget(title)
        root.addWidget(_hint("输入框聚焦或设置 / 编辑弹窗打开时，单字母快捷键不会触发，避免误操作。会话进行中按耳机播放/暂停键可暂停或继续，结束后自动交还系统媒体控制。"))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(0, 4, 6, 4)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        for row, (key, desc) in enumerate(self.SHORTCUTS):
            key_label = QLabel(key)
            key_label.setAlignment(Qt.AlignCenter)
            key_label.setMinimumWidth(104)
            key_label.setStyleSheet(
                "background: #fffdf8; border: 1px solid #e6dccd; border-radius: 8px; "
                "padding: 6px 10px; font-family: 'Cascadia Mono', Consolas, monospace; "
                "font-size: 12px; font-weight: 700; color: #b64923;"
            )
            desc_label = QLabel(desc)
            desc_label.setWordWrap(True)
            grid.addWidget(key_label, row, 0, Qt.AlignLeft)
            grid.addWidget(desc_label, row, 1)
        grid.setColumnStretch(1, 1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = _button("知道了", "primary")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)


def format_ms(value: Any) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if num >= 1000:
        return f"{num / 1000:.1f} s"
    return f"{int(round(num))} ms"


class SummaryDialog(QDialog):
    """本次提词结算小结。"""

    def __init__(self, stats: dict[str, Any], script_title: str, scene_mode: str,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.restart_requested = False
        self.setWindowTitle("本次提词回顾 · EarWhisper")
        self.resize(680, 560)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)
        kicker = _hint("SESSION SUMMARY", "Kicker", wrap=False)
        root.addWidget(kicker)
        title = QLabel("本次提词回顾")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        root.addWidget(title)
        sub = {"recite": "背诵助记", "defense": "答辩模式"}.get(scene_mode, "演讲提词")
        root.addWidget(_hint(f"《{script_title}》 · {sub} · 最后一句已结束，耳语自动收起。"))

        card = QFrame()
        card.setObjectName("Card")
        grid = QGridLayout(card)
        grid.setContentsMargins(18, 16, 18, 16)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        dur = float(stats.get("duration_seconds") or 0.0)
        mins, secs = divmod(int(round(dur)), 60)
        progress = float(stats.get("progress") or 0.0)
        items = [
            ("讲解时长", f"{mins:02d}:{secs:02d}"),
            ("完成进度", f"{progress * 100:.0f}%"),
            ("完成句数", f"{int(stats.get('cues_completed') or 0)} / {int(stats.get('total_cues') or 0)}"),
            ("触发耳语", f"{int(stats.get('whisper_count') or 0)} 次"),
            ("重新接话", f"{int(stats.get('resume_count') or 0)} 次"),
            ("总卡顿时长", f"{float(stats.get('total_stalled_seconds') or 0.0):.1f} s"),
            ("判定→出声（平均）", format_ms(stats.get("avg_response_ms"))),
            ("接话恢复（平均）", format_ms(stats.get("avg_resume_ms"))),
            ("结束恢复（最快）", format_ms(stats.get("fastest_resume_ms"))),
            ("手动跳句 / 重来", f"{int(stats.get('jump_count') or 0)} / {int(stats.get('restart_count') or 0)}"),
        ]
        for idx, (label, value) in enumerate(items):
            box = QFrame()
            box.setObjectName("SoftCard")
            v = QVBoxLayout(box)
            v.setContentsMargins(12, 10, 12, 10)
            v.setSpacing(3)
            val = QLabel(value)
            val.setStyleSheet("font-size: 19px; font-weight: 700; color: #1f1b16;")
            v.addWidget(val)
            v.addWidget(_hint(label, "SmallMuted", wrap=False))
            grid.addWidget(box, idx // 3, idx % 3)
        root.addWidget(card)
        root.addStretch(1)

        hint = _hint("本次回顾不包含录音，只统计对齐、耳语与响应指标。")
        root.addWidget(hint)
        btns = QHBoxLayout()
        btns.addStretch(1)
        close_btn = _button("关闭")
        close_btn.clicked.connect(self.accept)
        again_btn = _button("从头再讲一遍", "primary")
        again_btn.clicked.connect(self._again)
        btns.addWidget(close_btn)
        btns.addWidget(again_btn)
        root.addLayout(btns)

    def _again(self) -> None:
        self.restart_requested = True
        self.accept()
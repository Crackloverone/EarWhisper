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

        strategy_row = QHBoxLayout()
        strategy_row.addWidget(_hint("背诵提示策略", "CardTitle", wrap=False))
        strategy_row.addStretch(1)
        self.recite_strategy_combo = QComboBox()
        self.recite_strategy_combo.addItem("记忆教练 · 语义线索→首字→完整句", "coach")
        self.recite_strategy_combo.addItem("经典直提 · 3字→8字→完整句", "legacy")
        self.recite_strategy_combo.currentIndexChanged.connect(self._on_recite_strategy_changed)
        self.recite_strategy_combo.setMinimumWidth(280)
        strategy_row.addWidget(self.recite_strategy_combo)
        g.addLayout(strategy_row)
        self.recite_strategy_desc = _hint("")
        g.addWidget(self.recite_strategy_desc)

        eval_row = QHBoxLayout()
        eval_row.addWidget(_hint("背诵评测标准", "CardTitle", wrap=False))
        eval_row.addStretch(1)
        self.recite_eval_combo = QComboBox()
        self.recite_eval_combo.addItem("语义得分点（允许换说法）", "key_points")
        self.recite_eval_combo.addItem("严格逐字（按原句吻合度）", "strict")
        self.recite_eval_combo.currentIndexChanged.connect(self._on_recite_eval_changed)
        self.recite_eval_combo.setMinimumWidth(280)
        eval_row.addWidget(self.recite_eval_combo)
        g.addLayout(eval_row)
        self.recite_llm_score_cb = QCheckBox("背诵结束后由本地大模型阅读整篇实际转写生成综合评分（总分+四维小分+重背建议）")
        self.recite_llm_score_cb.toggled.connect(self._on_recite_llm_score_toggled)
        g.addWidget(self.recite_llm_score_cb)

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

        st_group = QGroupBox("脱稿自测 · 演讲场景耳返教练（训练戴耳返，正式上场脱稿）")
        sg = QVBoxLayout(st_group)
        sg.setSpacing(8)
        self.self_test_cb = QCheckBox("开启脱稿自测：隐藏原句只给论点大纲，卡壳按「大纲→关键词→桥接」递进提示，并把结果写入训练档案")
        self.self_test_cb.toggled.connect(lambda v: self._emit_config({"self_test": bool(v)}))
        sg.addWidget(self.self_test_cb)
        for attr, text, key, tip in (
            ("self_test_ladder_cb", "防依赖提示阶梯：优先给思路大纲与关键词，实在接不上再逐级给短桥接", "self_test_ladder", "避免一上来就念原稿造成依赖"),
            ("self_test_teacher_close_cb", "老师/非讲者说话自动闭耳语：声纹拒绝时停耳语、不推进进度，并把提问离线转写为问答资产", "self_test_teacher_close", "需声纹门控开启"),
            ("self_test_policy_cb", "提示策略自学习：根据接回成功率自动选择更有效的提示策略（ε-greedy 小比例探索）", "self_test_auto_policy", "自学习数据仅存本地 training.db"),
            ("barge_in_cb", "本人开口插话立即停播报：正在播耳语时你直接接话，耳语马上停，讲的内容继续录入对齐", "barge_in_enabled", "推荐开启"),
            ("align_strict_cb", "对齐防误跳二次确认：跨句跳段需新语音证据二次确认，减少相似句误跳", "align_strict_jump", "自测模式下默认开启"),
            ("local_hw_cb", "游标局部滑动热词：只向解码器注入当前句附近术语，降低远处无关热词干扰", "local_hotwords", "推荐开启"),
            ("kws_enabled_cb", "KWS 独立关键词快通道：不依赖转写文本直接声学识别「我的演讲到此结束」等收束语", "kws_enabled", "并行通道 · 播报时也可触发"),
            ("stall_fusion_cb", "声学-文本融合卡壳：F0/能量/音节特征 + 容错水词 + 停滞信号联合判定", "stall_fusion_enabled", "脱稿自测第四补充信号"),
            ("overlap_guard_cb", "重叠语音保护：pyannote 检测师生同时说话/多人抢话时自动保护耳语", "overlap_guard_enabled", "pyannote 3.0 后验"),
            ("sensevoice_cb", "SenseVoice 情绪/事件参考：记录情绪与语音事件标签作为复盘与语速软参考", "sensevoice_enabled", "粗粒度参考 · 不硬触发"),
        ):
            cb = QCheckBox(text)
            cb.setToolTip(tip)
            cb.toggled.connect(lambda v, k=key: self._emit_config({k: bool(v)}))
            sg.addWidget(cb)
            setattr(self, attr, cb)
        self.kws_kw_edit = QLineEdit()
        self.kws_kw_edit.setPlaceholderText("可选自定义口令，建议4字及以上（如：重来一次,跳过这句），逗号分隔")
        self.kws_kw_edit.setToolTip("KWS 开放词表自定义口令。实测 2 字极短词检出率偏低，建议 4 字及以上；失焦保存，留空只用内置口令。")
        self.kws_kw_edit.editingFinished.connect(
            lambda: self._emit_config({"kws_custom_keywords": self.kws_kw_edit.text().strip()})
        )
        sg.addWidget(self.kws_kw_edit)
        st_kw_hint = QLabel("自定义 KWS 口令建议 4 字及以上（留空恢复内置「我的演讲到此结束 / 小爱同学」）；桌面端回声消除默认 WebRTC AEC3，下方音色区可选 Kokoro 高自然度音色。")
        st_kw_hint.setWordWrap(True)
        st_kw_hint.setStyleSheet("color:#8b867d; font-size:11px;")
        sg.addWidget(st_kw_hint)
        st_th_row = QHBoxLayout()
        st_th_row.addWidget(_hint("自测卡壳触发阈值（含语义卡壳：水词/绕圈）", "CardTitle", wrap=False))
        st_th_row.addStretch(1)
        self.st_th_val = QLabel("1.6s")
        sg.addLayout(st_th_row)
        st_th_row.addWidget(self.st_th_val)
        self.st_th_slider = QSlider(Qt.Horizontal)
        self.st_th_slider.setRange(10, 40)
        self.st_th_slider.valueChanged.connect(self._on_st_th_changed)
        sg.addWidget(self.st_th_slider)
        layout.addWidget(st_group)

        group = QGroupBox("提词大脑")
        g = QVBoxLayout(group)
        g.setSpacing(8)
        brain_row = QHBoxLayout()
        brain_row.addWidget(_hint("提示句生成方式", "CardTitle", wrap=False))
        brain_row.addStretch(1)
        self.llm_combo = QComboBox()
        self.llm_combo.addItem("灵魂搭档 · 有灵魂的私人提词（不照念原稿）", "brain")
        self.llm_combo.addItem("自动（优先本地 LLM，失败原句直提）", "auto")
        self.llm_combo.addItem("精炼关键词（LLM 提前生成，随讲停止）", "condensed")
        self.llm_combo.addItem("本地 Ollama", "ollama")
        self.llm_combo.addItem("云端 API", "api")
        self.llm_combo.addItem("原句直提（最快）", "script")
        self.llm_combo.currentIndexChanged.connect(self._on_llm_changed)
        self.llm_combo.setMinimumWidth(280)
        brain_row.addWidget(self.llm_combo)
        self.refresh_llm_btn = _button("重新检测本地模型", None, "sm")
        self.refresh_llm_btn.clicked.connect(self._refresh_llm)
        brain_row.addWidget(self.refresh_llm_btn)
        g.addLayout(brain_row)
        self.llm_status_label = _hint("", "SmallMuted")
        g.addWidget(self.llm_status_label)
        self.brain_sub_panel = QWidget()
        bp = QVBoxLayout(self.brain_sub_panel)
        bp.setContentsMargins(0, 2, 0, 0)
        bp.setSpacing(6)
        bp_row = QHBoxLayout()
        bp_row.addWidget(_hint("搭档人设", "CardTitle", wrap=False))
        self.brain_persona_combo = QComboBox()
        self.brain_persona_combo.addItem("温暖搭档（先递画面钩子，鼓励你自己想起）", "warm")
        self.brain_persona_combo.addItem("导演点拨（点逻辑走向，干脆犀利）", "coach")
        self.brain_persona_combo.addItem("金句灵感（给顺口有感染力的说法）", "eloquent")
        self.brain_persona_combo.currentIndexChanged.connect(self._on_brain_persona_changed)
        self.brain_persona_combo.setMinimumWidth(260)
        bp_row.addWidget(self.brain_persona_combo)
        bp_row.addStretch(1)
        bp.addLayout(bp_row)
        self.brain_persona_desc = _hint("", "SmallMuted")
        bp.addWidget(self.brain_persona_desc)
        self.brain_para_cb = QCheckBox("允许口语同义接话（意思与原稿一致，不死磕原文字）")
        self.brain_para_cb.toggled.connect(lambda v: self._emit_config({"brain_paraphrase_ok": bool(v)}))
        bp.addWidget(self.brain_para_cb)
        self.brain_rescue_cb = QCheckBox("冷场救场句（连续卡壳或主动喊提示时，给过渡话帮你圆回台上）")
        self.brain_rescue_cb.toggled.connect(lambda v: self._emit_config({"brain_rescue_ok": bool(v)}))
        bp.addWidget(self.brain_rescue_cb)
        self.brain_prep_label = _hint("开讲即后台备课并预合成语音；演讲与背诵均生效（背诵模式下同样给画面线索与思路点拨，不蹦 3 字原句）。", "SmallMuted")
        bp.addWidget(self.brain_prep_label)
        g.addWidget(self.brain_sub_panel)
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
        em_row = QHBoxLayout()
        em_row.addWidget(QLabel("回声消除引擎："))
        self.echo_mode_combo = QComboBox()
        self.echo_mode_combo.addItem("WebRTC AEC3 + 双讲检测（推荐：播报时插话不被吞）", "aec3")
        self.echo_mode_combo.addItem("NLMS 自适应滤波（兼容模式）", "nlms")
        self.echo_mode_combo.currentIndexChanged.connect(
            lambda _i: self._emit_ui({"echo_mode": str(self.echo_mode_combo.currentData() or "aec3")})
        )
        em_row.addWidget(self.echo_mode_combo, 1)
        g.addLayout(em_row)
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
        strategy = str(c.get("recite_strategy") or "coach")
        sidx_rs = self.recite_strategy_combo.findData(strategy)
        self.recite_strategy_combo.setCurrentIndex(sidx_rs if sidx_rs >= 0 else 0)
        self.recite_strategy_combo.setEnabled(scene == "recite")
        emode = str(c.get("recite_eval_mode") or "key_points")
        eidx = self.recite_eval_combo.findData(emode)
        self.recite_eval_combo.setCurrentIndex(eidx if eidx >= 0 else 0)
        coach_on = scene == "recite" and strategy != "legacy"
        self.recite_eval_combo.setEnabled(coach_on)
        self.recite_llm_score_cb.setChecked(bool(c.get("recite_llm_score", True)))
        self.recite_llm_score_cb.setEnabled(coach_on)
        self._update_recite_reminder_desc()
        self.threshold_slider.setValue(int(round(float(c.get("threshold") or 2.0) * 10)))
        self.threshold_value.setText(f"{float(c.get('threshold') or 2.0):.1f} s")
        self._sync_threshold_range()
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
        if hasattr(self, "self_test_cb"):
            self.self_test_cb.setChecked(bool(c.get("self_test", False)))
            self.self_test_ladder_cb.setChecked(bool(c.get("self_test_ladder", True)))
            self.self_test_teacher_close_cb.setChecked(bool(c.get("self_test_teacher_close", True)))
            self.self_test_policy_cb.setChecked(bool(c.get("self_test_auto_policy", True)))
            self.barge_in_cb.setChecked(bool(c.get("barge_in_enabled", True)))
            self.align_strict_cb.setChecked(bool(c.get("align_strict_jump", False)))
            self.local_hw_cb.setChecked(bool(c.get("local_hotwords", False)))
            for _attr, _key in (("kws_enabled_cb", "kws_enabled"), ("stall_fusion_cb", "stall_fusion_enabled"),
                                ("overlap_guard_cb", "overlap_guard_enabled"), ("sensevoice_cb", "sensevoice_enabled")):
                if hasattr(self, _attr):
                    getattr(self, _attr).setChecked(bool(c.get(_key, True)))
            if hasattr(self, "kws_kw_edit") and not self.kws_kw_edit.hasFocus():
                self.kws_kw_edit.setText(str(c.get("kws_custom_keywords", "") or ""))
            th_st = float(c.get("self_test_stall_threshold") or 1.6)
            self.st_th_slider.setValue(int(round(th_st * 10)))
            self.st_th_val.setText(f"{th_st:.1f}s")
        self.speaker_threshold_value.setText(f"{float(c.get('speaker_threshold') or 0.36):.2f}")
        lidx = self.llm_combo.findData(str(c.get("llm_mode") or "auto"))
        self.llm_combo.setCurrentIndex(lidx if lidx >= 0 else 0)
        bp_idx = self.brain_persona_combo.findData(str(c.get("brain_persona") or "warm"))
        self.brain_persona_combo.setCurrentIndex(bp_idx if bp_idx >= 0 else 0)
        self.brain_para_cb.setChecked(bool(c.get("brain_paraphrase_ok", True)))
        self.brain_rescue_cb.setChecked(bool(c.get("brain_rescue_ok", True)))
        self.demo_mode_cb.setChecked(bool(u.get("demo_mode", False)))
        if hasattr(self, "echo_guard_cb"):
            self.echo_guard_cb.setChecked(bool(u.get("echo_guard", True)))
        if hasattr(self, "echo_mode_combo"):
            em_idx = self.echo_mode_combo.findData(str(u.get("echo_mode") or "aec3"))
            self.echo_mode_combo.setCurrentIndex(em_idx if em_idx >= 0 else 0)
        self._updating = False
        self._update_brain_sub_panel()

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
        elif float(self.config.get("threshold") or 2.0) > 2.5:
            patch["threshold"] = 2.0
        self.config.update(patch)
        self.configChanged.emit(dict(patch))
        self.recite_veil_cb.setEnabled(mode == "recite")
        self.recite_reminder_combo.setEnabled(mode == "recite")
        self._sync_controls()
        self._update_scene_desc()
        self._update_recite_reminder_desc()
        self._update_recite_strategy_desc()
        self._update_hint_controls()

    def _sync_threshold_range(self) -> None:
        scene = str(self.config.get("scene_mode") or "speech")
        coach_on = scene == "recite" and str(self.config.get("recite_strategy") or "coach") != "legacy"
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setRange(10, 60 if coach_on else 40)
        val = int(round(float(self.config.get("threshold") or 2.0) * 10))
        self.threshold_slider.setValue(max(self.threshold_slider.minimum(), min(self.threshold_slider.maximum(), val)))
        self.threshold_slider.blockSignals(False)
        self.threshold_value.setText(f"{self.threshold_slider.value() / 10.0:.1f} s")

    def _update_recite_strategy_desc(self) -> None:
        if not hasattr(self, "recite_strategy_desc"):
            return
        strategy = str(self.recite_strategy_combo.currentData() or "coach")
        if strategy == "legacy":
            self.recite_strategy_desc.setText("经典直提：按「首字引子 → 补充更多 → 完整句」固定字数递进提示，适合只想快速看字的场景。")
        else:
            self.recite_strategy_desc.setText(
                "记忆教练：先给思考保护时间（说「嗯/那个」等犹豫词自动延长），卡壳时第 1 次只给意思线索不露原词，"
                "第 2 次给首字引子，最后才给完整句，避免形成提示依赖。"
            )

    def _on_recite_strategy_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        strategy = str(self.recite_strategy_combo.itemData(index) or "coach")
        self._emit_config({"recite_strategy": strategy})
        self._sync_controls()
        self._update_recite_strategy_desc()

    def _on_recite_eval_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        mode = str(self.recite_eval_combo.itemData(index) or "key_points")
        self._emit_config({"recite_eval_mode": mode})

    def _on_recite_llm_score_toggled(self, checked: bool) -> None:
        if self._updating:
            return
        self._emit_config({"recite_llm_score": bool(checked)})

    def _update_scene_desc(self) -> None:
        if self.scene_defense.isChecked():
            self.scene_desc.setText("答辩模式：一键开始全程录音，结束时自动离线转写、声纹区分学生与评委，并结合答辩稿生成结构化答辩纪要。")
        elif self.scene_recite.isChecked():
            if str(self.config.get("recite_strategy") or "coach") != "legacy":
                self.scene_desc.setText("记忆教练背诵：思考保护 → 语义线索 → 首字引子 → 完整句递进提示；整篇结束后按实际背诵转写由大模型综合评分。")
            else:
                self.scene_desc.setText("经典直提背诵：按「首字引子 → 补充更多 → 完整句子」递进提示，第三次提醒补齐当前句。")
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
        self._update_brain_sub_panel()

    def _on_st_th_changed(self, value: int) -> None:
        if getattr(self, "_updating", False):
            return
        th = round(int(value) / 10.0, 2)
        if hasattr(self, "st_th_val"):
            self.st_th_val.setText(f"{th:.1f}s")
        self._emit_config({"self_test_stall_threshold": th})

    def _on_brain_persona_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._emit_config({"brain_persona": str(self.brain_persona_combo.currentData() or "warm")})
        self._update_brain_sub_panel()

    def _update_brain_sub_panel(self) -> None:
        if not hasattr(self, "brain_sub_panel"):
            return
        mode = str(self.llm_combo.currentData() or "auto")
        self.brain_sub_panel.setVisible(mode == "brain")
        descs = {
            "warm": "像懂你脾气的同桌：刚卡住时递画面钩子让你自己想起来，不替你念字。",
            "coach": "像舞台导演：只点逻辑走向和转折，干脆犀利，把表达留给你。",
            "eloquent": "像文案搭档：给你更顺口、更有感染力的说法引子。",
        }
        p = str(self.brain_persona_combo.currentData() or "warm")
        self.brain_persona_desc.setText(descs.get(p, descs["warm"]) + "（切换人设即时生效，无需重新备课）")
        st = (self.health or {}).get("brain_status") or {}
        total = int(st.get("total") or 0)
        ready = int(st.get("ready") or 0)
        if total > 0 and ready > 0:
            self.brain_prep_label.setText(f"搭档提词卡状态：{ready}/{total} 句已由 {st.get('model') or 'Qwen'} 生成并缓存，卡顿时直接取用。")
        else:
            self.brain_prep_label.setText("开讲即后台备课搭档提词卡并预合成语音；演讲与背诵均生效（选中即由搭档接管卡壳提醒，不再退回 3 字原句引子）。")
        self._update_llm_mode_hint()

    def _update_llm_mode_hint(self) -> None:
        if not hasattr(self, "llm_status_label"):
            return
        mode = str(self.llm_combo.currentData() or "auto")
        ollama = (((self.health or {}).get("models") or {}).get("llm") or {}).get("ollama") or {}
        if mode == "brain":
            self.llm_status_label.setText(
                "灵魂搭档已启用：Qwen 提前把每句加工成画面线索、思路引子、口语接话和救场圆场句，并预合成语音；卡顿时像真人搭档在耳边递话，不再照念原稿。"
                if ollama.get("available")
                else "未检测到本地 Ollama：灵魂搭档暂用本地非逐字要点搭档卡兜底；连上模型后点「重新检测本地模型」即可升级为 Qwen 备课。"
            )
        else:
            self.llm_status_label.setText(
                "本地 Ollama 已就绪：可选「灵魂搭档」体验像人一样递话提醒，或用「精炼关键词」提前按段落压缩提示；其他模式卡顿时只补紧接其后的原稿。"
                if ollama.get("available")
                else "未检测到可用的 Ollama 模型：当前将使用原句直提（本地、零延迟）；灵魂搭档/精炼关键词会先用本地规则提示兜底。可点「重新检测本地模型」。"
            )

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
        self._update_llm_mode_hint()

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
    """提词/背诵结算小结；背诵模式支持实时展示整篇大模型综合评分报告。"""

    def __init__(self, stats: dict[str, Any], script_title: str, scene_mode: str,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.restart_requested = False
        self.scene_mode = scene_mode
        self._eval_mode = "key_points"
        self._on_retry_callback: Optional[Callable[[], None]] = None
        self._retry_btn: Optional[QPushButton] = None
        self._cues_detail_box: Optional[QWidget] = None
        self.setWindowTitle("背诵评分报告 · EarWhisper" if scene_mode == "recite" else "本次提词回顾 · EarWhisper")
        self.resize(780, 740 if scene_mode == "recite" else 580)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(10)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(4, 2, 8, 8)
        root.setSpacing(12)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        kicker = _hint("RECITATION REPORT" if scene_mode == "recite" else "SESSION SUMMARY", "Kicker", wrap=False)
        root.addWidget(kicker)
        title = QLabel("本次背诵评分报告" if scene_mode == "recite" else "本次提词回顾")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        root.addWidget(title)
        sub = {"recite": "记忆教练背诵", "defense": "答辩模式"}.get(scene_mode, "演讲提词")
        sub_text = (
            f"《{script_title}》 · {sub} · 评分依据你整篇实际说出的转写、要点覆盖与提示依赖"
            if scene_mode == "recite"
            else f"《{script_title}》 · {sub} · 最后一句已结束，耳语自动收起。"
        )
        root.addWidget(_hint(sub_text))

        self.recite_score_card = QFrame()
        self.recite_score_card.setObjectName("Card")
        self.recite_score_lay = QVBoxLayout(self.recite_score_card)
        self.recite_score_lay.setContentsMargins(16, 14, 16, 14)
        self.recite_score_lay.setSpacing(10)
        if scene_mode == "recite":
            root.addWidget(self.recite_score_card)
            self.apply_recite_score("pending")
        else:
            self.recite_score_card.setVisible(False)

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
            ("背诵用时" if scene_mode == "recite" else "讲解时长", f"{mins:02d}:{secs:02d}"),
            ("完成进度", f"{progress * 100:.0f}%"),
            ("完成句数", f"{int(stats.get('cues_completed') or 0)} / {int(stats.get('total_cues') or 0)}"),
            ("触发耳语", f"{int(stats.get('whisper_count') or 0)} 次"),
            ("重新接话", f"{int(stats.get('resume_count') or 0)} 次"),
            ("总停顿时长" if scene_mode == "recite" else "总卡顿时长", f"{float(stats.get('total_stalled_seconds') or 0.0):.1f} s"),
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

        hint = _hint(
            "评分为整篇结束后由本地大模型综合生成；若大模型离线会明确标注规则兜底。下方统计为过程客观指标。"
            if scene_mode == "recite"
            else "本次回顾不包含录音，只统计对齐、耳语与响应指标。"
        )
        outer.addWidget(hint)
        btns = QHBoxLayout()
        btns.addStretch(1)
        close_btn = _button("关闭")
        close_btn.clicked.connect(self.accept)
        again_btn = _button("再背一遍" if scene_mode == "recite" else "从头再讲一遍", "primary")
        again_btn.clicked.connect(self._again)
        btns.addWidget(close_btn)
        btns.addWidget(again_btn)
        outer.addLayout(btns)

    def set_retry_handler(self, fn: Optional[Callable[[], None]]) -> None:
        self._on_retry_callback = fn
        if self._retry_btn is not None:
            try:
                self._retry_btn.clicked.disconnect()
            except Exception:
                pass
            self._retry_btn.clicked.connect(lambda: fn and fn())

    @staticmethod
    def _clear_layout(lay) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                SummaryDialog._clear_layout(item.layout())

    def apply_recite_score(self, status: str, report: Optional[dict[str, Any]] = None,
                           history: Optional[list[dict[str, Any]]] = None, message: str = "",
                           eval_mode: str = "key_points") -> None:
        if self.scene_mode != "recite":
            return
        self._eval_mode = (report or {}).get("eval_mode") or eval_mode or self._eval_mode
        self._cues_detail_box = None
        self._clear_layout(self.recite_score_lay)
        lay = self.recite_score_lay

        if status != "done" or not report:
            bar = QProgressBar()
            bar.setRange(0, 0)
            bar.setFixedHeight(8)
            lay.addWidget(bar)
            title = "本地大模型正在给你的整篇背诵打分…" if status != "error" else "评分生成遇到问题"
            lbl = QLabel(title)
            lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #1f1b16;")
            lay.addWidget(lbl)
            desc = (
                message or "评分服务暂时未返回结果，可点击下方重试。"
                if status == "error"
                else "正在汇总你整篇实际说出的转写、要点命中与提示依赖，交给本地 Qwen 进行综合评分（通常需要 10–40 秒），完成后会自动显示在这里。"
            )
            lay.addWidget(_hint(desc))
            if status == "error" and self._on_retry_callback is not None:
                b = _button("重新生成大模型评分")
                b.clicked.connect(lambda: self._on_retry_callback and self._on_retry_callback())
                lay.addWidget(b, 0, Qt.AlignLeft)
            return

        is_fb = bool(report.get("fallback"))
        mode_label = "严格逐字评测" if self._eval_mode == "strict" else "语义得分点评测"
        top = QHBoxLayout()
        score_lbl = QLabel(f"{report.get('score', 0)}")
        score_lbl.setStyleSheet(
            "font-size: 40px; font-weight: 800; color: #7a5a16;" if is_fb else "font-size: 40px; font-weight: 800; color: #cf411b;"
        )
        top.addWidget(score_lbl)
        meta_col = QVBoxLayout()
        meta_col.setSpacing(3)
        grade_lbl = QLabel(f"满分 100 · {report.get('grade') or '已评级'}")
        grade_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #1f1b16;")
        meta_col.addWidget(grade_lbl)
        if is_fb:
            src_text = f"规则兜底评分（大模型未成功参与） · {mode_label}"
            src_color = "#9a6b16"
        elif report.get("provider") == "rule":
            src_text = f"本地客观规则评分（未启用大模型） · {mode_label}"
            src_color = "#5c5549"
        else:
            src_text = f"Qwen 大模型综合评分 · {report.get('model') or '本地模型'} · {mode_label}"
            src_color = "#2f7a4d"
        src_lbl = QLabel(src_text)
        src_lbl.setStyleSheet(f"font-size: 11.5px; font-weight: 600; color: {src_color};")
        meta_col.addWidget(src_lbl)
        top.addLayout(meta_col, 1)

        # 历次趋势摘要
        hist = [h for h in (history or []) if h and h.get("score") is not None]
        if hist:
            prev = int(round(float(hist[-1]["score"])))
            cur = int(round(float(report.get("score") or 0)))
            diff = cur - prev
            diff_txt = f"较上次（{prev} 分）{'进步 +' + str(diff) if diff >= 0 else '变化 ' + str(diff)} 分"
            trend = QLabel(diff_txt)
            trend.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {'#2f7a4d' if diff >= 0 else '#cf411b'};")
            meta_col.addWidget(trend)
        lay.addLayout(top)

        summary_lbl = _hint(str(report.get("summary") or ""))
        summary_lbl.setStyleSheet("font-size: 13px; color: #2a2620; line-height: 1.6;")
        lay.addWidget(summary_lbl)
        if is_fb and report.get("fallback_reason"):
            lay.addWidget(_hint(f"原因说明：{str(report['fallback_reason'])[:120]}（已按本地客观规则评分）"))

        dims = report.get("dimensions") or {}
        dgrid = QGridLayout()
        dgrid.setHorizontalSpacing(12)
        for col, (k, name) in enumerate([("coverage", "内容覆盖"), ("accuracy", "字词准确"), ("fluency", "流畅程度"), ("independence", "脱稿独立")]):
            box = QFrame()
            box.setObjectName("SoftCard")
            vb = QVBoxLayout(box)
            vb.setContentsMargins(10, 8, 10, 8)
            vb.setSpacing(4)
            val = int(round(float(dims.get(k) or 0)))
            t = QLabel(f"{name}  {val}")
            t.setStyleSheet("font-size: 12px; font-weight: 700; color: #1f1b16;")
            pb = QProgressBar()
            pb.setRange(0, 100)
            pb.setValue(max(0, min(100, val)))
            pb.setTextVisible(False)
            pb.setFixedHeight(6)
            vb.addWidget(t)
            vb.addWidget(pb)
            dgrid.addWidget(box, 0, col)
        lay.addLayout(dgrid)

        strengths = [str(s) for s in (report.get("strengths") or []) if s][:3]
        if strengths:
            lay.addWidget(_hint("亮点：" + " ｜ ".join(strengths)))

        lay.addWidget(_hint("优先重背这几句", "CardTitle", wrap=False))
        priority = report.get("priority_items") or []
        if priority:
            for p in priority[:5]:
                pbox = QFrame()
                pbox.setObjectName("SoftCard")
                pv = QVBoxLayout(pbox)
                pv.setContentsMargins(12, 8, 12, 8)
                pv.setSpacing(3)
                ci = int(p.get("cue_index") or 0) + 1
                ptext = QLabel(f"第 {ci} 句  |  {p.get('text') or ''}")
                ptext.setWordWrap(True)
                ptext.setStyleSheet("font-size: 12.5px; font-weight: 700; color: #1f1b16;")
                pv.addWidget(ptext)
                issue = str(p.get("issue") or (p.get("reason") or "").split("；")[0] or "这一句掌握还不够牢")
                sug = str(p.get("suggestion") or "")
                detail = issue + (f"  ·  建议：{sug}" if sug else "")
                pv.addWidget(_hint(detail, "SmallMuted"))
                lay.addWidget(pbox)
        else:
            lay.addWidget(_hint("本次各句掌握较均衡，没有特别薄弱、急需优先重背的句子。"))

        cue_details = report.get("cue_details") or []
        if cue_details:
            toggle = _button(f"展开 / 收起逐句背诵对照（共 {len(cue_details)} 句）")
            detail_box = QWidget()
            dv = QVBoxLayout(detail_box)
            dv.setContentsMargins(0, 6, 0, 0)
            dv.setSpacing(6)
            for r in cue_details[:60]:
                line = (
                    f"#{int(r.get('cue_index') or 0) + 1}（覆盖 {int(round(float(r.get('coverage') or 0) * 100))}% / "
                    f"最深提示：{r.get('max_stage_label') or '无'}）原稿：{r.get('text') or ''}"
                )
                if r.get("spoken"):
                    line += f"\n   你说：{r.get('spoken')}"
                dv.addWidget(_hint(line))
            detail_box.setVisible(False)
            toggle.clicked.connect(lambda _checked=False, w=detail_box: w.setVisible(not w.isVisible()))
            lay.addWidget(toggle, 0, Qt.AlignLeft)
            lay.addWidget(detail_box)
            self._cues_detail_box = detail_box

        retry_row = QHBoxLayout()
        self._retry_btn = _button("重新调用大模型评分")
        self._retry_btn.setEnabled(self._on_retry_callback is not None)
        if self._on_retry_callback is not None:
            self._retry_btn.clicked.connect(lambda: self._on_retry_callback and self._on_retry_callback())
        retry_row.addWidget(self._retry_btn)
        retry_row.addStretch(1)
        retry_row.addWidget(_hint(f"依据你的真实转写 {int(report.get('transcript_chars') or 0)} 字", "SmallMuted", wrap=False))
        lay.addLayout(retry_row)

    def _again(self) -> None:
        self.restart_requested = True
        self.accept()
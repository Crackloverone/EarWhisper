# 更新日志（CHANGELOG）

本文件记录耳语提词 EarWhisper 每个版本的具体改动、验证情况与发布时间（UTC+8）。

---

## v1.1.1 —— 2026-12-18 18:01（UTC+8）

**版本定位**：在 v1.1.0 基础上新增提词台全局键盘快捷键与快捷键说明面板，纯前端交互增强 + 健康检查版本同步。

### 新增键盘快捷键（`frontend/src/components/Console.jsx`）

- `空格`：开始提词 / 暂停 / 继续；已结束且关闭总结后可「再讲一次」。
- `S`：跳过当前句；`R`：回到当前句开头重讲。
- `←` / `→`：上一句 / 下一句（WS `prev` / `next` → `session.step_cue`）。
- `H`：我自己停一下（切换 hold，暂停/恢复耳语提醒计时）。
- `Ctrl/⌘ + Enter`：结束本次提词并查看总结（仅进行中生效）。
- `P`：重播上一条耳语。
- `M`：耳语静音 / 恢复（静音时 `whisperVolume = 0` 并持久化；恢复时还原上一次音量）。
- `[` / `]`：卡顿阈值 −0.1s / +0.1s（范围仍限制在 1.0–2.5s，调整后即时同步服务端）。
- `F`：全屏 / 退出全屏。
- `Ctrl/⌘ + ,`：打开 / 关闭设置面板；`?`：打开 / 关闭快捷键说明面板；`Esc`：按层级关闭快捷键面板 / 总结 / 编辑 / 设置 / 抽屉。

### 防误触与界面

- 全局 `keydown` 监听会自动忽略输入框、文本域、下拉框、可编辑区域与中文输入法组合态（`isComposing`）；设置 / 编辑 / 总结 / 快捷键面板或移动端抽屉打开时，只响应 `Esc`（及快捷键面板的 `?`、`Ctrl/⌘ + ,`），不会触发背后的提词控制。
- 按住按键产生的系统重复事件不会重复切换（`e.repeat` 忽略），避免狂跳句子或反复暂停；空格拦截页面滚动并阻止聚焦按钮的二次 click。
- 顶部栏新增键盘图标按钮（title「快捷键（按 ? 查看）」）；底部「我自己停一下 / 跳过 / 重来」按钮 tooltip 补充快捷键提示；新增 `ShortcutHelp` 面板，按三组（提词控制 / 耳语与调试 / 界面）展示全部快捷键与说明，支持点击遮罩、关闭按钮、`知道了`、`Esc`、`?` 关闭。
- **按钮内直接标识快捷键**：开始/暂停/继续主按钮显示 `空格`，结束按钮显示 `Ctrl↵`，`我自己停一下` / `跳过` / `重来` 右上角分别显示 `H` / `S` / `R`，耳语「重播这一句」显示 `P`，顶部快捷键按钮与设置按钮右上角显示 `?` 与 `Ctrl,`（移动端自动隐藏图标角标，避免拥挤）。
- 耳语音量静音修复（`frontend/src/lib/player.js`、`SettingsSheet.jsx`、`Console.jsx`）：播放器音量下限由 0.1 放宽到 0，设置页音量滑块最小值改为 0（显示「已静音（M 恢复）」），本地缓存加载允许 `whisperVolume = 0`，保证 `M` 静音真正无声且刷新后保持静音状态。
- `/api/health` 的 `features` 新增 `keyboard_shortcuts: true`；版本号升级为 `1.1.1`（后端 `config.py` 与前端 `package.json` / `package-lock.json` 同步）。
- README 新增 v1.1.1 快捷键说明表。

### 验证记录（2026-12-18）

- 前端 `npm run build` 成功（1983 modules，`frontend/dist` 已更新）。
- 后端全量测试回归：`pytest tests -q -p no:cacheprovider` → **80 passed**。
- 服务重启后 `/api/health` 显示 `version: 1.1.1`。

---

## v1.1.0 —— 2026-12-18 17:55（UTC+8）

**版本定位**：在 v1.0.0 双语版（commit `00d5cd3`，tag `v1.0.0`）基础上完成的一轮识别准确度、实时度与交互体验升级，共 7 项优化。

### 1. 英文改述 / 漏词语义兜底（`backend/semantic.py`、`backend/session.py`）

- 英文与双语稿启用本地 Ollama **`bge-m3`** 多语言向量模型（`/api/embed` 批量接口，失败回退 `/api/embeddings`，输出 1024 维向量；中文继续使用本地 `bge-small-zh-v1.5`）。
- **只在低置信度时异步召回**：实时对齐在线程池中执行；英文/双语稿先算字面证据，若 `score ≥ 32` 且 `fuzzy ≥ 0.55` 则判定字面证据充分，直接跳过快路径语义召回，避免英文误跳。
- **保守前向窗口**：英文只允许向当前位置之后 `≤ 280` 字符的候选跳转，最多 3 步阈值逐级提高（`threshold + 0.06 / +0.12 / +0.18`），并保留字面证据优先与 `semantic_jumps` 统计。
- **预热修复**：实测 Ollama 冷加载 `bge-m3` 约 4–6 秒，超过实时兜底 1.8 秒超时。服务启动后台预热改用 ≥15 秒冷启动超时，预热完成后实时编码为毫秒级；模型不可用时安全跳过并记录 `multilingual_error`。
- 新增配置：`EAR_SEMANTIC_MULTILINGUAL_MODEL`（默认 `bge-m3`）、`EAR_SEMANTIC_OLLAMA_TIMEOUT_MS`（默认 1800）、`EAR_SEMANTIC_ENABLED_LANGS`（默认 `zh,en,mixed`）。

### 2. 延迟统计看板与性能优化（`backend/asr.py`、`backend/session.py`、`backend/app.py`、`frontend/src/lib/audio.js`、`frontend/src/lib/player.js`、`Console.jsx`、`SettingsSheet.jsx`）

- 新增实时指标链路：
  - **音频采集 → ASR 输出**（`last_asr_ms / avg_asr_ms`）
  - **识别 → 对齐 / 光标更新**（`last_align_ms / avg_align_ms`）
  - **收音 → 对齐端到端**（`last_e2e_ms / avg_e2e_ms`）
  - **触发提示 → 开始播放**（`last_play_ms / avg_play_ms`，由前端播放器在真正出声时发送 `playback{whisper_id, client_ms}` 上报）
  - **进程 CPU 占用**（`psutil` 每秒采样一次，100ms 级 tick 携带 `perf`）、**备路解码次数**、**音素推进次数**、**声纹擦边放行次数**。
- 提词台右侧新增「延迟看板」卡片；设置面板「本地链路与缓存」新增延迟指标格。
- 前端麦克风分块由 20ms（320 样本）合并为 **40ms（640 样本）**，WebSocket 消息数与线程切换减半。
- **双引擎按需解码**：主引擎识别结果高置信（`fuzzy ≥ 0.58` 且 `score ≥ 24`）时，备路引擎只塞入音频缓冲、不解码；仅低置信度时触发备路解码，且备路只在英文/双语稿且开启集成识别时创建。

### 3. 英文场景声纹门控适配（`backend/speaker.py`、`backend/session.py`、`frontend/src/components/SettingsSheet.jsx`）

- 根据稿本语言自动调整阈值：英文/双语稿启用语言自适应因子 **×0.86**（`EAR_SPEAKER_LANG_FACTOR_EN`，默认 0.86；`EAR_SPEAKER_THRESHOLD_EN` 默认 0.30）。
- **擦边相似不回滚进度**：相似度落在 `[阈值 × 0.78, 阈值)` 时按「本半句不确定」放行进入识别，不拒绝、不回滚已读进度；只有明显非讲者声音才触发拒绝与回滚。
- 设置面板显示当前声纹状态、有效阈值（含自适应说明）、最近相似度；新增 **「重新记住我的声音」** 快捷按钮（WS `speaker_remember` → `session.remember_speaker()`），用于换麦/嗓音变化/切换语言后重新采集本场声纹。
- 新增配置：`EAR_SPEAKER_SOFT_RATIO`（默认 0.78）。

### 4. 英文词级音素匹配（`backend/phonetics.py` 新建、`backend/aligner.py`、`backend/hotwords.py`）

- 基于 Piper 英文词典 `vits-piper-en_US-lessac-medium/lexicon.txt` 构建英文词 → 归一化 IPA 音素表，并提供启发式音素编码兜底；`word_similarity()` 同时比较拼写与音素，短词（≤3）打折避免误配。
- 对齐器英文/双语稿新增 **词级音素 DP 兜底**（`AlignResult.method = "phonetic"`）：字面与锚点匹配都失败时，取转写最后 10 个英文词，在当前位置附近 `[pos-24, pos+300]` 字符窗口内做音素匹配；要求至少 3 个匹配词、至少 2 个匹配词位于当前位置之后、相似度 ≥ 0.72，且只允许局部前向推进，不回退、不误跳。
- 热词纠错也加入音素相似度（长度 ≥5 的词按音素相似度择优），对 `teleprompting`、专有名词等拼写变形更稳。

### 5. 热词偏置真正进入解码（`backend/asr.py`、`backend/hotwords.py`、`backend/session.py`）

- 新增 `SpeechEngine.encode_hotwords()`：把稿本热词（英文技术词优先 + 中文 2–6 字关键词）编码为 sherpa-onnx `create_stream(hotwords=...)` 可接受的文本——中文按单字空格分隔、英文使用 `tokens.txt` 中**不带 `▁` 前缀**的 ASCII 子词贪心切分，短语间以 `" / "` 连接。
- 流式 Zipformer 引擎（中文 / 双语）加载时改用 `modified_beam_search`（`max_active_paths=4`、`hotwords_score=1.2`），失败自动回退 greedy；`new_stream(hotwords=..., lang=...)` 异常时回退普通流。
- 会话级缓存编码结果，新增配置：`EAR_ASR_HOTWORDS_DECODE`（默认 1）、`EAR_ASR_BEAM_SIZE`（默认 4）、`EAR_ASR_HOTWORDS_SCORE`（默认 1.2）。

### 6. 个性化提示策略（`backend/session.py`、`backend/app.py`、`frontend/src/components/SettingsSheet.jsx`、`Console.jsx`）

- `hint_mode` 从 2 种扩展为 **5 种**：
  1. `resume_stop`：随讲停止（默认，保持原方案）
  2. `fixed`：固定字数，讲者重新开口也会把这一段读完
  3. `next_words`：只提示接下来 N 词/字，不跨句，随讲停止
  4. `word_by_word`：卡顿逐词提示，每次 2 个单位；重复提醒自动向后推进 2 个单位，避免反复念同一个词
  5. `adaptive`：语速自适应提示长度，按最近语速 EMA 与名义语速（中文 4.5 字/秒、英文 13 词/秒）的比例在基准 ±40% 内调整，并夹在 4–30 单位之间
- 除 `resume_stop` 外均直接从原稿截取（`provider="script"`、`llm_ms=0`），不等待大模型，出声更快；设置面板改为 5 模式网格按钮与对应说明/滑块。

### 7. 句内中英混读 TTS（`backend/tts.py`）

- 新增 `split_bilingual_segments()`：把同一句内的中文/英文片段切分为 `(lang, segment)` 列表；纯中文或纯英文句子仍走原路径。
- `TTSService._generate_mixed()` 逐段选择音色（中文段用中文 Piper/MeloTTS，英文段优先 `en_lessac` Piper，其次具备英文能力的 MeloTTS），片段间插入 60ms 静音，统一重采样到 24 kHz 后再应用耳语音效并写入缓存。
- 实测：`我的课题是 MediaPipe 姿态识别系统。` 走小雅音色合成成功（约 3.0s 冷合成，输出 197 KB WAV），`Good morning professors and students.` 约 0.24s；缓存 key 仍沿用 `voice + text`。

### 其他改动

- `/api/health` 版本号升级 `1.1.0`，`features` 新增：`phonetic_match`、`asr_hotwords_decode`、`semantic_multilingual`、`speaker_lang_adapt`、`intra_sentence_bilingual_tts`、`audio_chunk_ms: 40`、`alt_engine_on_demand`、`latency_dashboard`，`hint_mode` 字段列出 5 种模式；`defaults` 新增 `speaker_threshold_en`。
- WebSocket 新增消息：`speaker_remember`、`playback{whisper_id, client_ms}`。
- 前端版本与 `frontend/package.json` / `package-lock.json` 同步为 `1.1.0`；新增样式（提示模式网格、声纹实时状态、延迟看板、设置页延迟指标）。
- 新增测试文件 `tests/test_v110.py`（7 项）：英文音素词典与相似度、对齐器音素兜底、热词编码、中英混读分段、声纹语言自适应与重新记住、逐词/自适应/接下来 N 词提示模式、延迟指标快照与播放上报。

### 验证记录（2026-12-18）

- 后端全量测试：`pytest tests -q -p no:cacheprovider` → **80 passed**（原 v1.0.0 基线 73 项 + 新增 7 项）。
- 前端生产构建：`npm run build` → 成功（1983 modules，产物 `frontend/dist` 已更新）。
- 本地服务重启后 `/api/health` → `version: 1.1.0`，中英文流式模型与备路模型就绪，`semantic.multilingual_available: true`（`bge-m3` 预热成功）。
- 本地 TTS 实测：中英混合句分段合成、英文 `en_lessac` 合成均成功输出有效 WAV。
- 检查中修复的问题：`bge-m3` 冷启动（~4.6s）超过 1.8s 实时编码超时导致预热被误判不可用 → 预热改为 ≥15s 冷启动超时，已复测通过。

### 升级说明

- 新增环境变量均为可选，不配置即使用默认值；建议先重启后端再刷新前端缓存（前端 `dist` 已更新）。
- 语义兜底英文能力依赖本机 Ollama 已安装 `bge-m3`（缺失或未启动时自动跳过，不影响字面/音素对齐）。
- Git 提交：`release: v1.1.0 识别准确度、实时度与个性化提示升级`；标签：`v1.1.0`（`v1.0.0` 仍可通过原标签/Release 找回）。

---

## v1.0.0 —— 2026-12-17

- 中英双语演讲稿版：双语流式 ASR 路由与双引擎集成、英文符号/数字口播展开与对齐、英文切句与防误跳加固、英文 Piper 音色 `en_lessac` 逐句自动切换、英文 LLM 提词与清理、声纹门控与提示模式（随讲停止 / 固定字数）等。
- 基线测试 73 passed；Git 标签 `v1.0.0`（commit `00d5cd3`）。
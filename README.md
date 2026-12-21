# 耳语提词 EarWhisper

> **只在卡壳时，才轻轻说下一句。**  
> 把稿子交给电脑或手机，戴上任意一副带麦克风的耳机；系统实时听你讲到哪，平时闭麦，你停顿超过 2 秒，才在耳边小声提下一句——不看屏、不占手、不打断眼神交流。

> **刚 clone / 下载本仓库？** 最新最终版已同步到 `main` 与 `bilingual` 分支：`git clone https://github.com/Crackloverone/EarWhisper.git`（也可显式 `-b bilingual`）。首次上手请先看 **[使用手册.md](使用手册.md)**；本仓库是轻量化代码仓库，`models/` 不随 Git 下发（`.gitignore` 忽略），模型下载与配置见 **[README_SETUP.md](README_SETUP.md)**。

答辩、面试、婚礼致辞、工作汇报都怕同一个瞬间：背到一半大脑空白。耳语提词把「听你讲到哪 → 发现你卡住 → 只补下一句 → 你一开口立刻收声」做成了一个完整闭环：不注册、不训练声音、不需要提词器硬件，打开就能用。

---

## 两个版本：Web 端与原生 GUI 桌面客户端（v1.4.0）

同一套后端、模型与数据目录，提供两种使用形态：

| 版本 | 启动方式 | 特点 |
| --- | --- | --- |
| **Web 版** | 双击 `start.bat`，或 `pwsh -File .\start.ps1` | 浏览器访问 `http://127.0.0.1:8000/`，原有使用方式完全不变 |
| **原生 GUI 桌面版（源码启动）** | 双击 `start-gui.bat`，或 `pwsh -File .\start-gui.ps1` | 完全由 PyQt5 原生控件实现的桌面客户端（非网页套壳、不依赖 WebView）；直接采集麦克风音频、播放耳语、管理稿本与设置 |
| **原生 GUI 桌面版（打包 exe，可选）** | 运行 `build_gui.ps1` 后双击 `gui_dist\EarWhisper-GUI\EarWhisper-GUI.exe` | 独立文件夹版，无需浏览器；`models/` 放在 exe 同级目录或设置 `EAR_MODELS_DIR` |

原生 GUI 版要点：

- 安装桌面依赖：`python -m pip install -r requirements-gui.txt`（`PyQt5==5.15.11`、`sounddevice==0.5.3`、`websocket-client==1.9.0`，以及可选打包依赖 `pyinstaller`）。
- 界面与交互：与 Web 版一致的三栏工作台展示稿本、逐字高亮、耳返提示、延迟看板与现场动态；支持 **演讲 / 答辩 / 背诵** 三种模式切换、遮稿、演示注入、完整设置弹窗、快捷键速查与总结结算弹窗；答辩模式提供原生录音与智能纪要弹窗，全部为纯 Qt 控件（不嵌 WebView）。
- 音频链路：`desktop/audio.py` 通过 `sounddevice` 直接打开麦克风，以 40ms 块重采样为 16kHz 单声道 PCM 送入后端；耳语 WAV 在后台线程按音量与左/右/双耳声道设置播放，可随时打断重播。
- 耳机媒体键（v1.5.1 加固）：会话进行中（含演示背诵模式）直接按耳机上的播放/暂停键即可暂停，再按一次继续；Windows 下使用 `WH_KEYBOARD_LL` 低级键盘钩子优先吞掉媒体键的按下与抬起，并尽力配合系统热键注册；未开始或结束后自动交还系统媒体控制，不影响日常听歌。用户态无法做到内核级绝对最高，若耳机通过系统媒体会话绕过键盘钩子，建议改用键盘媒体键或关闭后台音乐软件。
- 首次开讲倒计时（v1.5.1）：可在设置面板把「首次开讲倒计时」设为 0–10 秒（默认 3 秒）；每次点开始 / 重新开讲先倒计时再自动开启麦克风，倒计时期间可按 `Esc` 或点「取消倒计时」中止。
- 端口与复用：默认优先复用本机已运行的 EarWhisper 服务（Web 版或另一个窗口），避免重复加载模型；端口被其它项目占用时自动顺延；只有由本客户端启动的后端会在关窗时停止。
- 路径规则：开发模式与 Web 版共用 `models/`、`data/`；打包 exe 在仓库外独立运行时数据与日志写入 `%LOCALAPPDATA%\EarWhisper\data`，日志固定记录到 `data/logs/desktop.log`，模型按「`EAR_MODELS_DIR` → exe 同级 `models/` → 上级目录」查找。
- 打包说明：`build_gui.ps1` 生成 `gui_dist\EarWhisper-GUI\` 并写入《使用说明.txt》。为控制体积默认排除 `torch` / `transformers`（约 500MB），此时打包版的中文语义兜底会显示未加载；其余识别、对齐、声纹、提词、小爱同学与背诵模式均可正常使用。需要完整语义能力时请用源码方式 `start-gui.bat`。
- 自检命令：`python -X utf8 desktop\main.py --check`（查看路径解析）与 `python -X utf8 desktop\main.py --headless-check`（不弹窗，启动/接入后端并检查 `/api/health`）。

---

## 中英双语演讲稿版本（`bilingual` 分支）

在保留中文版（`zh-cn-backup` 分支 / `v1.0.1-zh-cn` 标签）的基础上，当前分支支持**纯英文稿**与**中英混合稿**：

- **语言自动检测**：稿本级 `zh / en / mixed` 与句级 `zh / en / mixed` 双判断（`backend/lang.py`）；内置示例新增「答辩 · 中英双语开场」，稿本列表接口返回 `language` 字段。
- **双语 ASR 自动路由**：纯中文稿继续用轻量 `sherpa-onnx-streaming-zipformer-zh-14M`；英文/双语稿自动切换到本地 `sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20`（int8，约 1.8s 懒加载并启动后台预热，缺失时回退已有的流式 Paraformer 双语模型）。会话状态暴露 `language` 与 `asr_lang`。
- **英文符号/数字对齐与播报**：稿本与 ASR 转写统一做英文口播展开（`$500 → five hundred dollars`、`20% → twenty percent`、`C++ → C plus plus`、`30 FPS → thirty FPS`、`$1,200 → one thousand two hundred dollars` 等），解决英文稿含货币符号、百分号、数字时对齐停滞与 TTS 漏读；`ScriptModel.remaining_text` 会反向映射回原文 `$500`。
- **英文/双语防误跳加固**：远处跳转要求更长且唯一的匹配证据，并且必须两次包含新语音内容的连续 partial 指向同一目标（同一段 partial 重复刷新不算二次确认）；本地仍能自然对上当前句、或远处匹配片段在当前位置附近有相似/重复副本时不会自动远跳，避免读到 20% 处与 70% 处相似内容时默认中间已读。
- **英文切句与对齐**：英文句号会排除小数、省略号与 `Mr./Dr./e.g./i.e.` 等缩写；英文句按 96 字符归一上限软切，优先在空格/逗号处断开；支持 `(pause)` 等英文舞台提示清理；对齐器保留中英字符/拼音混合对齐，英文/双语稿的远距离跳转必须连续两帧确认，防止相似短句一瞬间把未讲的大段内容误判为已读。
- **英文实时跟随修复**：英文归一去空格后不能按 2 元字母组判断“本地是否已有相似段落”（任意英文都会共享大量高频字母对，导致读到第三部分仍被误锁在第二部分）。纯英文稿改用 4 元组判断重复段落，并提高自然前进/后退/句间跳转的最小连续匹配与密度要求，避免零散字母误推动光标；读到新部分时可在第一句内稳定跟到正确位置。
- **逐句双语 TTS**：新增英文 Piper 音色 `en_lessac`（`vits-piper-en_US-lessac-medium`）；`EAR_BILINGUAL_AUTO_VOICE=1` 时英文句子自动用 `en_lessac`，中文句子沿用当前所选音色（小雅/小语），滑动前瞻预合成也会逐句切换音色。`sherpa-onnx 2.x` 已移除内置 espeak 前端，英文 Piper 使用共享的 `lexicon-en-us.txt`（保存为模型目录下的 `lexicon.txt`）；合成前会把 OOV 英文长词按词典拆成已知词根（如 `teleprompting → tele prompting`）、把 `ASR` 等全大写缩写拆成字母，避免直接漏读。
- **英文提词与清理**：LLM 对英文句自动切换英文 system prompt（最多 12 个英文词、从第一个词原样复述），保留单词间空格、按 84 字符且尽量在空格处截断；严格前缀校验同样阻止漏掉开头单词；中文语义兜底（`bge-small-zh`）对英文/双语稿自动停用，避免中文语义模型误召回。
- **接口与前端**：`/api/health` 的 `features` 新增 `bilingual_script / bilingual_auto_voice`；`/api/tts/cue`、`/api/tts/prewarm`、会话耳语均按句选音色；设置面板新增英文音色卡片，示例稿卡片显示「中文 / English / 中英双语」标签。

### v1.1.0 优化（2026-12-18）

- **英文改述 / 漏词语义兜底**：英文与双语稿接入本地 Ollama `bge-m3` 多语言向量（`/api/embed`，1024 维），仅在字面/音素匹配置信度低时异步召回；字面证据优先，英文只做当前位置附近 ≤280 字符的保守前向跳转，模型不可用时安全跳过。中文继续使用本地 `bge-small-zh-v1.5`。
- **延迟统计看板与性能优化**：新增「音频采集→ASR」「识别→对齐/光标」「收音→对齐（端到端）」「触发提示→开始播放」「进程 CPU / 备路解码 / 音素推进」实时指标，`tick` 消息携带 `perf`，提词台右侧与设置面板均可见。前端麦克风分块由 20ms 改为 40ms（640 样本）减少 WebSocket 与线程切换；双引擎备路仅在英文/双语稿且主引擎低置信度时解码。
- **英文声纹自适应**：英文/双语稿声纹阈值自动 ×0.86 自适应；擦边相似（≥阈值×0.78）按本半句不确定放行，不回滚已读进度；设置面板显示实时声纹状态/阈值/最近相似度，并提供「重新记住我的声音」快捷操作（WS `speaker_remember`）。
- **英文词级音素匹配**：基于 Piper `lexicon.txt` 构建英文词音素表，新增局部词级音素 DP 兜底（前向 ≤300 字符、至少 3 词音近匹配），ASR 拼写走样时仍能推进；热词纠错同样加入音素相似度。
- **热词偏置进入解码**：把稿本术语/高频词编码为 sherpa-onnx `create_stream(hotwords=...)` 文本，转流式 Zipformer 引擎改用 `modified_beam_search`（`max_active_paths=4`、`hotwords_score=1.2`），提升首遍识别命中率；失败自动回退 greedy。
- **个性化提示策略**：新增 `next_words`（只提示接下来 N 词、不跨句）、`word_by_word`（卡顿逐词，每次 2 个单位，重复提醒自动后移）、`adaptive`（按最近语速 EMA 自适应提示长度，基准 ±40%）；与原有 `resume_stop`、`fixed` 共五种模式。
- **句内中英混读**：TTS 对同一句内的中文/英文片段自动分段，中文用中文音色、英文用 Lessac 英文音色，片段间留 60ms 停顿并统一重采样到 24 kHz，缓存与试听链路保持不变。

### v1.1.1 快捷键（2026-12-18）

提词台新增全局键盘快捷键，输入框聚焦或设置/编辑/总结弹窗打开时自动禁用，避免误触；点顶部键盘图标或按 `?` 可查看快捷键面板。对应按钮上直接标注了快捷键（开始按钮 `空格`、结束 `Ctrl↵`、停一下 `H`、跳过 `S`、重来 `R`、重播 `P`、设置 `Ctrl,`、快捷键 `?`）。

| 快捷键 | 功能 |
| --- | --- |
| `空格` | 开始提词 / 暂停 / 继续（已结束且关闭总结时再讲一次） |
| `S` | 跳过当前句 |
| `R` | 回到当前句开头重讲 |
| `←` / `→` | 上一句 / 下一句 |
| `H` | 我自己停一下（暂停/恢复耳语计时） |
| `B` | 切换演讲模式 / 背诵模式 |
| `Ctrl/⌘ + Enter` | 结束本次提词并查看总结 |
| `P` | 重播上一条耳语 |
| `M` | 耳语静音 / 恢复（音量设为 0，状态可持久化；设置页音量滑块支持 0%） |
| `[` / `]` | 卡顿阈值 −0.1 秒（更敏感）/ +0.1 秒（更克制） |
| `F` | 全屏 / 退出全屏 |
| `Ctrl/⌘ + ,` | 打开 / 关闭设置面板 |
| `?` | 打开 / 关闭快捷键面板 |
| `Esc` | 关闭快捷键面板 / 总结 / 编辑 / 设置 / 抽屉 |

### v1.2.0 背诵助记与语音助手「小爱同学」（2026-12-21）

- **背诵助记模式**：提词台顶部可一键切换「演讲模式 / 背诵模式」（快捷键 `B`），也可在设置面板「使用场景」选择。背诵时稿件与左侧稿本自动模糊遮住（可点「显示稿件」临时查看），忘记时不用翻书，耳机会按「首字引子（3 字/词）→ 补充更多（8 字/词）→ 完整句」递进提醒；切到背诵默认卡顿阈值 `1.5s`、同一句最多提醒 `3 次`，仍可手动调整。内置「背诵 · 《岳阳楼记》节选」样稿。
- **语音助手「小爱同学」**：开始后直接说唤醒词 + 指令即可操作，不需要唤醒词的原「跳过 / 重来 / 停」仍然兼容；执行后会有一句简短语音回应。
  - `小爱同学，重新开始` / `从头开始`：回到第 1 句。
  - `小爱同学，从第三段开始` / `从第二句开始` / `从“研究背景”开始`：按段落、句子或内容关键词定位。
  - `小爱同学，提示一下`：立刻给一次提示。
  - `小爱同学，下一句` / `上一句` / `重来这句`：跳转或回退。
  - `小爱同学，暂停`：进入语音待机（麦克风保持待机，只等唤醒指令），说 `小爱同学，继续` 或 `小爱同学，从第三段开始` 会自动恢复；手动按空格 / 按钮暂停仍会关闭麦克风。
- **其它**：演示模式新增「小爱同学」快捷按钮；`/api/health` 新增 `recite_mode / recite_hint_stages / voice_assistant / wake_word / assistant_commands`；后端版本与前端版本均为 `1.2.0`。

### v1.3.0 双版本：Web 端 + GUI 桌面客户端（2026-12-21）

- **桌面客户端**：新增 `desktop/`，用 `pywebview` 创建原生桌面窗口并直接进入提词台；启动画面、窗口图标、高 DPI 自适应与居中显示均已处理。
- **自动后端管理**：优先复用已运行的 EarWhisper 服务，否则在后台线程启动 uvicorn 并自动选择空闲端口；窗口关闭时只停止由本客户端启动的后端。
- **双入口**：Web 版继续使用 `start.bat` / `start.ps1`；GUI 版使用 `start-gui.bat` / `start-gui.ps1`；另提供 `requirements-gui.txt` 与 `build_gui.ps1` 可选打包 Windows 文件夹版 exe。
- **其它**：后端版本与前端版本更新为 `1.3.0`；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.4.0 原生 Qt 桌面客户端（2026-12-21）

- **彻底去除 WebView 套壳**：`desktop/` 重写为完全由 PyQt5 原生控件实现的桌面客户端（`window.py / dialogs.py / theme.py / audio.py / session_client.py`），不再内嵌任何 HTML 页面或依赖 WebView2；Web 版（`start.bat` / `start.ps1`）保持不变。
- **原生能力**：`sounddevice` 直接采集麦克风并重采样至 16kHz PCM 发送后端；本地耳语 WAV 在后台线程按音量/声道播放；稿本编辑、设置、快捷键、结算等均为原生弹窗。
- **入口与打包**：`start-gui.bat` / `start-gui.ps1` 改为启动原生客户端；`requirements-gui.txt` 更新为 PyQt5 + sounddevice + websocket-client；`build_gui.ps1` 打包 PyQt5 原生应用；后端与前端版本号更新为 `1.4.0`。详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.4.1 耳机播放 / 暂停键控制（2026-12-21）

- **原生客户端**：会话进行中（演讲 / 背诵 / 演示模式均可）按耳机播放/暂停键暂停，再按一次继续；Windows 下用全局低级键盘钩子监听媒体键，不在前台也能响应，空闲与结束后自动放行给系统；快捷键速查表已补充说明。
- **其它**：Web 版原有 Media Session 媒体键能力保持不变；后端与前端版本号更新为 `1.4.1`；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.4.2 原生界面与 Web 提词台对齐（2026-12-21）

- **原生客户端界面重构**：PyQt5 桌面端改为与 Web 版 Console 一致的独立顶栏 + 左侧提词稿（按段落分组、当前句深色卡、点击跳稿）+ 中间舞台（上一句/当前句逐字高亮/下一句 + 演示条 + 控制坞与阈值仪表）+ 右侧信息栈（深色耳返提示卡、三格迷你统计、延迟看板、8 格电平条实时听到、圆点时间线现场动态、小爱同学卡）。
- **纯原生控件**：新增自绘 `MicMeter` 电平条与 `WaveBars` 耳返波形，仍不使用任何 HTML / WebView；Web 版界面与功能保持不变。
- **修复**：修正现场动态渲染中 `_event_tone` 缺少静态方法声明导致的真实会话进程中止，以及波形自绘控件浮点参数崩溃；演示模式真实会话冒烟通过。
- **其它**：后端与前端版本号更新为 `1.4.2`；全量测试 113 passed；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.6.5 小爱同学唤醒全链路修复（2026-12-21）

- **修复唤醒无反应**：定位到流式 ASR 吞字/误识（小爱同学曾、小艾同学曾庭、提示意、重新开）、端点离线结果被稿本匹配筛选丢弃、暂停待机不跑离线复核、唤醒词只认文本开头四类问题。
- **双层唤醒链路**：背诵模式解码热词优先偏置唤醒词与常用指令；流式阶段支持拼音近音/截断（提示意≈提示一下、曾庭≈暂停、从第五段）、任意位置唤醒词与 1 秒指令保护期；端点用离线 Paraformer 二次识别兜底，激活与语音待机都先查唤醒再做稿本筛选。
- **兼容误识别**：覆盖 `小[ai4]同学`（小艾/小赖/小菜/小蔡…）、首字同音（晓爱同学）、`我爱同学` 误识、「小爱 / 小爱同」截断，以及「我爱同学暂停」「小艾同学曾庭」等真实音频误识样例。
- **启动脚本不再复用旧版后端**：`start.ps1` 会对比 `/api/health` 的版本与当前代码版本；若 8000 端口上还是升级前旧进程，自动忽略并顺延到下一个空闲端口启动新版本，同时提示旧进程 PID，避免反复测试实际连到旧代码。
- **验证**：真实本地 ASR 音频端到端验证「从自然界与人类社会开始 / 从第五段开始 / 提示一下 / 暂停 / 继续」全部命中；全量 pytest 135 passed。
- **其它**：版本号更新为 `1.6.5`（仅本地提交，未推送）；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.6.4 同词防跳段、标题更新与麦克风输入修复（2026-12-21）

- **同词/同句不再误跳段**：在对齐器统一加入“近期复述检测”，当稿子后文存在相同或相似句子时，重复刚说过的话不会被当作跳到后文副本的证据；必须继续说出了独特的新内容才允许自动跳稿。该逻辑位于三种模式共用的 `ScriptAligner` 与语义兜底入口，演讲/背诵/答辩同时生效。
- **导航栏标题改为 X EarWhisper**：Web 品牌标题、浏览器标题、原生客户端顶栏与窗口标题统一为 X EarWhisper。
- **原生客户端麦克风识别修复**：系统默认指向虚拟声卡（如 GVAUDIO / ToDesk Virtual Audio）或保存的设备索引失效时，自动切换到物理麦克风并提示；麦克风列表去重并过滤声音映射器/混音占位设备；采集提示显示当前使用的麦克风名称。
- **Web 端麦克风采集加固**：AudioWorklet 改为接入 0 增益下游节点，避免浏览器不拉取采集处理器；若 1.2 秒内无音频帧回调，自动切换 ScriptProcessor 兜底；指定麦克风被占用时回退默认设备。
- **冒烟不再污染设置**：原生 GUI 的自动化冒烟结束后恢复原 `gui_settings.json`，不再把演示模式/阈值写进用户配置。
- **其它**：版本号更新为 `1.6.4`（仅本地提交，未推送）；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.6.3 开讲倒计时语音播报修复（2026-12-21）

- **修复倒计时播报错位/串音/延迟**：Web 端与原生 GUI 的倒计时每拍增加独立序号，上一拍晚到的数字音频直接丢弃；到点先停掉上一拍，再播下一拍，避免数字重叠或顺序错乱。
- **当前拍优先合成**：`/api/tts/say` 新增优先级参数；倒计时当前数字/“开始”以高优先级请求，其余数字 140ms 后低优先级预热，不再出现预热请求排队把当前数字挤晚。后端启动时也会低优先级预热 1–10 与“开始”的数字语音。
- **Web 输出设备与音量**：倒计时播报会路由到所选耳机输出设备，并避免被耳语静音设置意外静音；TTS 不可用时仍回退浏览器语音播报。
- **其它**：`bilingual` / `main` 同步推送，版本号更新为 `1.6.3`；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.6.2 答辩角色声纹自动确认（2026-12-21）

- **主讲人声纹渐进建模**：答辩汇报阶段不再只在开头采一次声纹，而是持续采集主讲人语音、随汇报累积并平滑更新模型，越讲越准；进入答辩环节前会合并剩余语音，断线重连可恢复累计样本。
- **答辩工作台自动确认角色**：移除「确认为学生 / 确认为教师」手动按钮与分段角色下拉框；离线转写按主讲人声纹自动把主讲人标为「学生（主讲人）」、其他发言人标为「教师（评委）」，转写分段、SpeakerPanel、证据复盘、答辩纪要与导出标注保持一致；未匹配到声纹的说话人显示「待自动确认」并保持匿名。
- **界面文案统一**：Web 答辩工作台与原生 GUI 答辩弹窗统一为“声纹建模 / 自动确认师生角色”语义；仍保留说话人重命名与短片段合并以满足同人不同簇的整理需要。
- **其它**：新增渐进声纹建模与自动角色确认测试；版本号更新为 `1.6.2`；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.6.1 唤醒与答辩流转修复、旧服务防护（2026-12-21）

- **小爱同学唤醒修复**：支持「从第五段开始吧」等口语尾缀、只喊唤醒词后再跟指令、更多同音/童鞋别名；语音指令执行后 1 秒内不计算卡顿、不触发耳语。
- **答辩自动进入修复**：兼容实时事件的 `final / partial / heard` 文本并扩充收束语（我的演讲/汇报/答辩到此结束、请老师批评指正等）。
- **旧服务防护**：桌面端发现端口上是旧版本后端时不再接入，自动另起当前版本服务；如手动启动过后端，升级后请先关闭旧进程。
- **其它**：版本号更新为 `1.6.1`；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.6.0 倒计时语音、提示模式精简与答辩界面优化（2026-12-21）

- **倒计时语音播报**：首次开讲倒计时按秒播报「三、二、一、开始」（本地 TTS，失败时 Web 回退浏览器语音），取消倒计时即静音。
- **提示模式只留两种**：设置中仅保留「随讲停止」「固定字数」；固定字数支持 1–60 自定义（滑块 + 直接输入数字），中英文分别按字 / 词计算。
- **设置文案精简**：移除背诵模式下圈出的长段递进说明。
- **答辩自动进入与 UI 精简**：新增「我的演讲到此结束 / 我讲完了 / 演讲到此结束」等收束语，稿末或命中关键词自动进入答辩提问；答辩模块改为紧凑顶栏、阶段胶囊、四步处理链路，历史记录按需展开。
- **其它**：版本号更新为 `1.6.0`；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.5.2 背诵待机拾音、主人声纹与答辩统一提词台（2026-12-21）

- **背诵暂停保持收音**：背诵模式手动暂停或说「小爱同学，暂停」后麦克风不关，保持语音待机；说「小爱同学，开始背诵 / 继续 / 从第 N 句开始」即可恢复。演讲 / 答辩手动暂停保持原逻辑。
- **背诵主人声纹**：开口即自动采集并锁定主人声纹（约 2 秒），之后相似度不足的他人声音在识别与对齐前被拒绝，减少周围干扰。
- **模糊唤醒**：任何被识别为「小 + 第四声 ai/uai 字 + 同学/同雪」（小艾、小赖、小菜、小蔡、小太、小代等）都会触发唤醒，仍仅在背诵模式生效。
- **答辩先共用提词台**：答辩开始与演讲相同的提词界面与耳语，讲完最后一句或说收束语自动进入答辩提问 / 点评；Web 切入答辩面板、原生 GUI 弹出接续录音的答辩纪要窗口；修复进入问答时 Web 误关麦。
- **其它**：后端与前端版本号更新为 `1.5.2`；全量测试 124 passed；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.5.1 耳机媒体键独占加固与首次开讲倒计时（2026-12-21）

- **媒体键抢占优先级加固**：原生 GUI 的 `desktop/media_keys.py` 改为三层策略——`WH_KEYBOARD_LL` 低级键盘钩子优先吞掉媒体键按下 / 抬起（避免被后台音乐软件先响应）、尽力 `RegisterHotKey` + `QAbstractNativeEventFilter` 注册系统热键、保留主窗口 `WM_APPCOMMAND` 兜底；仅在会话进行中启用，空闲 / 结束后自动交还系统。说明：用户态无法保证内核级绝对最高，若耳机走系统 SMTC 媒体会话可能绕过键盘钩子。
- **首次开讲 0–10 秒倒计时**：Web 设置面板与原生 GUI 设置页新增「首次开讲倒计时」（默认 3 秒，范围 0–10 秒）；每次开始或重新开讲先显示倒计时遮罩，倒计时结束自动开启麦克风，支持 `Esc` / 取消按钮 / 切换场景中止。
- **其它**：后端与前端版本号更新为 `1.5.1`；全量测试 122 passed；原生倒计时与媒体键独占状态离屏冒烟通过；详见 [CHANGELOG.md](CHANGELOG.md)。

### v1.5.0 三模式：答辩录音与离线复盘（2026-12-21）

- **三种模式**：项目功能分为「演讲提词 / 答辩模式 / 背诵助记」，Web 端与原生 Qt 客户端均支持顶栏一键切换（快捷键 `B`）并在设置中可选；演讲与背诵原有逻辑保持不变。
- **答辩模式（移植自 `feat/defense-minutes`）**：一键开始全程录音并保存 WAV，支持汇报 / 提问 / 点评阶段标记；结束后自动离线转写（sherpa-onnx Paraformer + Silero VAD），用 ERes2Net 声纹聚类区分学生与评委；再结合本次答辩稿与术语库调用本地大模型纠错润色，输出结构化答辩纪要（摘要、术语纠错、汇报内容、老师提问、建议点评、待办）。
- **汇报提词同步与自动进答辩**：答辩模式的演讲稿与演讲模式一致（实时稿本对齐、逐字高亮、耳语提词与声纹门控）；当稿本讲完或识别到“我的汇报到此结束 / 谢谢各位老师”等收束语时，自动进入答辩提问环节并提示。
- **主讲人声纹区分**：汇报阶段自动采集并锁定主讲人声纹；离线转写以该声纹为锚点，将主讲人标为“主讲人（学生）”、其他发言人标为“评委 A/B…（老师）”，转写记录、复盘与纪要均沿用该区分。
- **复盘能力**：Web 端答辩页可查看自动处理链路进度与历史答辩记录，在转写工作台内编辑分段、重命名说话人、查看证据复盘与智能纪要，并导出纪要或原始录音；大模型不可用时自动回退规则整理并显式标注。
- **语音唤醒限制**：「小爱同学」唤醒词与语音操作仅在背诵模式生效；演讲 / 答辩模式不响应唤醒词，无唤醒词的「跳过 / 重来 / 停」保持兼容。
- **其它**：后端与前端版本号更新为 `1.5.0`；新增答辩核心测试，全量测试 122 passed；详见 [CHANGELOG.md](CHANGELOG.md)。

### 双语版新增本地模型

| 目录 | 文件 | 用途 |
| --- | --- | --- |
| `models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/` | `encoder-epoch-99-avg-1.int8.onnx`（182MB）、`decoder-epoch-99-avg-1.int8.onnx`（13MB）、`joiner-epoch-99-avg-1.int8.onnx`（3MB）、`tokens.txt` | 英文/中英双语流式 ASR（实测 SAPI/Piper 英文整句识别准确） |
| `models/vits-piper-en_US-lessac-medium/` | `en_US-lessac-medium.onnx`（63MB）、`tokens.txt`、`lexicon.txt`（共享 `lexicon-en-us.txt`，6.3MB） | 英文神经 TTS（单句合成约 0.2–0.3s） |

下载来源：双语 ASR 四个文件与英文 Piper 模型来自 `hf-mirror.com/csukuangfj/...` 对应仓库；英文 `lexicon-en-us.txt` 来自 sherpa-onnx `tts-models` 发布（GitHub 慢时可用镜像 `https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt`）。对应开关：`EAR_ASR_BILINGUAL_ENABLED`、`EAR_ASR_BILINGUAL_DIR`、`EAR_ASR_BILINGUAL_FALLBACK_DIR`、`EAR_BILINGUAL_AUTO_VOICE`。

---

## 1. 它能做什么

- **实时跟稿**：浏览器麦克风近场收音 → Silero VAD → 本地流式 ASR（sherpa-onnx Zipformer 中文 14M）→ 与稿子做模糊对齐；错字、同音字、临时改口、整段跳过、回头重讲都能跟住。
- **平时闭麦，卡顿才开口**：连续 1.0–2.5 秒（默认 2.0 秒，可拖动微调）没有匹配到新词，先确认你真的安静停下来了，才生成耳语；你重新开口的瞬间自动收起，不抢话。
- **真的用「耳朵」听**：本地离线神经语音（sherpa-onnx 推理，不再使用机械的 Windows System.Speech），自带两种接近真人的中文女声——**小雅**（清柔女声，合成约 0.3–0.6 秒，默认）与 **小语**（MeloTTS，更细腻、更像真人，合成约 1–1.9 秒）；合成后做轻微低通、压峰与淡入淡出的耳语化处理。合成失败或超时才会退回浏览器语音合成兜底。
- **Qwen 只补一句**：优先调用本地 Ollama `qwen2.5:3b` 取「紧接其后的原稿」，严格校验是否忠于原稿；模型慢、超时或胡编时立刻回退到原句，绝不卡住耳语。也可切换任意 OpenAI 兼容 API，或完全不用大模型（原句直提）。
- **三个语音指令**：说「跳过」「重来」「停」即可控制，不必碰屏幕；界面也提供等价按钮。
- **不误触**：支持「我自己停一下」（手动 hold，再次开口自动解除）；同一轮停顿里可设置每句最多提醒 1–3 次，避免连环催；暂停时评委提问随便聊，不会突然出声。
- **演示模式**：没有麦克风或环境嘈杂时，用「讲一句 / 跳稿 / 改口 / 语音指令」注入模拟识别文本，完整演完 60 秒答辩现场，不占用麦克风。
- **现场结算**：结束后给出讲述时长、讲稿完成度、耳语次数、接回次数、平均响应（判定→出声）、最快接回、识别字数、总卡顿等指标。

---

## 2. 60 秒答辩现场怎么演

面向观众投屏时，推荐用 **演示模式**（设置里打开「演示模式」），现场不需要真的讲话也能稳定复现：

1. 首页点 **「把稿子交给它」** → 选择示例稿 **《毕业答辩 · 开场陈述》**（共 10 句，约 53 秒）。
2. 右上角 **设置 → 运行与演示 → 打开「演示模式」**，关闭设置面板。
3. 点底部 **「开始提词」**；在「演示注入」条点两次 **「讲一句」**，屏幕舞台逐字高亮到第 02 句（Qwen 先开口讲稿）。
4. **停住**。2 秒多一点后：
   - 底部「卡顿时长」仪表跳到 `2.0s` 以上并变橙「已触发耳语」；
   - 右侧暗色耳返卡显示下一句原稿、`Qwen 智能提句 · qwen2.5:3b`、`停顿 2.3s 后开口 · 判定→出声 2xx ms`；
   - 浏览器把这一句外放（或戴耳机听），同时「现场动态」记下这条耳语。
5. 点 **「讲一句」** 模拟顺着讲下去：耳返卡立刻变成 **「已接上 · 耳语后 1.x 秒恢复讲述」**，耳语自动收起。
6. 点 **「跳稿」** 加演跳段：系统重新对齐到第 05 句并清空旧耳语，停 2 秒后提示的是新位置该说的那一句（本机实测 `停顿 2.8s 后开口 · 判定→出声 796 ms`）。
7. 点 **「改口」** 加演临时换说法：用不同措辞讲同一段，仍停在原句进度不跑偏。
8. 点语音指令按钮 **「跳过」/「重来」/「停」**（或真实麦克风下直接说出来）：分别触发跳句、回到当前句开头、暂停监听；底部「卡顿仪表」下方显示阈值 2.0s。
9. 把最后一句讲完 / 跳到稿末 → 弹出 **结算卡**：耳语提示、接回次数、平均响应（毫秒）、最快接回、识别字数等。
10. 真实演示：关掉演示模式，点「开始提词」并允许浏览器使用麦克风，对着耳机正常讲即可；`http://127.0.0.1:8000` 属于安全上下文，可以直接授权。

---

## 3. 快速开始

### 环境要求

- Windows 10/11、macOS 或 Linux（本机在 Windows 上验收；语音合成已改为纯 Python 的 sherpa-onnx 本地推理，不依赖系统语音包；若本地合成不可用会自动降级为浏览器 `speechSynthesis`）
- Python 3.10（64 位；`start.ps1` 支持用环境变量 `EAR_PYTHON` 指定解释器路径）
- Node.js 18+ / npm（可选，仅重新构建前端时需要；仓库已包含构建好的 `frontend/dist`）
- 浏览器：Edge / Chrome（推荐桌面版；手机可打开页面与演示模式，真实麦克风见第 8 节）
- [Ollama](https://ollama.com/)（可选，本地提词大脑；未启动时自动回退原句直提）

### 一键启动（Windows）

```powershell
cd <项目目录>
.\start.bat
# 或
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

- 首次运行若 `frontend\dist` 不存在会自动 `npm install && npm run build`；
- 后端在前台启动并打印日志，就绪后自动打开 `http://127.0.0.1:8000`；
- 按 `Ctrl+C` 停止服务；可用 `-NoBrowser` 不自动开浏览器，`-Port 8010` 换端口；
- 若服务已在运行，脚本会直接打开页面。

### 原生桌面 GUI 客户端（Windows）

```powershell
cd <项目目录>
python -m pip install -r requirements-gui.txt
.\start-gui.bat
# 或指定端口 / 查看前台日志
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start-gui.ps1 -Port 8010 -DebugMode
```

- 原生 GUI 版（PyQt5，不使用浏览器 / WebView）与 Web 版共用同一套后端、`models/` 与 `data/`，不会重复安装模型；
- 若 Web 版或另一个桌面窗口已经在运行，客户端会自动接入该后端；直接双击 `start-gui.bat` 不会打开浏览器；
- 需要独立文件夹版 exe 时运行 `pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_gui.ps1`，产物位于 `gui_dist\EarWhisper-GUI\`。

### 手动启动

```powershell
cd <项目目录>
python -m pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
python -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000>。首次启动要加载 ASR 模型、两种神经语音模型并预热 Qwen，约 10–25 秒；`GET /api/health` 返回 `ok: true` 即就绪。

前端开发模式（热更新，代理 `/api` 与 `/ws` 到 8000）：

```powershell
cd frontend
npm run dev
```

### 准备本地模型

**完整步骤、复制即用的 PowerShell 下载命令、文件清单、配置项与自检方法见：[README_SETUP.md](README_SETUP.md)。**

仓库不包含模型文件（`models/` 在 `.gitignore` 中），最少需要准备以下内容才能启动完整中文链路：

| 用途 | 路径 / 模型 | 获取方式 |
| --- | --- | --- |
| 流式 ASR · 中文主引擎 | `models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/` | hf-mirror `csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23` 或官方 `asr-models` Release |
| 端点二遍复核 ASR | `models/sherpa-onnx-paraformer-zh-small-2024-03-09/` | hf-mirror `csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09` |
| 流式 ASR · 英文/双语主引擎 | `models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/` | hf-mirror 同名仓库（仅需 int8 权重 + `tokens.txt`） |
| 流式 ASR · 双语备路（按需解码） | `models/sherpa-onnx-streaming-paraformer-bilingual-zh-en/` | hf-mirror 同名仓库（`encoder.int8.onnx` + `decoder.int8.onnx` + `tokens.txt`） |
| VAD | `models/silero_vad.onnx` | sherpa-onnx Releases `asr-models/silero_vad.onnx` |
| 声纹门控 | `models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` | sherpa-onnx Releases `speaker-recongition-models` |
| 耳语 · 小雅（默认中文音色） | `models/vits-piper-zh_CN-xiao_ya-medium/` | hf-mirror `csukuangfj2/vits-piper-zh_CN-xiao_ya-medium` |
| 耳语 · 小语（可选中文音色） | `models/vits-melo-tts-zh_en/` | hf-mirror `csukuangfj/vits-melo-tts-zh_en`（需要 `model.onnx`、`dict/` 等） |
| 耳语 · Lessac（英文音色） | `models/vits-piper-en_US-lessac-medium/` | hf-mirror 同名仓库 + 共享词典 `lexicon-en-us.txt` 保存为 `lexicon.txt` |
| 中文语义兜底（可选增强） | `models/bge-small-zh-v1.5/` | hf-mirror `BAAI/bge-small-zh-v1.5`（需 `torch` + `transformers`） |
| 提词大脑（可选） | Ollama `qwen2.5:3b` | `ollama pull qwen2.5:3b` |
| 英文/双语语义兜底（可选增强） | Ollama `bge-m3` | `ollama pull bge-m3` |

模型总大小约 1.0 GB（不含 Ollama 模型）。缺失可选模型时系统会自动降级，`GET /api/health` 的 `models` 字段会列出各模块就绪状态与可用音色；具体排查与离线迁移方法见 [README_SETUP.md](README_SETUP.md)。

---

## 4. 系统链路与架构

```text
耳机/麦克风
   │  Web Audio（16 kHz / 单声道 / 40 ms 一帧 PCM Int16）
   ▼
浏览器 Console（React）
   │  WebSocket /ws/session?script_id=…（二进制音频 + JSON 控制/事件）
   ▼
FastAPI + CoachSession（backend/session.py）
   ├─ Silero VAD ──► 只在检测到人声时送识别
   ├─ 流式 ASR（sherpa-onnx Zipformer，部分结果 + 端点检测）
   ├─ 语音指令判断（跳过 / 重来 / 停，仅完整短句）
   ├─ 模糊对齐（ScriptAligner：尾部半全局 DP + 防抖 + 改口/跳稿/重来）
   ├─ 卡顿检测（0.1 s 心跳：无新进度 ≥ 阈值 + 真正安静 → 触发）
   ├─ 提词大脑（Ollama qwen2.5:3b → OpenAI 兼容 API → 原句直提）
   ├─ 耳语合成（sherpa-onnx 本地神经语音：小雅 Piper / 小语 MeloTTS + 单线程队列 + 缓存 + 耳语化）
   └─ 事件推送：session_state / tick / asr / align / whisper / resume / jump / command
   ▼
浏览器字幕舞台 + 耳返卡 + 底部卡顿仪表 + 实时听到 + 现场动态 + 结算卡
```

### 关键技术点

1. **模糊对齐而不是逐字匹配**（`backend/aligner.py`）
   - 只对识别文本尾部窗口（最近约 72 个规范化字）做半全局动态规划；搜索区域 = 当前位置附近（回看 28 字 / 前瞻 260 字）+ 全文二元组关键词锚点定位出的候选段落，因此跨大段跳稿（例如从第 3 页直接讲第 9 页）也能在整篇稿子里接上，不再局限固定 360 字窗口；
   - 打分：匹配 `+20`、错字/同音 `-9`、多说的词 `-10`、跳过原稿 `-7`；容忍同音错字、改口、解释性插话与概括性换词，尾字允许“多说的语气词”不强行错配到下一句；
   - 改口漏掉几个字（对齐起点紧贴当前位置）按自然前进处理，不会被严苛的跳稿条件卡住；真正跨句/跨段跳稿需要连续匹配证据（匹配数、匹配率、得分、稿子侧密度同时达标），证据极强时立即跳、中等证据两次确认，且远处强匹配可胜过局部偶发碰字，避免进度停在上一段；
   - 回退超过阈值则判为「重来」；一次对齐约 5–15 ms，足够每 40 ms 音频跑一次。
2. **防误触发**（`backend/session.py`）
   - 触发条件：已开始、未暂停、未 hold、未结束、未在生成中、无新进度 ≥ 阈值，且最后一个有实际意义的词之后已安静 ≥ 0.32 s（或 VAD 不活跃 / 超过阈值 + 1.6 s 兜底）；
   - 语气词（嗯、啊、那个、就是……）不算进度，也不会把「卡壳嘟囔」当成恢复讲述；
   - 「我自己停一下」hold 期间绝不出声，再次开口自动解除；
   - 同一轮停顿里同一句默认最多提醒 2 次，第二次起至少间隔约 4.2 s（按阈值放大），且「再提醒」的耗时不计入首次响应指标。
3. **提词只忠于原稿**（`backend/llm.py`）
   - 提示词只让模型复述「紧接其后的原稿」，最多 22 字；
   - 输出清洗（去引号/前缀/多余解释）后做 grounded 校验（必须包含于目标剩余句，或连续片段占比 ≥ 78%），否则回退原句；
   - 硬超时默认 800 ms：超时立即返回原句并后台重新预热模型，不让慢请求拖住耳朵。
4. **延迟预算**（目标：停顿阈值到出声 < 1.5 s，默认音色「小雅」）
   - 卡顿阈值 2.0 s 到点时立刻触发；热态下 Qwen 约 0.2–0.4 s，小雅首合成约 0.3–0.6 s（命中缓存 <30 ms）；
   - 本机实测（CPU、qwen2.5:3b 热态、threshold 2.0、默认小雅）：首次提词 `停顿 2.8s 后开口 · 判定→出声 750 ms`，跳稿后新位置提词 `796 ms`，移动端 `265 ms`；换用「小语」时首次约 1.4–1.5 s；
   - 服务启动时后台预热首个提示句与 Qwen；合成由单个神经语音工作线程按优先级串行执行（实时耳语优先、同文本去重），会话进行中不再后台整篇预合成，避免抢占卡顿时的合成线程；
   - 实时耳语等待合成：小雅最多 1.15 s、小语最多 2.3 s，超时才改为「文字先到 + 浏览器语音合成即时朗读」，避免冷场。
5. **恢复讲述的精准识别**
   - 讲者重新开口、识别文本带来任何实质进度：立刻推送 `resume`（带耳语后恢复耗时、总停顿）并清除耳语显示；尚未触发耳语时只发 `whisper_cancel`；
   - 新进度出现时若仍在生成耳语，会递增 generation 作废旧结果，绝不补已经过时的那一句。
6. **耳语音频**
   - `backend/tts.py` 用 sherpa-onnx 离线加载两种 VITS 神经语音（默认小雅 Piper、可选小语 MeloTTS），纯 CPU 推理、不联网、不依赖 Windows 语音包；
   - 缓存 `data/audio/{sha1}.wav` 按引擎、音色、语速与文本区分，跨会话复用；`tts` 队列按优先级调度，实时请求可插队到待合成预热任务之前；
   - 合成后做轻微低通（≤6.8 kHz，80% 湿声 + 20% 原声保留清晰度）、峰值压到 0.86、首尾 8 ms 淡入淡出；输出 22.05 kHz（小雅）或 24 kHz（小语）单声道 WAV；
   - 前端 `whisperPlayer` 优先播放 WAV，失败或缺失时退回 `speechSynthesis`（zh-CN、音量 0.72、语速 1.05）。

---

## 5. 使用界面说明

- **首页**：产品说明、四类使用场景、替代方案对比、60 秒演示流程、技术链路。
- **稿本库 / 导入页**：粘贴正文或读取 `.txt / .md / .docx`（`.doc` 需另存为 `.docx`），自动按标点拆句并估算句数/字数/时长；支持标题、场景标签、示例稿、删除确认。
- **提词台（Console）**
  - 左栏 **提词稿**：按段落显示，当前句高亮，已讲部分带进度；开始后可点任意句手动定位。
  - 中间 **舞台卡**：上一句 / 当前句（逐字高亮已讲与当前字）/ 下一句（只有卡壳时才从耳机提醒）；顶部当前序号与整体进度。
  - 中间 **底部控制坞**：开始提词 / 暂停 / 继续 / 结束；「卡顿时长」大号仪表（待机 → 闭麦监听 → 快到了 → 已触发耳语 → 已接回）与阈值滑块（1.0–2.5 s）；「我自己停一下」「跳过」「重来」。
  - 右栏 **耳返 · 耳边提示**：待机 / 正在听你说 / 正在组织下一句 / 耳语正文 + 来源（Qwen 智能提句、原句直提、原句兜底）+ 指标 + 重播 / 已接回 / 已暂停 / 手动停一下 / 已完成。
  - 右栏 **实时听到**：流式识别到的最终文本与当前临时结果（partial），附麦克风电平条。
  - 右栏 **现场动态**：开始、耳语、恢复讲述、自动跳稿、识别到重讲、手动操作、语音指令、完成等时间线。
  - **演示注入条**（演示模式）：讲一句 / 跳稿 / 改口 / 「跳过」「重来」「停」。
- **设置面板**：阈值与同句提醒次数、允许耳语、自动播放耳语、双音色（小雅 / 小语）与试听、语速（稍慢/标准/稍快）、提词大脑状态（自动 / API / 原句直提、刷新状态）、演示模式、本地链路（ASR / VAD / TTS / LLM）就绪状态。
- **编辑稿件**：桌面顶栏铅笔按钮，手机端在「提词稿」抽屉右上角；内置示例保存时会自动「另存为新稿」，不会改坏示例。
- **结算卡**：讲述时长、讲稿完成度、耳语提示次数与接回次数、平均响应、最快接回、识别字数、总卡顿、跳稿/重来次数；可「返回稿本库」或「再讲一次」。

### 语音指令

| 指令 | 可识别说法（完整短句） | 效果 |
| --- | --- | --- |
| 跳过 | 跳过、下一段、下一句、跳到下一段、跳过去、skip、next | 跳过当前句，落到下一句句首 |
| 重来 | 重来、重讲、重新开始、从头开始、从头来、再来一遍、restart | 回到当前句开头重新讲 |
| 停 | 停、停下、暂停、停止、停一下、先停一下、别说了、stop | 立即暂停监听与提词（之后点「继续提词」恢复） |

说明：单字「停」必须精确匹配；带前缀时只接受「嗯/啊/那/好/请/先/我们/那就/好的」等语气词；超过 10 个字的句子不会被当作指令，避免把正常讲稿误判为命令。

---

## 6. 目录结构

```text
ear/
├─ backend/
│  ├─ app.py            FastAPI 入口：REST API、WebSocket 会话、静态资源托管、应用生命周期
│  ├─ session.py        CoachSession：音频管线、卡顿检测、耳语生成/取消、恢复识别、状态与统计
│  ├─ aligner.py        ScriptAligner：尾部半全局 DP 模糊对齐、跳稿/重来/回退防抖
│  ├─ asr.py            SileroVAD + sherpa-onnx 流式识别（Zipformer，备用 Paraformer）
│  ├─ llm.py            提词大脑：Ollama / OpenAI 兼容 API / 原句直提 + grounded 校验 + 硬超时
│  ├─ tts.py            TTSService：本地神经语音（Piper / MeloTTS）、单线程优先级队列、缓存、耳语化处理
│  ├─ script_model.py   文本清洗、按标点拆句、字符区间与进度计算、内置示例稿
│  ├─ storage.py        稿本持久化 data/scripts.json（原子写入）
│  └─ config.py         .env / 环境变量配置、音色档位
├─ frontend/
│  ├─ src/main.jsx、App.jsx           入口与 hash 路由（#/ 首页，#/studio 稿本库/提词台）
│  ├─ src/components/
│  │  ├─ Landing.jsx                  产品首页
│  │  ├─ Studio.jsx                   稿本库 + 导入（txt/md/docx）+ 示例选择
│  │  ├─ Console.jsx                  提词台：舞台、提词稿、耳返卡、仪表、演示注入、抽屉
│  │  ├─ SettingsSheet.jsx            设置侧滑面板
│  │  ├─ ScriptEditorModal.jsx        编辑/另存稿件
│  │  ├─ SummaryModal.jsx             结算卡
│  │  └─ Brand.jsx                    品牌标识
│  ├─ src/lib/
│  │  ├─ api.js                       REST 封装与 WS 地址
│  │  ├─ audio.js                     麦克风采集：AudioWorklet（回退 ScriptProcessor）→ 16 kHz PCM
│  │  ├─ player.js                    WAV 播放 + speechSynthesis 兜底
│  │  └─ format.js                    时间/时长/估算/逐字进度工具
│  ├─ src/styles/base.css、landing.css、studio.css
│  ├─ dist/                           构建产物（由后端直接托管）
│  └─ package.json、vite.config.js、index.html
├─ desktop/                           原生 Qt 桌面客户端（PyQt5，不嵌入 WebView）
│  ├─ main.py                         桌面入口：启动画面、后端引导、--check / --headless-check / --smoke-shot
│  ├─ window.py                       主窗口：舞台、提词稿、耳返/实时听到/现场动态/延迟卡片与全部协议交互
│  ├─ dialogs.py                      稿本编辑、设置（4 个原生分页）、快捷键速查、结算弹窗
│  ├─ audio.py                        sounddevice 麦克风采集/重采样、声纹预录、耳语 WAV 后台播放
│  ├─ session_client.py               REST API 封装、WebSocket 会话线程、异步任务
│  ├─ theme.py                        暖纸色原生 QSS 主题
│  └─ runtime.py                      目录布局解析、已有后端复用、端口选择与后端启动
├─ models/                            本地 ASR / VAD / 神经语音模型（见第 3 节）
├─ data/                              运行时生成：scripts.json、audio/*.wav、cache/
├─ tests/                             pytest：对齐器、会话状态机、HTTP/WS 协议、原生桌面客户端
├─ _scratch/                          验收截图（shots/）、探针脚本、Playwright 走查脚本；可整体删除
├─ start.ps1 / start.bat              一键启动 Web 版
├─ start-gui.ps1 / start-gui.bat      一键启动原生桌面客户端
├─ build_gui.ps1                      打包原生桌面客户端为文件夹版 exe
├─ requirements.txt / requirements-gui.txt / .env.example
└─ README.md
```

---

## 7. 配置项

复制 `.env.example` 为 `.env` 后修改即可（所有项均有默认值）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EAR_HOST` / `EAR_PORT` | `127.0.0.1` / `8000` | 监听地址与端口（`start.ps1` 支持 `-Port` 覆盖） |
| `EAR_STALL_THRESHOLD` | `2.0` | 默认卡顿阈值（秒），界面可在 1.0–2.5 调整 |
| `EAR_VOICE` | `xiaoya` | 默认音色：`xiaoya`（小雅，快）/ `xiaoyu`（小语，更细腻略慢） |
| `EAR_TTS_THREADS` | `8` | 神经语音合成 CPU 线程上限（小雅实际用 4，小语用 8） |
| `EAR_TTS_MODEL_DIR` / `EAR_TTS_PIPER_DIR` | `models/vits-melo-tts-zh_en` / `models/vits-piper-zh_CN-xiao_ya-medium` | 两种语音模型目录覆盖 |
| `EAR_LLM_MODE` | `auto` | `auto`（Ollama 优先）/ `script`（原句直提）/ `ollama` / `api` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 地址 |
| `OLLAMA_MODEL` | `qwen2.5:3b` | 指定模型；未安装时自动选择已安装的最小 qwen 模型 |
| `EAR_LLM_TIMEOUT_MS` | `800` | 单次提词硬超时，超时回退原句 |
| `EAR_LLM_PREWARM` | `1` | 启动时后台预热模型 |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | 空 | 配置后启用 OpenAI 兼容 API（如 SiliconFlow、通义、vLLM 等），可在设置里选择「API 模型」 |
| `EAR_MODELS_DIR` / `EAR_DATA_DIR` / `EAR_FRONTEND_DIST` | 项目下对应目录 | 目录覆盖 |

---

## 8. 接口速览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务与模型状态（ASR/VAD/TTS/LLM）、默认参数、支持指令 |
| GET | `/api/samples` | 四篇内置示例稿（答辩 / 致辞 / 面试 / 汇报） |
| GET / POST | `/api/scripts` | 列出我的稿本 / 新建稿本 `{title, scene, text}` |
| GET / PUT / DELETE | `/api/scripts/{id}` | 读取 / 更新 / 删除（内置示例只读，`GET` 可直接用 `sample-defense` 等 id） |
| POST | `/api/tts/prewarm` | 后台合成整篇稿件音频 `{script_id, voice?, speed?}` |
| GET | `/api/tts/cue/{script_id}/{cue_index}` | 合成并返回某句 WAV（`voice`、`speed` 可选） |
| GET | `/api/tts/preview?voice=&speed=` | 试听当前音色 |
| GET | `/api/audio/{key}.wav` | 读取已缓存的耳语音频 |
| POST | `/api/llm/refresh` | 重新探测 Ollama / API 状态 |
| WS | `/ws/session?script_id=…` | 实时会话：二进制帧为 16 kHz 单声道 Int16 PCM（建议 640 样本/帧）；JSON 消息见下 |

WebSocket 客户端 → 服务端：`ping`、`start`（可带 `config`：`threshold / llm_mode / voice / speed / whisper_enabled / repeat_limit / hint_mode / hint_chars`）、`pause`、`resume`、`stop`、`config`、`hold{on}`、`sim{text,final,settle}`、`settle`、`skip`、`restart`、`prev`、`next`、`seek{cue,offset}`、`control{action}`、`speaker_remember`、`playback{whisper_id, client_ms}`。

`hint_mode` 支持五种提示模式：`resume_stop`（默认，讲者重新开口即停止当前耳语）、`fixed`（固定提示字数，每段从卡住位置按原稿顺序取 `hint_chars` 个字/英文词，即使讲者重新开口也会把这一段读完）、`next_words`（只提示接下来 N 个词，不跨句）、`word_by_word`（卡顿逐词提示，每次 2 个单位，重复提醒自动后移）、`adaptive`（按最近语速自适应提示长度，`hint_chars` 为基准值）。`hint_chars` 范围 4–30，默认 16；除 `resume_stop` 外的四种模式都直接从原稿截取并合成，不等待大模型。

服务端 → 客户端：`session_state`、`tick`（含 `perf` 延迟指标）、`asr`、`align`、`whisper`（含 `event`、`stats`、`decision_ms`、`compute_ms`、`llm_ms`、`hint_mode`、`hint_units`、`is_repeat`、`audio_url` 等）、`whisper_cancel`、`resume`、`jump`、`command`、`error`、`pong`。

---

## 9. 测试与验收

```powershell
cd D:\Xuzj\ky\Project\ear
C:\Users\29450\AppData\Local\Programs\Python\Python310\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider
```

当前结果：**113 passed**（含原生桌面端 `tests/test_desktop_native.py` 10 项与 `tests/test_desktop.py` 13 项），覆盖：

- `tests/test_aligner.py`：逐句精确对齐、同音错字、改口、整段跳过、句内回退重来、噪声忽略、手动定位/跳过/重来/到稿末、全文覆盖。
- `tests/test_session.py`：语音指令解析、配置边界、卡顿触发时机与阈值、触发后恢复讲述、未到阈值不早触发、hold 抑制与自动解除、暂停/恢复重置计时、结束会话不再提词、同一轮停顿重复提醒与指标口径、自动跳稿清空旧耳语并给出新提示、手动跳过/重来清空耳语、慢模型不拖住耳语。
- `tests/test_api.py`：示例与静态页、健康检查、稿本 CRUD 与校验、内置示例只读、WebSocket 握手/开始/卡顿耳语/跳稿补丁/手动 hold/结束、未知消息报错。

真实环境（Edge 无头 + 本机 Ollama + 本地神经语音）走查截图在 `_scratch/shots/`：桌面 1440×900（首页、稿本库、提词台各状态、设置、结算）与移动端 390×844（首页、提词台、提词稿/耳返抽屉、耳返耳语），全程无控制台报错。Playwright 脚本为 `_scratch/browser/shot.js`（仅验收用，可删）。

真实麦克风手动验证步骤：`http://127.0.0.1:8000/#/studio?sample=sample-defense` → 关闭演示模式 → 「开始提词」→ 允许麦克风 → 正常朗读开场句，停 2 秒听耳语，再继续讲，观察「已接回」与耳语停止。

---

## 10. 已知限制与排查

- **手机浏览器麦克风需要安全上下文**：`http://<局域网IP>:8000` 在手机 Chrome/Safari 上通常不允许调用麦克风（`localhost` 与 HTTPS 才允许）。想在手机上用真实麦克风，需要给后端套一层 HTTPS（如 Caddy/Nginx 反代 + 可信证书），或使用手机 Chrome 的 `chrome://flags/#unsafely-treat-insecure-origin-as-secure` 临时放行；仅演示界面和演示模式时局域网 HTTP 即可。后端默认监听 `127.0.0.1`，供手机访问时需改为 `--host 0.0.0.0`。
- **两种音色的取舍**：默认「小雅」（Piper 神经语音）合成约 0.3–0.6 秒，是保证「停顿到出声 < 1.5 秒」的推荐音色；「小语」（MeloTTS）语气更细腻、更像真人，但单句合成约 1–1.9 秒，卡顿响应会相应慢一些（实测判定→出声约 1.4–1.5 秒）。两者都在本机 CPU 离线运行，不联网。
- **启动加载时间**：服务启动要加载 ASR、小雅与小语两套语音模型并预热，约 15–20 秒；日志显示 `Application startup complete` 且 `/api/health` 为 `ok: true` 即就绪。
- **合成占用与回退**：神经语音推理会短时占用 CPU（小雅约半秒内，小语约 1–2 秒）；若模型缺失、合成超时或失败，会退回浏览器 `speechSynthesis`（其音色取决于系统，通常仍是旧的机械音），设置面板「本地链路状态 → 耳语 TTS」会显示当前引擎或错误原因。
- **耳机与回声**：请使用带麦克风的耳机（有线或蓝牙）近场收音；外放且麦克风和音箱距离很近时，TTS 外放可能被麦克风再次拾取并当作讲述进度，建议戴耳机或演示时使用演示模式。
- **语音指令误判**：仅在识别结果是完整短句且匹配词表时生效；正常讲稿中包含「跳过」等长句不会触发。嘈杂环境下可优先用界面按钮。
- **大模型可能被判定偏离原稿**：局部片段（例如句尾剩下的半句）被 Qwen 改写或漏字时会自动显示为「原句兜底」，这是有意设计，优先保证不加戏、不编造；在原句直提模式下不会调用模型。
- **无 Ollama / 无网络**：`auto` 模式会自动回退到原句直提，仍可完整使用对齐、卡顿检测与耳语；设置面板「提词大脑」会显示可用状态，可点「刷新状态」重新探测。若把模型名改成未安装的模型，会自动挑选已安装的最小 qwen 模型。
- **跨平台**：语音合成使用 sherpa-onnx 的纯 Python 推理，不再依赖 PowerShell 或 Windows 语音包；本机在 Windows 上验收，macOS / Linux 尚未实测，若遇到问题可先移除语音模型目录测试整体链路（会自动退回浏览器语音）。
- **ASR 准确率**：默认使用 14M 流式 Zipformer（启动快、CPU 占用低），对口音、生僻词可能有同音错字；对齐器通过编辑距离容忍少量错字。若需更高识别率，可自行替换为更强的 sherpa-onnx 流式模型并调整 `backend/asr.py` 的候选目录。
- **端口/进程排查**：`Get-NetTCPConnection -LocalPort 8000 -State Listen` 可查看占用进程；结束旧进程后重新运行 `start.ps1`。运行日志在终端直接输出；用 `Start-Process` 后台启动时可重定向到文件查看。
- **数据位置**：稿件保存于 `data/scripts.json`，耳语音频缓存在 `data/audio/`；删除缓存文件即可强制重新合成。除可选的 OpenAI 兼容 API 外，所有识别、对齐、模型与语音都在本机完成，不上传任何稿件或音频。

---

## 11. 默认稿本与快速体验

无需自己准备稿子：打开提词台即可看到四篇内置示例——`毕业答辩 · 开场陈述`（10 句 / 53 秒）、`婚礼致辞 · 致最好的朋友`（8 句 / 42 秒）、`面试 · 一分钟自我介绍`（9 句 / 51 秒）、`项目汇报 · 结项陈述`（10 句 / 59 秒）。点击任意一篇 → 右上角设置里可打开演示模式 → 开始提词 → 按第 2 节的 60 秒流程体验完整闭环。
## 识别准确率与实时性增强（当前版本已默认全部启用）

- **端点两遍识别**：流式 Zipformer 14M 持续出 partial；一句话端点/静音收句时，后台用离线 `sherpa-onnx-paraformer-zh-small` 只重解当前句，并用稿本对齐打分择优融合——离线结果明显更贴合稿本时才替换，丢英文术语或更差的离线结果直接丢弃，避免反向劣化。
- **稿本热词偏置后处理**：`backend/hotwords.py` 从稿本提取英文术语（保留大小写）与 jieba 关键词（共约 130+ 项），对 ASR 结果做同音/近音滑窗纠错（平翘舌、前后鼻音归一）与英文近似还原，例如 `media pipe → MediaPipe`；不修改原稿，不使用会拖慢/崩溃的 recognizer 热词参数。
- **拼音相似度对齐**：`backend/aligner.py` 的编辑距离 DP 增加「同拼音算 0.7 个匹配」，容错同音错字；并新增 `score_text()` 供两遍识别和语义候选打分复用。
- **partial 稳定性确认**：流式 ASR 单调增长立即更新高亮（0 额外延迟）；只有出现回退/改写时，同一规范化结果连续稳定 2 帧才应用，减少字幕与光标抖动；端点结果始终以最终复核为准。
- **本地语义向量兜底**：`backend/semantic.py` 懒加载 `models/bge-small-zh-v1.5`（transformers + torch CPU，后台线程加载，不阻塞服务启动），稿本 cue 向量缓存；当字面+拼音对齐完全没进展时，异步用最近 48 字语义召回候选（阈值 0.62，跳过「第 X 页｜…」幻灯片标题 cue），命中则重新定位。
- **声纹门控**：`backend/speaker.py` 使用 3D-Speaker ERes2Net-base（sherpa-onnx 512 维声纹向量，CPU）。开始演讲后的前约 2 秒讲者语音会在后台静默注册声纹；之后每 0.7 秒用余弦相似度校验（默认阈值 0.36）。其他人的声音不会送入流式 ASR，也不会推进对齐进度；如果非讲者声音在判定前短暂进入识别，会回滚到上一个已确认的讲者进度，讲者回来后自动恢复并补送这一小段音频。可通过 `EAR_SPEAKER_ENABLED / EAR_SPEAKER_THRESHOLD / EAR_SPEAKER_ENROLL_SECONDS / EAR_SPEAKER_PROBE_SECONDS` 调整。
- **五种提示模式（设置 → 耳语触发 → 提示模式）**：`随讲停止` 保持原方案，讲者重新开口立刻收起当前耳语；`固定字数` 每次提示从卡住的位置起按原稿顺序固定取 N 个字（中文按字、英文按词，4–30 可调），直接由原稿截取合成、不经过大模型，并且即使讲者重新开口，也会先把这一小段完整读完再停；`接下来 N 词` 只提示接下来 N 个单位、不跨句；`卡顿逐词` 每次停顿只提示 2 个单位、重复提醒自动往后推进；`语速自适应` 按最近语速 EMA 在基准 ±40% 内调整提示长度。直接截取类模式下的自动重对齐不会打断正在播放的提示；手动暂停、跳过、重来或结束仍会立刻停止。
- **LLM 与保底 TTS 并行**：`backend/tts.py` 为 Piper 克隆第二份引擎（约 60MB）与独立 `tts-spec-worker` 声道。卡顿时 ① 立即在保底声道合成原句；② 同时给 Ollama 260ms 预算尝试改写；③ 改写返回且不同则在主声道合成，超时则直接播已就绪原句。服务启动时主/备声道各预热一条，避免首句冷启动；实测并行会话生成 0.32s（LLM 50ms + 改写 TTS 255ms），预热后的 qwen2.5:3b 约 0.12s 返回。
- **推理与事件循环解耦**：VAD + 流式 ASR 通过 `asyncio.to_thread` 在后台线程执行，音频 WebSocket 事件循环不再被 ONNX 推理卡住；语义匹配同样在工作线程运行。
- **前端声学优化**：麦克风 16k PCM 分块 40ms → **20ms**（首包/分块延迟减半）；关闭 `noiseSuppression` / `autoGainControl` 避免耳机近场麦吞字与增益抖动，保留 `echoCancellation`。重新构建 `frontend/dist` 即生效。
- **自适应收句静音**：根据当前句语速在 0.40–0.58s 间调整端点后静音等待（快语速更快收句，慢语速多留缓冲），不改变 1.5–2.5s 的提词卡顿阈值。
- **延迟观测**：会话统计新增 `avg_asr_ms` / `last_asr_ms`、`hotword_fixes`、`semantic_jumps`，耳语消息新增 `tts_ms`、`parallel_tts`；`/api/health` 的 `features` / `semantic` 字段可查看各增强项是否启用。

> 受本机环境限制未启用：GPU / CUDA / OpenVINO 加速（当前全部 CPU 线程推理）；Ollama 未拉取 `qwen2.5:1.5b`（继续使用已预热的 `qwen2.5:3b`）。相关开关均可用 `.env` 中对应环境变量单独关闭对比效果。

# 更新日志（CHANGELOG）

本文件记录耳语提词 EarWhisper 每个版本的具体改动、验证情况与发布时间（UTC+8）。

---

## 新增 —— 2026-12-22（UTC+8，稿本外问题调用大模型补充回答）

**背景**：答辩稿没有覆盖评委追问时，问答助听原先只能提示“稿本未提及，如实说明，别编造”。新增可选的 LLM 兜底回答：优先查稿本，稿本无依据且本地/兼容大模型可用时，调用大模型给出明确标注的“模型补充”回答。

### 改动
- `backend/qa_assist.py`：
  - 新增 `_LLM_FALLBACK_SYSTEM` 与 `apply_llm_fallback`：要求回答与问题同语言、明确标注“模型补充（非稿本依据）”、禁止编造个人经历/实验数据/文献；输出关键词、回答关键点、详细回答、耳返短句，耳返短句自动加“模型补充：”前缀。
  - `QAAssistant` 新增 `llm_fallback` / `fallback_timeout_s` 参数：只有稿本无依据且开关开启时才调用大模型；有依据仍走原有稿本压缩，不改变稿本优先链路；超时、格式错误或模型不可用时保留“稿本未提及”兜底卡；同一问题仍缓存避免重复调用。
  - `build_hint_card` 新增 `answer_source`（script / none）与 `grounded` 字段；模型补充成功后标记 `answer_source=llm_fallback`、`grounded=false`、`confidence=low`。
- `backend/config.py`：新增 `qa_assist_llm_fallback`（`EAR_QA_ASSIST_LLM_FALLBACK`，默认开启，设为 0 关闭）与 `qa_assist_fallback_timeout_s`（`EAR_QA_ASSIST_FALLBACK_TIMEOUT`，默认 8 秒）；`/api/health` 的 features 增加 `qa_assist_llm_fallback`。
- `frontend/src/components/DefenseMode.jsx`：模型补充卡片显示「LLM 补充」徽标，稿本依据空态提示改为“以下内容由大模型补充，请结合项目实际核对”，并重新构建 `frontend/dist`。
- `使用手册.md`：补充模型补充行为、标注与开关说明。
- `tests/test_qa_assist.py`：新增模型补充 JSON 校验、稿本外问题异步更新与缓存、关闭开关不调用模型等回归测试。

---

## 修复 —— 2026-12-22（UTC+8，补齐 GitHub Actions 后端测试依赖）

**背景**：推送 `feat/local-optimizations` 后 GitHub Actions 的前端构建通过，但后端测试在 Linux 环境失败 6 项：答辩问答关键词/稿本检索测试缺少中文分词词典结果，语音唤醒同音字测试缺少拼音声调判断。

### 改动
- `requirements.txt` 补齐运行与测试实际依赖：`jieba==0.42.1`、`pypinyin==0.56.0`。此前本机虚拟环境已安装所以本地全量测试通过，但干净 CI 环境未安装，导致 `_segment_tags` 走正则兜底、唤醒词第四声判断失败。
- 本地复跑 `tests/test_qa_assist.py`、`tests/test_v120.py` 均通过；同步提交推送后复验 GitHub Actions。

---

## 新增 —— 2026-12-22（UTC+8，项目答辩问答库导入）

**背景**：按 EarWhisper v1.6.5 项目汇报口径梳理老师可能提出的问题与完整回答，并导入稿本库，让答辩问答助听直接给出正确关键点、详细回答和耳返短句。

### 改动
- 新增 `backend/project_qa.py`：整理 27 条答辩问答（覆盖业务场景、五层架构、系统模块组成、算法细节、性能测试、工程实现、不足与未来、安全隐私、答辩问答助听），每条含问题、完整口述回答、耳返提醒参考；提供稿本正文与 Markdown 手册生成函数。
- 新增 `答辩问答手册.md`：完整 27 问 27 答，可用于答辩前背诵，也可对照耳返提醒参考。
- `backend/script_model.py`：`SAMPLE_SCRIPTS` 新增内置稿本 `sample-project-qa`「答辩 · 项目问答库」，在稿本库示例中直接可选。
- 本机 `data/scripts.json` 现有自定义稿本《答辩问答》已同步导入该问答库正文（159 个 cue、27 个段落）；不覆盖其他稿本。
- `backend/qa_assist.py`：
  - 多段落问答稿本（如项目问答库）命中后，详细回答直接取完整答案段落，关键点提炼为最多 4 条，耳返播报具体回答要点。
  - 中文问题夹带 Whisper、Zipformer、TTS 等英文术语时仍按中文提示处理，避免输出中英混杂模板。
  - 修复含小数/版本号的词（如 qwen2.5、0.75 秒）被按英文句点拆碎的问题。
  - 多段落问答稿只保留最匹配的一段答案，并为主题词出现在段首的段落加权，避免“开口即打断”等问题被模块段或性能段顺带提及的句子带偏。
- `tests/test_qa_assist.py`：新增 `test_project_qa_library_imported_and_gives_correct_hints`，逐条验证 27 个问题命中对应答案段落，并校对系统模块组成、五层架构、260ms 预算、三层媒体键与问答助听提醒；定向测试 14 passed。

---

## 修正 —— 2026-12-22（UTC+8，问答助听：模块类问题只回答模块组成）

**背景**：实测发现“系统包含哪些模块”会在未写模块的稿本里误用“我做了这套只用耳朵听的提词系统 / 它会实时判断你讲到了哪里”等流程描述作答。

### 改动
- `backend/qa_assist.py`：新增模块类问题意图识别 `_is_module_question`（覆盖“包含哪些模块 / 哪三个模块 / 组成部分 / components”等说法，不误伤“模块A消融实验”）。
- `find_script_evidence`：命中模块意图时，只接受含“模块 / 组成 / 包含 / 组件 / module”等模块语义的稿本 cue；未检索到时返回空依据。
- `build_hint_card`：模块类问题无依据时，不再输出流程句，而是提示“稿本未提及系统模块组成，不要用流程描述代替模块名称”；有模块句时直接回答模块，例如自定义稿本《答辩问答》会输出“回答要点：系统包含声纹门控、热词偏置和耳返语音提醒三个模块。”
- `tests/test_qa_assist.py`：`test_hint_card_gives_concrete_answer_and_detail` 覆盖两种稿本（有模块句 / 无模块句），定向测试 13 passed。

---

## 优化 —— 2026-12-22（UTC+8，答辩问答助听：具体关键点 / 详细回答）

**背景**：用户实测反馈耳返短句只播报题型和“先下定义；讲原理；举例子”等通用骨架，提醒过于笼统。

### 改动
- `backend/qa_assist.py`：
  - 新增 `_cue_answer_parts`：从命中的稿本原句（及顺承句）直接提取**回答关键点**与**详细回答**，不再用通用回答骨架冒充答案；持续追问句自动合并（如“停顿超过两秒，才会在耳机里轻轻提醒下一句”）。
  - 耳返短句改为直接播报具体要点，如“回答要点：我们做了消融实验；对比了基线和完整模型；准确率提升了12%；参数量为18M。”；稿本未提及时仍提示“稿本未提及，如实说明，别编造”。
  - 过滤与首条得分差距过大的弱相关依据（阈值 92%），避免把“课题介绍”混进“创新点”回答；英文短句同样直接播报 Key points。
  - 提示卡新增 `detailed_answer` 字段；LLM 压缩提示词同步要求输出具体要点、详细回答和直接播报要点，并校验 `detailed_answer`。
- `frontend/src/components/DefenseMode.jsx` / `styles/transcript.css`：提示卡把“回答骨架”改为“回答关键点”，新增「详细回答」区块与样式，耳返短句直接显示要点；已重新构建 `frontend/dist`。
- `tests/test_qa_assist.py`：更新断言并新增 `test_hint_card_gives_concrete_answer_and_detail`，覆盖截图场景与实验数据问答；`test_qa_assist.py + test_model_loading.py` 13 passed。

---

## 修复与真实模型联调 —— 2026-12-22（UTC+8）

**背景**：下载中文核心模型后进行真实启动自检，暴露出两处模型加载兼容问题，修复后完成真实端到端验证。

### 修复
- `backend/asr.py`：主引擎 `SpeechEngine._load` 改为调用 `_find_transducer_files`，兼容 sherpa-onnx 发布包的 `encoder-epoch-99-avg-1.onnx` 等文件名并优先 `.int8.onnx`，解决 `zipformer-zh-14M` 误报“模型文件不完整”导致 `asr_ready=False`。
- `backend/tts.py`：sherpa-onnx 原生 FST/词典读取在 Windows 上不支持非 ASCII 路径；新增 `TTSService._native_root`，当模型目录包含中文时自动在 `%LOCALAPPDATA%\EarWhisper\links` 建立纯 ASCII 目录联接（junction）供原生库加载，解决小雅 TTS 打开 `date.fst` 失败。
- `setup_models.ps1`：修正三个 `tokens.txt` 的 `MinKB` 校验阈值（zipformer 中文 50→40KB，小雅 10→0.3KB，Lessac 英文 10→0.3KB），避免完整文件被误判为下载不完整。
- `backend/qa_assist.py`：英文提示卡的耳返短句自动优先使用英文音色（`en_lessac`），避免中文 TTS 词典丢弃英文单词；新增对应单元测试。
- `.gitignore`：忽略运行时生成的 `data/defense/` 数据库文件。
- 新增 `tests/test_model_loading.py`（3 条）：epoch 文件名查找、int8 优先、Windows 非 ASCII 路径目录联接。

### 真实验证
- 模型文件：`setup_models.ps1 -Preset zh -Check` 中文 15 个完整；另下载英文/双语模型（含双语 Zipformer/Paraformer + Lessac 英文音色，跳过可选 Whisper-tiny.en），`-Preset en -SkipWhisperEn -Check` 共 26 个全部完整。
- `/api/health` 真实启动：`asr_ready=True`（zipformer-zh-14M）、`final_ready=True`（paraformer-zh-small）、`vad_ready=True`、声纹可用、`tts.available=True`（小雅）。
- 中文真实链路：小雅 TTS 合成 2 条评委问题 → 流式 ASR → `QAAssistant` 收句 → 生成提示卡（创新与贡献 / 实验与数据，含关键词、稿本依据、耳返音频）。
- 英文真实链路：双语 Zipformer/Paraformer 加载成功，Lessac TTS 合成英文评委问题 → 双语流式 ASR 完整识别 `WHAT IS THE MAIN INNOVATION OF YOUR SYSTEM` → 提示卡（Novelty & contribution）并用 `en_lessac` 合成耳返短句。
- 全量后端测试（排除 `test_desktop*.py`）：`126 passed`。

---

## 新增功能 —— 2026-12-22（UTC+8，答辩问答助听 MVP）

**功能定位**：答辩进入「老师提问」阶段后，实时捕捉评委问题中的关键信息，生成题型 / 关键词 / 回答骨架 / 稿本依据提示卡，并通过耳返低音量短句播报，解决答辩问答时“听清问题但来不及组织回答”的问题。

### 1. 新增 `backend/qa_assist.py`
- 规则版问题分析：`classify_question`（实验与数据 / 方法与方案 / 创新与贡献 / 概念与原理 / 工作量与分工 / 不足与展望 / 压力追问 / 综合追问 8 类题型 + 回答骨架）、`extract_script_terms`（从答辩稿抽取术语词表并用于识别热词）、`extract_keywords`（稿本术语优先，合并模型名 / 指标 / 数字 / 中文名词）、`find_script_evidence`（按关键词命中 + bigram 重叠检索稿本 cue，返回第 N 段与片段）、`build_hint_card`（生成结构化提示卡与 3 步耳返短句）。
- 无依据保护：稿本未检索到依据时明确写入“稿本未提及，如实说明 / 别编造”，不虚构实验数据。
- `QAAssistant`：独立于 `CoachSession` 的流式 ASR 会话，支持 partial 实时转写、停顿 0.75s 或引擎 endpoint 收句、`sim_text` 演示注入、TTS 短句合成并附 `audio_url`（TTS 不可用时只回文字卡）；主讲人声纹相似度过滤（跳过主讲人自己的回答）；非问句跳过。
- 可选大模型压缩：本地 Ollama / OpenAI 兼容模型可用时，后台 4s 超时压缩要点并推送 `qa_hint_update`；只允许改写压缩，返回非法 JSON 时保留规则卡；同一问题命中缓存不重复调用。
- `config.py` 新增 `qa_assist_enabled`（`EAR_QA_ASSIST`）、`qa_assist_llm`（`EAR_QA_ASSIST_LLM`）、`qa_assist_llm_timeout_s`、`qa_assist_presenter_threshold`、`qa_assist_settle_s`。

### 2. 后端集成
- `app.py`：`/api/health` 的 `features` 增加 `qa_assist` / `qa_assist_llm` / `qa_assist_question_types`；`ws_session` 在答辩 `qa` 阶段把同一路麦克风 PCM 帧送入 `QAAssistant`（其他阶段自动关闭并清空）；主讲人声纹建立 / 渐进更新时同步给问答助听。
- 问答事件 `qa_hint` / `qa_hint_update` 以 `qa_assist` 来源写入 `session_events`，新增 `GET /api/defense/sessions/{session_id}/qa` 返回合并后的最新提示卡列表。

### 3. 前端界面
- `Console.jsx`：答辩状态增加 `qaCards` / `qaPartial`；处理 `qa_partial` / `qa_hint` / `qa_hint_update`，自动用现有耳语播放器（尊重耳返输出设备与音量，音量约为耳语 0.7 倍）播放提示短句，并支持重播。
- `DefenseMode.jsx`：提问 / 点评阶段新增「答辩问答助听」面板：实时提问转写、题型徽标（规则版 / LLM 压缩）、关键词标签、回答骨架列表、稿本依据（第 N 段）、耳返短句与重播按钮；答辩结束后保留「本场问答记录」。独立模式与 Console attached 模式均可用。
- `styles/transcript.css`：新增问答助听卡片样式；`frontend/dist` 已重新构建。

### 4. 文档与测试
- `使用手册.md`：答辩模式新增「答辩问答助听」说明、常见问题排查与验收清单第 8 项。
- 新增 `tests/test_qa_assist.py`（8 条）：问句检测与 8 类题型、术语 / 关键词 / 稿本依据、提示卡字段与缺依据保护、英文问题、LLM 返回校验、流式收句与 TTS、非问句与主讲人跳过、LLM 后台更新与缓存、WebSocket 端到端问答阶段事件下发与 SQLite 持久化 / `/qa` 接口。
- 全量后端测试（排除需 PyQt5 的 `tests/test_desktop*.py`）：`122 passed`；`frontend` 构建成功。

---

## 本地优化 —— 2026-12-22（UTC+8，基于 v1.6.3）

**版本定位**：不改动核心交互协议的前提下，落地可靠性、可测性、英文识别与提词响应速度的一组改进。

### 1. 快捷键与文档 / 桌面端统一
- Web `Console.jsx`：`B` 改为与原生 GUI 一致的**三模式循环**（演讲 → 背诵 → 答辩；答辩中或背诵进行中按 `B` 回到演讲，背诵未开始时按 `B` 进入答辩）；`D` 仍作为快速进入 / 退出答辩。
- Web 答辩模式不再吞掉其他快捷键：汇报阶段可用 `S / R / H / P / ← → / [ ] / F / M / ?`，`空格` 开始录制 / 结束汇报，`Ctrl+Enter` 结束整场答辩。
- 重新执行 `npm run build` 更新 `frontend/dist`；`使用手册.md` 第 6 / 7 / 8 节同步更新。

### 2. 测试去模型依赖 + CI
- 新增 `backend/resources/en_common_words.txt`（由 MIT 许可的 wordninja 高频词表派生，约 4 万词，含单字母与 tele / prompting 等词根，故意不含 `asr` / `teleprompting` 以便缩写拆分与生词拆分仍生效）。
- `phonetics.py`：模型词典缺失或过小时自动并入内置词表并用发音启发式补音素，`lexicon_size() > 1000`，英文音素评分与热词保护在无模型时可工作。
- `tts.py`：`_english_lexicon()` 并入内置词表；全大写技术缩写（ASR / FPS / GPU）即使小写拼写在词表里也逐字母朗读。
- `hotwords.py`：`_english_lexicon()` 并入内置词表，`lines` 等正常英文词不再被误纠成稿本术语。
- `offline_core.py`：`_asr_model_files()` 优先返回 `model.int8.onnx` 路径（仅当 int8 不存在且 fp32 存在时回退），与 README 下载清单一致。
- 新增 `.github/workflows/ci.yml`：Python 3.10 跑后端 pytest（排除原生 GUI 测试）；Node 22 跑 `npm ci && npm run build` 并检查 `dist/index.html`。
- `build_gui.ps1`：PyInstaller 增加 `--add-data backend/resources;backend/resources`，打包 exe 也带内置词表。

### 3. 一键模型下载脚本
- 新增 `setup_models.ps1` / `setup_models.bat`：`-Preset zh|en|all`、`-Semantic`、`-Melo`、`-SkipWhisperEn`、`-Check`、`-Mirror`、`-ModelsDir`、`-Proxy`；`curl.exe -C -` 断点续传（服务端不支持时自动整文件重下）、已完整文件跳过、下载后按体积校验并汇总失败清单。
- `README_SETUP.md` 新增 2.0 节与 Whisper-tiny.en 说明；`使用手册.md` 常见问题补充一键下载。

### 4. 英文句子离线二遍复核（可选）
- `config.py`：新增 `asr_final_en_dir`（默认 `models/sherpa-onnx-whisper-tiny.en`）、`asr_final_en_threads`（默认 2）。
- `asr.py`：`EngineInfo` 新增 `final_en_ready / final_en_model / final_en_load_ms`（随 `/api/health` 的 `models.asr` 输出）；`SpeechEngine` 按文件名通配加载 Whisper-tiny.en（`OfflineRecognizer.from_whisper(language="en", task="transcribe", greedy_search)`），模型缺失或加载失败静默跳过。
- `refine()`：中文句继续走 Paraformer，英文句（或双语稿判定为英文的句子）在有 `offline_en` 时走 Whisper；`session._refine_utterance()` 门控改为 `final_ready or final_en_ready`，仍按稿本贴合度择优替换，不达标保持流式结果。

### 5. 闲时预取 LLM 提词并预热 TTS
- `session.py`：讲者平稳推进且 LLM 可用（非 `script` 模式、非直接截取类 hint_mode、非背诵模式）时，经 0.15–0.45s debounce 在后台按当前 `(cue_index, pos, llm_mode)` 请求 `llm.suggest`；成功且位置仍一致时缓存 `Hint` 并后台 `tts.ensure_async(priority=1)` 预热。
- 卡壳触发耳语时若 `(trigger_cue, anchor_pos, llm_mode)` 完全命中，则跳过 LLM 等待直接合成 / 命中 TTS 缓存；whisper 事件新增 `prefetched` 字段，`stats` 新增 `hint_prefetch_count / hint_prefetch_hits`。
- 暂停 / 停止 / 结束 / 切句跳转 / 关键配置变更 / `close()` 均通过 `_clear_hint_prefetch()` 取消任务并清空缓存。

### 6. 答辩纪要长转写分块
- `defense_minutes.py`：长转写（渲染后超过 9000 字符）按段切块分别调用大模型，字段合并去重（`summary` 分块标注、列表去重并设上限），结果标记 `chunks` 与 `algorithm="llm_chunked_correction_with_script_and_terms"`；短转写保持原有单次调用路径不变。
- 缓存复用：大模型版纪要直接复用；纯规则版纪要在后续仍没有大模型时也复用，之后接上大模型再次生成会重新调用。

### 7. 验证
- 新增 `tests/test_optimizations.py`（9 条）：内置词表兜底与 TTS 缩写 / 生词拆分、int8 模型路径优先、英文 Whisper 复核加载与择优门控、闲时预取命中（仅 1 次 LLM 调用且 `prefetched=true`）、LLM 不可用不预取与配置变更清缓存、长答辩分块合并与缓存复用。
- 全量后端测试（排除需 PyQt5 的 `tests/test_desktop*.py`）：`114 passed`；`frontend` 构建成功，`frontend/dist` 已更新。

---

## v1.6.3 —— 2026-12-21（UTC+8）

**版本定位**：修复首次开讲倒计时语音播报错位、串音与起播延迟问题。

### 1. 倒计时每拍序号防串音
- Web `Console.jsx`：`countdownVoiceRef` 增加 `seq`，`speakCountdown` 每拍递增序号；异步取音或播放时如果已切换到下一拍/取消，直接丢弃旧音频；每拍开始先暂停上一拍并取消浏览器兜底语音。
- 原生 `desktop/window.py`：新增 `_countdown_step_seq`，`_speak_countdown` 的异步回调同时校验 `gen` 与 `seq`，晚到的旧数字不会覆盖新数字；到点先 `player.stop()` 再请求下一拍，避免拖尾重叠。

### 2. 当前拍优先，预热不再抢队
- `/api/tts/say` 增加 `priority` 参数（-5..3）；倒计时当前数字与“开始”使用 `-2` 高优先级，Web/原生其余数字延迟约 120–140ms 后使用 `3` 低优先级预热。
- 后端 `_warm_tts` 在服务启动后低优先级预热中文 1–10 与“开始”（英文音色对应 1–10 与 Start），首次倒计时也尽量命中缓存。

### 3. Web 播报听感
- 倒计时播报按所选输出设备调用 `setSinkId`（不支持的浏览器自动回退默认输出）；若耳语音量设为 0，倒计时仍按 0.85 音量播报，避免“没声音”；本地 TTS 不可用时回退 `speechSynthesis`。

### 4. 验证
- 新增原生倒计时序号回归用例（旧数字晚到必须丢弃、启动动作触发、结束时不再预热）；`/api/tts/say` 优先级断言；全量 pytest 与前端构建见交付说明。

---

## v1.6.2 —— 2026-12-21（UTC+8）

**版本定位**：答辩工作台角色确认改为声纹自动确认，主讲人声纹改为汇报过程渐进建模。

### 1. 汇报阶段主讲人声纹渐进建模
- `backend/app.py`：汇报阶段持续采集能量门控语音；对齐开始后维护滚动窗口，首次凑满约 1.2 秒建立主讲人声纹，之后每累计约 2 秒做一次增量平滑融合（新样本权重 0.10–0.35，归一化后并入旧向量），越讲越接近主讲人真实声纹。
- 阶段推进到答辩前会合并剩余音频并兜底已有会话声纹；start / end / 重连会保存与恢复累计样本数、更新次数，断线后继续累积而非重新开始。

### 2. 答辩角色自动确认（无需手动点击）
- 离线转写在按声纹匹配主讲人后，自动标记主讲人簇为「学生 / 主讲人」、其他簇为「教师 / 评委 A、B…」，`role_source=voiceprint` 且 `verified=true`；低于阈值时不强行判定，避免把评委误认为学生。
- `offline_manager` 将自动确认结果写入 `offline_speakers.verified=1` 与聚类元数据；`review.py` / `offline_review.py` / `offline_edit.py` / `defense_minutes.py` 中关于角色来源、教师提问与复盘的说明同步改为“声纹自动确认”，未匹配到声纹的角色保持匿名。
- Web 答辩工作台：SpeakerPanel 移除「确认为学生 / 确认为教师 / 设为未确认」按钮，角色标签显示「学生 · 声纹自动确认」或「教师 · 声纹自动确认」；TranscriptSegment 移除每段角色下拉框，改为只读角色说明；TranscriptWorkbench / ReviewPanel / DefenseMode 同步文案。后端 PATCH 接口保留兼容。
- 原生 GUI 答辩弹窗统一为“汇报中逐步建模，自动确认为学生，评委为教师”等提示，移除“已锁定”旧文案。

### 3. 验证
- 新增 `test_presenter_voiceprint_progressive_modeling`（渐进采集 + 首次建模型 + 二次融合归一化）；`test_assign_presenter_roles_voiceprint` 补充 `verified=True` 断言；全量 pytest 与前端构建见交付说明。

---

## v1.6.1 —— 2026-12-21（UTC+8）

**版本定位**：修复实测中语音唤醒与答辩自动流转的问题，并避免桌面端接入旧版后端进程。

### 1. 小爱同学唤醒修复与增强
- 修复「从第五段开始吧 / 从 XXX 开始呀」等带口语尾缀的定位指令无法解析的问题（定位正则统一作用于去尾缀后的文本）。
- 支持只喊「小爱同学」后短暂等待下一句纯指令（如「从第五段开始」），无需重复唤醒词。
- 扩展误识别别名：小艾/小爱同雪、童鞋、小哎同学等；任意「小 + 第四声 ai 字 + 同学/同雪/童鞋」仍可模糊唤醒。
- 语音唤醒/指令执行后增加 **1 秒卡顿保护期**：保护期内不计卡顿、不触发耳语；保护期结束后从终点重新累计。

### 2. 答辩自动进入答辩环节修复
- 收束语检测兼容 `final / partial / heard / text` 字段，并新增「我的报告到此结束」「以上是我的汇报」「请老师批评指正」「汇报结束」等表达。
- 修复桌面客户端在 8000 端口探测到旧版本 EarWhisper 服务时直接接入的问题：版本不一致会忽略旧进程并另起新版后端，避免升级后仍跑旧逻辑。

### 3. 验证与版本
- 新增唤醒变体、跟随指令、1 秒保护期、答辩 WS 自动进入 QA 等回归用例；全量测试与前端构建见交付说明；版本统一升至 `1.6.1`。

---

## v1.6.0 —— 2026-12-21（UTC+8）

**版本定位**：演示前交互打磨——倒计时语音播报、提示策略精简为两种且固定字数可自定义、答辩自动识别结束语进入答辩、答辩界面精简。

### 1. 首次开讲倒计时语音播报
- 新增本地 TTS 短句接口 `GET /api/tts/say`（复用本地语音缓存）。
- Web 与原生 GUI 倒计时期间按秒语音播报「三、二、一、开始」（英文音色自动切换为英文数字 / Start）；倒计时中取消立即停止播报，TTS 不可用时 Web 自动退回浏览器语音。

### 2. 提示模式精简与固定字数 DIY
- 设置中的提示模式只保留「随讲停止」与「固定字数」；旧配置里的其他模式自动回退为「随讲停止」。
- 固定字数范围放宽至 **1–60**，Web 支持滑块 + 数字直接输入，原生 GUI 支持滑块 + 数字微调框，实时下发后端。
- 删除设置中「背诵模式」下方圈出的长段递进说明文字。

### 3. 答辩自动开启与界面精简
- 收束语列表新增「我的演讲到此结束」「我的演讲完毕」「演讲到此结束」「我讲完了」「我就讲到这里」「我的分享到此结束」「谢谢大家聆听」等常见表达；讲完稿本最后一句（稿本结束）或命中任意结束语会自动进入答辩提问环节。
- 答辩模块界面精简：去掉大段介绍与长流程卡片，改为紧凑顶栏（声纹状态 / 历史记录 / 纪要工作台）、单行状态与阶段切换、紧凑控制区和四步处理链路；历史答辩记录改为按需展开；汇报阶段继续与演讲模式共用同一套提词台。

### 4. 验证与版本
- 全量测试 **125 passed**（补充 `/api/tts/say` 与新增收束语用例）；前端 `npm run build` 成功；原生倒计时语音与设置控件离屏冒烟通过；版本统一升至 `1.6.0`。

---

## v1.5.2 —— 2026-12-21（UTC+8）

**版本定位**：演示前体验优化——背诵暂停后保持实时收音与唤醒、自动建立主人声纹并拒绝他人声音、扩展「小 X 同学」模糊唤醒，以及答辩模式改为先共用演讲提词台、汇报结束再进入答辩提问与纪要。

### 1. 背诵暂停保持收音与语音待机

- 背诵模式下无论手动暂停还是语音「小爱同学，暂停 / 停」，后端与 Web/原生客户端都不再关闭麦克风，只暂停耳语与对齐并进入待机。
- 待机中可直接说「小爱同学，开始背诵 / 开始背 / 继续 / 从第 N 句开始」恢复；恢复后提示语音同步为「好的，开始背诵」。演讲 / 答辩模式手动暂停仍按原逻辑关闭麦克风。

### 2. 背诵模式自动收集并锁定主人声纹

- `SpeakerGate` 新增 `set_require_script_match`：背诵场景关闭「必须先对齐到稿件才允许注册声纹」的限制，开口即自动采集约 2 秒声纹并锁定；锁定后相似度不足的他人声音在送入识别与对齐前即被拒绝，降低周围人干扰。

### 3. 扩展「小爱同学」模糊唤醒

- 唤醒词支持「小 + 任意读作第四声且韵母为 ai/uai 的字 + 同学/同雪」的常见误识别，如小艾、小赖、小菜、小蔡、小太、小代、小帅等均可唤醒并执行相同指令；「小海」「小大」等非匹配读音不会误触。唤醒仍仅在背诵模式生效。

### 4. 答辩模式统一提词台与问答衔接

- Web 与原生 GUI 的答辩模式开始时与演讲 / 背诵共用同一套提词台（同步提词、逐字高亮、耳语与声纹采集），讲完稿本最后一句或说出收束语自动进入答辩提问 / 点评；此时 Web 切入答辩面板，原生弹出已 attach 到同一场录音的答辩纪要窗口继续录音与阶段标记，结束后统一离线转写、声纹区分与生成纪要。
- 修复答辩进入问答被后端暂停提词时 Web 端误关麦克风的问题，整场答辩录音保持连续。
- 原生 GUI 答辩不再在点击开始时直接弹独立录音窗；汇报阶段由主窗口统一控制，空格结束汇报进入答辩。

### 5. 验证与版本

- 前端 `npm run build` 成功；全量测试 **124 passed**（更新背诵待机语义断言，新增模糊唤醒与声纹自动登记单测）；版本号统一更新为 `1.5.2`。

---

## v1.5.1 —— 2026-12-21（UTC+8）

**版本定位**：采纳演示前体验反馈，加固原生 GUI 耳机媒体键优先级，并为演讲 / 背诵的首次开讲增加可配置 0–10 秒倒计时。

### 1. 耳机媒体键抢占优先级加固

- `desktop/media_keys.py` 新增强制启用标志与三层接管策略：`WH_KEYBOARD_LL` 低级键盘钩子同时吞掉 `WM_KEYDOWN/WM_SYSKEYDOWN` 与 `WM_KEYUP/WM_SYSKEYUP` 媒体键事件，阻止事件继续派发给后台音乐软件；并行尝试 `RegisterHotKey` 注册系统热键并通过 `QAbstractNativeEventFilter` 接收 `WM_HOTKEY`；保留主窗口 `WM_APPCOMMAND` 兜底。
- 仅在会话进行中启用独占吞键，空闲、暂停结束或退出时自动释放并交还系统媒体控制。
- 已知边界：Windows 用户态钩子无法保证内核级绝对最高优先级；本机 `RegisterHotKey` 媒体键返回错误 1409（热键被占用）时自动退化为低级钩子吞键；若蓝牙耳机按键通过系统 SMTC / 媒体会话直接派发，可能绕过键盘钩子。

### 2. 首次开讲 0–10 秒倒计时

- Web 端 `Console.jsx` 将开始动作拆分为 `launchSession` 与带倒计时包装的 `startSession`；`uiPrefs.startCountdown` 默认 3 秒、范围 0–10 秒，倒计时覆盖层显示剩余秒数并支持取消按钮、`Esc` 与切换场景取消。
- 原生 GUI `desktop/window.py` 增加倒计时舞台页、逐秒 `QTimer`、`_start_session_now/_start_fresh_session_now` 包装、状态胶囊与主按钮禁用；`desktop/dialogs.py` 设置页新增 0–10 秒滑块与秒数显示。
- 倒计时覆盖每次开始与结束后的「重新开讲」；答辩模式录音入口保持原流程。

### 3. 验证与版本

- Web 前端 `npm run build` 成功；原生 GUI 离屏冒烟覆盖倒计时逐秒推进、自动开讲、`Esc` 取消及媒体键独占状态切换；全量测试 **122 passed**。
- 后端、前端与桌面测试版本号统一更新为 `1.5.1`。

### 4. 更强 ASR 模型选型

- 仅整理候选方案与对比供用户采纳，本版本未替换现有本地流式模型。

---

## v1.5.0 —— 2026-12-21 19:10（UTC+8）

**版本定位**：从协作者分支 `feat/defense-minutes` 移植「答辩纪要与离线复盘」能力，项目扩展为 **演讲 / 答辩 / 背诵** 三种模式；演讲与背诵既有逻辑保持不变，语音唤醒「小爱同学」仅在背诵模式生效。

### 1. 三模式与答辩全链路

- **三种模式**：Web 端顶栏与原生 PyQt5 客户端均支持一键切换「演讲提词 / 答辩模式 / 背诵助记」（快捷键 `B` 循环切换），设置面板同步提供三选项；答辩模式仅使用本次答辩稿本，不影响演讲/背诵会话逻辑。
- **一键全程录音**：答辩模式内勾选录音授权后点击「开始答辩录音」，后端通过 WebSocket `defense_session` 会话创建答辩记录并实时写入 16kHz 单声道 `recording.wav`，同步保存录音清单；支持学生汇报 / 老师提问 / 建议点评三个阶段标记；结束录音后自动保存并记录时长。
- **离线转写与说话人区分**：重写 `backend/offline_worker.py` 为纯本地 sherpa-onnx 链路（离线 Paraformer 中文小模型 + Silero VAD + ERes2Net 基准说话人声纹 + 凝聚聚类），不依赖 FunASR / torch / conda、不联网；结束后自动提交离线任务并轮询进度，产出带时间戳、说话人聚类与角色字段的分段转写。
- **智能答辩纪要与文本纠错**：新增 `backend/defense_minutes.py`，将「原始转写文本 + 本次答辩稿全文 + 术语库」一并交给本地大模型（Ollama 或 OpenAI 兼容接口），修正同音错字、近音词与专业术语，输出结构化 JSON 纪要：摘要、术语校正、汇报内容、老师提问（含回答）、建议点评、待办；大模型不可用或输出异常时自动回退确定性规则整理并标注原因，纪要保存为每场独立 JSON 文件，支持强制重新生成与历史读取。
- **复盘与导出**：提供离线转写、任务进度/取消/重试、转写文本与分段编辑、说话人重命名/角色/合并、术语库管理、证据复盘、复盘项编辑、答辩纪要与 JSON/Markdown/TXT/字幕导出等 REST 接口；Web 端新增答辩工作台，可编辑分段、查看智能纪要、下载原始录音与复查历史答辩。

### 2. Web 前端

- 顶栏改为「演讲 / 答辩 / 背诵」三模式切换并显示快捷键；答辩模式下展示答辩录音页：录音授权、录音计时与麦克风电平、阶段切换、结束后的自动处理进度（离线转写 → 说话人区分 → 证据复盘 → 大模型纪要）、失败重试与历史答辩记录。
- 新增「智能答辩纪要」面板：展示摘要、术语纠错 chips、汇报内容、老师提问、建议点评、待办与模型/规则兜底状态；支持加载、重新生成与在转写工作台内复盘编辑。
- 演示注入条中的「小爱同学」快捷按钮仅在背诵模式展示。

### 3. 原生 PyQt5 桌面客户端

- 新增 `desktop/defense_dialog.py`：纯原生答辩弹窗，支持录音授权、开始/结束一键录音、阶段切换、录音计时、结束自动走离线转写与纪要生成、读取最近一次历史纪要并在只读文本区展示结构化内容；不引入 WebView。
- `desktop/window.py`：三模式切换、答辩模式主按钮与视觉文案、麦克风音频在答辩录音期间转发到录音链路、WebSocket `defense_state` 分发与切换场景保护；`desktop/dialogs.py` 设置与快捷键说明同步；`desktop/session_client.py` 补充答辩/离线 REST 封装。

### 4. 语音唤醒范围收紧

- 「小爱同学」唤醒词与相关语音操作只在背诵模式生效；演讲 / 答辩模式不解析唤醒词，普通无唤醒词语音指令（跳过 / 重来 / 停）保持原行为；从背诵模式切走时清除语音待机状态。新增回归测试覆盖该限制。

### 5. 测试与版本

- 新增 `tests/test_defense_mode.py`（答辩会话生命周期、16k WAV 录音器、离线 sherpa 配置、纪要规则兜底 + 大模型结构化生成与持久化）。
- 全量测试 **118 passed**；Web 前端 `npm run build` 成功；`backend/config.py`、`frontend/package.json`、`frontend/package-lock.json` 与桌面测试版本断言统一更新为 `1.5.0`。

### 6. 演示前修复与上手文档

- **英文流式识别收句修复**：`backend/session.py` 在每轮识别重置时同步清空 VAD 活跃时间戳；防抖静音收句要求本轮 VAD 命中且 ASR 文本停止刷新，双语/英文稿静音窗口提高到至少 0.9 秒，避免流式 partial 刷新较慢时在英文逗号停顿处把一句话拦腰截断。实机英文 TTS 识别单句完整、对齐推进至句末并正确提示下一句。
- **快捷键帮助补全**：Web 快捷键面板补充 `B` 为演讲/答辩/背诵三模式循环、`D` 进入/退出答辩模式，并重新构建 `frontend/dist`。
- **上手文档**：新增根目录 [使用手册.md](使用手册.md)，覆盖克隆、依赖与模型准备、Web/GUI 启动自检、三模式操作、唤醒词指令、快捷键、耳机媒体键、答辩纪要复盘与常见问题；最终版已同步到 `main` 与 `bilingual` 分支（早期 v1.3.0 仍保留在 `v1.3.0` 标签），README / README_SETUP / 使用手册的克隆说明与之一致。


### 7. 答辩自动切换与主讲人声纹区分（演示前增量）

- **收束语与稿本结束自动切阶段**：新增 `backend/defense_flow.py`，稿本对齐到达结尾（`align.finished`）或流式识别命中收束语（如“我的汇报到此结束 / 谢谢各位老师 / 答辩完毕”）时，后端自动从 `presentation` 切换到 `qa`，记录 `phase_auto` 事件并向前端广播提示；汇报阶段同时运行演示模式的 CoachSession，Web 与原生 GUI 都获得当前句 / 下一句、逐字高亮与耳语提词。
- **主讲人声纹自动采集与锁定**：汇报阶段持续采集主讲人语音（语音门控 + 1.8s 样本），提取 512 维归一化 ERes2Net 向量并写入答辩会话 `model_config.presenter_embedding`；结束或重连后保持，供离线转写使用。
- **离线角色标注**：`backend/offline_worker.py` 新增 `assign_presenter_roles()`，聚类后以主讲人向量为锚点按余弦相似度（阈值 0.42）识别主讲人簇与其他簇，分别写入 `role=student/主讲人`、`role=teacher/评委 A…` 与 `role_source=voiceprint`；`offline_manager.py` 落库到分段与说话人表，汇总 `speaker.presenter`。
- **记录 / 复盘 / 纪要贯通**：`review.py` 与 `offline_review.py` 将 `voiceprint` 纳入角色确认来源，转写工作台、证据复盘与结构化纪要均沿用主讲人 / 评委区分。
- **Web 与原生 GUI**：`DefenseMode.jsx` 新增「演讲稿 · 与演讲模式同步提词」卡片（当前句 / 下一句 / 进度 / 声纹锁定状态 / 耳语提示 / 自动进入答辩提示），Q&A 阶段显示主讲人与其他发言人声纹区分说明；`desktop/defense_dialog.py` 与 `desktop/window.py` 同步转发 `session_state/align/whisper/whisper_cancel` 并渲染提词与声纹锁定提示。
- **验证**：全量单测 **122 passed**；新增真实链路 E2E 验证：稿本结束与收束语两种路径均可自动切到 `qa`，离线转写输出 `主讲人/student/voiceprint` 与 `评委 A/teacher/voiceprint`，复盘与纪要生成成功；原生 GUI 离屏冒烟验证提词、耳语、自动进答辩与声纹提示渲染正常。

---

---

## v1.4.2 —— 2026-12-21 17:40（UTC+8）

**版本定位**：原生 PyQt5 桌面客户端界面与排版全面对齐 Web 版「提词台 Console」，保持纯原生控件（不嵌 HTML / WebView2），Web 版功能与界面不变。

### 1. 原生界面重构为与 Web 一致的三栏工作台

- **独立顶栏**：品牌图标 + “EarWhisper / 原生桌面端”，中间展示当前稿本标题、场景/句数/时长/声纹状态与「编辑」入口，右侧保留稿本下拉、新建/删除、本地服务连接胶囊、模型/本地离线标识，以及快捷键、设置、全屏按钮。
- **左栏「提词稿」**：独立卡片，头部显示 “提词稿 / N 句 · 按段落” 与实时百分比徽标；正文按段落分组（“第 X 段”）列出全部提示句，当前句为深色高亮卡片；点击任意句可直接跳稿（发送 `seek`）；底部保留操作提示。当前句与舞台逐字高亮在深浅底色下均使用清晰对比配色。
- **中栏「舞台」**：舞台头部包含场景标识、稿本标题、状态胶囊、遮稿按钮、大号 `01 / N 句` 与整体进度条；正文依次显示上一句、当前句（衬线大字逐字高亮 + 光标）与下一句；底部保留实时提示与操作指引。舞台下方依次为条件展示的演示注入条与统一控制坞：主按钮（开始/暂停/继续）+ 结束、卡顿时长仪表 + 阈值滑块、上一句/停一下/跳过/重来/静音/重播工具按钮（继续保留等价快捷键标注）。
- **右栏信息栈**：深色「耳返 · 耳边提示」卡（状态徽标、来源/句号、大字提示文本、重播/停止播放、底部装饰波形）；三格迷你统计（讲述时长 / 识别字数 / 耳语次数）；「延迟看板」（4 项延迟的最新值与均值 + 均耗 / CPU / 双引擎与音素 / 声纹擦边）；「实时听到」（8 格麦克风电平条 + 识别文本与中间结果）；「现场动态」（圆点时间线）；底部「小爱同学 · 语音助手」卡。
- **主题与控件（`desktop/theme.py`、`desktop/window.py`）**：全量重写暖纸色 QSS，统一 Web 版配色（纸白、墨色、暖橙强调、金色耳返卡、鼠尾草绿/琥珀状态色）、圆角卡片、按钮多种 variant（主按钮/工具/深色耳返按钮）、进度条与输入控件样式；新增原生自绘 `MicMeter`（8 格电平条）与 `WaveBars`（装饰波形）控件；窗口默认尺寸调整为 1560×940（最小 1260×740），三栏宽度比例与 Web 一致。

### 2. 稳定性修复

- 修复 `_event_tone` 缺少 `@staticmethod` 导致现场动态渲染在真实会话中出现异常并触发 PyQt 进程中止的问题；修复 `WaveBars.paintEvent` 使用浮点坐标绘制导致的崩溃。
- 真实会话冒烟通过：启动本地后端 → 加载稿本 → 演示模式 → 阈值 1.0s → 开始会话 → 注入首句，正常接收耳语（`last_whisper=True`）、更新舞台逐字高亮/右栏耳返卡/迷你统计/延迟看板/现场动态并截图验证。

### 3. 验证与版本

- `tests/test_desktop_native.py` 10 项通过，全量测试 **113 passed**；源码启动界面截图与真实演示会话截图均确认三栏布局、文案与交互状态正常。
- 打包 exe 已重新生成并独立启动自检：`version=1.4.2`（367.1 MB，不含模型），演示会话注入首句后正常收到耳语并截图验证；右侧信息栈支持滚动查看全部卡片。
- 后端 `backend/config.py`、`frontend/package.json`、`frontend/package-lock.json` 版本号统一更新为 `1.4.2`；`README_SETUP.md` 对应版本同步更新。

---

## v1.4.1 —— 2026-12-21 15:38（UTC+8）

**版本定位**：原生桌面客户端新增耳机媒体键控制：演示或真实提词（演讲 / 背诵模式均可）进行中，直接按耳机上的播放/暂停键即可暂停，再按一次继续；不抢系统媒体键的日常使用。

### 1. 耳机播放/暂停键暂停提词

- **全局媒体键监听（`desktop/media_keys.py`）**：Windows 下通过 `WH_KEYBOARD_LL` 低级键盘钩子监听 `VK_MEDIA_PLAY_PAUSE`（0xB3，播放/暂停）与 `VK_MEDIA_STOP`（0xB2，暂停），窗口不在前台时也能响应；同时保留 Qt `MediaTogglePlayPause / MediaPause / MediaPlay` 按键事件与 `WM_APPCOMMAND`（`APPCOMMAND_MEDIA_PLAY_PAUSE`）作为兜底。
- **按需拦截**：仅在会话进行中（已开始且未结束，含暂停状态）拦截耳机媒体键；未开始或已结束自动放行给系统，不影响平时用耳机听音乐、看视频。0.28–0.30 秒防抖 + 吞掉本次按键，避免同时触发音乐播放器或重复切换。
- **暂停 / 继续行为（`desktop/window.py`）**：会话进行中按耳机播放/暂停键 → `pause_session()`：停止耳语播放与麦克风采集、递增耳语 generation、通知后端 `pause`、状态胶囊显示「已暂停耳语」、主按钮变为「继续（空格）」、现场动态记录「暂停耳语」；再按一次 → `resume_session()` 恢复监听与提示。演示模式、背诵模式（遮稿状态）、真实麦克风模式均可用。
- **操作反馈**：底部 Toast 提示「耳机媒体键：已暂停 / 已继续」；快捷键速查表（`desktop/dialogs.py`）新增「耳机暂停键」条目与说明。
- **Web 版**：原有浏览器 `navigator.mediaSession` 已支持蓝牙耳机播放/暂停键，本次无需改动，与原生客户端行为一致。

### 2. 验证情况

- 新增 3 项测试（`tests/test_desktop_native.py`）：虚拟键 / `WM_APPCOMMAND` 映射、监听器真实安装与卸载全局钩子、窗口在未开始 / 进行中 / 已结束三种状态下的媒体键响应与暂停-恢复切换；全量测试 **113 passed**。
- 实机端到端验证：源码启动原生客户端 + 演示模式 + 背诵模式（遮挡稿本），开启阈值 1.0s 并触发第 1 句背诵提示后，用系统 `keybd_event` 模拟耳机 `VK_MEDIA_PLAY_PAUSE` 按键：第一次按键后 `paused=true`、状态「已暂停耳语」、主按钮「继续（空格）」、现场动态「暂停耳语」；第二次按键后 `paused=false` 恢复进行。
- 打包 exe 已重新生成并独立启动自检：`edition=native-qt, version=1.4.1`（367 MB，不含模型）。
- 说明：不同蓝牙耳机是否把暂停键上报为标准系统媒体键取决于耳机与 Windows 驱动；本机已按系统媒体键路径完成验证。

---

## v1.4.0 —— 2026-12-21 11:16（UTC+8）

**版本定位**：将 v1.3.0 的 WebView 套壳桌面端重写为**完全由 PyQt5 原生控件实现的独立桌面客户端**（不使用 `pywebview`、不嵌入 HTML / WebView2）；Web 版入口与功能保持不变，两个版本继续共用同一套后端与本地模型。

### 1. 原生 Qt 桌面客户端（重写 `desktop/`）

- **原生界面（`desktop/window.py`、`desktop/theme.py`）**：暖纸色原生 QSS 主题；顶部品牌栏与稿本下拉、新建/编辑/删除、连接状态、设置/快捷键/全屏；左侧舞台卡展示状态胶囊、句数进度、计时、阈值、场景切换、背诵遮稿、进度条、逐句提示词卡片（当前句已读前缀淡化/未读加粗高亮）与控制按钮；右侧原生卡片列展示耳返提示、小爱同学、实时听到、现场动态与延迟性能 8 项指标；底部演示注入条与小爱同学模拟按钮。
- **原生音频层（`desktop/audio.py`）**：`sounddevice` 以设备原生采样率采集，重采样为 16kHz 单声道 PCM16，每 40ms（640 样本）发送一块；支持麦克风电平、3 秒声纹预录、输入/输出设备枚举；耳语 WAV 用 `scipy` / `wave` 解码，按音量与左/右/双耳声道混合后在后台线程播放，可被静音、重播、暂停/跳过/结束等操作打断。
- **协议与异步层（`desktop/session_client.py`）**：`ApiClient` 封装全部 HTTP 接口（健康检查、稿本 CRUD、TTS 预合成/试听/缓存、声纹、音频拉取等，按线程复用 `requests.Session`）；`SessionClient` 在后台线程自动重连 `/ws/session?script_id=…`，线程安全发送 JSON 与音频二进制，并把 `session_state / tick / asr / align / whisper / whisper_cancel / resume / jump / speaker / command / assistant / error` 转为 Qt 信号；`AsyncTask` 将阻塞任务放到工作线程，避免界面卡顿。
- **原生弹窗（`desktop/dialogs.py`）**：`ScriptEditorDialog`（新建/编辑稿本，内置样稿自动另存自定义副本）、`SettingsDialog`（4 个原生分页：提词与场景 / 耳语与音色 / 声纹与模型 / 设备与演示，覆盖阈值 1.0–4.0s、五种提示模式、提示字数 4–30、重复次数、音色试听、音量与声道、声纹阈值与重新录入、提词大脑模式、设备选择、演示模式、缓存管理）、`ShortcutsDialog`（16 条快捷键速查）、`SummaryDialog`（结束结算统计与再讲一遍）。
- **启动与后端管理（`desktop/main.py`）**：原生自绘启动画面（波形图标、进度条、错误态退出按钮）；`BackendBoot` 优先复用已运行的 EarWhisper 后端，否则后台线程启动 uvicorn 并选择空闲端口；保留 `--check`、`--headless-check`，新增 `--smoke-shot` 自动冒烟；关闭窗口时仅停止由本客户端启动的后端。设置持久化到 `data/gui_settings.json`。
- **完整功能对齐**：演讲/背诵场景切换、遮稿、五种提示模式、小爱同学唤醒词与模拟按钮、语音提示/重播/静音、声纹状态与重新记住我的声音、延迟看板、稿本编辑、快捷键与按钮快捷键标注、结算统计等均可用。

### 2. 入口、依赖与打包同步

- `requirements-gui.txt` 更新为原生依赖：`PyQt5==5.15.11`、`sounddevice==0.5.3`、`websocket-client==1.9.0`（以及可选 `pyinstaller==6.16.0`），移除 `pywebview`。
- `start-gui.ps1` / `start-gui.bat` 改为启动原生 Qt 客户端并检查新依赖；`-DebugMode` 改为前台输出日志。
- `build_gui.ps1` 改为打包 PyQt5 原生应用：收集 `sounddevice` 与 `websocket`，取消排除 `PyQt5`，补充 `icon.png`，更新《使用说明.txt》说明非 WebView 套壳。
- `.gitignore` 新增忽略 `data/gui_settings.json`。
- 后端与前端版本号更新为 `1.4.0`；README / README_SETUP / CHANGELOG 同步更新。

### 3. 验证情况

- 新增 `tests/test_desktop_native.py` 7 项测试：48k→16k 重采样与 PCM16 分块、静音保持、`ApiClient` 请求与关闭、`SessionClient` 未绑定稿本时拒绝发送、模块不含 WebView 关键词、主题 QSS、离屏构造 `MainWindow` 原生控件。
- 全量测试 **110 passed**（原 103 项 + 新增 7 项）；`tests/test_desktop.py` 13 项继续通过。
- 真实启动冒烟：`python -X utf8 desktop\main.py --port 8029 --smoke-shot …`，原生窗口正常打开并接入后端，演示注入首句前 9 字后进度推进至 `4%`，当前句已读前缀淡化显示、实时听到出现识别文本，触发耳语并显示「原句兜底 / 已送达」；关闭后自动停止由客户端启动的后端。
- 说明：源码与打包 exe 均已完成真实窗口冒烟验证；打包脚本已重写并实际打包成功，产物约 367 MB（不含 `models/`），`--headless-check` 返回 `edition=native-qt, version=1.4.0`。

---

## v1.3.0 —— 2026-12-21 10:18（UTC+8）

**版本定位**：同一套后端、前端、模型与数据，新增独立的桌面 GUI 客户端版；原有 Web 版入口保持兼容，两个版本可同时存在。

### 1. 新增桌面 GUI 客户端（`desktop/`）

- **原生窗口封装**：新增 `desktop/main.py`，使用 `pywebview`（Windows 走系统自带 WebView2 / Edge）创建独立桌面窗口，标题「耳语提词 · 桌面版」，不再依赖浏览器地址栏与标签页；窗口启动时先展示品牌启动画面，后端就绪后直接进入提词台 `#/studio`。
- **自动后端管理**：新增 `desktop/runtime.py`。启动时自动探测本机是否已有 EarWhisper 服务（默认端口、8000、8010），若 Web 版或另一个 GUI 已运行则直接复用、不重复加载约 1GB 模型；端口被其它项目占用时自动顺延到空闲端口；由本客户端启动的 uvicorn 后端在窗口关闭时优雅停止，复用已有服务时不会误停它。
- **高 DPI 与窗口体验**：启动前声明 Per-Monitor DPI 感知，按系统工作区自动计算窗口尺寸并居中（上限 1480×920，最小 980×640），避免高缩放屏幕下窗口超出显示器；新增窗口图标 `desktop/icon.ico`（暖橙底声波标识），聊天/设置等 `localStorage` 偏好保存到 `data/gui_profile/`（`private_mode=False`）。
- **路径与打包适配**：模型、前端产物、数据目录支持环境变量覆盖；开发模式沿用仓库 `data/`，冻结后的独立 exe 若在仓库外运行则数据与日志落到 `%LOCALAPPDATA%\EarWhisper\data`；exe 会按 `EAR_MODELS_DIR` → exe 同级 `models/` → 上级目录的顺序查找本地模型；桌面日志写入 `data/logs/desktop.log`，启动失败时在窗口内展示错误原因、路径与堆栈。
- **桌面接口与自检**：窗口暴露 `window.pywebview.api`（`get_info / open_data_dir / open_logs_dir`）；提供 `python desktop/main.py --check`（打印路径解析）与 `--headless-check`（不打开窗口，启动/接入后端并验证健康接口）用于排障。

### 2. 双版本启动方式

| 版本 | 启动入口 | 访问方式 |
| --- | --- | --- |
| Web 版 | `start.bat` / `start.ps1` | 浏览器打开 `http://127.0.0.1:8000/` |
| GUI 桌面版（源码） | `start-gui.bat` / `start-gui.ps1` / `python -X utf8 desktop\main.py` | 弹出独立桌面窗口并直接进入提词台 |
| GUI 桌面版（打包 exe，可选） | `build_gui.ps1` → `gui_dist\EarWhisper-GUI\EarWhisper-GUI.exe` | 双击 exe；`models/` 放在 exe 同级或由 `EAR_MODELS_DIR` 指定 |

- 新增 `requirements-gui.txt`（在 `requirements.txt` 基础上追加 `pywebview==6.2.1`、可选打包依赖 `pyinstaller==6.16.0`）。
- 新增 `build_gui.ps1`：PyInstaller 文件夹版打包脚本，内嵌前端 `frontend/dist`、图标与后端依赖；为控制体积默认排除 `torch` / `transformers`（约 500MB），打包版的语义兜底会显示未加载，其余语音识别、对齐、声纹、提词、语音助手与背诵模式均可用；源码方式启动 GUI 仍保留完整语义能力。
- `.gitignore` 新增 `build_gui/`、`gui_dist/`、`data/logs/`、`data/gui_profile/`，避免打包产物与运行日志进入 Git。

### 3. 验证情况

- 新增 `tests/test_desktop.py` 共 13 项测试：源码/冻结目录布局、环境变量覆盖、`.env` 加载、复用已有后端、端口占用探测、启动等待与线程异常退出等。
- 全量后端测试通过（103 passed）；前端构建产物沿用 v1.2.0 构建，无需重新构建。
- 实机冒烟验证：`start-gui` 窗口可正常创建并显示「耳语提词 · 桌面版」标题与图标，加载 `#/studio` 后界面正常渲染；已有 Web 后端运行时 GUI 能自动复用，关闭 GUI 后原有后端保持存活；`--headless-check` 可完成独立启动并返回 `version=1.3.0`。
- 已完成 PyInstaller 打包实测：`gui_dist\EarWhisper-GUI\EarWhisper-GUI.exe` 可独立启动并加载内嵌前端、找到仓库 `models/`、返回 `version=1.3.0`，打包目录约 290 MB（不含约 1 GB 的 `models/`）。

---

## v1.2.0 —— 2026-12-21 08:41（UTC+8）

**版本定位**：在 v1.1.1 基础上新增「背诵助记」场景与语音助手「小爱同学」，并把此前尚未入库的稿本交互式分段、蓝牙媒体键一并纳入本版本。

### 1. 新增背诵助记场景（`scene_mode = "recite"`）

- **适用场景**：背诵课文、古诗、政治大题或演讲稿默背。不用手动翻书——稿件自动收起，忘记时耳朵里按「首字引子 → 补充更多 → 完整句」递进提醒。
- **模式切换**：提词台顶部新增「演讲模式 / 背诵模式」切换按钮（快捷键 `B`）；设置面板「使用场景」可选择「演讲 / 汇报提词」或「背诵助记」。切到背诵时默认把卡顿阈值调到 `1.5s`、同一句最多提醒调到 `3 次`（仍可手动改）。
- **递进提示**：`repeat_limit = 3` 时为「首 3 个字/词引子 → 补充到 8 个字/词 → 完整句」；`2` 次为「引子 → 完整句」；`1` 次直接完整句。背诵模式强制原稿直提，不经过 LLM 改写，也不跨句拼接；提示事件附带 `scene_mode / recite_stage / recite_label / recite_attempt / recite_max_attempts`，事件标题区分「背诵提醒」与「背诵再提醒」。
- **遮住稿件**：舞台与左侧稿本支持模糊遮罩（可在设置关闭，或点舞台右上角「显示稿件 / 遮住稿件」临时查看）；背诵模式恢复事件、按钮、状态提示和完成页文案均改为背诵语义。
- **样稿与接口**：新增内置样稿「背诵 · 《岳阳楼记》节选」（`sample-recitation`，只读）；`/api/health` 的 `models.features` 新增 `recite_mode / recite_hint_stages`，`defaults` 新增 `scene_mode`；新增环境变量 `EAR_SCENE_MODE`（`speech` / `recite`）。
- **修复**：全局最大提醒次数由 2 放宽到 3（默认仍为 2），修复背诵三档提示被截成两档的问题。

### 2. 新增语音助手「小爱同学」

- **唤醒词**：`小爱同学`（兼容同音误识别：小艾同学、小爱同雪、小爱）；允许前面带「嗯 / 啊 / 那个 / 你好 / 请」等口头前缀。无唤醒词的老指令（跳过 / 重来 / 停，以及英文 skip / restart / stop）继续兼容。
- **支持指令**：
  - `小爱同学，重新开始` / `从头开始`：回到第 1 句重新讲或背。
  - `小爱同学，从第三段开始` / `从第二句开始` / `从“研究背景”开始` / `跳到“深度学习”`：按段落序号、句子序号或内容关键词定位（支持阿拉伯数字与中文数字，内容匹配先原文再近似匹配，找不到时给出提示且不移动进度）。
  - `小爱同学，提示一下` / `提醒我`：立刻触发一次耳语提示（背诵模式下按当前递进档位）。
  - `小爱同学，下一句`、`上一句`、`重来这句`：手动跳转 / 回退 / 回到当前句开头。
  - `小爱同学，暂停`：进入语音待机——麦克风保持开启但只监听唤醒词，不记进度、不触发耳语；说 `小爱同学，继续`、`从第三段开始` 或 `提示一下` 会自动恢复。手动按钮 / 空格暂停仍会关闭麦克风，需要用按钮或空格恢复。
- **语音确认**：唤醒指令执行后通过 TTS 发出简短回应（如「好的，重新开始」「好的，从第 2 段开始」「好的，已暂停」），前端作为独立 `assistant` 事件播放，不写入 `last_whisper`、不占耳语状态；TTS 不可用时仍下发文本。
- **交互入口**：演示模式（DemoStrip）新增「小爱同学」快捷按钮（提示一下 / 重新开始 / 从第三段开始）；设置面板新增「语音助手『小爱同学』」指令说明；快捷键面板补充 `B` 与唤醒词说明。`/api/health` 新增 `voice_assistant / wake_word / assistant_commands`。

### 3. 一并纳入的上一轮未提交改动

- 稿本创建/更新支持 `cue_segments` 自定义分段校验；Studio 新增交互式稿本分段编辑界面与对应样式。
- 提词台接入 Media Session 蓝牙耳机媒体键（播放/暂停等）；顶部/控制区快捷键标识样式与布局完善。

### 4. 验证记录（2026-12-21）

- 前端 `npm run build` 成功（1983 modules，`frontend/dist` 已更新）。
- 后端全量测试：`pytest tests -q -p no:cacheprovider` → **90 passed**（新增 `tests/test_v120.py` 9 项与 API 健康检查断言；测试项较 v1.1.1 的 80 项增加 10 项）。
- 版本号同步：后端 `settings.version = 1.2.0`，前端 `package.json` / `package-lock.json` 均为 `1.2.0`。

---

## 文档更新 —— 2026-12-18（轻量化仓库下载与模型准备指引）

- 新增根目录 [`README_SETUP.md`](README_SETUP.md)：面向刚 clone / 下载仓库的协作者与使用者，说明仓库为轻量化环境（`models/`、`frontend/node_modules/`、运行数据均不入库），提供模型清单与缺失影响、Python 3.10 依赖与可选增强依赖、复制即用的 PowerShell 批量下载命令（hf-mirror 与 GitHub Releases 直链）、Ollama 模型拉取、`.env` 常用配置、启动与 `/api/health` 逐项自检、常见问题与离线迁移方法。
- `README.md` 顶部新增「新下载者先看 README_SETUP.md」醒目入口；重写第 3 节「准备本地模型」为当前 v1.1.1 实际使用的完整模型表（中文/双语 ASR、二遍复核、VAD、声纹、小雅/小语/Lessac 音色、bge-small-zh、bge-m3），修正旧文档中「其他模型目录不会被加载」等过时表述；示例路径改为通用写法，移除特定机器的 Python 绝对路径。
- 本次仅文档更新，不改变功能与版本号（仍为 v1.1.1）。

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
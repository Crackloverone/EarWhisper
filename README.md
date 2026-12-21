# 耳语提词 EarWhisper

> **只在卡壳时，才轻轻说下一句。**  
> 把稿子交给电脑或手机，戴上任意一副带麦克风的耳机；系统实时听你讲到哪，平时闭麦，你停顿超过 2 秒，才在耳边小声提下一句——不看屏、不占手、不打断眼神交流。

答辩、面试、婚礼致辞、工作汇报都怕同一个瞬间：背到一半大脑空白。耳语提词把「听你讲到哪 → 发现你卡住 → 只补下一句 → 你一开口立刻收声」做成了一个完整闭环：不注册、不训练声音、不需要提词器硬件，打开就能用。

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
- Python 3.10（本机路径 `C:\Users\29450\AppData\Local\Programs\Python\Python310\python.exe`）
- Node.js 18+ / npm（可选，仅重新构建前端时需要）
- 浏览器：Edge / Chrome（推荐桌面版；手机可打开页面与演示模式，真实麦克风见第 8 节）
- [Ollama](https://ollama.com/)（可选，本地提词大脑；未启动时自动回退原句直提）

### 一键启动（Windows）

```powershell
.\start.bat
# 或
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

`start.ps1` 自动探测可用的 Python（`EAR_PYTHON` 环境变量 → 项目内 `.venv` → 已激活虚拟环境 → 系统 PATH），并跳过 Windows 应用商店占位程序。项目路径含中文等非 ASCII 字符时，会自动寻找纯英文路径下的同名兼容模型目录（`earwhisper-models`，见下方提示），找不到会给出明确指引。

> **中文路径提示**：sherpa-onnx 内置 kaldifst 无法在含中文/非 ASCII 字符的路径下打开 TTS 的 `.fst` 文件（已知第三方库限制）。若项目位于中文路径下，请把 `models` 复制到纯英文路径（如 `D:\earwhisper-models`）并设置环境变量 `EAR_MODELS_DIR`，或只复制 TTS 目录后设置 `EAR_TTS_PIPER_DIR` / `EAR_TTS_MODEL_DIR`。启动日志与 `/api/health` 的 `capabilities` 字段会报告检测结果。

### 手动启动

```powershell
cd 本项目目录
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
.venv\Scripts\python.exe -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000>。首次启动要加载 ASR 模型与神经语音模型，约 3–20 秒；`GET /api/health` 返回 `ok: true` 即就绪。

前端开发模式（热更新，代理 `/api` 与 `/ws` 到 8000）：

```powershell
cd frontend
npm run dev
```

### 准备本地模型

后端默认从 `models/` 读取以下文件（本机已就绪）：

| 用途 | 路径 | 说明 |
| --- | --- | --- |
| 流式 ASR（首选） | `models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/`（`encoder.onnx`、`decoder.onnx`、`joiner.onnx`、`tokens.txt`） | sherpa-onnx 官方流式 Zipformer 中文 14M，约 30 MB；CPU 流式解码 |
| 流式 ASR（备用） | `models/sherpa-onnx-streaming-paraformer-bilingual-zh-en/`（`encoder.int8.onnx`、`decoder.int8.onnx`、`tokens.txt`） | 缺少 Zipformer 时自动启用 |
| VAD | `models/silero_vad.onnx` | Silero VAD；缺失时降级为固定静音计时 |
| 提词大脑 | Ollama 模型 `qwen2.5:3b` | 终端执行 `ollama pull qwen2.5:3b` 后启动 Ollama（默认 `http://127.0.0.1:11434`） |
| 耳语·小雅（默认） | `models/vits-piper-zh_CN-xiao_ya-medium/`（`zh_CN-xiao_ya-medium.onnx`、`lexicon.txt`、`tokens.txt`、`date.fst`、`phone.fst`、`number.fst`） | Piper 中文神经女声，约 60 MB；CPU 合成约 0.3–0.6 秒 |
| 耳语·小语（可选） | `models/vits-melo-tts-zh_en/`（`model.onnx`、`lexicon.txt`、`tokens.txt`、`dict/`、`date.fst`、`phone.fst`、`number.fst`、`new_heteronym.fst`） | MeloTTS 中文神经女声，约 220 MB；语气更细腻，CPU 合成约 1–1.9 秒 |

模型下载参考：sherpa-onnx 官方 Releases 的 `asr-models` / `tts-models`（<https://github.com/k2-fsa/sherpa-onnx/releases>）；国内可走镜像 <https://hf-mirror.com> 上的 `csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23`、`csukuangfj2/vits-piper-zh_CN-xiao_ya-medium`、`csukuangfj/vits-melo-tts-zh_en`（本机的语音模型即从 hf-mirror 下载）；Silero VAD 来自 <https://github.com/snakers4/silero-vad>。将模型解压/放到 `models/` 下并保持上表目录名即可；只装其中一个语音模型也能运行，`/api/health` 的 `models.tts.voices` 会列出可用音色。

默认链路只读取上表列出的文件（含声纹门控使用的 `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`）；`models/` 中如 `bge-small-zh-v1.5`（语义兜底时按需加载）、`sherpa-onnx-streaming-paraformer-bilingual-zh-en` 等其他目录不会被加载（备用 Paraformer 仅在缺少 Zipformer 时启用），不影响运行。

---

## 4. 系统链路与架构

```text
耳机/麦克风
   │  Web Audio（16 kHz / 单声道 / 20 ms 一帧 PCM Int16）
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
├─ models/                            本地 ASR / VAD / 神经语音模型（见第 3 节）
├─ data/                              运行时生成：scripts.json、audio/*.wav、cache/
├─ tests/                             pytest：对齐器、会话状态机、HTTP/WS 协议
├─ _scratch/                          验收截图（shots/）、探针脚本、Playwright 走查脚本；可整体删除
├─ start.ps1 / start.bat              一键启动
├─ requirements.txt / .env.example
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
| `EARWHISPER_BARGE_POLICY` | `r53_b_vad_confirm` | 播放窗口内 Barge-in 策略：默认 `r53_b_vad_confirm`（VAD 连续候选 + A/C 最终确认，保留 3 tick）；设 `joint_c3` 回滚 Round 5.2，设 `r51` 回滚 Round 5.1；未知值回退默认。实际生效策略与来源见启动日志及 `/api/health` 的 `barge_policy` 字段；系统环境变量优先于 `.env` |
| `EARWHISPER_CORRECTION_ENABLED` | `1` | Round 6 离线转写纠错开关：`0` 关闭；开启时也只生成候选建议，不自动修改 `raw_text` |
| `EARWHISPER_CORRECTION_MODE` | `retrieval` | 消融/降级模式：`baseline`(A) / `dictionary`(B) / `pinyin`(C) / `dict_pinyin`(D) / `retrieval`(E：词典+拼音/字形+本地 BM25)；非法值回退默认并标记降级；pypinyin 缺失时自动关闭拼音分量并显式降级 |
| `EARWHISPER_CORRECTION_LLM` | `0` | 仅隔离实验用可选 LLM 重排；默认关闭，本轮成功与否不依赖 LLM，LLM 输出不能直接成为确认文本 |

> Round 7 答辩复盘不新增环境变量，也不修改实时链路/Barge-in 默认策略：复盘默认使用本地确定性规则（`deterministic_rules_v1`），不调用 LLM、不上传资料；原始转写、术语来源与历史人工修订均保留，仅增量新增 `review_runs` / `review_items` / `review_actions` 表。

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
| GET / POST / PATCH / DELETE | `/api/terms`、`/api/terms/import`、`/api/terms/{term_id}` | Round 6 项目术语库：仅接收明确 `authorized: true` 的授权来源；来源与术语可追溯；支持手工词条、启停与删除 |
| GET / POST | `/api/correction/status`、`/api/offline/runs/{run_id}/suggestions` | 纠错配置/降级状态；生成或列出某转写版本的候选建议（未校准排序分，默认不自动应用） |
| POST | `/api/offline/suggestions/{suggestion_id}/accept` / `reject` / `undo` | 人工接受（走既有 `offline_segment_edits` 修订记录）、拒绝、撤销接受；幂等且不静默覆盖既有手工修改；高风险候选接受需显式 `{"confirm_fact_change": true}` |
| GET | `/api/review/status` | Round 7 复盘能力状态：确定性规则算法版本、`llm_used=false`、策略与引用验证说明 |
| POST / GET | `/api/offline/runs/{run_id}/review` | 生成（幂等；输入变化或 `force_rerun` 生成新版本）或读取某转写版本的答辩复盘：问题与回答配对、老师明确意见、AI 推导建议（独立类型，非老师原话）、待确认事项、证据音频范围 |
| GET | `/api/offline/runs/{run_id}/reviews`、`/api/review/runs/{review_run_id}` | 列出某转写版本的历史复盘版本 / 按复盘 ID 读取详情 |
| PATCH / POST | `/api/review/runs/{review_run_id}/items/{item_id}`、`.../undo` | 人工确认/拒绝/修改备注/重新配对回答/撤销；记录 `review_actions`，刷新与重启后保持，重复操作幂等 |
| GET | `/api/review/runs/{review_run_id}/export?format=json\|md` | 导出三层复盘结果；导出前再次校验证据引用，非法引用返回 422 |

WebSocket 客户端 → 服务端：`ping`、`start`（可带 `config`：`threshold / llm_mode / voice / speed / whisper_enabled / repeat_limit`）、`pause`、`resume`、`stop`、`config`、`hold{on}`、`sim{text,final,settle}`、`settle`、`skip`、`restart`、`prev`、`next`、`seek{cue,offset}`、`control{action}`。

服务端 → 客户端：`session_state`、`tick`、`asr`、`align`、`whisper`（含 `event` 与 `stats`、`decision_ms`、`compute_ms`、`llm_ms`、`is_repeat`、`audio_url` 等）、`whisper_cancel`、`resume`、`jump`、`command`、`error`、`pong`。

---

## 9. 测试与验收

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider
```

当前结果：**76 passed, 3 xfailed**（约 40 秒），覆盖：

- `tests/test_aligner.py`：逐句精确对齐、同音错字、改口、整段跳过、句内回退重来、噪声忽略、手动定位/跳过/重来/到稿末、全文覆盖。
- `tests/test_aligner_reallink.py`：真实链路协议（已提交前缀 + 当前识别混合文本）下的完整重讲上一句 / 从上一句中间重讲 / 重讲后继续 / 句内重复 / 历史前缀重复 / 相似句 / 连续多次重讲 / 重讲后再卡壳 / partial 回滚守卫 / 跳段位置与标签（2 项 xfail 为跳段标签与远跳防误判的已知项，见下方已知限制）。
- `tests/test_pinyin_hotwords.py`：拼音路径真实验证（PY_MATCH 评分、开/关差异、依赖缺失降级探测）、中文热词构建/纠错/无误改、能力自检模块。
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
- **LLM 与保底 TTS 并行**：`backend/tts.py` 为 Piper 克隆第二份引擎（约 60MB）与独立 `tts-spec-worker` 声道。卡顿时 ① 立即在保底声道合成原句；② 同时给 Ollama 260ms 预算尝试改写；③ 改写返回且不同则在主声道合成，超时则直接播已就绪原句。服务启动时主/备声道各预热一条，避免首句冷启动；实测并行会话生成 0.32s（LLM 50ms + 改写 TTS 255ms），预热后的 qwen2.5:3b 约 0.12s 返回。
- **推理与事件循环解耦**：VAD + 流式 ASR 通过 `asyncio.to_thread` 在后台线程执行，音频 WebSocket 事件循环不再被 ONNX 推理卡住；语义匹配同样在工作线程运行。
- **前端声学优化**：麦克风 16k PCM 分块 40ms → **20ms**（首包/分块延迟减半）；关闭 `noiseSuppression` / `autoGainControl` 避免耳机近场麦吞字与增益抖动，保留 `echoCancellation`。重新构建 `frontend/dist` 即生效。
- **自适应收句静音**：根据当前句语速在 0.40–0.58s 间调整端点后静音等待（快语速更快收句，慢语速多留缓冲），不改变 1.5–2.5s 的提词卡顿阈值。
- **延迟观测**：会话统计新增 `avg_asr_ms` / `last_asr_ms`、`hotword_fixes`、`semantic_jumps`，耳语消息新增 `tts_ms`、`parallel_tts`；`/api/health` 的 `features` / `semantic` 字段可查看各增强项是否启用。

> 受本机环境限制未启用：GPU / CUDA / OpenVINO 加速（当前全部 CPU 线程推理）；Ollama 未拉取 `qwen2.5:1.5b`（继续使用已预热的 `qwen2.5:3b`）。相关开关均可用 `.env` 中对应环境变量单独关闭对比效果。

---

## 12. Round 8 自适应卡壳检测（实验选项，默认仍为固定策略 A）

- 默认保持现有固定卡壳检测（策略 `A`）与 Barge-in 默认 `r53_b_vad_confirm`，不自动切换；`joint_c3` / `r51` 回滚能力保留。
- 可选实验策略：`EARWHISPER_STALL_POLICY=A|B|C|D|E`（`A` 固定基线；`B` 自适应静音阈值；`C` +讲稿进度/句末宽限；`D` +语速/历史；`E` +他人插话/跳段/重讲/ASR 无输出保护与诊断）。仅显式设置环境变量才生效，非法值回退 `A`。
- 状态查询：`GET /api/health` 的 `stall_policy` 字段与 `GET /api/stall/status`；会话 `tick` / `whisper` 消息在 B-E 下附带 `stall_policy`、`stall_decision`、`reasons`、`diagnostics.leak_cost` 等可诊断字段（默认 A 的 tick/whisper 不附加这些字段；session_state 仅新增兼容的 stall_policy 字段）。
- 回滚：删除 `EARWHISPER_STALL_POLICY` 或设为 `A` 即可；本轮未修改实时 ASR、VAD、TTS、讲稿对齐默认策略，也未改变 Round 5–7 数据语义。
- 验证范围说明：Round 8 对照/消融实验使用规则构造的 tick 级场景时间线（非真人录音、非声学实测）；真人演讲测试尚未完成，不对外宣称真人效果；详见 `EARWHISPER_OPTIMIZATION_ROUND8.md` 与 `docs/ROUND8_STATUS.md`。

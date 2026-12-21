# 耳语提词 EarWhisper · 新下载者模型与配置指南

> 刚 `git clone` 或下载本仓库？**先看这一篇。**
> 本仓库是轻量化代码仓库：`models/` 被 `.gitignore` 忽略，模型权重不会随 Git 下发；`frontend/node_modules/` 与 `data/` 里的运行数据也不会入库。代码、`frontend/dist` 构建产物、`.env.example` 与 `start.ps1` 已在仓库内。
>
> 按本文准备完成后即可在 **完全离线** 状态下运行中文 / 英文 / 中英双语提词，以及答辩模式的离线转写、声纹区分与智能纪要（复用下表的 Paraformer / Silero VAD / ERes2Net 模型，大模型纠错需本地 Ollama 可用，不可用时自动回退规则整理）。全部本地模型约 **1.0 GB**（不含 Ollama 模型与 Python 依赖），建议至少预留 3 GB 磁盘空间。

---

## 0. 你需要准备什么

| 类别 | 是否必需 | 内容 | 不装会怎样 |
| --- | --- | --- | --- |
| Python 环境 | 必需 | Python 3.10（64 位） | 服务无法启动 |
| 基础依赖 | 必需 | `pip install -r requirements.txt` | 服务无法启动 |
| 中文流式 ASR | 必需 | `sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23`（约 30 MB） | 无法识别中文语音 |
| 二遍复核 ASR | 推荐 | `sherpa-onnx-paraformer-zh-small-2024-03-09`（约 78 MB） | 中文端点识别准确率下降 |
| VAD | 推荐 | `silero_vad.onnx`（约 0.6 MB） | 降级为固定静音计时 |
| 默认音色·小雅 | 必需（至少一个音色） | `vits-piper-zh_CN-xiao_ya-medium`（约 63 MB） | 无中文耳语，降级为浏览器语音或纯文字 |
| 声纹门控 | 推荐 | `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`（约 38 MB） | 非讲者声音不会被过滤 |
| 中文语义兜底 | 可选增强 | `bge-small-zh-v1.5`（约 92 MB） + `torch` / `transformers` | 改述/漏词时只靠字面与拼音对齐 |
| 英文/双语 ASR（主） | 英文稿建议 | `sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20`（约 189 MB） | 英文稿无法启用主双语引擎 |
| 英文/双语 ASR（备路） | 英文稿可选 | `sherpa-onnx-streaming-paraformer-bilingual-zh-en`（约 226 MB） | 英文低置信度时无双引擎备路 |
| 英文音色 Lessac | 英文稿建议 | `vits-piper-en_US-lessac-medium`（约 67 MB） | 英文句子不会自动切英文音色 |
| 英文二遍复核（可选） | 可选增强 | `sherpa-onnx-whisper-tiny.en`（int8 约 99 MB） | 英文仍走双语流式识别，只是没有离线整句复核 |
| 音色·小语（可选） | 可选 | `vits-melo-tts-zh_en`（约 182 MB） | 设置页少一个更细腻音色 |
| 提词大脑 | 可选 | Ollama + `qwen2.5:3b` | 自动回退「原句直提」，仍可正常提词 |
| 英文语义兜底 | 可选增强 | Ollama + `bge-m3` | 英文改述/漏词时只靠字面与音素匹配 |
| 前端 | 已随仓库提供 | `frontend/dist`（已跟踪，无需 `npm install` 即可运行） | 只有重新构建或二次开发前端时才需要 npm |

> 想先跑通中文版？按 **1 → 2.1 核心中文 → 3（可跳过 Ollama）→ 4 → 5** 执行即可；英文/双语与语义增强按需追加。

---

## 1. 获取代码与安装依赖

### 1.1 获取代码

```powershell
git clone https://github.com/Crackloverone/EarWhisper.git
Set-Location .\EarWhisper
# main 与 bilingual 均已同步到最新最终版（v1.5.0 + 演示前修复 + 使用手册）；
# 也可以显式指定：git clone -b bilingual https://github.com/Crackloverone/EarWhisper.git
```

### 1.2 创建 Python 3.10 虚拟环境并安装基础依赖

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

> 如果系统没有 `py` 启动器，请把 `py -3.10` 换成你的 Python 3.10 可执行文件路径（例如 `C:\Python310\python.exe`）。

### 1.3 可选但推荐的增强依赖

以下依赖没有写进 `requirements.txt`，**不装也能启动**，只影响对应增强功能：

```powershell
# 中文热词提取（jieba）、CPU 占用看板（psutil）、拼音容错对齐（pypinyin）
python -m pip install jieba psutil pypinyin

# 中文语义兜底 bge-small-zh-v1.5 需要 torch + transformers（CPU 版即可，模型在本地推理，不联网）
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers
```

> 本机验收版本：`jieba 0.42.1`、`psutil 7.2.2`、`pypinyin 0.55.0`、`torch 2.11.0`、`transformers 5.20.1`（Python 3.10）。

### 1.4 前端（通常不需要）

- 仓库已跟踪 `frontend/dist/`，直接启动后端即可访问页面。
- 仅当你修改前端源码或 `frontend/dist/index.html` 缺失时才需要：

```powershell
Set-Location .\frontend
npm install
npm run build     # 日常开发也可 npm run dev（已代理 /api 和 /ws 到 8000）
Set-Location ..
```

---

## 2. 下载本地模型（复制即用）

### 2.0 一键下载脚本（推荐）

在 **项目根目录** 执行 `setup_models.ps1`（Windows 也可直接双击或在 cmd 里用 `setup_models.bat` 包装）：

```powershell
# 中文核心模型（约 180 MB）：中文流式 ASR + 二遍复核 + VAD + 声纹 + 小雅音色
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1

# 中文 + 英文/双语模型 + 英文二遍复核 Whisper-tiny.en（约 760 MB）
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1 -Preset en

# 全部：再加中文语义兜底 bge-small-zh-v1.5 与小语音色 MeloTTS
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1 -Preset all -Semantic -Melo

# 只检查已下载文件是否齐全/完整（不联网）
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1 -Check
```

- 默认走 `https://hf-mirror.com`，可用 `-Mirror https://huggingface.co` 切换；GitHub Releases 上的 VAD / 声纹 / 英文词典在国内可先设 `$env:HTTPS_PROXY = 'http://127.0.0.1:7890'` 再运行（脚本也会用 `-Proxy` 参数）。
- 使用 `curl.exe -C -` 断点续传：下载中断后重新运行同一命令即可续传；已完整的文件自动跳过。
- 不想下 Whisper-tiny.en 时加 `-SkipWhisperEn`（不影响流式英文识别）。
- 模型目录默认 `<项目根>/models`，可用 `-ModelsDir D:\models` 或环境变量 `EAR_MODELS_DIR` 指定。

下面 2.1–2.4 是最小化手动下载命令（脚本内部使用的就是同一批 URL），按需复制执行。

在 **项目根目录** 打开 PowerShell 7（Win10/11 自带 `curl.exe`），整段复制执行。脚本只下载运行必需的文件（不下载官方仓库里用不到的 fp32 大文件、测试音频等），并按后端约定的目录与文件名放好。

### 2.1 通用下载函数 + 核心中文模型（推荐先执行）

```powershell
$M = Join-Path (Get-Location).Path 'models'
$HF = 'https://hf-mirror.com'

function Get-ModelFile {
  param([string]$Url, [string]$RelativePath)
  $dest = Join-Path $M $RelativePath
  $dir = Split-Path -Parent $dest
  if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
  Write-Host "下载 $RelativePath"
  & curl.exe -L --fail --retry 3 --create-dirs -o $dest $Url
  if ($LASTEXITCODE -ne 0) { throw "下载失败：$Url" }
}

# ---------- 1) 中文流式 ASR 主引擎（Zipformer zh 14M，约 30 MB） ----------
$zh = "$HF/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/resolve/main"
Get-ModelFile "$zh/encoder-epoch-99-avg-1.onnx" 'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/encoder-epoch-99-avg-1.onnx'
Get-ModelFile "$zh/decoder-epoch-99-avg-1.onnx" 'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/decoder-epoch-99-avg-1.onnx'
Get-ModelFile "$zh/joiner-epoch-99-avg-1.onnx"  'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/joiner-epoch-99-avg-1.onnx'
Get-ModelFile "$zh/tokens.txt"                  'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/tokens.txt'

# ---------- 2) 中文端点二遍复核（Paraformer zh small int8，约 78 MB） ----------
$zhp = "$HF/csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main"
Get-ModelFile "$zhp/model.int8.onnx" 'sherpa-onnx-paraformer-zh-small-2024-03-09/model.int8.onnx'
Get-ModelFile "$zhp/tokens.txt"      'sherpa-onnx-paraformer-zh-small-2024-03-09/tokens.txt'

# ---------- 3) VAD 与声纹门控 ----------
Get-ModelFile 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx' 'silero_vad.onnx'
Get-ModelFile 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx' '3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx'

# ---------- 4) 默认中文音色 · 小雅（Piper，约 63 MB） ----------
$xy = "$HF/csukuangfj2/vits-piper-zh_CN-xiao_ya-medium/resolve/main"
foreach ($f in @('zh_CN-xiao_ya-medium.onnx', 'zh_CN-xiao_ya-medium.onnx.json', 'lexicon.txt', 'tokens.txt', 'date.fst', 'phone.fst', 'number.fst')) {
  Get-ModelFile "$xy/$f" "vits-piper-zh_CN-xiao_ya-medium/$f"
}
```

> 说明：Zipformer 官方文件名带 `epoch-99-avg-1` 后缀，后端会自动识别，无需手动重命名。如果你更想省下载量，可把三个 `.onnx` 换成同目录下对应的 `.int8.onnx`（后端同样支持，且优先使用 int8）。

### 2.2 英文 / 中英双语模型（英文稿或双语稿需要）

```powershell
# 接着上面的 PowerShell 会话执行（$M / $HF / Get-ModelFile 已定义；新开窗口请先重跑 2.1 开头函数）
# ---------- 1) 双语流式 ASR 主引擎（Zipformer bilingual zh-en int8，约 189 MB） ----------
$bi = "$HF/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/main"
Get-ModelFile "$bi/encoder-epoch-99-avg-1.int8.onnx" 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/encoder-epoch-99-avg-1.int8.onnx'
Get-ModelFile "$bi/decoder-epoch-99-avg-1.int8.onnx" 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/decoder-epoch-99-avg-1.int8.onnx'
Get-ModelFile "$bi/joiner-epoch-99-avg-1.int8.onnx"  'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/joiner-epoch-99-avg-1.int8.onnx'
Get-ModelFile "$bi/tokens.txt"                       'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt'

# ---------- 2) 双语流式 ASR 备路（Paraformer bilingual int8，约 226 MB，低置信度时按需解码） ----------
$bip = "$HF/csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en/resolve/main"
Get-ModelFile "$bip/encoder.int8.onnx" 'sherpa-onnx-streaming-paraformer-bilingual-zh-en/encoder.int8.onnx'
Get-ModelFile "$bip/decoder.int8.onnx" 'sherpa-onnx-streaming-paraformer-bilingual-zh-en/decoder.int8.onnx'
Get-ModelFile "$bip/tokens.txt"        'sherpa-onnx-streaming-paraformer-bilingual-zh-en/tokens.txt'

# ---------- 3) 英文音色 Lessac（Piper en_US，约 67 MB） ----------
$en = "$HF/csukuangfj/vits-piper-en_US-lessac-medium/resolve/main"
Get-ModelFile "$en/en_US-lessac-medium.onnx"      'vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx'
Get-ModelFile "$en/en_US-lessac-medium.onnx.json" 'vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx.json'
Get-ModelFile "$en/tokens.txt"                    'vits-piper-en_US-lessac-medium/tokens.txt'
# sherpa-onnx 2.x 英文 Piper 使用共享词典，必须保存为 lexicon.txt
Get-ModelFile 'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt' 'vits-piper-en_US-lessac-medium/lexicon.txt'
```

> 英文 Piper 仓库中的 `espeak-ng-data/` 在当前 sherpa-onnx 2.x 下用不到，可不下。缺少英文模型时中文版仍可正常运行；`/api/health` 的 `models.asr.bilingual_ready` 会显示 `false`。
>
> **可选·英文二遍复核**：`setup_models.ps1 -Preset en` 会顺便下载 `sherpa-onnx-whisper-tiny.en`（int8 约 99 MB）；手动下载只需三个文件到 `models/sherpa-onnx-whisper-tiny.en/`：`tiny.en-encoder.int8.onnx`、`tiny.en-decoder.int8.onnx`、`tiny.en-tokens.txt`（均来自 `$HF/csukuangfj/sherpa-onnx-whisper-tiny.en/resolve/main/`）。有它时，英文句子在端点后用离线 Whisper 重解一遍并按稿本贴合度择优；没有则 `models.asr.final_en_ready=false`，继续用双语流式结果。

### 2.3 语义兜底模型（可选增强）

```powershell
# 中文语义兜底 bge-small-zh-v1.5（约 92 MB，需配合 1.3 中的 torch + transformers）
$bge = "$HF/BAAI/bge-small-zh-v1.5/resolve/main"
foreach ($f in @('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt')) {
  Get-ModelFile "$bge/$f" "bge-small-zh-v1.5/$f"
}
```

英文/多语言语义兜底 `bge-m3` 通过本机 Ollama 提供，见第 3 节。

### 2.4 可选中文音色 · 小语（MeloTTS，约 182 MB）

```powershell
$melo = "$HF/csukuangfj/vits-melo-tts-zh_en/resolve/main"
foreach ($f in @('model.onnx', 'lexicon.txt', 'tokens.txt', 'date.fst', 'phone.fst', 'number.fst', 'new_heteronym.fst')) {
  Get-ModelFile "$melo/$f" "vits-melo-tts-zh_en/$f"
}
foreach ($f in @(
  'hmm_model.utf8', 'idf.utf8', 'jieba.dict.utf8', 'stop_words.utf8', 'user.dict.utf8',
  'pos_dict/char_state_tab.utf8', 'pos_dict/prob_emit.utf8', 'pos_dict/prob_start.utf8', 'pos_dict/prob_trans.utf8'
)) {
  Get-ModelFile "$melo/dict/$f" "vits-melo-tts-zh_en/dict/$f"
}
```

> `vits-melo-tts-zh_en` 仓库里还有 `model.int8.onnx`；本项目音色配置固定读取 `model.onnx`，请按上面命令下载 `model.onnx`。

### 2.5 备用下载方式（官方 GitHub Releases）

如果 `hf-mirror.com` 访问不稳定，也可以从 sherpa-onnx 官方 Releases 下载压缩包：<https://github.com/k2-fsa/sherpa-onnx/releases>

- `asr-models` 分类下载对应的 `sherpa-onnx-*.tar.bz2`，解压到 `models/`，保持解压出的文件夹名与本文一致；
- `tts-models` 分类下可下载 `vits-piper-zh_CN-xiao_ya-medium.tar.bz2`、`vits-melo-tts-zh_en.tar.bz2`、`vits-piper-en_US-lessac-medium.tar.bz2` 与 `lexicon-en-us.txt`；
- 声纹模型：Releases 的 `speaker-recongition-models` 分类（注意官方分类名拼写就是 `recongition`）；
- 官方压缩包可能包含非 int8 的 fp32 权重与测试音频，体积会比上面脚本更大，但目录名兼容，下载后核对第 6 节自检字段即可。

---

## 3. 安装 Ollama 本地模型（可选，推荐）

Ollama 负责两件事：默认提词大脑 `qwen2.5:3b` 与英文/双语语义兜底 `bge-m3`。**不安装也能运行**：`EAR_LLM_MODE=auto` 会自动回退原句直提，英文语义兜底安全跳过。

1. 安装并启动 Ollama：<https://ollama.com/>（默认监听 `http://127.0.0.1:11434`）。
2. 拉取模型（首次拉取需联网，之后完全离线）：

```powershell
ollama pull qwen2.5:3b   # 默认提词大脑（约 2 GB）
ollama pull bge-m3       # 英文/双语语义兜底向量模型
```

可选：

```powershell
ollama pull qwen2.5:7b   # 效果更好但更吃内存；在 .env 里把 OLLAMA_MODEL 改掉即可
ollama pull nomic-embed-text
```

检查：

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

> 第一次使用 `bge-m3` 冷启动可能超过 15 秒，会导致首次英文语义请求超时；服务启动后后台会预热，等待 `/api/health` 中 `models.semantic.multilingual_available: true` 即可。

---

## 4. 配置 `.env`（所有项都有默认值）

```powershell
Copy-Item .\.env.example .\.env
```

`.env` 已被 `.gitignore` 忽略，仅本机生效。不创建 `.env` 也能按默认值运行；常用配置：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EAR_HOST` / `EAR_PORT` | `127.0.0.1` / `8000` | 服务访问地址与端口；端口被占用时改 `EAR_PORT` 或启动脚本 `-Port 8010` |
| `EAR_MODELS_DIR` | `<项目根>/models` | 模型放在其他盘时改这里；下面所有具体模型路径都默认基于它 |
| `EAR_DATA_DIR` | `<项目根>/data` | 稿本、缓存、声纹档案目录（运行数据不入库） |
| `EAR_VOICE` | `xiaoya` | 默认中文音色：`xiaoya` / `xiaoyu`；英文句在双语稿中自动切换 `en_lessac` |
| `EAR_LLM_MODE` | `auto` | `auto`（Ollama 失败回退原句）/ `script`（只用原句直提）/ `ollama` / `api` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://127.0.0.1:11434` / `qwen2.5:3b` | 本地提词大脑地址与模型名 |
| `EAR_LLM_TIMEOUT_MS` | `800` | 单次提词超时，超时立刻回退原句 |
| `EAR_STALL_THRESHOLD` | `2.0` | 卡顿触发阈值（秒），界面可调范围 1.0–2.5 |
| `EAR_HINT_MODE` / `EAR_HINT_CHARS` | `resume_stop` / `16` | 提示模式：`resume_stop` / `fixed` / `next_words` / `word_by_word` / `adaptive` |
| `EAR_SCENE_MODE` | `speech` | 默认使用场景：`speech`（演讲提词）/ `recite`（背诵助记，卡顿按「引子→补充→完整句」递进提醒） |
| `EAR_ASR_BILINGUAL_ENABLED` | `1` | 英文/双语稿自动切双语流式 ASR；没有下载英文模型时可设 `0` 关闭并跳过加载报错 |
| `EAR_SEMANTIC` | `1` | 本地语义兜底总开关；不装语义模型时可设 `0` |
| `EAR_SPEAKER_ENABLED` | `1` | 声纹门控；没有下载声纹模型时可设 `0` |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | 空 | 可选 OpenAI 兼容 API 提词大脑；不填则不用 |

**启动脚本与 Python 路径**：`start.ps1` 会优先使用环境变量 `EAR_PYTHON`，然后是本机旧路径，再尝试 `python` / `python3` / `py`。如果你的 Python 不在默认位置：

```powershell
$env:EAR_PYTHON = 'D:\Python310\python.exe'   # 当前窗口生效；也可写进系统环境变量
```

---

## 5. 启动与自检

### 5.1 启动

```powershell
# 推荐：PowerShell 7
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1

# 或双击 / 在 cmd 中
.\start.bat

# 指定端口、不自动打开浏览器
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 -Port 8010 -NoBrowser
```

也可以手动启动：

```powershell
python -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

启动后打开 <http://127.0.0.1:8000>。首次启动加载模型约 5–15 秒（双语模型懒加载/后台预热）。

### 5.1.1 原生桌面 GUI 客户端（与 Web 版二选一或同时使用）

项目 v1.4.0 起提供完全由 PyQt5 原生控件实现的桌面客户端（不嵌入 WebView / HTML 页面），与 Web 版共用同一套后端、`models/` 与 `data/`：

```powershell
# 首次使用先安装原生桌面端依赖（PyQt5 / sounddevice / websocket-client，可选打包依赖 PyInstaller）
python -m pip install -r requirements-gui.txt

# 启动原生桌面客户端（不打开浏览器，也不使用 WebView）
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start-gui.ps1

# 或双击 / 在 cmd 中
.\start-gui.bat

# 指定端口、前台查看启动日志
pwsh -NoProfile -ExecutionPolicy Bypass -File .\start-gui.ps1 -Port 8010 -DebugMode
```

- 客户端直接通过 `sounddevice` 采集麦克风为 16kHz 单声道 PCM，并通过后台线程播放本地耳语 WAV；界面、弹窗、启动画面全部是原生 Qt 控件。
- 会话进行中（包括演示模式与背诵模式）按耳机上的播放/暂停键即可暂停，再按一次继续；空闲或会话结束后媒体键自动交还系统。
- 如果 Web 版已在 8000 端口运行，客户端会自动复用该后端，不重复加载模型；关闭客户端窗口不会停止被复用的 Web 服务。
- 桌面日志与数据位于 `data\logs\desktop.log`、`data\`；打包 exe 在仓库外独立运行时使用 `%LOCALAPPDATA%\EarWhisper\data`。
- 可选打包独立 exe（体积不含 `models/`）：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_gui.ps1
# 产物：gui_dist\EarWhisper-GUI\EarWhisper-GUI.exe
```

打包版默认不内嵌 `torch` / `transformers`（约 500MB），中文语义兜底会显示未加载；其余核心功能可用。将 `models\` 放到 exe 同级目录，或设置 `EAR_MODELS_DIR` 指向模型目录即可。需要完整语义能力时直接使用源码方式 `start-gui.bat`。

### 5.2 自检模型是否齐全

```powershell
$h = Invoke-RestMethod http://127.0.0.1:8000/api/health
$h.ok
$h.models.asr          | Format-List asr_ready, final_ready, final_en_ready, bilingual_ready, bilingual_alt_ready, vad_ready, error
$h.models.tts.voices   | Format-Table id, name, style
$h.models.llm          | Format-List available, error
$h.models.semantic     | Format-List available, error, multilingual_available, multilingual_error
$h.models.speaker      | Format-List available, enabled, error
```

对照预期：

| 字段 | 下载完成后应为 | 说明 |
| --- | --- | --- |
| `ok` | `true` | 服务就绪 |
| `models.asr.asr_ready` / `final_ready` / `vad_ready` | `true` | 中文主 ASR / 二遍复核 / VAD 已加载 |
| `models.asr.final_en_ready` | 下载 2.2 + Whisper-tiny.en 后 `true` | 英文离线二遍复核已加载（可选，缺失为 `false` 不影响使用） |
| `models.asr.bilingual_ready` | 下载 2.2 后 `true` | 双语主引擎已加载（懒加载，必要时连接一次英文稿会话触发） |
| `models.asr.bilingual_alt_ready` | 下载 2.2 后 `true` | 双语备路 Paraformer |
| `models.tts.voices` | 至少含 `xiaoya`；下载英文/小语后含 `en_lessac` / `xiaoyu` | 有可用音色才能本地耳语 |
| `models.semantic.available` | 装了 2.3 + torch/transformers 后 `true` | 中文语义兜底 |
| `models.semantic.multilingual_available` | Ollama 拉取 `bge-m3` 后 `true` | 英文/双语语义兜底 |
| `models.speaker.available` | 下载声纹模型后 `true` | 声纹门控 |
| `models.llm.available` | 启动 Ollama 并拉取 `qwen2.5:3b` 后 `true` | 没有也可用原句直提 |

### 5.3 回归测试（可选）

```powershell
python -X utf8 -m pytest tests -q -p no:cacheprovider
```

预期 `114 passed`（测试使用临时目录与合成数据，不依赖真实模型文件；`tests/test_desktop*.py` 需要 PyQt5，可按需单独运行）。无桌面环境的 CI 使用 `.github/workflows/ci.yml` 自动执行后端测试与前端构建。

---

## 6. 常见问题与排查

- **启动报没有模型 / `asr_ready: false`**：核对 `models/` 下的目录名和文件名，特别是双语 Zipformer 的 `encoder-epoch-99-avg-1.int8.onnx`、`decoder-epoch-99-avg-1.int8.onnx`、`joiner-epoch-99-avg-1.int8.onnx` 三段文件名完整，且目录下都有 `tokens.txt`。
- **英文 Piper 没声音或读不全**：确认 `models/vits-piper-en_US-lessac-medium/` 下同时有 `en_US-lessac-medium.onnx`、`tokens.txt` 与 `lexicon.txt`（共享词典必须重命名为 `lexicon.txt`，不是 `lexicon-en-us.txt`）。
- **中文 TTS 没有声音**：确认 `vits-piper-zh_CN-xiao_ya-medium/` 下有 `zh_CN-xiao_ya-medium.onnx`、`lexicon.txt`、`tokens.txt` 与 `date.fst`、`phone.fst`、`number.fst`；只装 `xiaoyu` 也可以运行，但 `.env` 的 `EAR_VOICE` 需改为 `xiaoyu`。
- **`start.ps1` 找不到 Python**：设置 `EAR_PYTHON` 指向已安装 `requirements.txt` 依赖的 `python.exe`，或直接手动执行 `python -X utf8 -m uvicorn backend.app:app`。
- **GUI 版提示缺少 PyQt5 / sounddevice / websocket-client**：执行 `python -m pip install -r requirements-gui.txt`；若窗口无法创建，请改用 `start.bat` Web 版或查看 `data\logs\desktop.log` 中的错误信息。
- **GUI 版 / 打包 exe 找不到模型**：把 `models\` 放到 exe 同级目录，或设置 `EAR_MODELS_DIR` 指向模型目录；源码启动时确认仓库根目录下存在 `models\`。
- **端口 8000 被占用**：`.\start.ps1 -Port 8010`，或在 `.env` 设置 `EAR_PORT=8010`。
- **前端页面 404 或空白**：确认 `frontend/dist/index.html` 存在；若被删掉，在 `frontend/` 下执行 `npm install && npm run build`。
- **Ollama 超时 / 英文语义不可用**：确认 Ollama 已启动且 `ollama list` 中有 `qwen2.5:3b` 与 `bge-m3`；首次冷启动可稍等再刷新 `/api/health`。纯离线时需提前 `ollama pull` 好模型。
- **不想要某些可选模块**：在 `.env` 里设置 `EAR_SEMANTIC=0`、`EAR_SPEAKER_ENABLED=0`、`EAR_ASR_BILINGUAL_ENABLED=0`（或 `EAR_LLM_MODE=script`），可跳过对应模型加载，只保留中文核心链路。
- **换机器/离线部署**：把整个 `models/` 目录拷贝到目标机器相同位置（或设置 `EAR_MODELS_DIR` 指向它），再按第 1 节安装 Python 依赖即可；`models/` 与 `.env` 均不会随 Git 分发。

---

*最后更新：2026-12-22 · 对应版本：EarWhisper v1.6.3 + 本地优化（轻量化仓库，模型仍需按本文自行下载；推荐用 `setup_models.ps1` 一键下载）*
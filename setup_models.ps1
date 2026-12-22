#requires -Version 7.0
<#
.SYNOPSIS
    耳语提词 EarWhisper 一键模型下载脚本（断点续传 / 跳过已下载 / 下载后可自检）。

.DESCRIPTION
    默认从 hf-mirror.com 下载，GitHub Releases 上的文件（VAD / 声纹 / 英文 Piper 词典）走 github.com，
    国内网络可先设置代理再执行：
        $env:HTTPS_PROXY = 'http://127.0.0.1:7890'

    用法示例（在项目根目录执行）：
        pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1                  # 中文核心模型（约 180 MB）
        pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1 -Preset en        # 再加英文/双语模型 + 英文离线复核
        pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1 -Preset all -Semantic -Melo
        pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup_models.ps1 -Check            # 只检查模型是否齐全

.PARAMETER Preset
    zh（默认）：中文核心；en：zh + 英文/双语模型（含可选的 Whisper-tiny.en 英文二遍复核）；all：en + 语义 + 小语音色。

.PARAMETER Semantic
    追加下载中文语义兜底 bge-small-zh-v1.5（约 92 MB，还需要 torch + transformers）。

.PARAMETER Melo
    追加下载可选音色小语 vits-melo-tts-zh_en（约 182 MB）。

.PARAMETER Check
    只检查每个文件的下载状态（不下载）。

.PARAMETER SkipWhisperEn
    en / all 预设中跳过可选的 sherpa-onnx-whisper-tiny.en（约 99 MB，不装则英文仍用双语流式识别）。

.PARAMETER Mirror
    Hugging Face 镜像地址，默认 https://hf-mirror.com；有直连条件可传 https://huggingface.co。

.PARAMETER ModelsDir
    模型根目录，默认 <项目根>/models（与 EAR_MODELS_DIR 保持一致）。

.PARAMETER Proxy
    可选 HTTP 代理，如 http://127.0.0.1:7890；未指定时自动读取 $env:HTTPS_PROXY。
#>
param(
    [ValidateSet('zh', 'en', 'all')]
    [string]$Preset = 'zh',
    [switch]$Semantic,
    [switch]$Melo,
    [switch]$Check,
    [switch]$SkipWhisperEn,
    [string]$Mirror = 'https://hf-mirror.com',
    [string]$ModelsDir = '',
    [string]$Proxy = ''
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ModelsDir) { $ModelsDir = Join-Path $Root 'models' }
$Mirror = $Mirror.TrimEnd('/')
if (-not $Proxy) { $Proxy = "$env:HTTPS_PROXY" }
if (-not $Proxy) { $Proxy = "$env:HTTP_PROXY" }

$HF = $Mirror
$ZH_STREAM = "$HF/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/resolve/main"
$ZH_PARA = "$HF/csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main"
$XIAOYA = "$HF/csukuangfj2/vits-piper-zh_CN-xiao_ya-medium/resolve/main"
$BI_ZIP = "$HF/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/main"
$BI_PARA = "$HF/csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en/resolve/main"
$LESSAC = "$HF/csukuangfj/vits-piper-en_US-lessac-medium/resolve/main"
$WHISPER_EN = "$HF/csukuangfj/sherpa-onnx-whisper-tiny.en/resolve/main"
$BGE = "$HF/BAAI/bge-small-zh-v1.5/resolve/main"
$MELO_URL = "$HF/csukuangfj/vits-melo-tts-zh_en/resolve/main"
$GH = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'

# Group: zh = 中文核心；en = 英文/双语；en-whisper = 英文离线复核（可选）；semantic / melo = 可选增强
$Manifest = @(
    # ---------- 中文核心 ----------
    @{ Group = 'zh'; Path = 'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/encoder-epoch-99-avg-1.onnx'; Url = "$ZH_STREAM/encoder-epoch-99-avg-1.onnx"; MinKB = 10000 }
    @{ Group = 'zh'; Path = 'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/decoder-epoch-99-avg-1.onnx'; Url = "$ZH_STREAM/decoder-epoch-99-avg-1.onnx"; MinKB = 1000 }
    @{ Group = 'zh'; Path = 'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/joiner-epoch-99-avg-1.onnx'; Url = "$ZH_STREAM/joiner-epoch-99-avg-1.onnx"; MinKB = 1000 }
    @{ Group = 'zh'; Path = 'sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/tokens.txt'; Url = "$ZH_STREAM/tokens.txt"; MinKB = 40 }
    @{ Group = 'zh'; Path = 'sherpa-onnx-paraformer-zh-small-2024-03-09/model.int8.onnx'; Url = "$ZH_PARA/model.int8.onnx"; MinKB = 40000 }
    @{ Group = 'zh'; Path = 'sherpa-onnx-paraformer-zh-small-2024-03-09/tokens.txt'; Url = "$ZH_PARA/tokens.txt"; MinKB = 50 }
    @{ Group = 'zh'; Path = 'silero_vad.onnx'; Url = "$GH/asr-models/silero_vad.onnx"; MinKB = 500 }
    @{ Group = 'zh'; Path = '3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx'; Url = "$GH/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"; MinKB = 15000 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/zh_CN-xiao_ya-medium.onnx'; Url = "$XIAOYA/zh_CN-xiao_ya-medium.onnx"; MinKB = 30000 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/zh_CN-xiao_ya-medium.onnx.json'; Url = "$XIAOYA/zh_CN-xiao_ya-medium.onnx.json"; MinKB = 1 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/lexicon.txt'; Url = "$XIAOYA/lexicon.txt"; MinKB = 100 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/tokens.txt'; Url = "$XIAOYA/tokens.txt"; MinKB = 0.3 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/date.fst'; Url = "$XIAOYA/date.fst"; MinKB = 1 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/phone.fst'; Url = "$XIAOYA/phone.fst"; MinKB = 1 }
    @{ Group = 'zh'; Path = 'vits-piper-zh_CN-xiao_ya-medium/number.fst'; Url = "$XIAOYA/number.fst"; MinKB = 1 }

    # ---------- 英文 / 双语 ----------
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/encoder-epoch-99-avg-1.int8.onnx'; Url = "$BI_ZIP/encoder-epoch-99-avg-1.int8.onnx"; MinKB = 80000 }
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/decoder-epoch-99-avg-1.int8.onnx'; Url = "$BI_ZIP/decoder-epoch-99-avg-1.int8.onnx"; MinKB = 10000 }
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/joiner-epoch-99-avg-1.int8.onnx'; Url = "$BI_ZIP/joiner-epoch-99-avg-1.int8.onnx"; MinKB = 1000 }
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt'; Url = "$BI_ZIP/tokens.txt"; MinKB = 50 }
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-paraformer-bilingual-zh-en/encoder.int8.onnx'; Url = "$BI_PARA/encoder.int8.onnx"; MinKB = 80000 }
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-paraformer-bilingual-zh-en/decoder.int8.onnx'; Url = "$BI_PARA/decoder.int8.onnx"; MinKB = 10000 }
    @{ Group = 'en'; Path = 'sherpa-onnx-streaming-paraformer-bilingual-zh-en/tokens.txt'; Url = "$BI_PARA/tokens.txt"; MinKB = 50 }
    @{ Group = 'en'; Path = 'vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx'; Url = "$LESSAC/en_US-lessac-medium.onnx"; MinKB = 30000 }
    @{ Group = 'en'; Path = 'vits-piper-en_US-lessac-medium/en_US-lessac-medium.onnx.json'; Url = "$LESSAC/en_US-lessac-medium.onnx.json"; MinKB = 1 }
    @{ Group = 'en'; Path = 'vits-piper-en_US-lessac-medium/tokens.txt'; Url = "$LESSAC/tokens.txt"; MinKB = 0.3 }
    @{ Group = 'en'; Path = 'vits-piper-en_US-lessac-medium/lexicon.txt'; Url = "$GH/tts-models/lexicon-en-us.txt"; MinKB = 1000 }

    # ---------- 英文第二遍离线复核（可选，Whisper-tiny.en int8 约 99 MB） ----------
    @{ Group = 'en-whisper'; Path = 'sherpa-onnx-whisper-tiny.en/tiny.en-encoder.int8.onnx'; Url = "$WHISPER_EN/tiny.en-encoder.int8.onnx"; MinKB = 10000 }
    @{ Group = 'en-whisper'; Path = 'sherpa-onnx-whisper-tiny.en/tiny.en-decoder.int8.onnx'; Url = "$WHISPER_EN/tiny.en-decoder.int8.onnx"; MinKB = 80000 }
    @{ Group = 'en-whisper'; Path = 'sherpa-onnx-whisper-tiny.en/tiny.en-tokens.txt'; Url = "$WHISPER_EN/tiny.en-tokens.txt"; MinKB = 500 }

    # ---------- 语义兜底（可选） ----------
    @{ Group = 'semantic'; Path = 'bge-small-zh-v1.5/config.json'; Url = "$BGE/config.json"; MinKB = 1 }
    @{ Group = 'semantic'; Path = 'bge-small-zh-v1.5/model.safetensors'; Url = "$BGE/model.safetensors"; MinKB = 50000 }
    @{ Group = 'semantic'; Path = 'bge-small-zh-v1.5/tokenizer.json'; Url = "$BGE/tokenizer.json"; MinKB = 100 }
    @{ Group = 'semantic'; Path = 'bge-small-zh-v1.5/tokenizer_config.json'; Url = "$BGE/tokenizer_config.json"; MinKB = 1 }
    @{ Group = 'semantic'; Path = 'bge-small-zh-v1.5/special_tokens_map.json'; Url = "$BGE/special_tokens_map.json"; MinKB = 1 }
    @{ Group = 'semantic'; Path = 'bge-small-zh-v1.5/vocab.txt'; Url = "$BGE/vocab.txt"; MinKB = 50 }

    # ---------- 可选音色小语（MeloTTS） ----------
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/model.onnx'; Url = "$MELO_URL/model.onnx"; MinKB = 100000 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/lexicon.txt'; Url = "$MELO_URL/lexicon.txt"; MinKB = 100 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/tokens.txt'; Url = "$MELO_URL/tokens.txt"; MinKB = 10 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/date.fst'; Url = "$MELO_URL/date.fst"; MinKB = 1 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/phone.fst'; Url = "$MELO_URL/phone.fst"; MinKB = 1 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/number.fst'; Url = "$MELO_URL/number.fst"; MinKB = 1 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/new_heteronym.fst'; Url = "$MELO_URL/new_heteronym.fst"; MinKB = 1 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/hmm_model.utf8'; Url = "$MELO_URL/dict/hmm_model.utf8"; MinKB = 100 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/idf.utf8'; Url = "$MELO_URL/dict/idf.utf8"; MinKB = 100 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/jieba.dict.utf8'; Url = "$MELO_URL/dict/jieba.dict.utf8"; MinKB = 100 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/stop_words.utf8'; Url = "$MELO_URL/dict/stop_words.utf8"; MinKB = 10 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/user.dict.utf8'; Url = "$MELO_URL/dict/user.dict.utf8"; MinKB = 10 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/pos_dict/char_state_tab.utf8'; Url = "$MELO_URL/dict/pos_dict/char_state_tab.utf8"; MinKB = 100 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/pos_dict/prob_emit.utf8'; Url = "$MELO_URL/dict/pos_dict/prob_emit.utf8"; MinKB = 100 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/pos_dict/prob_start.utf8'; Url = "$MELO_URL/dict/pos_dict/prob_start.utf8"; MinKB = 1 }
    @{ Group = 'melo'; Path = 'vits-melo-tts-zh_en/dict/pos_dict/prob_trans.utf8'; Url = "$MELO_URL/dict/pos_dict/prob_trans.utf8"; MinKB = 100 }
)

$wanted = [System.Collections.Generic.HashSet[string]]::new()
[void]$wanted.Add('zh')
if ($Preset -in @('en', 'all')) {
    [void]$wanted.Add('en')
    if (-not $SkipWhisperEn) { [void]$wanted.Add('en-whisper') }
}
if ($Preset -eq 'all' -or $Semantic) { [void]$wanted.Add('semantic') }
if ($Preset -eq 'all' -or $Melo) { [void]$wanted.Add('melo') }

$selected = $Manifest | Where-Object { $wanted.Contains($_.Group) }

Write-Host ''
Write-Host "模型目录：$ModelsDir"
Write-Host "预设：$Preset    镜像：$HF    文件数：$($selected.Count)    模式：$(if ($Check) { '仅检查' } else { '下载（未完成自动续传）' })"
if (-not $Check -and $Proxy) { Write-Host "使用代理：$Proxy" }
Write-Host ''

function Test-ModelFile {
    param($Item)
    $dest = Join-Path $ModelsDir $Item.Path
    if (-not (Test-Path -LiteralPath $dest -PathType Leaf)) { return @{ State = 'missing'; KB = 0 } }
    $kb = [math]::Round((Get-Item -LiteralPath $dest).Length / 1KB, 1)
    if ($kb -lt $Item.MinKB) { return @{ State = 'partial'; KB = $kb } }
    return @{ State = 'ok'; KB = $kb }
}

function Invoke-Download {
    param($Item)
    $dest = Join-Path $ModelsDir $Item.Path
    $dir = Split-Path -Parent $dest
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $curlArgs = @('-L', '--fail', '--retry', '3', '--retry-delay', '2', '-C', '-', '--connect-timeout', '20', '-o', $dest, $Item.Url)
    if ($Proxy) { $curlArgs = @('-x', $Proxy) + $curlArgs }
    Write-Host "↓ $($Item.Path)"
    & curl.exe @curlArgs
    if ($LASTEXITCODE -ne 0) {
        # curl 的 -C - 在服务端不支持续传（返回 33）时退回整文件重下
        if ($LASTEXITCODE -eq 33) {
            Write-Host "  服务器不支持断点续传，改为整文件重下…"
            $retryArgs = @('-L', '--fail', '--retry', '3', '--retry-delay', '2', '-o', $dest, $Item.Url)
            if ($Proxy) { $retryArgs = @('-x', $Proxy) + $retryArgs }
            & curl.exe @retryArgs
        }
    }
    return $LASTEXITCODE -eq 0
}

$stat = [ordered]@{ ok = 0; downloaded = 0; failed = 0; missing = 0 }
$failedItems = @()
foreach ($item in $selected) {
    $fileState = Test-ModelFile $item
    if ($Check) {
        switch ($fileState.State) {
            'ok'      { $stat.ok++;         Write-Host ("  [OK]      {0}  ({1} KB)" -f $item.Path, $fileState.KB) -ForegroundColor Green }
            'partial' { $stat.missing++;    Write-Host ("  [不完整]  {0}  ({1} KB < {2} KB)" -f $item.Path, $fileState.KB, $item.MinKB) -ForegroundColor Yellow }
            default   { $stat.missing++;    Write-Host ("  [缺失]    {0}" -f $item.Path) -ForegroundColor Yellow }
        }
        continue
    }
    if ($fileState.State -eq 'ok') {
        $stat.ok++
        Write-Host "✓ 已存在 $($item.Path)" -ForegroundColor DarkGray
        continue
    }
    if ($fileState.State -eq 'partial') { Write-Host "… 续传 $($item.Path)（已有 $($fileState.KB) KB）" -ForegroundColor Yellow }
    $ok = $false
    try { $ok = Invoke-Download $item } catch { Write-Host "  下载异常：$($_.Exception.Message)" -ForegroundColor Red }
    $after = Test-ModelFile $item
    if ($ok -and $after.State -eq 'ok') {
        $stat.downloaded++
    } else {
        $stat.failed++
        $failedItems += $item.Path
        Write-Host ("  ✗ 未完成：{0}（当前 {1} KB，可能网络中断，重新运行本脚本会自动续传）" -f $item.Path, $after.KB) -ForegroundColor Red
    }
}

Write-Host ''
if ($Check) {
    Write-Host ("检查结果：完整 {0} 个，缺失/不完整 {1} 个。" -f $stat.ok, $stat.missing)
    if ($stat.missing -gt 0) { exit 1 }
} else {
    Write-Host ("完成：已存在 {0} 个，新下载 {1} 个，失败 {2} 个。" -f $stat.ok, $stat.downloaded, $stat.failed)
    if ($stat.failed -gt 0) {
        Write-Host '失败文件（可重新运行本脚本续传，或检查网络/代理）：' -ForegroundColor Yellow
        $failedItems | ForEach-Object { Write-Host "  - $_" }
        exit 1
    }
    Write-Host '下一步：pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1' -ForegroundColor Cyan
}
exit 0
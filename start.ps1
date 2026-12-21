<#
  耳语提词 EarWhisper 一键启动脚本（Windows / PowerShell）
  用法：
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 -NoBrowser
  说明：前台运行，日志直接打印在当前窗口；按 Ctrl+C 即可停止服务。

  本脚本不依赖原作者电脑的任何绝对路径：
  - Python 探测顺序：EAR_PYTHON 环境变量 → 项目内 .venv → 已激活虚拟环境
    → PATH 中的 python/python3/py（自动跳过 Windows 应用商店占位程序）；
  - 所有项目相对路径均以脚本自身目录为基准，支持路径含空格；
  - 项目路径含中文等非 ASCII 字符时，自动查找同名"兼容模型目录"
    （沿父目录向上找第一个纯英文目录下的 earwhisper-models），
    找不到则给出明确的设置指引（TTS 的 .fst 文件在非 ASCII 路径下无法被
    sherpa-onnx 内置 kaldifst 读取，属已知第三方库限制）。
#>
param(
  [int]$Port = 0,
  [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

$NonAscii = [regex]'[^\x00-\x7F]'

# ---------- 读取 .env 中的端口（若存在） ----------
if (Test-Path -LiteralPath (Join-Path $Root '.env')) {
  foreach ($line in Get-Content -LiteralPath (Join-Path $Root '.env') -Encoding UTF8) {
    if ($line -match '^\s*EAR_PORT\s*=\s*(\d+)') { if ($Port -eq 0) { $Port = [int]$Matches[1] } }
  }
}
if ($Port -le 0) { if ($env:EAR_PORT) { $Port = [int]$env:EAR_PORT } else { $Port = 8000 } }
$base = "http://127.0.0.1:$Port"

# ---------- 0. 模型目录与中文路径兼容 ----------
function Find-CompatModelsDir {
  param([string]$RootPath)
  $dir = $RootPath
  for ($i = 0; $i -lt 5; $i++) {
    $parent = Split-Path $dir -Parent
    if (-not $parent) { break }
    $dir = $parent
    if (-not $NonAscii.IsMatch($dir)) {
      $cand = Join-Path $dir 'earwhisper-models'
      if (Test-Path -LiteralPath (Join-Path $cand 'silero_vad.onnx')) { return $cand }
    }
  }
  return $null
}

if (-not $env:EAR_MODELS_DIR) {
  $defaultModels = Join-Path $Root 'models'
  if ($NonAscii.IsMatch($defaultModels)) {
    $compat = Find-CompatModelsDir $Root
    if ($compat) {
      $env:EAR_MODELS_DIR = $compat
      Write-Host "项目路径含中文/非 ASCII 字符，自动使用兼容模型目录：$compat" -ForegroundColor Yellow
    } else {
      Write-Host '警告：项目路径含中文等非 ASCII 字符。sherpa-onnx 内置 kaldifst 无法在该路径下' -ForegroundColor Yellow
      Write-Host '打开 TTS 的 .fst 文件（已知第三方库限制），神经语音会加载失败并退回浏览器合成。' -ForegroundColor Yellow
      Write-Host '解决：把 models 目录复制到纯英文路径（如 D:\earwhisper-models），然后：' -ForegroundColor Yellow
      Write-Host '  set EAR_MODELS_DIR=D:\earwhisper-models' -ForegroundColor Yellow
      Write-Host '再重新运行本脚本；或只复制 TTS 目录并设置 EAR_TTS_PIPER_DIR / EAR_TTS_MODEL_DIR。' -ForegroundColor Yellow
    }
  }
}

# ---------- 1. 服务是否已经在运行 ----------
try {
  $h = Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 1
  if ($h.ok -and $h.version -and $h.models -and $h.models.asr) {
    Write-Host "耳语提词已在运行：$base" -ForegroundColor Green
    if (-not $NoBrowser) { Start-Process $base }
    exit 0
  }
} catch {}

# ---------- 2. 端口是否被其他程序占用 ----------
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($busy) {
  Write-Host "端口 $Port 已被进程 PID=$($busy.OwningProcess) 占用；请先关闭它，或用 -Port 指定其他端口。" -ForegroundColor Red
  exit 1
}

# ---------- 3. 找到一个装了依赖的 Python ----------
$candidates = @()
if ($env:EAR_PYTHON) { $candidates += $env:EAR_PYTHON }
$venvPy = Join-Path $Root '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $venvPy) { $candidates += $venvPy }
if ($env:VIRTUAL_ENV) {
  $vePy = Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'
  if (Test-Path -LiteralPath $vePy) { $candidates += $vePy }
}
foreach ($name in 'python', 'python3', 'py') {
  $cmd = Get-Command $name -ErrorAction SilentlyContinue
  if ($cmd -and $cmd.Source) {
    # 跳过 Windows 应用商店的占位 python（不可执行真实 Python）
    if ($cmd.Source -notmatch 'WindowsApps') { $candidates += $cmd.Source }
  }
}
$py = $null
foreach ($c in ($candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique)) {
  & $c -c "import fastapi, uvicorn, websockets, httpx, numpy, scipy, onnxruntime, sherpa_onnx" 2>$null
  if ($LASTEXITCODE -eq 0) { $py = $c; break }
}
if (-not $py) {
  Write-Host '没有找到已安装依赖的 Python 解释器。请先执行：' -ForegroundColor Red
  Write-Host '  python -m venv .venv'
  Write-Host '  .venv\Scripts\python.exe -m pip install -r requirements.txt'
  Write-Host '或设置环境变量 EAR_PYTHON 指向你的 Python 解释器后重新运行。'
  exit 1
}
& $py -c "import pypinyin, jieba" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host '提示：pypinyin/jieba 未安装，拼音容错对齐与中文热词纠错将降级' -ForegroundColor Yellow
  Write-Host '（启动日志与 /api/health 的 capabilities 字段会报告）。可执行：' -ForegroundColor Yellow
  Write-Host "  $py -m pip install pypinyin jieba" -ForegroundColor Yellow
}

# ---------- 4. 模型文件提示 ----------
$mdir = if ($env:EAR_MODELS_DIR) { $env:EAR_MODELS_DIR } else { Join-Path $Root 'models' }
if (-not (Test-Path -LiteralPath (Join-Path $mdir 'silero_vad.onnx'))) {
  Write-Host "提示：模型目录未找到必要文件（$mdir）。服务仍会启动，但识别/合成将降级。" -ForegroundColor Yellow
  Write-Host '模型准备方法见 README 第 3 节（sherpa-onnx 官方 Releases 或 hf-mirror 镜像）。' -ForegroundColor Yellow
}

# ---------- 5. 前端是否已构建 ----------
$indexFile = Join-Path $Root 'frontend\dist\index.html'
if (-not (Test-Path -LiteralPath $indexFile)) {
  $npm = Get-Command npm -ErrorAction SilentlyContinue
  if ($npm) {
    Write-Host '首次运行：正在构建前端（npm install && npm run build）……' -ForegroundColor Yellow
    Push-Location -LiteralPath (Join-Path $Root 'frontend')
    try {
      & npm install
      if ($LASTEXITCODE -ne 0) { throw 'npm install 失败' }
      & npm run build
      if ($LASTEXITCODE -ne 0) { throw 'npm run build 失败' }
    } finally {
      Pop-Location
    }
  } else {
    Write-Host '未找到 frontend\dist，且系统没有 npm；将只提供 API，页面需另行构建（见 README）。' -ForegroundColor Yellow
  }
}

# ---------- 6. 启动后端（前台运行，Ctrl+C 停止） ----------
Write-Host ''
Write-Host '  耳语提词 EarWhisper' -ForegroundColor Cyan
Write-Host "  本机地址：$base" -ForegroundColor Green
Write-Host "  Python ：$py"
if ($env:EAR_MODELS_DIR) { Write-Host "  模型目录：$env:EAR_MODELS_DIR" -ForegroundColor Green }
Write-Host '  启动需要加载本地识别模型，约 3–20 秒；就绪后会自动打开浏览器。'
Write-Host '  按 Ctrl+C 停止服务。'
Write-Host ''

function Open-BrowserLater([string]$url) {
  if ($NoBrowser) { return }
  Start-Job -ScriptBlock {
    param($u)
    for ($i = 0; $i -lt 120; $i++) {
      try {
        $r = Invoke-RestMethod -Uri "$u/api/health" -TimeoutSec 1
        if ($r.ok) { Start-Process $u; break }
      } catch {}
      Start-Sleep -Milliseconds 500
    }
  } -ArgumentList $url | Out-Null
}
Open-BrowserLater $base
$env:EAR_HOST = '127.0.0.1'
$env:EAR_PORT = "$Port"
& $py -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port $Port

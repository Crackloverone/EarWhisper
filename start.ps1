<#
  耳语提词 EarWhisper 一键启动脚本（Windows / PowerShell 7）
  用法：
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 -NoBrowser
  说明：前台运行，日志直接打印在当前窗口；按 Ctrl+C 即可停止服务。
#>
param(
  [int]$Port = 0,
  [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

# ---------- 读取 .env 中的端口（若存在） ----------
if (Test-Path -LiteralPath (Join-Path $Root '.env')) {
  foreach ($line in Get-Content -LiteralPath (Join-Path $Root '.env') -Encoding UTF8) {
    if ($line -match '^\s*EAR_PORT\s*=\s*(\d+)') { if ($Port -eq 0) { $Port = [int]$Matches[1] } }
  }
}
if ($Port -le 0) { if ($env:EAR_PORT) { $Port = [int]$env:EAR_PORT } else { $Port = 8000 } }
$base = "http://127.0.0.1:$Port"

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

# ---------- 1. 服务是否已经在运行 ----------
try {
  $h = Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 1
  # 只有确认是耳语提词本体的服务才视为“已在运行”，避免把占用同端口的其他项目误认成自己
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

# ---------- 3. 找到一个装了依赖的 Python（优先 Python 3.10） ----------
$candidates = @()
if ($env:EAR_PYTHON) { $candidates += $env:EAR_PYTHON }
$candidates += (Join-Path $Root '.venv\Scripts\python.exe')
$candidates += 'C:\Users\29450\AppData\Local\Programs\Python\Python310\python.exe'
foreach ($name in 'python', 'python3', 'py') {
  $cmd = Get-Command $name -ErrorAction SilentlyContinue
  if ($cmd -and $cmd.Source) { $candidates += $cmd.Source }
}
$py = $null
foreach ($c in ($candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique)) {
  try {
    & $c -c "import fastapi, uvicorn, websockets, httpx, numpy, scipy, onnxruntime, sherpa_onnx" 2>$null
    if ($LASTEXITCODE -eq 0) { $py = $c; break }
  } catch {}
}
if (-not $py) {
  Write-Host '没有找到已安装依赖的 Python。请先执行：' -ForegroundColor Red
  Write-Host '  C:\Users\29450\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt'
  Write-Host '或设置环境变量 EAR_PYTHON 指向你的 Python 3.10 解释器。'
  exit 1
}

# ---------- 4. 前端是否已构建 ----------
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

# ---------- 5. 启动后端（前台运行，Ctrl+C 停止） ----------
Write-Host ''
Write-Host '  耳语提词 EarWhisper' -ForegroundColor Cyan
Write-Host "  本机地址：$base" -ForegroundColor Green
Write-Host "  Python ：$py"
Write-Host '  启动需要加载本地识别模型，约 5–15 秒；就绪后会自动打开浏览器。'
Write-Host '  按 Ctrl+C 停止服务。'
Write-Host ''

Open-BrowserLater $base
$env:EAR_HOST = '127.0.0.1'
$env:EAR_PORT = "$Port"
& $py -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port $Port

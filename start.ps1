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

function Test-PortListening([int]$p) {
  $conn = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
  return [bool]$conn
}

# 读取当前代码版本，用于识别端口上是否还挂着升级前的旧版后端
$localVersion = ''
$cfgPath = Join-Path $Root 'backend\config.py'
if (Test-Path -LiteralPath $cfgPath) {
  $m = Select-String -LiteralPath $cfgPath -Pattern '^\s*version:\s*str\s*=\s*"([^"]+)"' | Select-Object -First 1
  if ($m) { $localVersion = $m.Matches[0].Groups[1].Value }
}

# ---------- 1. 服务是否已经在运行 ----------
try {
  $h = Invoke-RestMethod -Uri "$base/api/health" -TimeoutSec 1
  # 只有确认是耳语提词本体的服务才视为“已在运行”，避免把占用同端口的其他项目误认成自己
  if ($h.ok -and $h.version -and $h.models -and $h.models.asr) {
    $runningVersion = [string]$h.version
    if ($localVersion -and $runningVersion -ne $localVersion) {
      $owner = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
      $pidText = if ($owner) { "（PID=$($owner.OwningProcess)）" } else { "" }
      Write-Host "检测到端口 $Port 上运行的是旧版 EarWhisper v$runningVersion$pidText，当前代码为 v$localVersion。" -ForegroundColor Yellow
      Write-Host "已忽略旧服务，将自动换一个端口启动新版本；想继续用 $Port 请先关闭旧后端窗口/进程。" -ForegroundColor Yellow
      $picked = $false
      for ($p = $Port + 1; $p -le [Math]::Min($Port + 30, 65535); $p++) {
        if (-not (Test-PortListening $p)) { $Port = $p; $base = "http://127.0.0.1:$Port"; $picked = $true; break }
      }
      if (-not $picked) {
        Write-Host '附近端口均被占用，请用 -Port 指定其他端口。' -ForegroundColor Red
        exit 1
      }
      Write-Host "新版本将使用：$base" -ForegroundColor Green
    } else {
      # 版本号相同也可能是「改代码前启动的旧进程」（uvicorn 无 --reload 不会热加载）。
      # 比较源码最后修改时间与进程启动时间：若源码更新，自动替换旧进程，确保新功能真正生效。
      $staleProcess = $false
      $ownerConn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
      if ($ownerConn) {
        $ownerProc = Get-CimInstance Win32_Process -Filter "ProcessId=$($ownerConn.OwningProcess)" -ErrorAction SilentlyContinue
        $procCmd = if ($ownerProc) { [string]$ownerProc.CommandLine } else { "" }
        if ($procCmd -match 'uvicorn' -and $procCmd -match 'backend\.app:app') {
          $procStart = $null
          try { $procStart = [Management.ManagementDateTimeConverter]::ToDateTime($ownerProc.CreationDate) } catch {}
          if (-not $procStart) { try { $procStart = $ownerProc.CreationDate } catch {} }
          $latestSrc = Get-ChildItem -LiteralPath (Join-Path $Root 'backend') -Filter '*.py' -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending | Select-Object -First 1
          if ($procStart -and $latestSrc -and $latestSrc.LastWriteTime -gt ([datetime]$procStart).AddSeconds(1)) {
            $staleProcess = $true
            Write-Host "检测到端口 $Port 上的后端进程启动早于最新代码修改时间（运行的是旧代码，未加载最近修复）。" -ForegroundColor Yellow
            Write-Host "正在自动停止旧后端进程 PID=$($ownerConn.OwningProcess) 并以最新代码重启……" -ForegroundColor Yellow
            Stop-Process -Id $ownerConn.OwningProcess -Force -ErrorAction SilentlyContinue
            for ($i = 0; $i -lt 30; $i++) {
              if (-not (Test-PortListening $Port)) { break }
              Start-Sleep -Milliseconds 300
            }
          }
        }
      }
      if (-not $staleProcess) {
        Write-Host "耳语提词已在运行最新代码：$base（v$runningVersion）" -ForegroundColor Green
        if (-not $NoBrowser) { Start-Process $base }
        exit 0
      }
    }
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
<#
.SYNOPSIS
    EarWhisper 原生桌面客户端启动脚本（PyQt5 原生窗口，复用本地 Python 环境与现有 backend）。

.DESCRIPTION
    与 start.ps1（Web 版）使用同一套后端、模型与数据目录：
    - Web 版：start.bat / start.ps1，浏览器访问 http://127.0.0.1:8000/
    - GUI 版：start-gui.bat / start-gui.ps1，打开完全由原生控件实现的桌面客户端（不嵌入网页）

.PARAMETER Port
    指定本地服务端口，默认 8000；占用时自动顺延。
.PARAMETER DebugMode
    在前台运行并保留命令行窗口，实时查看启动日志。
.EXAMPLE
    .\start-gui.ps1
    .\start-gui.ps1 -Port 8010
#>
param(
    [int]$Port = 0,
    [switch]$DebugMode
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Entry = Join-Path $Root "desktop\main.py"

if (-not (Test-Path -LiteralPath $Entry)) {
    Write-Host "找不到桌面端入口：$Entry" -ForegroundColor Red
    exit 1
}

function Resolve-EarPython {
    if ($env:EAR_PYTHON -and (Test-Path -LiteralPath $env:EAR_PYTHON)) { return $env:EAR_PYTHON }
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        "python.exe"
    )
    foreach ($item in $candidates) {
        if ($item -eq "python.exe") {
            $cmd = Get-Command python -ErrorAction SilentlyContinue
            if ($cmd) { return $cmd.Source }
        } elseif (Test-Path -LiteralPath $item) {
            return $item
        }
    }
    return $null
}

$Python = Resolve-EarPython
if (-not $Python) {
    Write-Host "未检测到 Python。请安装 Python 3.10+ 并执行 pip install -r requirements-gui.txt" -ForegroundColor Red
    exit 1
}

$check = & $Python -X utf8 -c "import PyQt5, sounddevice, websocket" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "缺少原生桌面端依赖（PyQt5 / sounddevice / websocket-client）。请先执行：" -ForegroundColor Yellow
    Write-Host "  `"$Python`" -m pip install -r `"$Root\requirements-gui.txt`"" -ForegroundColor Cyan
    exit 1
}

$argsList = @("-X", "utf8", $Entry)
if ($Port -gt 0) { $argsList += @("--port", "$Port") }
if ($DebugMode) { $argsList += "--debug" }

Push-Location $Root
try {
    # 非调试模式优先用 pythonw 启动，命令行窗口自动关闭，只保留桌面窗口；
    # 启动日志与错误仍会写入 data\logs\desktop.log 并在窗口内展示。
    $PythonW = Join-Path (Split-Path -Parent $Python) "pythonw.exe"
    if (-not $DebugMode -and (Test-Path -LiteralPath $PythonW)) {
        $quotedEntry = '"' + $Entry + '"'
        $startArgs = @("-X", "utf8", $quotedEntry)
        if ($Port -gt 0) { $startArgs += @("--port", "$Port") }
        Start-Process -FilePath $PythonW -ArgumentList $startArgs -WorkingDirectory $Root | Out-Null
        exit 0
    }
    & $Python @argsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
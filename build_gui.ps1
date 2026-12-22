<#
.SYNOPSIS
    将 EarWhisper 原生 Qt 桌面客户端打包为独立文件夹版（gui_dist\EarWhisper-GUI\EarWhisper-GUI.exe）。

.DESCRIPTION
    界面完全由 PyQt5 原生控件实现（不嵌入 WebView / HTML 页面），产物包含后端代码、
    Python 运行时、PyQt5、sounddevice、sherpa-onnx / onnxruntime 与后端静态资源占位；
    体积较大的本地模型（models/，约 1GB）不会内嵌，运行时按以下顺序自动查找：
      1) 环境变量 EAR_MODELS_DIR
      2) exe 同级目录的 models/
      3) 向上级目录查找（例如把 gui_dist 留在项目仓库内时直接复用仓库的 models/）
    为控制体积，本脚本默认不打包 PyTorch / transformers（约 500MB），此时中文语义兜底会在
    健康检查中显示为未加载；如需完整语义能力，请使用源码方式 start-gui.bat 启动，或自行
    移除脚本中的 --exclude-module torch / transformers 后重新打包。

.PARAMETER Clean
    清理上一次的 build_gui 与 gui_dist 产物后再打包（默认会覆盖）。
.EXAMPLE
    pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_gui.ps1
#>
param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Entry = Join-Path $Root "desktop\main.py"
$Icon = Join-Path $Root "desktop\icon.ico"
$DistRoot = Join-Path $Root "gui_dist"
$BuildRoot = Join-Path $Root "build_gui"
$FrontendDist = Join-Path $Root "frontend\dist"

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
    Write-Host "未检测到 Python，无法打包。" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath (Join-Path $FrontendDist "index.html"))) {
    Write-Host "未找到 frontend\dist\index.html，请先在 frontend 下执行 npm run build。" -ForegroundColor Red
    exit 1
}

& $Python -X utf8 -c "import PyInstaller, PyQt5, sounddevice, websocket" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "缺少打包依赖，请先执行：" -ForegroundColor Yellow
    Write-Host "  `"$Python`" -m pip install -r `"$Root\requirements-gui.txt`"" -ForegroundColor Cyan
    exit 1
}

if ($Clean) {
    Remove-Item -LiteralPath $BuildRoot, $DistRoot -Recurse -Force -ErrorAction SilentlyContinue
}

$AddDataFrontend = "$FrontendDist;frontend/dist"
$AddDataIcon = "$Icon;desktop"
$AddDataIconPng = "$(Join-Path $Root 'desktop\icon.png');desktop"
$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm", "--clean", "--windowed",
    "--name", "EarWhisper-GUI",
    "--distpath", $DistRoot,
    "--workpath", $BuildRoot,
    "--specpath", $BuildRoot,
    "--icon", $Icon,
    "--add-data", $AddDataFrontend,
    "--add-data", $AddDataIcon,
    "--add-data", $AddDataIconPng,
    "--collect-all", "sounddevice",
    "--hidden-import", "websocket",
    "--hidden-import", "PyQt5.sip",
    "--collect-all", "sherpa_onnx",
    "--collect-all", "onnxruntime",
    "--collect-data", "jieba",
    "--collect-data", "pypinyin",
    "--hidden-import", "uvicorn.logging",
    "--hidden-import", "uvicorn.loops.auto",
    "--hidden-import", "uvicorn.loops.asyncio",
    "--hidden-import", "uvicorn.protocols.http.auto",
    "--hidden-import", "uvicorn.protocols.http.h11_impl",
    "--hidden-import", "uvicorn.protocols.http.httptools_impl",
    "--hidden-import", "uvicorn.protocols.websockets.auto",
    "--hidden-import", "uvicorn.protocols.websockets.websockets_impl",
    "--hidden-import", "uvicorn.lifespan.on",
    "--hidden-import", "uvicorn.lifespan.off",
    "--hidden-import", "backend.app",
    "--hidden-import", "backend.offline_worker",
    "--exclude-module", "torch",
    "--exclude-module", "torchvision",
    "--exclude-module", "torchaudio",
    "--exclude-module", "transformers",
    "--exclude-module", "tensorflow",
    "--exclude-module", "keras",
    "--exclude-module", "tensorboard",
    "--exclude-module", "jax",
    "--exclude-module", "flax",
    "--exclude-module", "sklearn",
    "--exclude-module", "pandas",
    "--exclude-module", "tkinter",
    "--exclude-module", "matplotlib",
    "--exclude-module", "PIL",
    "--exclude-module", "pytest",
    "--exclude-module", "IPython",
    "--exclude-module", "notebook",
    "--exclude-module", "PyQt6",
    "--exclude-module", "PySide2",
    "--exclude-module", "PySide6",
    "--exclude-module", "gi",
    "--exclude-module", "wx",
    $Entry
)

Write-Host "开始打包 EarWhisper GUI 桌面客户端..." -ForegroundColor Cyan
Push-Location $Root
try {
    & $Python -X utf8 @PyInstallerArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "PyInstaller 打包失败。" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}

$ExeDir = Join-Path $DistRoot "EarWhisper-GUI"
$Exe = Join-Path $ExeDir "EarWhisper-GUI.exe"
if (-not (Test-Path -LiteralPath $Exe)) {
    Write-Host "未生成预期的 exe：$Exe" -ForegroundColor Red
    exit 1
}

# PyQt5 自带的旧版 VC 运行时（14.26）会遮蔽 bundle 根目录的新版运行时，
# 导致 onnxruntime 1.23 在打包版离线转写子进程中初始化失败（DLL initialization routine failed）。
# 删除 Qt 目录下的旧副本，统一使用根目录收集到的新版 VC 运行时或系统运行时。
$QtBin = Join-Path $ExeDir "_internal\PyQt5\Qt5\bin"
if (Test-Path -LiteralPath $QtBin) {
    foreach ($vcDll in @("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "CONCRT140.dll")) {
        $qtOld = Join-Path $QtBin $vcDll
        if (Test-Path -LiteralPath $qtOld) {
            Remove-Item -LiteralPath $qtOld -Force -ErrorAction SilentlyContinue
        }
    }
}

$Guide = @"
耳语提词 EarWhisper 原生桌面版（打包版）使用说明
================================================

1. 直接双击 EarWhisper-GUI.exe 启动，无需打开浏览器，也无需联网。
2. 界面完全由 PyQt5 原生控件实现，不是网页套壳，也不依赖 WebView2。
3. 首次启动会加载本地语音模型，通常需要数秒到几十秒，请耐心等待启动画面结束。
3. 本打包版不内嵌 models/ 目录（约 1GB），请将完整的 models 文件夹放在以下任一位置：
   - 与 EarWhisper-GUI.exe 同级目录：EarWhisper-GUI\models\
   - 或设置系统环境变量 EAR_MODELS_DIR 指向已有的 models 目录
   - 如果本文件夹仍在项目仓库的 gui_dist\ 下，程序会自动向上找到仓库根目录的 models\
4. 为了控制体积，打包版默认未包含 PyTorch / transformers，中文语义兜底模块会显示未加载，
   其余语音识别、对齐、声纹、提词、语音助手、背诵模式等核心功能均可用。
   如需完整语义兜底能力，请使用源码方式：双击项目根目录的 start-gui.bat。
5. 日志与数据默认位于：
   - 在项目仓库内运行：项目根目录\data\
   - 独立放置运行时：%LOCALAPPDATA%\EarWhisper\data\
   详细日志：data\logs\desktop.log
6. 端口冲突时会自动顺延；若 Web 版或另一个桌面窗口已经在运行，会直接复用已有后端。
"@
Set-Content -LiteralPath (Join-Path $ExeDir "使用说明.txt") -Value $Guide -Encoding UTF8

$sizeMb = [Math]::Round(((Get-ChildItem -LiteralPath $ExeDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "打包完成：$Exe" -ForegroundColor Green
Write-Host "产物目录大小：$sizeMb MB" -ForegroundColor Green
Write-Host "注意：请将 models\ 放在 exe 同级目录，或设置 EAR_MODELS_DIR 指向模型目录。" -ForegroundColor Yellow
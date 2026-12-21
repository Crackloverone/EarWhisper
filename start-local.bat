@echo off
chcp 65001 >nul
cd /d "%~dp0"
:: 本机启动脚本：使用项目内 .venv，并将模型目录指向 ASCII 路径
:: （kaldifst 的 C++ 文件读取不支持含中文的路径，因此模型放在 earwhisper-models）
set EAR_MODELS_DIR=D:\my-coding-projects\earwhisper-models
if not exist ".venv\Scripts\python.exe" (
  echo 未找到 .venv，请先创建虚拟环境并安装依赖。
  pause
  exit /b 1
)
start http://127.0.0.1:8000
.venv\Scripts\python.exe -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
pause

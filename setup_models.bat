@echo off
rem EarWhisper 一键模型下载（Windows 包装脚本，等价于 setup_models.ps1）
rem 用法示例：
rem   setup_models.bat                 中文核心模型
rem   setup_models.bat -Preset en      中文 + 英文/双语 + 英文离线复核
rem   setup_models.bat -Preset all -Semantic -Melo
rem   setup_models.bat -Check           只检查模型是否齐全
chcp 65001 >nul
setlocal
set "SCRIPT=%~dp0setup_models.ps1"
where pwsh >nul 2>nul
if %errorlevel%==0 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
)
exit /b %errorlevel%
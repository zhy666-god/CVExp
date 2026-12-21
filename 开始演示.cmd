@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if not exist "zhy\Scripts\python.exe" (
    echo Please follow README.md to set up the zhy environment first.
    pause
    exit /b 1
)
"zhy\Scripts\python.exe" demo.py %*
if errorlevel 1 (
    pause
    exit /b 1
)

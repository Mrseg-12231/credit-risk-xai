@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Dong goi CreditXAI thanh file EXE ===
if not exist ".venv-build\Scripts\python.exe" (
    echo Khong tim thay .venv-build! Vui long cai dat moi truong build truoc.
    pause
    exit /b 1
)
".venv-build\Scripts\python.exe" build_exe.py
echo.
pause

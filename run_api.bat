@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [error] .venv not found. Run run.bat once to create it.
    pause
    exit /b 1
)

if not exist ".env" (
    echo [error] .env not found. Copy .env.example to .env and fill in your DeepSeek API key.
    pause
    exit /b 1
)

echo ==========================================================
echo  Learning Assistant HTTP API (FastAPI)
echo  Docs   : http://127.0.0.1:8000/docs
echo  Health : http://127.0.0.1:8000/health
echo  Stop   : press Ctrl+C, or just close this window
echo ==========================================================
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
pause
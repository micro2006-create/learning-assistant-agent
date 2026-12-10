@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [first run] creating venv and installing dependencies...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple
    .venv\Scripts\python.exe -m pip install -r requirements.txt --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [error] dependency installation failed.
        pause
        exit /b 1
    )
)

if not exist ".env" (
    echo [error] .env not found.
    echo Copy .env.example to .env and fill in your DeepSeek API key.
    pause
    exit /b 1
)

echo ==========================================================
echo  Learning Assistant
echo  URL : http://localhost:8501  (browser opens in ~3s)
echo  Stop: press Ctrl+C, or just close this window
echo ==========================================================
start "" /b .venv\Scripts\python.exe -c "import time,webbrowser;time.sleep(3);webbrowser.open('http://localhost:8501')"
.venv\Scripts\python.exe -m streamlit run app.py
pause

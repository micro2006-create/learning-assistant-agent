# 一键启动（Windows PowerShell）
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".venv")) {
    Write-Host "首次运行：创建虚拟环境并安装依赖…" -ForegroundColor Cyan
    python -m venv .venv
    & ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
    & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
    Write-Host "依赖安装完成。请复制 .env.example 为 .env 并填写 LLM_API_KEY 后重新运行。" -ForegroundColor Yellow
    exit 0
}

if (-not (Test-Path ".env")) {
    Write-Host "缺少 .env 文件，请复制 .env.example 为 .env 并填写 LLM_API_KEY。" -ForegroundColor Yellow
    exit 1
}

& ".\.venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py

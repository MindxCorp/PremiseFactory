@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

title PremiseFactory - Standalone Copi Symbolic Logic Workbench

set "PF_HOST=127.0.0.1"
set "PF_PORT=8090"

REM Load optional overrides from .env if present
if exist ".env" (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        set "KEY=%%A"
        set "VAL=%%B"
        if /i "!KEY!"=="PREMISE_FACTORY_HOST" if not "!VAL!"=="" set "PF_HOST=!VAL!"
        if /i "!KEY!"=="PREMISE_FACTORY_PORT" if not "!VAL!"=="" set "PF_PORT=!VAL!"
        if /i "!KEY!"=="PORT" if not "!VAL!"=="" set "PF_PORT=!VAL!"
    )
)

echo ============================================================
echo   PremiseFactory - Copi Symbolic Logic Workbench
echo ============================================================

REM Prefer project virtual environment if present
set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PYTHON_EXE=venv\Scripts\python.exe"
)

"%PYTHON_EXE%" --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH. Please install Python 3.10+ and retry.
    pause
    exit /b 1
)

REM Check required core packages and auto-install if missing
"%PYTHON_EXE%" -c "import fastapi, uvicorn, sympy, httpx, bs4" >nul 2>&1
if errorlevel 1 (
    echo [Setup] Installing required dependencies from requirements.txt...
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

REM Free port if already held by a previous local instance
echo [Port Check] Checking port !PF_PORT!...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr /r /c:":!PF_PORT![ ]"') do (
    if not "%%a"=="" (
        if not "%%a"=="0" (
            echo [Port Check] Port !PF_PORT! is in use by PID %%a. Releasing...
            taskkill /F /PID %%a >nul 2>&1
        )
    )
)

echo [Launch] Starting PremiseFactory on http://!PF_HOST!:!PF_PORT!
echo [Launch] Press Ctrl+C in this window to stop the server.
echo.

"%PYTHON_EXE%" run.py --host !PF_HOST! --port !PF_PORT! %*

if errorlevel 1 (
    echo.
    echo [ERROR] PremiseFactory exited with an error.
    pause
)

@echo off
REM Double-click this file to start the demo UI.
REM First run installs dependencies (2-3 minutes). Later runs are instant.
setlocal
cd /d "%~dp0"
title Fake Review Detector - UI

set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo   Python not found.
    echo   Install Python 3.10+ from https://www.python.org/downloads/
    echo   IMPORTANT: tick "Add python.exe to PATH" during install.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   ============================================
    echo    First time setup - this takes 2-3 minutes
    echo   ============================================
    echo.
    %PY% -m venv .venv
    if errorlevel 1 goto :error
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

if not exist "models\baseline.joblib" (
    echo Training the model first time...
    ".venv\Scripts\python.exe" -m src.train --data data\raw\reviews.csv
    if errorlevel 1 goto :error
)

echo.
echo   Starting UI... your browser will open at http://localhost:8501
echo   Close this window to stop the server.
echo.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
goto :eof

:error
echo.
echo   Setup failed. Open START_HERE.md for fixes.
echo.
pause
exit /b 1

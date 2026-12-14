@echo off
REM Double-click this file to score a few sample reviews in the terminal.
setlocal
cd /d "%~dp0"
title Fake Review Detector - Quick test

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   Environment not set up yet.
    echo   Double-click run_ui.bat first - it installs everything.
    echo.
    pause
    exit /b 1
)

if not exist "models\baseline.joblib" (
    echo Model not found, training it now...
    ".venv\Scripts\python.exe" -m src.train --data data\raw\reviews.csv
)

".venv\Scripts\python.exe" examples\try_it.py

echo.
pause

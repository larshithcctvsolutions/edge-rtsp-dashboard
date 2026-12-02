@echo off
setlocal
title Scanalitix Edge AI
cd /d "%~dp0"
if not exist "backend\.venv\Scripts\python.exe" (
  echo First follow the Windows instructions in docs\SETUP.md.
  pause
  exit /b 1
)
if not exist ".env" (
  echo Run the setup wizard first to choose a dashboard password.
  pause
  exit /b 1
)
set "PYTHONPATH=%~dp0backend;%PYTHONPATH%"
"backend\.venv\Scripts\python.exe" backend\main.py
pause

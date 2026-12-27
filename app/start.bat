@echo off
rem Starts the voice page and opens it in the browser. Extra options are passed on, for example:  start.bat --lan
setlocal
title Capricorn
set "CUDA_VISIBLE_DEVICES=-1"
set "PY=%~dp0..\work\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -c "" >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10 or newer from python.org, tick "Add python.exe to PATH", then start this again.
  pause
  exit /b 1
)
"%PY%" "%~dp0server.py" --open %*
if errorlevel 1 pause

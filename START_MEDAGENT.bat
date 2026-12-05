@echo off
title MedAgent
cd /d "%~dp0"
echo MedAgent - setting up and starting (first run downloads packages and MultiChain)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\setup_and_run.ps1"
echo.
echo MedAgent stopped. Press any key to close this window.
pause >nul

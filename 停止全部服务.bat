@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "E:\LocalAI\scripts\stop-all.ps1"
echo.
pause

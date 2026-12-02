@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "E:\LocalAI\scripts\start-llama-moe.ps1"
echo.
pause

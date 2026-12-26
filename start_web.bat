@echo off
chcp 65001 >nul
echo Starting smoke-alarm web server ...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\web_control.ps1" start
echo.
echo (service keeps running in background; run stop_web.bat to stop)
pause

@echo off
chcp 65001 >nul
echo Stopping smoke-alarm web server ...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\web_control.ps1" stop
echo.
pause

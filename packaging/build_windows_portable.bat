@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_windows_portable.ps1" %*
if errorlevel 1 (
    echo.
    echo FilterBench Windows portable build FAILED.
    pause
    exit /b 1
)
echo.
echo FilterBench Windows portable build SUCCEEDED. Output is in dist\release\
pause

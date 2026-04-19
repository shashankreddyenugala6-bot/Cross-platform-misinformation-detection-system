@echo off
title MisInfo Detector - Backend Server
color 0A
echo.
echo  ============================================
echo   Cross-Platform Misinformation Detector
echo  ============================================
echo.
echo  [*] Starting backend server...
echo  [*] Open your browser at: http://localhost:8000
echo.
echo  Press Ctrl+C to stop the server.
echo.

cd /d "%~dp0backend"
python server.py

echo.
echo  Server stopped. Press any key to exit.
pause >nul

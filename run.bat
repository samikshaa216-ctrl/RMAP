@echo off
title R-MAP Tactical Console Launcher
echo ========================================================
echo   R-MAP: ROBOTIC 3D SPATIAL MAPPING & HAZARD CONSOLE
echo ========================================================
echo.
echo Starting R-MAP backend server on http://localhost:8000 ...
echo Opening browser...
start http://localhost:8000
echo.
wsl bash -c "cd /mnt/c/Users/ADMIN/OneDrive/Documents/RMAP && /usr/bin/python3 -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload"
pause

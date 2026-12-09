@echo off
rem Launch the OpenArm + O6 MuJoCo viewer. Double-click this file.
cd /d E:\o6sim
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] venv not found at E:\o6sim\.venv
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\sim.py
if errorlevel 1 pause

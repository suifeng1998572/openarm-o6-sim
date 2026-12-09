@echo off
REM One-click: thumb+middle pinch the cube on the table and lift it.
REM Needs the ASCII path (MuJoCo cannot open the Chinese workspace path).
cd /d E:\o6sim
if not exist ".venv\Scripts\python.exe" (
  echo venv not found at E:\o6sim\.venv - see 如何自己验证_OpenArm_O6_仿真.md
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\watch_pinch_table.py %*
pause

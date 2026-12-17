@echo off
cd /d "%~dp0"
if exist "DualPath3D演示.exe" (
  start "" "DualPath3D演示.exe"
) else (
  python "platform\launcher.py"
)

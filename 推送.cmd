@echo off
cd /d "%~dp0"
echo ==============================================
echo   DualPath-3D  push to GitHub  (DualPath-3D-Group)
echo ==============================================
echo   First time: a browser window will open.
echo   Sign in with an account that can write to DualPath-3D-Group/DualPath-3D.
echo.
git push -u origin main
echo.
echo ==============================================
echo   If there is no error above, it succeeded.
echo   You can close this window now.
echo ==============================================
pause

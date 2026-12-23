@echo off
cd /d "%~dp0"
set "MPLCONFIGDIR=%TEMP%\pitwall-mpl"
if exist "..\..\..\work\env\Scripts\python.exe" (
  "..\..\..\work\env\Scripts\python.exe" launch.py
) else (
  python launch.py
)
if errorlevel 1 pause

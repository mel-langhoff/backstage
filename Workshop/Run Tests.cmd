@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\Documents\coding_projects\night_school\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\Documents\coding_projects\ComfyUI_windows_portable\python_embeded\python.exe"
if not exist "%PY%" (
 echo Cannot find Night School or ComfyUI Python. See README.txt.
 pause
 exit /b 1
)
"%PY%" -u test_workshop.py -v
pause
if errorlevel 1 pause

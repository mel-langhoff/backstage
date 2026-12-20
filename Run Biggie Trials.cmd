@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u faculty_trials.py 00_biggie --start
if errorlevel 1 pause

@echo off
cd /d "%~dp0.."
".venv\Scripts\python.exe" PortraitLab\run.py 00_biggie
if errorlevel 1 pause

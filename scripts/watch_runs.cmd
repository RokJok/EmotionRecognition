@echo off
rem Live progress of the fusion runs. Double-click, or run with --dir outputs\fus_f2b for another batch.
cd /d "%~dp0.."
".venv\Scripts\python.exe" scripts\watch_runs.py %*
if errorlevel 1 pause

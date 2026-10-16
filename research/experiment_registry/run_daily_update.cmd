@echo off
setlocal
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" "research\experiment_registry\update_registry.py" --registry "research\experiment_registry"

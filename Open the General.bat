@echo off
rem The setup window: checks this PC, and opens the army.
if not exist "%~dp0aoe2-agent\.venv\Scripts\pythonw.exe" (
  echo Not installed yet. Double-click "Install.bat" first.
  pause
  exit /b 1
)
start "" "%~dp0aoe2-agent\.venv\Scripts\pythonw.exe" "%~dp0setup\setup_window.py"

@echo off
rem The army window: starts the AI that plays your civilization, and stops it when closed.
rem Get into the match first, then press START in the window. F9 swaps who plays.
cd /d "%~dp0army-window"
start "" "..\aoe2-agent\.venv\Scripts\pythonw.exe" army_window.py

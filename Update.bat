@echo off
rem Fetches the newest version from GitHub. Your settings and game logs stay.
title Updating the AoE2 General
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install.ps1" -Update %* && exit /b 0 || exit /b 1

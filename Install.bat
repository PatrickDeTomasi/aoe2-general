@echo off
rem Sets everything up inside this folder. Safe to run again.
title Installing the AoE2 General
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install.ps1" %* && exit /b 0 || exit /b 1

@echo off
REM Quick launcher for development. Run from the FD6\ directory.
setlocal
cd /d "%~dp0"
python -m fd6.preflight
if errorlevel 1 exit /b %errorlevel%
python -m fd6.build_fastcore --release --if-missing
if errorlevel 1 exit /b %errorlevel%
python -m fd6
endlocal

@echo off
REM Build a single-file FD6.exe with PyInstaller.
REM Run from the FD6\ directory after `pip install -r requirements.txt`.

setlocal
cd /d "%~dp0"

python -m fd6.build_exe
if errorlevel 1 exit /b %errorlevel%

echo.
echo Built: dist\FD64FH6354221.exe
endlocal

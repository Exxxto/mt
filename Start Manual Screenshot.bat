@echo off
setlocal
cd /d "%~dp0"
set "ADB_SERIAL=127.0.0.1:16416"
set "ADB_SCREENSHOT_MODE=pull"
set "PYTHONW=%~dp0.venv-ml\Scripts\pythonw.exe"
if not exist "%PYTHONW%" (
  echo Python environment is missing: .venv-ml
  pause
  exit /b 1
)
"%~dp0.venv-ml\Scripts\python.exe" -c "import cv2" >nul 2>&1
if errorlevel 1 (
  echo OpenCV is required in .venv-ml.
  pause
  exit /b 1
)
start "Manual Merge Tactics Screenshot" "%PYTHONW%" -m tools.manual_screenshot

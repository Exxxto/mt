@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
"%PYTHON%" -c "import PIL" >nul 2>&1
if errorlevel 1 (
  set "PYTHON=%~dp0.venv-ml\Scripts\python.exe"
  set "PYTHONW=%~dp0.venv-ml\Scripts\pythonw.exe"
)
if not exist "%PYTHON%" (
  echo Python was not found in .venv or .venv-ml.
  pause
  exit /b 1
)
"%PYTHON%" -c "import PIL" >nul 2>&1
if errorlevel 1 (
  echo Pillow is required. Install it in .venv; the annotator does not change the ML environment.
  pause
  exit /b 1
)
start "Merge Tactics Annotator" "%PYTHONW%" -m tools.annotator.app

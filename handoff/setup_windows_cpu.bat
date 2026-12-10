@echo off
setlocal
cd /d "%~dp0\.."

where py >nul 2>&1
if errorlevel 1 (
  set "PYTHON=python"
) else (
  set "PYTHON=py -3"
)

%PYTHON% --version
if errorlevel 1 (
  echo Python 3.10 or newer is required. Install Python and rerun this file.
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  %PYTHON% -m venv .venv
  if errorlevel 1 exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 exit /b 1

rem Install CPU-only PyTorch to avoid pulling CUDA packages on this laptop.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo.
echo CPU environment is ready. The research assets are separate; see handoff\CODING_HARNESS_HANDOFF.md.
endlocal

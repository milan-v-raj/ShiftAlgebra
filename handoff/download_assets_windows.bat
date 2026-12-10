@echo off
setlocal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
  echo Run handoff\setup_windows_cpu.bat first, or install Python 3.10+.
  exit /b 1
)

.venv\Scripts\python.exe handoff\download_phase3c_assets.py --dataset
if errorlevel 1 (
  echo CIFAR-10-C download failed. See the error above; do not substitute an unverified mirror.
  exit /b 1
)

if exist "handoff\model_manifest.json" (
  .venv\Scripts\python.exe handoff\download_phase3c_assets.py --models --models-manifest handoff\model_manifest.json
  if errorlevel 1 exit /b 1
) else (
  echo.
  echo Dataset download is complete. No model weights were downloaded:
  echo no verified Phase-3C model bank is configured yet.
  echo Review handoff\CODING_HARNESS_HANDOFF.md and create handoff\model_manifest.json only after selecting and verifying the bank.
)
endlocal

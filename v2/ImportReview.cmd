@echo off
setlocal
cd /d "%~dp0.."
if "%~2"=="" (
 echo Usage: v2\ImportReview.cmd "review.json" "original_image_or_folder"
 pause
 exit /b 2
)
set "PY=python"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
"%PY%" -B v2\tools\feedback.py "%~f1" "%~f2"
if errorlevel 1 (
 echo Review rejected. Demo or changed images cannot be imported.
 pause
 exit /b 1
)
if not defined FL_NOSLEEP pause

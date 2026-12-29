@echo off
setlocal
cd /d "%~dp0.."
if "%~1"=="" (
 echo Drag one JPEG / PNG or an image directory onto this script.
 echo Optional second argument: percent of photos for extra inference. Default 20.
 pause
 exit /b 2
)
set "PY=python"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "TMP=%CD%\.work\tmp"
set "TEMP=%TMP%"
if not exist "%TMP%" mkdir "%TMP%"
set "PERCENT=%~2"
if not defined PERCENT set "PERCENT=20"
"%PY%" -B v2\tools\review.py --images "%~f1" --zoom "%PERCENT%"
if errorlevel 1 (
 echo Failed. Check the input, Python and Pillow.
 pause
 exit /b 1
)
echo Output saved under v2\batches. Open review-001.html in the new batch.
if not defined FL_NOSLEEP pause

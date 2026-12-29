@echo off
setlocal
cd /d "%~dp0.."
if "%~1"=="" (
 echo Drag a JPG, PNG or folder of photos onto this launcher.
 pause
 exit /b 2
)
set "PY=python"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\.work\v3\trt;%CD%\.work\deps;%CD%"
set "TMP=%CD%\.work\tmp"
if not exist "%TMP%" mkdir "%TMP%"
set "TEMP=%TMP%"
set "CUDA_CACHE_PATH=%CD%\.work\cuda"
set "TORCH_HOME=%CD%\.work\torch"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "OMP_NUM_THREADS=4"
"%PY%" -u -B v3\tools\run_batch.py "%~f1" --backend auto --percent 20
if errorlevel 1 (
 echo Cannot process this batch. Check the image names, paths and dependencies.
 if not defined FL_NOSLEEP pause
 exit /b 1
)
if not defined FL_NOSLEEP pause

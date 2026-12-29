@echo off
setlocal
cd /d "%~dp0.."
if not exist v3\bin mkdir v3\bin
if not exist .work\v3 mkdir .work\v3
pushd .work\v3
nvcc.exe -std=c++17 -O3 -arch=sm_89 --fmad=false --shared --cudart=static -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Xcompiler="/utf-8,/EHsc" ..\..\v3\src\vision.cu -o ..\..\v3\bin\vision.dll windowscodecs.lib ole32.lib
if errorlevel 1 exit /b 1
popd

@echo off
setlocal
cd /d "%~dp0"
if not defined ORT_ROOT set "ORT_ROOT=%CD%\..\.work\sdk\onnxruntime-win-x64-1.20.1"
if not exist "%ORT_ROOT%\include\onnxruntime_cxx_api.h" (
 echo Set ORT_ROOT to the extracted x64 ONNX Runtime SDK.
 exit /b 1
)
if not exist bin mkdir bin
if not exist ..\.work\v2 mkdir ..\.work\v2
cl /nologo /O2 /EHsc /std:c++17 /utf-8 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /I"%ORT_ROOT%\include" src\main.cpp /Fo..\.work\v2\main.obj /Febin\flightlens.exe /link /LIBPATH:"%ORT_ROOT%\lib" windowscodecs.lib ole32.lib onnxruntime.lib || exit /b 1
copy /y "%ORT_ROOT%\lib\onnxruntime.dll" bin\ >nul || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /utf-8 tests\geometry.cpp /Fo..\.work\v2\geometry.obj /Febin\geometry.exe || exit /b 1
bin\geometry.exe || exit /b 1
echo Native build and geometry checks passed.

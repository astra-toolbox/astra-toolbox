@echo off
setlocal

cd /D %~dp0
cd ..\..
set R=%CD%

call "%~dp0build_env.bat"

call "%B_VCVARS_PATH%" %B_WINSDK_VERSION% || goto :fail

cd /D %~dp0

msbuild astra.sln /p:Configuration=Release_CUDA /p:Platform=x64 /t:astra /maxcpucount:20 || goto :fail

cd /D %R%
cd python

IF EXIST build rd /s /q build
IF EXIST "%B_PYTHON_PATH%\lib\site-packages\astra" rd /s /q "%B_PYTHON_PATH%\lib\site-packages\astra"
IF EXIST dist rd /s /q dist

set CL=/DASTRA_CUDA /DASTRA_BUILDING_CUDA /DASTRA_PYTHON /std:c++17
set INCLUDE=%R%\include;%R%\lib\include;%B_CUDA_PATH%\include;%INCLUDE%
set DISTUTILS_USE_SDK=1
set ASTRA_CONFIG=windows_cuda
copy ..\build\msvc\bin\x64\Release_CUDA\AstraCuda64.lib astra.lib || goto :fail
copy ..\build\msvc\bin\x64\Release_CUDA\AstraCuda64.dll astra || goto :fail
"%B_PYTHON_PATH%\python" -m pip wheel --no-build-isolation --no-deps --no-cache-dir . || goto :fail

mkdir dist
move *.whl dist || goto :fail

pause
exit /b 0

:fail
echo.
echo ERROR: build failed, see the output above
pause
exit /b 1

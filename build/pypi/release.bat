@echo off
setlocal

set B_VCVARS_PATH=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
set B_WINSDK_VERSION=10.0.26100.0
set B_CUDA_PATH=%CUDA_PATH_V12_9%

set ORIGIN=%CD%
set REPOROOT=%~dp0\..\..

call "%B_VCVARS_PATH%" %B_WINSDK_VERSION% || goto :fail

cd /D "%REPOROOT%\build\msvc"
msbuild astra.sln /p:Configuration=Release_CUDA /p:Platform=x64 /t:astra /maxcpucount:20 || goto :fail

cd /D "%REPOROOT%\python"
if not exist "%REPOROOT%\build\pypi\pkgs" mkdir "%REPOROOT%\build\pypi\pkgs"

set CL=/DASTRA_CUDA /DASTRA_BUILDING_CUDA /DASTRA_PYTHON /std:c++17
set INCLUDE=%REPOROOT%\include;%REPOROOT%\lib\include;%B_CUDA_PATH%\include;%INCLUDE%
set DISTUTILS_USE_SDK=1
set ASTRA_CONFIG=windows_cuda

copy ..\build\msvc\bin\x64\Release_CUDA\AstraCuda64.lib astra.lib
copy ..\build\msvc\bin\x64\Release_CUDA\AstraCuda64.dll astra

for %%P in (
    "C:\Python311"
    "C:\Python312"
    "C:\Python313"
    "C:\Python314"
    "C:\Python315"
) do (
    if exist ".\build" rmdir /s /q ".\build"
    if exist ".\astra\*.cpp" del /q ".\astra\*.cpp"
    "%%~P\python" -m pip uninstall -y astra-toolbox
    "%%~P\python" -m pip wheel --no-build-isolation --no-deps --no-cache-dir . || goto :fail
    move "*.whl" "%REPOROOT%\build\pypi\pkgs\"
)

exit /b 0

:fail
echo.
echo ERROR: build failed, see the output above
pause
exit /b 1

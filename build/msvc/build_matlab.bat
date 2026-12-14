@echo off
setlocal

call "%~dp0build_env.bat"

call "%B_VCVARS_PATH%" %B_WINSDK_VERSION% || goto :fail

cd /D %~dp0

set MATLAB_ROOT=%B_MATLAB_PATH%

msbuild astra.sln /p:Configuration=Release_CUDA /p:Platform=x64 /maxcpucount:20 || goto :fail

pause
exit /b 0

:fail
echo.
echo ERROR: build failed, see the output above
pause
exit /b 1

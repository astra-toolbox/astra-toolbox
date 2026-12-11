@echo off

call "%~dp0build_env.bat"

call "%B_VCVARS_PATH%"

cd /D %~dp0

set MATLAB_ROOT=%B_MATLAB_PATH%

msbuild astra.sln /p:Configuration=Release_CUDA /p:Platform=x64 /maxcpucount:20

pause

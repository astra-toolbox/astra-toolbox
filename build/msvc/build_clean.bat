@echo off

call "%~dp0build_env.bat"

call "%B_VCVARS_PATH%"

cd %~dp0

msbuild astra.sln /p:Configuration=Release_CUDA /p:Platform=x64 /t:clean /maxcpucount:20

pause

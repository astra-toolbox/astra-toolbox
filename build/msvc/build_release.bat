@echo off
setlocal

cd /D %~dp0
cd ..\..

set R=%CD%

call "%~dp0build_env.bat"

cd /D %~dp0

IF EXIST release rd /s /q release

mkdir release
cd release
mkdir matlab
mkdir python313

pause

cd %R%\build\msvc\release\matlab
mkdir astra-%B_RELEASE_VERSION%
cd astra-%B_RELEASE_VERSION%
xcopy /e /i %R%\samples\matlab samples
xcopy /e /i %R%\matlab\algorithms algorithms
xcopy /e /i %R%\matlab\tools tools
copy %R%\NEWS.txt .
copy %R%\README.md .
copy %R%\COPYING COPYING.txt

copy %B_VCREDIST_PATH% .

mkdir mex
copy %R%\build\msvc\bin\x64\Release_CUDA\*.mexw64 mex || goto :fail
copy %R%\build\msvc\bin\x64\Release_CUDA\AstraCuda64.dll mex || goto :fail
copy %R%\build\msvc\bin\x64\Release_CUDA\AstraCuda64.lib mex || goto :fail
copy "%B_CUDA_PATH%\bin\cudart64_12.dll" mex || goto :fail
copy "%B_CUDA_PATH%\bin\cufft64_11.dll" mex || goto :fail

pause

rem -------------------------------------------------------------------

cd %R%\build\msvc\release\python313
mkdir astra-%B_RELEASE_VERSION%
cd astra-%B_RELEASE_VERSION%
xcopy /e /i %R%\samples\python samples
copy %R%\NEWS.txt .
copy %R%\COPYING COPYING.txt

copy %B_VCREDIST_PATH% .

copy %R%\python\dist\*.whl . || goto :fail

(
echo -----------------------------------------------------------------------
echo This file is part of the ASTRA Toolbox
echo.
echo Copyright: 2010-2024, imec Vision Lab, University of Antwerp
echo            2014-2024, CWI, Amsterdam
echo            https://visielab.uantwerpen.be/ and https://www.cwi.nl/
echo License: Open Source under GPLv3
echo Contact: astra@astra-toolbox.com
echo Website: https://www.astra-toolbox.com/
echo -----------------------------------------------------------------------
echo.
echo.
echo This directory contains pre-built Python modules for the ASTRA Toolbox.
echo.
echo It has been built with python %B_PYTHON_VERSION%, installed via Chocolatey.
echo.
echo To use it, run 'pip3 install astra_toolbox-%B_RELEASE_VERSION%-cp%B_PYTHON_TAG%cp%B_PYTHON_TAG%-win_amd64.whl'
echo.
echo Sample code can be found in the samples\ directory.
) > README.txt

pause

cd %R%\build\msvc\release
%B_PYTHON_PATH%\python -c "import shutil; shutil.make_archive('astra-toolbox-%B_RELEASE_VERSION%-matlab-win-x64', 'zip', 'matlab')"
%B_PYTHON_PATH%\python -c "import shutil; shutil.make_archive('astra-toolbox-%B_RELEASE_VERSION%-python%B_PYTHON_TAG%-win-x64', 'zip', 'python313')"

pause
exit /b 0

:fail
echo.
echo ERROR: build failed, see the output above
pause
exit /b 1

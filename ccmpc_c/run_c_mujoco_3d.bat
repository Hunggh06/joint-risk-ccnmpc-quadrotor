@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "IS_HEADLESS=0"
set "HAS_MODE=0"
set "HAS_CSV_OPT=0"
set "HAS_CSV_UNI=0"
for %%A in (%*) do (
    if /i "%%~A"=="--headless" set "IS_HEADLESS=1"
    if /i "%%~A"=="--mode" set "HAS_MODE=1"
    if /i "%%~A"=="--csv-optimized" set "HAS_CSV_OPT=1"
    if /i "%%~A"=="--csv-uniform" set "HAS_CSV_UNI=1"
)

if exist "build\ccmpc_controller.dll" goto dll_ok
echo [INFO] Chua co build\ccmpc_controller.dll, dang bien dich...
call build.bat
if errorlevel 1 (
    if "%IS_HEADLESS%"=="0" pause
    exit /b 1
)

:dll_ok
set "PY="
if not "%CCMPC_PYTHON%"=="" if exist "%CCMPC_PYTHON%" set "PY=%CCMPC_PYTHON%"
if "%PY%"=="" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if "%PY%"=="" if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%PY%"=="" (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not "%PY%"=="" goto py_ok
echo [LOI] Khong tim thay Python ^(.venv hoac python tren PATH^).
if "%IS_HEADLESS%"=="0" pause
exit /b 1

:py_ok
set "EXTRA_ARGS="
if "%HAS_MODE%"=="0" (
    set "EXTRA_ARGS=--mode both"
    if "%HAS_CSV_OPT%"=="0" call set "EXTRA_ARGS=%%EXTRA_ARGS%% --csv-optimized outputs\mujoco_c_optimized_telemetry.csv"
    if "%HAS_CSV_UNI%"=="0" call set "EXTRA_ARGS=%%EXTRA_ARGS%% --csv-uniform outputs\mujoco_c_uniform_telemetry.csv"
)

echo ============================================================================
echo   Pure C DLL ^(ccmpc_controller.dll^) + MuJoCo 3D Viewer [OPTIMIZED vs UNIFORM]
echo ============================================================================
echo - Drone OPTIMIZED ^(phan bo rui ro dong^): den xanh duong + quy dao XANH DUONG + FOV 5 mat xanh ngoc.
echo - Drone UNIFORM ^(chia deu^): Crazyflie 2 CAM-DO + den cam-do + quy dao CAM-DO + FOV 5 mat cam.
echo - Vat can: toan bo 20 vat can biet truoc tu t=0; cham do ^(neu co^) la vi pham an toan.
echo - Phim 1: bam drone OPTIMIZED  ^|  Phim 2: bam drone UNIFORM  ^|  Phim 3: bam trung diem.
echo - Phim F: bat/tat bam theo drone  ^|  Keo chuot phai de xoay/di cam tu do.
echo - Phim V: bat/tat FOV 5 mat  ^|  T: duong bay  ^|  C: bao an toan ^(OPTIMIZED^)  ^|  U: bao an toan ^(UNIFORM^).
echo - Phim Space: tam dung/tiep tuc  ^|  + / - ^(I / O^): zoom  ^|  ] / [: cam FPV.
echo.
"%PY%" scripts\view_c_mujoco_3d.py %EXTRA_ARGS% %*
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%IS_HEADLESS%"=="0" pause
exit /b %EXIT_CODE%

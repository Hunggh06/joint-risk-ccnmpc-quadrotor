@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "NO_PAUSE=0"
set "HAS_MODE=0"
set "REQ_UNIFORM=0"
set "NEXT_IS_MODE=0"
set "NEXT_IS_VAL=0"
set "PASS_ARGS="

:parse_args
if "%~1"=="" goto done_args
if "%NEXT_IS_VAL%"=="1" (
    set "NEXT_IS_VAL=0"
    goto append_arg
)
if "%NEXT_IS_MODE%"=="1" (
    set "NEXT_IS_MODE=0"
    if /i "%~1"=="uniform" set "REQ_UNIFORM=1"
    if /i "%~1"=="optimized" set "REQ_UNIFORM=0"
    goto append_arg
)
if /i "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
    shift
    goto parse_args
)
if /i "%~1"=="--mode" (
    set "HAS_MODE=1"
    set "NEXT_IS_MODE=1"
) else if /i "%~1"=="--out" (
    set "NEXT_IS_VAL=1"
) else if /i "%~1"=="--duration" (
    set "NEXT_IS_VAL=1"
) else if /i "%~1"=="optimized" (
    set "HAS_MODE=1"
    set "REQ_UNIFORM=0"
) else if /i "%~1"=="uniform" (
    set "HAS_MODE=1"
    set "REQ_UNIFORM=1"
)

:append_arg
if defined PASS_ARGS (
    set "PASS_ARGS=%PASS_ARGS% %1"
) else (
    set "PASS_ARGS=%1"
)
shift
goto parse_args

:done_args
if not exist "build\ccmpc_sim_optimized.exe" goto need_build
if not exist "build\ccmpc_sim_uniform.exe" goto need_build
goto ready_bin

:need_build
echo [INFO] Chua du file build Pure C, dang bien dich...
call build.bat
if errorlevel 1 (
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

:ready_bin
set "EXIT_CODE=0"
if "%HAS_MODE%"=="1" goto run_single

echo ============================================================================
echo   Quadrotor CC-NMPC 13-State (Pure C) - Chay cung luc OPTIMIZED va UNIFORM
echo ============================================================================
echo.
echo [1/2] Dang chay nhanh OPTIMIZED (Simultaneous Joint Risk Allocation)...
echo ----------------------------------------------------------------------------
build\ccmpc_sim_optimized.exe %PASS_ARGS%
set "OPT_RC=%ERRORLEVEL%"
echo.
echo [2/2] Dang chay nhanh UNIFORM (Fixed delta = 0.000500)...
echo ----------------------------------------------------------------------------
build\ccmpc_sim_uniform.exe %PASS_ARGS%
set "UNI_RC=%ERRORLEVEL%"
if not "%OPT_RC%"=="0" set "EXIT_CODE=%OPT_RC%"
if "%EXIT_CODE%"=="0" set "EXIT_CODE=%UNI_RC%"
goto finish

:run_single
if "%REQ_UNIFORM%"=="1" goto run_single_uniform
build\ccmpc_sim_optimized.exe %PASS_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
goto finish

:run_single_uniform
build\ccmpc_sim_uniform.exe %PASS_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
goto finish

:finish
echo.
if "%NO_PAUSE%"=="0" pause
exit /b %EXIT_CODE%

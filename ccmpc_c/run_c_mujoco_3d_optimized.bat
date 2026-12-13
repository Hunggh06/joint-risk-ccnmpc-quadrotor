@echo off
call "%~dp0run_c_mujoco_3d.bat" --mode optimized --csv outputs\mujoco_c_optimized_telemetry.csv %*
exit /b %ERRORLEVEL%

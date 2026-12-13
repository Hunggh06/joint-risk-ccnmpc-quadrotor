@echo off
call "%~dp0run_c_mujoco_3d.bat" --scenario narrow --duration 45.0 --mode optimized --csv outputs\mujoco_c_narrow_optimized_telemetry.csv %*
exit /b %ERRORLEVEL%

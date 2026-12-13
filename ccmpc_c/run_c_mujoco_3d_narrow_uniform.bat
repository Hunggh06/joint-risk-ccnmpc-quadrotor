@echo off
call "%~dp0run_c_mujoco_3d.bat" --scenario narrow --duration 45.0 --mode uniform --csv outputs\mujoco_c_narrow_uniform_telemetry.csv %*
exit /b %ERRORLEVEL%

@echo off
call "%~dp0run_c_mujoco_3d.bat" --mode uniform --csv outputs\mujoco_c_uniform_telemetry.csv %*
exit /b %ERRORLEVEL%

@echo off
call "%~dp0run_c_mujoco_3d.bat" --scenario narrow --duration 45.0 --mode both --csv-optimized outputs\mujoco_c_narrow_optimized_telemetry.csv --csv-uniform outputs\mujoco_c_narrow_uniform_telemetry.csv %*
exit /b %ERRORLEVEL%

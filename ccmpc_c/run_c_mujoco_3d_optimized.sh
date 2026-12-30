#!/usr/bin/env bash
exec "$(dirname "$0")/run_c_mujoco_3d.sh" --mode optimized --csv outputs/mujoco_c_optimized_telemetry.csv "$@"

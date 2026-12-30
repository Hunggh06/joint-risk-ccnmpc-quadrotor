#!/usr/bin/env bash
exec "$(dirname "$0")/run_c_mujoco_3d.sh" --mode uniform --csv outputs/mujoco_c_uniform_telemetry.csv "$@"

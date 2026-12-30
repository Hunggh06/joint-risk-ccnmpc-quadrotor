#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

HAS_MODE=0
HAS_CSV_OPT=0
HAS_CSV_UNI=0
for arg in "$@"; do
    case "${arg,,}" in
        --mode) HAS_MODE=1 ;;
        --csv-optimized) HAS_CSV_OPT=1 ;;
        --csv-uniform) HAS_CSV_UNI=1 ;;
    esac
done

if [[ ! -f "build/libccmpc_controller.so" && ! -f "build/libccmpc_controller.dylib" && ! -f "build/ccmpc_controller.so" ]]; then
    echo "[INFO] Building shared library..."
    make || exit 1
fi

PY=""
if [[ -n "${CCMPC_PYTHON:-}" && -x "${CCMPC_PYTHON}" ]]; then
    PY="${CCMPC_PYTHON}"
elif [[ -x "../.venv/bin/python" ]]; then
    PY="../.venv/bin/python"
elif [[ -x ".venv/bin/python" ]]; then
    PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
elif command -v python >/dev/null 2>&1; then
    PY="python"
else
    echo "[ERROR] Python interpreter not found." >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ "$HAS_MODE" -eq 0 ]]; then
    EXTRA_ARGS+=(--mode both)
    [[ "$HAS_CSV_OPT" -eq 0 ]] && EXTRA_ARGS+=(--csv-optimized outputs/mujoco_c_optimized_telemetry.csv)
    [[ "$HAS_CSV_UNI" -eq 0 ]] && EXTRA_ARGS+=(--csv-uniform outputs/mujoco_c_uniform_telemetry.csv)
fi

mkdir -p outputs
"$PY" scripts/view_c_mujoco_3d.py "${EXTRA_ARGS[@]}" "$@"
exit $?

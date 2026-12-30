#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

HAS_MODE=0
REQ_UNIFORM=0
NEXT_IS_MODE=0
NEXT_IS_VAL=0
PASS_ARGS=()

for arg in "$@"; do
    if [[ "$NEXT_IS_VAL" -eq 1 ]]; then
        NEXT_IS_VAL=0
        PASS_ARGS+=("$arg")
        continue
    fi
    if [[ "$NEXT_IS_MODE" -eq 1 ]]; then
        NEXT_IS_MODE=0
        shopt -s nocasematch
        [[ "$arg" == "uniform" ]] && REQ_UNIFORM=1
        [[ "$arg" == "optimized" ]] && REQ_UNIFORM=0
        shopt -u nocasematch
        PASS_ARGS+=("$arg")
        continue
    fi
    if [[ "${arg,,}" == "--no-pause" ]]; then
        continue
    elif [[ "${arg,,}" == "--mode" ]]; then
        HAS_MODE=1
        NEXT_IS_MODE=1
        PASS_ARGS+=("$arg")
    elif [[ "${arg,,}" == "--out" || "${arg,,}" == "--duration" ]]; then
        NEXT_IS_VAL=1
        PASS_ARGS+=("$arg")
    elif [[ "${arg,,}" == "optimized" ]]; then
        HAS_MODE=1
        REQ_UNIFORM=0
        PASS_ARGS+=("$arg")
    elif [[ "${arg,,}" == "uniform" ]]; then
        HAS_MODE=1
        REQ_UNIFORM=1
        PASS_ARGS+=("$arg")
    else
        PASS_ARGS+=("$arg")
    fi
done

if [[ ! -x "build/ccmpc_sim_optimized" || ! -x "build/ccmpc_sim_uniform" ]]; then
    echo "[INFO] Building Pure-C targets..."
    make || exit 1
fi

if [[ "$HAS_MODE" -eq 1 ]]; then
    if [[ "$REQ_UNIFORM" -eq 1 ]]; then
        ./build/ccmpc_sim_uniform "${PASS_ARGS[@]}"
        exit $?
    else
        ./build/ccmpc_sim_optimized "${PASS_ARGS[@]}"
        exit $?
    fi
fi

echo "============================================================================"
echo "  Quadrotor CC-NMPC 13-State (Pure C) - Running OPTIMIZED and UNIFORM"
echo "============================================================================"
echo
echo "[1/2] Running OPTIMIZED (Simultaneous Joint Risk Allocation)..."
echo "----------------------------------------------------------------------------"
./build/ccmpc_sim_optimized "${PASS_ARGS[@]}"
OPT_RC=$?
echo
echo "[2/2] Running UNIFORM (Fixed delta = 0.000500)..."
echo "----------------------------------------------------------------------------"
./build/ccmpc_sim_uniform "${PASS_ARGS[@]}"
UNI_RC=$?
if [[ "$OPT_RC" -ne 0 ]]; then
    exit "$OPT_RC"
fi
exit "$UNI_RC"

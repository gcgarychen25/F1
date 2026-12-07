#!/usr/bin/env bash
# Per-rank wrapper invoked by `torchrun --no-python` inside the container.
# Wraps ONLY ranks listed in MAGI2_NSYS_RANKS (default: 0) with Nsight Systems
# using cudaProfilerApi range capture (2 representative steps), while all other
# ranks execute python directly with zero profiling overhead.
set -euo pipefail

RANK_VAL="${RANK:-0}"
ENABLE_NSYS="${ENABLE_NSYS:-0}"
NSYS_RANKS="${MAGI2_NSYS_RANKS:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$PSCRATCH/f1/outputs/default}"
JOB_TAG="${SLURM_JOB_ID:-local}"

HOST_NSYS="/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2/Nsight_Systems/bin/nsys"
CONTAINER_NSYS="/usr/local/cuda/bin/nsys"

should_profile=0
if [[ "$ENABLE_NSYS" == "1" ]]; then
    IFS=',' read -ra _ranks <<< "$NSYS_RANKS"
    for r in "${_ranks[@]}"; do
        if [[ "${r// /}" == "$RANK_VAL" ]]; then
            should_profile=1
            break
        fi
    done
fi

if [[ "$should_profile" == "1" ]]; then
    if [[ -x "$HOST_NSYS" ]]; then
        NSYS_BIN="$HOST_NSYS"
    elif [[ -x "$CONTAINER_NSYS" ]]; then
        NSYS_BIN="$CONTAINER_NSYS"
    else
        NSYS_BIN="$(command -v nsys || true)"
    fi

    if [[ -z "$NSYS_BIN" ]]; then
        echo "[nsys_rank_exec][rank $RANK_VAL] WARNING: nsys binary not found; running without nsys" >&2
        exec "$@"
    fi

    mkdir -p "$OUTPUT_DIR"
    OUT_PREFIX="${OUTPUT_DIR}/nsys_job${JOB_TAG}_rank${RANK_VAL}"
    echo "[nsys_rank_exec][rank $RANK_VAL] Profiling with $NSYS_BIN -> ${OUT_PREFIX}.nsys-rep" >&2
    export MAGI2_NSYS_CAPTURE=1
    exec "$NSYS_BIN" profile \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --trace=cuda,nvtx,osrt \
        --cuda-memory-usage=true \
        --force-overwrite=true \
        --stats=true \
        -o "$OUT_PREFIX" \
        "$@"
fi

exec "$@"

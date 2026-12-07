#!/usr/bin/env bash
# Fast 2-node (8x A100-80GB) Stage 0.5 Amdahl Wall Benchmark & Parity Verification (~3-4 min).
# Auto-requests a bounded 12-min interactive allocation so it tears down cleanly.
set -euo pipefail

BASE_DIR="$PSCRATCH/f1"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    WALLTIME="${WALLTIME:-00:12:00}"
    echo "[bench05] Requesting 2x hbm80g interactive allocation (-t ${WALLTIME})..."
    exec salloc \
        --account="${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT}" \
        --qos=interactive \
        --constraint="gpu&hbm80g" \
        --nodes=2 \
        --ntasks-per-node=1 \
        --cpus-per-task=128 \
        --gpus-per-node=4 \
        --time="$WALLTIME" \
        bash "$0" "$@"
fi

export BASE_DIR
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29500 + (SLURM_JOB_ID % 1000)))"
export OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/outputs/stage05_amdahl_bench_${SLURM_JOB_ID}}"
LOG_FILE="${BASE_DIR}/logs/f1-bench05-${SLURM_JOB_ID}.log"
mkdir -p "${BASE_DIR}/logs" "$OUTPUT_DIR" "${BASE_DIR}/cache"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] F1 Stage 0.5 Benchmark Job=${SLURM_JOB_ID} Nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')" | tee "$LOG_FILE"

srun --nodes="$SLURM_JOB_NUM_NODES" \
     --ntasks-per-node=1 \
     --cpus-per-task=128 \
     --gpus-per-node=4 \
     --cpu-bind=none \
     --label \
     bash -euo pipefail -c '
        GLOO_IFNAME="$(ip -o -4 addr show 2>/dev/null | awk '\''$2 ~ /^hsn/ {print $2; exit}'\'')"
        GLOO_IFNAME="${GLOO_IFNAME:-hsn0}"
        DEV_ARGS=()
        for dev in /dev/cxi* /dev/xpmem /dev/ss0; do
            [[ -e "$dev" ]] && DEV_ARGS+=(--device "$dev")
        done
        podman-hpc run --rm \
            --gpu \
            --nccl-cu13 \
            --net=host \
            --ipc=host \
            "${DEV_ARGS[@]}" \
            -v "${BASE_DIR}:${BASE_DIR}" \
            -w "${BASE_DIR}/MAGI-2-preview" \
            -e SLURM_JOB_ID="${SLURM_JOB_ID}" \
            -e SLURM_NODEID="${SLURM_NODEID}" \
            -e SLURM_JOB_NUM_NODES="${SLURM_JOB_NUM_NODES}" \
            -e MASTER_ADDR="${MASTER_ADDR}" \
            -e MASTER_PORT="${MASTER_PORT}" \
            -e BASE_DIR="${BASE_DIR}" \
            -e OUTPUT_DIR="${OUTPUT_DIR}" \
            -e F1_CACHE_DIR="${BASE_DIR}/cache" \
            -e NCCL_ALGO="^NVLS" \
            -e NCCL_DEBUG=WARN \
            -e NCCL_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e NCCL_NET_GDR_LEVEL=0 \
            -e GLOO_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e HF_HUB_OFFLINE=1 \
            -e TOKENIZERS_PARALLELISM=false \
            docker.io/sandai/magi-2-preview:latest \
            bash -euo pipefail -c '\''
                export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/udiImage/modules/nccl-plugin/lib:/opt/udiImage/modules/nccl-plugin/deps/lib:/usr/lib64}:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                export PYTHONPATH="${BASE_DIR}/py_overlay_venv/lib/python3.12/site-packages:${BASE_DIR}/MAGI-2-preview:${BASE_DIR}/scripts:${PYTHONPATH:-}"
                exec torchrun \
                    --nnodes="${SLURM_JOB_NUM_NODES}" \
                    --nproc_per_node=4 \
                    --node_rank="${SLURM_NODEID}" \
                    --rdzv_backend=c10d \
                    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
                    --rdzv_id="f1_bench05_${SLURM_JOB_ID}" \
                    "${BASE_DIR}/scripts/bench_stage05_amdahl.py"
            '\''
     ' 2>&1 | tee -a "$LOG_FILE"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] F1 Stage 0.5 Benchmark complete. Outputs: ${OUTPUT_DIR}" | tee -a "$LOG_FILE"
ls -lh "$OUTPUT_DIR" | tee -a "$LOG_FILE"

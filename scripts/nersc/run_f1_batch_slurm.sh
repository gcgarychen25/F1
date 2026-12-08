#!/usr/bin/env bash
# Generic 2-node (8x A100-80GB) Stage-Disaggregated F1 Batch Runner for sbatch OR salloc.
#
# Usage (sbatch):
#   sbatch --job-name=f1-t4a-p1 --time=02:00:00 \
#     --export=ALL,PROMPTS_JSON=$PSCRATCH/f1/prompts/f1_probe4.json,OUTPUT_ROOT=$PSCRATCH/f1/outputs/w1_t4a,ARMS_JSON=$PSCRATCH/f1/scripts/arms_w1_t4a_part1.json,EXTRA_ARGS="--save-latents" \
#     $PSCRATCH/f1/scripts/run_f1_batch_slurm.sh
#
# Usage (interactive salloc):
#   salloc -A "${SBATCH_ACCOUNT:-<NERSC_ACCOUNT>}" -q interactive -C "gpu&hbm80g" -N 2 --ntasks-per-node=1 --cpus-per-task=128 --gpus-per-node=4 -t 02:00:00 \
#     env PROMPTS_JSON=... OUTPUT_ROOT=... ARMS_JSON=... EXTRA_ARGS="--save-latents" \
#     bash $PSCRATCH/f1/scripts/run_f1_batch_slurm.sh
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=$PSCRATCH/f1/logs/f1-batch-%x-%j.log

set -euo pipefail

BASE_DIR="${BASE_DIR:-$PSCRATCH/f1}"
PROMPTS_JSON="${PROMPTS_JSON:?Must set PROMPTS_JSON}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Must set OUTPUT_ROOT}"
ARMS_JSON="${ARMS_JSON:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SAVE_LATENTS="${SAVE_LATENTS:-0}"
SKIP_REFINER="${SKIP_REFINER:-0}"
if [[ "${SAVE_LATENTS}" == "1" && "${EXTRA_ARGS}" != *"--save-latents"* ]]; then
    EXTRA_ARGS="${EXTRA_ARGS} --save-latents"
fi
if [[ "${SKIP_REFINER}" == "1" && "${EXTRA_ARGS}" != *"--skip-refiner"* ]]; then
    EXTRA_ARGS="${EXTRA_ARGS} --skip-refiner"
fi

export BASE_DIR PROMPTS_JSON OUTPUT_ROOT ARMS_JSON EXTRA_ARGS SAVE_LATENTS SKIP_REFINER
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29500 + (SLURM_JOB_ID % 1000)))"

mkdir -p "${BASE_DIR}/logs" "$OUTPUT_ROOT" "${BASE_DIR}/cache/text_embs_skip2"

echo "============================================================================"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] F1 Batch Job=${SLURM_JOB_ID} Name=${SLURM_JOB_NAME:-interactive}"
echo "  Nodes (${SLURM_JOB_NUM_NODES}): $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
echo "  PROMPTS_JSON=${PROMPTS_JSON}"
echo "  OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "  ARMS_JSON=${ARMS_JSON}"
echo "  EXTRA_ARGS=${EXTRA_ARGS}"
echo "============================================================================"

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
        # Background 1 Hz GPU telemetry per node
        TELEM="${OUTPUT_ROOT}/gpu_telemetry_job${SLURM_JOB_ID}_node${SLURM_NODEID}.csv"
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
            --format=csv,nounits -l 1 > "$TELEM" &
        SMI_PID=$!
        trap '\''kill "$SMI_PID" 2>/dev/null || true'\'' EXIT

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
            -e MAGI2_REPO_DIR="${BASE_DIR}/MAGI-2-preview" \
            -e MAGI2_CKPT_ROOT="${BASE_DIR}/ckpt" \
            -e MAGI2_DISABLE_MAGI_COMPILE=1 \
            -e F1_CACHE_DIR="${BASE_DIR}/cache" \
            -e TORCH_HOME="${BASE_DIR}/cache/torch_hub" \
            -e PROMPTS_JSON="${PROMPTS_JSON}" \
            -e OUTPUT_ROOT="${OUTPUT_ROOT}" \
            -e ARMS_JSON="${ARMS_JSON}" \
            -e EXTRA_ARGS="${EXTRA_ARGS}" \
            -e NCCL_ALGO="^NVLS" \
            -e NCCL_DEBUG=WARN \
            -e NCCL_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e NCCL_NET_GDR_LEVEL=0 \
            -e GLOO_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
            -e PYTORCH_ALLOC_CONF=expandable_segments:True \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e MAGI_COMPILE_CACHE_ROOT_DIR="/tmp/magi_compiler_cache_${SLURM_JOB_ID}" \
            -e MAGI_ATTENTION_WORKSPACE_BASE="/tmp/magi_attention_${SLURM_JOB_ID}" \
            -e OMP_NUM_THREADS=16 \
            -e HF_HUB_OFFLINE=1 \
            -e TOKENIZERS_PARALLELISM=false \
            docker.io/sandai/magi-2-preview:latest \
            bash -euo pipefail -c '\''
                export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/udiImage/modules/nccl-plugin/lib:/opt/udiImage/modules/nccl-plugin/deps/lib:/usr/lib64}:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                export PYTHONPATH="${BASE_DIR}/py_overlay_venv/lib/python3.12/site-packages:${BASE_DIR}/MAGI-2-preview:${BASE_DIR}/scripts:${BASE_DIR}:${PYTHONPATH:-}"
                mkdir -p "${MAGI_COMPILE_CACHE_ROOT_DIR}" "${MAGI_ATTENTION_WORKSPACE_BASE}"
                ARGS=(--prompts-json "${PROMPTS_JSON}" --output-root "${OUTPUT_ROOT}")
                if [[ -n "${ARMS_JSON}" ]]; then
                    ARGS+=(--arms-json "${ARMS_JSON}")
                fi
                if [[ -n "${EXTRA_ARGS}" ]]; then
                    # shellcheck disable=SC2206
                    ARGS+=(${EXTRA_ARGS})
                fi
                exec torchrun \
                    --nnodes="${SLURM_JOB_NUM_NODES}" \
                    --nproc_per_node=4 \
                    --node_rank="${SLURM_NODEID}" \
                    --rdzv_backend=c10d \
                    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
                    --rdzv_id="f1_batch_${SLURM_JOB_ID}" \
                    "${BASE_DIR}/scripts/run_f1_batch.py" "${ARGS[@]}"
            '\''
     '

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] F1 Batch Job=${SLURM_JOB_ID} complete."

#!/usr/bin/env bash
# Per-node launcher invoked via `srun --nodes=2 --ntasks-per-node=1 --gpus-per-node=4`.
# Launches one podman-hpc container per node with CUDA 13 Slingshot NCCL (`--nccl-cu13`),
# preserves CUDA 13 + PyTorch LD_LIBRARY_PATH, and runs 4 local ranks via `torchrun`
# (total world_size = 8 across 2 nodes x 4 A100-80GB GPUs).
set -euo pipefail

BASE_DIR="${BASE_DIR:-$PSCRATCH/f1}"
REPO_DIR="${MAGI2_REPO_DIR:-${BASE_DIR}/MAGI-2-preview}"
SCRIPTS_DIR="${BASE_DIR}/scripts"
CKPT_ROOT="${MAGI2_CKPT_ROOT:-${BASE_DIR}/ckpt}"
IMAGE="${IMAGE:-docker.io/sandai/magi-2-preview:latest}"
PODMAN_NCCL_FLAG="${PODMAN_NCCL_FLAG:---nccl-cu13}"

RESOLUTION="${RESOLUTION:-1080p}"
SECONDS_PER_VIDEO="${SECONDS_PER_VIDEO:-10.0}"
SEED="${SEED:-42}"
OUTPUT_WIDTH="${OUTPUT_WIDTH:-1920}"
OUTPUT_HEIGHT="${OUTPUT_HEIGHT:-1080}"
SAMPLES="${SAMPLES:-${BASE_DIR}/prompts/samples_forbidden_city.json}"
PROMPT_FILE="${PROMPT_FILE:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/outputs/baseline_${SLURM_JOB_ID:-manual}}"

MASTER_ADDR="${MASTER_ADDR:?Must set MASTER_ADDR}"
MASTER_PORT="${MASTER_PORT:-29500}"
NNODES="${SLURM_JOB_NUM_NODES:-2}"
NODE_RANK="${SLURM_NODEID:-0}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"

ENABLE_NSYS="${ENABLE_NSYS:-0}"
MAGI2_NSYS_STAGE="${MAGI2_NSYS_STAGE:-base_dit}"
MAGI2_NSYS_STEPS="${MAGI2_NSYS_STEPS:-3,4}"
MAGI2_NSYS_REFINER_STEPS="${MAGI2_NSYS_REFINER_STEPS:-2,3}"
MAGI2_NSYS_RANKS="${MAGI2_NSYS_RANKS:-0}"

MAGI2_TEXT_ENC_OFFLOAD_MODE="${MAGI2_TEXT_ENC_OFFLOAD_MODE:-roundtrip}"
MAGI2_PREVIEW_OFFLOAD_MODE="${MAGI2_PREVIEW_OFFLOAD_MODE:-roundtrip}"
MAGI2_REFINER_OFFLOAD_MODE="${MAGI2_REFINER_OFFLOAD_MODE:-roundtrip}"
MAGI2_VAE_OFFLOAD_MODE="${MAGI2_VAE_OFFLOAD_MODE:-gpu}"
MAGI2_LOW_HOST_RAM="${MAGI2_LOW_HOST_RAM:-1}"
MAGI2_DETERMINISTIC="${MAGI2_DETERMINISTIC:-0}"
MAGI2_NUM_INFERENCE_STEPS="${MAGI2_NUM_INFERENCE_STEPS:-}"
MAGI2_REFINER_STEPS="${MAGI2_REFINER_STEPS:-}"
NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
MOUNT_CXI_DEVICES="${MOUNT_CXI_DEVICES:-1}"

mkdir -p "$OUTPUT_DIR"

# Resolve exact HSN interface name for Gloo/c10d rendezvous (e.g., hsn0)
GLOO_IFNAME="${GLOO_SOCKET_IFNAME:-$(ip -o -4 addr show 2>/dev/null | awk '$2 ~ /^hsn/ {print $2; exit}')}"
GLOO_IFNAME="${GLOO_IFNAME:-hsn0}"

echo "[$(date -u +%H:%M:%SZ)] Node ${NODE_RANK}/${NNODES} ($(hostname)) | MASTER=${MASTER_ADDR}:${MASTER_PORT} | GLOO_IF=${GLOO_IFNAME} | IMAGE=${IMAGE}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
free -h

# Background 1 Hz GPU telemetry per node
TELEM_FILE="${OUTPUT_DIR}/gpu_telemetry_job${SLURM_JOB_ID:-local}_node${NODE_RANK}.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
    --format=csv,nounits -l 1 > "$TELEM_FILE" &
SMI_PID=$!
trap 'kill "$SMI_PID" 2>/dev/null || true' EXIT

# Pass host Slingshot CXI / XPMEM devices into container if present on compute node
DEV_ARGS=()
if [[ "$MOUNT_CXI_DEVICES" == "1" ]]; then
    for dev in /dev/cxi* /dev/xpmem /dev/ss0; do
        if [[ -e "$dev" ]]; then
            DEV_ARGS+=(--device "$dev")
        fi
    done
fi

# Mount host HPC SDK (Nsight Systems 2026.2.1) read-only if present
NSYS_MOUNT=()
if [[ -d /opt/nvidia/hpc_sdk ]]; then
    NSYS_MOUNT=(-v /opt/nvidia/hpc_sdk:/opt/nvidia/hpc_sdk:ro)
fi

# Build MAGI-2 CLI args
CLI_ARGS=(
    --resolution "$RESOLUTION"
    --seconds "$SECONDS_PER_VIDEO"
    --seed "$SEED"
    --output-width "$OUTPUT_WIDTH"
    --output-height "$OUTPUT_HEIGHT"
    --output "$OUTPUT_DIR"
)
if [[ -n "$PROMPT_FILE" ]]; then
    CLI_ARGS+=(--prompt-file "$PROMPT_FILE")
else
    CLI_ARGS+=(--samples "$SAMPLES")
fi
if [[ -n "$MAGI2_NUM_INFERENCE_STEPS" ]]; then
    CLI_ARGS+=(--num-inference-steps "$MAGI2_NUM_INFERENCE_STEPS")
fi
if [[ -n "$MAGI2_REFINER_STEPS" ]]; then
    CLI_ARGS+=(--refiner-num-inference-steps "$MAGI2_REFINER_STEPS")
fi
if [[ "$MAGI2_DETERMINISTIC" == "1" ]]; then
    CLI_ARGS+=(--deterministic)
fi

# Pass all CLI args safely into container shell
podman-hpc run --rm \
    --gpu \
    "$PODMAN_NCCL_FLAG" \
    --net=host \
    --ipc=host \
    "${DEV_ARGS[@]}" \
    "${NSYS_MOUNT[@]}" \
    -v "${BASE_DIR}:${BASE_DIR}" \
    -w "${REPO_DIR}" \
    -e SLURM_JOB_ID="${SLURM_JOB_ID:-local}" \
    -e SLURM_NODEID="$NODE_RANK" \
    -e SLURM_JOB_NUM_NODES="$NNODES" \
    -e MASTER_ADDR="$MASTER_ADDR" \
    -e MASTER_PORT="$MASTER_PORT" \
    -e GPUS_PER_NODE="$GPUS_PER_NODE" \
    -e BASE_DIR="$BASE_DIR" \
    -e MAGI2_REPO_DIR="$REPO_DIR" \
    -e MAGI2_CKPT_ROOT="$CKPT_ROOT" \
    -e MAGI2_TEXT_ENC_OFFLOAD_MODE="$MAGI2_TEXT_ENC_OFFLOAD_MODE" \
    -e MAGI2_PREVIEW_OFFLOAD_MODE="$MAGI2_PREVIEW_OFFLOAD_MODE" \
    -e MAGI2_REFINER_OFFLOAD_MODE="$MAGI2_REFINER_OFFLOAD_MODE" \
    -e MAGI2_VAE_OFFLOAD_MODE="$MAGI2_VAE_OFFLOAD_MODE" \
    -e MAGI2_LOW_HOST_RAM="$MAGI2_LOW_HOST_RAM" \
    -e MAGI2_SM80_PATCH="${MAGI2_SM80_PATCH:-${SCRIPTS_DIR}/sm80_patch.py}" \
    -e MAGI2_DISABLE_SM80_PATCH="${MAGI2_DISABLE_SM80_PATCH:-0}" \
    -e F1_STAGE14_PATCH="${F1_STAGE14_PATCH:-${SCRIPTS_DIR}/stage14_fast_patch.py}" \
    -e F1_DISABLE_STAGE14_PATCH="${F1_DISABLE_STAGE14_PATCH:-0}" \
    -e F1_ENABLE_FLA="${F1_ENABLE_FLA:-1}" \
    -e F1_CACHE_NULL_EMB="${F1_CACHE_NULL_EMB:-1}" \
    -e F1_CACHE_DIR="${F1_CACHE_DIR:-${BASE_DIR}/cache}" \
    -e F1_TURBO_VAE_EAGER="${F1_TURBO_VAE_EAGER:-1}" \
    -e F1_TURBO_VAE_PARALLEL="${F1_TURBO_VAE_PARALLEL:-1}" \
    -e MAGI2_DISABLE_MAGI_COMPILE="${MAGI2_DISABLE_MAGI_COMPILE:-1}" \
    -e MAGI2_DETERMINISTIC="$MAGI2_DETERMINISTIC" \
    -e MAGI2_PROFILE_OUT="${MAGI2_PROFILE_OUT:-}" \
    -e MAGI2_PROFILE_ALL_RANKS="${MAGI2_PROFILE_ALL_RANKS:-0}" \
    -e ENABLE_NSYS="$ENABLE_NSYS" \
    -e MAGI2_NSYS_CAPTURE="$ENABLE_NSYS" \
    -e MAGI2_NSYS_STAGE="$MAGI2_NSYS_STAGE" \
    -e MAGI2_NSYS_STEPS="$MAGI2_NSYS_STEPS" \
    -e MAGI2_NSYS_REFINER_STEPS="$MAGI2_NSYS_REFINER_STEPS" \
    -e MAGI2_NSYS_RANKS="$MAGI2_NSYS_RANKS" \
    -e OUTPUT_DIR="$OUTPUT_DIR" \
    -e NCCL_ALGO="^NVLS" \
    -e NCCL_DEBUG="$NCCL_DEBUG" \
    -e NCCL_SOCKET_IFNAME="$GLOO_IFNAME" \
    -e NCCL_NET_GDR_LEVEL=0 \
    -e GLOO_SOCKET_IFNAME="$GLOO_IFNAME" \
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e MAGI_COMPILE_CACHE_ROOT_DIR="${MAGI_COMPILE_CACHE_ROOT_DIR:-/tmp/magi_compiler_cache}" \
    -e MAGI_ATTENTION_WORKSPACE_BASE="${MAGI_ATTENTION_WORKSPACE_BASE:-/tmp/magi_attention}" \
    -e OMP_NUM_THREADS="$OMP_NUM_THREADS" \
    -e HF_HUB_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    "$IMAGE" \
    bash -euo pipefail -c '
        # Restore CUDA 13 + PyTorch libs overwritten by podman-hpc --nccl-cu13
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/udiImage/modules/nccl-plugin/lib:/opt/udiImage/modules/nccl-plugin/deps/lib:/usr/lib64}:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
        export PYTHONPATH="${BASE_DIR}/py_overlay_venv/lib/python3.12/site-packages:${MAGI2_REPO_DIR}:${BASE_DIR}/scripts:${PYTHONPATH:-}"
        mkdir -p "${MAGI_COMPILE_CACHE_ROOT_DIR}" "${MAGI_ATTENTION_WORKSPACE_BASE}"

        if [[ "${SLURM_NODEID}" == "0" ]]; then
            echo "[container][node 0] LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
            echo "[container][node 0] NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-unset} NCCL_ALGO=${NCCL_ALGO} FI_CXI_DISABLE_HOST_REGISTER=${FI_CXI_DISABLE_HOST_REGISTER:-unset}"
            ls -la /dev/cxi* 2>/dev/null || echo "[container][node 0] Note: /dev/cxi* not present in /dev"
        fi

        if [[ "${ENABLE_NSYS}" == "1" ]]; then
            exec torchrun \
                --nnodes="${SLURM_JOB_NUM_NODES}" \
                --nproc_per_node="${GPUS_PER_NODE}" \
                --node_rank="${SLURM_NODEID}" \
                --rdzv_backend=c10d \
                --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
                --rdzv_id="f1_${SLURM_JOB_ID}" \
                --no-python \
                "${BASE_DIR}/scripts/nsys_rank_exec.sh" \
                python3 -u "${BASE_DIR}/scripts/profile_wrapper.py" "$@"
        else
            exec torchrun \
                --nnodes="${SLURM_JOB_NUM_NODES}" \
                --nproc_per_node="${GPUS_PER_NODE}" \
                --node_rank="${SLURM_NODEID}" \
                --rdzv_backend=c10d \
                --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
                --rdzv_id="f1_${SLURM_JOB_ID}" \
                "${BASE_DIR}/scripts/profile_wrapper.py" "$@"
        fi
    ' _ "${CLI_ARGS[@]}"

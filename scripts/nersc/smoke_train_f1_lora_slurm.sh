#!/usr/bin/env bash
# 2-node (8x A100-80GB) Live Shared-Base Dual-LoRA Training Smoke & Overfit Gate (W1-T6 / W2-T1).
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --job-name=f1-lora-smoke
#SBATCH --output=$PSCRATCH/f1/logs/f1-lora-smoke-%j.log

set -euo pipefail

BASE_DIR="${BASE_DIR:-$PSCRATCH/f1}"
LATENT_PT="${LATENT_PT:?Must set LATENT_PT}"
EMB_PT="${EMB_PT:?Must set EMB_PT}"
NULL_EMB_PT="${NULL_EMB_PT:?Must set NULL_EMB_PT}"
OUT_JSON="${OUT_JSON:-${BASE_DIR}/outputs/w1_t6_smoke/smoke_train_report_${SLURM_JOB_ID:-local}.json}"
ODE_STEPS="${ODE_STEPS:-6}"
LORA_RANK="${LORA_RANK:-128}"
SPARSE_MODE="${SPARSE_MODE:-none}"

export BASE_DIR LATENT_PT EMB_PT NULL_EMB_PT OUT_JSON ODE_STEPS LORA_RANK SPARSE_MODE
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29600 + (SLURM_JOB_ID % 1000)))"

mkdir -p "${BASE_DIR}/logs" "$(dirname "$OUT_JSON")"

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
        TELEM="$(dirname "${OUT_JSON}")/gpu_telemetry_job${SLURM_JOB_ID}_node${SLURM_NODEID}.csv"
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
            -e MAGI2_MHC_BACKEND=torch \
            -e MAGI2_DISABLE_MAGI_COMPILE=1 \
            -e LATENT_PT="${LATENT_PT}" \
            -e EMB_PT="${EMB_PT}" \
            -e NULL_EMB_PT="${NULL_EMB_PT}" \
            -e OUT_JSON="${OUT_JSON}" \
            -e ODE_STEPS="${ODE_STEPS}" \
            -e LORA_RANK="${LORA_RANK}" \
            -e SPARSE_MODE="${SPARSE_MODE}" \
            -e NCCL_ALGO="^NVLS" \
            -e NCCL_DEBUG=WARN \
            -e NCCL_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e NCCL_NET_GDR_LEVEL=0 \
            -e GLOO_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
            -e PYTORCH_ALLOC_CONF=expandable_segments:True \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e OMP_NUM_THREADS=16 \
            -e HF_HUB_OFFLINE=1 \
            docker.io/sandai/magi-2-preview:latest \
            bash -euo pipefail -c '\''
                export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/udiImage/modules/nccl-plugin/lib:/opt/udiImage/modules/nccl-plugin/deps/lib:/usr/lib64}:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                export PYTHONPATH="${BASE_DIR}/py_overlay_venv/lib/python3.12/site-packages:${BASE_DIR}/MAGI-2-preview:${BASE_DIR}/scripts:${BASE_DIR}:${PYTHONPATH:-}"
                exec torchrun \
                    --nnodes="${SLURM_JOB_NUM_NODES}" \
                    --nproc_per_node=4 \
                    --node_rank="${SLURM_NODEID}" \
                    --rdzv_backend=c10d \
                    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
                    --rdzv_id="f1_lora_smoke_${SLURM_JOB_ID}" \
                    "${BASE_DIR}/scripts/smoke_train_f1_lora.py" \
                    --latent-pt "${LATENT_PT}" \
                    --emb-pt "${EMB_PT}" \
                    --null-emb-pt "${NULL_EMB_PT}" \
                    --out-json "${OUT_JSON}" \
                    --ode-steps "${ODE_STEPS}" \
                    --rank "${LORA_RANK}" \
                    --sparse-mode "${SPARSE_MODE}"
            '\''
     '

#!/usr/bin/env bash
# Production 2-node (8x A100-80GB) Slurm launcher for F1 Base DiT Distillation (W1-T6 / W2-T1).
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=04:30:00
#SBATCH --signal=B:USR1@600
#SBATCH --no-requeue
#SBATCH --output=logs/f1-train-%x-%j.log

set -euo pipefail

BASE_DIR="${BASE_DIR:-$PSCRATCH/f1}"
STAGE="${STAGE:-warmstart}"
TRACES_DIR="${TRACES_DIR:?Must set TRACES_DIR}"
EMB_DIR="${EMB_DIR:-${BASE_DIR}/cache/text_embs_train_skip2}"
NULL_EMB_PT="${NULL_EMB_PT:-${BASE_DIR}/cache/null_text_emb_skip2_e1edc69d793ee72c.pt}"
SAVE_DIR="${SAVE_DIR:?Must set SAVE_DIR}"
AUTO_RESUME="${AUTO_RESUME:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
if [[ "${AUTO_RESUME}" == "1" && "${EXTRA_ARGS}" != *"--auto-resume"* ]]; then
    EXTRA_ARGS="--auto-resume ${EXTRA_ARGS}"
fi

# Ensure SLURM_JOB_END_TIME (Unix epoch) is populated for WallClockGuard inside podman-hpc
if [[ -z "${SLURM_JOB_END_TIME:-}" && -n "${SLURM_JOB_ID:-}" ]]; then
    _end_iso="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p' | head -n 1 || true)"
    if [[ -n "${_end_iso}" && "${_end_iso}" != "Unknown" ]]; then
        SLURM_JOB_END_TIME="$(date -d "${_end_iso}" +%s 2>/dev/null || true)"
    fi
fi

export BASE_DIR STAGE TRACES_DIR EMB_DIR NULL_EMB_PT SAVE_DIR AUTO_RESUME EXTRA_ARGS
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}"
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29600 + (SLURM_JOB_ID % 1000)))"

mkdir -p "${BASE_DIR}/logs" "${SAVE_DIR}"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] F1 Train Job=${SLURM_JOB_ID} stage=${STAGE} auto_resume=${AUTO_RESUME} end_time=${SLURM_JOB_END_TIME:-unset} traces=${TRACES_DIR} save=${SAVE_DIR}"

SRUN_PID=""
forward_usr1() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Received SIGUSR1 (pre-wall-limit warning); forwarding to srun (pid=${SRUN_PID})..."
    if [[ -n "${SRUN_PID}" ]]; then
        kill -USR1 "${SRUN_PID}" 2>/dev/null || true
    fi
}
trap forward_usr1 USR1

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
            -e SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}" \
            -e MASTER_ADDR="${MASTER_ADDR}" \
            -e MASTER_PORT="${MASTER_PORT}" \
            -e BASE_DIR="${BASE_DIR}" \
            -e MAGI2_REPO_DIR="${BASE_DIR}/MAGI-2-preview" \
            -e MAGI2_CKPT_ROOT="${BASE_DIR}/ckpt" \
            -e MAGI2_DISABLE_MAGI_COMPILE=1 \
            -e MAGI2_MHC_BACKEND=torch \
            -e PYTHONFAULTHANDLER=1 \
            -e TORCH_DISABLE_ADDR2LINE=1 \
            -e STAGE="${STAGE}" \
            -e TRACES_DIR="${TRACES_DIR}" \
            -e EMB_DIR="${EMB_DIR}" \
            -e NULL_EMB_PT="${NULL_EMB_PT}" \
            -e SAVE_DIR="${SAVE_DIR}" \
            -e EXTRA_ARGS="${EXTRA_ARGS}" \
            -e NCCL_ALGO="^NVLS" \
            -e NCCL_DEBUG=WARN \
            -e NCCL_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e NCCL_NET_GDR_LEVEL=0 \
            -e GLOO_SOCKET_IFNAME="${GLOO_IFNAME}" \
            -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e OMP_NUM_THREADS=16 \
            -e HF_HUB_OFFLINE=1 \
            docker.io/sandai/magi-2-preview:latest \
            bash -euo pipefail -c '\''
                export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/udiImage/modules/nccl-plugin/lib:/opt/udiImage/modules/nccl-plugin/deps/lib:/usr/lib64}:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                export PYTHONPATH="${BASE_DIR}/py_overlay_venv/lib/python3.12/site-packages:${BASE_DIR}/MAGI-2-preview:${BASE_DIR}/scripts:${BASE_DIR}:${PYTHONPATH:-}"
                exec torchrun \
                    --nnodes="${SLURM_JOB_NUM_NODES}" \
                    --nproc_per_node=4 \
                    --node_rank="${SLURM_NODEID}" \
                    --rdzv_backend=c10d \
                    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
                    --rdzv_id="f1_train_${SLURM_JOB_ID}" \
                    "${BASE_DIR}/f1/training/train_base_distill.py" \
                    --stage "${STAGE}" \
                    --traces-dir "${TRACES_DIR}" \
                    --emb-dir "${EMB_DIR}" \
                    --null-emb-pt "${NULL_EMB_PT}" \
                    --save-dir "${SAVE_DIR}" \
                    ${EXTRA_ARGS}
            '\''
     ' &
SRUN_PID=$!
while true; do
    set +e
    wait "${SRUN_PID}"
    RC=$?
    set -e
    if ! kill -0 "${SRUN_PID}" 2>/dev/null; then
        break
    fi
done
if [[ "${RC}" -ne 0 ]]; then
    exit "${RC}"
fi

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] F1 Train Job=${SLURM_JOB_ID} complete."

#!/usr/bin/env bash
# Instant-turnaround interactive-QOS runner on Perlmutter `urgent_gpu_ss11`
# (QOS=interactive -> gpu_interactive, priority 73320, max 4h, max 4 nodes).
#
# Run INSIDE an `salloc` session OR directly from a login node (auto-invokes salloc):
#   salloc -A "${SBATCH_ACCOUNT:-<NERSC_ACCOUNT>}" -C "gpu&hbm80g" -q interactive -N 2 --gpus-per-node=4 -t 01:00:00 \
#       bash $PSCRATCH/f1/scripts/run_magi2_interactive.sh
#
# Optional env overrides:
#   ENABLE_NSYS=1 MAGI2_NSYS_STAGE=base_dit MAGI2_NSYS_STEPS=3,4 ...
#   MAGI2_NUM_INFERENCE_STEPS=20 ...

set -euo pipefail

BASE_DIR="$PSCRATCH/f1"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    WALLTIME="${WALLTIME:-01:00:00}"
    echo "[interactive] No active Slurm allocation detected; requesting 2x hbm80g via salloc (-q interactive, -t ${WALLTIME})..."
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
export OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/outputs/baseline_interactive_${SLURM_JOB_ID}}"
export SAMPLES="${SAMPLES:-${BASE_DIR}/prompts/samples_forbidden_city.json}"
LOG_FILE="${BASE_DIR}/logs/f1-interactive-${SLURM_JOB_ID}.log"

mkdir -p "${BASE_DIR}/logs" "$OUTPUT_DIR"

echo "============================================================================" | tee "$LOG_FILE"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] MAGI-2 Interactive (QOS=interactive) Job=${SLURM_JOB_ID}" | tee -a "$LOG_FILE"
echo "  Nodes (${SLURM_JOB_NUM_NODES}): $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')" | tee -a "$LOG_FILE"
echo "  MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}" | tee -a "$LOG_FILE"
echo "  SAMPLES=${SAMPLES}" | tee -a "$LOG_FILE"
echo "  OUTPUT_DIR=${OUTPUT_DIR}" | tee -a "$LOG_FILE"
echo "  ENABLE_NSYS=${ENABLE_NSYS:-0} MAGI2_LOW_HOST_RAM=${MAGI2_LOW_HOST_RAM:-1}" | tee -a "$LOG_FILE"
echo "============================================================================" | tee -a "$LOG_FILE"

srun --nodes="$SLURM_JOB_NUM_NODES" \
     --ntasks-per-node=1 \
     --cpus-per-task=128 \
     --gpus-per-node=4 \
     --cpu-bind=none \
     --label \
     "${BASE_DIR}/scripts/launch_magi2_node.sh" 2>&1 | tee -a "$LOG_FILE"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Interactive run ${SLURM_JOB_ID} complete. Outputs in: ${OUTPUT_DIR}" | tee -a "$LOG_FILE"
ls -lh "$OUTPUT_DIR" | tee -a "$LOG_FILE"

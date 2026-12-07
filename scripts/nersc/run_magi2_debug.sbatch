#!/usr/bin/env bash
#SBATCH --job-name=f1-debug
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=$PSCRATCH/f1/logs/f1-debug-%j.log

# MAGI-2-preview Fast-Turnaround Debug QOS Variant (max 30 min, priority 69119, 2 nodes x 4 A100-80GB)
# Usage:
#   sbatch $PSCRATCH/f1/scripts/run_magi2_debug.sbatch
#   ENABLE_NSYS=1 MAGI2_NUM_INFERENCE_STEPS=10 sbatch $PSCRATCH/f1/scripts/run_magi2_debug.sbatch

set -euo pipefail

BASE_DIR="$PSCRATCH/f1"
export BASE_DIR
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29500 + (SLURM_JOB_ID % 1000)))"
export OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/outputs/baseline_debug_${SLURM_JOB_ID}}"
export SAMPLES="${SAMPLES:-${BASE_DIR}/prompts/samples_forbidden_city.json}"

mkdir -p "${BASE_DIR}/logs" "$OUTPUT_DIR"

echo "============================================================================"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] MAGI-2 Fast-Turnaround (QOS=debug, 30m) Job=${SLURM_JOB_ID}"
echo "  Nodes (${SLURM_JOB_NUM_NODES}): $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
echo "  MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}"
echo "  SAMPLES=${SAMPLES}"
echo "  OUTPUT_DIR=${OUTPUT_DIR}"
echo "  ENABLE_NSYS=${ENABLE_NSYS:-0} MAGI2_LOW_HOST_RAM=${MAGI2_LOW_HOST_RAM:-1}"
echo "============================================================================"

srun --nodes="$SLURM_JOB_NUM_NODES" \
     --ntasks-per-node=1 \
     --cpus-per-task=128 \
     --gpus-per-node=4 \
     --cpu-bind=none \
     --label \
     "${BASE_DIR}/scripts/launch_magi2_node.sh"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Job ${SLURM_JOB_ID} complete. Outputs in: ${OUTPUT_DIR}"
ls -lh "$OUTPUT_DIR"

#!/usr/bin/env bash
#SBATCH --job-name=f1-baseline
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=$PSCRATCH/f1/logs/f1-baseline-%j.log

# MAGI-2-preview 1080p 10s Baseline Inference + 4-Stage Profiler (2 nodes x 4 A100-80GB = 8 GPUs)
# Usage:
#   sbatch $PSCRATCH/f1/scripts/run_magi2_baseline.sbatch
#   ENABLE_NSYS=1 sbatch $PSCRATCH/f1/scripts/run_magi2_baseline.sbatch
#   MAGI2_NUM_INFERENCE_STEPS=20 sbatch $PSCRATCH/f1/scripts/run_magi2_baseline.sbatch

set -euo pipefail

BASE_DIR="$PSCRATCH/f1"
export BASE_DIR
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29500 + (SLURM_JOB_ID % 1000)))"
export OUTPUT_DIR="${OUTPUT_DIR:-${BASE_DIR}/outputs/baseline_regular_${SLURM_JOB_ID}}"
export SAMPLES="${SAMPLES:-${BASE_DIR}/prompts/samples_forbidden_city.json}"

mkdir -p "${BASE_DIR}/logs" "$OUTPUT_DIR"

echo "============================================================================"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] MAGI-2 Baseline (QOS=regular) Job=${SLURM_JOB_ID}"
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

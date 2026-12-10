#!/usr/bin/env bash
# Pre-encode F1 training prompt corpora (f1_train1000.json / f1_train10k.json) once on 1x A100-80GB.
# At ~0.13-0.18 s/prompt with fla 0.6.1 Qwen3.5-27B (skip_layer=2), 10,000 prompts take ~25-30 min,
# so qos=regular + 01:00:00 avoids hitting the 30-min debug wall limit.
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/f1-preencode-%x-%j.log

set -euo pipefail

BASE_DIR="${BASE_DIR:-$PSCRATCH/f1}"
PROMPTS_JSON="${PROMPTS_JSON:-${BASE_DIR}/prompts/f1_train1000.json}"
OUT_DIR="${OUT_DIR:-${BASE_DIR}/cache/text_embs_train_skip2}"

mkdir -p "${BASE_DIR}/logs" "${OUT_DIR}"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Pre-encoding ${PROMPTS_JSON} -> ${OUT_DIR} (Job=${SLURM_JOB_ID})"

podman-hpc run --rm \
    --gpu \
    --ipc=host \
    -v "${BASE_DIR}:${BASE_DIR}" \
    -w "${BASE_DIR}/MAGI-2-preview" \
    -e BASE_DIR="${BASE_DIR}" \
    -e MAGI2_REPO_DIR="${BASE_DIR}/MAGI-2-preview" \
    -e MAGI2_CKPT_ROOT="${BASE_DIR}/ckpt" \
    -e F1_CACHE_DIR="${BASE_DIR}/cache" \
    -e HF_HUB_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    docker.io/sandai/magi-2-preview:latest \
    bash -euo pipefail -c "
        export LD_LIBRARY_PATH=\"\${LD_LIBRARY_PATH:-}:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64\"
        export PYTHONPATH=\"${BASE_DIR}/py_overlay_venv/lib/python3.12/site-packages:${BASE_DIR}/MAGI-2-preview:${BASE_DIR}/scripts:${BASE_DIR}:\${PYTHONPATH:-}\"
        python3 \"${BASE_DIR}/scripts/preencode_eval100.py\" \
            --prompts-json \"${PROMPTS_JSON}\" \
            --out-dir \"${OUT_DIR}\" \
            --skip-layer 2
    "

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Pre-encode complete (Job=${SLURM_JOB_ID})."

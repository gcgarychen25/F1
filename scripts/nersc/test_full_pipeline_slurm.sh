#!/usr/bin/env bash
# Small-Scale End-to-End Full-Pipeline Test on 8x A100-80GB (2 Perlmutter Nodes).
# Runs ALL FOUR real F1 stages back-to-back on our 16 banked real W1-T4 traces (~0.8 GPU node-hrs):
#   Stage A (W1-T6): 8 real Base ODE warm-start steps (p_t1=0.15, mid_t, Dense->AP79 switch)
#   Stage B (W2-T1): 6 real Atlas DMD2 + CriticMultiLayerGANHead steps (5:1 cadence, Adam beta1=0)
#   Stage C (W1-T7): 6 real Direct 1-step CFG=1 (1,1,1) Refiner steps on our 4 banked 1080p pairs
#   Stage D (Infer): Real 8x1 Base AP79 + 1x1 Refiner (1,1,1) + 8-GPU TurboVAED -> 1080p stereo MP4
#
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=$PSCRATCH/f1/logs/f1-fullpipe-%j.log

set -euo pipefail

BASE_DIR="${BASE_DIR:-$PSCRATCH/f1}"
RUN_DIR="${RUN_DIR:-${BASE_DIR}/outputs/full_pipeline_test_${SLURM_JOB_ID}}"
TRACES_DIR="${TRACES_DIR:-${BASE_DIR}/outputs/w1_t4_traces/clean50_cfg350}"
EMB_DIR="${EMB_DIR:-${BASE_DIR}/cache/text_embs_train_skip2}"
NULL_EMB_PT="${NULL_EMB_PT:-${BASE_DIR}/cache/null_text_emb_skip2_e1edc69d793ee72c.pt}"
PROMPTS_JSON="${PROMPTS_JSON:-${BASE_DIR}/prompts/f1_train_pilot16.json}"

export BASE_DIR RUN_DIR TRACES_DIR EMB_DIR NULL_EMB_PT PROMPTS_JSON
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT_BASE="$((29600 + (SLURM_JOB_ID % 900)))"

mkdir -p "${BASE_DIR}/logs" "${RUN_DIR}/w1_t6" "${RUN_DIR}/w2_t1" "${RUN_DIR}/w1_t7" "${RUN_DIR}/infer"

run_stage() {
    local stage_label="$1"
    local port_offset="$2"
    local py_cmd="$3"
    local port="$((MASTER_PORT_BASE + port_offset))"
    echo "========================================================================"
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] >>> STARTING ${stage_label} (port=${port}) <<<"
    echo "========================================================================"
    export STAGE_PY_CMD="${py_cmd}"
    export STAGE_PORT="${port}"
    export STAGE_RDZV_ID="f1_fp_${SLURM_JOB_ID}_${port_offset}"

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
                -e STAGE_PORT="${STAGE_PORT}" \
                -e STAGE_RDZV_ID="${STAGE_RDZV_ID}" \
                -e STAGE_PY_CMD="${STAGE_PY_CMD}" \
                -e BASE_DIR="${BASE_DIR}" \
                -e MAGI2_REPO_DIR="${BASE_DIR}/MAGI-2-preview" \
                -e MAGI2_CKPT_ROOT="${BASE_DIR}/ckpt" \
                -e PYTHONFAULTHANDLER=1 \
                -e TORCH_DISABLE_ADDR2LINE=1 \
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
                        --rdzv_endpoint="${MASTER_ADDR}:${STAGE_PORT}" \
                        --rdzv_id="${STAGE_RDZV_ID}" \
                        ${STAGE_PY_CMD}
                '\''
         '
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] <<< FINISHED ${stage_label} OK >>>"
}

# Stage A: W1-T6 Base ODE Warm-Start (8 steps, p_t1=0.15, mid_t, Dense->AP79 switch at step 5)
if [[ -f "${RUN_DIR}/w1_t6/adapters_warmstart_step00008.pt" ]]; then
    echo "[RESUME] Reusing verified Stage A checkpoint: ${RUN_DIR}/w1_t6/adapters_warmstart_step00008.pt"
else
    run_stage "STAGE_A_W1_T6_WARMSTART" 1 \
        "${BASE_DIR}/f1/training/train_base_distill.py \
         --stage warmstart \
         --traces-dir ${TRACES_DIR} \
         --emb-dir ${EMB_DIR} \
         --null-emb-pt ${NULL_EMB_PT} \
         --save-dir ${RUN_DIR}/w1_t6 \
         --steps 8 --save-every 8 \
         --p-t1 0.15 \
         --sparse-mode audio_preserving --sparse-curriculum-start 0.625"
fi

# Stage B: W2-T1 Atlas DMD2 + CriticMultiLayerGANHead (6 steps, 5:1 cadence, Adam beta1=0, loaded from W1-T6)
if [[ -f "${RUN_DIR}/w2_t1/adapters_dmd2_step00006.pt" ]]; then
    echo "[RESUME] Reusing verified Stage B checkpoint: ${RUN_DIR}/w2_t1/adapters_dmd2_step00006.pt"
else
    run_stage "STAGE_B_W2_T1_ATLAS_DMD2" 2 \
        "${BASE_DIR}/f1/training/train_base_distill.py \
         --stage dmd2 \
         --traces-dir ${TRACES_DIR} \
         --emb-dir ${EMB_DIR} \
         --null-emb-pt ${NULL_EMB_PT} \
         --save-dir ${RUN_DIR}/w2_t1 \
         --init-adapter-pt ${RUN_DIR}/w1_t6/adapters_warmstart_step00008.pt \
         --steps 6 --save-every 6 \
         --critic-steps-per-student 5 \
         --rollout-steps 8 \
         --sparse-mode audio_preserving"
fi

# Stage C: W1-T7 Direct 1-Step CFG=1 (1,1,1) Refiner LoRA on 4 banked 1080p pairs
if [[ -f "${RUN_DIR}/w1_t7/adapters_refiner_step00006.pt" ]]; then
    echo "[RESUME] Reusing verified Stage C checkpoint: ${RUN_DIR}/w1_t7/adapters_refiner_step00006.pt"
else
    run_stage "STAGE_C_W1_T7_REFINER_1STEP" 3 \
        "${BASE_DIR}/f1/training/train_refiner_distill.py \
         --traces-dir ${TRACES_DIR} \
         --emb-dir ${EMB_DIR} \
         --save-dir ${RUN_DIR}/w1_t7 \
         --steps 6 --save-every 6 \
         --refiner-radius 1,1,1"
fi

# Stage D: End-to-End Distilled Inference (8x1 Base AP79 + 1x1 Refiner (1,1,1) + 8-GPU TurboVAED -> 1080p MP4)
run_stage "STAGE_D_DISTILLED_INFERENCE_8x1_1x1" 4 \
    "${BASE_DIR}/scripts/run_f1_batch.py \
     --prompts-json ${PROMPTS_JSON} \
     --output-root ${RUN_DIR}/infer \
     --emb-dir ${EMB_DIR} \
     --start-idx 0 --end-idx 1 \
     --arm-name f1_distilled_8x1_1x1 \
     --num-inference-steps 8 \
     --refiner-steps 1 \
     --sparse-mode audio_preserving --sparse-rt 3 --sparse-rh 1 --sparse-rw 2 \
     --refiner-radius 1,1,1 \
     --base-lora-pt ${RUN_DIR}/w2_t1/adapters_dmd2_step00006.pt \
     --refiner-lora-pt ${RUN_DIR}/w1_t7/adapters_refiner_step00006.pt \
     --base-cfg-free --refiner-cfg-free"

echo "========================================================================"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ALL 4 STAGES PASSED! Outputs in ${RUN_DIR}"
ls -lh "${RUN_DIR}/w1_t6" "${RUN_DIR}/w2_t1" "${RUN_DIR}/w1_t7" "${RUN_DIR}/infer/f1_distilled_8x1_1x1"
echo "========================================================================"

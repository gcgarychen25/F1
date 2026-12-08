#!/usr/bin/env bash
# Generic 1x A100-80GB (qos=debug) public + paired + Synchformer + SyncNet2 evaluation runner.
# Pass -A <NERSC_ACCOUNT> or set SBATCH_ACCOUNT before submitting
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:25:00
#SBATCH --job-name=f1-eval
#SBATCH --output=$PSCRATCH/f1/logs/f1-eval-%j.log
set -euo pipefail

BASE="${BASE_DIR:-$PSCRATCH/f1}"
OUT_DIR="${OUT_DIR:?Must set OUT_DIR}"
PROMPTS_JSON="${PROMPTS_JSON:?Must set PROMPTS_JSON}"
REF_DIR="${REF_DIR:-}"
ARMS_CSV="${ARMS_CSV:?Must set ARMS_CSV}"
OUT_SUMMARY="${OUT_SUMMARY:-${OUT_DIR}/eval_summary.json}"

REF_ARG=()
if [[ -n "$REF_DIR" ]]; then
  REF_ARG=(--ref-dir "$REF_DIR")
fi

podman-hpc run --rm --gpu --ipc=host \
  -v "$BASE:$BASE" -w "$BASE" \
  -e TORCH_HOME="$BASE/cache/torch_hub" \
  -e HF_HOME="$BASE/cache/hf_eval" \
  -e HF_HUB_OFFLINE=1 \
  -e PYTHONPATH="$BASE/py_overlay_venv/lib/python3.12/site-packages:$BASE" \
  docker.io/sandai/magi-2-preview:latest \
  python3 "$BASE/scripts/run_eval_suite.py" \
    --exp-root "$OUT_DIR" \
    --prompts-json "$PROMPTS_JSON" \
    "${REF_ARG[@]}" \
    --arms "$ARMS_CSV" \
    --cache-dir "$BASE/cache/hf_eval" \
    --out-json "$OUT_SUMMARY"

IFS=',' read -r -a ARMS_ARR <<< "$ARMS_CSV"
for arm in "${ARMS_ARR[@]}"; do
  arm_trim="$(echo "$arm" | xargs)"
  [[ -z "$arm_trim" ]] && continue
  podman-hpc run --rm --gpu --ipc=host \
    -v "$BASE:$BASE" -w "$BASE" \
    -e VABENCH_CACHE_DIR="$BASE/cache/vabench_cache" \
    -e HF_HUB_OFFLINE=1 \
    -e PYTHONPATH="$BASE/eval_venv/lib/python3.12/site-packages:$BASE" \
    docker.io/sandai/magi-2-preview:latest \
    "$BASE/eval_venv/bin/python" "$BASE/f1/eval/av_sync_public.py" \
      --cand-dir "$OUT_DIR/$arm_trim" \
      --out-json "$OUT_DIR/avsync_${arm_trim}.json" \
      --device cuda \
      --run-syncnet
done
echo "EVAL_W1_ALL_DONE: ${OUT_DIR}"

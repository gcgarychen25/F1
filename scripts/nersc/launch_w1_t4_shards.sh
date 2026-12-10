#!/usr/bin/env bash
# Launch parallel 2-node (8x A100-80GB) W1-T4 Teacher trace generation shards on Perlmutter.
#
# Covers prompts [START_IDX, END_IDX) (default 0..400 of f1_train1000.json) across N_SHARDS
# (default 16 -> 25 prompts/shard, ~2.3 hrs/shard inside a 04:30:00 wall limit on gpu_regular).
# Saves community-grade rich ODE traces (init noise, ~10-12 intermediate x(t_k) knots +
# exact CFG Teacher velocities v_cfg(t_k), midpoint, clean x_0, Refiner midpoint + clean 1080p
# latent, and full prompt/config metadata) at zero extra GPU compute!
# Already-banked traces in ${OUTPUT_ROOT}/clean50_cfg350 (e.g. the 16 pilot traces) are
# automatically skipped by run_f1_batch.py with zero wasted compute.
#
# Usage:
#   SBATCH_ACCOUNT=<NERSC_ACCOUNT> bash scripts/nersc/launch_w1_t4_shards.sh --dry-run
#   bash scripts/nersc/launch_w1_t4_shards.sh -A <NERSC_ACCOUNT> [--shards 16] [--time 04:30:00]

set -euo pipefail

N_SHARDS="${N_SHARDS:-16}"
START_IDX="${START_IDX:-0}"
END_IDX="${END_IDX:-400}"
WALL_TIME="${WALL_TIME:-04:30:00}"
REFINER_EVERY_N="${REFINER_EVERY_N:-3}"
TRAJ_KNOTS="${TRAJ_KNOTS:-10}"
SAVE_VELOCITIES="${SAVE_VELOCITIES:-1}"
QOS="${QOS:-regular}"
ACCOUNT="${SBATCH_ACCOUNT:-}"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: launch_w1_t4_shards.sh [options]

Options:
  --dry-run                Print exact sbatch commands without submitting
  -A, --account <ACCT>     Slurm account (defaults to $SBATCH_ACCOUNT)
  --shards <N>             Number of parallel 2-node shards (default: 16 -> ~2.3h wall)
  --start <IDX>            Start prompt index (default: 0)
  --end <IDX>              End prompt index, exclusive (default: 400)
  --time <HH:MM:SS>        Slurm wall limit per shard (default: 04:30:00)
  --refiner-every-n <N>    Run Refiner latent capture every Nth prompt (default: 3 -> ~134 pairs)
  --traj-knots <K>         Number of intermediate Base ODE knots to save (default: 10)
  --no-velocities          Skip saving CFG Teacher velocities v_cfg(t_k) at knots
  --qos <QOS>              Slurm QoS (default: regular)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -A|--account)
            ACCOUNT="${2:?Missing argument for $1}"
            shift 2
            ;;
        --shards)
            N_SHARDS="${2:?Missing argument for $1}"
            shift 2
            ;;
        --start)
            START_IDX="${2:?Missing argument for $1}"
            shift 2
            ;;
        --end)
            END_IDX="${2:?Missing argument for $1}"
            shift 2
            ;;
        --time)
            WALL_TIME="${2:?Missing argument for $1}"
            shift 2
            ;;
        --refiner-every-n)
            REFINER_EVERY_N="${2:?Missing argument for $1}"
            shift 2
            ;;
        --traj-knots)
            TRAJ_KNOTS="${2:?Missing argument for $1}"
            shift 2
            ;;
        --no-velocities)
            SAVE_VELOCITIES=0
            shift
            ;;
        --qos)
            QOS="${2:?Missing argument for $1}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if (( N_SHARDS < 1 )); then
    echo "ERROR: --shards must be >= 1 (got ${N_SHARDS})" >&2
    exit 2
fi
if (( END_IDX <= START_IDX )); then
    echo "ERROR: --end (${END_IDX}) must be greater than --start (${START_IDX})" >&2
    exit 2
fi

if [[ -z "${BASE_DIR:-}" ]]; then
    if [[ -n "${PSCRATCH:-}" ]]; then
        BASE_DIR="${PSCRATCH}/f1"
    elif (( DRY_RUN == 1 )); then
        BASE_DIR="\$PSCRATCH/f1"
    else
        echo "ERROR: Must set BASE_DIR or PSCRATCH before submitting shards." >&2
        exit 2
    fi
fi

PROMPTS_JSON="${PROMPTS_JSON:-${BASE_DIR}/prompts/f1_train1000.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BASE_DIR}/outputs/w1_t4_traces}"
ARMS_JSON="${ARMS_JSON:-${BASE_DIR}/scripts/arms_w1_t4_clean50.json}"
EMB_DIR="${EMB_DIR:-${BASE_DIR}/cache/text_embs_train_skip2}"
BATCH_SLURM="${BATCH_SLURM:-${BASE_DIR}/scripts/run_f1_batch_slurm.sh}"

if (( DRY_RUN == 0 )) && [[ -z "${ACCOUNT}" ]]; then
    echo "ERROR: Slurm account required. Set SBATCH_ACCOUNT or pass -A <NERSC_ACCOUNT>." >&2
    exit 2
fi
DISPLAY_ACCOUNT="${ACCOUNT:-<NERSC_ACCOUNT>}"

BANKED_COUNT="unknown (dry-run / remote)"
if [[ -d "${OUTPUT_ROOT}/clean50_cfg350" ]]; then
    BANKED_COUNT="$(find "${OUTPUT_ROOT}/clean50_cfg350" -maxdepth 1 -name '*_latents.pt' | wc -l | tr -d ' ')"
fi

TOTAL_PROMPTS=$(( END_IDX - START_IDX ))
echo "============================================================================"
echo "W1-T4 Sharded Teacher Trace Launcher (dry_run=${DRY_RUN})"
echo "  Prompts : ${PROMPTS_JSON} [${START_IDX}:${END_IDX}] (${TOTAL_PROMPTS} prompts across ${N_SHARDS} shards)"
echo "  Output  : ${OUTPUT_ROOT}/clean50_cfg350 (banked traces detected: ${BANKED_COUNT}; auto-skipped)"
echo "  Arms    : ${ARMS_JSON}"
echo "  Emb dir : ${EMB_DIR}"
echo "  Slurm   : -A ${DISPLAY_ACCOUNT} --qos=${QOS} --time=${WALL_TIME} --refiner-every-n ${REFINER_EVERY_N} --traj-knots ${TRAJ_KNOTS} save_vel=${SAVE_VELOCITIES}"
echo "============================================================================"

VEL_FLAG=""
if [[ "${SAVE_VELOCITIES}" == "1" ]]; then
    VEL_FLAG=" --save-knot-velocities"
fi

for (( i = 0; i < N_SHARDS; i++ )); do
    s_start=$(( START_IDX + (i * TOTAL_PROMPTS) / N_SHARDS ))
    s_end=$(( START_IDX + ((i + 1) * TOTAL_PROMPTS) / N_SHARDS ))
    if (( s_end <= s_start )); then
        continue
    fi
    job_name="$(printf 'f1-w1t4-s%02d-%03d_%03d' "${i}" "${s_start}" "${s_end}")"
    shard_extra="--slice ${s_start}:${s_end} --skip-vae --save-latents --save-trajectory-knots ${TRAJ_KNOTS}${VEL_FLAG} --refiner-every-n ${REFINER_EVERY_N} --emb-dir ${EMB_DIR}"

    if (( DRY_RUN == 1 )); then
        printf 'BASE_DIR="%s" PROMPTS_JSON="%s" OUTPUT_ROOT="%s" ARMS_JSON="%s" EXTRA_ARGS="%s" sbatch -A "%s" --qos=%s --job-name=%s --time=%s --export=ALL "%s"\n' \
            "${BASE_DIR}" "${PROMPTS_JSON}" "${OUTPUT_ROOT}" "${ARMS_JSON}" "${shard_extra}" \
            "${DISPLAY_ACCOUNT}" "${QOS}" "${job_name}" "${WALL_TIME}" "${BATCH_SLURM}"
    else
        BASE_DIR="${BASE_DIR}" \
        PROMPTS_JSON="${PROMPTS_JSON}" \
        OUTPUT_ROOT="${OUTPUT_ROOT}" \
        ARMS_JSON="${ARMS_JSON}" \
        EXTRA_ARGS="${shard_extra}" \
        sbatch \
            -A "${ACCOUNT}" \
            --qos="${QOS}" \
            --job-name="${job_name}" \
            --time="${WALL_TIME}" \
            --export=ALL \
            "${BATCH_SLURM}"
    fi
done

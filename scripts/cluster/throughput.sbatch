#!/bin/bash
# Steps/s and peak VRAM over several env counts. Submit from the TacEx root:
#   sbatch scripts/cluster/throughput.sbatch <method> [hydra overrides...]
#SBATCH --job-name=tacex-throughput
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -uo pipefail

METHOD=${1:?method name}
shift

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
JOB=${SLURM_JOB_ID:-local}
OUT=logs/throughput/${METHOD}_${JOB}
mkdir -p "$OUT"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
echo "node=$(hostname) commit=$(git rev-parse HEAD) overrides=$*" | tee "$OUT/info.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a "$OUT/info.txt"
echo "method,num_envs,exit,mean_steps_per_s,peak_vram_mib" > "$OUT/summary.csv"

MONITOR=
trap '[ -n "$MONITOR" ] && kill "$MONITOR" 2>/dev/null' EXIT

for N in ${ENVS:-128 256 512 1024}; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$OUT/vram_$N.txt" &
    MONITOR=$!
    .venv/bin/isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-v0 \
        --num_envs "$N" --max_iterations "${ITERS:-10}" --seed 0 --viz none --logger tensorboard \
        --run_name "throughput_${METHOD}_${N}_${JOB}" physics=newton_mjwarp "$@" > "$OUT/train_$N.log" 2>&1
    STATUS=$?
    kill "$MONITOR" 2>/dev/null
    wait "$MONITOR" 2>/dev/null
    MONITOR=

    # skip the first 3 iterations (warm-up); empty if the run failed early
    FPS=$(grep -i 'steps per second' "$OUT/train_$N.log" | grep -oE '[0-9]+' | tail -n +4 |
        awk '{s += $1; n++} END {if (n) printf "%.0f", s / n}')
    VRAM=$(sort -n "$OUT/vram_$N.txt" | tail -1)
    echo "$METHOD,$N,$STATUS,$FPS,$VRAM" | tee -a "$OUT/summary.csv"
done

#!/bin/bash
# One timed training run. Submit from the TacEx root (see submit_bench.sh):
#   sbatch scripts/cluster/bench.sbatch <method> <seed> [hydra overrides...]
# The task is set with TASK (default: peg insertion), see bench_{peg,gear,nut}.sh.
#SBATCH --job-name=tacex-bench
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x-%j.out
# No scavenger QOS: preemption would break the timing.
set -euo pipefail

METHOD=${1:?method name}
SEED=${2:?seed}
shift 2
TASK=${TASK:-TacEx-Assembly-PegInsert-Franka-v0}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
JOB=${SLURM_JOB_ID:-local}
OUT=logs/bench/${METHOD}_seed${SEED}_${JOB}
mkdir -p "$OUT"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1

{
    echo "task=$TASK method=$METHOD seed=$SEED job=$JOB node=$(hostname)"
    echo "num_envs=${NUM_ENVS:-512} max_iterations=${MAX_ITERATIONS:-400}"
    echo "overrides=$*"
    echo "commit=$(git rev-parse HEAD)"
    git status --short
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    lscpu | grep 'Model name'
} | tee "$OUT/info.txt"
git diff HEAD > "$OUT/uncommitted.diff"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu \
    --format=csv -l 10 > "$OUT/gpu.csv" &
MONITOR=$!
trap 'kill "$MONITOR" 2>/dev/null || true' EXIT

START=$(date +%s)
STATUS=0
.venv/bin/isaaclab train --rl_library rsl_rl --task "$TASK" \
    --num_envs "${NUM_ENVS:-512}" --max_iterations "${MAX_ITERATIONS:-400}" --seed "$SEED" --viz none \
    --logger wandb --log_project_name "${PROJECT:-tacex_benchmark}" --run_name "${METHOD}_seed${SEED}_${JOB}" \
    physics=newton_mjwarp agent.save_interval=50 "$@" 2>&1 | tee "$OUT/train.log" || STATUS=$?

TOTAL=$(($(date +%s) - START))

# one row per iteration; wallclock_s sums collection and learning, so it excludes startup
sed 's/\x1b\[[0-9;]*m//g' "$OUT/train.log" | awk '
    BEGIN {print "iteration,total_steps,collection_s,learning_s,wallclock_s,success_rate"}
    /Learning iteration/ {split($3, a, "/"); it = a[1]}
    /Total steps:/ {steps = $NF}
    /Collection time:/ {col = $NF + 0}
    /Learning time:/ {learn = $NF + 0}
    /Curriculum\/success_rate:/ {succ = $NF}
    /Iteration time:/ {t += col + learn; printf "%d,%d,%.3f,%.3f,%.3f,%s\n", it, steps, col, learn, t, succ}
' > "$OUT/timing.csv"
TRAIN=$(tail -n 1 "$OUT/timing.csv" | awk -F, 'NR == 1 {print $5 + 0}')

echo "exit=$STATUS total_seconds=$TOTAL train_seconds=$TRAIN" | tee -a "$OUT/info.txt"
exit "$STATUS"

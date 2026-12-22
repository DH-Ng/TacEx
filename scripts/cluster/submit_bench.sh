#!/bin/bash
# Submit one benchmark job per seed. Run on the login node:
#   scripts/cluster/submit_bench.sh <method> [hydra overrides...]
# Seeds: SEEDS="0 1 2 3 4" scripts/cluster/submit_bench.sh ...
set -euo pipefail
METHOD=${1:?method name}
shift
cd "$(dirname "$0")/../.."
mkdir -p logs/slurm # Slurm does not create the --output folder
for SEED in ${SEEDS:-0 1 2}; do
    sbatch scripts/cluster/bench.sbatch "$METHOD" "$SEED" "$@"
done

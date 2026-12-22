#!/bin/bash
# Submit the PegInsert benchmark, one job per seed. Run on the login node:
#   scripts/cluster/bench_peg.sh <method> [hydra overrides...]
export TASK=TacEx-Assembly-PegInsert-Franka-v0
export PROJECT=${PROJECT:-tacex_benchmark_peg}
exec "$(dirname "$0")/submit_bench.sh" "$@"

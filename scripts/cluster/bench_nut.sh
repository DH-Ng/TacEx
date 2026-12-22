#!/bin/bash
# Submit the NutThread benchmark, one job per seed. Run on the login node:
#   scripts/cluster/bench_nut.sh <method> [hydra overrides...]
export TASK=TacEx-Assembly-NutThread-Franka-v0
export PROJECT=${PROJECT:-tacex_benchmark_nut}
exec "$(dirname "$0")/submit_bench.sh" "$@"

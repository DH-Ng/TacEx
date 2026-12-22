#!/bin/bash
# Submit the GearMesh benchmark, one job per seed. Run on the login node:
#   scripts/cluster/bench_gear.sh <method> [hydra overrides...]
export TASK=TacEx-Assembly-GearMesh-Franka-v0
export PROJECT=${PROJECT:-tacex_benchmark_gear}
exec "$(dirname "$0")/submit_bench.sh" "$@"

# Cluster Benchmarks

Wall-clock measurements of TacEx training runs on a Slurm cluster. 
The scripts request cluster hardware and train the TacEx assembly tasks with `rsl_rl` on Newton (`physics=newton_mjwarp`).

The `#SBATCH` settings are written for the IAS lab cluster at TU Darmstadt. On another cluster, adjust the `--gres` GPU name.

| Script | Purpose |
|---|---|
| `throughput.sbatch` | Steps per second and peak VRAM over several env counts |
| `bench.sbatch` | One timed training run |
| `submit_bench.sh` | Submits `bench.sbatch` once per seed |
| `bench_peg.sh`, `bench_gear.sh`, `bench_nut.sh` | `submit_bench.sh` for one task, each with its own W&B project `tacex_benchmark_<task>` |
| `compare_runs.py` | Tables settings and success rate of the runs in a W&B project (run locally, needs `wandb login`) |

## Usage

Run from the TacEx root directory on the login node. 
The scripts expect a synced `.venv`, and W&B benchmark runs need a previous `wandb login`. A `<method>` is only a label for the output folders and run names; select the method itself with Hydra overrides.

```bash
mkdir -p logs/slurm   # once; Slurm does not create the --output folder
sbatch scripts/cluster/throughput.sbatch <method> [overrides...]

scripts/cluster/bench_peg.sh <method> [overrides...]                         # seeds 0 1 2
SEEDS="0 1 2 3 4" scripts/cluster/bench_nut.sh <method> [overrides...]
```

Run the throughput job first for a new method, to check that the env count fits on the GPU. It uses the peg task only.

If a method needs more RAM than the default 16 GB, raise it for that method only, without editing the script:

```bash
SBATCH_MEM_PER_NODE=32G scripts/cluster/bench_peg.sh fem <overrides...>
```

Extra RAM does not make a run faster, so this keeps the timing comparable. Report each method's peak RAM
(`sacct -j <job> --format=JobID,MaxRSS,ReqMem`).

Settings are passed as environment variables:

| Variable | Script | Default |
|---|---|---|
| `NUM_ENVS` | `bench.sbatch` | `512` |
| `MAX_ITERATIONS` | `bench.sbatch` | `400` |
| `PROJECT` (W&B) | `bench.sbatch`, `bench_<task>.sh` | `tacex_benchmark`, `tacex_benchmark_<task>` |
| `TASK` | `bench.sbatch` | `TacEx-Assembly-PegInsert-Franka-v0` |
| `SEEDS` | `submit_bench.sh` | `0 1 2` |
| `ENVS` | `throughput.sbatch` | `128 256 512 1024` |
| `ITERS` | `throughput.sbatch` | `10` |

## Outputs

`logs/bench/<method>_seed<seed>_<job>/` (the task is in `info.txt`):

| File | Contents |
|---|---|
| `timing.csv` | Per iteration: total steps, collection and learning time, cumulative wall-clock time, success rate |
| `info.txt` | Node, GPU, CPU, commit, settings, exit code, `total_seconds`, `train_seconds` |
| `uncommitted.diff` | Changes to tracked files relative to the commit |
| `gpu.csv` | GPU load, memory, power, clock speed and temperature, every 10 s |
| `train.log` | Full training output |

`wallclock_s` in `timing.csv` excludes startup; `total_seconds - train_seconds` is roughly the startup and shutdown
time. The CSV is written when training ends, so it is missing if Slurm kills the whole job.

`logs/throughput/<method>_<job>/` holds `summary.csv` (`mean_steps_per_s` skips the first 3 iterations), the training logs and the VRAM samples. Slurm output goes to `logs/slurm/`.

## Keeping runs comparable

- `--gres=gpu:rtx3080:1` in the `main` partition selects cn08, cn09, cn11 and cn12 (Ryzen 9 5950X, RTX 3080 Ti) on the IAS cluster, with 4 CPUs per run (16 GB of RAM by default).
- Do not use the `scavenger` QOS: preemption breaks the timing.
- Use the same commit for all methods, and report any difference in env count.
- Other users' CPU jobs on the node can affect timing. Check `gpu.csv` for throttling if a run is an outlier.

Check the hardware of finished runs:

```bash
grep -hE 'Model name|NVIDIA|node=' logs/bench/*/info.txt | sed 's/.*node=/node=/' | sort | uniq -c
```

`uv.lock`, driver versions and the node list can change over time, so record them with the results.

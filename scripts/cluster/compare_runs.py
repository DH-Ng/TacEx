"""Compare the training runs of a W&B project (read-only).

Needs a previous ``wandb login``. Run from the TacEx root::

    .venv/bin/python scripts/cluster/compare_runs.py --project tacex_insertion
"""

import argparse

import wandb

SUCCESS = "Curriculum/success_rate"
FINAL_XY = "Curriculum/final_xy"
ROW = "{:<55} {:<9} {:>6} {:>5} {:>6} {:>3} {:>8} {:>4} {:>6} {:>7} {:>8} {:>8}"


def mean(values):
    return sum(values) / len(values)


def first_reached(history, threshold, window):
    """First iteration at which the mean of the last ``window`` values is at least ``threshold``."""
    steps = sorted(history)
    for i in range(window - 1, len(steps)):
        if mean([history[s] for s in steps[i - window + 1 : i + 1]]) >= threshold:
            return steps[i]
    return "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default="tacex_insertion", help="W&B project")
    parser.add_argument("--entity", help="W&B entity, default: the one of the login")
    parser.add_argument("--filter", default="", help="only runs whose name contains this")
    parser.add_argument("--threshold", type=float, default=0.9, help="success rate to reach")
    parser.add_argument("--window", type=int, default=10, help="iterations to average over")
    args = parser.parse_args()

    api = wandb.Api(timeout=60)
    print(
        ROW.format(
            "run", "state", "W", "envs", "epochs", "mb", "schedule", "std", "iters",
            f"to {args.threshold:.0%}", "success", "xy [mm]",
        )
    )  # fmt: skip
    for run in api.runs(f"{args.entity or api.default_entity}/{args.project}", order="+created_at"):
        if args.filter not in run.name:
            continue
        env, train = run.config.get("env_cfg", {}), run.config.get("train_cfg", {})
        algorithm = train.get("algorithm", {})
        success, xy = {}, {}
        # all iterations, unlike run.history() which samples them
        for row in run.scan_history():
            for key, history in ((SUCCESS, success), (FINAL_XY, xy)):
                if row.get(key) is not None:
                    history[row["_step"]] = row[key]
        latest = lambda history: [history[s] for s in sorted(history)[-args.window :]]  # noqa: E731
        print(
            ROW.format(
                run.name[:55],
                run.state,
                env.get("rewards", {}).get("keypoint_fine", {}).get("weight", "-"),
                env.get("scene", {}).get("num_envs", "-"),
                algorithm.get("num_learning_epochs", "-"),
                algorithm.get("num_mini_batches", "-"),
                algorithm.get("schedule", "-"),
                train.get("actor", {}).get("distribution_cfg", {}).get("init_std", "-"),
                max(success) if success else "-",
                first_reached(success, args.threshold, args.window),
                f"{mean(latest(success)):.0%}" if success else "-",
                f"{1000 * mean(latest(xy)):.1f}" if xy else "-",
            )
        )


if __name__ == "__main__":
    main()

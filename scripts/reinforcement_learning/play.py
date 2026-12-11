"""Run Isaac Lab's unified play entrypoint with the TacEx tasks registered.

Isaac Lab's own script cannot load outside tasks for every RL library (skrl and rl_games have no hook for it).

Usage: python scripts/reinforcement_learning/play.py --rl_library {rsl_rl,skrl,rl_games} --task TacEx-Reach-Franka-Direct-v0
"""

import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402

import tacex_tasks  # noqa: E402, F401

if __name__ == "__main__":
    raise SystemExit(run_play_cli())

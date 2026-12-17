"""Prototype: GelSight Mini (Taxim) on Newton physics, depth rendered with Newton's Warp renderer (no Kit/RTX).

Status: the pipeline runs without Kit, but the depth image stays empty. Known causes (see the notes below):

* The camera prim does not follow its parent body on Newton -> ``update_latest_camera_pose=True`` (set here).
* Newton's ray tracer only intersects ``GeoType.MESH``. Isaac Lab imports USD collision meshes as ``CONVEX_MESH``
  (and the convex hull of the hand covers the gel), so only primitives (the ball) are hit.
* Newton does not refit the shape BVH when bodies move (``Model.bvh_refit_shapes``).

Usage: uv run python scripts/demos/newton/run_taxim_depth_newton.py --viz none --num_envs 2 --steps 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tactile_sim_approaches"))
from envs.ball_roll_base_env import BallRollingEnv  # noqa: E402
from envs.ball_roll_base_env_cfg import BallRollingEnvCfg  # noqa: E402
from envs.sensor_configs import TAXIM_CFG  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--far", type=float, default=None, help="Override the far clipping plane (m) to debug.")
add_launcher_args(parser)
args_cli = parser.parse_args()


def main():
    env_cfg = BallRollingEnvCfg()
    env_cfg.gsmini = TAXIM_CFG
    env_cfg.gsmini.debug_vis = False
    env_cfg.gsmini.sensor_camera_cfg.renderer_cfg = NewtonWarpRendererCfg()
    # the camera prim does not follow its parent body on Newton: read the pose every frame
    env_cfg.gsmini.sensor_camera_cfg.update_latest_camera_pose = True
    if args_cli.far is not None:
        env_cfg.gsmini.sensor_camera_cfg.clipping_range_m = (0.001, args_cli.far)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=100, nconmax=40, cone="pyramidal", integrator="implicitfast", impratio=1),
        num_substeps=2,
        use_cuda_graph=False,
    )
    with launch_simulation(env_cfg, args_cli):
        env = BallRollingEnv(env_cfg)
        env.reset()
        sensor = env.sensors["gsmini"] if hasattr(env, "sensors") else env.gsmini
        for i in range(args_cli.steps):
            # same manual loop as the other tactile demos (the env has no rewards/dones)
            env._pre_physics_step(None)
            env._apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.sim.render()
            env.scene.update(dt=env.physics_dt)
            sensor.update(dt=env.physics_dt, force_recompute=True)
            if i % 25 == 0 or i == args_cli.steps - 1:
                depth = sensor.camera.data.output["depth"].torch
                print(
                    f"[DEPTH] step {i}: min={depth.min().item():.5f} max={depth.max().item():.5f}"
                    f" nonzero={(depth > 0).float().mean().item():.3f}"
                )
        print("[DONE]")
        env.close()


if __name__ == "__main__":
    main()

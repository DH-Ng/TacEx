"""GelSight Mini on Newton physics without Kit: the depth of the sensor is ray cast (``tacex.raycast_depth``).

The Franka holds the sensor still while the indenters of the shape touch demo are pressed into the gel one after
another. The Taxim images are shown in the "Tactile" section of the Newton viewer.

Usage:
    uv run --no-sync python scripts/demos/newton/run_raycast_tactile.py --viz newton_gl
    # without a window, saving the tactile images of env 0
    uv run --no-sync python scripts/demos/newton/run_raycast_tactile.py --viz none --steps 180 --save_dir /tmp/tactile

For deformable gelpads see ``scripts/demos/pick_up/pick_up_soft_newton.py --tactile``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tactile_sim_approaches"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=0, help="Stop after N steps (0 = run until closed).")
parser.add_argument("--save_dir", type=Path, default=None, help="Save the tactile image of env 0 of every press.")
parser.add_argument(
    "--contact_blend_mm",
    type=float,
    default=0.2,
    help="Width over which Taxim blends the contact boundary, against dotted lines at steep edges (0: off).",
)
add_launcher_args(parser)
args_cli = parser.parse_args()

STEPS_PER_PRESS = 60
MAX_INDENTATION_M = 0.0015


def main():
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=200, nconmax=100, cone="pyramidal", integrator="implicitfast"),
        num_substeps=2,
    )
    from envs.ball_roll_base_env_cfg import BallRollingEnvCfg

    env_cfg = BallRollingEnvCfg()
    env_cfg.sim.physics = physics
    env_cfg.viewer.eye = (1.1, -0.5, 0.45)
    env_cfg.viewer.lookat = (0.45, 0.0, 0.15)
    with launch_simulation(env_cfg, args_cli):
        run(env_cfg)


def run(env_cfg):
    import cv2
    import torch
    import warp as wp
    from envs.ball_roll_base_env import BallRollingEnv
    from envs.sensor_configs import TAXIM_CFG

    import isaaclab.sim as sim_utils
    import isaaclab.utils.math as math_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab_newton.physics import NewtonManager

    from tacex_assets import TACEX_ASSETS_DATA_DIR

    shapes = sorted(Path(TACEX_ASSETS_DATA_DIR, "Props", "tactile_test_shapes").glob("*.usd"))

    class IndenterEnv(BallRollingEnv):
        """The ball rolling scene with the indenters parked next to the robot."""

        def _add_to_scene_cfg(self, cfg):
            super()._add_to_scene_cfg(cfg)
            for i, path in enumerate(shapes):
                obj = RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/" + path.stem,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.2, -0.3 + 0.03 * i, 0.02)),
                    spawn=sim_utils.UsdFileCfg(
                        usd_path=str(path),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    ),
                )
                setattr(cfg.scene, path.stem, obj)

    camera = TAXIM_CFG.sensor_camera_cfg.replace(clipping_range_m=(0.024, 0.034), raycast_surface="object")
    optical = TAXIM_CFG.optical_sim_cfg.replace(
        taxim_parameters={"simulator": {"contact_blend_sigma_mm": args_cli.contact_blend_mm}}
    )
    env_cfg.gsmini = TAXIM_CFG.replace(
        sensor_camera_cfg=camera, optical_sim_cfg=optical, debug_vis=True, update_period=0.0
    )
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.debug_vis = False
    # Newton ignores disable_gravity of the arm links, which would make the arm sag onto the plate
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)

    env = IndenterEnv(env_cfg)
    env.reset()
    sensor = env.scene["gsmini"]
    # show the tactile images of env 0, others can be selected in the "Tactile" section of the viewer
    sensor._prim_view.prims[0].GetAttribute("debug_tactile_rgb").Set(True)
    # hold the sensor high above the plate, so that the camera only sees the indenters
    env.pattern_offsets = [torch.tensor([0.0, 0.0, 0.15], device=env.device)]
    env.current_goal_idx = 0

    def step():
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    for _ in range(120):
        step()
    NewtonManager.forward()
    model = NewtonManager.get_model()
    num = env.num_envs

    # pose of the camera, which does not move from here on
    case = [model.body_label.index(f"/World/envs/env_{i}/Robot/gelsight_mini_case") for i in range(num)]
    case_pose = wp.to_torch(NewtonManager.get_state_0().body_q)[case].clone()
    case_quat = case_pose[:, 3:]
    axes = torch.eye(3, device=env.device)
    offset = torch.tensor(camera.camera_pos_offset, device=env.device).expand(num, 3)
    cam_pos = case_pose[:, :3] + math_utils.quat_apply(case_quat, offset)
    # the camera looks along +z of the case
    forward = math_utils.quat_apply(case_quat, axes[2].expand(num, 3))
    # turns +z of an indenter towards the camera
    flip = math_utils.quat_mul(case_quat, torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).expand(num, 4))
    gel = sensor.cfg.get_gel_surface_to_camera_distance_m()

    objects = [env.scene[path.stem] for path in shapes]
    # highest point of each indenter above its body frame
    tops = []
    for path in shapes:
        points = [
            wp.transform_point(wp.transform(*model.shape_transform.numpy()[shape]), wp.vec3(*vertex))[2]
            for shape, label in enumerate(model.shape_label)
            if label.startswith(f"/World/envs/env_0/{path.stem}/") and model.shape_source[shape] is not None
            for vertex in model.shape_source[shape].vertices * model.shape_scale.numpy()[shape]
        ]
        tops.append(float(max(points)))

    if args_cli.save_dir is not None:
        args_cli.save_dir.mkdir(parents=True, exist_ok=True)

    count, parked = 0, None
    # without a viewer there is no window to close: stop after --steps, by default after every shape was pressed once
    viewer = env.sim.has_active_visualizers()
    steps = args_cli.steps or (0 if viewer else STEPS_PER_PRESS * len(shapes))
    while (steps == 0 or count < steps) and (not viewer or env.sim.has_active_visualizers()):
        press, phase = divmod(count, STEPS_PER_PRESS)
        index = press % len(shapes)
        if phase == 0:
            if parked is not None:
                objects[parked[0]].write_root_pose_to_sim_index(root_pose=parked[1])
            parked = (index, objects[index].data.root_link_pose_w.torch.clone())
            print(f"[INFO] step {count}: {shapes[index].stem}")

        # in, hold while turning, out
        depth = MAX_INDENTATION_M * math.sin(math.pi * phase / STEPS_PER_PRESS) ** 0.5
        yaw = torch.full((num,), 0.5 * math.pi * phase / STEPS_PER_PRESS, device=env.device)
        quat = math_utils.quat_mul(flip, math_utils.quat_from_angle_axis(yaw, axes[2].expand(num, 3)))
        pos = cam_pos + forward * (gel - depth + tops[index])
        step()
        objects[index].write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1))
        env.sim.render()
        sensor.update(env.physics_dt, force_recompute=True)

        if phase == STEPS_PER_PRESS // 2:
            height = sensor.data.output["height_map"][0]
            print(f"[INFO]   indentation {-height.min().item():.2f} mm")
            if args_cli.save_dir is not None:
                image = sensor.data.output["tactile_rgb"][0].cpu().numpy()
                image = (image * 255 if image.max() <= 1.0 else image).clip(0, 255).astype("uint8")
                cv2.imwrite(str(args_cli.save_dir / f"{shapes[index].stem}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        count += 1
    env.close()


if __name__ == "__main__":
    main()

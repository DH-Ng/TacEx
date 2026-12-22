"""Speed and accuracy of the ray cast depth of the GelSight Mini against Isaac RTX, on Newton physics.

``multimesh`` is Isaac Lab's ``MultiMeshRayCasterCamera`` with the same view, resolution and far plane, which only
sees the meshes of the listed objects.

``--scene ball``: the ball of the ball rolling demo rolls on circles in the gel. ``--scene shapes``: the indenters of
the shape touch demo are pressed into the gel at random poses. The objects are placed by the script (the Franka holds the
sensor still), so both depth sources see exactly the same state. Both feed the same Taxim simulation.

Usage: uv run --no-sync python scripts/demos/newton/benchmark_raycast_depth.py --scene ball --viz none
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tactile_sim_approaches"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", choices=("ball", "shapes"), default="ball")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--resolution", type=int, nargs=2, default=(320, 240))
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402
import warp as wp  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg  # noqa: E402


def sync():
    wp.synchronize()
    torch.cuda.synchronize()


def main():
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=200, nconmax=100, cone="pyramidal", integrator="implicitfast", impratio=1),
        num_substeps=2,
    )
    # The sensor creates its camera itself: without one in the config, the launcher does not start Kit
    camera_marker = CameraCfg(prim_path="/World/unused", spawn=None, width=1, height=1, data_types=["depth"])
    launch_cfg = SimpleNamespace(sim=SimulationCfg(physics=physics), camera=camera_marker)
    with launch_simulation(launch_cfg, args_cli):
        run(physics)


def run(physics):
    # these load pxr, which must not happen before Kit runs
    from envs.ball_roll_base_env import BallRollingEnv
    from envs.ball_roll_base_env_cfg import BallRollingEnvCfg
    from envs.sensor_configs import TAXIM_CFG

    from isaaclab.sensors import MultiMeshRayCasterCameraCfg, patterns

    from tacex.raycast_depth import RaycastCamera
    from tacex_assets import TACEX_ASSETS_DATA_DIR

    shapes = sorted(Path(TACEX_ASSETS_DATA_DIR, "Props", "tactile_test_shapes").glob("*.usd"))

    class ShapesEnv(BallRollingEnv):
        """The ball rolling scene with all indenters of the shape touch demo parked next to the robot."""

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

    def with_multimesh(env_class, names):
        """``env_class`` with a ``MultiMeshRayCasterCamera`` in the sensor, which sees the objects ``names``."""

        class MultiMeshEnv(env_class):
            def _add_to_scene_cfg(self, cfg):
                super()._add_to_scene_cfg(cfg)
                view = cfg.gsmini.sensor_camera_cfg
                cfg.scene.multimesh = MultiMeshRayCasterCameraCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/gelsight_mini_case",
                    offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
                        pos=view.camera_pos_offset, rot=view.camera_rot_offset, convention="opengl"
                    ),
                    mesh_prim_paths=[
                        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/" + name)
                        for name in names
                    ],
                    pattern_cfg=patterns.PinholeCameraPatternCfg(
                        focal_length=cfg.gsmini.get_gel_surface_to_camera_distance_m(),
                        horizontal_aperture=view.view_width_m,
                        vertical_aperture=view.view_height_m,
                        width=view.resolution[0],
                        height=view.resolution[1],
                    ),
                    max_distance=view.clipping_range_m[1],
                    depth_clipping_behavior="max",
                )

        return MultiMeshEnv

    env_cfg = BallRollingEnvCfg()
    env_cfg.gsmini = TAXIM_CFG.replace(debug_vis=False, data_types=["tactile_rgb"], update_period=0.0)
    camera_cfg = env_cfg.gsmini.sensor_camera_cfg
    camera_cfg.resolution = tuple(args_cli.resolution)
    camera_cfg.clipping_range_m = (0.024, 0.034)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.debug_vis = False
    env_cfg.sim.physics = physics
    # Newton ignores disable_gravity of the arm links, which would make the arm sag onto the plate
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)

    names = [path.stem for path in shapes] if args_cli.scene == "shapes" else ["ball"]
    env = with_multimesh(ShapesEnv if args_cli.scene == "shapes" else BallRollingEnv, names)(env_cfg)
    env.reset()
    sensor = env.scene["gsmini"]
    # hold the sensor high above the plate, so that the camera only sees the placed objects
    env.pattern_offsets = [torch.tensor([0.0, 0.0, 0.15], device=env.device)]
    env.current_goal_idx = 0

    def step_physics():
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    for _ in range(120):
        step_physics()
    env.sim.render()
    sensor.update(env.physics_dt, force_recompute=True)

    def raycast_camera(ignore):
        cfg = sensor.cfg.copy()
        cfg.sensor_camera_cfg.raycast_surface = "object"
        cfg.sensor_camera_cfg.raycast_ignore_expr = ignore
        prim_path = "/World/envs/env_[0-9]+/Robot/gelsight_mini_case"
        camera = RaycastCamera(cfg, sensor.camera_cfg, prim_path, env.num_envs, env.device)
        camera.cfg = sensor.camera_cfg.replace(data_types=["depth"])
        camera._initialize_impl()
        return camera

    class MultiMeshDepth:
        """The part of the interface of Isaac Lab's ``Camera`` which the sensor uses, on a ``MultiMeshRayCasterCamera``."""

        def __init__(self, ray_caster):
            self.ray_caster = ray_caster
            self.cfg = sensor.camera_cfg.replace(data_types=["depth"])
            self.data = SimpleNamespace(output={"depth": SimpleNamespace(torch=None)})

        def update(self, dt, force_recompute=False):
            self.ray_caster.update(dt, force_recompute=force_recompute)
            self.data.output["depth"].torch = self.ray_caster.data.output["distance_to_image_plane"].torch

        def reset(self, env_ids=None):
            pass

    cameras = {
        "rtx": sensor.camera,
        "multimesh": MultiMeshDepth(env.scene["multimesh"]),
        "ray": raycast_camera("/Robot/"),
        # what a run without Kit and viewer sees, which does not load the visual meshes
        "ray_colliders": raycast_camera("/Robot/|/visuals|_visual$"),
    }
    manager = cameras["ray"]._manager
    model = manager.get_model()
    print(f"[BENCH] shapes per env: {sum(label.startswith('/World/envs/env_0/') for label in model.shape_label)}")

    objects = [env.scene[name] for name in names]
    # highest point of each object above its body frame
    tops = []
    for name in names:
        points = [
            wp.transform_point(wp.transform(*model.shape_transform.numpy()[shape]), wp.vec3(*vertex))[2]
            for shape, label in enumerate(model.shape_label)
            if label.startswith(f"/World/envs/env_0/{name}/") and model.shape_source[shape] is not None
            for vertex in model.shape_source[shape].vertices * model.shape_scale.numpy()[shape]
        ]
        tops.append(float(max(points)))

    # pose of the camera, which does not move
    case = [model.body_label.index(f"/World/envs/env_{i}/Robot/gelsight_mini_case") for i in range(env.num_envs)]
    case_pose = wp.to_torch(manager.get_state_0().body_q)[case].clone()
    case_quat = case_pose[:, 3:]
    num = env.num_envs
    offset = torch.tensor(camera_cfg.camera_pos_offset, device=env.device).expand(num, 3)
    cam_pos = case_pose[:, :3] + math_utils.quat_apply(case_quat, offset)
    axes = torch.eye(3, device=env.device)
    # the camera looks along +z of the case
    right, up, forward = (math_utils.quat_apply(case_quat, axis.expand(num, 3)) for axis in axes)
    # turns +z of an object towards the camera
    flip = math_utils.quat_mul(case_quat, torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).expand(num, 4))
    gel = sensor.cfg.get_gel_surface_to_camera_distance_m()

    torch.manual_seed(0)
    parked = None

    def place_object(step):
        """Writes the pose of the object of this step."""
        nonlocal parked
        index = step % len(objects)
        if parked is not None and parked[0] != index:
            objects[parked[0]].write_root_pose_to_sim_index(root_pose=parked[1])
            parked = None
        obj = objects[index]
        if parked is None:
            parked = (index, obj.data.root_link_pose_w.torch.clone())
        if args_cli.scene == "shapes":
            indentation = 0.0002 + 0.0015 * torch.rand(num, device=env.device)
            x, y = (0.008 * (torch.rand(2, num, device=env.device) - 0.5)).unbind()
            yaw = 2 * math.pi * torch.rand(num, device=env.device)
        else:
            # a circle of radius 4 mm, the indentation varies along it
            phase = 2 * math.pi * step / 50 + torch.arange(num, device=env.device)
            x, y = 0.004 * torch.cos(phase), 0.004 * torch.sin(phase)
            indentation = 0.001 + 0.0005 * torch.sin(3 * phase)
            yaw = phase
        quat = math_utils.quat_mul(flip, math_utils.quat_from_angle_axis(yaw, axes[2].expand(num, 3)))
        distance = gel - indentation + tops[index]
        pos = cam_pos + forward * distance[:, None] + right * x[:, None] + up * y[:, None]
        obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1))
        manager.forward()

    results = {name: {"depth": [], "rgb": [], "time": 0.0} for name in cameras}
    # the first steps warm up the kernels and the renderer
    for step in range(-5, args_cli.steps):
        place_object(step % args_cli.steps)
        for name, camera in cameras.items():
            sync()
            start = time.perf_counter()
            if name == "rtx":
                env.sim.render()
            camera._timestamp = sensor._timestamp
            camera.update(dt=0.0, force_recompute=True)
            sync()
            elapsed = time.perf_counter() - start
            sensor.camera = camera
            sensor.update(env.physics_dt, force_recompute=True)
            if step >= 0:
                results[name]["time"] += elapsed
                # only a few envs are kept for the comparison, to not run out of memory
                results[name]["depth"].append(camera.data.output["depth"].torch[:8, ..., 0].cpu() * 1000)
                results[name]["rgb"].append(sensor.data.output["tactile_rgb"][:8].clone().cpu())
        sensor.camera = cameras["rtx"]

    ref_depth = torch.stack(results["rtx"]["depth"])
    ref_rgb = torch.stack(results["rtx"]["rgb"]).float()
    scale = 255.0 if ref_rgb.max() <= 1.0 else 1.0
    # pixels which are indented by more than 0.05 mm
    limit = gel * 1000 - 0.05
    for name, result in results.items():
        ms = result["time"] / args_cli.steps * 1000
        line = f"[BENCH] {args_cli.scene} envs={num} res={camera_cfg.resolution} {name}: {ms:.2f} ms/update"
        if name != "rtx":
            depth = torch.stack(result["depth"])
            a, b = ref_depth < limit, depth < limit
            contact = a | b
            error = (depth - ref_depth).abs()[contact]
            p99 = torch.quantile(error[:: max(1, len(error) // 1_000_000)], 0.99).item()
            iou = (a & b).sum().item() / max(1, contact.sum().item())
            rgb_error = (torch.stack(result["rgb"]).float() - ref_rgb).abs() * scale
            line += (
                f" | contact px {a.float().mean().item():.3f} IoU {iou:.4f}"
                f" | depth error mm mean {error.mean().item():.5f} p99 {p99:.5f} max {error.max().item():.3f}"
                f" px>0.01mm {(error > 0.01).float().mean().item():.1e}"
                f" | tactile rgb error /255 mean {rgb_error.mean().item():.4f}"
            )
        print(line)
    env.close()


if __name__ == "__main__":
    main()

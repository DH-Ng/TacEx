"""Collecting tactile data of the shapes from https://danfergo.github.io/gelsight-simulation/.

- Move the ee by moving the goal-prim around in the Isaac GUI
- Change the indenter shape by choosing a different object in the IsaacLab window
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Control Franka, which is equipped with one GelSight Mini Sensor, by moving the Frame in the GUI"
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--sys", type=bool, default=True, help="Whether to track system utilization.")
parser.add_argument(
    "--debug_vis",
    default=True,
    action="store_true",
    help="Whether to render tactile images in the GUI.",
)
add_launcher_args(parser)
# parse the arguments

args_cli = parser.parse_args()
args_cli.enable_cameras = True

# launch omniverse app
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import traceback
from contextlib import suppress
from pathlib import Path

import omni.ui

with suppress(ImportError):
    # isaacsim.gui is not available when running in headless mode.
    import isaacsim.gui.components.ui_utils as ui_utils

import numpy as np
import torch

import carb
import pynvml
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.prims import XFormPrim

import isaaclab.sim as sim_utils
from isaaclab.assets import (
    ArticulationCfg,
    AssetBaseCfg,
    RigidObject,
    RigidObjectCfg,
)
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformer, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim import PhysxCfg, RenderCfg, SimulationCfg
from isaaclab.utils import configclass

from tacex import GelSightSensor, TacExRobot, TacExRobotCfg
from tacex.simulation_approaches.fots import FOTSMarkerSimulatorCfg

from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_assets.robots.franka.franka_gsmini_single_uipc import (
    FRANKA_PANDA_ARM_SINGLE_GSMINI_HIGH_PD_UIPC_CFG,
)
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_FOTS_CFG

from tacex_uipc import (
    UipcIsaacAttachmentsCfg,
    UipcRLEnv,
    UipcSimCfg,
)

from tacex_uipc.objects import UipcDeformableObject, UipcDeformableObjectCfg, UipcRigidObject, UipcRigidObjectCfg
from tacex_uipc.utils import TetMeshCfg


class CustomEnvWindow(BaseEnvWindow):
    """Window manager for the RL environment."""

    def __init__(self, env: DirectRLEnvCfg, window_name: str = "IsaacLab"):
        """Initialize the window.

        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        # initialize base window
        super().__init__(env, window_name)

        self.object_names = list(create_shapes_cfg().keys())
        self.current_object_name = self.object_names[0]

        # add custom UI elements
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    # add command manager visualization
                    self._create_debug_vis_ui_element("targets", self.env)

        with self.ui_window_elements["main_vstack"]:
            self._build_control_frame()
            # collapse some frames which we don't need
            self.ui_window_elements["debug_frame"].collapsed = True
            self.ui_window_elements["sim_frame"].collapsed = True

    def _build_control_frame(self):
        self.ui_window_elements["action_frame"] = omni.ui.CollapsableFrame(
            title="Shape Touching Demo Script",
            width=omni.ui.Fraction(1),
            height=0,
            collapsed=False,
            style=ui_utils.get_style(),
            horizontal_scrollbar_policy=omni.ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
            vertical_scrollbar_policy=omni.ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
        )
        with self.ui_window_elements["action_frame"]:
            self.ui_window_elements["action_vstack"] = omni.ui.VStack(spacing=5, height=50)
            with self.ui_window_elements["action_vstack"]:
                objects_dropdown_cfg = {
                    "label": "Objects",
                    "type": "dropdown",
                    "default_val": 0,
                    "items": self.object_names,
                    "tooltip": "Select an action for the gripper",
                    "on_clicked_fn": self._set_main_obj,
                }
                self.ui_window_elements["object_dropdown"] = ui_utils.dropdown_builder(**objects_dropdown_cfg)

                self.ui_window_elements["reset_button"] = ui_utils.btn_builder(
                    type="button",
                    text="Reset Env",
                    tooltip="Resets the environment, i.e. the objects are spawned back at their initial position.",
                    on_clicked_fn=self._reset_env,
                )

    def get_current_object_name(self):
        current_obj_idx = (
            self.ui_window_elements["object_dropdown"].get_item_value_model().get_value_as_int()
        )  # dropdown options are returned as numbers -> index in list
        self.current_object_name = self.object_names[current_obj_idx]
        return self.current_object_name

    def _set_main_obj(self, value):
        """Swaps the poses of the current main object and the selected object.

        Note: move the sensor away from the main object first. The objects are teleported, so a shape that
        ends up inside the gelpad breaks the UIPC simulation.
        """
        print("Set new main obj ", value)
        old_obj: UipcRigidObject = self.env.scene.uipc_objects[self.current_object_name]
        new_obj: UipcRigidObject = self.env.scene.uipc_objects[self.get_current_object_name()]
        if old_obj is new_obj:
            return

        # swap pose of old and new obj
        old_pose = old_obj.data.root_pose_w
        new_pose = new_obj.data.root_pose_w
        old_obj.write_root_pose_to_sim(new_pose)
        new_obj.write_root_pose_to_sim(old_pose)
        # show the new poses immediately, even when the simulation is paused
        self.env.uipc_sim.update_render_meshes()

    def _reset_env(self):
        self.env.reset()
        # the shapes are back at their initial pose -> the first shape is the main object again
        self.ui_window_elements["object_dropdown"].get_item_value_model().set_value(0)
        self.current_object_name = self.object_names[0]


def create_shapes_cfg() -> dict[str, UipcRigidObjectCfg]:
    """Creates UipcRigidObjectCfg's for each usd file in the `{TACEX_ASSETS_DATA_DIR}/Props/tactile_test_shapes/` directory.

    The objects are spawned on a line along the y axis.
    Returns:
        shapes: dict of names and corresponding UipcRigidObjectCfg's
    """
    shapes = {}
    usd_files_path = sorted(list(Path(f"{TACEX_ASSETS_DATA_DIR}/Props/tactile_test_shapes/").glob("*.usd")))

    for i, file_path in enumerate(usd_files_path):
        file_name = file_path.stem

        if i == 0:
            pos = [0.5, 0.0, 0.02]
        else:
            pos = [
                0.5 - 0.25,
                -0.025 * len(usd_files_path) / 2 + 0.025 * i,
                0.02,
            ]

        shapes[file_name] = UipcRigidObjectCfg(
            prim_path=f"/World/envs/env_.*/{file_name}",
            init_state=UipcRigidObjectCfg.InitialStateCfg(pos=pos),
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(file_path),
            ),
            constitution_cfg=UipcRigidObjectCfg.AffineBodyConstitutionCfg(kinematic=True),
            debug_vis=True,
        )

    return shapes


@configclass
class ShapeTouchEnvCfg(DirectRLEnvCfg):
    # viewer settings
    viewer: ViewerCfg = ViewerCfg()
    # viewer.eye = (0.6, 0.1, 0.025)
    # viewer.lookat = (-1.2, -2.0, -0.2)
    viewer.eye = (0.55, -0.06, 0.025)
    viewer.lookat = (-4.8, 6.0, -0.2)

    debug_vis = False

    ui_window_class_type = CustomEnvWindow

    decimation = 1
    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 60,
        render_interval=decimation,
        physx=PhysxCfg(
            enable_ccd=True,
        ),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=5.0,
            dynamic_friction=5.0,
            restitution=0.0,
        ),
        render=RenderCfg(enable_translucency=True),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=1.5,
        replicate_physics=True,
        lazy_sensor_update=True,  # only update sensors when they are accessed
    )

    # Ground-plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, 0)),
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )

    # light
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    robot: TacExRobotCfg = TacExRobotCfg.from_articulation_cfg(
        FRANKA_PANDA_ARM_SINGLE_GSMINI_HIGH_PD_UIPC_CFG,
        ik_body_name="panda_hand",
        ee_offset_pos=[0.0, 0.0, 0.131],
        ee_offset_rot=[1.0, 0.0, 0.0, 0.0],
        prim_path="/World/envs/env_.*/Robot",
    )

    shapes: dict = create_shapes_cfg()

    # setup marker for FOTS frame_transformer
    marker_cfg = FRAME_MARKER_CFG.copy()
    marker_cfg.markers["frame"].scale = (0.01, 0.01, 0.01)
    marker_cfg.prim_path = "/Visuals/FrameTransformer"

    gsmini = GELSIGHT_MINI_TAXIM_FOTS_CFG.replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case",
        sensor_camera_cfg=GELSIGHT_MINI_TAXIM_FOTS_CFG.SensorCameraCfg(
            prim_name="Camera",
            update_period=0,
            resolution=(320, 240),
            data_types=["depth"],
            clipping_range_m=(0.024, 0.034),
        ),
        device="cuda",
        debug_vis=True,  # for being able to see sensor output in the gui
        # update FOTS cfg
        marker_motion_sim_cfg=FOTSMarkerSimulatorCfg(
            lamb=[0.00125, 0.00021, 0.00038],
            # mm_to_pixel=10.0,
            pyramid_kernel_size=[51, 21, 11, 5],  # [11, 11, 11, 11, 11, 5],
            kernel_size=5,
            marker_params=FOTSMarkerSimulatorCfg.MarkerParams(
                num_markers_col=11,
                num_markers_row=9,
                num_markers=99,
                x0=15,
                y0=26,
                dx=26,
                dy=29,
            ),
            tactile_img_res=(320, 240),
            device="cuda",
            # frame_transformer_cfg=FrameTransformerCfg(
            #     prim_path="/World/envs/env_.*/Robot/gelsight_mini_case",
            #     target_frames=[
            #         FrameTransformerCfg.FrameCfg(prim_path=f"/World/envs/env_.*/{obj_name}")
            #         for obj_name in list(shapes.keys())
            #     ],
            #     source_frame_offset=OffsetCfg(
            #         pos=(0, 0, 0.131)
            #         # rot=(0.0, 0.92388, -0.38268, 0.0) # values for the robot used here
            #     ),
            #     debug_vis=True,
            #     visualizer_cfg=marker_cfg,
            # ),
        ),
        data_types=["marker_motion", "tactile_rgb"],
    )
    # change settings for optical sim
    gsmini.optical_sim_cfg = gsmini.optical_sim_cfg.replace(
        with_shadow=False,
        device="cuda",
        tactile_img_res=(320, 240),
    )

    main_pose = [0.5, 0.0, 0.02, 1, 0, 0, 0]

    # some filler values, needed for DirectRLEnv class
    episode_length_s = 0
    action_space = 0
    observation_space = 0
    state_space = 0

    # -- Confgis for UIPC simulation
    uipc_sim = UipcSimCfg(
        debug_vis=debug_vis,
        # logger_level="Info"
        ground_height=-0.00015,
        contact=UipcSimCfg.Contact(d_hat=0.0001, default_friction_ratio=2.5, default_contact_resistance=25.0),
    )

    # simulate the gelpad as uipc mesh
    mesh_cfg = TetMeshCfg(
        stop_quality=8,
        max_its=100,
        edge_length_r=1 / 15,
        # epsilon_r=0.01
    )
    gelpad_cfg = UipcDeformableObjectCfg(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_gelpad",
        mesh_cfg=mesh_cfg,
        constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(),
        constraint_cfg=UipcIsaacAttachmentsCfg(
            constraint_strength_ratio=100.0,
            body_name="gelsight_mini_case",
            debug_vis=debug_vis,
            compute_attachment_data=True,
            isaaclab_rigid_body_prim_path="/World/envs/env_.*/Robot",
        ),
    )


class ShapeTouchEnv(UipcRLEnv):
    cfg: ShapeTouchEnvCfg

    def __init__(self, cfg: ShapeTouchEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # create buffer to store actions (= ik_commands)
        self.ik_commands = torch.zeros((self.num_envs, 7), device=self.device)
        # self.ik_commands[:, 3:] = torch.tensor([0,1,0,0],device=self.device)

        self.step_count = 0

        self.goal_prim_view = None

        self.main_pose = torch.tensor([self.cfg.main_pose], device=self.device)

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)

    def _setup_scene(self):
        self._robot = TacExRobot(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        for obj_name, cfg in self.cfg.shapes.items():
            self.scene.uipc_objects[obj_name] = UipcRigidObject(cfg)

        self.object = list(self.scene.uipc_objects.values())[0]

        # clone, filter, and replicate
        self.scene.clone_environments(copy_from_source=False)

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.01, 0.01, 0.01)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        ee_frame_cfg = FrameTransformerCfg(
            prim_path="/World/envs/env_.*/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="/World/envs/env_.*/Robot/TCP",
                    name="end_effector",
                ),
            ],
        )

        # sensors
        self._ee_frame = FrameTransformer(ee_frame_cfg)
        self.scene.sensors["ee_frame"] = self._ee_frame

        self.gsmini = GelSightSensor(self.cfg.gsmini)
        self.scene.sensors["gsmini"] = self.gsmini

        # Spawn AssetBase objects manually
        ground = self.cfg.ground
        ground.spawn.func(
            ground.prim_path,
            ground.spawn,
            translation=ground.init_state.pos,
            orientation=ground.init_state.rot,
        )

        # goal marker
        VisualCuboid(
            prim_path="/Goal",
            size=0.01,
            position=np.array([0.5, 0.0, 0.021]),
            orientation=np.array([0, 1, 0, 0]),
            visible=False,
        )

        # just for visualizen what the main prim is
        VisualCuboid(
            prim_path="/Visuals/main_area",
            size=0.02,
            position=np.array([0.5, 0.0, -0.005]),
            color=np.array([255.0, 0.0, 0.0]),
        )

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # --- UIPC simulation setup ---
        self._uipc_gelpad = UipcDeformableObject(
            self.cfg.gelpad_cfg,
        )
        # set rigid object for attachment-constraint
        self._uipc_gelpad.constraint.isaaclab_rigid_object = self.scene.articulations["robot"]

    # MARK: pre-physics step calls

    def _pre_physics_step(self, actions: torch.Tensor):
        self._robot.set_ee_pose_target(self.ik_commands[:, :3], self.ik_commands[:, 3:])

    def _apply_action(self):
        self.step_count += 1

    # post-physics step calls

    # MARK: dones
    def _get_dones(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # which environment is done
        pass

    # MARK: rewards
    def _get_rewards(self) -> torch.Tensor:
        pass

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)

        # the scene does not reset uipc objects yet -> move the shapes back to their initial pose here
        for obj_name in self.cfg.shapes:
            obj: UipcRigidObject = self.scene.uipc_objects[obj_name]
            obj.write_root_pose_to_sim(obj.data.default_root_state)

        # set goal pos
        if self.goal_prim_view is not None:
            # move goal back to main area
            goal_pos = self.main_pose[:, :3]
            goal_pos[:, 2] += 0.001

            goal_orient = torch.tensor([[0, 1, 0, 0]], device=self.device)
            self.goal_prim_view.set_world_poses(positions=goal_pos, orientations=goal_orient)

        # reset robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids]

        joint_vel = torch.zeros_like(joint_pos)
        self._robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        # move the gelpad along with the teleported robot, otherwise the UIPC solver has to drag it there
        self._uipc_gelpad.write_default_state_to_sim()
        self.uipc_sim.update_render_meshes()

    # MARK: observations
    def _get_observations(self) -> dict:
        pass


def run_simulator(env: ShapeTouchEnv):
    """Runs the simulation loop."""
    # for convenience, we directly turn on debug_vis
    if env.cfg.gsmini.debug_vis:
        for data_type in env.cfg.gsmini.data_types:
            env.gsmini._prim_view.prims[0].GetAttribute(f"debug_{data_type}").Set(True)

    # for saving tactile images
    # timestamp = f"{datetime.datetime.now():%Y-%m-%d-%H_%M_%S}"
    # output_dir = Path(__file__).parent.resolve()
    # file_name = str(output_dir) + f"/envs_{env.num_envs}_{timestamp}.txt"

    print(f"Starting simulation with {env.num_envs} envs")

    env.reset()
    env.goal_prim_view = XFormPrim(prim_paths_expr="/Goal", name="Goal", usd=True)

    # Simulation loop
    while simulation_app.is_running():
        positions, orientations = env.goal_prim_view.get_world_poses()
        env.ik_commands[:, :3] = positions - env.scene.env_origins
        env.ik_commands[:, 3:] = orientations

        # perform physics step
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)

        # update isaac buffers()
        env.scene.update(dt=env.physics_dt)
        # render scene for cameras (used by sensor)
        env.sim.render()

    env.close()

    pynvml.nvmlShutdown()


def main():
    """Main function."""
    # Define simulation env
    env_cfg = ShapeTouchEnvCfg()
    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.gsmini.debug_vis = args_cli.debug_vis

    experiment = ShapeTouchEnv(env_cfg)

    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(env=experiment)


if __name__ == "__main__":
    try:
        # run the main execution
        main()
    except Exception as err:
        carb.log_error(err)
        carb.log_error(traceback.format_exc())
        raise
    finally:
        # close sim apply
        simulation.close()

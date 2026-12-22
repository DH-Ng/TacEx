"""Drive a manager-based RL env by hand, to debug the env and its rewards. Direct envs are not supported.

If the env has a task space arm action (``tacex_tasks``' ``CartesianImpedanceAction`` or Isaac Lab's
``DifferentialInverseKinematicsAction``, relative or absolute), drag the gizmo in the Newton viewer: the arm follows it through the action space of the env, i.e. with the controller, smoothing and limits of
the policy. All other actions have a slider in the "Actions" window. The plot windows show the reward terms, the "Reward tuning" window changes their
weights and parameters while running, and "Record" stores the trajectory.

    uv run python scripts/tools/teleop_env.py --viz newton_gl physics=newton_mjwarp

Replay a recording and compare the reward sums with the recorded ones, e.g. after changing the rewards:

    uv run python scripts/tools/teleop_env.py --viz none physics=newton_mjwarp --replay <file.pt>

With "Manual episodes" an episode starts with the play button, from the current state, and lasts one episode length, as
shown by the timeline. Before and after it the arm can be moved, e.g. to choose the start pose, without being recorded.
Pause stops the sim. A running recording is saved at the end of the episode.

Keys: I/K and J/L move the gizmo horizontally relative to the camera, U/O up and down, 5x slower with Shift. With
"Move in gripper frame" the gizmo handles and these keys follow the axes of the gripper instead. "Snap
upright" / "Keep upright" point the gripper straight down. With "Move only while held" the
sim is frozen until the "Hold to move" button or M is held, so there is time to place the gizmo. "Trim idle start/end"
drops the steps before the robot starts and after it stops moving from recordings.

Recordings (``torch.save`` dicts) always hold the start state and the actions, which is all a replay needs. ``--record``
selects what else is stored, by default everything, e.g. for imitation learning. ``--record`` without values stores only
the trajectory, ``--record rewards`` also allows to compare the reward sums.
"""

import argparse
import contextlib
import inspect
import json
import os
import sys
import time
from datetime import datetime

from isaaclab.app.sim_launcher import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="TacEx-Assembly-PegInsert-Franka-v0")
parser.add_argument("--record_dir", default="logs/teleop")
parser.add_argument(
    "--record",
    nargs="*",
    choices=("obs", "rewards", "offsets"),
    default=["obs", "rewards", "offsets"],
    help="What to store besides the start state and actions.",
)
parser.add_argument("--replay", help="Recording to replay. With a viewer it stays open afterwards.")
parser.add_argument("--reward_params", help="json file saved by the tuning window, applied at start.")
add_launcher_args(parser)
args, hydra_args = parser.parse_known_args()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.managers import EventTermCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import tacex_tasks  # noqa: E402, F401

from tacex.utils.live_plot_windows import LivePlotWindows, begin_window  # noqa: E402


def clone(tree):
    if isinstance(tree, dict):
        return {key: clone(value) for key, value in tree.items()}
    return getattr(tree, "torch", tree).detach().clone().cpu()


def to_device(tree, device):
    if isinstance(tree, dict):
        return {key: to_device(value, device) for key, value in tree.items()}
    return tree.to(device)


# background colors which set the teleop windows apart from each other and from the plots
WINDOW_TINTS = {"Teleop": (0.07, 0.13, 0.24), "Reward tuning": (0.07, 0.18, 0.11), "Actions": (0.20, 0.11, 0.06)}


class GizmoFrame:
    """The viewer's ImGuizmo, which the viewer only uses in the world frame, with a switch to the local frame."""

    def __init__(self, gizmo, teleop):
        self._gizmo, self._teleop = gizmo, teleop

    def __getattr__(self, name):
        return getattr(self._gizmo, name)

    def manipulate(self, view, projection, operation, mode, *matrices):
        if self._teleop.local_frame:
            mode = self._gizmo.MODE.local
        return self._gizmo.manipulate(view, projection, operation, mode, *matrices)


class Teleop:
    def __init__(self, env):
        self.env = env
        # the first supported task space action is driven by the gizmo, everything else by sliders
        self.arm, self.arm_start, self.arm_dim = None, 0, 0
        self.action_names = []
        for name, dim in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
            term = env.action_manager.get_term(name)
            if self.arm is None and (hasattr(term, "tracker") or hasattr(term, "_ik_controller")):
                self.arm, self.arm_start, self.arm_dim = term, len(self.action_names), dim
            self.action_names += [f"{name}[{i}]" for i in range(dim)]
        self.manual = torch.zeros(1, len(self.action_names), device=env.device)
        self.record_options = set(args.record)
        self.trim_idle = True
        # fastest joint [rad/s or m/s] above which the robot counts as moving
        self.idle_speed = 0.05
        self.move_only = False
        self.move_button = False
        self.jog_speed = 0.05  # [m/s]
        self.keep_upright = False
        # gizmo handles and jog keys along the axes of the controlled frame instead of the world's
        self.local_frame = False
        self.windows = {"Teleop": True, "Reward tuning": True, "Actions": True}
        self.env_ids = torch.tensor([0], device=env.device)
        self.obs, _ = env.reset()
        self.requests: list[str] = []
        self.record = None
        # recording selected for replay
        self.last_file = args.replay
        self.replaying = False
        self.episode_mode = True
        # "ready" (waiting for play), "running", "paused" or "done". The sim only stops while paused.
        self.episode = "ready"
        self.episode_steps = 0
        self.sums = {}
        self.viewer = next(
            (v._viewer for v in env.sim.visualizers if getattr(getattr(v, "_viewer", None), "gui", None) is not None),
            None,
        )
        self.gizmo = None
        if self.viewer is not None:
            self.gizmo = wp.transform_identity() if self.arm is not None else None
            self.snap_target()
            # gizmos only last for one frame
            begin_frame = self.viewer.begin_frame

            def begin_frame_with_gizmo(sim_time):
                begin_frame(sim_time)
                if self.gizmo is not None:
                    rotate = [] if self.keep_upright else None  # no rotation rings while locked
                    self.viewer.log_gizmo("teleop_target", self.gizmo, rotate=rotate)

            self.viewer.begin_frame = begin_frame_with_gizmo
            self.viewer.gui.ui.giz = GizmoFrame(self.viewer.gui.ui.giz, self)
            if "live_plot_windows" in env.event_manager.active_terms.get("interval", []):
                env.event_manager.get_term_cfg("live_plot_windows").func.setup()
            env.termination_manager.compute()
            self.viewer.register_ui_callback(self.draw_ui, position="free")
            self.viewer.register_ui_callback(self.draw_window_toggles, position="panel")

    """Control"""

    def ee_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose of the controlled frame in the robot root frame."""
        return self.arm.tracker.ee_pose_b if hasattr(self.arm, "tracker") else self.arm._compute_frame_pose()

    def smoothed_actions(self) -> torch.Tensor | None:
        """Executed pose actions of an arm action which smooths them, else None."""
        return getattr(self.arm, "smoothed_pose_actions", None)

    def snap_target(self):
        """Put the gizmo on the gripper."""
        if self.gizmo is None:
            return
        pos, quat = self.ee_pose()
        root = self.arm._asset.data.root_pose_w.torch
        pos, quat = math_utils.combine_frame_transforms(root[:, :3], root[:, 3:], pos, quat)
        self.gizmo[:] = wp.transform(wp.vec3(*pos[0].tolist()), wp.quat(*quat[0].tolist()))

    def speed(self) -> float:
        """Speed of the fastest joint of all articulations."""
        return max(
            (float(a.data.joint_vel.torch.abs().max()) for a in self.env.scene.articulations.values()), default=0.0
        )

    def snap_upright(self):
        """Point the tool axis of the gizmo straight down, keeping its yaw."""
        if self.gizmo is None:
            return
        from tacex_tasks.assembly.mdp.actions import limit_tilt

        quat = torch.tensor(list(self.gizmo)[3:], dtype=torch.float32)[None]
        quat = limit_tilt(quat, 0.0)[0]
        self.gizmo[:] = wp.transform(wp.transform_get_translation(self.gizmo), wp.quat(*quat.tolist()))

    def key_down(self, key: str) -> bool:
        return not self.viewer.gui.should_ignore_keyboard_input() and self.viewer.is_key_down(key)

    def jog(self, dt: float):
        """Move the gizmo with the keyboard, horizontally relative to the camera or in the local frame."""
        if self.gizmo is None:
            return
        front = self.viewer.camera.get_front()
        forward = torch.tensor([front[0], front[1], 0.0])
        forward /= forward.norm().clamp_min(1e-6)
        right = torch.tensor([forward[1], -forward[0], 0.0])
        up = torch.tensor([0.0, 0.0, 1.0])
        if self.local_frame:
            # I/K along x, J/L along y, U/O against and along z, the tool axis
            quat = torch.tensor(list(self.gizmo)[3:], dtype=torch.float32)
            forward, right, up = math_utils.matrix_from_quat(quat).T * torch.tensor([[1.0], [-1.0], [-1.0]])
        delta = torch.zeros(3)
        for key, direction in zip("ikljuo", (forward, -forward, right, -right, up, -up)):
            if self.key_down(key):
                delta += direction
        if delta.any():
            speed = self.jog_speed * (0.2 if self.key_down("shift") else 1.0)
            pos = torch.tensor(list(self.gizmo)[:3]) + delta * speed * dt
            self.gizmo[:] = wp.transform(wp.vec3(*pos.tolist()), wp.transform_get_rotation(self.gizmo))

    def frozen(self) -> bool:
        paused = self.episode_mode and self.episode == "paused"
        return paused or (self.move_only and not (self.move_button or self.key_down("m")))

    def play_pause(self):
        if self.episode == "running":
            self.episode = "paused"
            return
        if self.episode != "paused":
            # a new episode from the current state, so that the start pose can be chosen by hand
            self.mark_reset()
            self.env.episode_length_buf[:] = 0
            self.episode_steps = 0
            self.sums = {}
            if self.record is not None:
                self.record.update(self.start_state())
        self.episode = "running"

    def recording_active(self) -> bool:
        """Whether steps are added to the recording."""
        return self.record is not None and (not self.episode_mode or self.episode == "running")

    def teleop_action(self) -> torch.Tensor:
        """The values of the sliders, with the arm action which moves the gripper towards the gizmo."""
        action = self.manual.clone()
        if self.gizmo is None:
            return action
        target = torch.tensor(list(self.gizmo), dtype=torch.float32, device=self.env.device)[None]
        root = self.arm._asset.data.root_pose_w.torch
        target_pos, target_quat = math_utils.subtract_frame_transforms(
            root[:, :3], root[:, 3:], target[:, :3], target[:, 3:]
        )
        pos, quat = self.ee_pose()
        delta = math_utils.quat_unique(math_utils.quat_mul(target_quat, math_utils.quat_conjugate(quat)))
        pose_delta = torch.cat((target_pos - pos, math_utils.axis_angle_from_quat(delta)), dim=-1)
        i, end = self.arm_start, self.arm_start + self.arm_dim
        if hasattr(self.arm, "_ik_controller"):
            controller = self.arm._ik_controller.cfg
            if controller.use_relative_mode:
                command = pose_delta[:, : self.arm_dim]
            else:
                command = torch.cat((target_pos, target_quat), dim=-1)[:, : self.arm_dim]
            # the term applies ``action * scale + offset``
            raw = (command - self.arm._offset) / self.arm._scale
            action[:, i:end] = raw.clamp(-1.0, 1.0) if controller.use_relative_mode else raw
            return action
        scale = pose_delta.new_tensor([self.arm.cfg.position_scale] * 3 + [self.arm.cfg.rotation_scale] * 3)
        command = (pose_delta / scale).clamp(-1.0, 1.0)
        if self.arm.cfg.unidirectional_yaw:
            # inverse of the mapping of the action term, counterclockwise turns become holding the yaw
            hold = self.arm.cfg.yaw_hold_below
            command[:, 5] = (hold - command[:, 5] * (1.0 - hold)).clamp(-1.0, 1.0)
        # Undo the smoothing of the action term, so that the target of the controller is the gizmo. Feeding back the
        # measured pose through the filter makes the arm oscillate with growing amplitude.
        ema = self.arm.cfg.ema_factor
        action[:, i : i + 6] = ((command - (1.0 - ema) * self.smoothed_actions()) / ema).clamp(-1.0, 1.0)
        return action

    def step(self, action: torch.Tensor) -> bool:
        """Step the env and return whether it terminated."""
        obs = self.obs
        # a trimmed recording starts with the state before the first step in which the robot moves
        if self.recording_active() and self.trim_idle and not self.record["actions"]:
            self.record.update(self.start_state())
        self.obs, _, terminated, truncated, _ = self.env.step(action)
        rewards = self.env.reward_manager
        step_rewards = rewards._step_reward[0].cpu().clone()
        for name, value in zip(rewards.active_terms, step_rewards.tolist()):
            self.sums[name] = self.sums.get(name, 0.0) + value * self.env.step_dt
        moving = self.speed() > self.idle_speed
        if self.recording_active() and (moving or self.record["actions"] or not self.trim_idle):
            self.record["moving"].append(torch.tensor(moving))
            if self.smoothed_actions() is not None:
                self.record.setdefault("executed_pose_actions", []).append(clone(self.smoothed_actions())[0])
            self.record["actions"].append(action[0].cpu().clone())
            if "obs" in self.record:
                self.record["obs"].append(clone(obs))
            if "rewards" in self.record:
                self.record["rewards"].append(step_rewards)
            if "offsets_mm" in self.record:
                self.record["offsets_mm"].append(self.offsets())
        if terminated.any() or truncated.any():
            print("[teleop] the env terminated and reset")
            self.stop_recording()
            self.snap_target()
            self.episode = "ready"
            return True
        if self.replaying or (self.episode_mode and self.episode == "running"):
            self.episode_steps += 1
        if self.episode_mode and self.episode == "running" and self.episode_steps >= self.env.max_episode_length:
            self.episode = "done"
            self.stop_recording()
        return False

    def has_offsets(self) -> bool:
        return "progress_context" in self.env.termination_manager.active_terms

    def offsets(self) -> torch.Tensor:
        """Height above and sideways distance to the assembled pose [mm]."""
        if not self.has_offsets():
            return torch.zeros(2)
        context = self.env.termination_manager.get_term_cfg("progress_context").func
        return 1000.0 * torch.stack((context.z_distance[0], context.xy_distance[0])).cpu()

    """Reset, record and replay"""

    def mark_reset(self):
        if "live_plot_windows" in self.env.event_manager.active_terms.get("interval", []):
            self.env.event_manager.get_term_cfg("live_plot_windows").func.mark_reset()

    def reset(self):
        self.stop_recording()
        self.mark_reset()
        self.obs, _ = self.env.reset()
        self.env.termination_manager.compute()  # offsets of the new state
        self.snap_target()
        self.sums = {}
        self.episode, self.episode_steps = "ready", 0

    def start_state(self) -> dict:
        """What a replay needs to start from the current state."""
        noise = getattr(self.env, "_fixed_position_noise", None)
        return {
            "state": clone(self.env.scene.get_state(is_relative=True)),
            "fixed_position_noise": None if noise is None else noise.cpu().clone(),
            "smoothed_actions": None if self.smoothed_actions() is None else clone(self.smoothed_actions()),
        }

    def start_recording(self):
        self.record = {
            "task": args.task,
            "step_dt": self.env.step_dt,
            "reward_names": list(self.env.reward_manager.active_terms),
            **self.start_state(),
            "actions": [],
            "moving": [],
        }
        for option, key in (("obs", "obs"), ("rewards", "rewards"), ("offsets", "offsets_mm")):
            if option in self.record_options and (option != "offsets" or self.has_offsets()):
                self.record[key] = []

    def stop_recording(self):
        record, self.record = self.record, None
        if record is None:
            return
        if self.trim_idle:
            end = max((i + 1 for i, moving in enumerate(record["moving"]) if moving), default=0)
            for key in ("actions", "executed_pose_actions", "moving", "obs", "rewards", "offsets_mm"):
                if key in record:
                    del record[key][end:]
        if not record["actions"]:
            print("[teleop] nothing recorded, the robot did not move")
            return
        if "obs" in record:
            obs = record["obs"]
            record["obs"] = {k: torch.cat([o[k] for o in obs]) for k, v in obs[0].items() if torch.is_tensor(v)}
        for key in ("actions", "executed_pose_actions", "moving", "rewards", "offsets_mm"):
            if key in record:
                record[key] = torch.stack(record[key])
        os.makedirs(args.record_dir, exist_ok=True)
        self.last_file = os.path.join(args.record_dir, f"{datetime.now():%Y-%m-%d_%H-%M-%S}.pt")
        torch.save(record, self.last_file)
        print(f"[teleop] saved {len(record['actions'])} steps to {self.last_file}")

    def replay(self, path: str):
        """Apply the recorded actions from the recorded start state and compare the rewards."""
        record = torch.load(path, weights_only=True)
        if record["task"] != args.task:
            print(f"[teleop] {path} was recorded with {record['task']}, not replayed")
            return
        self.stop_recording()
        self.mark_reset()
        self.env.reset_to(to_device(record["state"], self.env.device), self.env_ids, is_relative=True)
        # restoring the state also sets the finger targets to the finger positions, which would open the grip
        events = self.env.event_manager
        if "close_gripper" in events.active_terms.get("reset", []):
            term = events.get_term_cfg("close_gripper")
            term.func(self.env, self.env_ids, **term.params)
        if record["fixed_position_noise"] is not None:
            self.env._fixed_position_noise[:] = record["fixed_position_noise"].to(self.env.device)
        if self.smoothed_actions() is not None and record["smoothed_actions"] is not None:
            self.arm._smoothed_pose_actions[:] = record["smoothed_actions"].to(self.env.device)
        self.obs = self.env.observation_manager.compute()
        self.sums = {}
        steps = 0
        self.replaying = True
        self.episode, self.episode_steps = "ready", 0
        for action in record["actions"]:
            if "stop_replay" in self.requests:
                self.requests.remove("stop_replay")
                break
            if self.viewer is not None and not self.viewer.is_running():
                break
            start = time.time()
            done = self.step(action.to(self.env.device)[None])
            steps += 1
            if done:
                break
            if self.viewer is not None:
                time.sleep(max(0.0, self.env.step_dt - (time.time() - start)))
        self.replaying = False
        self.episode = "done"
        self.snap_target()

        print(f"\n[replay] {path}: {steps} of {len(record['actions'])} steps")
        print(f"{'reward sum':<22}{'recorded':>12}{'replayed':>12}")
        recorded = {}
        if "rewards" in record:
            recorded = dict(zip(record["reward_names"], (record["rewards"].sum(dim=0) * record["step_dt"]).tolist()))
        for name in dict.fromkeys([*recorded, *self.sums]):
            old, new = (f"{values[name]:12.3f}" if name in values else f"{'-':>12}" for values in (recorded, self.sums))
            print(f"{name:<22}{old}{new}")
        if self.has_offsets():
            new = self.offsets().tolist()
            old = record["offsets_mm"][-1].tolist() if "offsets_mm" in record else None
            for i, label in enumerate(("final height [mm]", "final sideways [mm]")):
                before = f"{old[i]:12.1f}" if old else f"{'-':>12}"
                print(f"{label:<22}{before}{new[i]:12.1f}")
        print(flush=True)

    """Reward parameters"""

    def reward_params(self) -> dict:
        """Weight and float parameters of every reward term, including the defaults of the term function."""
        result = {}
        for name in self.env.reward_manager.active_terms:
            cfg = self.env.reward_manager.get_term_cfg(name)
            defaults = inspect.signature(cfg.func).parameters.values()
            params = {p.name: p.default for p in defaults if isinstance(p.default, float)}
            params.update({key: value for key, value in cfg.params.items() if isinstance(value, float)})
            result[name] = {"weight": float(cfg.weight), "params": params}
        return result

    def set_reward_params(self, values: dict):
        for name, term in values.items():
            cfg = self.env.reward_manager.get_term_cfg(name)
            cfg.weight = term["weight"]
            cfg.params.update(term["params"])

    """UI, the callbacks only store requests since the env can't be stepped or reset while drawing"""

    def draw_window_toggles(self, imgui):
        if imgui.collapsing_header("Teleop windows"):
            for name in self.windows:
                _, self.windows[name] = imgui.checkbox(name, self.windows[name])

    def draw_controls_help(self, imgui):
        if not imgui.collapsing_header("Teleop controls"):
            return
        if self.gizmo is not None:
            imgui.text("Drag the gizmo: move the target")
            if self.local_frame:
                imgui.text("I / K: +x / -x of the gripper")
                imgui.text("J / L: +y / -y of the gripper")
                imgui.text("U / O: retract / advance (-z / +z)")
            else:
                imgui.text("I / K: forward / back")
                imgui.text("J / L: left / right")
                imgui.text("U / O: up / down")
            imgui.text("Shift (hold): jog 5x slower")
        imgui.text("M (hold): move, in hold mode")

    def draw_ui(self, imgui):
        self.move_button = self.move_button and self.windows["Teleop"]
        if self.windows["Teleop"]:
            self.draw_teleop(imgui)
        if self.windows["Reward tuning"]:
            self.draw_reward_tuning(imgui)
        if self.windows["Actions"]:
            self.draw_action_sliders(imgui)

    def draw_teleop(self, imgui):
        scale = self.viewer.gui.ui.dpi_scale
        imgui.set_next_window_pos(imgui.ImVec2(600.0 * scale, 0.0), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(300.0 * scale, 560.0 * scale), imgui.Cond_.first_use_ever)
        self.move_button = False
        expanded, self.windows["Teleop"] = begin_window(imgui, "Teleop", WINDOW_TINTS["Teleop"])
        if expanded:
            self.draw_controls_help(imgui)
            self.draw_episode(imgui)
            recording = self.record is not None
            imgui.begin_disabled(recording)
            if imgui.button("Start recording"):
                self.requests.append("start")
            imgui.end_disabled()
            imgui.same_line()
            imgui.begin_disabled(not recording)
            if imgui.button("Stop and save"):
                self.requests.append("stop")
            imgui.end_disabled()
            if recording:
                imgui.same_line()
                waiting = self.episode_mode and self.episode != "running"
                imgui.text(f"{len(self.record['actions'])} steps" + (", waiting for play" if waiting else ""))
            if imgui.button("Reset env"):
                self.requests.append("reset")
            if self.gizmo is not None:
                imgui.same_line()
                if imgui.button("Gizmo to gripper"):
                    self.requests.append("snap")
            self.draw_replay(imgui)
            if self.has_offsets():
                height, sideways = self.offsets().tolist()
                imgui.text(f"height {height:.1f} mm, sideways {sideways:.1f} mm")
            if self.gizmo is not None:
                if imgui.button("Snap upright"):
                    self.snap_upright()
                imgui.same_line()
                _, self.keep_upright = imgui.checkbox("Keep upright", self.keep_upright)
                _, self.local_frame = imgui.checkbox("Move in gripper frame", self.local_frame)
            imgui.separator()
            _, self.move_only = imgui.checkbox("Move only while held", self.move_only)
            self.move_button = False
            if self.move_only:
                imgui.button("Hold to move (M)")
                self.move_button = imgui.is_item_active()
            _, self.jog_speed = imgui.slider_float("jog speed [m/s]", self.jog_speed, 0.005, 0.2)
            imgui.separator()
            _, self.trim_idle = imgui.checkbox("Trim idle start/end", self.trim_idle)
            _, self.idle_speed = imgui.drag_float("idle below", self.idle_speed, 0.002, 0.0, 1.0, "%.3f")
            imgui.text(f"joint speed {self.speed():.3f}")
            imgui.text("Record besides the trajectory:")
            for option in ("obs", "rewards", "offsets") if self.has_offsets() else ("obs", "rewards"):
                changed, checked = imgui.checkbox(option, option in self.record_options)
                if changed:
                    self.record_options ^= {option}
                imgui.same_line()
            imgui.new_line()
        imgui.end()

    def draw_episode(self, imgui):
        """Play / pause button and the timeline of the episode."""
        changed, self.episode_mode = imgui.checkbox("Manual episodes", self.episode_mode)
        if changed:
            self.episode, self.episode_steps = "ready", 0
        if not self.episode_mode:
            return
        size = imgui.get_frame_height() * 1.6
        corner = imgui.get_cursor_screen_pos()
        imgui.begin_disabled(self.replaying)
        if imgui.button("##play_pause", imgui.ImVec2(size, size)):
            self.requests.append("play")
        imgui.end_disabled()
        # the font has no play and pause symbols, so they are drawn
        draw, white = imgui.get_window_draw_list(), imgui.get_color_u32(imgui.Col_.text)
        point = lambda x, y: imgui.ImVec2(corner.x + x * size, corner.y + y * size)  # noqa: E731
        if self.episode == "running":
            draw.add_rect_filled(point(0.3, 0.25), point(0.43, 0.75), white)
            draw.add_rect_filled(point(0.57, 0.25), point(0.7, 0.75), white)
        else:
            draw.add_triangle_filled(point(0.33, 0.22), point(0.33, 0.78), point(0.78, 0.5), white)
        imgui.same_line()
        steps, total = self.episode_steps, self.env.max_episode_length
        dt = self.env.step_dt
        imgui.progress_bar(min(steps / total, 1.0), imgui.ImVec2(-1, size), f"{steps * dt:.1f} / {total * dt:.1f} s")

    def draw_replay(self, imgui):
        """Select one of the recordings in ``--record_dir`` (newest first) and replay it."""
        files = []
        if os.path.isdir(args.record_dir):
            files = sorted((f for f in os.listdir(args.record_dir) if f.endswith(".pt")), reverse=True)
        current = os.path.basename(self.last_file) if self.last_file else ""
        if imgui.begin_combo("recording", current):
            for name in files:
                if imgui.selectable(name, name == current)[0]:
                    self.last_file = os.path.join(args.record_dir, name)
            imgui.end_combo()
        if self.replaying:
            if imgui.button("Stop replay"):
                self.requests.append("stop_replay")
        elif self.last_file and imgui.button("Replay"):
            self.requests.append("replay")

    def draw_reward_tuning(self, imgui):
        scale = self.viewer.gui.ui.dpi_scale
        imgui.set_next_window_pos(imgui.ImVec2(600.0 * scale, 565.0 * scale), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(300.0 * scale, 200.0 * scale), imgui.Cond_.first_use_ever)
        expanded, self.windows["Reward tuning"] = begin_window(imgui, "Reward tuning", WINDOW_TINTS["Reward tuning"])
        if expanded:
            names = self.env.reward_manager.active_terms
            current = dict(zip(names, self.env.reward_manager._step_reward[0].tolist()))
            for name, term in self.reward_params().items():
                # "###" keeps the header open while the value in its label changes
                if not imgui.collapsing_header(f"{name}: {current[name]:.3g}###{name}"):
                    continue
                cfg = self.env.reward_manager.get_term_cfg(name)
                changed, value = imgui.drag_float(f"weight##{name}", term["weight"], 0.5)
                if changed:
                    cfg.weight = value
                for key, old in term["params"].items():
                    speed = max(abs(old) * 0.01, 1e-4)
                    changed, value = imgui.drag_float(f"{key}##{name}", old, speed, format="%.4f")
                    if changed:
                        cfg.params[key] = value
            imgui.separator()
            imgui.text(f"total per step: {float(self.env.reward_manager._reward_buf[0]) / self.env.step_dt:.3f}")
            if imgui.button("Save values"):
                self.requests.append("save")
        imgui.end()

    def draw_action_sliders(self, imgui):
        scale = self.viewer.gui.ui.dpi_scale
        driven = range(self.arm_start, self.arm_start + self.arm_dim) if self.gizmo is not None else range(0)
        if self.gizmo is not None and hasattr(self.arm, "tracker"):
            driven = range(self.arm_start, self.arm_start + 6)  # stiffness actions keep their sliders
        manual = [i for i in range(len(self.action_names)) if i not in driven]
        if not manual:
            return
        imgui.set_next_window_pos(imgui.ImVec2(600.0 * scale, 770.0 * scale), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(300.0 * scale, 160.0 * scale), imgui.Cond_.first_use_ever)
        expanded, self.windows["Actions"] = begin_window(imgui, "Actions", WINDOW_TINTS["Actions"])
        if expanded:
            if imgui.button("Zero all"):
                self.manual.zero_()
            for i in manual:
                changed, value = imgui.slider_float(self.action_names[i], float(self.manual[0, i]), -1.0, 1.0)
                if changed:
                    self.manual[0, i] = value
        imgui.end()

    def handle_requests(self):
        while self.requests:
            request = self.requests.pop(0)
            if request == "start":
                self.start_recording()
            elif request == "stop":
                self.stop_recording()
            elif request == "reset":
                self.reset()
            elif request == "play":
                self.play_pause()
            elif request == "snap":
                self.snap_target()
            elif request == "replay":
                self.replay(self.last_file)
            elif request == "save":
                os.makedirs(args.record_dir, exist_ok=True)
                path = os.path.join(args.record_dir, f"reward_params_{datetime.now():%Y-%m-%d_%H-%M-%S}.json")
                text = json.dumps(self.reward_params(), indent=2)
                with open(path, "w") as file:
                    file.write(text)
                print(f"[teleop] reward values, saved to {path}:\n{text}", flush=True)


def main():
    env_cfg, _ = resolve_task_config(args.task, None, play_mode=True, overrides=hydra_args)
    env_cfg.scene.num_envs = 1
    # no resets while driving
    if getattr(env_cfg.terminations, "time_out", None) is not None:
        env_cfg.terminations.time_out = None
    # sampling a large bank of reset states takes many minutes with a single env
    bank = getattr(env_cfg.events, "reset_strategies", None)
    if bank is not None and "state_table_size" in bank.params:
        bank.params["state_table_size"] = 16

    events = getattr(env_cfg, "events", None)
    if events is not None and not hasattr(events, "live_plot_windows"):
        events.live_plot_windows = EventTermCfg(
            func=LivePlotWindows, mode="interval", interval_range_s=(0.0, 0.0), params={}
        )

    if not args.replay and "newton_gl" not in str(args.visualizer):
        sys.exit("Driving by hand needs the Newton viewer: --viz newton_gl")

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg).unwrapped
        if not hasattr(env, "reward_manager"):
            env.close()
            sys.exit(f"{args.task} is not a manager-based env.")
        with torch.inference_mode(), contextlib.suppress(KeyboardInterrupt):
            teleop = Teleop(env)
            if args.reward_params:
                with open(args.reward_params) as file:
                    teleop.set_reward_params(json.load(file))
            if args.replay:
                teleop.replay(args.replay)
            while teleop.viewer is not None and teleop.viewer.is_running():
                start = time.time()
                teleop.handle_requests()
                teleop.jog(env.step_dt)
                if teleop.keep_upright:
                    teleop.snap_upright()
                if teleop.frozen():
                    env.sim.render()
                    time.sleep(env.step_dt)
                    continue
                if teleop.step(teleop.teleop_action()):
                    teleop.sums = {}
                time.sleep(max(0.0, env.step_dt - (time.time() - start)))
            teleop.stop_recording()
        env.close()


if __name__ == "__main__":
    sys.exit(main())

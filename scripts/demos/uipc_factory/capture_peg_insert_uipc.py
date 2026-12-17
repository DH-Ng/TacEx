"""Renders close-up images of the UIPC peg insertion with the GelSight Mini tactile image as inset.

Runs a trained rl_games policy (or zero actions) in ``TacEx-Factory-Uipc-PegInsert-Direct-Tactile-v0`` and saves at the
given env steps: the viewport image, the tactile images of both sensors and a composite (viewport + tactile window).
Rendering is offscreen (render_mode="rgb_array").

Usage:
    timeout 1200 python scripts/demos/uipc_factory/capture_peg_insert_uipc.py --headless --enable_cameras \
        --checkpoint logs/rl_games/Factory/peg_insert_uipc_tactile/nn/Factory.pth --steps 20 40 60
"""

import argparse
import contextlib
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="TacEx-Factory-Uipc-PegInsert-Direct-Tactile-v0")
parser.add_argument("--checkpoint", default=None, help="rl_games checkpoint. None: zero actions.")
parser.add_argument("--steps", type=int, nargs="+", default=[20, 40, 60], help="Env steps at which to capture.")
parser.add_argument("--out_dir", default="logs/figures/uipc_peg_insert")
parser.add_argument("--distance", type=float, default=0.11, help="Camera distance to the gelpad gap [m].")
parser.add_argument("--elevation", type=float, default=20.0, help="Camera elevation above the horizon [deg].")
parser.add_argument("--azimuth", type=float, default=25.0, help="Camera rotation away from edge-on view of the gap [deg].")
parser.add_argument("--lookat_z", type=float, default=-0.012, help="Look-at height relative to the TCP [m].")
parser.add_argument("--resolution", type=int, nargs=2, default=[1500, 930])
parser.add_argument("--sensor", default="left", choices=["left", "right"], help="Sensor shown in the inset.")
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)
args = parser.parse_args()
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args))
import omni.kit.app

app = omni.kit.app.get_app()

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

import tacex_tasks  # noqa: F401


def to_uint8(img: torch.Tensor) -> np.ndarray:
    img = img.detach().float().cpu().numpy()
    if img.max() <= 1.5:
        img = img * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def load_policy(env, checkpoint: str):
    """Returns a function obs -> actions of the rl_games player (as in play.py)."""
    from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    agent_cfg = load_cfg_from_registry(args.task, "rl_games_cfg_entry_point")
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", np.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", np.inf)
    wrapped = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: RlGamesGpuEnv(config_name, num_actors, **kw))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wrapped})
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = checkpoint
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    runner = Runner()
    runner.load(agent_cfg)
    agent = runner.create_player()
    agent.restore(checkpoint)
    agent.reset()
    return wrapped, agent


def tactile_window(tactile: np.ndarray, title: str, width: int) -> Image.Image:
    """Tactile image in a frame that looks like the sensor window of the GUI."""
    pad, bar = max(4, width // 60), max(28, width // 12)
    h = int(round(width * tactile.shape[0] / tactile.shape[1]))
    img = Image.fromarray(tactile).resize((width, h), Image.BILINEAR)
    win = Image.new("RGB", (width + 2 * pad, h + bar + pad), (68, 68, 68))
    win.paste((40, 40, 40), (0, 0, win.width, bar))
    win.paste(img, (pad, bar))
    draw = ImageDraw.Draw(win)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", int(bar * 0.6))
    except OSError:
        font = ImageFont.load_default()
    tri = bar * 0.3
    x0, y0 = pad + 2, bar / 2
    draw.polygon([(x0, y0 - tri / 2), (x0 + tri, y0 - tri / 2), (x0 + tri / 2, y0 + tri / 2)], fill=(230, 230, 230))
    text_x, text_right = int(x0 + tri + bar * 0.4), win.width - bar
    while draw.textlength(title, font=font) > text_right - text_x and len(title) > 4:
        title = title[:-2]
    draw.text((text_x, y0), title, fill=(230, 230, 230), font=font, anchor="lm")
    c, r = win.width - bar / 2, bar * 0.22
    draw.line([(c - r, y0 - r), (c + r, y0 + r)], fill=(230, 230, 230), width=2)
    draw.line([(c - r, y0 + r), (c + r, y0 - r)], fill=(230, 230, 230), width=2)
    return win


def set_camera(u):
    """Looks edge-on into the gap between the gelpads (rotated by --azimuth), so both gelpads and the peg are seen."""
    left = np.asarray(u._uipc_gelpad_left._sim_nodal_positions_w())
    right = np.asarray(u._uipc_gelpad_right._sim_nodal_positions_w())
    axis = right.mean(axis=0) - left.mean(axis=0)
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    az, el = np.deg2rad(args.azimuth), np.deg2rad(args.elevation)
    horizontal = np.cos(az) * side + np.sin(az) * axis
    direction = np.cos(el) * horizontal + np.sin(el) * np.array([0.0, 0.0, 1.0])
    lookat = u.fingertip_midpoint_pos[0].cpu().numpy() + np.array([0.0, 0.0, args.lookat_z])
    eye = lookat + args.distance * direction
    u.viewport_camera_controller.update_view_location(eye=tuple(eye), lookat=tuple(lookat))


def main():
    env_cfg = parse_env_cfg(args.task, num_envs=1)
    env_cfg.seed = args.seed
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.resolution = tuple(args.resolution)
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
    u = env.unwrapped
    sensor = u.gsmini_left if args.sensor == "left" else u.gsmini_right
    os.makedirs(args.out_dir, exist_ok=True)

    if args.checkpoint:
        wrapped, agent = load_policy(env, args.checkpoint)
        obs = wrapped.reset()
        obs = obs["obs"] if isinstance(obs, dict) else obs
        _ = agent.get_batch_size(obs, 1)
    else:
        env.reset()

    for step in range(1, max(args.steps) + 1):
        with torch.inference_mode():
            if args.checkpoint:
                actions = agent.get_action(agent.obs_to_torch(obs), is_deterministic=True)
                obs, _, _, _ = wrapped.step(actions)
                obs = obs["obs"] if isinstance(obs, dict) else obs
            else:
                env.step(torch.zeros((1, u.cfg.action_space), device=u.device))
        if step not in args.steps:
            continue
        set_camera(u)
        for _ in range(3):  # let the renderer pick up the new camera pose
            u.sim.render()
        view = u.render()
        if view is None or view.size == 0:
            print(f"[WARN] step {step}: empty render")
            continue
        view = Image.fromarray(view[..., :3])
        tactile = {name: to_uint8(s.data.output["tactile_rgb"][0]) for name, s in
                   (("left", u.gsmini_left), ("right", u.gsmini_right))}
        for name, img in tactile.items():
            Image.fromarray(img).save(f"{args.out_dir}/step{step:04d}_tactile_{name}.png")
        view.save(f"{args.out_dir}/step{step:04d}_view.png")
        win = tactile_window(tactile[args.sensor], sensor.cfg.prim_path.replace(".*", "0"), view.width // 3)
        comp = view.copy()
        comp.paste(win, (int(view.width * 0.17), view.height - win.height - int(view.height * 0.03)))
        comp.save(f"{args.out_dir}/step{step:04d}_composite.png")
        depth = sensor.indentation_depth[0].item() if hasattr(sensor, "indentation_depth") else float("nan")
        print(f"[CAPTURE] step {step}: saved, indentation {args.sensor} = {depth:.5f}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation.close()

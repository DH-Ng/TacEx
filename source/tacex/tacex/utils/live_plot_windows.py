"""Floating live plot windows for manager-based envs in the Newton GL viewer.

Add :class:`LivePlotWindows` to the events of an env config::

    self.events.live_plot_windows = EventTerm(
        func=LivePlotWindows, mode="interval", interval_range_s=(0.0, 0.0), params={}
    )

It does nothing without the Newton GL viewer.
"""

from __future__ import annotations

import math
import numpy as np
import torch
from dataclasses import dataclass

from isaaclab.managers import ManagerTermBase


@dataclass
class _Plot:
    name: str
    unit: str = ""
    bound: float | None = None
    """Largest magnitude the signal can have, if known. Used for the y range."""
    refs: tuple[float, ...] = ()
    """Values marked with a horizontal line, besides 0."""
    visible: bool = False


def begin_window(imgui, title: str, tint: tuple[float, float, float] | None = None) -> tuple[bool, bool]:
    """``imgui.begin`` with a button to collapse and one to close the window. Returns (expanded, open).

    ``tint`` (RGB) colors the background and, brighter, the title bar.
    """
    style = imgui.get_style()
    previous = style.window_menu_button_position
    style.window_menu_button_position = imgui.Dir.left
    colors = []
    if tint is not None:
        colors = [(imgui.Col_.window_bg, 1.0)]
        colors += [(c, 2.0) for c in (imgui.Col_.title_bg, imgui.Col_.title_bg_active, imgui.Col_.title_bg_collapsed)]
    for color, brightness in colors:
        imgui.push_style_color(color, imgui.ImVec4(*(min(brightness * v, 1.0) for v in tint), 0.95))
    expanded, opened = imgui.begin(title, True)
    imgui.pop_style_color(len(colors))  # background and title bar are drawn by ``begin``
    style.window_menu_button_position = previous
    return expanded, opened


class LivePlotWindows(ManagerTermBase):
    """One window per reward term, action and assembly offset, with the history of the selected env.

    It is an interval event with an interval of 0, which is called once per env step, after the rewards and resets. All
    envs are recorded, so switching the env also shows its past. Red vertical lines mark the last step of an episode.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._viewer = None
        self._count = 0
        self._env_id = 0
        self._window = 500
        self._full_range = True
        self._tile = True

    def __call__(self, env, env_ids, history: int = 2000):
        if not self.setup(history):
            return
        row = self._count % len(self._values)
        self._values[row] = self._sample().cpu().numpy()
        # the reset happened already, so this sample is the last one of the old episode
        self._resets[row] = (self._env.episode_length_buf == 0).cpu().numpy()
        self._count += 1

    def mark_reset(self, env_id: int = 0):
        """Mark the last sample as the end of an episode, for resets from outside of a step."""
        if self._viewer is not None and self._count > 0:
            self._resets[(self._count - 1) % len(self._resets), env_id] = True

    def setup(self, history: int = 2000) -> bool:
        """Register the windows with the viewer, done with the first step otherwise. False without a Newton viewer."""
        if self._viewer is not None:
            return True
        for visualizer in self._env.sim.visualizers:
            viewer = getattr(visualizer, "_viewer", None)
            if getattr(viewer, "_implot", None) is not None:
                break
        else:
            return False

        env = self._env
        self._plots = []
        for name in env.reward_manager.active_terms:
            weight = env.reward_manager.get_term_cfg(name).weight
            visible = name in ("keypoint_fine", "engaged", "success")
            self._plots.append(_Plot(f"reward/{name}", bound=abs(weight), visible=visible))
        if not any(plot.visible for plot in self._plots):
            for plot in self._plots[:6]:
                plot.visible = True
        self._plots.append(_Plot("reward/total (per step)"))
        self._context = None
        if "progress_context" in env.termination_manager.active_terms:
            self._context = env.termination_manager.get_term_cfg("progress_context").func
            # hole top, engaged and inserted height, and the largest offset which counts as centred
            self._plots.append(_Plot("offset/height", "mm", refs=(1.0, 22.5, 25.0), visible=True))
            self._plots.append(_Plot("offset/sideways", "mm", refs=(2.5,), visible=True))
        for i in range(env.action_manager.total_action_dim):
            self._plots.append(_Plot(f"action/{i}", bound=1.0))

        self._values = np.zeros((history, env.num_envs, len(self._plots)), dtype=np.float32)
        self._resets = np.zeros((history, env.num_envs), dtype=bool)
        self._viewer = viewer
        viewer.register_ui_callback(self._draw, position="free")
        viewer.register_ui_callback(self._draw_settings, position="panel")
        return True

    def _sample(self) -> torch.Tensor:
        env = self._env
        columns = [env.reward_manager._step_reward, env.reward_buf[:, None]]
        if self._context is not None:
            columns.append(1000.0 * torch.stack((self._context.z_distance, self._context.xy_distance), dim=1))
        columns.append(env.action_manager.action)
        return torch.cat(columns, dim=1)

    def _draw(self, imgui):
        scale = self._viewer.gui.ui.dpi_scale
        length = min(self._count, len(self._values), self._window)
        if length == 0:
            return
        steps = np.arange(self._count - length, self._count)
        rows = steps % len(self._values)
        xs = steps.astype(np.float32)
        resets = xs[self._resets[rows, self._env_id]]

        visible = [(i, plot) for i, plot in enumerate(self._plots) if plot.visible]
        display = imgui.get_io().display_size
        columns = 1 if len(visible) <= 3 else 2
        left = 0.55 * display.x  # leave the robot in the middle of the view free
        width = (display.x - left) / columns
        height = max(150.0, display.y / max(1, math.ceil(len(visible) / columns)))
        for n, (i, plot) in enumerate(visible):
            cond = imgui.Cond_.always if self._tile else imgui.Cond_.first_use_ever
            imgui.set_next_window_pos(imgui.ImVec2(left + width * (n % columns), height * (n // columns)), cond)
            imgui.set_next_window_size(imgui.ImVec2(width, height), cond)
            expanded, plot.visible = begin_window(imgui, f"{plot.name}##live_plot")
            if expanded:
                self._draw_plot(imgui, plot, xs, self._values[rows, self._env_id, i].copy(), resets)
            imgui.end()
        self._tile = False

    def _draw_settings(self, imgui):
        """Section in the sidebar of the viewer."""
        if not imgui.collapsing_header("Plot windows"):
            return
        _, env_id = imgui.input_int("Env", self._env_id)
        self._env_id = min(max(env_id, 0), self._env.num_envs - 1)
        _, self._window = imgui.slider_int("Steps shown", self._window, 50, len(self._values))
        _, self._full_range = imgui.checkbox("y axis up to the max", self._full_range)
        if imgui.button("Tile windows"):
            self._tile = True
        imgui.same_line()
        if imgui.button("Hide all"):
            for plot in self._plots:
                plot.visible = False
        for plot in self._plots:
            _, plot.visible = imgui.checkbox(plot.name, plot.visible)

    def _draw_plot(self, imgui, plot: _Plot, xs: np.ndarray, values: np.ndarray, resets: np.ndarray):
        implot = self._viewer._implot
        low, high = min(0.0, float(values.min())), max(0.0, float(values.max()))
        if self._full_range:
            if plot.bound is not None:
                if low < 0.0:
                    low = min(low, -plot.bound)
                if values.max() > 0.0 or low == 0.0:
                    high = max(high, plot.bound)
            high = max((high, *plot.refs))
        if high - low < 1e-6:
            high = low + 1.0
        pad = 0.08 * (high - low)  # keeps lines at 0 and at the max away from the frame

        if plot.name.startswith("reward/") and plot.bound is not None:
            plot.bound = abs(self._env.reward_manager.get_term_cfg(plot.name.removeprefix("reward/")).weight)
        limit = f" (weight {plot.bound:g})" if plot.bound is not None else ""
        imgui.text(f"env {self._env_id}: {values[-1]:.3g} {plot.unit}{limit}")
        if not implot.begin_plot(f"##{plot.name}", imgui.ImVec2(-1, -1), implot.Flags_.no_legend.value):
            return
        implot.setup_axes("step", plot.unit)
        implot.setup_axis_limits(implot.ImAxis_.x1.value, xs[0], max(xs[-1], xs[0] + 1), implot.Cond_.always.value)
        implot.setup_axis_limits(implot.ImAxis_.y1.value, low - pad, high + pad, implot.Cond_.always.value)

        refs = implot.Spec()
        refs.flags = implot.InfLinesFlags_.horizontal.value
        refs.line_color = imgui.ImVec4(0.7, 0.7, 0.7, 0.45)
        implot.plot_inf_lines("refs", np.array((0.0, *plot.refs), dtype=np.float32), refs)
        if len(resets):
            episode_ends = implot.Spec()
            episode_ends.line_color = imgui.ImVec4(1.0, 0.3, 0.3, 0.9)
            implot.plot_inf_lines("episode end", resets, episode_ends)
        line = implot.Spec()
        line.line_color = imgui.ImVec4(0.3, 0.85, 1.0, 1.0)
        line.line_weight = 2.0
        implot.plot_line(plot.name, xs, values, line)
        implot.end_plot()

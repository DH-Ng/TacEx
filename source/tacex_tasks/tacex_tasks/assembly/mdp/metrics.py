# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Task metrics of the grasped assembly tasks, mostly for logging."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .actions import CartesianImpedanceAction
from .rewards import inserted

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def final_offset(env: ManagerBasedRLEnv, env_ids: Sequence[int], attr: str) -> float:
    """Curriculum term used for logging: the mean offset [m] from the assembled pose of the ending episodes.

    ``attr`` is ``"z_distance"`` (height) or ``"xy_distance"`` (sideways) of the ``progress_context`` term.
    """
    if env.common_step_counter == 0:
        return 0.0
    context = env.termination_manager.get_term_cfg("progress_context").func
    return getattr(context, attr)[env_ids].mean().item()


def commanded_stiffness(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> dict[str, float] | None:
    """Curriculum term used for logging: the mean stiffness of the ending episodes, per stiffness group.

    See :meth:`~.actions.CartesianImpedanceAction.mean_stiffness`. Logs nothing for fixed stiffness or other actions.
    """
    term = env.action_manager.get_term("arm_action")
    if env.common_step_counter == 0 or not isinstance(term, CartesianImpedanceAction):
        return None
    return term.mean_stiffness(env_ids) or None


def near_hole(env: ManagerBasedRLEnv, height: float) -> torch.Tensor:
    """True if the held asset is less than ``height`` above its assembled pose, wherever it is sideways."""
    return env.termination_manager.get_term_cfg("progress_context").func.z_distance < height


def inserted_rate(env: ManagerBasedRLEnv, env_ids: Sequence[int], height: float) -> float:
    """Curriculum term used for logging: the share of the ending episodes that end inserted."""
    if env.common_step_counter == 0:
        return 0.0
    return inserted(env, height)[env_ids].mean().item()

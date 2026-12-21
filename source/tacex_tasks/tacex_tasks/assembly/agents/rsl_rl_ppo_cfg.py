# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""PPO with LSTM actor and critic, after the ``rl_games`` config of the 2.x Factory task."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlRNNModelCfg


@configclass
class PegInsertPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 128
    max_iterations = 400
    save_interval = 25
    experiment_name = "tacex_peg_insert"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlRNNModelCfg(
        rnn_type="lstm",
        rnn_hidden_dim=1024,
        rnn_num_layers=2,
        hidden_dims=[512, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlRNNModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
    )
    critic = RslRlRNNModelCfg(
        rnn_type="lstm",
        rnn_hidden_dim=1024,
        rnn_num_layers=2,
        hidden_dims=[512, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        # rsl_rl does not normalize values, so ``clip_param`` would limit the critic to steps of 0.2 in raw returns
        use_clipped_value_loss=False,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=4,
        num_mini_batches=16,
        learning_rate=1.0e-4,
        schedule="fixed",  # adaptive
        gamma=0.995,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=1.0,
    )


@configclass
class GearMeshPPORunnerCfg(PegInsertPPORunnerCfg):
    experiment_name = "tacex_gear_mesh"


@configclass
class NutThreadPPORunnerCfg(PegInsertPPORunnerCfg):
    experiment_name = "tacex_nut_thread"


@configclass
class PegInsertTactilePPORunnerCfg(PegInsertPPORunnerCfg):
    experiment_name = "tacex_peg_insert_tactile"
    obs_groups = {"actor": ["policy", "tactile"], "critic": ["critic", "tactile"]}


@configclass
class GearMeshTactilePPORunnerCfg(PegInsertTactilePPORunnerCfg):
    experiment_name = "tacex_gear_mesh_tactile"


@configclass
class NutThreadTactilePPORunnerCfg(PegInsertTactilePPORunnerCfg):
    experiment_name = "tacex_nut_thread_tactile"

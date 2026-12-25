# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from ..symmetry import compute_symmetric_states


@configclass
class DeeproboticsS10RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 15
    experiment_name = "deeprobotics_s10_rough"
    empirical_normalization = False
    clip_actions = 100
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    # Required by the Isaac Lab runner config; RSL-RL 5 uses actor/critic below.
    policy = None
    actor = {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": False,
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "log",
        },
    }
    critic = {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": False,
    }
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DeeproboticsS10FlatPPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "deeprobotics_s10_flat"


@configclass
class DeeproboticsS10AirborneLowSpeedPPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    """V3 runner with exact L/R mirror symmetry data augmentation + mirror loss."""

    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 900
        self.save_interval = 50
        self.experiment_name = "deeprobotics_s10_v3_airborne"
        self.actor["distribution_cfg"]["init_std"] = 1.0
        self.algorithm.entropy_coef = 0.004
        self.algorithm.learning_rate = 1.0e-3
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.25,
            data_augmentation_func=compute_symmetric_states,
        )


@configclass
class DeeproboticsS10V4OptimalPPORunnerCfg(DeeproboticsS10AirborneLowSpeedPPORunnerCfg):
    """V4 runner with stronger mirror symmetry and lower entropy for tight low-heat convergence."""

    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 600
        self.save_interval = 40
        self.experiment_name = "deeprobotics_s10_v4_optimal"
        self.actor["distribution_cfg"]["init_std"] = 0.45
        self.algorithm.entropy_coef = 0.0025
        self.algorithm.learning_rate = 5.0e-4
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.35,
            data_augmentation_func=compute_symmetric_states,
        )

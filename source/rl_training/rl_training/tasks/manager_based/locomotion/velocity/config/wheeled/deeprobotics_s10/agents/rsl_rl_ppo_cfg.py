# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class S10AnchoredPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """RSL-RL 5.0.1 PPO config with critic-only warmup and frozen-factory teacher anchoring."""

    class_name: str = (
        "rl_training.tasks.manager_based.locomotion.velocity.config.wheeled."
        "deeprobotics_s10.anchored_ppo:S10AnchoredPPO"
    )
    critic_warmup_iters: int = 0
    teacher_onnx_path: str | None = None
    teacher_anchor_coef: float = 0.0
    teacher_obstacle_anchor_coef: float = 0.90
    teacher_anchor_mse_hinge: float = 0.025
    teacher_obstacle_anchor_mse_hinge: float = 0.015
    teacher_anchor_x_low: float = 0.35
    teacher_anchor_x_high: float = 0.50
    teacher_anchor_y_low: float = 0.42
    teacher_anchor_y_high: float = 0.52
    teacher_anchor_w_low: float = 0.64
    teacher_anchor_w_high: float = 0.80
    teacher_anchor_terrain_low: float = 0.09
    teacher_anchor_terrain_high: float = 0.17
    teacher_anchor_zero_cmd: float = 0.0
    teacher_anchor_low_speed_terrain_scale: float = 0.0
    teacher_anchor_leg_weight: float = 1.0
    teacher_anchor_wheel_weight: float = 1.25
    min_action_std: float = 0.04
    min_leg_action_std: float | None = None
    min_wheel_action_std: float | None = None
    max_action_std: float = 0.65
    max_action_std_end: float | None = None
    std_anneal_start_iter: int = 30
    std_anneal_end_iter: int = 300
    stepping_seed_coef: float = 0.0
    stepping_seed_anneal_start_iter: int = 140
    stepping_seed_anneal_end_iter: int = 200
    stepping_seed_y_min: float = 0.032
    stepping_seed_w_min: float = 0.032
    stepping_seed_y_pos: float = 0.36
    stepping_seed_y_neg: float = 0.45
    stepping_seed_w_pos: float = 0.55
    stepping_seed_w_neg: float = 0.46
    stepping_seed_stuck_vel_high_w: float = 0.030


@configclass
class DeeproboticsS10RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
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
    algorithm = S10AnchoredPpoAlgorithmCfg(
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
class DeeproboticsS10AnchorPPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    """Recipe W8-A (`champion_balanced`): Strictly zero-seed polish from W6b_A_iter200 (obs=1.60@0.005 h=[0.06,0.13] abs_x>=0.60, flat=0.25@0.025, std 0.12->0.05@25..220)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 500
        self.save_interval = 100
        self.experiment_name = "deeprobotics_s10_anchor"
        self.actor = {
            **self.actor,
            "distribution_cfg": {**self.actor["distribution_cfg"], "init_std": 0.12},
        }
        self.algorithm.learning_rate = 1.2e-4
        self.algorithm.clip_param = 0.12
        self.algorithm.entropy_coef = 0.0003
        self.algorithm.desired_kl = 0.006
        self.algorithm.critic_warmup_iters = 25
        self.algorithm.teacher_anchor_coef = 0.25
        self.algorithm.teacher_obstacle_anchor_coef = 1.60
        self.algorithm.teacher_anchor_mse_hinge = 0.025
        self.algorithm.teacher_obstacle_anchor_mse_hinge = 0.005
        self.algorithm.teacher_anchor_terrain_low = 0.06
        self.algorithm.teacher_anchor_terrain_high = 0.13
        self.algorithm.min_action_std = 0.035
        self.algorithm.min_leg_action_std = 0.035
        self.algorithm.min_wheel_action_std = 0.035
        self.algorithm.max_action_std = 0.12
        self.algorithm.max_action_std_end = 0.05
        self.algorithm.std_anneal_start_iter = 25
        self.algorithm.std_anneal_end_iter = 220
        self.algorithm.stepping_seed_coef = 0.0
        self.algorithm.stepping_seed_anneal_start_iter = 0
        self.algorithm.stepping_seed_anneal_end_iter = 0


@configclass
class DeeproboticsS10StictionPPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    """Recipe W7-A (`single_stage_700`): Clean 100% single-stage Factory run (short guard-banded seed 0.45@140..200, y_neg=-0.45, std 0.30->0.05@30..280, obs=1.0@0.015)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 700
        self.save_interval = 100
        self.experiment_name = "deeprobotics_s10_stiction"
        self.actor = {
            **self.actor,
            "distribution_cfg": {**self.actor["distribution_cfg"], "init_std": 0.30},
        }
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.clip_param = 0.2
        self.algorithm.entropy_coef = 0.0008
        self.algorithm.desired_kl = 0.008
        self.algorithm.critic_warmup_iters = 30
        self.algorithm.teacher_anchor_coef = 0.25
        self.algorithm.teacher_obstacle_anchor_coef = 1.0
        self.algorithm.teacher_anchor_mse_hinge = 0.025
        self.algorithm.teacher_obstacle_anchor_mse_hinge = 0.015
        self.algorithm.min_action_std = 0.035
        self.algorithm.min_leg_action_std = 0.035
        self.algorithm.min_wheel_action_std = 0.035
        self.algorithm.max_action_std = 0.30
        self.algorithm.max_action_std_end = 0.05
        self.algorithm.std_anneal_start_iter = 30
        self.algorithm.std_anneal_end_iter = 280
        self.algorithm.stepping_seed_coef = 0.45
        self.algorithm.stepping_seed_anneal_start_iter = 140
        self.algorithm.stepping_seed_anneal_end_iter = 200
        self.algorithm.stepping_seed_y_min = 0.032
        self.algorithm.stepping_seed_w_min = 0.032
        self.algorithm.stepping_seed_y_pos = 0.36
        self.algorithm.stepping_seed_y_neg = 0.45
        self.algorithm.stepping_seed_w_pos = 0.55
        self.algorithm.stepping_seed_w_neg = 0.46
        self.algorithm.stepping_seed_stuck_vel_high_w = 0.030


@configclass
class DeeproboticsS10ThermalYawPPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    """Recipe W8-B (`champion_strong_yyaw`): Strictly zero-seed polish from W6b_A_iter200 (obs=1.60@0.005 h=[0.06,0.13] abs_x>=0.60, flat=0.25@0.025, std 0.14->0.05@25..220)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 500
        self.save_interval = 100
        self.experiment_name = "deeprobotics_s10_thermal_yaw"
        self.actor = {
            **self.actor,
            "distribution_cfg": {**self.actor["distribution_cfg"], "init_std": 0.14},
        }
        self.algorithm.learning_rate = 1.2e-4
        self.algorithm.clip_param = 0.12
        self.algorithm.entropy_coef = 0.0003
        self.algorithm.desired_kl = 0.006
        self.algorithm.critic_warmup_iters = 25
        self.algorithm.teacher_anchor_coef = 0.25
        self.algorithm.teacher_obstacle_anchor_coef = 1.60
        self.algorithm.teacher_anchor_mse_hinge = 0.025
        self.algorithm.teacher_obstacle_anchor_mse_hinge = 0.005
        self.algorithm.teacher_anchor_terrain_low = 0.06
        self.algorithm.teacher_anchor_terrain_high = 0.13
        self.algorithm.min_action_std = 0.035
        self.algorithm.min_leg_action_std = 0.035
        self.algorithm.min_wheel_action_std = 0.035
        self.algorithm.max_action_std = 0.14
        self.algorithm.max_action_std_end = 0.05
        self.algorithm.std_anneal_start_iter = 25
        self.algorithm.std_anneal_end_iter = 220
        self.algorithm.stepping_seed_coef = 0.0
        self.algorithm.stepping_seed_anneal_start_iter = 0
        self.algorithm.stepping_seed_anneal_end_iter = 0

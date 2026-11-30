# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Pure-PPO CNN and soft-MoE configuration for DR02 depth parkour."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from rl_training.tasks.manager_based.locomotion.depth.mdp.symmetry import dr02


@configclass
class DR02DepthPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "OnPolicyRunner"
    policy = None
    seed: int = 42
    num_steps_per_env: int = 24
    max_iterations: int = 30000
    save_interval: int = 500
    experiment_name: str = "dr02_depth_ppo"
    resume: bool = False
    load_run: str = ".*"
    load_checkpoint: str = "model_.*.pt"
    obs_groups: dict = {
        "actor": ["policy", "depth"],
        "critic": ["critic"],
    }
    actor: dict = dict(
        class_name="rl_training.rsl_rl.models.encoder_model:EncoderMoEModel",
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=dict(
            class_name="GaussianDistribution",
            init_std=1.0,
            std_type="log",
        ),
        num_moe_experts=4,
        moe_gate_hidden_dims=[],
        encoder_obs_groups=["depth"],
        encoder_cfg=dict(
            channels=[16, 32, 64],
            kernel_sizes=[3, 3, 3],
            strides=[1, 2, 1],
            hidden_sizes=[256],
            output_size=256,
            paddings=[1, 1, 1],
            nonlinearity="ReLU",
            use_maxpool=True,
            last_activation="ReLU",
            input_dtype="float32",
            input_range=(0.0, 1.0),
        ),
    )
    critic: dict = dict(
        class_name="MLPModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=dr02.compute_symmetric_states,
        ),
    )

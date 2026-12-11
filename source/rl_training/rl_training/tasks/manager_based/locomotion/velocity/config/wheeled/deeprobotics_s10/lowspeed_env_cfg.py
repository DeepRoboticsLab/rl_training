# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Low-speed + thermal-balanced + rough-terrain fine-tuning configuration for S10.

Preserves the exact 57-dim observation and [512, 256, 128] ELU MLP actor
architecture for zero-C++-change drop-in deployment in DeepRoboticsLab/sdk_deploy.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from rl_training.tasks.manager_based.locomotion.velocity.velocity_env_cfg import CurriculumCfg

from .agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
from .commands import S10StratifiedVelocityCommandCfg
from .curriculums import fixed_gait_level_curriculum, low_speed_band_curriculum, thermal_weight_curriculum
from .rewards import (
    LateralOrRotationGaitSymmetry,
    NominalPolicyAnchor,
    ThermalSteadyStateLsePenalty,
    joint_pos_penalty_s10_lowspeed,
    lateral_or_rotation_gait_status,
    low_speed_cross_axis_penalty,
    low_speed_flat_orientation_l2,
    non_stepping_feet_air_penalty,
    pure_vy_wheel_vel_l2,
    pure_wz_lin_vel_lock_exp,
    stand_still_all_axes,
    track_ang_vel_z_low_speed_net,
    track_lin_vel_xy_low_speed_net,
    track_lin_vel_y_low_speed_net,
    vy_feet_air_time,
    zero_cmd_vel_lock_exp,
    zero_cmd_wheel_vel_l2,
)
from .rough_env_cfg import DeeproboticsS10RewardsCfg, DeeproboticsS10RoughEnvCfg


def _resolve_default_anchor_onnx() -> str:
    """Resolve optional baseline policy.onnx anchor without hardcoded machine paths."""
    env_path = os.environ.get("S10_ANCHOR_ONNX_PATH", "").strip()
    if env_path:
        return env_path
    rel_candidates = (
        Path("sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx"),
        Path("scripts/s10_lowspeed/weights/best_s10_policy.onnx"),
    )
    for rel_candidate in rel_candidates:
        for parent in Path(__file__).resolve().parents[:13]:
            candidate = parent / rel_candidate
            if candidate.is_file():
                return str(candidate)
    return ""


@configclass
class DeeproboticsS10LowSpeedRewardsCfg(DeeproboticsS10RewardsCfg):
    """Additional rewards for S10 low-speed responsiveness, stepping, and thermal balance."""

    track_lin_vel_xy_low_speed_net = RewTerm(
        func=track_lin_vel_xy_low_speed_net,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.02,
            "full_max_cmd": 0.25,
            "fade_max_cmd": 0.45,
            "sigma_floor": 0.020,
            "sigma_rel": 0.45,
        },
    )

    track_lin_vel_y_low_speed_net = RewTerm(
        func=track_lin_vel_y_low_speed_net,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.02,
            "full_max_cmd": 0.20,
            "fade_max_cmd": 0.35,
            "zero_tol": 0.05,
            "sigma_floor": 0.035,
            "sigma_rel": 0.70,
        },
    )

    track_ang_vel_z_low_speed_net = RewTerm(
        func=track_ang_vel_z_low_speed_net,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.02,
            "full_max_cmd": 0.35,
            "fade_max_cmd": 0.60,
            "sigma_floor": 0.050,
            "sigma_rel": 0.80,
            "pure_yaw_only": True,
            "zero_tol": 0.05,
        },
    )

    vy_feet_air_time = RewTerm(
        func=vy_feet_air_time,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "asset_cfg": SceneEntityCfg("robot"),
            "y_vel_threshold": 0.025,
            "ang_vel_threshold": 0.025,
            "ang_vel_max": 0.25,
            "x_vel_max": 0.25,
            "max_air_time": 0.14,
        },
    )

    nominal_policy_anchor = RewTerm(
        func=NominalPolicyAnchor,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "onnx_path": _resolve_default_anchor_onnx(),
            "min_lin_x": 0.25,
            "max_lin_y": 0.20,
            "min_ang_z": 0.30,
            "symmetrize_ref": True,
            "low_speed_scale": 0.0,
            "cruise_scale": 1.0,
        },
    )

    low_speed_cross_axis_penalty = RewTerm(
        func=low_speed_cross_axis_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "active_min": 0.02,
            "active_max": 0.40,
            "zero_tol": 0.01,
            "yaw_weight": 3.0,
            "deadband": 0.020,
        },
    )

    pure_vy_wheel_vel_l2 = RewTerm(
        func=pure_vy_wheel_vel_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            "vy_min": 0.02,
            "vy_max": 0.15,
            "zero_tol": 0.02,
        },
    )

    pure_wz_lin_vel_lock_exp = RewTerm(
        func=pure_wz_lin_vel_lock_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": 0.045,
            "wz_min": 0.02,
            "wz_max": 0.20,
            "zero_tol": 0.02,
        },
    )

    non_stepping_feet_air_penalty = RewTerm(
        func=non_stepping_feet_air_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner_base"),
            "y_vel_threshold": 0.02,
            "ang_vel_threshold": 0.02,
            "air_force_threshold": 1.0,
            "terrain_height_threshold": 0.06,
            "x_vel_max": 0.25,
        },
    )

    zero_cmd_wheel_vel_l2 = RewTerm(
        func=zero_cmd_wheel_vel_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            "command_threshold": 0.02,
            "max_tilt_sin": 0.12,
        },
    )

    zero_cmd_vel_lock_exp = RewTerm(
        func=zero_cmd_vel_lock_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": 0.030,
            "command_threshold": 0.02,
            "max_tilt_sin": 0.12,
        },
    )

    low_speed_flat_orientation_l2 = RewTerm(
        func=low_speed_flat_orientation_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner_base"),
            "x_vel_max": 0.25,
            "roll_weight": 3.0,
            "pitch_weight": 1.0,
            "terrain_height_threshold": 0.06,
        },
    )

    thermal_steady_state_lse = RewTerm(
        func=ThermalSteadyStateLsePenalty,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "alpha": 0.05,
            "mech_coef": 0.15,
            "mean_coef": 0.5,
            "peak_coef": 1.0,
            "beta": 5.0,
            "rated_effort_scale": 0.25,
            "command_name": "base_velocity",
            "stepping_y_threshold": 0.025,
            "stepping_ang_threshold": 0.025,
            "stepping_ang_max": 0.20,
            "stepping_x_max": 0.25,
            "stepping_scale": 0.45,
            "nominal_x_threshold": 0.25,
            "nominal_scale": 0.30,
        },
    )


@configclass
class DeeproboticsS10LowSpeedCurriculumCfg(CurriculumCfg):
    """Curriculum terms for S10 low-speed band annealing, gait_level, and thermal ramp."""

    gait_level = CurrTerm(
        func=fixed_gait_level_curriculum,
        params={
            "terrain_level_mean": 5.0,
        },
    )

    low_speed_band = CurrTerm(
        func=low_speed_band_curriculum,
        params={
            "command_name": "base_velocity",
            "start_min": 0.030,
            "end_min": 0.030,
            "start_max": 0.14,
            "end_max": 0.14,
            "anneal_steps": 1,
        },
    )

    thermal_weight = CurrTerm(
        func=thermal_weight_curriculum,
        params={
            "term_name": "thermal_steady_state_lse",
            "base_weight": -0.22,
            "start_scale": 1.0,
            "end_scale": 1.0,
            "warmup_steps": 0,
            "ramp_steps": 1,
        },
    )


@configclass
class DeeproboticsS10LowSpeedEnvCfg(DeeproboticsS10RoughEnvCfg):
    """S10 environment tuned for 0.05 single-axis response, smooth gait, and low joint heat."""

    rewards: DeeproboticsS10LowSpeedRewardsCfg = DeeproboticsS10LowSpeedRewardsCfg()
    curriculum: DeeproboticsS10LowSpeedCurriculumCfg = DeeproboticsS10LowSpeedCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # Align training hipx default pose (±0.05 rad) with S10PolicyRunner in sdk_deploy.
        self.scene.robot.init_state.joint_pos["[f,h]l_hipx.*"] = 0.05
        self.scene.robot.init_state.joint_pos["[f,h]r_hipx.*"] = -0.05

        # Copy terrain_generator so we never mutate shared global ROUGH_TERRAINS_CFG.
        # Keep terrain_generator.curriculum=True with max_init_terrain_level=9 and
        # curriculum.terrain_levels=None so envs spawn uniformly across all difficulty rows 0..9
        # without low-speed episodes demoting them to level 0.
        self.scene.terrain.terrain_generator = copy.deepcopy(self.scene.terrain.terrain_generator)
        self.scene.terrain.terrain_generator.curriculum = True
        self.scene.terrain.max_init_terrain_level = 9
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=0.20)
        sub_terrains["pyramid_stairs"].proportion = 0.05
        sub_terrains["pyramid_stairs"].step_height_range = (0.04, 0.18)
        sub_terrains["pyramid_stairs"].step_width = 0.28
        sub_terrains["pyramid_stairs_inv"].proportion = 0.05
        sub_terrains["pyramid_stairs_inv"].step_height_range = (0.04, 0.15)
        sub_terrains["pyramid_stairs_inv"].step_width = 0.28
        sub_terrains["boxes"].proportion = 0.20
        sub_terrains["boxes"].grid_height_range = (0.03, 0.14)
        sub_terrains["boxes"].grid_width = 0.36
        sub_terrains["random_rough"].proportion = 0.20
        sub_terrains["random_rough"].noise_range = (0.02, 0.09)
        sub_terrains["hf_pyramid_slope"].proportion = 0.15
        sub_terrains["hf_pyramid_slope"].slope_range = (0.05, 0.42)
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.15
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.05, 0.42)

        # Bridge low-friction stepping bootstrap and high-friction robustness.
        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.25, 1.3]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.25, 1.3]

        # Rebalanced command mix: ~50% low-speed single-axis + ~50% nominal multi-axis rough-terrain skills.
        self.commands.base_velocity = S10StratifiedVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            rel_zero_vel_envs=0.14,
            rel_only_lin_x_envs=0.14,
            rel_only_lin_y_envs=0.18,
            rel_only_ang_z_envs=0.18,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            low_speed_fraction=0.55,
            low_speed_min=0.030,
            low_speed_max=0.14,
            ranges=S10StratifiedVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.8, 1.8),
                lin_vel_y=(-0.8, 0.8),
                ang_vel_z=(-1.0, 1.0),
                heading=(-math.pi, math.pi),
            ),
        )

        # Remove crab-lean hacks; keep global flat_orientation=-20 for 22deg slope + low-speed flat lock
        self.rewards.joint_pos_limits.weight = -5.0
        self.rewards.flat_orientation_l2.weight = -20.0
        self.rewards.low_speed_flat_orientation_l2.weight = -10.0
        self.rewards.ang_vel_xy_l2.weight = -0.06

        # Thermal-optimized standing/rolling height band (~0.40 m) without stiffening rough-cobble legs
        self.rewards.base_height_l2.weight = -1.5
        self.rewards.base_height_l2.params["target_height"] = 0.40

        # Remove 0.05/0.10 deadzones in stand-still, posture, and foot-slide terms.
        self.rewards.stand_still.func = stand_still_all_axes
        self.rewards.stand_still.weight = -1.2
        self.rewards.stand_still.params["command_threshold"] = 0.02
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names

        self.rewards.hipx_joint_pos_penalty.func = joint_pos_penalty_s10_lowspeed
        self.rewards.hipx_joint_pos_penalty.weight = -1.5
        self.rewards.hipx_joint_pos_penalty.params.update(
            {
                "stand_still_scale": 2.5,
                "command_threshold": 0.02,
                "ang_cmd_threshold": 0.025,
                "y_cmd_threshold": 0.025,
                "xy_norm_max": 0.1,
                "xz_norm_max": 0.1,
                "turn_side_scale": 0.35,
            }
        )

        self.rewards.hipy_joint_pos_penalty.func = joint_pos_penalty_s10_lowspeed
        self.rewards.hipy_joint_pos_penalty.weight = -0.5
        self.rewards.hipy_joint_pos_penalty.params.update(
            {
                "stand_still_scale": 3.0,
                "command_threshold": 0.02,
                "ang_cmd_threshold": 0.025,
                "y_cmd_threshold": 0.025,
                "turn_side_scale": 0.25,
                "sensor_cfg": SceneEntityCfg("height_scanner_base"),
                "terrain_height_threshold": 0.06,
                "high_terrain_penalty_scale": 0.1,
            }
        )

        self.rewards.knee_joint_pos_penalty.func = joint_pos_penalty_s10_lowspeed
        self.rewards.knee_joint_pos_penalty.weight = -0.3
        self.rewards.knee_joint_pos_penalty.params.update(
            {
                "stand_still_scale": 2.5,
                "command_threshold": 0.02,
                "ang_cmd_threshold": 0.025,
                "y_cmd_threshold": 0.025,
                "turn_side_scale": 0.25,
                "sensor_cfg": SceneEntityCfg("height_scanner_base"),
                "terrain_height_threshold": 0.06,
                "high_terrain_penalty_scale": 0.1,
            }
        )

        # Unified light airborne diagonal stepping for both lateral (|vy| > 0.025) and yaw (|wz| > 0.025).
        self.rewards.rotation_gait_status = RewTerm(
            func=lateral_or_rotation_gait_status,
            weight=3.0,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "asset_cfg": SceneEntityCfg("robot", body_names=self.foot_link_name),
                "group_a_body_names": ["fl_wheel", "hr_wheel"],
                "group_b_body_names": ["fr_wheel", "hl_wheel"],
                "target_height": 0.015,
                "x_vel_max": 0.25,
                "y_vel_threshold": 0.025,
                "ang_vel_threshold": 0.025,
                "air_force_threshold": 1.0,
                "stance_force_threshold": 5.0,
            },
        )
        self.rewards.rotation_gait_symmetry = RewTerm(
            func=LateralOrRotationGaitSymmetry,
            weight=6.0,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "group_a_body_names": ["fl_wheel", "hr_wheel"],
                "group_b_body_names": ["fr_wheel", "hl_wheel"],
                "target_duty": 0.5,
                "std": 0.2,
                "x_vel_max": 0.25,
                "y_vel_threshold": 0.025,
                "ang_vel_threshold": 0.025,
            },
        )
        self.rewards.vy_feet_air_time.weight = 0.0
        self.rewards.vy_feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]

        self.rewards.non_stepping_feet_air_penalty.weight = -0.5
        self.rewards.non_stepping_feet_air_penalty.params["sensor_cfg"].body_names = [self.foot_link_name]

        self.rewards.feet_slide_ang_z_cmd.weight = -0.4
        self.rewards.feet_slide_ang_z_cmd.params["cmd_lin_threshold"] = 0.02
        self.rewards.feet_slide_ang_z_cmd.params["cmd_ang_threshold"] = 0.25

        # Crisp narrow vx + stepping-friendly vy/wz tracking + symmetrized forward thermal anchor
        self.rewards.track_lin_vel_xy_low_speed_net.weight = 8.0
        self.rewards.track_lin_vel_y_low_speed_net.weight = 16.0
        self.rewards.track_ang_vel_z_low_speed_net.weight = 24.0
        self.rewards.track_ang_vel_z_exp.weight = 5.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.15)
        self.rewards.nominal_policy_anchor.weight = -24.0
        self.rewards.feet_stumble.weight = -0.5

        self.rewards.action_rate_l2.weight = -0.03
        self.rewards.action_smooth_l2.weight = -0.02

        self.rewards.low_speed_cross_axis_penalty.weight = -3.0
        self.rewards.pure_vy_wheel_vel_l2.weight = -0.05
        self.rewards.pure_wz_lin_vel_lock_exp.weight = 2.0
        self.rewards.zero_cmd_wheel_vel_l2.weight = -0.45
        self.rewards.zero_cmd_vel_lock_exp.weight = 18.0
        self.rewards.joint_torques_l2.weight = -5.0e-5
        self.rewards.joint_torques_wheel_l2.weight = -5.0e-6
        self.rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_acc_wheel_l2.weight = -5.0e-8

        # Immediate steady thermal optimization (curriculum weight=1.0 -> -0.22 stand/low-vx, -0.066 cruise).
        self.rewards.thermal_steady_state_lse.weight = -0.22
        self.rewards.thermal_steady_state_lse.params["asset_cfg"].joint_names = self.joint_names

        self.curriculum.command_levels = None
        self.curriculum.terrain_levels = None

        if self.__class__.__name__ == "DeeproboticsS10LowSpeedEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10LowSpeedPPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    """Conservative PPO fine-tuning config preserving the 57->512->256->128->16 ELU MLP."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 80
        self.save_interval = 10
        self.experiment_name = "deeprobotics_s10_lowspeed"
        self.actor["distribution_cfg"]["init_std"] = 0.08
        self.algorithm.learning_rate = 2.0e-5
        self.algorithm.desired_kl = 0.006
        self.algorithm.entropy_coef = 0.001
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            data_augmentation_func=(
                "rl_training.tasks.manager_based.locomotion.velocity.config.wheeled."
                "deeprobotics_s10.symmetry:data_augmentation_s10_lr"
            ),
            mirror_loss_coeff=1.5,
        )

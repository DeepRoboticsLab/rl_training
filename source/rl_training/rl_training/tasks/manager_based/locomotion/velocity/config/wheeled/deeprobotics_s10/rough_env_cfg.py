# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import copy
import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import MeshPlaneTerrainCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    EventCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from .rewards import (
    FactoryTeacherActionAnchor,
    RotationGaitSymmetryS10,
    anti_lift_low_speed_x_penalty,
    feet_air_time_low_y_yaw,
    flat_orientation_l2_s10,
    joint_pos_penalty_s10,
    joint_pos_penalty_turn_side,
    joint_torque_per_joint_balance,
    low_speed_progress_alignment,
    low_speed_y_yaw_stepping_catalyst,
    low_speed_yaw_diff_wheel_exp,
    pure_axis_orthogonal_vel_exp,
    pure_axis_yaw_decoupling_exp,
    pure_axis_yaw_huber_penalty,
    randomize_joint_stiction,
    rotation_gait_status_s10,
    stand_still_joint_deviation_l1_full_cmd,
    terrain_levels_vel_s10,
    track_ang_vel_z_fine_exp,
    track_lin_vel_xy_fine_exp,
    zero_cmd_stillness_exp,
    zero_cmd_velocity_brake,
)

##
# Pre-defined configs
##
from rl_training.assets.deeprobotics import DEEPROBOTICS_S10_CFG  # isort: skip


@configclass
class DeeproboticsS10ActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.25, use_default_offset=True, clip=None, preserve_order=True
    )

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=20.0, use_default_offset=True, clip=None, preserve_order=True
    )


@configclass
class DeeproboticsS10EventCfg(EventCfg):
    """S10-scoped event specifications adding dry Coulomb joint stiction randomization."""

    randomize_joint_stiction = EventTerm(
        func=randomize_joint_stiction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiction_range": (0.0, 0.35),
            "dynamic_ratio": 0.7,
            "viscous_range": (0.0, 0.0),
        },
    )


@configclass
class DeeproboticsS10RewardsCfg(RewardsCfg):
    """Reward terms for the S10 MDP."""

    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    # --- Low-speed precision, zero-cmd stillness/brake, yaw decoupling, thermal ceiling & stepping catalyst ---
    zero_cmd_stillness_exp = RewTerm(
        func=zero_cmd_stillness_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "lin_cmd_threshold": 0.015,
            "ang_cmd_threshold": 0.015,
            "lin_std": 0.008,
            "lin_std_wide": 0.022,
            "wide_mix": 0.30,
            "ang_std": 0.015,
            "wheel_std": 0.08,
            "wheel_mix": 0.35,
            "min_upright_gz": 0.985,
            "flat_span_max": 0.12,
        },
    )

    zero_cmd_velocity_brake = RewTerm(
        func=zero_cmd_velocity_brake,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "lin_cmd_threshold": 0.015,
            "ang_cmd_threshold": 0.015,
            "wheel_vel_weight": 0.06,
            "min_upright_gz": 0.985,
            "flat_span_max": 0.25,
        },
    )

    track_lin_vel_xy_fine_exp = RewTerm(
        func=track_lin_vel_xy_fine_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": 0.032,
            "min_cmd": 0.015,
            "fade_start": 0.26,
            "fade_end": 0.40,
            "zero_baseline": True,
            "ema_tau": 0.8,
            "neg_y_boost": 1.35,
            "low_y_boost": 1.20,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    track_ang_vel_z_fine_exp = RewTerm(
        func=track_ang_vel_z_fine_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": 0.032,
            "min_cmd": 0.015,
            "fade_start": 0.42,
            "fade_end": 0.60,
            "zero_baseline": True,
            "ema_tau": 0.8,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    low_speed_progress_alignment = RewTerm(
        func=low_speed_progress_alignment,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.015,
            "fade_start": 0.26,
            "fade_end": 0.40,
            "ang_fade_start": 0.42,
            "ang_fade_end": 0.60,
            "overspeed_margin": 1.08,
            "overspeed_slope": 0.8,
            "ema_tau": 0.8,
            "neg_y_boost": 1.35,
            "low_y_boost": 1.20,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    low_speed_yaw_diff_wheel_exp = RewTerm(
        func=low_speed_yaw_diff_wheel_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "wheel_asset_cfg": SceneEntityCfg("robot", joint_names="", preserve_order=True),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "w_min": 0.015,
            "w_fade_start": 0.16,
            "w_fade_end": 0.28,
            "lin_cmd_max": 0.015,
            "diff_gain": 6.0,
            "diff_std": 0.30,
            "sum_std": 0.25,
            "flat_span_max": 0.08,
        },
    )

    feet_air_time_low_y_yaw = RewTerm(
        func=feet_air_time_low_y_yaw,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "min_air_time": 0.03,
            "max_reward_air_time": 0.22,
            "max_valid_air_time": 0.45,
            "y_min": 0.015,
            "y_max": 0.42,
            "w_min": 0.015,
            "w_max": 0.60,
            "x_max": 0.03,
        },
    )

    low_speed_y_yaw_stepping_catalyst = RewTerm(
        func=low_speed_y_yaw_stepping_catalyst,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "group_a_body_names": ["fl_wheel", "hr_wheel"],
            "group_b_body_names": ["fr_wheel", "hl_wheel"],
            "y_min": 0.015,
            "y_max": 0.42,
            "w_min": 0.015,
            "w_max": 0.60,
            "ortho_max": 0.03,
            "low_target_height": 0.018,
            "high_target_height": 0.045,
            "min_grounded_force": 20.0,
            "min_deficit_scale": 0.25,
        },
    )

    pure_axis_yaw_decoupling_exp = RewTerm(
        func=pure_axis_yaw_decoupling_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std": 0.015,
            "lin_cmd_min": 0.015,
            "lin_cmd_fade_start": 0.18,
            "lin_cmd_fade_end": 0.34,
            "ang_cmd_max": 0.01,
            "lateral_boost": 1.5,
            "min_upright_gz": 0.985,
            "flat_span_max": 0.08,
            "ema_tau": 0.8,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    pure_axis_yaw_huber_penalty = RewTerm(
        func=pure_axis_yaw_huber_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "huber_eps": 0.002,
            "deadband": 0.003,
            "lin_cmd_min": 0.015,
            "lin_cmd_fade_start": 0.18,
            "lin_cmd_fade_end": 0.34,
            "ang_cmd_max": 0.01,
            "lateral_boost": 1.5,
            "min_upright_gz": 0.985,
            "flat_span_max": 0.08,
            "ema_tau": 0.8,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    pure_axis_orthogonal_vel_exp = RewTerm(
        func=pure_axis_orthogonal_vel_exp,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "std_lin": 0.020,
            "std_yaw_xy": 0.022,
            "active_min": 0.015,
            "fade_start": 0.18,
            "fade_end": 0.34,
            "zero_max": 0.01,
            "flat_span_max": 0.08,
            "ema_tau": 0.8,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    joint_torque_per_joint_balance = RewTerm(
        func=joint_torque_per_joint_balance,
        weight=0.0,
        params={
            "leg_asset_cfg": SceneEntityCfg("robot", joint_names="", preserve_order=True),
            "wheel_asset_cfg": SceneEntityCfg("robot", joint_names="", preserve_order=True),
            "headroom_ratio": 0.85,
            "max_excess_clip": 2.0,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "rough_span_threshold": 0.04,
            "rough_attenuation": 0.2,
        },
    )

    anti_lift_low_speed_x = RewTerm(
        func=anti_lift_low_speed_x_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "x_min": 0.015,
            "x_max": 0.20,
            "ortho_max": 0.01,
            "flat_span_max": 0.08,
        },
    )

    factory_action_anchor = RewTerm(
        func=FactoryTeacherActionAnchor,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "teacher_onnx_path": None,
            "std": 0.35,
            "cmd_x_low": 0.35,
            "cmd_x_high": 0.50,
            "cmd_y_low": 0.42,
            "cmd_y_high": 0.52,
            "cmd_w_low": 0.64,
            "cmd_w_high": 0.80,
            "terrain_low": 0.09,
            "terrain_high": 0.17,
            "zero_cmd_anchor": 0.0,
            "low_speed_terrain_scale": 0.0,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )


@configclass
class DeeproboticsS10RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: DeeproboticsS10ActionsCfg = DeeproboticsS10ActionsCfg()
    events: DeeproboticsS10EventCfg = DeeproboticsS10EventCfg()
    rewards: DeeproboticsS10RewardsCfg = DeeproboticsS10RewardsCfg()

    base_link_name = "base_link"
    foot_link_name = ".*_wheel"

    # fmt: off
    leg_joint_names = [
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
    ]
    wheel_joint_names = [
        "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
    ]

    hipx_joint_names = [
        "fl_hipx_joint", "fr_hipx_joint", "hl_hipx_joint", "hr_hipx_joint",
    ]

    hipy_joint_names = [
        "fl_hipy_joint", "fr_hipy_joint", "hl_hipy_joint", "hr_hipy_joint",
    ]

    knee_joint_names = [
        "fl_knee_joint", "fr_knee_joint", "hl_knee_joint", "hr_knee_joint",
    ]
    joint_names = leg_joint_names + wheel_joint_names
    # fmt: on

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # ------------------------------Scene------------------------------
        self.scene.robot = DEEPROBOTICS_S10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # ------------------------------Observations------------------------------
        self.observations.policy.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.policy.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.critic.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.critic.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.policy.base_lin_vel.scale = 2.0
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        # Reduce policy obs noise so deterministic ONNX cannot rely on sensor-noise oscillator crutch
        self.observations.policy.base_ang_vel.noise = Unoise(n_min=-0.08, n_max=0.08)
        self.observations.policy.projected_gravity.noise = Unoise(n_min=-0.02, n_max=0.02)
        self.observations.policy.joint_pos.noise = Unoise(n_min=-0.005, n_max=0.005)
        self.observations.policy.joint_vel.noise = Unoise(n_min=-0.5, n_max=0.5)
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------Actions------------------------------
        # reduce action scale
        self.actions.joint_pos.scale = {".*_hipx_joint": 0.125, "^(?!.*_hipx_joint).*": 0.25}
        self.actions.joint_vel.scale = 5.0
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.0, 0.0),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.0, 0.0),
            },
        }
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 5.0)
        self.events.randomize_rigid_body_mass.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.025, 0.025),
            "y": (-0.025, 0.025),
            "z": (-0.015, 0.015),
        }
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_joint_stiction.params["asset_cfg"].joint_names = self.joint_names
        self.events.randomize_joint_stiction.params["stiction_range"] = (0.0, 0.40)

        # ------------------------------Sub-terrains------------------------------
        # Expose all 10 difficulty levels (0..9 -> includes 0.16..0.23m stairs & 25 deg slopes)
        # immediately on warm-start from the expert factory policy, and add a true flat plane
        # sub-terrain so zero-cmd standstill & low-speed flat stiction calibration train cleanly.
        self.scene.terrain.max_init_terrain_level = 9
        self.scene.terrain.terrain_generator = copy.deepcopy(self.scene.terrain.terrain_generator)
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains

        # Flat indoor floor for zero-cmd drift (< 0.008 m) and pure-axis 0.05 precision
        sub_terrains["flat"] = MeshPlaneTerrainCfg(proportion=0.22, size=(8.0, 8.0))

        # MeshPyramidStairsTerrainCfg (covers 0.08 / 0.12 / 0.16 m steps)
        sub_terrains["pyramid_stairs"].proportion = 0.22
        sub_terrains["pyramid_stairs"].size = (8.0, 8.0)
        sub_terrains["pyramid_stairs"].flat_patch_sampling = None
        sub_terrains["pyramid_stairs"].border_width = 1.0
        sub_terrains["pyramid_stairs"].step_height_range = (0.01, 0.23)
        sub_terrains["pyramid_stairs"].step_width = 0.28
        sub_terrains["pyramid_stairs"].platform_width = 3.0
        sub_terrains["pyramid_stairs"].holes = False

        # MeshInvertedPyramidStairsTerrainCfg
        sub_terrains["pyramid_stairs_inv"].proportion = 0.0
        sub_terrains["pyramid_stairs_inv"].size = (8.0, 8.0)
        sub_terrains["pyramid_stairs_inv"].flat_patch_sampling = None
        sub_terrains["pyramid_stairs_inv"].border_width = 1.0
        sub_terrains["pyramid_stairs_inv"].step_height_range = (0.01, 0.15)
        sub_terrains["pyramid_stairs_inv"].step_width = 0.28
        sub_terrains["pyramid_stairs_inv"].platform_width = 3.0
        sub_terrains["pyramid_stairs_inv"].holes = False

        # MeshRandomGridTerrainCfg (discrete box obstacles, e.g. 12cm boxes)
        sub_terrains["boxes"].proportion = 0.20
        sub_terrains["boxes"].size = (8.0, 8.0)
        sub_terrains["boxes"].flat_patch_sampling = None
        sub_terrains["boxes"].grid_width = 0.45
        sub_terrains["boxes"].grid_height_range = (0.025, 0.2)
        sub_terrains["boxes"].platform_width = 2.0
        sub_terrains["boxes"].holes = False

        # HfRandomUniformTerrainCfg
        sub_terrains["random_rough"].proportion = 0.12
        sub_terrains["random_rough"].size = (8.0, 8.0)
        sub_terrains["random_rough"].flat_patch_sampling = None
        sub_terrains["random_rough"].border_width = 0.25
        sub_terrains["random_rough"].horizontal_scale = 0.1
        sub_terrains["random_rough"].vertical_scale = 0.005
        sub_terrains["random_rough"].slope_threshold = 0.75
        sub_terrains["random_rough"].noise_range = (0.0, 0.09)
        sub_terrains["random_rough"].noise_step = 0.01
        sub_terrains["random_rough"].downsampled_scale = None

        # HfPyramidSlopedTerrainCfg
        sub_terrains["hf_pyramid_slope"].proportion = 0.12
        sub_terrains["hf_pyramid_slope"].size = (8.0, 8.0)
        sub_terrains["hf_pyramid_slope"].flat_patch_sampling = None
        sub_terrains["hf_pyramid_slope"].border_width = 0.25
        sub_terrains["hf_pyramid_slope"].horizontal_scale = 0.1
        sub_terrains["hf_pyramid_slope"].vertical_scale = 0.005
        sub_terrains["hf_pyramid_slope"].slope_threshold = 0.75
        sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.45)
        sub_terrains["hf_pyramid_slope"].platform_width = 2.0
        sub_terrains["hf_pyramid_slope"].inverted = False

        # HfInvertedPyramidSlopedTerrainCfg
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.12
        sub_terrains["hf_pyramid_slope_inv"].size = (8.0, 8.0)
        sub_terrains["hf_pyramid_slope_inv"].flat_patch_sampling = None
        sub_terrains["hf_pyramid_slope_inv"].border_width = 0.25
        sub_terrains["hf_pyramid_slope_inv"].horizontal_scale = 0.1
        sub_terrains["hf_pyramid_slope_inv"].vertical_scale = 0.005
        sub_terrains["hf_pyramid_slope_inv"].slope_threshold = 0.75
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.45)
        sub_terrains["hf_pyramid_slope_inv"].platform_width = 2.0
        sub_terrains["hf_pyramid_slope_inv"].inverted = True

        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_material.params["restitution_range"] = [0.05, 0.15]

        # ------------------------------Rewards------------------------------
        # General
        self.rewards.is_terminated.weight = 0

        # Root penalties (terrain-gated flat_orientation_l2: -28 flat -> -10 on obstacles for 8/8 climbing!)
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.02
        self.rewards.flat_orientation_l2.func = flat_orientation_l2_s10
        self.rewards.flat_orientation_l2.weight = -28.0
        self.rewards.flat_orientation_l2.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "flat_span_low": 0.04,
            "flat_span_high": 0.06,
            "rough_scale": 10.0 / 28.0,
        }
        self.rewards.base_height_l2.weight = -1.5
        self.rewards.base_height_l2.params["target_height"] = 0.40
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = 0
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = -3.5e-5
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_torques_wheel_l2.weight = -5.0e-5
        self.rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_torque_per_joint_balance.weight = -0.028
        self.rewards.joint_torque_per_joint_balance.params["leg_asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_torque_per_joint_balance.params["wheel_asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_vel_l2.weight = 0
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_wheel_l2.weight = 0
        self.rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_acc_l2.weight = -2e-7
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_acc_wheel_l2.weight = -1e-7
        self.rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_pos_limits.weight = 0.0
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_limits.weight = 0
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_power.weight = 0.0
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names

        # Bug #2 fix: full-command stand-still + sharp positive flat zero-cmd stillness + wheel brake
        self.rewards.stand_still.func = stand_still_joint_deviation_l1_full_cmd
        self.rewards.stand_still.weight = -1.0
        self.rewards.stand_still.params = {
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=self.leg_joint_names),
            "lin_cmd_threshold": 0.015,
            "ang_cmd_threshold": 0.015,
        }
        self.rewards.zero_cmd_stillness_exp.weight = 11.0
        self.rewards.zero_cmd_stillness_exp.params["wheel_asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.zero_cmd_velocity_brake.weight = -7.0
        self.rewards.zero_cmd_velocity_brake.params["wheel_asset_cfg"].joint_names = self.wheel_joint_names

        # Bug #3 fix: 5x posture lock only below 0.015; turn/side relief on hipx, hipy & knee from 0.02
        self.rewards.hipx_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipx_joint_pos_penalty.weight = -1.5
        self.rewards.hipx_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipx_joint_names
        self.rewards.hipx_joint_pos_penalty.params["command_threshold"] = 0.015
        self.rewards.hipx_joint_pos_penalty.params["velocity_threshold"] = 0.05
        self.rewards.hipx_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.hipx_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.hipx_joint_pos_penalty.params["turn_side_scale"] = 0.15
        self.rewards.hipx_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.hipx_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.hipx_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.25

        self.rewards.hipy_joint_pos_penalty.weight = -0.5
        self.rewards.hipy_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipy_joint_names
        self.rewards.hipy_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipy_joint_pos_penalty.params["command_threshold"] = 0.015
        self.rewards.hipy_joint_pos_penalty.params["velocity_threshold"] = 0.05
        self.rewards.hipy_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.params["turn_side_scale"] = 0.15
        self.rewards.hipy_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.hipy_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.hipy_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.1

        self.rewards.knee_joint_pos_penalty.weight = -0.3
        self.rewards.knee_joint_pos_penalty.params["asset_cfg"].joint_names = self.knee_joint_names
        self.rewards.knee_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.knee_joint_pos_penalty.params["command_threshold"] = 0.015
        self.rewards.knee_joint_pos_penalty.params["velocity_threshold"] = 0.05
        self.rewards.knee_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.knee_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.knee_joint_pos_penalty.params["turn_side_scale"] = 0.15
        self.rewards.knee_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.knee_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.knee_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.1

        self.rewards.wheel_vel_penalty.weight = 0
        self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = self.foot_link_name
        self.rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_mirror.weight = 0.0
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["fl_(hipx|hipy|knee).*", "hr_(hipx|hipy|knee).*"],
            ["fr_(hipx|hipy|knee).*", "hl_(hipx|hipy|knee).*"],
        ]

        # Action penalties
        self.rewards.action_rate_l2.weight = -0.025
        self.rewards.action_smooth_l2.weight = -0.02

        # Contact sensor
        self.rewards.undesired_contacts.weight = -2.0
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        self.rewards.contact_forces.weight = -1.5e-4
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]

        # Velocity-tracking rewards (crisp nominal + Bug #5 fine EMA low-speed kernels + progress + micro-step)
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.10)
        self.rewards.track_ang_vel_z_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.25)

        self.rewards.track_lin_vel_xy_fine_exp.weight = 10.0
        self.rewards.track_ang_vel_z_fine_exp.weight = 10.0
        self.rewards.low_speed_progress_alignment.weight = 6.0
        self.rewards.low_speed_yaw_diff_wheel_exp.weight = 2.5
        self.rewards.low_speed_yaw_diff_wheel_exp.params["wheel_asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.feet_air_time_low_y_yaw.weight = 4.0
        self.rewards.feet_air_time_low_y_yaw.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.low_speed_y_yaw_stepping_catalyst.weight = 3.0
        self.rewards.low_speed_y_yaw_stepping_catalyst.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.low_speed_y_yaw_stepping_catalyst.params["asset_cfg"].body_names = [self.foot_link_name]

        # Strictly flat low-speed pure-axis yaw decoupling & orthogonal drift suppression
        self.rewards.pure_axis_yaw_decoupling_exp.weight = 2.6
        self.rewards.pure_axis_yaw_decoupling_exp.params["std"] = 0.010
        self.rewards.pure_axis_yaw_decoupling_exp.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_yaw_huber_penalty.weight = -4.5
        self.rewards.pure_axis_yaw_huber_penalty.params["deadband"] = 0.002
        self.rewards.pure_axis_yaw_huber_penalty.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_orthogonal_vel_exp.weight = 2.0

        # Stochastic reward-level anchor disabled (0.0) so actor std is NEVER crushed;
        # deterministic-mean S10AnchoredPPO BC loss alone anchors nominal speeds & obstacles.
        self.rewards.factory_action_anchor.weight = 0.0

        # Others
        self.rewards.feet_air_time.weight = 0
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact.weight = 0
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact_without_cmd.weight = 0.0
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_air_time_ang_z_M20.weight = 0.0
        self.rewards.feet_air_time_ang_z_M20.params["threshold"] = 0.2
        self.rewards.feet_air_time_ang_z_M20.params["foot_height_threshold"] = 0.00
        self.rewards.feet_air_time_ang_z_M20.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_air_time_ang_z_M20.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_stumble.weight = -0.2
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.weight = 0
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.weight = -0.5
        self.rewards.feet_slide_ang_z_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.params["cmd_ang_threshold"] = 0.70
        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = 0
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("fl_wheel", "hr_wheel"), ("fr_wheel", "hl_wheel"))
        self.rewards.upward.weight = 0.0

        # Anti-lift shaping for pure low-speed X wheel rolling on flat terrain
        self.rewards.anti_lift_low_speed_x.weight = -0.35
        self.rewards.anti_lift_low_speed_x.params["sensor_cfg"].body_names = [self.foot_link_name]

        # Bug #4 fix: adaptive rotation gait active from |wz| >= 0.025 (fixes strict > 0.05)
        self.rewards.rotation_gait_status.func = rotation_gait_status_s10
        self.rewards.rotation_gait_status.weight = 2.0
        self.rewards.rotation_gait_status.params = {
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[self.foot_link_name]),
            "asset_cfg": SceneEntityCfg("robot", body_names=[self.foot_link_name]),
            "group_a_body_names": ["fl_wheel", "hr_wheel"],
            "group_b_body_names": ["fr_wheel", "hl_wheel"],
            "low_target_height": 0.022,
            "high_target_height": 0.05,
            "lin_vel_threshold": 0.5,
            "ang_vel_threshold": 0.025,
            "low_yaw_scale": 0.35,
        }

        self.rewards.rotation_gait_symmetry.func = RotationGaitSymmetryS10
        self.rewards.rotation_gait_symmetry.weight = 10.0
        self.rewards.rotation_gait_symmetry.params = {
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[self.foot_link_name]),
            "group_a_body_names": ["fl_wheel", "hr_wheel"],
            "group_b_body_names": ["fr_wheel", "hl_wheel"],
            "target_duty": 0.5,
            "std": 0.2,
            "lin_vel_threshold": 0.5,
            "ang_vel_threshold": 0.025,
            "low_yaw_scale": 0.35,
            "include_low_y": True,
            "low_y_min": 0.015,
            "low_y_max": 0.42,
            "low_y_ortho_max": 0.03,
            "window_s": 1.5,
        }

        self.rewards.bad_orientation_penalty.weight = -8e1

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        self.curriculum.terrain_levels = CurrTerm(
            func=terrain_levels_vel_s10,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "min_eval_cmd": 0.30,
                "min_gait_level_terrain": 3.0,
            },
        )
        self.curriculum.command_levels = None

        # ------------------------------Commands (Bug #1 fix)------------------------------
        self.commands.base_velocity.lin_vel_threshold = 0.015
        self.commands.base_velocity.ranges.lin_vel_x = (-1.8, 1.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.8, 0.8)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # Stratified sampling: 12% zero, 54% low-to-bridge single-axis/combined, 13% full single-axis, 21% full rough
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_zero_vel_envs = 0.12
        self.commands.base_velocity.rel_only_lin_y_envs = 0.04
        self.commands.base_velocity.rel_only_lin_x_envs = 0.05
        self.commands.base_velocity.rel_only_ang_z_envs = 0.04
        self.commands.base_velocity.rel_low_lin_x_envs = 0.09
        self.commands.base_velocity.rel_low_lin_y_envs = 0.22
        self.commands.base_velocity.rel_low_ang_z_envs = 0.20
        self.commands.base_velocity.rel_low_combined_envs = 0.03
        # Bridge Y up to 0.44 & Yaw up to 0.62 so asymmetric factory stepping covers the full deadzone band
        self.commands.base_velocity.low_lin_x_range = (0.025, 0.28)
        self.commands.base_velocity.low_lin_y_range = (0.025, 0.44)
        self.commands.base_velocity.low_ang_z_range = (0.025, 0.62)
        self.commands.base_velocity.low_speed_focus_prob = 0.45
        self.commands.base_velocity.low_speed_focus_range = (0.035, 0.085)

        # Disable zero-weight terms only when instantiated directly (subclasses call after overrides)
        if self.__class__.__name__ == "DeeproboticsS10RoughEnvCfg":
            self.disable_zero_weight_rewards()


# ---------------------------------------------------------------------------
# 3 Specialized Parallel GPU Fine-Tuning Recipe Environments
# ---------------------------------------------------------------------------

@configclass
class DeeproboticsS10AnchorEnvCfg(DeeproboticsS10RoughEnvCfg):
    """Recipe W8-A (`champion_balanced`): Zero-seed polish from W6b_A_iter200 w/ diff_gain=14.0 yaw, 0.15x low-Y & 0.05x obstacle thermal relief, slashed stepping bribes & 1.60 obstacle lock."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_joint_stiction.params["stiction_range"] = (0.0, 0.55)
        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 5.5)
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.025, 0.025),
            "y": (-0.025, 0.025),
            "z": (-0.015, 0.015),
        }
        # Zero-cmd < 0.008 m lock (with non-vanishing linear/Huber brake)
        self.rewards.zero_cmd_stillness_exp.weight = 14.0
        self.rewards.zero_cmd_velocity_brake.weight = -8.0

        # Non-starving EMA calibration + physical S10 diff_gain=14.0 yaw
        self.rewards.track_lin_vel_xy_fine_exp.weight = 11.0
        self.rewards.track_lin_vel_xy_fine_exp.params["std"] = 0.038
        self.rewards.track_lin_vel_xy_fine_exp.params["neg_y_boost"] = 1.35
        self.rewards.track_lin_vel_xy_fine_exp.params["low_y_boost"] = 1.25
        self.rewards.track_ang_vel_z_fine_exp.weight = 12.0
        self.rewards.track_ang_vel_z_fine_exp.params["std"] = 0.032
        self.rewards.low_speed_progress_alignment.weight = 6.5
        self.rewards.low_speed_progress_alignment.params["overspeed_slope"] = 0.25
        self.rewards.low_speed_progress_alignment.params["neg_y_boost"] = 1.35
        self.rewards.low_speed_progress_alignment.params["low_y_boost"] = 1.25
        self.rewards.low_speed_yaw_diff_wheel_exp.weight = 3.5
        self.rewards.low_speed_yaw_diff_wheel_exp.params["diff_gain"] = 14.0
        self.rewards.low_speed_yaw_diff_wheel_exp.params["diff_std"] = 0.65

        # Slash unconditional stepping bribes on polish (prevents 3x Y overspeed & zero_cmd bleed!)
        self.rewards.feet_air_time_low_y_yaw.weight = 0.4
        self.rewards.low_speed_y_yaw_stepping_catalyst.weight = 0.3
        self.rewards.rotation_gait_symmetry.params["low_yaw_scale"] = 0.10

        # Progress-gated yaw decoupling (prog_floor=0.0, softened huber=-2.2)
        self.rewards.pure_axis_yaw_decoupling_exp.weight = 3.5
        self.rewards.pure_axis_yaw_decoupling_exp.params["std"] = 0.012
        self.rewards.pure_axis_yaw_decoupling_exp.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_yaw_huber_penalty.weight = -2.2
        self.rewards.pure_axis_yaw_huber_penalty.params["deadband"] = 0.002
        self.rewards.pure_axis_yaw_huber_penalty.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_yaw_huber_penalty.params["prog_floor"] = 0.0
        self.rewards.pure_axis_orthogonal_vel_exp.weight = 2.2

        # Cool ALL 16 joints <= Factory while protecting low-Y (0.15x) & obstacles (0.05x)
        self.rewards.joint_torques_l2.weight = -3.8e-5
        self.rewards.joint_torque_per_joint_balance.weight = -0.035
        self.rewards.joint_torque_per_joint_balance.params["headroom_ratio"] = 0.84
        self.rewards.joint_torque_per_joint_balance.params["rough_span_threshold"] = 0.06
        self.rewards.joint_torque_per_joint_balance.params["rough_attenuation"] = 0.05
        self.rewards.joint_torque_per_joint_balance.params["command_name"] = "base_velocity"
        self.rewards.joint_torque_per_joint_balance.params["low_y_attenuation"] = 0.15
        self.rewards.factory_action_anchor.weight = 0.0
        if self.__class__.__name__ == "DeeproboticsS10AnchorEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10StictionEnvCfg(DeeproboticsS10RoughEnvCfg):
    """Recipe W7-A (`single_stage_700`): Clean 100% single-stage reproducible Factory run with zero-cmd firewall & W7 polish rewards."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_joint_stiction.params["stiction_range"] = (0.0, 0.55)
        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 5.5)
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.025, 0.025),
            "y": (-0.025, 0.025),
            "z": (-0.015, 0.015),
        }
        # Stronger zero-cmd firewall (16% zero slots + 14.0/-8.0 stillness/brake; special sum = 0.83)
        self.commands.base_velocity.rel_zero_vel_envs = 0.16
        self.rewards.zero_cmd_stillness_exp.weight = 14.0
        self.rewards.zero_cmd_velocity_brake.weight = -8.0

        # Tight EMA calibration, mild -Y symmetry, strong differential-wheel low-yaw & yaw decoupling
        self.rewards.track_lin_vel_xy_fine_exp.weight = 10.0
        self.rewards.track_lin_vel_xy_fine_exp.params["std"] = 0.028
        self.rewards.track_lin_vel_xy_fine_exp.params["neg_y_boost"] = 1.25
        self.rewards.track_lin_vel_xy_fine_exp.params["low_y_boost"] = 1.15
        self.rewards.track_ang_vel_z_fine_exp.weight = 12.0
        self.rewards.track_ang_vel_z_fine_exp.params["std"] = 0.028
        self.rewards.low_speed_progress_alignment.weight = 6.0
        self.rewards.low_speed_progress_alignment.params["neg_y_boost"] = 1.25
        self.rewards.low_speed_progress_alignment.params["low_y_boost"] = 1.15
        self.rewards.low_speed_yaw_diff_wheel_exp.weight = 3.5

        self.rewards.feet_air_time_low_y_yaw.weight = 4.5
        self.rewards.low_speed_y_yaw_stepping_catalyst.weight = 3.0
        self.rewards.pure_axis_yaw_decoupling_exp.weight = 3.5
        self.rewards.pure_axis_yaw_decoupling_exp.params["std"] = 0.010
        self.rewards.pure_axis_yaw_decoupling_exp.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_yaw_huber_penalty.weight = -5.5
        self.rewards.pure_axis_yaw_huber_penalty.params["deadband"] = 0.002
        self.rewards.pure_axis_yaw_huber_penalty.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_orthogonal_vel_exp.weight = 2.2

        # Strict 16-joint thermal lock <= Factory
        self.rewards.joint_torques_l2.weight = -3.8e-5
        self.rewards.joint_torque_per_joint_balance.weight = -0.032
        self.rewards.joint_torque_per_joint_balance.params["headroom_ratio"] = 0.85
        self.rewards.joint_torque_per_joint_balance.params["rough_attenuation"] = 0.20
        self.rewards.factory_action_anchor.weight = 0.0
        if self.__class__.__name__ == "DeeproboticsS10StictionEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10ThermalYawEnvCfg(DeeproboticsS10RoughEnvCfg):
    """Recipe W8-B (`champion_strong_yyaw`): Zero-seed polish from W6b_A_iter200 w/ stronger Y/Yaw pull (fine_xy=13.5@0.040, diff_gain=14.5@4.5), 0.10x low-Y & 0.05x obstacle thermal relief, slashed stepping bribes & 1.60 obstacle lock."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_joint_stiction.params["stiction_range"] = (0.0, 0.55)
        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.35, 1.55]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 5.5)
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.025, 0.025),
            "y": (-0.025, 0.025),
            "z": (-0.015, 0.015),
        }

        # Zero-cmd < 0.008 m lock (with non-vanishing linear/Huber brake)
        self.rewards.zero_cmd_stillness_exp.weight = 14.0
        self.rewards.zero_cmd_velocity_brake.weight = -8.0

        # Stronger low-Y/Yaw tracking (wide std=0.040, overspeed_slope=0.20, physical diff_gain=14.5@4.5)
        self.rewards.track_lin_vel_xy_fine_exp.weight = 13.5
        self.rewards.track_lin_vel_xy_fine_exp.params["std"] = 0.040
        self.rewards.track_lin_vel_xy_fine_exp.params["neg_y_boost"] = 1.50
        self.rewards.track_lin_vel_xy_fine_exp.params["low_y_boost"] = 1.40
        self.rewards.track_ang_vel_z_fine_exp.weight = 12.0
        self.rewards.track_ang_vel_z_fine_exp.params["std"] = 0.032
        self.rewards.low_speed_progress_alignment.weight = 7.5
        self.rewards.low_speed_progress_alignment.params["overspeed_slope"] = 0.20
        self.rewards.low_speed_progress_alignment.params["neg_y_boost"] = 1.50
        self.rewards.low_speed_progress_alignment.params["low_y_boost"] = 1.40
        self.rewards.low_speed_yaw_diff_wheel_exp.weight = 4.5
        self.rewards.low_speed_yaw_diff_wheel_exp.params["diff_gain"] = 14.5
        self.rewards.low_speed_yaw_diff_wheel_exp.params["diff_std"] = 0.70

        # Slash unconditional stepping bribes on polish (prevents 3x Y overspeed & zero_cmd bleed!)
        self.rewards.feet_air_time_low_y_yaw.weight = 0.8
        self.rewards.low_speed_y_yaw_stepping_catalyst.weight = 0.6
        self.rewards.rotation_gait_symmetry.params["low_yaw_scale"] = 0.10

        # Progress-gated yaw decoupling (prog_floor=0.0, softened huber=-1.8)
        self.rewards.pure_axis_yaw_decoupling_exp.weight = 3.5
        self.rewards.pure_axis_yaw_decoupling_exp.params["std"] = 0.012
        self.rewards.pure_axis_yaw_decoupling_exp.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_yaw_huber_penalty.weight = -1.8
        self.rewards.pure_axis_yaw_huber_penalty.params["deadband"] = 0.002
        self.rewards.pure_axis_yaw_huber_penalty.params["lateral_boost"] = 2.0
        self.rewards.pure_axis_yaw_huber_penalty.params["prog_floor"] = 0.0
        self.rewards.pure_axis_orthogonal_vel_exp.weight = 2.2

        # Cool ALL 16 joints <= Factory on nominal/X/zero while protecting low-Y (0.10x) & obstacles (0.05x)
        self.rewards.joint_torques_l2.weight = -3.8e-5
        self.rewards.joint_torque_per_joint_balance.weight = -0.028
        self.rewards.joint_torque_per_joint_balance.params["headroom_ratio"] = 0.85
        self.rewards.joint_torque_per_joint_balance.params["rough_span_threshold"] = 0.06
        self.rewards.joint_torque_per_joint_balance.params["rough_attenuation"] = 0.05
        self.rewards.joint_torque_per_joint_balance.params["command_name"] = "base_velocity"
        self.rewards.joint_torque_per_joint_balance.params["low_y_attenuation"] = 0.10
        self.rewards.factory_action_anchor.weight = 0.0
        if self.__class__.__name__ == "DeeproboticsS10ThermalYawEnvCfg":
            self.disable_zero_weight_rewards()

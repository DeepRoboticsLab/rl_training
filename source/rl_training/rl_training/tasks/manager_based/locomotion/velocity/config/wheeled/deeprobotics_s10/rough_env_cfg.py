# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import MeshPlaneTerrainCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    CommandsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from .actions import S10DelayedJointPositionActionCfg, S10DelayedJointVelocityActionCfg
from .commands import S10StratifiedVelocityCommandCfg
from .rewards import (
    AirborneDiagonalSwingClearance,
    GaitCycleCrossAxisPenalty,
    GaitCycleFineVelocityTracking,
    HotJointRMSTorquePenalty,
    ProlongedAirPenalty,
    ScaleInvariantVelocityTracking,
    SteadyStateThermalLsePenalty,
    TurnOrSideGaitSymmetry,
    VelocityErrorL1Penalty,
    all_feet_grounded_on_straight_or_zero,
    anti_stance_freeze_penalty,
    joint_pos_penalty_turn_side,
    low_speed_directional_progress,
    low_speed_yaw_rate_lock_l2,
    stance_wheel_horizontal_slip_penalty,
    straight_lr_torque_balance_l2,
    turn_or_side_gait_status,
    zero_cmd_wheel_and_body_vel_l2,
)

##
# Pre-defined configs
##
from rl_training.assets.deeprobotics import DEEPROBOTICS_S10_CFG  # isort: skip


@configclass
class DeeproboticsS10CommandsCfg(CommandsCfg):
    """S10-isolated command configuration."""

    base_velocity = S10StratifiedVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=S10StratifiedVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.8, 1.8), lin_vel_y=(-0.8, 0.8), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )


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
class DeeproboticsS10RewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    track_lin_vel_xy_fine_exp = RewTerm(
        func=GaitCycleFineVelocityTracking,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "axis": "xy",
            "std": 0.055,
            "ema_tau": 0.32,
            "min_cmd": 0.014,
            "max_cmd": 0.25,
            "ramp_in": 0.008,
            "fade_width": 0.10,
        },
    )

    track_ang_vel_z_fine_exp = RewTerm(
        func=GaitCycleFineVelocityTracking,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "axis": "z",
            "std": 0.055,
            "ema_tau": 0.32,
            "min_cmd": 0.014,
            "max_cmd": 0.25,
            "ramp_in": 0.008,
            "fade_width": 0.10,
        },
    )

    low_speed_directional_progress = RewTerm(
        func=low_speed_directional_progress,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.014,
            "max_cmd": 0.22,
            "ramp_in": 0.008,
            "fade_width": 0.08,
            "x_scale": 0.85,
            "y_scale": 1.25,
            "z_scale": 1.65,
        },
    )

    zero_cmd_wheel_vel_l2 = RewTerm(
        func=zero_cmd_wheel_and_body_vel_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.014,
            "body_lin_scale": 16.0,
            "body_ang_scale": 6.0,
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
        },
    )

    gait_cycle_cross_axis_penalty = RewTerm(
        func=GaitCycleCrossAxisPenalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.014,
            "max_cmd": 0.22,
            "ema_tau": 0.40,
            "lin_std": 0.022,
            "ang_std": 0.014,
            "lateral_wheel_brake": 0.02,
            "wheel_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
        },
    )

    prolonged_air_penalty = RewTerm(
        func=ProlongedAirPenalty,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "max_air_time": 0.45,
        },
    )

    hot_joint_torque_excess = RewTerm(
        func=HotJointRMSTorquePenalty,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "command_name": "base_velocity",
            "envelope_nm": 6.05,
            "total_tau_sq_limit": 182.0,
            "ema_tau": 0.60,
            "max_cmd": 0.26,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    steady_state_thermal_lse = RewTerm(
        func=SteadyStateThermalLsePenalty,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "ema_tau": 0.80,
            "mech_coef": 0.25,
            "lse_temp": 16.0,
            "ref_power": 25.0,
            "sum_weight": 0.45,
            "lse_weight": 0.55,
            "rough_scale": 0.25,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    straight_lr_torque_balance = RewTerm(
        func=straight_lr_torque_balance_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "left_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
                    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
                ],
                preserve_order=True,
            ),
            "right_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
                    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
                ],
                preserve_order=True,
            ),
            "lat_threshold": 0.02,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    stance_wheel_horizontal_slip = RewTerm(
        func=stance_wheel_horizontal_slip_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel"),
            "y_cmd_threshold": 0.014,
            "z_cmd_threshold": 0.014,
            "contact_force_threshold": 1.0,
            "quad_scale": 6.0,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    airborne_diagonal_swing_clearance = RewTerm(
        func=AirborneDiagonalSwingClearance,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel"),
            "group_a_body_names": ["fl_wheel", "hr_wheel"],
            "group_b_body_names": ["fr_wheel", "hl_wheel"],
            "target_height_y": 0.050,
            "target_height_z": 0.036,
            "target_air_time": 0.24,
            "y_cmd_threshold": 0.014,
            "z_cmd_threshold": 0.014,
            "contact_force_threshold": 1.0,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    all_feet_grounded_straight = RewTerm(
        func=all_feet_grounded_on_straight_or_zero,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "lat_ang_threshold": 0.010,
            "contact_force_threshold": 1.0,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    low_speed_yaw_rate_lock = RewTerm(
        func=low_speed_yaw_rate_lock_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "y_cmd_threshold": 0.014,
            "z_cmd_max": 0.005,
            "x_cmd_max": 0.005,
            "yaw_scale": 0.055,
            "vx_scale": 0.045,
        },
    )

    is_alive = RewTerm(func=mdp.is_alive, weight=0.0)

    track_lin_vel_xy_rel = RewTerm(
        func=ScaleInvariantVelocityTracking,
        weight=0.0,
        params={"command_name": "base_velocity", "axis": "xy", "rel_std": 0.34, "min_std": 0.018, "ema_tau": 0.30},
    )

    track_ang_vel_z_rel = RewTerm(
        func=ScaleInvariantVelocityTracking,
        weight=0.0,
        params={"command_name": "base_velocity", "axis": "z", "rel_std": 0.34, "min_std": 0.018, "ema_tau": 0.30},
    )

    anti_stance_freeze = RewTerm(
        func=anti_stance_freeze_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
            "y_cmd_threshold": 0.014,
            "z_cmd_threshold": 0.014,
            "contact_force_threshold": 1.0,
            "height_sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    vel_error_l1 = RewTerm(
        func=VelocityErrorL1Penalty,
        weight=0.0,
        params={"command_name": "base_velocity", "ema_tau": 0.32, "xy_scale": 1.0, "z_scale": 0.85, "max_err": 1.5},
    )


@configclass
class DeeproboticsS10RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    commands: DeeproboticsS10CommandsCfg = DeeproboticsS10CommandsCfg()
    actions: DeeproboticsS10ActionsCfg = DeeproboticsS10ActionsCfg()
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

        # ------------------------------Sence------------------------------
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
        self.events.randomize_rigid_body_mass.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_joint_friction = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "friction_distribution_params": (0.0, 0.45),
                "operation": "abs",
                "distribution": "uniform",
            },
        )

        # ------------------------------Sub-terrains------------------------------
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains

        # Flat plane terrain (36%) for clean micro-gait + 64% rough obstacles for full Gate-2 mastery
        sub_terrains["flat"] = MeshPlaneTerrainCfg(proportion=0.36, size=(8.0, 8.0))

        # MeshPyramidStairsTerrainCfg
        sub_terrains["pyramid_stairs"].proportion = 0.12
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

        # MeshRandomGridTerrainCfg
        sub_terrains["boxes"].proportion = 0.12
        sub_terrains["boxes"].size = (8.0, 8.0)
        sub_terrains["boxes"].flat_patch_sampling = None
        sub_terrains["boxes"].grid_width = 0.45
        sub_terrains["boxes"].grid_height_range = (0.025, 0.2)
        sub_terrains["boxes"].platform_width = 2.0
        sub_terrains["boxes"].holes = False

        # HfRandomUniformTerrainCfg
        sub_terrains["random_rough"].proportion = 0.16
        sub_terrains["random_rough"].size = (8.0, 8.0)
        sub_terrains["random_rough"].flat_patch_sampling = None
        sub_terrains["random_rough"].border_width = 0.25
        sub_terrains["random_rough"].horizontal_scale = 0.1
        sub_terrains["random_rough"].vertical_scale = 0.005
        sub_terrains["random_rough"].slope_threshold = 0.75
        sub_terrains["random_rough"].noise_range = (0.0, 0.08)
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
        sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.4)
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
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.4)
        sub_terrains["hf_pyramid_slope_inv"].platform_width = 2.0
        sub_terrains["hf_pyramid_slope_inv"].inverted = True

        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.85, 1.30]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.80, 1.25]
        self.events.randomize_rigid_body_material.params["restitution_range"] = [0.05, 0.12]

        # ------------------------------Rewards------------------------------
        # General
        self.rewards.is_terminated.weight = 0

        # Root penalties
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.02
        self.rewards.flat_orientation_l2.weight = -20.0
        self.rewards.base_height_l2.weight = -1.5
        self.rewards.base_height_l2.params["target_height"] = 0.40
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = 0
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = -2.5e-5
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_torques_wheel_l2.weight = 0
        self.rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_vel_l2.weight = 0
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_wheel_l2.weight = 0
        self.rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_acc_l2.weight = -2e-7
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_acc_wheel_l2.weight = -1e-7
        self.rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_pos_limits.weight = -0.0
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_limits.weight = 0
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_power.weight = -1.0e-5
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.hot_joint_torque_excess.weight = -0.32
        self.rewards.hot_joint_torque_excess.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.steady_state_thermal_lse.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.func = mdp.stand_still_without_cmd
        self.rewards.stand_still.weight = -2.4
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.params["command_threshold"] = 0.014
        self.rewards.hipx_joint_pos_penalty.weight = -1.5
        self.rewards.hipx_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipx_joint_names
        self.rewards.hipx_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipx_joint_pos_penalty.params["command_threshold"] = 0.014
        self.rewards.hipx_joint_pos_penalty.params["ang_cmd_threshold"] = 0.014
        self.rewards.hipx_joint_pos_penalty.params["y_cmd_threshold"] = 0.014
        self.rewards.hipx_joint_pos_penalty.params["smooth_transition_width"] = 0.008
        self.rewards.hipx_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.hipx_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.weight = -0.5
        self.rewards.hipy_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipy_joint_names
        self.rewards.hipy_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipy_joint_pos_penalty.params["command_threshold"] = 0.014
        self.rewards.hipy_joint_pos_penalty.params["ang_cmd_threshold"] = 0.014
        self.rewards.hipy_joint_pos_penalty.params["y_cmd_threshold"] = 0.014
        self.rewards.hipy_joint_pos_penalty.params["smooth_transition_width"] = 0.008
        self.rewards.hipy_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.hipy_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.hipy_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.1
        self.rewards.knee_joint_pos_penalty.weight = -0.3
        self.rewards.knee_joint_pos_penalty.params["asset_cfg"].joint_names = self.knee_joint_names
        self.rewards.knee_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.knee_joint_pos_penalty.params["command_threshold"] = 0.014
        self.rewards.knee_joint_pos_penalty.params["ang_cmd_threshold"] = 0.014
        self.rewards.knee_joint_pos_penalty.params["y_cmd_threshold"] = 0.014
        self.rewards.knee_joint_pos_penalty.params["smooth_transition_width"] = 0.008
        self.rewards.knee_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.knee_joint_pos_penalty.params["xz_norm_max"] = 0.1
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

        # Velocity-tracking rewards
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.15)
        self.rewards.track_ang_vel_z_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.25)
        self.rewards.zero_cmd_wheel_vel_l2.weight = -1.10
        self.rewards.zero_cmd_wheel_vel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.gait_cycle_cross_axis_penalty.weight = -1.45
        self.rewards.gait_cycle_cross_axis_penalty.params["lin_std"] = 0.024
        self.rewards.gait_cycle_cross_axis_penalty.params["ang_std"] = 0.015
        self.rewards.track_lin_vel_xy_fine_exp.weight = 5.2
        self.rewards.track_ang_vel_z_fine_exp.weight = 6.0
        self.rewards.low_speed_directional_progress.weight = 3.0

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
        self.rewards.feet_slide_ang_z_cmd.weight = -0.4
        self.rewards.feet_slide_ang_z_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.params["cmd_ang_threshold"] = 0.30
        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = 0
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("fl_wheel", "hr_wheel"), ("fr_wheel", "hl_wheel"))
        self.rewards.upward.weight = 0.0
        self.rewards.prolonged_air_penalty.weight = -2.0

        # Unhackable symmetric diagonal gait rewards for BOTH wz and low-speed vy
        self.rewards.rotation_gait_status.func = turn_or_side_gait_status
        self.rewards.rotation_gait_status.weight = 4.5
        self.rewards.rotation_gait_status.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_status.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_status.params["group_a_body_names"] = ["fl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_status.params["group_b_body_names"] = ["fr_wheel", "hl_wheel"]
        self.rewards.rotation_gait_status.params["target_height"] = 0.036
        self.rewards.rotation_gait_status.params["lin_vel_threshold"] = 0.08
        self.rewards.rotation_gait_status.params["ang_vel_threshold"] = 0.015
        self.rewards.rotation_gait_status.params["ang_vel_max"] = 0.28
        self.rewards.rotation_gait_status.params["y_vel_threshold"] = 0.015
        self.rewards.rotation_gait_status.params["y_vel_max"] = 0.24
        self.rewards.rotation_gait_status.params["side_ortho_threshold"] = 0.06
        self.rewards.rotation_gait_status.params["height_sensor_cfg"] = SceneEntityCfg("height_scanner_base")

        self.rewards.rotation_gait_symmetry.func = TurnOrSideGaitSymmetry
        self.rewards.rotation_gait_symmetry.weight = 12.0
        self.rewards.rotation_gait_symmetry.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_symmetry.params["group_a_body_names"] = ["fl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_symmetry.params["group_b_body_names"] = ["fr_wheel", "hl_wheel"]
        self.rewards.rotation_gait_symmetry.params["target_duty"] = 0.62
        self.rewards.rotation_gait_symmetry.params["std"] = 0.18
        self.rewards.rotation_gait_symmetry.params["lin_vel_threshold"] = 0.08
        self.rewards.rotation_gait_symmetry.params["ang_vel_threshold"] = 0.015
        self.rewards.rotation_gait_symmetry.params["ang_vel_max"] = 0.28
        self.rewards.rotation_gait_symmetry.params["y_vel_threshold"] = 0.015
        self.rewards.rotation_gait_symmetry.params["y_vel_max"] = 0.24
        self.rewards.rotation_gait_symmetry.params["side_ortho_threshold"] = 0.06
        self.rewards.rotation_gait_symmetry.params["height_sensor_cfg"] = SceneEntityCfg("height_scanner_base")

        self.rewards.bad_orientation_penalty.weight = -8e+1
        if self.__class__.__name__ == "DeeproboticsS10RoughEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        self.curriculum.command_levels = None

        # ------------------------------Commands------------------------------
        self.commands.base_velocity.ranges.lin_vel_x = (-1.8, 1.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.8, 0.8)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # Fixed-proportion special-case samples (dual-caliber SI 0.05 & /STEER 0.025..0.075)
        self.commands.base_velocity.small_cmd_threshold = 0.014
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_zero_vel_envs = 0.06
        self.commands.base_velocity.rel_only_lin_y_envs = 0.13
        self.commands.base_velocity.rel_only_lin_x_envs = 0.06
        self.commands.base_velocity.rel_only_ang_z_envs = 0.08
        self.commands.base_velocity.rel_low_speed_lin_x_envs = 0.08
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.14
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.14
        self.commands.base_velocity.low_speed_lin_x_range = (0.020, 0.14)
        self.commands.base_velocity.low_speed_lin_y_range = (0.020, 0.14)
        self.commands.base_velocity.low_speed_ang_z_range = (0.020, 0.14)


@configclass
class DeeproboticsS10ThermalCruiseEnvCfg(DeeproboticsS10RoughEnvCfg):
    """V2 Specialist A: Full-regime flat/slope/cobble thermal-minimum cruise & zero-hold specialist.

    Uses ``SteadyStateThermalLsePenalty`` + ``straight_lr_torque_balance`` while relaxing crouched
    knee/hipy posture lock so all 16 joints settle into a cool, upright, left-right symmetric equilibrium.
    """

    def __post_init__(self):
        super().__post_init__()

        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["flat"].proportion = 0.56
        sub_terrains["pyramid_stairs"].proportion = 0.0
        sub_terrains["pyramid_stairs_inv"].proportion = 0.0
        sub_terrains["boxes"].proportion = 0.0
        sub_terrains["random_rough"].proportion = 0.16
        sub_terrains["random_rough"].noise_range = (0.0, 0.045)
        sub_terrains["hf_pyramid_slope"].proportion = 0.14
        sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.36)
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.14
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.36)

        # Broaden friction/stiction DR for Sim2Real consistency
        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.45, 1.35]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.40, 1.30]
        self.events.randomize_joint_friction.params["friction_distribution_params"] = (0.0, 0.50)

        # Relax crouched posture anchors so the policy can adopt a cool upright neutral stance
        self.rewards.base_height_l2.weight = -1.2
        self.rewards.base_height_l2.params["target_height"] = 0.415
        self.rewards.flat_orientation_l2.weight = -22.0
        self.rewards.hipx_joint_pos_penalty.weight = -0.35
        self.rewards.hipy_joint_pos_penalty.weight = -0.10
        self.rewards.knee_joint_pos_penalty.weight = -0.05
        self.rewards.stand_still.weight = -0.50

        # Strong full-regime EMA + LogSumExp thermal optimizer & L/R symmetry
        self.rewards.steady_state_thermal_lse.weight = -2.2
        self.rewards.steady_state_thermal_lse.params["rough_scale"] = 0.40
        self.rewards.straight_lr_torque_balance.weight = -0.80
        self.rewards.joint_torques_l2.weight = -1.8e-4
        self.rewards.joint_power.weight = -6.0e-5
        self.rewards.hot_joint_torque_excess.weight = 0.0
        self.rewards.action_rate_l2.weight = -0.035
        self.rewards.action_smooth_l2.weight = -0.025

        # Crisp tracking across zero, low-speed vx, and full cruise range
        self.rewards.track_lin_vel_xy_exp.weight = 6.5
        self.rewards.track_ang_vel_z_exp.weight = 3.5
        self.rewards.track_lin_vel_xy_fine_exp.weight = 3.0
        self.rewards.track_ang_vel_z_fine_exp.weight = 2.0
        self.rewards.low_speed_directional_progress.weight = 1.2
        self.rewards.zero_cmd_wheel_vel_l2.weight = -2.0
        self.rewards.rotation_gait_status.weight = 1.5
        self.rewards.rotation_gait_symmetry.weight = 4.0

        self.commands.base_velocity.terrain_aware_stratification = False
        self.commands.base_velocity.ranges.lin_vel_x = (-1.6, 1.6)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.6, 0.6)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.9, 0.9)
        self.commands.base_velocity.rel_standing_envs = 0.04
        self.commands.base_velocity.rel_zero_vel_envs = 0.14
        self.commands.base_velocity.rel_only_lin_x_envs = 0.28
        self.commands.base_velocity.rel_only_lin_y_envs = 0.14
        self.commands.base_velocity.rel_only_ang_z_envs = 0.10
        self.commands.base_velocity.rel_low_speed_lin_x_envs = 0.12
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.04
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.04

        self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10ObstacleEnvCfg(DeeproboticsS10RoughEnvCfg):
    """V2 Specialist B: High- and medium-speed rough-terrain obstacle & stair specialist.

    Focused on stairs (4..22 cm), boxes (4..18 cm), steep slopes (up to 22 deg), and cobbles at
    both 0.50..0.80 m/s and 1.20..1.80 m/s with moderate thermal regularization so obstacle torque
    stays lower than factory without any high-speed stair falls.
    """

    def __post_init__(self):
        super().__post_init__()

        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["flat"].proportion = 0.08
        sub_terrains["pyramid_stairs"].proportion = 0.28
        sub_terrains["pyramid_stairs"].step_height_range = (0.04, 0.22)
        sub_terrains["pyramid_stairs_inv"].proportion = 0.12
        sub_terrains["pyramid_stairs_inv"].step_height_range = (0.04, 0.18)
        sub_terrains["boxes"].proportion = 0.24
        sub_terrains["boxes"].grid_height_range = (0.04, 0.19)
        sub_terrains["random_rough"].proportion = 0.08
        sub_terrains["hf_pyramid_slope"].proportion = 0.10
        sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.42)
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.10
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.42)

        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.65, 1.35]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.60, 1.30]

        # Moderate thermal pressure that trims excess heat on obstacles without starving stair lift
        self.rewards.steady_state_thermal_lse.weight = -0.45
        self.rewards.steady_state_thermal_lse.params["rough_scale"] = 0.35
        self.rewards.straight_lr_torque_balance.weight = -0.15
        self.rewards.joint_torques_l2.weight = -4.5e-5
        self.rewards.joint_power.weight = -2.0e-5
        self.rewards.hot_joint_torque_excess.weight = 0.0

        # Emphasize robust obstacle traversal and stumble avoidance across 0.5..1.8 m/s
        self.rewards.track_lin_vel_xy_exp.weight = 6.5
        self.rewards.track_ang_vel_z_exp.weight = 3.2
        self.rewards.feet_stumble.weight = -0.60
        self.rewards.flat_orientation_l2.weight = -16.0
        self.rewards.hipy_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.05
        self.rewards.knee_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.05
        self.rewards.track_lin_vel_xy_fine_exp.weight = 0.0
        self.rewards.track_ang_vel_z_fine_exp.weight = 0.0
        self.rewards.low_speed_directional_progress.weight = 0.0
        self.rewards.rotation_gait_status.weight = 0.0
        self.rewards.rotation_gait_symmetry.weight = 0.0
        self.rewards.gait_cycle_cross_axis_penalty.weight = 0.0

        self.commands.base_velocity.terrain_aware_stratification = False
        self.commands.base_velocity.ranges.lin_vel_x = (-1.4, 1.85)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.9, 0.9)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_zero_vel_envs = 0.03
        self.commands.base_velocity.rel_only_lin_x_envs = 0.55
        self.commands.base_velocity.rel_only_lin_y_envs = 0.06
        self.commands.base_velocity.rel_only_ang_z_envs = 0.06
        self.commands.base_velocity.rel_low_speed_lin_x_envs = 0.0
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.0
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.0

        self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10UnifiedCruiseObsEnvCfg(DeeproboticsS10RoughEnvCfg):
    """V2.2 Unified Mid/High-Speed Cruise + Full-Obstacle Thermal-Optimized Specialist.

    Warm-started from the Obstacle specialist to jointly master flat cruise (exact vx=0.5/1.0,
    vy=0.4, wz=0.5 with low steady-state torque) and all obstacle terrains (boxes, stairs, slopes,
    cobbles) in one coherent 512/256/128 teacher, eliminating cross-teacher conflict in DAgger.
    """

    def __post_init__(self):
        super().__post_init__()

        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["flat"].proportion = 0.34
        sub_terrains["pyramid_stairs"].proportion = 0.20
        sub_terrains["pyramid_stairs"].step_height_range = (0.04, 0.20)
        sub_terrains["pyramid_stairs_inv"].proportion = 0.08
        sub_terrains["pyramid_stairs_inv"].step_height_range = (0.04, 0.16)
        sub_terrains["boxes"].proportion = 0.18
        sub_terrains["boxes"].grid_height_range = (0.04, 0.18)
        sub_terrains["random_rough"].proportion = 0.06
        sub_terrains["hf_pyramid_slope"].proportion = 0.07
        sub_terrains["hf_pyramid_slope"].slope_range = (0.0, 0.40)
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.07
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.40)

        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.60, 1.35]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.55, 1.30]

        # Strong flat thermal reduction (1.0x) with gentle obstacle thermal trimming (0.25x)
        self.rewards.steady_state_thermal_lse.weight = -1.15
        self.rewards.steady_state_thermal_lse.params["rough_scale"] = 0.25
        self.rewards.straight_lr_torque_balance.weight = -0.45
        self.rewards.joint_torques_l2.weight = -9.0e-5
        self.rewards.joint_power.weight = -3.5e-5
        self.rewards.hot_joint_torque_excess.weight = 0.0

        # Crisp tracking on BOTH flat (vx, vy=0.4, wz=0.5) AND rough obstacles
        self.rewards.track_lin_vel_xy_exp.weight = 8.5
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.10)
        self.rewards.track_ang_vel_z_exp.weight = 4.5
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.18)
        self.rewards.feet_stumble.weight = -0.55
        self.rewards.flat_orientation_l2.weight = -18.0
        self.rewards.hipx_joint_pos_penalty.weight = -0.55
        self.rewards.hipy_joint_pos_penalty.weight = -0.18
        self.rewards.hipy_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.05
        self.rewards.knee_joint_pos_penalty.weight = -0.10
        self.rewards.knee_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.05
        self.rewards.action_rate_l2.weight = -0.030
        self.rewards.action_smooth_l2.weight = -0.020
        self.rewards.track_lin_vel_xy_fine_exp.weight = 0.0
        self.rewards.track_ang_vel_z_fine_exp.weight = 0.0
        self.rewards.low_speed_directional_progress.weight = 0.0
        self.rewards.rotation_gait_status.weight = 0.0
        self.rewards.rotation_gait_symmetry.weight = 0.0
        self.rewards.gait_cycle_cross_axis_penalty.weight = 0.0

        self.commands.base_velocity.terrain_aware_stratification = False
        self.commands.base_velocity.ranges.lin_vel_x = (-1.4, 1.85)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.6, 0.6)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.9, 0.9)
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_zero_vel_envs = 0.08
        self.commands.base_velocity.rel_only_lin_x_envs = 0.36
        self.commands.base_velocity.rel_only_lin_y_envs = 0.18
        self.commands.base_velocity.rel_only_ang_z_envs = 0.14
        self.commands.base_velocity.rel_low_speed_lin_x_envs = 0.0
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.0
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.0

        self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10AirborneLowSpeedEnvCfg(DeeproboticsS10RoughEnvCfg):
    """V3 Real-Hardware Airborne Low/Mid-Speed Specialist.

    Trained with:
      1. Continuous 0..24 ms actuator delay (matching real S10 CAN/SDK latency).
      2. Heavy rubber-floor Sim2Real DR (mu in [0.35, 2.00], stiction 0..0.70 Nm, payload -1..+4 kg,
         Kp/Kd 0.82..1.15x, reset joint offsets covering StandUpState & nominal stance).
      3. Anti-scrubbing stance lateral slip penalty + 4-wheel airborne diagonal trot clearance
         (target 5.0 cm on vy, 3.6 cm on wz) + exact L/R mirror symmetry in RSL-RL PPO.
    """

    def __post_init__(self):
        super().__post_init__()

        # 85% flat + 15% mild real-floor unevenness (0..1.8 cm)
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["flat"].proportion = 0.85
        sub_terrains["pyramid_stairs"].proportion = 0.0
        sub_terrains["pyramid_stairs_inv"].proportion = 0.0
        sub_terrains["boxes"].proportion = 0.0
        sub_terrains["random_rough"].proportion = 0.15
        sub_terrains["random_rough"].noise_range = (0.0, 0.020)
        sub_terrains["random_rough"].noise_step = 0.005
        sub_terrains["hf_pyramid_slope"].proportion = 0.0
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.0

        # Exact 60-D symmetric critic observation: [base_lin_vel(3), policy_57(57)]
        self.observations.critic.height_scan = None
        self.observations.critic.base_lin_vel.scale = 2.0
        self.observations.critic.base_ang_vel.scale = 0.25
        self.observations.critic.joint_pos.scale = 1.0
        self.observations.critic.joint_vel.scale = 0.05
        self.observations.critic.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # Continuous 0..23 ms action delay (0..1.15 control steps at 50 Hz) while keeping obs[41:57] un-delayed
        self.actions.joint_pos = S10DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=self.leg_joint_names,
            scale={".*_hipx_joint": 0.125, "^(?!.*_hipx_joint).*": 0.25},
            use_default_offset=True,
            clip={".*": (-100.0, 100.0)},
            preserve_order=True,
            min_delay_steps=0.0,
            max_delay_steps=1.15,
            zero_delay_prob=0.20,
        )
        self.actions.joint_vel = S10DelayedJointVelocityActionCfg(
            asset_name="robot",
            joint_names=self.wheel_joint_names,
            scale=5.0,
            use_default_offset=True,
            clip={".*": (-100.0, 100.0)},
            preserve_order=True,
            min_delay_steps=0.0,
            max_delay_steps=1.15,
            zero_delay_prob=0.20,
        )

        # Heavy Real-S10 Rubber Floor, Stiction, Payload, Kp/Kd, and StandUp Pose DR
        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.35, 2.00]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.35, 1.95]
        self.events.randomize_rigid_body_material.params["restitution_range"] = [0.0, 0.15]
        self.events.randomize_joint_friction.params["friction_distribution_params"] = (0.0, 0.70)
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 4.0)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.82, 1.15)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.80, 1.20)
        self.events.randomize_reset_joints.func = mdp.reset_joints_by_offset
        self.events.randomize_reset_joints.params = {
            "position_range": (-0.15, 0.15),
            "velocity_range": (-0.10, 0.10),
        }
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-1.5, 1.5)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-0.6, 0.6)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}

        # Anti-suicide safety envelope without couch-potato freeze bonus
        self.rewards.is_alive.weight = 0.25
        self.rewards.is_terminated.weight = -100.0

        # Relax crouched posture & vertical-velocity locks so legs freely lift 4..5 cm cleanly
        self.rewards.lin_vel_z_l2.weight = -0.5
        self.rewards.ang_vel_xy_l2.weight = -0.020
        self.rewards.flat_orientation_l2.weight = -10.0
        self.rewards.base_height_l2.weight = -1.2
        self.rewards.base_height_l2.params["target_height"] = 0.405
        self.rewards.hipx_joint_pos_penalty.weight = -0.22
        self.rewards.hipy_joint_pos_penalty.weight = -0.08
        self.rewards.knee_joint_pos_penalty.weight = -0.05
        self.rewards.stand_still.weight = -0.60
        self.rewards.action_rate_l2.weight = -0.010
        self.rewards.action_smooth_l2.weight = -0.006

        # Smooth thermal regularization (gentle so legs freely lift 4..5 cm)
        self.rewards.hot_joint_torque_excess.weight = 0.0
        self.rewards.steady_state_thermal_lse.weight = -0.20
        self.rewards.steady_state_thermal_lse.params["rough_scale"] = 0.40
        self.rewards.straight_lr_torque_balance.weight = -0.35
        self.rewards.joint_torques_l2.weight = -2.5e-5
        self.rewards.joint_power.weight = -1.0e-5

        # Scale-invariant velocity tracking (ZERO freeze freebie at 0.05 m/s!)
        self.rewards.track_lin_vel_xy_exp.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = 0.0
        self.rewards.track_lin_vel_xy_fine_exp.weight = 0.0
        self.rewards.track_ang_vel_z_fine_exp.weight = 0.0
        self.rewards.track_lin_vel_xy_rel.weight = 9.0
        self.rewards.track_ang_vel_z_rel.weight = 7.0
        self.rewards.low_speed_directional_progress.weight = 3.2
        self.rewards.zero_cmd_wheel_vel_l2.weight = -1.2
        self.rewards.gait_cycle_cross_axis_penalty.weight = -1.4
        self.rewards.gait_cycle_cross_axis_penalty.params["lin_std"] = 0.020
        self.rewards.gait_cycle_cross_axis_penalty.params["ang_std"] = 0.012
        self.rewards.gait_cycle_cross_axis_penalty.params["max_cmd"] = 0.30
        self.rewards.low_speed_yaw_rate_lock.weight = -0.60

        # V3.2 Core: Anti-Freeze + True 4-Wheel Airborne Diagonal Trot (vy: 5.0 cm, wz: 3.6 cm)
        self.rewards.anti_stance_freeze.weight = -2.4
        self.rewards.stance_wheel_horizontal_slip.weight = -0.80
        self.rewards.airborne_diagonal_swing_clearance.weight = 11.0
        self.rewards.all_feet_grounded_straight.weight = 2.4
        self.rewards.rotation_gait_status.weight = 0.0
        self.rewards.rotation_gait_symmetry.weight = 9.0
        self.rewards.rotation_gait_symmetry.params["target_duty"] = 0.54
        self.rewards.rotation_gait_symmetry.params["std"] = 0.16
        self.rewards.rotation_gait_symmetry.params["lin_vel_threshold"] = 0.10
        self.rewards.rotation_gait_symmetry.params["ang_vel_threshold"] = 0.014
        self.rewards.rotation_gait_symmetry.params["ang_vel_max"] = 0.60
        self.rewards.rotation_gait_symmetry.params["y_vel_threshold"] = 0.014
        self.rewards.rotation_gait_symmetry.params["y_vel_max"] = 0.45
        self.rewards.rotation_gait_symmetry.params["side_ortho_threshold"] = 0.12
        self.rewards.prolonged_air_penalty.weight = -3.0
        self.rewards.prolonged_air_penalty.params["max_air_time"] = 0.38
        self.rewards.feet_slide_ang_z_cmd.weight = 0.0  # Covered globally by stance_wheel_horizontal_slip

        # Stratified low + mid-speed command portfolio (direct wz, no heading override)
        self.commands.base_velocity.terrain_aware_stratification = False
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.small_cmd_threshold = 0.014
        self.commands.base_velocity.ranges.lin_vel_x = (-0.65, 0.65)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.48, 0.48)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.65, 0.65)
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_zero_vel_envs = 0.09
        self.commands.base_velocity.rel_only_lin_x_envs = 0.08
        self.commands.base_velocity.rel_only_lin_y_envs = 0.10
        self.commands.base_velocity.rel_only_ang_z_envs = 0.09
        self.commands.base_velocity.rel_low_speed_lin_x_envs = 0.10
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.30
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.18
        self.commands.base_velocity.low_speed_lin_x_range = (0.020, 0.16)
        self.commands.base_velocity.low_speed_lin_y_range = (0.020, 0.18)
        self.commands.base_velocity.low_speed_ang_z_range = (0.020, 0.18)

        if self.__class__.__name__ == "DeeproboticsS10AirborneLowSpeedEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10AirborneCalibEnvCfg(DeeproboticsS10AirborneLowSpeedEnvCfg):
    """V3 Stage-1B Precision Calibration Fine-Tune from Airborne Trot Seed.

    Takes the alive 4-wheel airborne trot seed (stage1_v32_m300.onnx) and dials:
      - Exact velocity tracking across 0.00..0.50 (multi-scale funnel + non-saturating L1 penalty)
      - Calm silky 40-55 mm @ ~1.9 Hz 4-wheel airborne trot (eliminating 4.2 Hz / 120 mm bounce)
      - Tight |dyaw| < 1.5 deg yaw lock & <= 8% stance rubber scrub under full delay & rubber DR.
    """

    def __post_init__(self):
        super().__post_init__()

        # Anti-suicide safety without couch-potato freeze bonus
        self.rewards.is_alive.weight = 0.25
        self.rewards.is_terminated.weight = -120.0
        self.rewards.lin_vel_z_l2.weight = -0.85
        self.rewards.flat_orientation_l2.weight = -13.0
        self.rewards.base_height_l2.weight = -3.2
        self.rewards.base_height_l2.params["target_height"] = 0.408
        # Official S10 turn-side posture weights: upright on zero/vx, automatically relaxed on vy/wz!
        self.rewards.hipx_joint_pos_penalty.weight = -1.1
        self.rewards.hipy_joint_pos_penalty.weight = -0.45
        self.rewards.knee_joint_pos_penalty.weight = -0.28
        self.rewards.stand_still.weight = -2.5
        self.rewards.action_rate_l2.weight = -0.024
        self.rewards.action_smooth_l2.weight = -0.016
        self.rewards.joint_acc_l2.weight = -4.5e-7

        # Gentle upright thermal tightening (drops tau2 from 440-580 -> 220-300 Nm^2 without freezing!)
        self.rewards.joint_torques_l2.weight = -1.2e-4
        self.rewards.joint_torques_wheel_l2.weight = -3.5e-3
        self.rewards.joint_power.weight = -1.8e-5
        self.rewards.hot_joint_torque_excess.weight = 0.0
        self.rewards.steady_state_thermal_lse.weight = -0.50
        self.rewards.straight_lr_torque_balance.weight = -0.50

        # Zero-freebie scale-invariant velocity calibration + gentle overshoot-only L1 funnel
        self.rewards.track_lin_vel_xy_rel.weight = 14.0
        self.rewards.track_lin_vel_xy_rel.params["rel_std"] = 0.28
        self.rewards.track_lin_vel_xy_rel.params["min_std"] = 0.015
        self.rewards.track_ang_vel_z_rel.weight = 14.0
        self.rewards.track_ang_vel_z_rel.params["rel_std"] = 0.28
        self.rewards.track_ang_vel_z_rel.params["min_std"] = 0.015
        self.rewards.low_speed_directional_progress.weight = 0.0
        self.rewards.vel_error_l1.weight = -4.5
        self.rewards.zero_cmd_wheel_vel_l2.weight = -1.8
        # DC gait-cycle EMA cross-axis lock (kills vx=-0.10 leak & yaw drift without harming stepping!)
        self.rewards.gait_cycle_cross_axis_penalty.weight = -3.2
        self.rewards.gait_cycle_cross_axis_penalty.params["ema_tau"] = 0.55
        self.rewards.gait_cycle_cross_axis_penalty.params["lin_std"] = 0.018
        self.rewards.gait_cycle_cross_axis_penalty.params["ang_std"] = 0.011
        self.rewards.gait_cycle_cross_axis_penalty.params["max_cmd"] = 0.30
        self.rewards.low_speed_yaw_rate_lock.weight = 0.0

        # Strong 4-wheel airborne trot on BOTH vy and wz peaked cleanly at 48mm (vy) / 38mm (wz) @ ~2.2 Hz
        self.rewards.anti_stance_freeze.weight = -3.8
        self.rewards.stance_wheel_horizontal_slip.weight = -1.6
        self.rewards.airborne_diagonal_swing_clearance.weight = 14.0
        self.rewards.airborne_diagonal_swing_clearance.params["target_height_y"] = 0.048
        self.rewards.airborne_diagonal_swing_clearance.params["target_height_z"] = 0.038
        self.rewards.airborne_diagonal_swing_clearance.params["target_air_time"] = 0.25
        self.rewards.rotation_gait_symmetry.weight = 10.0
        self.rewards.rotation_gait_symmetry.params["target_duty"] = 0.54
        self.rewards.all_feet_grounded_straight.weight = 2.6

        if self.__class__.__name__ == "DeeproboticsS10AirborneCalibEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10V4OptimalEnvCfg(DeeproboticsS10AirborneCalibEnvCfg):
    """V4 Zero-Weakness Specialist: Sweet-Spot 35-42mm Airborne Trot + Low Heat + Dual-CoM + Clean Stop.

    Directly targets all 6 real-hardware gaps identified from V3 X-ray audits:
      1. Dual-CoM randomization covering BOTH symmetric physical chassis (COM_y=0.0) and S10.xml (+5.73 cm).
      2. Sweet-spot 36 mm (vy) / 28 mm (wz) 4-wheel airborne clearance slashing low-speed tau2 from 280-326 -> ~140-165.
      3. Razor-sharp pure-axis decoupling killing vx forward creep (+16 cm -> <=3 cm) and vy yaw (-6.5° -> <=2°).
      4. Frequent mid-episode command resampling into (0, 0, 0) with strong stop-and-plant rewards so releasing
         the joystick from stepping immediately settles all 4 wheels cleanly without endless marching.
      5. Tight L/R symmetry & LogSumExp thermal regularization for cool active cruise and single-joint RMS <= 5.0 Nm.
    """

    def __post_init__(self):
        super().__post_init__()

        # 1) Dual-CoM randomization: URDF base_link CoM is y=+0.0573 m; offset [-0.075, +0.025] spans [-1.8, +8.2] cm!
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.03, 0.03),
            "y": (-0.075, 0.025),
            "z": (-0.02, 0.02),
        }

        # 2) Sweet-spot compact 36 mm (vy) / 28 mm (wz) 4-wheel airborne trot -> cuts low-speed tau2 in HALF!
        self.rewards.airborne_diagonal_swing_clearance.weight = 13.5
        self.rewards.airborne_diagonal_swing_clearance.params["target_height_y"] = 0.036
        self.rewards.airborne_diagonal_swing_clearance.params["target_height_z"] = 0.028
        self.rewards.airborne_diagonal_swing_clearance.params["target_air_time"] = 0.22
        self.rewards.anti_stance_freeze.weight = -3.8
        self.rewards.stance_wheel_horizontal_slip.weight = -2.2
        self.rewards.rotation_gait_symmetry.weight = 10.5
        self.rewards.rotation_gait_symmetry.params["target_duty"] = 0.56

        # 3) Strong low-speed thermal & hotspot suppression (targets vy<=160, wz<=145, maxJ<=4.9 Nm)
        self.rewards.joint_torques_l2.weight = -2.3e-4
        self.rewards.joint_torques_wheel_l2.weight = -4.0e-3
        self.rewards.joint_power.weight = -2.8e-5
        self.rewards.steady_state_thermal_lse.weight = -1.05
        self.rewards.steady_state_thermal_lse.params["rough_scale"] = 0.35
        self.rewards.hot_joint_torque_excess.weight = -0.55
        self.rewards.hot_joint_torque_excess.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.hot_joint_torque_excess.params["envelope_nm"] = 4.85
        self.rewards.hot_joint_torque_excess.params["total_tau_sq_limit"] = 152.0
        self.rewards.straight_lr_torque_balance.weight = -0.80
        self.rewards.flat_orientation_l2.weight = -18.0
        self.rewards.base_height_l2.weight = -3.8
        self.rewards.base_height_l2.params["target_height"] = 0.410
        self.rewards.action_rate_l2.weight = -0.028
        self.rewards.action_smooth_l2.weight = -0.020

        # 4) Razor-sharp pure-axis velocity tracking & anti-yaw / anti-forward-creep lock
        self.rewards.track_lin_vel_xy_rel.weight = 16.5
        self.rewards.track_lin_vel_xy_rel.params["rel_std"] = 0.22
        self.rewards.track_lin_vel_xy_rel.params["min_std"] = 0.012
        self.rewards.track_ang_vel_z_rel.weight = 16.5
        self.rewards.track_ang_vel_z_rel.params["rel_std"] = 0.22
        self.rewards.track_ang_vel_z_rel.params["min_std"] = 0.012
        self.rewards.vel_error_l1.weight = -5.5
        self.rewards.gait_cycle_cross_axis_penalty.weight = -5.5
        self.rewards.gait_cycle_cross_axis_penalty.params["ema_tau"] = 0.48
        self.rewards.gait_cycle_cross_axis_penalty.params["lin_std"] = 0.013
        self.rewards.gait_cycle_cross_axis_penalty.params["ang_std"] = 0.008
        self.rewards.low_speed_yaw_rate_lock.weight = -1.4
        self.rewards.low_speed_yaw_rate_lock.params["yaw_scale"] = 0.040
        self.rewards.low_speed_yaw_rate_lock.params["vx_scale"] = 0.035

        # 5) Clean mid-episode stop-back-to-zero planting (eliminates release marching hysteresis!)
        self.rewards.all_feet_grounded_straight.weight = 4.8
        self.rewards.zero_cmd_wheel_vel_l2.weight = -3.2
        self.rewards.stand_still.weight = -3.6
        self.commands.base_velocity.resampling_time_range = (4.5, 6.0)
        self.commands.base_velocity.rel_zero_vel_envs = 0.16
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.28
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.18

        self.disable_zero_weight_rewards()

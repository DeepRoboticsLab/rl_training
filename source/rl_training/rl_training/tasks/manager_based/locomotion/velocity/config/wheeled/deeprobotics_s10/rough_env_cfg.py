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
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from .rewards import (
    LowSpeedUnloadingGaitSymmetry,
    joint_pos_penalty_turn_side,
    low_speed_cross_axis_penalty,
    low_speed_directional_progress,
    low_speed_loaded_lateral_slip_penalty,
    low_speed_unloading_gait_status,
    track_ang_vel_z_fine_exp,
    track_lin_vel_xy_fine_exp,
    zero_cmd_wheel_vel_l2,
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
        func=track_lin_vel_xy_fine_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": 0.08, "min_cmd": 0.02, "max_cmd": 0.35, "fade_width": 0.12},
    )

    track_ang_vel_z_fine_exp = RewTerm(
        func=track_ang_vel_z_fine_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": 0.08, "min_cmd": 0.02, "max_cmd": 0.35, "fade_width": 0.12},
    )

    low_speed_directional_progress = RewTerm(
        func=low_speed_directional_progress,
        weight=0.0,
        params={"command_name": "base_velocity", "min_cmd": 0.02, "max_cmd": 0.30, "fade_width": 0.10},
    )

    zero_cmd_wheel_vel_l2 = RewTerm(
        func=zero_cmd_wheel_vel_l2,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.02,
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
        },
    )

    low_speed_cross_axis_penalty = RewTerm(
        func=low_speed_cross_axis_penalty,
        weight=0.0,
        params={"command_name": "base_velocity", "min_cmd": 0.02, "max_cmd": 0.20, "lin_std": 0.020, "ang_std": 0.015},
    )

    low_speed_loaded_lateral_slip_penalty = RewTerm(
        func=low_speed_loaded_lateral_slip_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "min_cmd": 0.02,
            "max_cmd": 0.25,
            "normal_force_scale": 80.0,
        },
    )

    low_speed_unloading_gait_status = RewTerm(
        func=low_speed_unloading_gait_status,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "group_a_body_names": ["fl_wheel", "hr_wheel"],
            "group_b_body_names": ["fr_wheel", "hl_wheel"],
            "target_height": 0.018,
            "min_cmd": 0.02,
            "max_cmd": 0.25,
        },
    )

    low_speed_unloading_gait_symmetry = RewTerm(
        func=LowSpeedUnloadingGaitSymmetry,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "group_a_body_names": ["fl_wheel", "hr_wheel"],
            "group_b_body_names": ["fr_wheel", "hl_wheel"],
            "target_duty": 0.5,
            "std": 0.15,
            "min_cmd": 0.02,
            "max_cmd": 0.25,
        },
    )


@configclass
class DeeproboticsS10RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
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
                "friction_distribution_params": (0.0, 0.50),
                "operation": "abs",
                "distribution": "uniform",
            },
        )

        # ------------------------------Sub-terrains------------------------------
        # Explicitly expose every configurable parameter of each enabled sub-terrain.
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains

        # Flat plane terrain for clean low-speed stiction calibration
        sub_terrains["flat"] = MeshPlaneTerrainCfg(proportion=0.15, size=(8.0, 8.0))

        # MeshPyramidStairsTerrainCfg
        sub_terrains["pyramid_stairs"].proportion = 0.1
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
        sub_terrains["boxes"].proportion = 0.1
        sub_terrains["boxes"].size = (8.0, 8.0)
        sub_terrains["boxes"].flat_patch_sampling = None
        sub_terrains["boxes"].grid_width = 0.45
        sub_terrains["boxes"].grid_height_range = (0.025, 0.2)
        sub_terrains["boxes"].platform_width = 2.0
        sub_terrains["boxes"].holes = False

        # HfRandomUniformTerrainCfg
        sub_terrains["random_rough"].proportion = 0.25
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
        sub_terrains["hf_pyramid_slope"].proportion = 0.2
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
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.2
        sub_terrains["hf_pyramid_slope_inv"].size = (8.0, 8.0)
        sub_terrains["hf_pyramid_slope_inv"].flat_patch_sampling = None
        sub_terrains["hf_pyramid_slope_inv"].border_width = 0.25
        sub_terrains["hf_pyramid_slope_inv"].horizontal_scale = 0.1
        sub_terrains["hf_pyramid_slope_inv"].vertical_scale = 0.005
        sub_terrains["hf_pyramid_slope_inv"].slope_threshold = 0.75
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.4)
        sub_terrains["hf_pyramid_slope_inv"].platform_width = 2.0
        sub_terrains["hf_pyramid_slope_inv"].inverted = True

        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.4, 1.4]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.4, 1.4]
        self.events.randomize_rigid_body_material.params["restitution_range"] = [0.1, 0.15]

        # ------------------------------Rewards------------------------------
        # General
        self.rewards.is_terminated.weight = 0

        # Root penalties
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.02
        self.rewards.flat_orientation_l2.weight = -20.0
        self.rewards.base_height_l2.weight = -1.5 # -0.5
        self.rewards.base_height_l2.params["target_height"] = 0.40
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = 0
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = -2.0e-5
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
        # self.rewards.create_joint_deviation_l1_rewterm("joint_deviation_hip_l1", -0.2, [".*_hip_joint"])
        self.rewards.joint_pos_limits.weight = -0.0 # -5.0
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_limits.weight = 0
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_power.weight = -1.0e-5
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.func = mdp.stand_still_without_cmd
        self.rewards.stand_still.weight = -1.0
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.params["command_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.weight = -1.5
        self.rewards.hipx_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipx_joint_names
        self.rewards.hipx_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipx_joint_pos_penalty.params["command_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["smooth_transition_width"] = 0.025
        self.rewards.hipx_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.hipx_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.weight = -0.5
        self.rewards.hipy_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipy_joint_names
        self.rewards.hipy_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipy_joint_pos_penalty.params["command_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["smooth_transition_width"] = 0.025
        self.rewards.hipy_joint_pos_penalty.params["xy_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.params["xz_norm_max"] = 0.1
        self.rewards.hipy_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.hipy_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.hipy_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.1
        self.rewards.knee_joint_pos_penalty.weight = -0.3
        self.rewards.knee_joint_pos_penalty.params["asset_cfg"].joint_names = self.knee_joint_names
        self.rewards.knee_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.knee_joint_pos_penalty.params["command_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["smooth_transition_width"] = 0.025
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
        self.rewards.zero_cmd_wheel_vel_l2.weight = -0.3
        self.rewards.zero_cmd_wheel_vel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.low_speed_cross_axis_penalty.weight = -3.0
        self.rewards.low_speed_cross_axis_penalty.params["lin_std"] = 0.020
        self.rewards.low_speed_cross_axis_penalty.params["ang_std"] = 0.015
        self.rewards.low_speed_loaded_lateral_slip_penalty.weight = -4.0
        self.rewards.low_speed_loaded_lateral_slip_penalty.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.low_speed_loaded_lateral_slip_penalty.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.low_speed_loaded_lateral_slip_penalty.params["normal_force_scale"] = 80.0
        self.rewards.low_speed_unloading_gait_status.weight = 1.5
        self.rewards.low_speed_unloading_gait_status.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.low_speed_unloading_gait_status.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.low_speed_unloading_gait_status.params["target_height"] = 0.018
        self.rewards.low_speed_unloading_gait_symmetry.weight = 2.0
        self.rewards.low_speed_unloading_gait_symmetry.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.track_lin_vel_xy_fine_exp.weight = 6.0
        self.rewards.track_lin_vel_xy_fine_exp.params["std"] = 0.030
        self.rewards.track_lin_vel_xy_fine_exp.params["min_cmd"] = 0.02
        self.rewards.track_lin_vel_xy_fine_exp.params["max_cmd"] = 0.25
        self.rewards.track_lin_vel_xy_fine_exp.params["fade_width"] = 0.10
        self.rewards.track_ang_vel_z_fine_exp.weight = 5.5
        self.rewards.track_ang_vel_z_fine_exp.params["std"] = 0.030
        self.rewards.track_ang_vel_z_fine_exp.params["min_cmd"] = 0.02
        self.rewards.track_ang_vel_z_fine_exp.params["max_cmd"] = 0.25
        self.rewards.track_ang_vel_z_fine_exp.params["fade_width"] = 0.10
        self.rewards.low_speed_directional_progress.weight = 2.0
        self.rewards.low_speed_directional_progress.params["min_cmd"] = 0.02
        self.rewards.low_speed_directional_progress.params["max_cmd"] = 0.22
        self.rewards.low_speed_directional_progress.params["fade_width"] = 0.08

        # Others
        self.rewards.feet_air_time.weight = 0
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact.weight = 0
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact_without_cmd.weight = 0.0 # 0.1
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_air_time_ang_z_M20.weight = 0.0 # 5.0
        self.rewards.feet_air_time_ang_z_M20.params["threshold"] = 0.2
        self.rewards.feet_air_time_ang_z_M20.params["foot_height_threshold"] = 0.00
        self.rewards.feet_air_time_ang_z_M20.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_air_time_ang_z_M20.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_stumble.weight = -0.2
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.weight = 0
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.weight = -2.0
        self.rewards.feet_slide_ang_z_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide_ang_z_cmd.params["cmd_ang_threshold"] = 0.02
        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = 0
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("fl_wheel", "hr_wheel"), ("fr_wheel", "hl_wheel"))
        self.rewards.upward.weight = 0.0 # 0.08

        # Rotation gait rewards
        self.rewards.rotation_gait_status.weight = 2.0
        self.rewards.rotation_gait_status.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_status.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_status.params["group_a_body_names"] = ["fl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_status.params["group_b_body_names"] = ["fr_wheel", "hl_wheel"]
        self.rewards.rotation_gait_status.params["ang_vel_threshold"] = 0.02

        self.rewards.rotation_gait_symmetry.weight = 10.0
        self.rewards.rotation_gait_symmetry.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_symmetry.params["group_a_body_names"] = ["fl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_symmetry.params["group_b_body_names"] = ["fr_wheel", "hl_wheel"]
        self.rewards.rotation_gait_symmetry.params["ang_vel_threshold"] = 0.02

        self.rewards.bad_orientation_penalty.weight = -8e+1 #-1e+3
        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "DeeproboticsS10RoughEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        # self.terminations.illegal_contact.params["sensor_cfg"].body_names = [self.base_link_name]
        self.terminations.illegal_contact = None
        # self.terminations.bad_orientation_2 = None

        # ------------------------------Curriculums------------------------------
        # self.curriculum.command_levels.params["range_multiplier"] = (0.2, 1.0)
        self.curriculum.command_levels = None

        # ------------------------------Commands------------------------------
        self.commands.base_velocity.ranges.lin_vel_x = (-1.8, 1.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.8, 0.8)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # Fixed-proportion special-case samples (prevent forgetting)
        # These use the original full ranges and are NOT affected by curriculum.
        self.commands.base_velocity.small_cmd_threshold = 0.02
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_zero_vel_envs = 0.06
        self.commands.base_velocity.rel_only_lin_y_envs = 0.15
        self.commands.base_velocity.rel_only_lin_x_envs = 0.06
        self.commands.base_velocity.rel_only_ang_z_envs = 0.08
        self.commands.base_velocity.rel_low_speed_lin_x_envs = 0.07
        self.commands.base_velocity.rel_low_speed_lin_y_envs = 0.10
        self.commands.base_velocity.rel_low_speed_ang_z_envs = 0.10
        self.commands.base_velocity.low_speed_lin_x_range = (0.03, 0.15)
        self.commands.base_velocity.low_speed_lin_y_range = (0.03, 0.15)
        self.commands.base_velocity.low_speed_ang_z_range = (0.03, 0.15)

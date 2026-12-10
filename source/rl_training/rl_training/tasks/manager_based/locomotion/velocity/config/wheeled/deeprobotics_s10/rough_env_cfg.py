# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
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
    joint_pos_penalty_turn_side,
    joint_torque_balance_l4,
    joint_torque_hinge_l2,
    joint_torque_thermal_hinge,
    low_speed_direction_progress,
    low_speed_lateral_yaw_step_assist,
    low_speed_orth_drift_penalty,
    low_speed_straight_bonus,
    track_ang_vel_z_fine_exp,
    track_lin_vel_xy_fine_exp,
    zero_cmd_vel_penalty,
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

    # Low-speed fine tracking & directional progress rewards (zero-baseline-subtracted)
    track_lin_vel_xy_fine = RewTerm(
        func=track_lin_vel_xy_fine_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": 0.04, "min_cmd": 0.02, "envelope_std": 0.18},
    )

    track_ang_vel_z_fine = RewTerm(
        func=track_ang_vel_z_fine_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": 0.04, "min_cmd": 0.02, "envelope_std": 0.35},
    )

    low_speed_progress = RewTerm(
        func=low_speed_direction_progress,
        weight=0.0,
        params={"command_name": "base_velocity", "min_cmd": 0.02, "max_cmd": 0.22},
    )

    low_speed_orth_drift = RewTerm(
        func=low_speed_orth_drift_penalty,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.02,
            "max_cmd": 0.20,
            "scale_std": 0.12,
            "ema_alpha": 0.035,
        },
    )

    low_speed_straight = RewTerm(
        func=low_speed_straight_bonus,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "min_cmd": 0.02,
            "max_cmd": 0.20,
            "scale_std": 0.045,
            "ema_alpha": 0.035,
        },
    )

    zero_cmd_vel = RewTerm(
        func=zero_cmd_vel_penalty,
        weight=0.0,
        params={"command_name": "base_velocity", "command_threshold": 0.015, "scale_std": 0.03},
    )

    low_speed_step_assist = RewTerm(
        func=low_speed_lateral_yaw_step_assist,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces"),
            "min_cmd": 0.02,
            "max_cmd_y": 0.22,
            "max_cmd_z": 0.25,
            "max_air_time": 0.26,
        },
    )

    hipx_torque_l4 = RewTerm(
        func=joint_torque_thermal_hinge,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "command_name": "base_velocity",
            "torque_threshold": 9.0,
            "ema_alpha": 0.05,
            "exempt_pure_y_max": 0.0,
        },
    )

    joint_torque_l4 = RewTerm(
        func=joint_torque_thermal_hinge,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
            "command_name": "base_velocity",
            "torque_threshold": 9.5,
            "ema_alpha": 0.05,
            "exempt_pure_y_max": 0.0,
        },
    )


@configclass
class DeeproboticsS10EventCfg(EventCfg):
    """Event terms for S10 including realistic joint friction randomization for Sim2Real."""

    randomize_leg_joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*hipx_joint", ".*hipy_joint", ".*knee_joint"]),
            "friction_distribution_params": (0.0, 0.20),
            "operation": "add",
            "distribution": "uniform",
        },
    )

    randomize_wheel_joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_wheel_joint"]),
            "friction_distribution_params": (0.0, 0.08),
            "operation": "add",
            "distribution": "uniform",
        },
    )


@configclass
class DeeproboticsS10RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: DeeproboticsS10ActionsCfg = DeeproboticsS10ActionsCfg()
    rewards: DeeproboticsS10RewardsCfg = DeeproboticsS10RewardsCfg()
    events: DeeproboticsS10EventCfg = DeeproboticsS10EventCfg()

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
        # Realistic sensor noise so deterministic policy cannot rely on excessive obs noise to break standstill
        self.observations.policy.base_ang_vel.noise = Unoise(n_min=-0.08, n_max=0.08)
        self.observations.policy.projected_gravity.noise = Unoise(n_min=-0.02, n_max=0.02)
        self.observations.policy.joint_pos.noise = Unoise(n_min=-0.005, n_max=0.005)
        self.observations.policy.joint_vel.noise = Unoise(n_min=-0.35, n_max=0.35)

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

        # ------------------------------Sub-terrains------------------------------
        # Explicitly expose every configurable parameter of each enabled sub-terrain.
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains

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
        sub_terrains["random_rough"].noise_range = (0.01, 0.1)
        sub_terrains["random_rough"].noise_step = 0.01
        sub_terrains["random_rough"].downsampled_scale = None

        # HfPyramidSlopedTerrainCfg
        sub_terrains["hf_pyramid_slope"].proportion = 0.175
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
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.175
        sub_terrains["hf_pyramid_slope_inv"].size = (8.0, 8.0)
        sub_terrains["hf_pyramid_slope_inv"].flat_patch_sampling = None
        sub_terrains["hf_pyramid_slope_inv"].border_width = 0.25
        sub_terrains["hf_pyramid_slope_inv"].horizontal_scale = 0.1
        sub_terrains["hf_pyramid_slope_inv"].vertical_scale = 0.005
        sub_terrains["hf_pyramid_slope_inv"].slope_threshold = 0.75
        sub_terrains["hf_pyramid_slope_inv"].slope_range = (0.0, 0.4)
        sub_terrains["hf_pyramid_slope_inv"].platform_width = 2.0
        sub_terrains["hf_pyramid_slope_inv"].inverted = True

        # Add 20% flat ground tiles so deterministic low-speed stepping works cleanly on flat indoor floors too
        sub_terrains["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=0.20, size=(8.0, 8.0))

        self.events.randomize_rigid_body_material.params["static_friction_range"] = [0.4, 1.3]
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = [0.4, 1.3]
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

        # Joint penalties (official-level L2 + 0.4s thermal RMS hinge ceiling >9 Nm hipx, >10.5 Nm hipy/knee)
        self.rewards.joint_torques_l2.weight = -3.0e-5
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.hipx_torque_l4.weight = -0.08
        self.rewards.hipx_torque_l4.params["asset_cfg"].joint_names = self.hipx_joint_names
        self.rewards.joint_torque_l4.weight = -0.08
        self.rewards.joint_torque_l4.params["asset_cfg"].joint_names = self.hipy_joint_names + self.knee_joint_names
        self.rewards.joint_torques_wheel_l2.weight = -1.0e-5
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
        self.rewards.joint_power.weight = -5.0e-6
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        # Use full 3D command norm check (vx, vy, wz) so pure yaw commands are NOT penalized as standstill!
        self.rewards.stand_still.func = mdp.stand_still_without_cmd
        self.rewards.stand_still.weight = -2.0
        self.rewards.stand_still.params["command_threshold"] = 0.015
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        # Relax hipx/hipy/knee posture penalties to 20% during lateral/yaw commands down to 0.02
        self.rewards.hipx_joint_pos_penalty.weight = -1.5
        self.rewards.hipx_joint_pos_penalty.params["command_threshold"] = 0.015
        self.rewards.hipx_joint_pos_penalty.params["velocity_threshold"] = 0.03
        self.rewards.hipx_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipx_joint_names
        self.rewards.hipx_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipx_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["xy_norm_max"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["xz_norm_max"] = 0.02
        self.rewards.hipx_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.hipx_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.hipx_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.2
        self.rewards.hipy_joint_pos_penalty.weight = -0.5
        self.rewards.hipy_joint_pos_penalty.params["command_threshold"] = 0.015
        self.rewards.hipy_joint_pos_penalty.params["velocity_threshold"] = 0.03
        self.rewards.hipy_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipy_joint_names
        self.rewards.hipy_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.hipy_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["xy_norm_max"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["xz_norm_max"] = 0.02
        self.rewards.hipy_joint_pos_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        self.rewards.hipy_joint_pos_penalty.params["terrain_height_threshold"] = 0.06
        self.rewards.hipy_joint_pos_penalty.params["high_terrain_penalty_scale"] = 0.1
        self.rewards.knee_joint_pos_penalty.weight = -0.3
        self.rewards.knee_joint_pos_penalty.params["command_threshold"] = 0.015
        self.rewards.knee_joint_pos_penalty.params["velocity_threshold"] = 0.03
        self.rewards.knee_joint_pos_penalty.params["asset_cfg"].joint_names = self.knee_joint_names
        self.rewards.knee_joint_pos_penalty.func = joint_pos_penalty_turn_side
        self.rewards.knee_joint_pos_penalty.params["ang_cmd_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["y_cmd_threshold"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["xy_norm_max"] = 0.02
        self.rewards.knee_joint_pos_penalty.params["xz_norm_max"] = 0.02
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

        # Action penalties (keep official S10 smoothness budget so stepping is not choked)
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

        # Zero-baseline-subtracted fine low-speed tracking, bounded progress, positive straightness bonus & zero-cmd stillness
        self.rewards.track_lin_vel_xy_fine.weight = 22.0
        self.rewards.track_ang_vel_z_fine.weight = 18.0
        self.rewards.low_speed_progress.weight = 12.0
        self.rewards.low_speed_straight.weight = 10.0
        self.rewards.low_speed_orth_drift.weight = -0.5
        self.rewards.zero_cmd_vel.weight = -5.0
        self.rewards.low_speed_step_assist.weight = 5.5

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
        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = 0
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("fl_wheel", "hr_wheel"), ("fr_wheel", "hl_wheel"))
        self.rewards.upward.weight = 0.0 # 0.08

        # Rotation gait rewards (enable down to 0.02 rad/s so 0.05 yaw gets clean stepping gait)
        self.rewards.rotation_gait_status.weight = 2.0
        self.rewards.rotation_gait_status.params["ang_vel_threshold"] = 0.02
        self.rewards.rotation_gait_status.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_status.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_status.params["group_a_body_names"] = ["fl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_status.params["group_b_body_names"] = ["fr_wheel", "hl_wheel"]

        self.rewards.rotation_gait_symmetry.weight = 10.0
        self.rewards.rotation_gait_symmetry.params["ang_vel_threshold"] = 0.02
        self.rewards.rotation_gait_symmetry.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.rotation_gait_symmetry.params["group_a_body_names"] = ["fl_wheel", "hr_wheel"]
        self.rewards.rotation_gait_symmetry.params["group_b_body_names"] = ["fr_wheel", "hl_wheel"]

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
        self.commands.base_velocity.small_cmd_zero_threshold = 0.02

        # Fixed-proportion special-case samples (preserve full-speed rough terrain + 40% dedicated low-speed)
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_zero_vel_envs = 0.08
        self.commands.base_velocity.rel_only_lin_y_envs = 0.14
        self.commands.base_velocity.rel_only_lin_x_envs = 0.05
        self.commands.base_velocity.rel_only_ang_z_envs = 0.12
        self.commands.base_velocity.rel_single_axis_low_speed_envs = 0.40

# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""DR02 depth-parkour training and evaluation configurations."""

from __future__ import annotations

import copy

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from rl_training.assets.deeprobotics import DR02_CFG, DR02_DOF_ORDER
from rl_training.tasks.manager_based.locomotion.depth.sensors import Grid3dPointsGeneratorCfg
from rl_training.tasks.manager_based.locomotion.depth.depth_env_cfg import DepthEnvCfg
from rl_training.tasks.manager_based.locomotion.depth.terrains import ROUGH_TERRAINS_CFG

_JERR_COEFFS = {
    "left_hip_y_joint": 0.0, "left_hip_x_joint": 2.0, "left_hip_z_joint": 0.0,
    "left_knee_joint": 0.0, "left_ankle_y_joint": 0.0, "left_ankle_x_joint": 0.0,
    "right_hip_y_joint": 0.0, "right_hip_x_joint": 2.0, "right_hip_z_joint": 0.0,
    "right_knee_joint": 0.0, "right_ankle_y_joint": 0.0, "right_ankle_x_joint": 0.0,
    "waist_z_joint": 7.5,
    "left_shoulder_y_joint": 0.5, "left_shoulder_x_joint": 2.0,
    "left_shoulder_z_joint": 2.0, "left_elbow_joint": 0.5,
    "right_shoulder_y_joint": 0.5, "right_shoulder_x_joint": 2.0,
    "right_shoulder_z_joint": 2.0, "right_elbow_joint": 0.5,
}

# DR02 foot collision box: center (0.045, 0, -0.045), size (0.30, 0.11, 0.06).
DR02_LEG_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.105, x_max=0.195, x_num=16,
    y_min=-0.055, y_max=0.055, y_num=6,
    z_min=-0.075, z_max=-0.015, z_num=4,
)
# Covers both knee cylinders while keeping a moderate point count.
DR02_KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.06, x_max=0.06, x_num=6,
    y_min=-0.04, y_max=0.04, y_num=4,
    z_min=-0.41, z_max=0.0, z_num=24,
)

ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(ROUGH_TERRAINS_CFG)
for sub_terrain_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.values():
    sub_terrain_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class DR02DepthRoughEnvCfg(DepthEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = DR02_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG

        # Action, position and velocity observations must share exactly this 21-joint order.
        self.actions.joint_pos.joint_names = list(DR02_DOF_ORDER)
        self.actions.joint_pos.preserve_order = True
        for group_name in ("policy", "critic"):
            group = getattr(self.observations, group_name)
            group.joint_pos.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(DR02_DOF_ORDER), preserve_order=True
            )
            group.joint_vel.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(DR02_DOF_ORDER), preserve_order=True
            )

        feet_cfg = SceneEntityCfg(
            "robot", body_names=["left_ankle_x_link", "right_ankle_x_link"], preserve_order=True
        )
        feet_sensor_cfg = SceneEntityCfg(
            "contact_forces", body_names=["left_ankle_x_link", "right_ankle_x_link"], preserve_order=True
        )
        knee_cfg = SceneEntityCfg(
            "robot", body_names=["left_knee_link", "right_knee_link"], preserve_order=True
        )
        pelvis_cfg = SceneEntityCfg("robot", body_names="base_link")
        rewards = self.rewards.rewards
        rewards.feet_slide.params["asset_cfg"] = feet_cfg.copy()
        rewards.feet_slide.params["sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.feet_air_time.params["contact_sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.feet_contact.params["contact_sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.feet_close_y_gauss.params["asset_cfg"] = feet_cfg.copy()
        rewards.knee_close_y_gauss.params["asset_cfg"] = knee_cfg
        rewards.feet_at_plane.params["asset_cfg"] = feet_cfg.copy()
        rewards.feet_at_plane.params["contact_sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.feet_at_plane.params["height_offset"] = 0.075
        rewards.foot_support_quality.params["asset_cfg"] = feet_cfg.copy()
        rewards.foot_support_quality.params["contact_sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.foot_support_quality.params["height_offset"] = 0.075
        rewards.feet_impact_vel.params["contact_sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.feet_soft_landing.params["contact_sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.feet_stumble.params["sensor_cfg"] = feet_sensor_cfg.copy()
        rewards.pelvis_orientation_l2.params["asset_cfg"] = pelvis_cfg.copy()
        rewards.pelvis_ang_vel_xy_l2.params["asset_cfg"] = pelvis_cfg.copy()
        rewards.dof_err.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=list(DR02_DOF_ORDER), preserve_order=True
        )
        rewards.dof_err.params["jerr_coeffs"] = _JERR_COEFFS

        self.scene.leg_volume_points.points_generator = DR02_LEG_VOLUME_POINTS_GRID
        self.scene.knee_volume_points.points_generator = DR02_KNEE_VOLUME_POINTS_GRID
        foot_scan_center = (
            0.5 * (DR02_LEG_VOLUME_POINTS_GRID.x_min + DR02_LEG_VOLUME_POINTS_GRID.x_max),
            0.5 * (DR02_LEG_VOLUME_POINTS_GRID.y_min + DR02_LEG_VOLUME_POINTS_GRID.y_max),
        )
        foot_scan_size = (DR02_LEG_VOLUME_POINTS_GRID.x_max - DR02_LEG_VOLUME_POINTS_GRID.x_min, 0.04)
        for scanner_cfg in (self.scene.left_height_scanner, self.scene.right_height_scanner):
            scanner_cfg.offset.pos = (*foot_scan_center, 20.0)
            scanner_cfg.pattern_cfg.size = foot_scan_size
            scanner_cfg.pattern_cfg.resolution = 0.01


@configclass
class DR02DepthRoughEnvCfg_PLAY(DR02DepthRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.episode_length_s = 10.0
        self.terminations.root_height = None
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.debug_vis = True
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 1
        self.scene.leg_volume_points.debug_vis = True
        self.scene.knee_volume_points.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)
        }
        self.observations.policy.enable_corruption = False

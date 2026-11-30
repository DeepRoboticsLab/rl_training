# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

from .pose_velocity_command import PoseVelocityCommand


@configclass
class PoseVelocityCommandCfg(CommandTermCfg):
    class_type: type = PoseVelocityCommand
    asset_name: str = MISSING
    velocity_control_stiffness: float = 1.0
    heading_control_stiffness: float = 1.0
    only_positive_lin_vel_x: bool = False

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel_z: tuple[float, float] = MISSING

    ranges: Ranges = MISSING
    random_velocity_terrain: list[str] | None = None
    signed_target_velocity_axes: dict[str, str] | None = None
    velocity_ranges: dict | None = None
    lin_vel_threshold: float = 0.15
    ang_vel_threshold: float = 0.15
    lin_vel_metrics_std: float = 0.5
    ang_vel_metrics_std: float = 0.5
    rel_standing_envs: float = 0.0
    target_dis_threshold: float = 0.2
    patch_vis: bool = False
    flat_patch_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/TerrainFlatPatches",
        markers={
            "Goal": sim_utils.CylinderCfg(radius=0.15, height=0.1, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))),
            "Patches": sim_utils.CylinderCfg(radius=0.15, height=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0))),
        },
    )
    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/velocity_goal")
    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/velocity_current")

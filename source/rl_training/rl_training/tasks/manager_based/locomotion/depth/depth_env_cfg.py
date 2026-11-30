# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Robot-agnostic scene and MDP configuration for pure-PPO depth parkour."""

from __future__ import annotations

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import rl_training.tasks.manager_based.locomotion.depth.mdp as mdp
from rl_training.tasks.manager_based.locomotion.depth.sensors import (
    Grid3dPointsGeneratorCfg,
    NoisyGroupedRayCasterCameraCfg,
    VolumePointsCfg,
    get_link_prim_targets,
)
from rl_training.tasks.manager_based.locomotion.depth.terrains import GreedyconcatEdgeCylinderCfg, ROUGH_TERRAINS_CFG, TerrainImporterCfg
from rl_training.tasks.manager_based.locomotion.depth.utils.noise import (
    CropAndResizeCfg,
    DepthNormalizationCfg,
    RangeBasedGaussianNoiseCfg,
)

from .managers import MultiRewardCfg


LEG_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.05, x_max=0.13, x_num=19,
    y_min=-0.03, y_max=0.03, y_num=7,
    z_min=-0.04, z_max=-0.02, z_num=3,
)
KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.03, x_max=0.04, x_num=8,
    y_min=-0.03, y_max=0.03, y_num=7,
    z_min=-0.3, z_max=0.0, z_num=31,
)
FOOT_HEIGHT_SCAN_RESOLUTION = 0.01
FOOT_HEIGHT_SCAN_RAY_START_HEIGHT = 20.0
FOOT_HEIGHT_SCAN_CENTER = (
    0.5 * (LEG_VOLUME_POINTS_GRID.x_min + LEG_VOLUME_POINTS_GRID.x_max),
    0.5 * (LEG_VOLUME_POINTS_GRID.y_min + LEG_VOLUME_POINTS_GRID.y_max),
)
FOOT_HEIGHT_SCAN_SIZE = (LEG_VOLUME_POINTS_GRID.x_max - LEG_VOLUME_POINTS_GRID.x_min, 0.04)


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
        virtual_obstacles={"edges": GreedyconcatEdgeCylinderCfg(cylinder_radius=0.02, min_points=2)},
    )
    robot: ArticulationCfg = MISSING
    left_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_x_link",
        offset=RayCasterCfg.OffsetCfg(pos=(*FOOT_HEIGHT_SCAN_CENTER, FOOT_HEIGHT_SCAN_RAY_START_HEIGHT)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=FOOT_HEIGHT_SCAN_RESOLUTION, size=FOOT_HEIGHT_SCAN_SIZE),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    right_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_x_link",
        offset=RayCasterCfg.OffsetCfg(pos=(*FOOT_HEIGHT_SCAN_CENTER, FOOT_HEIGHT_SCAN_RAY_START_HEIGHT)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=FOOT_HEIGHT_SCAN_RESOLUTION, size=FOOT_HEIGHT_SCAN_SIZE),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )
    leg_volume_points = VolumePointsCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*ankle_x_link",
        points_generator=LEG_VOLUME_POINTS_GRID,
        debug_vis=False,
    )
    knee_volume_points = VolumePointsCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*knee_link",
        points_generator=KNEE_VOLUME_POINTS_GRID,
        debug_vis=False,
    )
    depth_camera = NoisyGroupedRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/d435_front_link",
        update_period=0.0333333,
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            focal_length=24.0,
            horizontal_aperture=2.0 * 24.0 * math.tan(math.radians(75.0 / 2.0)),
            vertical_aperture=2.0 * 24.0 * math.tan(math.radians(62.0 / 2.0)),
            width=64,
            height=48,
        ),
        offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.5, -0.5, 0.5, -0.5),
            convention="ros",
        ),
        ray_alignment="base",
        debug_vis=False,
        mesh_prim_paths=[
            "/World/ground",
            # Preserve moving-link occlusion without adding the camera-mounting body shell.
            *get_link_prim_targets(
                [
                    "base_link",
                    ".*hip_y_link",
                    ".*hip_x_link",
                    ".*hip_z_link",
                    ".*knee_link",
                    ".*shoulder_y_link",
                    ".*shoulder_x_link",
                    ".*shoulder_z_link",
                    ".*elbow_link",
                    ".*wrist.*",
                    ".*waist.*",
                    ".*ankle_y_link",
                    ".*ankle_x_link",
                ],
                suffix="/visuals",
                track_mesh_transforms=True,
            ),
        ],
        max_distance=3.0,
        noise_pipeline={
            "crop": CropAndResizeCfg(crop_region=(32, 0, 16, 16), resize_shape=None),
            "gaussian_noise": RangeBasedGaussianNoiseCfg(min_value=0.0, max_value=3.0, noise_std=0.005),
            "depth_normalization": DepthNormalizationCfg(
                depth_range=(0.0, 3.0), normalize=True, output_range=(0.0, 1.0)
            ),
        },
        data_histories={"distance_to_image_plane_noised": 38},
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 5.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[2.0, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2),
            history_length=8, flatten_history_dim=True, scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05),
            history_length=8, flatten_history_dim=True,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"},
            history_length=8, flatten_history_dim=True, noise=None,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.03, n_max=0.03),
            history_length=8, flatten_history_dim=True,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5), scale=0.05,
            history_length=8, flatten_history_dim=True,
        )
        actions = ObsTerm(func=mdp.last_action, history_length=8, flatten_history_dim=True, clip=(-10.0, 10.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class DepthCfg(ObsGroup):
        depth_image = ObsTerm(
            func=mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "history_skip_frames": 2,
                "num_output_frames": 8,
                "delayed_frame_ranges": (1, 2),
                "quantize_uint8": False,
                "debug_vis": False,
            },
            noise=None,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    depth: DepthCfg = DepthCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, history_length=8, flatten_history_dim=True)
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, history_length=8, flatten_history_dim=True, scale=0.25
        )
        projected_gravity = ObsTerm(func=mdp.projected_gravity, history_length=8, flatten_history_dim=True)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"},
            history_length=8, flatten_history_dim=True, noise=None,
        )
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, history_length=8, flatten_history_dim=True)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, history_length=8, flatten_history_dim=True)
        actions = ObsTerm(func=mdp.last_action, history_length=8, flatten_history_dim=True, clip=(-10.0, 10.0))
        height_scan = ObsTerm(
            func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-5.0, 5.0), history_length=8, flatten_history_dim=True,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class CommandsCfg:
    base_velocity = mdp.PoseVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 12.0),
        debug_vis=False,
        velocity_control_stiffness=2.0,
        heading_control_stiffness=2.0,
        rel_standing_envs=0.05,
        ranges=mdp.PoseVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
        ),
        random_velocity_terrain=["perlin_rough_z"],
        signed_target_velocity_axes={"perlin_rough_x": "x", "perlin_rough_y": "y"},
        velocity_ranges={
            "perlin_rough_x": {"lin_vel_x": (-0.5, 1.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
            "perlin_rough_y": {"lin_vel_x": (0.0, 0.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
            "perlin_rough_z": {"lin_vel_x": (0.0, 0.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
            "square_gaps": {"lin_vel_x": (0.4, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
            "pyramid_stairs": {"lin_vel_x": (0.4, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
            "pyramid_stairs_inv": {"lin_vel_x": (0.4, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
            "platforms": {"lin_vel_x": (0.4, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
            "hf_pyramid_slope_inv": {"lin_vel_x": (0.4, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
        },
        only_positive_lin_vel_x=True,
        lin_vel_threshold=0.0,
        ang_vel_threshold=0.0,
        target_dis_threshold=0.4,
    )


@configclass
class ParkourRewardsCfg(MultiRewardCfg):
    # --- Task tracking ---
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=3.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=3.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    heading_error = RewTerm(func=mdp.heading_error, weight=-1.0, params={"command_name": "base_velocity"})
    dont_wait = RewTerm(func=mdp.dont_wait, weight=-1.0, params={"command_name": "base_velocity"})
    stand_still = RewTerm(func=mdp.stand_still, weight=-1.0)

    # --- Survival and base stability ---
    is_alive = RewTerm(func=mdp.is_alive, weight=1.5)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    pelvis_orientation_l2 = RewTerm(
        func=mdp.link_orientation, weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    pelvis_ang_vel_xy_l2 = RewTerm(
        func=mdp.link_ang_vel_xy_l2, weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )

    # --- Gait and foot contact ---
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=-1.0,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
        },
    )
    feet_contact = RewTerm(
        func=mdp.feet_contact,
        weight=1.5,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
            "command_name": "base_velocity",
        },
    )
    feet_close_y_gauss = RewTerm(
        func=mdp.link_close_y_gauss, weight=-1.0,
        params={
            "threshold": 0.28, "std": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_x_link"),
        },
    )
    knee_close_y_gauss = RewTerm(
        func=mdp.link_close_y_gauss, weight=-1.0,
        params={
            "threshold": 0.28, "std": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*knee_link"),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide, weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_x_link"),
            "threshold": 1.0,
        },
    )
    feet_at_plane = RewTerm(
        func=mdp.feet_at_plane, weight=-0.1,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_x_link"),
            "height_offset": 0.03,
        },
    )
    foot_support_quality = RewTerm(
        func=mdp.foot_support_quality, weight=-1.0,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_x_link"),
            "height_offset": 0.03,
            "support_threshold": 0.03,
            "gap_terrain_names": ("square_gaps",),
            "slope_terrain_names": ("hf_pyramid_slope_inv",),
            "gap_coefficient": 2.5,
        },
    )
    feet_impact_vel = RewTerm(
        func=mdp.feet_impact_vel,
        weight=-4.0,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
        },
    )
    feet_soft_landing = RewTerm(
        func=mdp.feet_soft_landing,
        weight=-4.0,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link"),
            "height_threshold": 0.1,
        },
    )

    # --- Virtual obstacle / collision ---
    volume_points_penetration_feet = RewTerm(
        func=mdp.volume_points_penetration_feet, weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("leg_volume_points"),
            "enable_terrain_foot_weights": True,
            "stairs_weight_min": 0.2,
            "stairs_weight_max": 1.0,
        },
    )
    volume_points_penetration_knee = RewTerm(
        func=mdp.volume_points_penetration, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("knee_volume_points")},
    )

    # --- Joint posture ---
    hipz_deviation = RewTerm(func=mdp.hipz_deviation, weight=-4.0)
    dof_err = RewTerm(
        func=mdp.dof_err,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # --- Effort, smoothness, and energy  ---
    dof_vel_l2 = RewTerm(
        func=mdp.dof_vel_l2, weight=-0.065, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    dof_torque_l2 = RewTerm(
        func=mdp.dof_torque_l2, weight=-0.18, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    power = RewTerm(
        func=mdp.power, weight=-0.025, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    smoothness_l2 = RewTerm(func=mdp.smoothness_l2, weight=-0.005)

    # --- Safety ---
    dof_pos_limits = RewTerm(
        func=mdp.dof_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    dof_vel_limits = RewTerm(
        func=mdp.dof_vel_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "soft_ratio": 0.8},
    )
    dof_torque_limits = RewTerm(
        func=mdp.dof_torque_limits,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "soft_ratio": 0.95},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts, weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle_x_link).*"),
            "threshold": 1.0,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_x_link")},
    )


@configclass
class RewardsCfg(MultiRewardCfg):
    rewards: ParkourRewardsCfg = ParkourRewardsCfg()


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    terrain_out_bound = DoneTerm(func=mdp.terrain_out_of_bounds, time_out=True, params={"distance_buffer": 2.0})
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 50.0},
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation_pitch_roll,
        params={"pitch_limit": 1.1, "roll_limit": 1.0},
    )
    root_height = DoneTerm(func=mdp.root_height_below_env_origin_minimum, params={"minimum_height": 0.2})


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6), "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.05, 0.5), "num_buckets": 64, "make_consistent": True,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-1.5, 5.0),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    add_torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (-2.0, 7.5),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    random_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*(base_link|body)).*$"),
            "mass_distribution_params": (0.9, 1.15),
            "operation": "scale",
        },
    )
    random_base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    random_torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "com_range": {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)},
        },
    )
    random_link_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*(base_link|body)).*$"),
            "com_range": {"x": (-0.015, 0.015), "y": (-0.015, 0.015), "z": (-0.015, 0.015)},
        },
    )
    scale_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_joint"]),
            "stiffness_distribution_params": (0.8, 1.2), "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    scale_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_joint"]),
            "friction_distribution_params": (1.0, 1.0), "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
            "velocity_range": {
                "x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.2, 0.2),
                "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.2, 0.2),
            },
        },
    )
    register_virtual_obstacles = EventTerm(
        func=mdp.register_virtual_obstacle_to_sensor, mode="startup",
        params={"sensor_cfgs": SceneEntityCfg("leg_volume_points")},
    )
    register_virtual_obstacles_knee = EventTerm(
        func=mdp.register_virtual_obstacle_to_sensor, mode="startup",
        params={"sensor_cfgs": SceneEntityCfg("knee_volume_points")},
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0)},
    )
    randomize_camera_offset = EventTerm(
        func=mdp.randomize_camera_offsets, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("depth_camera"),
            "offset_pose_ranges": {
                "x": (-0.02, 0.02), "y": (-0.01, 0.01), "z": (-0.02, 0.02),
                "roll": (-math.radians(1), math.radians(1)),
                "pitch": (-math.radians(2), math.radians(2)),
                "yaw": (-math.radians(1), math.radians(1)),
            },
            "distribution": "uniform",
        },
    )
    randomize_camera_fov = EventTerm(
        func=mdp.randomize_camera_fov, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("depth_camera"),
            "horizontal_fov_range": (-math.radians(1), math.radians(1)),
            "vertical_fov_range": (-math.radians(1), math.radians(1)),
            "distribution": "uniform",
        },
    )


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(
        func=mdp.tracking_exp_vel, params={"lin_vel_threshold": (0.6, 0.8), "ang_vel_threshold": (0.0, 0.0)}
    )
    volume_points_penetration_weight_feet = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "volume_points_penetration_feet", "init_weight": -1.0, "final_weight": -40.0,
            "lin_vel_threshold": (0.6, 0.8), "ang_vel_threshold": (0.0, 0.0), "step_size": 0.10,
        },
    )
    volume_points_penetration_weight_knee = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "volume_points_penetration_knee", "init_weight": -1.0, "final_weight": -40.0,
            "lin_vel_threshold": (0.6, 0.8), "ang_vel_threshold": (0.0, 0.0), "step_size": 0.10,
        },
    )
    feet_stumble_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "feet_stumble", "init_weight": -1.0, "final_weight": -20.0,
            "lin_vel_threshold": (0.6, 0.8), "ang_vel_threshold": (0.0, 0.0), "step_size": 0.10,
        },
    )
    undesired_contacts_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "undesired_contacts", "init_weight": -1.0, "final_weight": -10.0,
            "lin_vel_threshold": (0.6, 0.8), "ang_vel_threshold": (0.0, 0.0), "step_size": 0.10,
        },
    )


@configclass
class DepthEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.sim.physx.gpu_collision_stack_size = 2**29
        self.scene.contact_forces.update_period = self.sim.dt

# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING, dataclass
from typing import Callable

import torch
import warp as wp
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sensors import SensorBaseCfg
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.utils import configclass
from pxr import UsdPhysics


def grid3d_points_generator(cfg) -> torch.Tensor:
    axes = [torch.linspace(getattr(cfg, f"{axis}_min"), getattr(cfg, f"{axis}_max"), getattr(cfg, f"{axis}_num")) for axis in "xyz"]
    return torch.stack(torch.meshgrid(*axes), dim=-1).reshape(-1, 3)


@configclass
class PointsGeneratorCfg:
    func: Callable = MISSING


@configclass
class Grid3dPointsGeneratorCfg(PointsGeneratorCfg):
    func: Callable = grid3d_points_generator
    x_min: float = -1.0
    x_max: float = 1.0
    x_num: int = 10
    y_min: float = -1.0
    y_max: float = 1.0
    y_num: int = 10
    z_min: float = -1.0
    z_max: float = 1.0
    z_num: int = 10


@dataclass
class VolumePointsData:
    pos_w: torch.Tensor
    quat_w: torch.Tensor
    vel_w: torch.Tensor
    ang_vel_w: torch.Tensor
    point_num_each_body: int
    points_pos_w: torch.Tensor
    points_vel_w: torch.Tensor
    penetration_offset: torch.Tensor

    @staticmethod
    def make_zero(num_envs, num_bodies, point_num_each_body, device):
        def zeros(*shape):
            return torch.zeros(*shape, device=device)
        return VolumePointsData(
            zeros(num_envs, num_bodies, 3), zeros(num_envs, num_bodies, 4),
            zeros(num_envs, num_bodies, 3), zeros(num_envs, num_bodies, 3), point_num_each_body,
            zeros(num_envs, num_bodies, point_num_each_body, 3),
            zeros(num_envs, num_bodies, point_num_each_body, 3),
            zeros(num_envs, num_bodies, point_num_each_body, 3),
        )


VOLUME_POINTS_VISUALIZER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/volumePoints",
    markers={
        "sphere": sim_utils.SphereCfg(radius=0.01, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))),
        "sphere_penetrated": sim_utils.SphereCfg(radius=0.01, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))),
    },
)


class VolumePoints(SensorBase):
    def __init__(self, cfg: VolumePointsCfg):
        super().__init__(cfg)
        self._physics_backend = "physx"
        self._body_physx_view = None
        if self._physics_backend == "newton":
            from isaaclab_newton.physics import NewtonManager
            self._newton_site_label = NewtonManager.cl_register_site(cfg.prim_path, wp.transform())

    @property
    def data(self):
        self._update_outdated_buffers()
        return self._data

    @property
    def num_bodies(self):
        return self._num_bodies

    @property
    def body_names(self):
        return self._body_names

    @property
    def body_physx_view(self):
        return self._body_physx_view

    def register_virtual_obstacles(self, virtual_obstacles):
        self._virtual_obstacles.update(virtual_obstacles)

    def find_bodies(self, name_keys, preserve_order=False):
        return string_utils.resolve_matching_names(name_keys, self.body_names, preserve_order)

    def _initialize_impl(self):
        super()._initialize_impl()
        if self._physics_backend == "newton":
            self._initialize_newton_bodies()
        elif self._physics_backend == "physx":
            self._initialize_physx_bodies()
        else:
            raise ValueError(f"Unsupported volume-points backend: {self._physics_backend}")
        self._volume_points_pattern = self.cfg.points_generator.func(self.cfg.points_generator).to(self.device)
        self._data = VolumePointsData.make_zero(
            self._num_envs, self._num_bodies, self._volume_points_pattern.shape[0], self.device
        )
        self._virtual_obstacles = {}

    def _initialize_physx_bodies(self):
        from isaacsim.core.simulation_manager import SimulationManager

        self._physics_sim_view = SimulationManager.get_physics_sim_view()
        leaf_pattern = self.cfg.prim_path.rsplit("/", 1)[-1]
        template_prim_path = self._parent_prims[0].GetPath().pathString
        self._body_names = [
            prim.GetName()
            for prim in sim_utils.find_matching_prims(template_prim_path + "/" + leaf_pattern)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        parent_expr = self.cfg.prim_path.rsplit("/", 1)[0]
        body_path_globs = [f"{parent_expr}/{name}".replace(".*", "*") for name in self._body_names]
        self._body_physx_view = self._physics_sim_view.create_rigid_body_view(body_path_globs)
        self._num_bodies = self.body_physx_view.count // self._num_envs
        if self._num_bodies != len(self._body_names) or self._num_bodies == 0:
            raise RuntimeError(f"Failed to initialize volume points for {self.cfg.prim_path}")

    def _initialize_newton_bodies(self):
        from isaaclab_newton.physics import NewtonManager
        model = NewtonManager.get_model()
        global_index, per_world = NewtonManager._cl_site_index_map[self._newton_site_label]
        site_indices = [[global_index] for _ in range(self._num_envs)] if per_world is None else per_world
        self._num_bodies = len(site_indices[0])
        if not self._num_bodies or len(site_indices) != self._num_envs:
            raise RuntimeError(f"Invalid volume-points bodies for {self.cfg.prim_path}")
        site_ids = torch.tensor(site_indices, dtype=torch.long, device=self.device)
        self._newton_body_indices = wp.to_torch(model.shape_body)[site_ids].long()
        if (self._newton_body_indices < 0).any():
            raise RuntimeError("VolumePoints requires dynamic rigid bodies.")
        self._body_names = [model.body_label[index].rsplit("/", 1)[-1] for index in self._newton_body_indices[0].tolist()]

    def _update_buffers_impl(self, env_ids):
        if not isinstance(env_ids, slice) and len(env_ids) == self._num_envs:
            env_ids = slice(None)
        self._refresh_volume_points(env_ids)
        self._refresh_penetration_offset(env_ids)

    def _refresh_volume_points(self, env_ids):
        if self._physics_backend == "newton":
            from isaaclab_newton.physics import NewtonManager
            NewtonManager.forward()
            state, model = NewtonManager.get_state_0(), NewtonManager.get_model()
            body_ids = self._newton_body_indices[env_ids]
            poses = wp.to_torch(state.body_q)[body_ids]
            velocities = wp.to_torch(state.body_qd)[body_ids].clone()
            com_w = math_utils.quat_apply(poses[..., 3:], wp.to_torch(model.body_com)[body_ids])
            velocities[..., :3] -= torch.linalg.cross(velocities[..., 3:], com_w, dim=-1)
        else:
            poses = self.body_physx_view.get_transforms().view(self.num_bodies, self._num_envs, 7).clone()
            poses[..., 3:] = math_utils.convert_quat(poses[..., 3:], to="wxyz")
            velocities = self.body_physx_view.get_velocities().view(self.num_bodies, self._num_envs, 6).clone()
            coms = self.body_physx_view.get_coms().to(self.device).view(self.num_bodies, self._num_envs, 7)
            # PhysX returns the COM pose in the body-local frame. Convert the
            # local lever arm to world frame before correcting COM velocity to
            # link-frame velocity; subtracting the world body position here
            # creates a spurious lever arm as large as the terrain origin.
            com_offsets = math_utils.quat_apply(poses[..., 3:], coms[..., :3])
            velocities[..., :3] -= torch.linalg.cross(velocities[..., 3:], com_offsets, dim=-1)
            poses, velocities = poses.transpose(0, 1)[env_ids], velocities.transpose(0, 1)[env_ids]
        self._data.pos_w[env_ids] = poses[..., :3]
        self._data.quat_w[env_ids] = poses[..., 3:]
        self._data.vel_w[env_ids] = velocities[..., :3]
        self._data.ang_vel_w[env_ids] = velocities[..., 3:]
        selected_pos = self._data.pos_w[env_ids]
        count = selected_pos.shape[0] * selected_pos.shape[1]
        points = math_utils.transform_points(
            self._volume_points_pattern.unsqueeze(0).expand(count, -1, -1),
            selected_pos.flatten(0, 1), self._data.quat_w[env_ids].flatten(0, 1),
        ).reshape(*selected_pos.shape[:2], self._data.point_num_each_body, 3)
        self._data.points_pos_w[env_ids] = points
        point_velocities = self._data.vel_w[env_ids].unsqueeze(-2).expand_as(points).clone()
        point_velocities += torch.linalg.cross(
            self._data.ang_vel_w[env_ids].unsqueeze(-2), points - selected_pos.unsqueeze(-2), dim=-1
        )
        self._data.points_vel_w[env_ids] = point_velocities

    def _refresh_penetration_offset(self, env_ids):
        output = self._data.penetration_offset[env_ids]
        output.zero_()
        depth = torch.zeros_like(output[..., 0])
        for obstacle in self._virtual_obstacles.values():
            points = self._data.points_pos_w[env_ids]
            offsets = obstacle.get_points_penetration_offset(points.flatten(0, 2)).reshape(points.shape)
            lengths = offsets.norm(dim=-1)
            mask = lengths > depth
            depth[mask], output[mask] = lengths[mask], offsets[mask]
        self._data.penetration_offset[env_ids] = output

    def _set_debug_vis_impl(self, debug_vis):
        if debug_vis and not hasattr(self, "points_visualizer"):
            self.points_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
        if hasattr(self, "points_visualizer"):
            self.points_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        if not self.is_initialized:
            return
        points = self._data.points_pos_w.reshape(-1, 3)
        penetrated = self._data.penetration_offset.reshape(-1, 3).norm(dim=-1) > 0
        if not torch.any(penetrated):
            points = torch.cat([points, torch.zeros_like(points[:1])])
            penetrated = torch.cat([penetrated, torch.tensor([True], device=self.device)])
        self.points_visualizer.visualize(translations=points, marker_indices=penetrated.long())


@configclass
class VolumePointsCfg(SensorBaseCfg):
    class_type: type = VolumePoints
    points_generator: PointsGeneratorCfg = MISSING
    visualizer_cfg: VisualizationMarkersCfg = VOLUME_POINTS_VISUALIZER_CFG

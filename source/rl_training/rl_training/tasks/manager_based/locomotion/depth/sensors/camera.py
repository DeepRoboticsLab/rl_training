# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import inspect

import torch
import warp as wp
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.sensors.camera import TiledCamera, TiledCameraCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster import MultiMeshRayCaster
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster_camera import MultiMeshRayCasterCamera
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster_camera_cfg import MultiMeshRayCasterCameraCfg
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.utils import configclass, string_to_callable

from rl_training.tasks.manager_based.locomotion.depth.utils.buffers import AsyncCircularBuffer
from rl_training.tasks.manager_based.locomotion.depth.utils.noise import ImageNoiseCfg, NoiseCfg
from rl_training.tasks.manager_based.locomotion.depth.utils.warp_ops import raycast_mesh_grouped


class _GroupedRayCastMixin:
    def _initialize_rays_impl(self):
        super()._initialize_rays_impl()
        mesh_count = self._mesh_ids_wp.shape[1]
        self._ray_collision_groups = torch.arange(self._num_envs, dtype=torch.int32, device=self.device)
        self._ray_collision_groups = self._ray_collision_groups[:, None].expand(-1, self.num_rays)
        self._mesh_idxs_for_group = torch.arange(self._num_envs * mesh_count, dtype=torch.int32, device=self.device)
        self._mesh_idxs_slice_for_group = torch.arange(
            self._num_envs + 1, dtype=torch.int32, device=self.device
        ) * mesh_count
        self._mesh_wp_ids = wp.to_torch(self._mesh_ids_wp).view(torch.int64).flatten()

    def _update_mesh_transforms(self):
        mesh_idx = 0
        for view, target_cfg in zip(self._mesh_views, self._raycast_targets_cfg):
            if not target_cfg.track_mesh_transforms:
                mesh_idx += self._num_meshes_per_env[target_cfg.prim_expr]
                continue
            pos_w, ori_w = obtain_world_pose_from_view(view, None)
            pos_w = pos_w.squeeze(0) if len(pos_w.shape) == 3 else pos_w
            ori_w = ori_w.squeeze(0) if len(ori_w.shape) == 3 else ori_w
            if target_cfg.prim_expr in MultiMeshRayCaster.mesh_offsets:
                pos_offset, ori_offset = MultiMeshRayCaster.mesh_offsets[target_cfg.prim_expr]
                pos_w -= pos_offset
                ori_w = math_utils.quat_mul(ori_offset.expand(ori_w.shape[0], -1), ori_w)
            count = view.count
            if count != 1:
                count = count // self._num_envs
                pos_w = pos_w.view(self._num_envs, count, 3)
                ori_w = ori_w.view(self._num_envs, count, 4)
            self._mesh_positions_w[:, mesh_idx : mesh_idx + count] = pos_w
            self._mesh_orientations_w[:, mesh_idx : mesh_idx + count] = ori_w
            mesh_idx += count

    def _mesh_transforms(self):
        positions, orientations = self._mesh_positions_w, self._mesh_orientations_w
        inverse_q = math_utils.quat_inv(orientations)
        inverse_p = math_utils.quat_apply(inverse_q, -positions)
        return (
            torch.cat((positions, orientations), dim=-1).reshape(-1, 7),
            torch.cat((inverse_p, inverse_q), dim=-1).reshape(-1, 7),
        )

    def _cast_grouped_rays(self, env_ids, max_distance, return_distance=False, return_normal=False):
        self._update_ray_infos(env_ids)
        self._update_mesh_transforms()
        transforms, inverse_transforms = self._mesh_transforms()
        result = raycast_mesh_grouped(
            wp.get_device(self.device), self._mesh_wp_ids, transforms, inverse_transforms,
            self._ray_collision_groups[env_ids], self._mesh_idxs_for_group, self._mesh_idxs_slice_for_group,
            self._ray_starts_w[env_ids], self._ray_directions_w[env_ids],
            max_distance, self.cfg.min_distance, return_distance, return_normal,
        )
        return env_ids, result


class GroupedRayCaster(_GroupedRayCastMixin, MultiMeshRayCaster):
    def _update_buffers_impl(self, env_ids):
        env_ids, (hits, _, _, _, _) = self._cast_grouped_rays(env_ids, self.cfg.max_distance)
        self._data.ray_hits_w[env_ids] = hits


class GroupedRayCasterCamera(_GroupedRayCastMixin, MultiMeshRayCasterCamera):
    def _update_buffers_impl(self, env_ids):
        env_ids, (hits, depth, normals, _, _) = self._cast_grouped_rays(
            env_ids, self.cfg.max_distance * 2, return_distance=True, return_normal=True
        )
        # Keep the public frame counter consistent with MultiMeshRayCasterCamera.
        self._frame[env_ids] += 1
        self.ray_hits_w[env_ids] = hits
        if "distance_to_image_plane" in self.cfg.data_types:
            orientation = self._data.quat_w_world[env_ids, None].expand(-1, self.num_rays, -1)
            directions = self._ray_directions_w[env_ids]
            plane_depth = math_utils.quat_apply(math_utils.quat_inv(orientation), depth[..., None] * directions)[..., 0]
            if self.cfg.depth_clipping_behavior == "max":
                plane_depth = torch.nan_to_num(plane_depth.clamp(max=self.cfg.max_distance), nan=self.cfg.max_distance)
            elif self.cfg.depth_clipping_behavior == "zero":
                plane_depth = torch.nan_to_num(torch.where(plane_depth > self.cfg.max_distance, 0.0, plane_depth), nan=0.0)
            self._data.output["distance_to_image_plane"][env_ids] = plane_depth.reshape(-1, *self.image_shape, 1)
        if "distance_to_camera" in self.cfg.data_types:
            if self.cfg.depth_clipping_behavior == "max":
                depth = depth.clamp(max=self.cfg.max_distance)
            elif self.cfg.depth_clipping_behavior == "zero":
                depth = torch.where(depth > self.cfg.max_distance, 0.0, depth)
            self._data.output["distance_to_camera"][env_ids] = depth.reshape(-1, *self.image_shape, 1)
        if "normals" in self.cfg.data_types:
            self._data.output["normals"][env_ids] = normals.reshape(-1, *self.image_shape, 3)


@configclass
class GroupedRayCasterCfg(MultiMeshRayCasterCfg):
    class_type: type = GroupedRayCaster
    min_distance: float = 0.0


@configclass
class GroupedRayCasterCameraCfg(MultiMeshRayCasterCameraCfg):
    class_type: type = GroupedRayCasterCamera
    min_distance: float = 0.0
    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/GroupedRayCasterCamera",
        markers={"hit": sim_utils.SphereCfg(radius=0.02, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1, 0, 0)))},
    )


class NoisyCameraMixin:
    def _initialize_impl(self):
        super()._initialize_impl()
        self._ALL_INDICES = torch.arange(self.num_instances, device=self.device)
        self.noise_pipeline = []
        for name, noise_cfg in self.cfg.noise_pipeline.items():
            if not isinstance(noise_cfg, ImageNoiseCfg):
                raise TypeError(f"Invalid depth noise configuration '{name}'.")
            noise_cfg.device = self.device
            if isinstance(noise_cfg.func, str):
                noise_cfg.func = string_to_callable(noise_cfg.func)
            if inspect.isclass(noise_cfg.func):
                noise_cfg.func = noise_cfg.func(noise_cfg, num_envs=self.num_instances, device=self.device)
            self.noise_pipeline.append(noise_cfg)
        for data_type in self.cfg.data_types:
            self._data.output[f"{data_type}_noised"] = self.apply_noise_pipeline(
                self._output_tensor(data_type), self._ALL_INDICES
            )
        self.output_history_buffers = {}
        for data_type, length in self.cfg.data_histories.items():
            self.output_history_buffers[data_type] = AsyncCircularBuffer(length, self.num_instances, self.device)
            shape = self._output_tensor(data_type).shape
            self._data.output[f"{data_type}_history"] = torch.zeros(
                shape[0], length, *shape[1:], device=self.device
            )

    def _output_tensor(self, data_type):
        output = self._data.output[data_type]
        return output.torch if hasattr(output, "torch") else output

    def apply_noise_pipeline(self, data, env_ids):
        data = data.clone()
        for noise_cfg in self.noise_pipeline:
            data = noise_cfg.func(data, noise_cfg, env_ids)
        return data

    def reset(self, env_ids=None):
        super().reset(env_ids=env_ids)
        for noise_cfg in self.noise_pipeline:
            if hasattr(noise_cfg.func, "reset"):
                noise_cfg.func.reset(env_ids)
        for buffer in self.output_history_buffers.values():
            buffer.reset(env_ids)

    def _update_buffers_impl(self, env_ids):
        super()._update_buffers_impl(env_ids)
        for data_type in self.cfg.data_types:
            self._data.output[f"{data_type}_noised"][env_ids] = self.apply_noise_pipeline(
                self._output_tensor(data_type)[env_ids], env_ids
            )
        for data_type in self.cfg.data_histories:
            buffer = self.output_history_buffers[data_type]
            buffer.append(self._output_tensor(data_type)[env_ids], env_ids)
            self._data.output[f"{data_type}_history"][env_ids] = buffer.get_by_batch_ids(env_ids)


class NoisyTiledCamera(NoisyCameraMixin, TiledCamera):
    """Tiled camera with depth-noise processing and asynchronous image histories."""


@configclass
class NoisyTiledCameraCfg(TiledCameraCfg):
    class_type: type = NoisyTiledCamera
    noise_pipeline: dict[str, NoiseCfg] = {}
    data_histories: dict[str, int] = {}


class NoisyGroupedRayCasterCamera(NoisyCameraMixin, GroupedRayCasterCamera):
    pass


@configclass
class NoisyGroupedRayCasterCameraCfg(GroupedRayCasterCameraCfg):
    class_type: type = NoisyGroupedRayCasterCamera
    noise_pipeline: dict[str, NoiseCfg] = {}
    data_histories: dict[str, int] = {}


def get_link_prim_targets(links, prefix="/World/envs/env_.*/Robot/", suffix=None, is_shared=True, **kwargs):
    return [
        MultiMeshRayCasterCfg.RaycastTargetCfg(
            prim_expr=(
                f"{prefix}{link}{suffix}" if suffix is not None else
                f"{prefix}{link}/(?:visuals|{link})"
            ),
            is_shared=is_shared,
            **kwargs,
        )
        for link in links
    ]

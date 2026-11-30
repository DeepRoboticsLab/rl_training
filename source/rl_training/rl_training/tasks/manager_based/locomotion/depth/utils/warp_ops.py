# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from collections import defaultdict

import numpy as np
import torch
import warp as wp


@wp.kernel(enable_backward=False)
def points_penetrate_cylinder_kernel(
    points: wp.array(dtype=wp.vec3),
    cylinder_start: wp.array(dtype=wp.vec3),
    cylinder_end: wp.array(dtype=wp.vec3),
    cylinder_thickness: wp.array(dtype=wp.float32),
    cell_offsets: wp.array(dtype=wp.int32),
    cell_indices: wp.array(dtype=wp.int32),
    grid_res: wp.vec3i,
    bbox_min: wp.vec3,
    cell_size: wp.vec3,
    penetrate_offset: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    point = points[tid]
    relative = point - bbox_min
    ix, iy, iz = int(relative[0] / cell_size[0]), int(relative[1] / cell_size[1]), int(relative[2] / cell_size[2])
    depth = float(0.0)
    result = wp.vec3(0.0, 0.0, 0.0)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                x, y, z = ix + dx, iy + dy, iz + dz
                if x < 0 or x >= grid_res.x or y < 0 or y >= grid_res.y or z < 0 or z >= grid_res.z:
                    continue
                flat = x * grid_res.y * grid_res.z + y * grid_res.z + z
                for index in range(cell_offsets[flat], cell_offsets[flat + 1]):
                    cid = cell_indices[index]
                    a = cylinder_start[cid]
                    b = cylinder_end[cid]
                    radius = cylinder_thickness[cid]
                    ab = b - a
                    length = wp.length(ab)
                    if length < 1.0e-8:
                        continue
                    direction = ab / length
                    distance_along = wp.dot(point - a, direction)
                    if distance_along < 0.0 or distance_along > length:
                        continue
                    projection = a + distance_along * direction
                    distance = wp.length(point - projection)
                    if distance < radius and radius - distance > depth:
                        depth = radius - distance
                        if distance > 1.0e-8:
                            offset = (projection - point) * (depth / distance)
                        else:
                            # The radial direction is undefined exactly on the
                            # axis, but penetration depth is still the radius.
                            # Use a deterministic perpendicular direction so the
                            # offset norm preserves the penetration depth.
                            helper = wp.vec3(0.0, 0.0, 1.0)
                            if wp.abs(direction[2]) > 0.9:
                                helper = wp.vec3(0.0, 1.0, 0.0)
                            offset = wp.normalize(wp.cross(direction, helper)) * depth
                        result = offset
    if depth > 0.0:
        penetrate_offset[tid] = result


@wp.kernel(enable_backward=False)
def raycast_mesh_kernel_grouped_transformed(
    mesh_wp_ids: wp.array(dtype=wp.uint64),
    mesh_transforms: wp.array(dtype=wp.transform),
    mesh_inv_transforms: wp.array(dtype=wp.transform),
    ray_collision_groups: wp.array(dtype=wp.int32),
    mesh_idxs_for_group: wp.array(dtype=wp.int32),
    mesh_idxs_slice_for_group: wp.array(dtype=wp.int32),
    ray_starts: wp.array(dtype=wp.vec3),
    ray_directions: wp.array(dtype=wp.vec3),
    ray_hits: wp.array(dtype=wp.vec3),
    ray_distance: wp.array(dtype=wp.float32),
    ray_normal: wp.array(dtype=wp.vec3),
    ray_face_id: wp.array(dtype=wp.int32),
    ray_mesh_id: wp.array(dtype=wp.int16),
    max_dist: float = 1e6,
    min_dist: float = 0.0,
    return_distance: int = False,
    return_normal: int = False,
    return_face_id: int = False,
    return_mesh_id: int = False,
):
    tid = wp.tid()
    nearest = float(max_dist)
    group = ray_collision_groups[tid]
    start, direction = ray_starts[tid], ray_directions[tid]
    for index in range(mesh_idxs_slice_for_group[group], mesh_idxs_slice_for_group[group + 1]):
        mesh_idx = mesh_idxs_for_group[index]
        mesh_id = mesh_wp_ids[mesh_idx]
        local_start = wp.transform_point(mesh_inv_transforms[mesh_idx], start)
        local_direction = wp.transform_vector(mesh_inv_transforms[mesh_idx], direction)
        query = wp.mesh_query_ray(mesh_id, local_start, local_direction, max_dist)
        if query.result and query.t < nearest and query.t > min_dist:
            ray_hits[tid] = start + direction * query.t
            nearest = query.t
            if return_distance == 1:
                ray_distance[tid] = query.t
            if return_normal == 1:
                ray_normal[tid] = wp.transform_vector(mesh_transforms[mesh_idx], query.normal)
            if return_face_id == 1:
                ray_face_id[tid] = query.face
            if return_mesh_id == 1:
                ray_mesh_id[tid] = wp.int16(mesh_idx)


def raycast_mesh_grouped(
    mesh_wp_device,
    mesh_wp_ids: torch.Tensor,
    mesh_transforms: torch.Tensor,
    mesh_inv_transforms: torch.Tensor,
    ray_group_ids: torch.Tensor,
    mesh_idxs_for_group: torch.Tensor,
    mesh_idxs_slice_for_group: torch.Tensor,
    ray_starts: torch.Tensor,
    ray_directions: torch.Tensor,
    max_dist: float = 1e6,
    min_dist: float = 0.0,
    return_distance: bool = False,
    return_normal: bool = False,
    return_face_id: bool = False,
    return_mesh_id: bool = False,
):
    shape, output_device = ray_starts.shape, ray_starts.device
    device = wp.device_to_torch(mesh_wp_device)
    starts = ray_starts.to(device).reshape(-1, 3).contiguous()
    directions = ray_directions.to(device).reshape(-1, 3).contiguous()
    groups = ray_group_ids.to(device).reshape(-1).contiguous()
    count = starts.shape[0]
    hits = torch.full((count, 3), max_dist, dtype=torch.float32, device=device).contiguous()
    distances = torch.full((count,), torch.inf, device=device) if return_distance else None
    normals = torch.full((count, 3), torch.inf, device=device) if return_normal else None
    face_ids = torch.full((count,), -1, dtype=torch.int32, device=device) if return_face_id else None
    mesh_ids = torch.full((count,), -1, dtype=torch.int16, device=device) if return_mesh_id else None

    def array_or_dummy(tensor, dtype):
        return wp.from_torch(tensor.contiguous(), dtype=dtype) if tensor is not None else wp.empty(1, dtype=dtype, device=device)

    # Isaac Lab quaternion helpers use wxyz, while Warp transforms store xyzw.
    mesh_transforms_xyzw = torch.cat(
        (mesh_transforms[..., :3], mesh_transforms[..., 4:7], mesh_transforms[..., 3:4]), dim=-1
    ).contiguous()
    mesh_inv_transforms_xyzw = torch.cat(
        (mesh_inv_transforms[..., :3], mesh_inv_transforms[..., 4:7], mesh_inv_transforms[..., 3:4]), dim=-1
    ).contiguous()

    wp.launch(
        raycast_mesh_kernel_grouped_transformed,
        dim=count,
        inputs=[
            wp.from_torch(mesh_wp_ids, dtype=wp.uint64),
            wp.from_torch(mesh_transforms_xyzw, dtype=wp.transform),
            wp.from_torch(mesh_inv_transforms_xyzw, dtype=wp.transform),
            wp.from_torch(groups, dtype=wp.int32),
            wp.from_torch(mesh_idxs_for_group.to(device).contiguous(), dtype=wp.int32),
            wp.from_torch(mesh_idxs_slice_for_group.to(device).reshape(-1).contiguous(), dtype=wp.int32),
            wp.from_torch(starts, dtype=wp.vec3),
            wp.from_torch(directions, dtype=wp.vec3),
            wp.from_torch(hits, dtype=wp.vec3),
            array_or_dummy(distances, wp.float32),
            array_or_dummy(normals, wp.vec3),
            array_or_dummy(face_ids, wp.int32),
            array_or_dummy(mesh_ids, wp.int16),
            max_dist,
            min_dist,
            int(return_distance),
            int(return_normal),
            int(return_face_id),
            int(return_mesh_id),
        ],
        device=mesh_wp_device,
    )
    if return_distance:
        distances = distances.to(output_device).view(shape[0], shape[1])
    if return_normal:
        normals = normals.to(output_device).view(shape)
    if return_face_id:
        face_ids = face_ids.to(output_device).view(shape[0], shape[1])
    if return_mesh_id:
        mesh_ids = mesh_ids.to(output_device).view(shape[0], shape[1])
    return hits.to(output_device).view(shape), distances, normals, face_ids, mesh_ids


class CylinderSpatialGrid:
    def __init__(self, cylinders, num_grid_cells: int = 64**3, device="cuda"):
        self.cylinders = cylinders if isinstance(cylinders, np.ndarray) else cylinders.cpu().numpy()
        self.device = device
        xyz = np.concatenate([self.cylinders[:, :3], self.cylinders[:, 3:6]], axis=0)
        radius = self.cylinders[:, 6].max()
        self.bbox_min = xyz.min(axis=0) - radius
        extent = xyz.max(axis=0) + radius - self.bbox_min
        self.grid_res = np.maximum(np.round(extent / extent.max() * num_grid_cells ** (1 / 3)), 1).astype(int)
        self.cell_size = extent / self.grid_res
        grid = defaultdict(list)
        for index, cylinder in enumerate(self.cylinders):
            start, end, radius = cylinder[:3], cylinder[3:6], cylinder[6]
            minimum = np.floor((np.minimum(start, end) - radius - self.bbox_min) / self.cell_size).astype(int)
            maximum = np.floor((np.maximum(start, end) + radius - self.bbox_min) / self.cell_size).astype(int)
            for x in range(minimum[0], maximum[0] + 1):
                for y in range(minimum[1], maximum[1] + 1):
                    for z in range(minimum[2], maximum[2] + 1):
                        if np.all(np.array([x, y, z]) >= 0) and np.all(np.array([x, y, z]) < self.grid_res):
                            grid[x * self.grid_res[1] * self.grid_res[2] + y * self.grid_res[2] + z].append(index)
        self.cell_offsets = np.zeros(np.prod(self.grid_res) + 1, dtype=np.int32)
        indices = []
        for cell in range(np.prod(self.grid_res)):
            self.cell_offsets[cell] = len(indices)
            indices.extend(grid[cell])
        self.cell_offsets[-1] = len(indices)
        dev = str(device)
        self.cell_offsets_wp = wp.array(self.cell_offsets, dtype=wp.int32, device=dev)
        self.cell_indices_wp = wp.array(np.asarray(indices, dtype=np.int32), dtype=wp.int32, device=dev)
        self.grid_res_wp = wp.vec3i(*self.grid_res)
        self.bbox_min_wp = wp.vec3(*self.bbox_min)
        self.cell_size_wp = wp.vec3(*self.cell_size)
        self.start_wp = wp.array(self.cylinders[:, :3], dtype=wp.vec3, device=dev)
        self.end_wp = wp.array(self.cylinders[:, 3:6], dtype=wp.vec3, device=dev)
        self.thickness_wp = wp.array(self.cylinders[:, 6], dtype=wp.float32, device=dev)

    def get_points_penetration_offset(self, points: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(points)
        wp.launch(
            points_penetrate_cylinder_kernel,
            dim=points.shape[0],
            inputs=[
                wp.from_torch(points.contiguous(), dtype=wp.vec3), self.start_wp, self.end_wp, self.thickness_wp,
                self.cell_offsets_wp, self.cell_indices_wp, self.grid_res_wp, self.bbox_min_wp, self.cell_size_wp,
                wp.from_torch(output, dtype=wp.vec3),
            ],
            device=str(points.device),
        )
        return output

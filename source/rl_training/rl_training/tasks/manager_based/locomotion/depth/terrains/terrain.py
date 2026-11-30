# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2022-2026, The Isaac Lab and RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import random
from dataclasses import MISSING
from typing import Literal

import numpy as np
import torch
import trimesh
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains import TerrainImporter as TerrainImporterBase
from isaaclab.terrains import TerrainImporterCfg as TerrainImporterCfgBase
from isaaclab.utils import configclass
from isaaclab.utils.timer import Timer

from rl_training.tasks.manager_based.locomotion.depth.utils.warp_ops import CylinderSpatialGrid


class FiledTerrainGenerator(TerrainGenerator):
    def __init__(self, cfg, device="cpu"):
        self.subterrain_index_grid = None
        self._subterrain_specific_cfgs = []
        if cfg.one_col_per_subterrain:
            cfg.num_cols = len(cfg.sub_terrains)
        super().__init__(cfg, device)

    def _get_terrain_mesh(self, difficulty, cfg):
        if self.cfg.preserve_heightfield_samples and hasattr(cfg, "preserve_heightfield_samples"):
            cfg = cfg.copy()
            cfg.preserve_heightfield_samples = True
        mesh, origin = super()._get_terrain_mesh(difficulty, cfg)
        specific = cfg.copy()
        specific.difficulty, specific.seed = float(difficulty), self.cfg.seed
        self._subterrain_specific_cfgs.append(specific)
        return mesh, origin

    def _generate_random_terrains(self):
        proportions = np.array([cfg.proportion for cfg in self.cfg.sub_terrains.values()])
        proportions /= proportions.sum()
        configs = list(self.cfg.sub_terrains.values())
        self.subterrain_index_grid = np.zeros((self.cfg.num_rows, self.cfg.num_cols), dtype=np.int32)
        for index in range(self.cfg.num_rows * self.cfg.num_cols):
            row, col = np.unravel_index(index, self.subterrain_index_grid.shape)
            sub_index = int(self.np_rng.choice(len(proportions), p=proportions))
            self.subterrain_index_grid[row, col] = sub_index
            difficulty = self.np_rng.uniform(*self.cfg.difficulty_range)
            mesh, origin = self._get_terrain_mesh(difficulty, configs[sub_index])
            self._add_sub_terrain(mesh, origin, row, col, configs[sub_index])

    def _generate_curriculum_terrains(self):
        proportions = np.array([cfg.proportion for cfg in self.cfg.sub_terrains.values()])
        proportions /= proportions.sum()
        if self.cfg.one_col_per_subterrain:
            indices = np.arange(self.cfg.num_cols, dtype=np.int32)
        else:
            indices = np.array([
                np.min(np.where(col / self.cfg.num_cols + 0.001 < np.cumsum(proportions))[0])
                for col in range(self.cfg.num_cols)
            ], dtype=np.int32)
        configs = list(self.cfg.sub_terrains.values())
        self.subterrain_index_grid = np.zeros((self.cfg.num_rows, self.cfg.num_cols), dtype=np.int32)
        for col in range(self.cfg.num_cols):
            for row in range(self.cfg.num_rows):
                sub_index = int(indices[col])
                self.subterrain_index_grid[row, col] = sub_index
                lower, upper = self.cfg.difficulty_range
                difficulty = lower + (upper - lower) * (row + self.np_rng.uniform()) / self.cfg.num_rows
                mesh, origin = self._get_terrain_mesh(difficulty, configs[sub_index])
                self._add_sub_terrain(mesh, origin, row, col, configs[sub_index])

    def get_subterrain_indices(self, row_ids, col_ids, device=None):
        if self.subterrain_index_grid is None:
            raise RuntimeError("Terrain generation has not initialized subterrain indices.")
        return torch.as_tensor(self.subterrain_index_grid, device=device, dtype=torch.long)[row_ids, col_ids]

    @property
    def subterrain_specific_cfgs(self):
        return self._subterrain_specific_cfgs.copy()

    def get_subterrain_cfg(self, row_ids, col_ids):
        if isinstance(row_ids, torch.Tensor):
            row_ids = row_ids.cpu().numpy()
        if isinstance(col_ids, torch.Tensor):
            col_ids = col_ids.cpu().numpy()
        indices = row_ids * self.cfg.num_cols + col_ids
        if isinstance(indices, np.ndarray):
            return [self._subterrain_specific_cfgs[int(i)] for i in indices]
        return self._subterrain_specific_cfgs[int(indices)]


@configclass
class FiledTerrainGeneratorCfg(TerrainGeneratorCfg):
    class_type: type = FiledTerrainGenerator
    preserve_heightfield_samples: bool = True
    one_col_per_subterrain: bool = True


@configclass
class VirtualObstacleCfg:
    class_type: type = MISSING
    visualizer: VisualizationMarkersCfg = MISSING


class GreedyconcatEdgeCylinder:
    def __init__(self, cfg):
        self.cfg = cfg

    def generate(self, mesh: trimesh.Trimesh, device="cpu"):
        sharp = mesh.face_adjacency_angles > np.deg2rad(self.cfg.angle_threshold)
        edges = mesh.face_adjacency_edges[sharp]
        coordinates = np.hstack([mesh.vertices[edges[:, 0]], mesh.vertices[edges[:, 1]]]) if len(edges) else np.empty((0, 6))
        coordinates = self.process_edges(coordinates) if len(coordinates) else coordinates.astype(np.float32)
        self.device = torch.device(device)
        self.edges = torch.as_tensor(coordinates, dtype=torch.float32, device=self.device)
        self.cylinders = CylinderSpatialGrid(
            np.concatenate([coordinates, np.full((len(coordinates), 1), self.cfg.cylinder_radius)], axis=1),
            self.cfg.num_grid_cells, self.device,
        ) if len(coordinates) else None

    def process_edges(self, edge_coords):
        points, inverse = np.unique(edge_coords.reshape(-1, 3), axis=0, return_inverse=True)
        adjacency = {index: set() for index in range(len(points))}
        for u, v in inverse.reshape(-1, 2):
            if u != v:
                adjacency[u].add(v)
                adjacency[v].add(u)
        degrees = np.array([len(adjacency[i]) for i in range(len(points))])
        available = set(np.where(degrees > 0)[0])
        threshold = np.cos(np.deg2rad(self.cfg.adjacent_angle_threshold))
        output = []

        def take(a, b):
            adjacency[a].remove(b)
            adjacency[b].remove(a)
            for vertex in (a, b):
                degrees[vertex] -= 1
                if degrees[vertex] == 0:
                    available.discard(vertex)

        while available:
            selected = random.choice(list(available))
            line = [selected]
            if adjacency[selected]:
                neighbor = next(iter(adjacency[selected]))
                line.append(neighbor)
                take(selected, neighbor)
            while True:
                found = False
                for at_start in (True, False):
                    anchor = line[0] if at_start else line[-1]
                    reference = line[1] if at_start else line[-2]
                    neighbors = list(adjacency[anchor])
                    if not neighbors:
                        continue
                    directions = points[neighbors] - points[anchor]
                    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                    direction = points[anchor] - points[reference]
                    direction /= np.linalg.norm(direction)
                    candidates = np.where(directions @ direction > threshold)[0]
                    if len(candidates):
                        neighbor = neighbors[candidates[0]]
                        if at_start:
                            line.insert(0, neighbor)
                        else:
                            line.append(neighbor)
                        take(anchor, neighbor)
                        found = True
                if not found:
                    break
            while len(line) >= self.cfg.min_points:
                split = 0
                for split in range(len(line) - 1):
                    segment = line[split:]
                    a, b = points[segment[0]], points[segment[-1]]
                    length = np.linalg.norm(b - a)
                    distances = np.zeros(len(segment)) if length == 0 else np.linalg.norm(
                        np.cross(points[segment] - a, points[segment] - b), axis=1
                    ) / length
                    if distances.max() < self.cfg.point_distance_threshold:
                        break
                if len(line) - split >= self.cfg.min_points:
                    output.append(np.concatenate([points[line[split]], points[line[-1]]]))
                line = line[:split + 1]
        return np.asarray(output, dtype=np.float32).reshape(-1, 6)

    def get_points_penetration_offset(self, points):
        return self.cylinders.get_points_penetration_offset(points) if self.cylinders is not None else torch.zeros_like(points)

    def disable_visualizer(self):
        if hasattr(self, "visualizer"):
            self.visualizer.set_visibility(False)

    def visualize(self):
        if not self.edges.numel():
            return
        if not hasattr(self, "visualizer"):
            self.visualizer = VisualizationMarkers(self.cfg.visualizer)
            self.rotation = math_utils.quat_from_angle_axis(
                torch.tensor([np.pi / 2], device=self.device), torch.tensor([[0.0, 1.0, 0.0]], device=self.device)
            )
        direction = self.edges[:, 3:6] - self.edges[:, :3]
        default = torch.zeros_like(direction)
        default[:, 0] = 1
        normalized = direction / direction.norm(dim=-1, keepdim=True)
        quat = math_utils.quat_from_angle_axis(
            torch.acos(torch.clamp((default * normalized).sum(dim=-1), -1, 1)),
            torch.cross(default, normalized, dim=-1),
        )
        quat = math_utils.quat_mul(quat, self.rotation.expand(len(quat), -1))
        scales = torch.ones(len(self.edges), 3, device=self.device)
        scales[:, :2] = self.cfg.cylinder_radius
        scales[:, 2] = direction.norm(dim=-1)
        self.visualizer.visualize((self.edges[:, :3] + self.edges[:, 3:6]) / 2, quat, scales)
        self.visualizer.set_visibility(True)


class TerrainImporter(TerrainImporterBase):
    def __init__(self, cfg):
        self._virtual_obstacles = {
            name: obstacle_cfg.class_type(obstacle_cfg) for name, obstacle_cfg in cfg.virtual_obstacles.items()
            if obstacle_cfg is not None
        }
        if cfg.terrain_type != "generator":
            super().__init__(cfg)
            return
        cfg.validate()
        self.cfg = cfg
        self.device = sim_utils.SimulationContext.instance().device
        self.terrain_prim_paths, self.terrain_origins, self.env_origins = [], None, None
        self._terrain_flat_patches = {}
        if cfg.terrain_generator is None:
            raise ValueError("Terrain type 'generator' requires a terrain generator.")
        self.terrain_generator = cfg.terrain_generator.class_type(cfg.terrain_generator, self.device)
        self.import_mesh("terrain", self.terrain_generator.terrain_mesh)
        self.configure_env_origins(self.terrain_generator.terrain_origins if cfg.use_terrain_origins else None)
        self._terrain_flat_patches = self.terrain_generator.flat_patches
        self.set_debug_vis(cfg.debug_vis)

    @property
    def virtual_obstacles(self):
        return self._virtual_obstacles.copy()

    @property
    def subterrain_specific_cfgs(self):
        return self.terrain_generator.subterrain_specific_cfgs if hasattr(self, "terrain_generator") else None

    def import_mesh(self, name, mesh):
        mesh.merge_vertices()
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        for name, obstacle in self._virtual_obstacles.items():
            with Timer(f"Generate virtual obstacle {name}"):
                obstacle.generate(mesh, self.device)
        super().import_mesh(name, mesh)

    def set_debug_vis(self, debug_vis):
        result = super().set_debug_vis(debug_vis)
        for obstacle in self._virtual_obstacles.values():
            obstacle.visualize() if debug_vis else obstacle.disable_visualizer()
        return result

    def _compute_env_origins_curriculum(self, num_envs, origins):
        num_rows, num_cols = origins.shape[:2]
        if self.cfg.max_init_terrain_level is None:
            max_init_level = num_rows - 1
        else:
            max_init_level = min(self.cfg.max_init_terrain_level, num_rows - 1)
        self.max_terrain_level = num_rows
        self.terrain_levels = torch.randint(0, max_init_level + 1, (num_envs,), device=self.device)
        generator_cfg = self.cfg.terrain_generator
        if generator_cfg is not None and getattr(generator_cfg, "one_col_per_subterrain", False):
            proportions = np.array([cfg.proportion for cfg in generator_cfg.sub_terrains.values()], dtype=np.float64)
            proportions /= proportions.sum()
            raw_counts = proportions * num_envs
            counts = np.floor(raw_counts).astype(np.int64)
            remainder = num_envs - int(counts.sum())
            if remainder > 0:
                counts[np.argsort(-(raw_counts - counts))[:remainder]] += 1
            self.terrain_types = torch.repeat_interleave(
                torch.arange(num_cols, device=self.device),
                torch.as_tensor(counts, device=self.device, dtype=torch.long),
            )
        else:
            self.terrain_types = torch.div(
                torch.arange(num_envs, device=self.device), num_envs / num_cols, rounding_mode="floor"
            ).to(torch.long)
        return origins[self.terrain_levels, self.terrain_types].clone()


@configclass
class GreedyconcatEdgeCylinderCfg(VirtualObstacleCfg):
    class_type: type = GreedyconcatEdgeCylinder
    angle_threshold: float = 70.0
    cylinder_radius: float = 0.2
    num_grid_cells: int = 64**3
    adjacent_angle_threshold: float = 30.0
    point_distance_threshold: float = 0.06
    min_points: int = 5
    visualizer: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/edgeMarkers",
        markers={"cylinder": sim_utils.CylinderCfg(
            radius=1, height=1, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0, 0, 0.9), opacity=0.2)
        )},
    )


@configclass
class TerrainImporterCfg(TerrainImporterCfgBase):
    class_type: type = TerrainImporter
    virtual_obstacles: dict[str, VirtualObstacleCfg] = {}
    terrain_type: Literal["generator", "plane", "usd"] = "generator"

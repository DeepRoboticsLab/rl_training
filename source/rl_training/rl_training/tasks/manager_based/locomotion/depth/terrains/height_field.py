# Copyright (c) 2025 Deep Robotics

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import numpy as np
import scipy.interpolate as interpolate
import trimesh
from isaaclab.terrains.height_field import (
    HfInvertedPyramidSlopedTerrainCfg,
    HfInvertedPyramidStairsTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfTerrainBaseCfg,
)
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.terrains.height_field.utils import height_field_to_mesh as lab_height_field_to_mesh
from isaaclab.utils import configclass


def generate_perlin_noise_2d(shape: Sequence[int], res: Sequence[int]) -> np.ndarray:
    def fade(t):
        return 6 * t**5 - 15 * t**4 + 10 * t**3
    delta = (res[0] / shape[0], res[1] / shape[1])
    repeats = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1
    angles = 2 * np.pi * np.random.rand(res[0] + 1, res[1] + 1)
    gradients = np.dstack((np.cos(angles), np.sin(angles)))
    g00 = gradients[:-1, :-1].repeat(repeats[0], 0).repeat(repeats[1], 1)
    g10 = gradients[1:, :-1].repeat(repeats[0], 0).repeat(repeats[1], 1)
    g01 = gradients[:-1, 1:].repeat(repeats[0], 0).repeat(repeats[1], 1)
    g11 = gradients[1:, 1:].repeat(repeats[0], 0).repeat(repeats[1], 1)
    n00 = np.sum(grid * g00, 2)
    n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * g10, 2)
    n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * g01, 2)
    n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * g11, 2)
    t = fade(grid)
    n0 = n00 * (1 - t[:, :, 0]) + t[:, :, 0] * n10
    n1 = n01 * (1 - t[:, :, 0]) + t[:, :, 0] * n11
    return np.sqrt(2) * ((1 - t[:, :, 1]) * n0 + t[:, :, 1] * n1) * 0.5 + 0.5


def generate_fractal_noise_2d(cfg, noise_scale) -> np.ndarray:
    x_samples, y_samples = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    x_scale, y_scale = int(cfg.noise_frequency * cfg.size[0]), int(cfg.noise_frequency * cfg.size[1])
    expected = (int(x_scale * cfg.fractal_lacunarity**cfg.fractal_octaves), int(y_scale * cfg.fractal_lacunarity**cfg.fractal_octaves))
    if x_samples > expected[0] or y_samples > expected[1]:
        raise RuntimeError("Height-field samples exceed the supported fractal-noise resolution.")
    noise = np.zeros(expected)
    amplitude = 1.0
    for _ in range(cfg.fractal_octaves):
        noise += amplitude * generate_perlin_noise_2d(noise.shape, (x_scale, y_scale)) * noise_scale
        amplitude *= cfg.fractal_gain
        x_scale, y_scale = int(cfg.fractal_lacunarity * x_scale), int(cfg.fractal_lacunarity * y_scale)
    if cfg.centering:
        noise -= np.mean(noise)
    return noise[:x_samples, :y_samples].copy()


def generate_perlin_noise(difficulty: float, cfg) -> np.ndarray:
    scale = cfg.noise_scale if not isinstance(cfg.noise_scale, (list, tuple)) else interpolate.interp1d([0, 1], cfg.noise_scale)(difficulty)
    return (generate_fractal_noise_2d(cfg, scale) / cfg.vertical_scale).astype(np.int16)


def heightfield_mesh(heights, spacing, offset=(0.0, 0.0, 0.0)):
    """Build an unshifted grid mesh with vertical perimeter sides."""
    heights = np.asarray(heights, dtype=np.float32)
    if heights.ndim != 2 or min(heights.shape) < 2 or not np.isfinite(heights).all():
        raise ValueError("Terrain requires a finite height array of at least 2x2.")
    sx, sy = np.broadcast_to(spacing, (2,))
    if min(sx, sy) <= 0:
        raise ValueError("Terrain grid spacing must be positive.")
    vertices, faces = convert_height_field_to_mesh(heights, 1.0, 1.0, None)
    vertices[:, :2] *= (sx, sy)
    nx, ny = heights.shape
    perimeter = np.r_[
        np.arange(ny),
        np.arange(1, nx) * ny + ny - 1,
        (nx - 1) * ny + np.arange(ny - 2, -1, -1),
        np.arange(nx - 2, 0, -1) * ny,
    ]
    lower = vertices[perimeter].copy()
    lower[:, 2] = heights.min() - 1.0e-4
    bottom = np.arange(len(lower)) + len(vertices)
    next_top, next_bottom = np.roll(perimeter, -1), np.roll(bottom, -1)
    sides = np.concatenate((
        np.stack((perimeter, next_top, bottom), axis=1),
        np.stack((next_top, next_bottom, bottom), axis=1),
    ))
    vertices = np.concatenate((vertices, lower))
    faces = np.concatenate((faces, sides))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.apply_translation(offset)
    return mesh


def terrace_meshes(heights, levels, spacing):
    """Partition stair levels into boxes with optional rough height-field caps."""
    heights = np.asarray(heights, dtype=np.float64)
    levels = np.asarray(levels)
    if heights.shape != levels.shape:
        raise ValueError("Stair level and height arrays must have the same shape.")
    nx, ny = heights.shape
    rectangles, active = [], {}
    for x in range(nx):
        cuts = np.r_[0, np.flatnonzero(np.diff(levels[x])) + 1, ny]
        following = {}
        for y0, y1 in zip(cuts[:-1], cuts[1:]):
            key = (int(y0), int(y1), float(levels[x, y0]))
            rect = active.pop(key, [x, x, int(y0), int(y1)])
            rect[1] = x + 1
            following[key] = rect
        rectangles.extend(active.values())
        active = following
    rectangles.extend(active.values())
    bottom = float(heights.min()) - 0.1
    meshes = []
    for x0, x1, y0, y1 in rectangles:
        lo = np.maximum((x0 - 0.5, y0 - 0.5), 0) * spacing
        hi = np.minimum((x1 - 0.5, y1 - 0.5), (nx - 1, ny - 1)) * spacing
        patch = heights[x0:x1, y0:y1]
        top = float(patch.min())
        box = trimesh.creation.box(
            extents=(*(hi - lo), top - bottom),
            transform=trimesh.transformations.translation_matrix((*((lo + hi) / 2), (top + bottom) / 2)),
        )
        meshes.append(box)
        if np.ptp(patch) > 0:
            count = np.maximum(np.rint((hi - lo) / (spacing / 2)).astype(int) + 1, 2)
            xs, ys = (np.linspace(lo[i], hi[i], count[i]) / spacing for i in range(2))
            along_y = np.stack([np.interp(ys, np.arange(y0, y1), row) for row in patch])
            cap = np.stack([np.interp(xs, np.arange(x0, x1), col) for col in along_y.T], axis=1)
            meshes.append(heightfield_mesh(cap, (hi - lo) / (count - 1), (*lo, 0.0)))
    return meshes


def _authored_height_field(func, difficulty, cfg):
    if 0 < cfg.border_width < cfg.horizontal_scale:
        raise ValueError("Terrain border must be at least one grid cell.")
    shape = tuple(int(size / cfg.horizontal_scale) + 1 for size in cfg.size)
    border = int(cfg.border_width / cfg.horizontal_scale) + 1
    inner = cfg.copy()
    inner.size = tuple((n - 2 * border) * cfg.horizontal_scale for n in shape)
    heights = np.zeros(shape, dtype=np.int16)
    heights[border:-border, border:-border] = func(difficulty, inner)
    if func.__name__ == "perlin_pyramid_stairs_terrain":
        clean = inner.copy()
        clean.perlin_cfg = None
        levels = np.zeros(shape, dtype=np.int16)
        levels[border:-border, border:-border] = func(difficulty, clean)
        meshes = terrace_meshes(heights * cfg.vertical_scale, levels, cfg.horizontal_scale)
    else:
        meshes = [heightfield_mesh(heights * cfg.vertical_scale, cfg.horizontal_scale)]
    x1, y1 = (int((size * 0.5 - 1) / cfg.horizontal_scale) for size in cfg.size)
    x2, y2 = (int((size * 0.5 + 1) / cfg.horizontal_scale) for size in cfg.size)
    z = heights[x1:x2, y1:y2].max() * cfg.vertical_scale
    return meshes, np.array([cfg.size[0] / 2, cfg.size[1] / 2, z])


def height_field_to_mesh(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(difficulty, cfg):
        if getattr(cfg, "preserve_heightfield_samples", False):
            return _authored_height_field(func, difficulty, cfg)

        origin = None

        @functools.wraps(func)
        def with_origin(difficulty, cfg):
            nonlocal origin
            heights = func(difficulty, cfg)
            border = int(cfg.border_width / cfg.horizontal_scale) + 1
            padded = np.pad(heights, border)
            x1, x2 = [int((cfg.size[0] * 0.5 + offset) / cfg.horizontal_scale) for offset in (-1, 1)]
            y1, y2 = [int((cfg.size[1] * 0.5 + offset) / cfg.horizontal_scale) for offset in (-1, 1)]
            origin = np.array([
                cfg.size[0] * 0.5 - border * cfg.horizontal_scale,
                cfg.size[1] * 0.5 - border * cfg.horizontal_scale,
                np.max(padded[x1:x2, y1:y2]) * cfg.vertical_scale,
            ])
            return heights

        meshes, _ = lab_height_field_to_mesh(with_origin)(difficulty, cfg)
        assert origin is not None
        return meshes, origin

    return wrapper


def generate_wall(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(difficulty, cfg):
        meshes, origin = func(difficulty, cfg)
        result = list(meshes)
        lower = np.min([mesh.bounds[0] for mesh in meshes], axis=0)
        upper = np.max([mesh.bounds[1] for mesh in meshes], axis=0)
        specs = [
            ([cfg.wall_thickness, upper[1] - lower[1], cfg.wall_height], [lower[0] - cfg.wall_thickness / 2, (lower[1] + upper[1]) / 2, cfg.wall_height / 2]),
            ([cfg.wall_thickness, upper[1] - lower[1], cfg.wall_height], [upper[0] + cfg.wall_thickness / 2, (lower[1] + upper[1]) / 2, cfg.wall_height / 2]),
            ([upper[0] - lower[0], cfg.wall_thickness, cfg.wall_height], [(lower[0] + upper[0]) / 2, lower[1] - cfg.wall_thickness / 2, cfg.wall_height / 2]),
            ([upper[0] - lower[0], cfg.wall_thickness, cfg.wall_height], [(lower[0] + upper[0]) / 2, upper[1] + cfg.wall_thickness / 2, cfg.wall_height / 2]),
        ]
        for probability, (extents, translation) in zip(cfg.wall_prob, specs):
            if np.random.uniform() < probability:
                result.append(trimesh.creation.box(extents=extents, transform=trimesh.transformations.translation_matrix(translation)))
        return result, origin
    return wrapper


class WallTerrainCfgMixin:
    wall_prob: list[float] = [0.0, 0.0, 0.0, 0.0]
    wall_height: float = 5.0
    wall_thickness: float = 0.05
    preserve_heightfield_samples: bool = True


def add_noise(height, difficulty, cfg):
    if cfg.perlin_cfg is None:
        return height
    noise_cfg = cfg.perlin_cfg
    noise_cfg.size, noise_cfg.horizontal_scale = cfg.size, cfg.horizontal_scale
    noise_cfg.vertical_scale, noise_cfg.slope_threshold = cfg.vertical_scale, cfg.slope_threshold
    return height + generate_perlin_noise(difficulty, noise_cfg)


@generate_wall
@height_field_to_mesh
def perlin_plane_terrain(difficulty, cfg):
    return generate_perlin_noise(difficulty, cfg)


@generate_wall
@height_field_to_mesh
def perlin_pyramid_sloped_terrain(difficulty, cfg):
    slope = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    slope *= -1 if cfg.inverted else 1
    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    cx, cy = nx // 2, ny // 2
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), sparse=True)
    x = ((cx - np.abs(cx - x)) / cx).reshape(nx, 1)
    y = ((cy - np.abs(cy - y)) / cy).reshape(1, ny)
    height = int(slope * cfg.size[0] / 2 / cfg.vertical_scale) * x * y
    platform = int(cfg.platform_width / cfg.horizontal_scale / 2)
    z_platform = height[nx // 2 - platform, ny // 2 - platform]
    height = np.clip(height, min(0, z_platform), max(0, z_platform))
    return np.rint(add_noise(height, difficulty, cfg)).astype(np.int16)


@generate_wall
@height_field_to_mesh
def perlin_pyramid_stairs_terrain(difficulty, cfg):
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    if cfg.inverted:
        step_height *= -1
    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    step_width = round(cfg.step_width / cfg.horizontal_scale)
    step_height = round(step_height / cfg.vertical_scale)
    platform = round(cfg.platform_width / cfg.horizontal_scale)
    height = np.zeros((nx, ny))
    current, x0, y0, x1, y1 = 0, 0, 0, nx, ny
    while x1 - x0 > platform and y1 - y0 > platform:
        x0, y0, x1, y1 = x0 + step_width, y0 + step_width, x1 - step_width, y1 - step_width
        current += step_height
        height[x0:x1, y0:y1] = current
    return np.rint(add_noise(height, difficulty, cfg)).astype(np.int16)


@generate_wall
@height_field_to_mesh
def perlin_platforms_terrain(difficulty, cfg):
    """Generate alternating raised and flat concentric square rings."""
    min_height, max_height = cfg.platform_height_range
    if min_height < 0.0 or max_height < min_height:
        raise ValueError(f"platform_height_range must be non-negative and increasing, got {cfg.platform_height_range}.")
    if cfg.band_width_range is not None:
        min_band, max_band = cfg.band_width_range
        if min_band <= 0.0 or max_band < min_band:
            raise ValueError(f"band_width_range must be positive and increasing, got {cfg.band_width_range}.")
        band_width = min_band + difficulty * (max_band - min_band)
    else:
        band_width = cfg.band_width
        if band_width <= 0.0:
            raise ValueError(f"band_width must be positive, got {band_width}.")

    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    gap_width = band_width if cfg.gap_width is None else cfg.gap_width
    if cfg.gap_width is None:
        band_pixels = round(band_width / cfg.horizontal_scale)
        gap_pixels = band_pixels
    else:
        band_pixels = max(round(band_width / cfg.horizontal_scale) + 1, 2)
        gap_pixels = max(round(gap_width / cfg.horizontal_scale) - 1, 1)
    center_pixels = round(cfg.platform_width / cfg.horizontal_scale)
    border_pixels = round(cfg.border_width / cfg.horizontal_scale)
    if band_pixels < 1 or gap_pixels < 1:
        raise ValueError("band_width and gap_width must be at least one horizontal grid cell.")
    if center_pixels < 1:
        raise ValueError("platform_width must be at least one horizontal grid cell.")
    if border_pixels < 0:
        raise ValueError("border_width must be non-negative.")
    if center_pixels + 2 * border_pixels >= min(nx, ny):
        raise ValueError("platform_width and border_width leave no room for concentric rings.")

    height = min_height + difficulty * (max_height - min_height)
    height_pixels = round(height / cfg.vertical_scale)
    center_x, center_y = 0.5 * (nx - 1), 0.5 * (ny - 1)
    distance_x = np.maximum(np.abs(np.arange(nx, dtype=np.float64) - center_x) - 0.5 * center_pixels, 0.0)
    distance_y = np.maximum(np.abs(np.arange(ny, dtype=np.float64) - center_y) - 0.5 * center_pixels, 0.0)
    square_distance = np.maximum(distance_x[:, None], distance_y[None, :])
    outside_center = square_distance > 0.0
    period_pixels = band_pixels + gap_pixels
    phase = np.mod(square_distance, period_pixels)
    ring_start = square_distance - phase
    max_sq = 0.5 * (min(nx, ny) - 1) - border_pixels - 0.5 * center_pixels
    raised_ring = outside_center & (phase < band_pixels) & (ring_start + band_pixels <= max_sq + 1.0e-6)
    interior = np.ones((nx, ny), dtype=bool)
    if border_pixels > 0:
        interior[:border_pixels, :] = False
        interior[-border_pixels:, :] = False
        interior[:, :border_pixels] = False
        interior[:, -border_pixels:] = False
    height = np.zeros((nx, ny), dtype=np.float64)
    height[raised_ring & interior] = height_pixels
    return np.rint(add_noise(height, difficulty, cfg)).astype(np.int16)


@generate_wall
@height_field_to_mesh
def perlin_square_gap_terrain(difficulty, cfg):
    gap = cfg.gap_distance_range[0] + difficulty * (cfg.gap_distance_range[1] - cfg.gap_distance_range[0])
    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    platform = round(cfg.platform_width / cfg.horizontal_scale)
    height = np.zeros((nx, ny))
    px0, py0 = (nx - platform) // 2, (ny - platform) // 2
    px1, py1 = px0 + platform, py0 + platform
    gap_px = round(gap / cfg.horizontal_scale)
    sx, ex, sy, ey = max(0, px0 - gap_px), min(nx, px1 + gap_px), max(0, py0 - gap_px), min(ny, py1 + gap_px)
    value = -round(np.random.uniform(*cfg.gap_depth) / cfg.vertical_scale)
    height[sx:ex, sy:sy + gap_px] = value
    height[sx:ex, max(sy, ey - gap_px):ey] = value
    height[sx:sx + gap_px, sy:ey] = value
    height[max(sx, ex - gap_px):ex, sy:ey] = value
    return np.rint(add_noise(height, difficulty, cfg)).astype(np.int16)


@configclass
class PerlinPlaneTerrainCfg(HfTerrainBaseCfg, WallTerrainCfgMixin):
    function: Callable = perlin_plane_terrain
    noise_scale: float | list[float] = 0.05
    noise_frequency: int = 20
    fractal_octaves: int = 2
    fractal_lacunarity: float = 2.0
    fractal_gain: float = 0.25
    centering: bool = False


@configclass
class PerlinPyramidSlopedTerrainCfg(HfInvertedPyramidSlopedTerrainCfg, WallTerrainCfgMixin):
    function: Callable = perlin_pyramid_sloped_terrain
    perlin_cfg: PerlinPlaneTerrainCfg | None = None


@configclass
class PerlinInvertedPyramidSlopedTerrainCfg(PerlinPyramidSlopedTerrainCfg):
    function: Callable = perlin_pyramid_sloped_terrain


@configclass
class PerlinPyramidStairsTerrainCfg(HfPyramidStairsTerrainCfg, WallTerrainCfgMixin):
    function: Callable = perlin_pyramid_stairs_terrain
    perlin_cfg: PerlinPlaneTerrainCfg | None = None


@configclass
class PerlinInvertedPyramidStairsTerrainCfg(HfInvertedPyramidStairsTerrainCfg, WallTerrainCfgMixin):
    function: Callable = perlin_pyramid_stairs_terrain
    perlin_cfg: PerlinPlaneTerrainCfg | None = None


@configclass
class PerlinPlatformsTerrainCfg(HfTerrainBaseCfg, WallTerrainCfgMixin):
    function: Callable = perlin_platforms_terrain
    platform_height_range: tuple[float, float] = (0.05, 0.4)
    band_width: float = 0.5
    band_width_range: tuple[float, float] | None = None
    gap_width: float | None = None
    platform_width: float = 2.0
    border_width: float = 0.5
    perlin_cfg: PerlinPlaneTerrainCfg | None = None


@configclass
class PerlinSquareGapTerrainCfg(HfTerrainBaseCfg, WallTerrainCfgMixin):
    function: Callable = perlin_square_gap_terrain
    gap_distance_range: tuple[float, float] = (0.1, 0.5)
    gap_depth: tuple[float, float] = (0.2, 0.5)
    platform_width: float = 1.5
    border_width: float = 0.0
    perlin_cfg: PerlinPlaneTerrainCfg | None = None

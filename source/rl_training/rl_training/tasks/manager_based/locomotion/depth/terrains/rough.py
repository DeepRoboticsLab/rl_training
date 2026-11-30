# Copyright (c) 2025 Deep Robotics

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
from isaaclab.terrains import FlatPatchSamplingCfg

from .height_field import (
    PerlinInvertedPyramidSlopedTerrainCfg,
    PerlinInvertedPyramidStairsTerrainCfg,
    PerlinPlaneTerrainCfg,
    PerlinPlatformsTerrainCfg,
    PerlinPyramidStairsTerrainCfg,
    PerlinSquareGapTerrainCfg,
)
from .terrain import FiledTerrainGeneratorCfg


def patches(edge=False):
    kwargs = {"x_range": (3.7, 3.7), "y_range": (-3.0, 3.0)} if edge else {}
    return {"target": FlatPatchSamplingCfg(
        num_patches=50, patch_radius=[0.05, 0.10, 0.15, 0.20], max_height_diff=0.05, **kwargs
    )}


def perlin(scale=0.03):
    return PerlinPlaneTerrainCfg(
        noise_scale=scale, noise_frequency=20, fractal_octaves=2,
        fractal_lacunarity=2.0, fractal_gain=0.25, centering=True,
    )


def plane():
    return PerlinPlaneTerrainCfg(
        proportion=0.05, noise_scale=[0.0, 0.1], noise_frequency=20,
        fractal_octaves=2, fractal_lacunarity=2.0, fractal_gain=0.25, centering=True,
        wall_prob=[0.3] * 4, wall_height=5.0, wall_thickness=0.05, flat_patch_sampling=patches(),
    )


def stairs(inverted=False):
    cls = PerlinInvertedPyramidStairsTerrainCfg if inverted else PerlinPyramidStairsTerrainCfg
    step_width_min = 0.38
    step_width_max = 0.42
    step_width = np.random.uniform(step_width_min, step_width_max)
    return cls(
        proportion=0.1, step_height_range=(0.05, 0.25), step_width=step_width,
        platform_width=2.0, border_width=0.5, wall_prob=[0.3] * 4,
        wall_height=5.0, wall_thickness=0.05, perlin_cfg=perlin(), flat_patch_sampling=patches(edge=True),
    )


ROUGH_TERRAINS_CFG = FiledTerrainGeneratorCfg(
    seed=0, size=(8.0, 8.0), border_width=3, num_rows=10, num_cols=20,
    horizontal_scale=0.05, vertical_scale=0.005, slope_threshold=1.0,
    preserve_heightfield_samples=True, use_cache=False, curriculum=True, one_col_per_subterrain=True,
    sub_terrains={
        "perlin_rough_x": plane(),
        "perlin_rough_y": plane(),
        "perlin_rough_z": plane(),
        "square_gaps": PerlinSquareGapTerrainCfg(
            proportion=0.1, gap_distance_range=(0.1, 0.35), gap_depth=(0.2, 0.6),
            platform_width=2.0, border_width=1.0, wall_prob=[0.3] * 4,
            wall_height=5.0, wall_thickness=0.05, flat_patch_sampling=patches(edge=True),
        ),
        "pyramid_stairs": stairs(),
        "pyramid_stairs_inv": stairs(True),
        "platforms": PerlinPlatformsTerrainCfg(
            proportion=0.1, platform_height_range=(0.05, 0.3), band_width=0.6,
            platform_width=2.0, border_width=0.5, wall_prob=[0.3] * 4,
            wall_height=5.0, wall_thickness=0.05, flat_patch_sampling=patches(edge=True),
        ),
        "hf_pyramid_slope_inv": PerlinInvertedPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.2), platform_width=2.0, border_width=0.5,
            wall_prob=[0.3] * 4, wall_height=5.0, wall_thickness=0.05,
            perlin_cfg=perlin(), flat_patch_sampling=patches(),
        ),
    },
)

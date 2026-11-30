# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Depth-image transforms used by the parkour camera, in pipeline order."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Callable

import torch
import torch.nn.functional as F
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseCfg
from torchvision.transforms import GaussianBlur


class ImageNoiseModel:
    def __init__(self, cfg, num_envs: int = 1, device: str | torch.device = "cpu"):
        self.cfg, self.num_envs, self.device = cfg, num_envs, device

    def __call__(self, data: torch.Tensor, cfg, env_ids) -> torch.Tensor:
        return data

    def reset(self, env_ids=None):
        pass


@configclass
class ImageNoiseCfg(NoiseCfg):
    func: Callable | type[ImageNoiseModel] = ImageNoiseModel
    device: str | torch.device = "cpu"


def scale_randomization_noise(data: torch.Tensor, cfg: ScaleRandomizationNoiseCfg, env_ids) -> torch.Tensor:
    if random.random() > cfg.apply_probability:
        return data
    scales = torch.empty((data.shape[0], 1, 1, 1), device=data.device).uniform_(cfg.scale_min, cfg.scale_max)
    return data * scales


def stereo_fusion_noise(data: torch.Tensor, cfg: StereoFusionNoiseCfg, env_ids) -> torch.Tensor:
    if random.random() > cfg.apply_probability:
        return data
    depth = data.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
    grad_x = torch.abs(depth[:, :, :, 1:] - depth[:, :, :, :-1])
    grad_y = torch.abs(depth[:, :, 1:, :] - depth[:, :, :-1, :])
    grad = torch.zeros_like(depth)
    grad[:, :, :, 1:] += grad_x
    grad[:, :, :, :-1] += grad_x
    grad[:, :, 1:, :] += grad_y
    grad[:, :, :-1, :] += grad_y
    mean = F.avg_pool2d(depth, 3, stride=1, padding=1)
    variance = F.avg_pool2d((depth - mean) ** 2, 3, stride=1, padding=1)
    holes = ((grad > cfg.disparity_grad_threshold) | (variance < cfg.texture_var_threshold)) & (
        torch.rand_like(depth) < cfg.hole_probability
    )
    if cfg.hole_kernel_size > 1:
        holes = F.max_pool2d(holes.float(), cfg.hole_kernel_size, 1, cfg.hole_kernel_size // 2) > 0
    output = data.clone()
    output[holes.permute(0, 2, 3, 1).expand_as(output)] = cfg.hole_value
    return output


def random_conv_noise(data: torch.Tensor, cfg: RandomConvNoiseCfg, env_ids) -> torch.Tensor:
    if random.random() > cfg.apply_probability:
        return data
    image = data.permute(0, 3, 1, 2)
    channels = image.shape[1]
    kernel = torch.randn((1, 1, 3, 3), device=image.device) * cfg.kernel_std
    kernel[:, :, 1, 1] += cfg.center_weight
    kernel = kernel / kernel.abs().sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    output = F.conv2d(image, kernel.repeat(channels, 1, 1, 1), padding=1, groups=channels)
    return output.permute(0, 2, 3, 1)


def perlin_noise(data: torch.Tensor, cfg: PerlinNoiseCfg, env_ids) -> torch.Tensor:
    if random.random() > cfg.apply_probability:
        return data
    n, h, w, _ = data.shape
    noise = torch.zeros((n, 1, h, w), device=data.device)
    frequency, amplitude = max(1.0, cfg.base_frequency), cfg.amplitude
    for _ in range(cfg.octaves):
        gh, gw = max(2, round(h / frequency)), max(2, round(w / frequency))
        octave = torch.randn((n, 1, gh, gw), device=data.device)
        noise += amplitude * F.interpolate(octave, size=(h, w), mode="bilinear", align_corners=False)
        frequency *= cfg.lacunarity
        amplitude *= cfg.persistence
    noise = noise / noise.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return data + cfg.noise_std * noise.permute(0, 2, 3, 1)


def pixel_failure_noise(data: torch.Tensor, cfg: PixelFailureNoiseCfg, env_ids) -> torch.Tensor:
    if random.random() > cfg.apply_probability:
        return data
    output = data.clone()
    random_map = torch.rand_like(output)
    dead = random_map < cfg.dead_pixel_prob
    saturated = (random_map >= cfg.dead_pixel_prob) & (
        random_map < cfg.dead_pixel_prob + cfg.saturated_pixel_prob
    )
    output[dead] = cfg.dead_value
    output[saturated] = cfg.saturated_value
    return output


def crop_and_resize(data: torch.Tensor, cfg: CropAndResizeCfg, env_ids) -> torch.Tensor:
    up, down, left, right = cfg.crop_region
    output = data[:, up : data.shape[1] - down, left : data.shape[2] - right, :]
    if cfg.resize_shape is not None:
        output = F.interpolate(
            output.permute(0, 3, 1, 2), size=cfg.resize_shape, mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1)
    return output


def gaussian_blur_noise(data: torch.Tensor, cfg: GaussianBlurNoiseCfg, env_ids) -> torch.Tensor:
    output = GaussianBlur(kernel_size=cfg.kernel_size, sigma=cfg.sigma)(data.permute(0, 3, 1, 2))
    return output.permute(0, 2, 3, 1)


def range_based_gaussian_noise(data: torch.Tensor, cfg: RangeBasedGaussianNoiseCfg, env_ids) -> torch.Tensor:
    """Add Gaussian noise only where the original metric depth lies inside the configured range."""
    apply_mask = torch.ones_like(data, dtype=torch.bool)
    if cfg.min_value is not None:
        apply_mask &= data >= cfg.min_value
    if cfg.max_value is not None:
        apply_mask &= data <= cfg.max_value
    return data + torch.randn_like(data) * cfg.noise_std * apply_mask


def depth_normalization(data: torch.Tensor, cfg: DepthNormalizationCfg, env_ids) -> torch.Tensor:
    minimum, maximum = cfg.depth_range
    output = data.clip(minimum, maximum)
    if cfg.normalize:
        output = (output - minimum) / (maximum - minimum)
        output = output * (cfg.output_range[1] - cfg.output_range[0]) + cfg.output_range[0]
    return output


@configclass
class ScaleRandomizationNoiseCfg(ImageNoiseCfg):
    func: Callable = scale_randomization_noise
    apply_probability: float = 1.0
    scale_min: float = 0.9
    scale_max: float = 1.1


@configclass
class StereoFusionNoiseCfg(ImageNoiseCfg):
    func: Callable = stereo_fusion_noise
    apply_probability: float = 0.5
    disparity_grad_threshold: float = 0.08
    texture_var_threshold: float = 0.0005
    hole_probability: float = 0.08
    hole_kernel_size: int = 3
    hole_value: float = 0.0


@configclass
class RandomConvNoiseCfg(ImageNoiseCfg):
    func: Callable = random_conv_noise
    apply_probability: float = 0.5
    kernel_std: float = 0.12
    center_weight: float = 1.0


@configclass
class PerlinNoiseCfg(ImageNoiseCfg):
    func: Callable = perlin_noise
    apply_probability: float = 0.5
    octaves: int = 4
    base_frequency: float = 8.0
    lacunarity: float = 2.0
    persistence: float = 0.5
    amplitude: float = 1.0
    noise_std: float = 0.02


@configclass
class PixelFailureNoiseCfg(ImageNoiseCfg):
    func: Callable = pixel_failure_noise
    apply_probability: float = 0.7
    dead_pixel_prob: float = 0.001
    saturated_pixel_prob: float = 0.001
    dead_value: float = 0.0
    saturated_value: float = 1.0


@configclass
class CropAndResizeCfg(ImageNoiseCfg):
    func: Callable = crop_and_resize
    crop_region: tuple[int, int, int, int] = (0, 0, 0, 0)
    resize_shape: tuple[int, int] | None = None


@configclass
class GaussianBlurNoiseCfg(ImageNoiseCfg):
    func: Callable = gaussian_blur_noise
    kernel_size: int = 3
    sigma: float = 1.0


@configclass
class RangeBasedGaussianNoiseCfg(ImageNoiseCfg):
    func: Callable = range_based_gaussian_noise
    min_value: float | None = None
    max_value: float | None = None
    noise_std: float = 1.0


@configclass
class DepthNormalizationCfg(ImageNoiseCfg):
    func: Callable = depth_normalization
    depth_range: tuple[float, float] = (0.0, 10.0)
    normalize: bool = True
    output_range: tuple[float, float] = (0.0, 1.0)

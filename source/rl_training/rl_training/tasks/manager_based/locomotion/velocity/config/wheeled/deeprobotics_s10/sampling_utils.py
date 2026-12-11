# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Pure-PyTorch stratified low-speed sampling helpers for S10."""

from __future__ import annotations

import math

import torch


def sample_stratified_single_axis_values(
    n: int,
    full_range: tuple[float, float],
    low_speed_fraction: float,
    low_speed_min: float,
    low_speed_max: float,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample single-axis commands with a log-uniform low-speed stratum.

    With probability ``low_speed_fraction``, draws a symmetric sign {-1, +1}
    and log-uniform magnitude in ``[low_speed_min, low_speed_max]`` so speeds
    around 0.03-0.15 (especially 0.05) receive dense, balanced coverage.
    Remaining samples come uniformly from ``full_range``.
    """
    if n <= 0:
        return torch.empty(0, dtype=torch.float32, device=device)

    low_min = max(float(low_speed_min), 1e-4)
    low_max = max(float(low_speed_max), low_min + 1e-4)
    frac = min(max(float(low_speed_fraction), 0.0), 1.0)

    u_sel = torch.rand(n, device=device)
    use_low = u_sel < frac

    out = torch.empty(n, dtype=torch.float32, device=device).uniform_(float(full_range[0]), float(full_range[1]))
    n_low = int(use_low.sum().item())
    if n_low > 0:
        log_min = math.log(low_min)
        log_max = math.log(low_max)
        mags = torch.exp(torch.empty(n_low, dtype=torch.float32, device=device).uniform_(log_min, log_max))
        signs = torch.where(
            torch.rand(n_low, device=device) < 0.5,
            torch.ones(n_low, dtype=torch.float32, device=device),
            -torch.ones(n_low, dtype=torch.float32, device=device),
        )
        out[use_low] = signs * mags
    return out

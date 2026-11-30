# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# SPDX-License-Identifier: BSD-3-Clause

"""Soft mixture-of-experts network head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.utils import resolve_nn_activation


class MoeLayer(nn.Module):
    """Mix expert MLP outputs with input-dependent softmax gate weights."""

    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        output_dim: int,
        *,
        activation: str = "elu",
        expert_hidden_dims: list[int] | None = None,
        gate_hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be positive.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.gate = self._build_mlp(input_dim, num_experts, gate_hidden_dims or [], activation)
        self.experts = nn.ModuleList(
            self._build_mlp(input_dim, output_dim, expert_hidden_dims or [], activation)
            for _ in range(num_experts)
        )

    @staticmethod
    def _build_mlp(input_dim: int, output_dim: int, hidden_dims: list[int], activation: str) -> nn.Sequential:
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(current_dim, hidden_dim), resolve_nn_activation(activation)))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        return nn.Sequential(*layers)

    def gate_scores(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.gate(x), dim=-1)

    @torch.no_grad()
    def gate_stats(self, x: torch.Tensor) -> dict[str, float]:
        scores = self.gate_scores(x)
        mean_weights = scores.mean(dim=0)
        entropy = -(scores * (scores + 1.0e-8).log()).sum(dim=-1).mean()
        stats = {f"expert_{i}": mean_weights[i].item() for i in range(self.num_experts)}
        stats["gate_entropy"] = entropy.item()
        stats["max_weight"] = scores.max(dim=-1).values.mean().item()
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.gate_scores(x)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        return torch.einsum("be,beo->bo", scores, expert_outputs)

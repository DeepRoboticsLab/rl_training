# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""ONNX warm-start, frozen factory teacher anchoring, and verified ONNX export utilities for S10.

This module is pure PyTorch + NumPy (zero IsaacLab / Isaac Sim import dependency) so it can be
used seamlessly during:
  1. Native IsaacLab 2.3.2 + RSL-RL 5.0.1 training (`Rough-Deeprobotics-S10-v0`).
  2. Offline checkpoint conversion (`init_s10_from_onnx.py`, `export_s10_onnx.py`).
  3. Local unit tests and optional fallback MuJoCo fine-tuning.
"""

from __future__ import annotations

import inspect
import math
import os
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Minimal protobuf fallback parser for ONNX GraphProto (zero external deps)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _parse_proto_fields(buf: bytes) -> dict[int, list[Any]]:
    pos = 0
    n = len(buf)
    fields: dict[int, list[Any]] = {}
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:
            val = buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")
        fields.setdefault(field_num, []).append(val)
    return fields


def _decode_tensor_proto_fallback(raw_tensor: bytes) -> tuple[str, np.ndarray]:
    tf = _parse_proto_fields(raw_tensor)
    name = tf.get(8, [b""])[0].decode("utf-8")
    dims: list[int] = []
    for item in tf.get(1, []):
        if isinstance(item, int):
            dims.append(item)
        else:
            p = 0
            while p < len(item):
                v, p = _read_varint(item, p)
                dims.append(v)
    data_type = tf.get(2, [1])[0]  # 1 = FLOAT, 11 = DOUBLE
    if data_type == 1:
        dtype = np.float32
        fmt_size = 4
    elif data_type == 11:
        dtype = np.float64
        fmt_size = 8
    else:
        raise ValueError(f"Unsupported ONNX initializer dtype={data_type} for tensor '{name}'")

    if 9 in tf and len(tf[9][0]) > 0:
        arr = np.frombuffer(tf[9][0], dtype=dtype).copy()
    elif 4 in tf:
        # float_data field (either repeated fixed32 or packed bytes)
        chunks: list[np.ndarray] = []
        for entry in tf[4]:
            if isinstance(entry, bytes):
                chunks.append(np.frombuffer(entry, dtype=np.float32))
        arr = np.concatenate(chunks).astype(dtype, copy=False) if chunks else np.empty((0,), dtype=dtype)
    elif 11 in tf:
        chunks = [np.frombuffer(entry, dtype=np.float64) for entry in tf[11] if isinstance(entry, bytes)]
        arr = np.concatenate(chunks).astype(dtype, copy=False) if chunks else np.empty((0,), dtype=dtype)
    else:
        expected = int(np.prod(dims)) if dims else 0
        if expected != 0:
            raise ValueError(f"ONNX initializer '{name}' has no raw_data/float_data (external data unsupported).")
        arr = np.empty((0,), dtype=dtype)

    if dims:
        arr = arr.reshape(tuple(dims))
    return name, arr.astype(np.float32, copy=False)


def _extract_mlp_weights_fallback(onnx_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    raw = Path(onnx_path).read_bytes()
    model = _parse_proto_fields(raw)
    if 7 not in model:
        raise ValueError(f"Invalid ONNX file (missing graph): {onnx_path}")
    graph = _parse_proto_fields(model[7][0])

    initializers: dict[str, np.ndarray] = {}
    for init_bytes in graph.get(5, []):
        name, arr = _decode_tensor_proto_fallback(init_bytes)
        initializers[name] = arr

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    pending_matmul_weight: np.ndarray | None = None

    for node_bytes in graph.get(1, []):
        nf = _parse_proto_fields(node_bytes)
        op_type = nf.get(4, [b""])[0].decode("utf-8")
        inputs = [x.decode("utf-8") for x in nf.get(1, [])]
        attrs: dict[str, Any] = {}
        for attr_bytes in nf.get(5, []):
            af = _parse_proto_fields(attr_bytes)
            aname = af.get(1, [b""])[0].decode("utf-8")
            if 3 in af:
                attrs[aname] = int(af[3][0])
            elif 2 in af:
                attrs[aname] = struct.unpack("<f", af[2][0])[0]

        if op_type == "Gemm":
            w = initializers[inputs[1]]
            b = initializers[inputs[2]] if len(inputs) > 2 and inputs[2] in initializers else np.zeros(
                w.shape[0] if attrs.get("transB", 0) else w.shape[1], dtype=np.float32
            )
            trans_b = int(attrs.get("transB", 0))
            w_linear = w if trans_b == 1 else w.T
            layers.append((np.ascontiguousarray(w_linear, dtype=np.float32), np.ascontiguousarray(b.reshape(-1), dtype=np.float32)))
        elif op_type == "MatMul":
            # Expect second input to be weight [in, out] -> transpose to [out, in]
            if len(inputs) >= 2 and inputs[1] in initializers:
                pending_matmul_weight = np.ascontiguousarray(initializers[inputs[1]].T, dtype=np.float32)
        elif op_type == "Add" and pending_matmul_weight is not None:
            bias_name = next((inp for inp in inputs if inp in initializers), None)
            if bias_name is not None:
                b = initializers[bias_name].reshape(-1).astype(np.float32)
                layers.append((pending_matmul_weight, np.ascontiguousarray(b)))
                pending_matmul_weight = None

    if pending_matmul_weight is not None:
        layers.append((pending_matmul_weight, np.zeros(pending_matmul_weight.shape[0], dtype=np.float32)))

    if not layers:
        raise ValueError(f"Could not extract any Linear/Gemm layers from ONNX: {onnx_path}")
    return layers


# ---------------------------------------------------------------------------
# ONNX MLP weight extraction & reconstruction
# ---------------------------------------------------------------------------

def extract_mlp_weights_from_onnx(onnx_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract ordered ``(weight, bias)`` pairs for an MLP from an ONNX model.

    Weights are always returned in PyTorch ``nn.Linear`` layout ``(out_features, in_features)``
    as contiguous ``float32`` arrays. Uses the ``onnx`` package if installed and falls back
    to a zero-dependency protobuf wire parser otherwise.
    """
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    try:
        import onnx
        from onnx import numpy_helper

        model = onnx.load(onnx_path)
        initializers = {
            init.name: numpy_helper.to_array(init).astype(np.float32, copy=False)
            for init in model.graph.initializer
        }

        layers: list[tuple[np.ndarray, np.ndarray]] = []
        pending_w: np.ndarray | None = None

        for node in model.graph.node:
            if node.op_type == "Gemm":
                attrs = {a.name: (a.i if a.type == onnx.AttributeProto.INT else a.f) for a in node.attribute}
                w = initializers[node.input[1]]
                trans_b = int(attrs.get("transB", 0))
                w_linear = w if trans_b == 1 else w.T
                if len(node.input) > 2 and node.input[2] in initializers:
                    b = initializers[node.input[2]].reshape(-1)
                else:
                    b = np.zeros(w_linear.shape[0], dtype=np.float32)
                layers.append((np.ascontiguousarray(w_linear, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)))
            elif node.op_type == "MatMul":
                if len(node.input) >= 2 and node.input[1] in initializers:
                    pending_w = np.ascontiguousarray(initializers[node.input[1]].T, dtype=np.float32)
            elif node.op_type == "Add" and pending_w is not None:
                bias_name = next((inp for inp in node.input if inp in initializers), None)
                if bias_name is not None:
                    b = initializers[bias_name].reshape(-1).astype(np.float32)
                    layers.append((pending_w, np.ascontiguousarray(b)))
                    pending_w = None

        if pending_w is not None:
            layers.append((pending_w, np.zeros(pending_w.shape[0], dtype=np.float32)))

        if not layers:
            raise ValueError(f"No Gemm/MatMul layers found in ONNX model: {onnx_path}")
        return layers
    except ImportError:
        return _extract_mlp_weights_fallback(onnx_path)


def build_elu_mlp_from_weights(
    weights: Sequence[tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]],
) -> nn.Sequential:
    """Build an ELU ``nn.Sequential`` MLP matching RSL-RL's layer layout (Linear at even indices)."""
    modules: list[nn.Module] = []
    num_layers = len(weights)
    for idx, (w, b) in enumerate(weights):
        w_t = torch.as_tensor(w, dtype=torch.float32)
        b_t = torch.as_tensor(b, dtype=torch.float32).reshape(-1)
        if w_t.ndim != 2 or w_t.shape[0] != b_t.shape[0]:
            raise ValueError(f"Layer {idx} shape mismatch: weight={tuple(w_t.shape)}, bias={tuple(b_t.shape)}")
        linear = nn.Linear(w_t.shape[1], w_t.shape[0])
        with torch.no_grad():
            linear.weight.copy_(w_t)
            linear.bias.copy_(b_t)
        modules.append(linear)
        if idx < num_layers - 1:
            modules.append(nn.ELU())
    return nn.Sequential(*modules)


def load_elu_mlp_from_onnx(onnx_path: str, device: str | torch.device = "cpu") -> nn.Sequential:
    """Load an ONNX ELU MLP directly into a PyTorch ``nn.Sequential`` module."""
    weights = extract_mlp_weights_from_onnx(onnx_path)
    mlp = build_elu_mlp_from_weights(weights).to(device)
    mlp.eval()
    return mlp


def verify_torch_vs_onnx(
    module: nn.Module,
    onnx_path: str,
    obs_dim: int = 57,
    num_samples: int = 32,
    atol: float = 1e-5,
    seed: int = 42,
) -> float:
    """Verify numerical parity between a PyTorch MLP and an ONNX file using ONNX Runtime.

    Returns the maximum absolute difference across ``num_samples`` diverse test observations
    (including neutral standing, 0.05 single-axis commands, nominal speeds, and random states).
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]

    rng = np.random.default_rng(seed)
    test_obs = np.zeros((num_samples, obs_dim), dtype=np.float32)
    # Structured physical probes in first 7 rows
    presets = [
        [0.0, 0.0, 0.0],
        [0.05, 0.0, 0.0],
        [0.0, 0.05, 0.0],
        [0.0, 0.0, 0.05],
        [0.5, 0.0, 0.0],
        [0.0, 0.4, 0.0],
        [0.0, 0.0, 0.5],
    ]
    for i, cmd in enumerate(presets[:num_samples]):
        if obs_dim >= 9:
            test_obs[i, 5] = -1.0
            test_obs[i, 6:9] = cmd
    if num_samples > len(presets):
        test_obs[len(presets) :] = rng.normal(0.0, 0.5, size=(num_samples - len(presets), obs_dim)).astype(np.float32)

    ort_outs = []
    for i in range(num_samples):
        y = sess.run([out.name], {inp.name: test_obs[i : i + 1]})[0]
        ort_outs.append(y[0])
    ort_arr = np.stack(ort_outs, axis=0)

    import copy

    # Evaluate an exact FP32 CPU copy of the module's live parameters so CUDA TF32
    # (enabled in IsaacLab train.py via allow_tf32=True) cannot cause false ~6e-3 diffs
    # while still verifying every bit of the loaded GPU/CPU parameter tensors.
    cpu_module = copy.deepcopy(module).to(device="cpu", dtype=torch.float32)
    cpu_module.eval()
    with torch.no_grad():
        pt_arr = cpu_module(torch.from_numpy(test_obs)).detach().cpu().numpy()

    max_diff = float(np.max(np.abs(pt_arr - ort_arr)))
    if not math.isfinite(max_diff) or max_diff >= atol:
        raise AssertionError(
            f"PyTorch vs ONNX parity check FAILED for {onnx_path}: max_abs_diff={max_diff:.3e} (limit {atol:.1e})"
        )
    return max_diff


# ---------------------------------------------------------------------------
# RSL-RL 5.0.1 actor loading & checkpoint construction
# ---------------------------------------------------------------------------

def _resolve_init_std_tensor(init_std: float | Sequence[float], action_dim: int, device: torch.device) -> torch.Tensor:
    if isinstance(init_std, (int, float)):
        return torch.full((action_dim,), float(init_std), dtype=torch.float32, device=device)
    vals = [float(v) for v in init_std]
    if len(vals) != action_dim:
        raise ValueError(f"init_std length ({len(vals)}) != action_dim ({action_dim})")
    return torch.tensor(vals, dtype=torch.float32, device=device)


def load_onnx_into_rsl_rl_actor(
    actor: nn.Module,
    onnx_path: str,
    init_std: float | Sequence[float] = 0.25,
    verify_ort: bool = True,
    atol: float = 1e-5,
) -> float:
    """Copy exact MLP weights from an ONNX file into an RSL-RL 5.x (or legacy) actor module.

    Supports:
      - RSL-RL v5.x ``MLPModel`` (``actor.mlp`` + ``actor.distribution.{log_std_param,std_param}``)
      - Legacy RSL-RL ``ActorCritic`` (``actor.actor`` + ``actor.{log_std,std}``)
      - Bare ``nn.Sequential`` MLP
    """
    weights = extract_mlp_weights_from_onnx(onnx_path)
    if hasattr(actor, "mlp") and isinstance(actor.mlp, nn.Sequential):
        target_mlp: nn.Sequential = actor.mlp
    elif hasattr(actor, "actor") and isinstance(actor.actor, nn.Sequential):
        target_mlp = actor.actor
    elif isinstance(actor, nn.Sequential):
        target_mlp = actor
    else:
        raise ValueError(f"Unsupported actor type for ONNX warm-start: {type(actor)}")

    linear_layers = [m for m in target_mlp if isinstance(m, nn.Linear)]
    if len(linear_layers) != len(weights):
        raise ValueError(
            f"Actor Linear layer count ({len(linear_layers)}) != ONNX layer count ({len(weights)})"
        )

    device = linear_layers[0].weight.device
    with torch.no_grad():
        for idx, (layer, (w, b)) in enumerate(zip(linear_layers, weights)):
            w_t = torch.from_numpy(w).to(device=device, dtype=layer.weight.dtype)
            b_t = torch.from_numpy(b).to(device=device, dtype=layer.bias.dtype)
            if tuple(layer.weight.shape) != tuple(w_t.shape) or tuple(layer.bias.shape) != tuple(b_t.shape):
                raise ValueError(
                    f"Layer {idx} shape mismatch: actor=({tuple(layer.weight.shape)}, {tuple(layer.bias.shape)}) "
                    f"vs onnx=({tuple(w_t.shape)}, {tuple(b_t.shape)})"
                )
            layer.weight.copy_(w_t)
            layer.bias.copy_(b_t)

        action_dim = linear_layers[-1].out_features
        std_tensor = _resolve_init_std_tensor(init_std, action_dim, device)

        # Reset distribution std conservatively so factory gait is never shredded at iter 0
        dist = getattr(actor, "distribution", None)
        if dist is not None:
            if hasattr(dist, "log_std_param") and dist.log_std_param is not None:
                dist.log_std_param.copy_(torch.log(torch.clamp(std_tensor, min=1e-4)))
            elif hasattr(dist, "std_param") and dist.std_param is not None:
                dist.std_param.copy_(torch.clamp(std_tensor, min=1e-4))
        elif hasattr(actor, "log_std") and isinstance(actor.log_std, nn.Parameter):
            actor.log_std.copy_(torch.log(torch.clamp(std_tensor, min=1e-4)))
        elif hasattr(actor, "std") and isinstance(actor.std, nn.Parameter):
            actor.std.copy_(torch.clamp(std_tensor, min=1e-4))

    max_diff = 0.0
    if verify_ort:
        obs_dim = linear_layers[0].in_features
        max_diff = verify_torch_vs_onnx(target_mlp, onnx_path, obs_dim=obs_dim, atol=atol)
    return max_diff


def build_rsl_rl_actor_state_dict_from_onnx(
    onnx_path: str,
    init_std: float | Sequence[float] = 0.25,
    std_type: str = "log",
) -> dict[str, torch.Tensor]:
    """Construct an exact RSL-RL 5.0.1 ``actor_state_dict`` from an ONNX policy file."""
    weights = extract_mlp_weights_from_onnx(onnx_path)
    state_dict: dict[str, torch.Tensor] = {}
    for layer_idx, (w, b) in enumerate(weights):
        seq_idx = layer_idx * 2
        state_dict[f"mlp.{seq_idx}.weight"] = torch.from_numpy(w.copy())
        state_dict[f"mlp.{seq_idx}.bias"] = torch.from_numpy(b.copy())
    action_dim = int(weights[-1][0].shape[0])
    std_tensor = _resolve_init_std_tensor(init_std, action_dim, torch.device("cpu"))
    if std_type == "log":
        state_dict["distribution.log_std_param"] = torch.log(torch.clamp(std_tensor, min=1e-4))
    elif std_type == "scalar":
        state_dict["distribution.std_param"] = torch.clamp(std_tensor, min=1e-4)
    else:
        raise ValueError(f"Unsupported std_type: {std_type}")
    return state_dict


# ---------------------------------------------------------------------------
# Frozen Factory Teacher with smooth command + obstacle terrain gating
# ---------------------------------------------------------------------------

def smoothstep(x: torch.Tensor, edge0: float, edge1: float) -> torch.Tensor:
    """C1-smooth Hermite ramp from 0.0 (x <= edge0) to 1.0 (x >= edge1)."""
    span = max(float(edge1 - edge0), 1e-6)
    t = torch.clamp((x - float(edge0)) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class FrozenFactoryTeacher(nn.Module):
    """Frozen official factory S10 MLP for axis-aware command- and terrain-gated action anchoring.

    Axis-aware gating matches the verified physical response envelope of the official S10
    factory policy (measured in 1000 Hz MuJoCo):
      - Low-speed & deadzone band (|vx| <= 0.35, |vy| <= 0.42, |wz| <= 0.64) on flat terrain:
        ``alpha = 0.0`` so PPO has full unconstrained freedom to master 0.05 X/Y/Yaw tracking,
        monotonicity across 0.03..0.40, zero yaw coupling, and stiction robustness without
        being pulled back toward Factory's deadzones (Factory is dead at -Y=-0.36 and +Yaw=+0.50).
      - High-speed band (|vx| >= 0.50, |vy| >= 0.52, |wz| >= 0.80) or moving obstacle terrain
        (stairs, 12 cm discrete boxes, 15/25 deg slopes via height_scan span with ||cmd|| > 0.25):
        ``alpha -> 1.0`` with a hinge deadzone (``anchor_mse_hinge``), preserving nominal speed
        calibration, obstacle traversal capability, gait aesthetics, and 16-joint thermal balance.
    """

    def __init__(
        self,
        onnx_path: str,
        device: str | torch.device = "cpu",
        cmd_x_low: float = 0.35,
        cmd_x_high: float = 0.50,
        cmd_y_low: float = 0.42,
        cmd_y_high: float = 0.52,
        cmd_w_low: float = 0.64,
        cmd_w_high: float = 0.80,
        terrain_low: float = 0.09,
        terrain_high: float = 0.17,
        zero_cmd_threshold: float = 0.015,
        zero_cmd_anchor: float = 0.0,
        low_speed_terrain_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.onnx_path = str(onnx_path)
        self.mlp = load_elu_mlp_from_onnx(self.onnx_path, device=device)
        for p in self.mlp.parameters():
            p.requires_grad_(False)
        self.mlp.eval()

        self.cmd_x_low = float(cmd_x_low)
        self.cmd_x_high = float(cmd_x_high)
        self.cmd_y_low = float(cmd_y_low)
        self.cmd_y_high = float(cmd_y_high)
        self.cmd_w_low = float(cmd_w_low)
        self.cmd_w_high = float(cmd_w_high)
        self.terrain_low = float(terrain_low)
        self.terrain_high = float(terrain_high)
        self.zero_cmd_threshold = float(zero_cmd_threshold)
        self.zero_cmd_anchor = float(zero_cmd_anchor)
        self.low_speed_terrain_scale = float(low_speed_terrain_scale)

    def train(self, mode: bool = True) -> "FrozenFactoryTeacher":
        # Always stay in eval mode with frozen parameters
        super().train(False)
        self.mlp.eval()
        return self

    @torch.no_grad()
    def predict(self, obs_policy: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs_policy)

    def compute_anchor_weight(
        self,
        cmd: torch.Tensor,
        terrain_roughness: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-sample axis-aware anchor weight ``alpha`` in ``[0, 1]``."""
        abs_x = torch.abs(cmd[:, 0])
        abs_y = torch.abs(cmd[:, 1])
        abs_w = torch.abs(cmd[:, 2])
        cmd_mag = torch.maximum(torch.linalg.norm(cmd[:, :2], dim=-1), abs_w)

        alpha_x = smoothstep(abs_x, self.cmd_x_low, self.cmd_x_high)
        alpha_y = smoothstep(abs_y, self.cmd_y_low, self.cmd_y_high)
        alpha_w = smoothstep(abs_w, self.cmd_w_low, self.cmd_w_high)
        alpha = torch.maximum(torch.maximum(alpha_x, alpha_y), alpha_w)

        if terrain_roughness is not None:
            t_gate = smoothstep(terrain_roughness, self.terrain_low, self.terrain_high)
            # Obstacle anchor strictly on fast forward/backward X traversal (|vx| >= 0.55) over
            # steep stairs/boxes (h_span > 0.10..0.18m) — NEVER leaks onto pure Y or pure Yaw!
            moving_obstacle = abs_x >= 0.60
            alpha = torch.where(moving_obstacle, torch.maximum(alpha, t_gate), alpha)
            if self.low_speed_terrain_scale > 0.0:
                moving_low = (cmd_mag >= self.zero_cmd_threshold) & (~moving_obstacle)
                alpha = torch.where(
                    moving_low,
                    torch.maximum(alpha, self.low_speed_terrain_scale * t_gate),
                    alpha,
                )

        if self.zero_cmd_anchor > 0.0:
            is_zero = cmd_mag < self.zero_cmd_threshold
            alpha = torch.where(is_zero, torch.full_like(alpha, self.zero_cmd_anchor), alpha)

        return alpha

    @staticmethod
    def extract_terrain_roughness_from_critic_obs(
        critic_obs: torch.Tensor | None,
        height_scan_start_idx: int = 60,
    ) -> torch.Tensor | None:
        """Extract local terrain elevation span (max - min) from critic's height_scan slice."""
        if critic_obs is None or critic_obs.ndim != 2 or critic_obs.shape[-1] <= height_scan_start_idx + 4:
            return None
        hscan = critic_obs[:, height_scan_start_idx:]
        return torch.amax(hscan, dim=-1) - torch.amin(hscan, dim=-1)

    def compute_anchor_loss(
        self,
        obs_policy: torch.Tensor,
        pred_actions: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        terrain_roughness: torch.Tensor | None = None,
        leg_weight: float = 1.0,
        wheel_weight: float = 1.25,
        anchor_mse_hinge: float = 0.025,
        obstacle_anchor_boost: float = 1.0,
        obstacle_anchor_hinge: float = 0.015,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute two-tier hinged deterministic MSE anchor loss toward the frozen factory policy.

        Tier 1 (flat high-speed states): applies hinge ``relu(per_sample_sq - anchor_mse_hinge)``
        so nominal speeds stay calibrated without dragging shared MLP weights on low-speed/zero-cmd.
        Tier 2 (steep forward obstacle climbing, ``h_span > 0.10..0.18m`` & ``|vx| >= 0.55``):
        strictly zero on ALL pure Y (0..0.44), pure Yaw (0..0.62), and zero-cmd states, applying
        hinged MSE ``relu(per_sample_sq - obstacle_anchor_hinge)`` scaled by ``obstacle_anchor_boost``.
        """
        with torch.no_grad():
            teacher_actions = self.mlp(obs_policy)
            cmd = obs_policy[:, 6:9]
            if terrain_roughness is None and critic_obs is not None:
                terrain_roughness = self.extract_terrain_roughness_from_critic_obs(critic_obs)

            abs_x = torch.abs(cmd[:, 0])
            abs_y = torch.abs(cmd[:, 1])
            abs_w = torch.abs(cmd[:, 2])
            cmd_mag = torch.maximum(torch.linalg.norm(cmd[:, :2], dim=-1), abs_w)
            alpha_cmd = torch.maximum(
                torch.maximum(
                    smoothstep(abs_x, self.cmd_x_low, self.cmd_x_high),
                    smoothstep(abs_y, self.cmd_y_low, self.cmd_y_high),
                ),
                smoothstep(abs_w, self.cmd_w_low, self.cmd_w_high),
            )
            if self.zero_cmd_anchor > 0.0:
                is_zero = cmd_mag < self.zero_cmd_threshold
                alpha_cmd = torch.where(is_zero, torch.full_like(alpha_cmd, self.zero_cmd_anchor), alpha_cmd)

            if terrain_roughness is not None:
                t_gate = smoothstep(terrain_roughness, self.terrain_low, self.terrain_high)
                # Strictly fast forward/backward X obstacle climbing (|vx| >= 0.55) so dead Factory
                # Y (0.26..0.44) and Yaw (0.26..0.62) NEVER receive obstacle anchor pull!
                moving_obstacle = (abs_x >= 0.60).float()
                alpha_obs = t_gate * moving_obstacle
                alpha_flat = alpha_cmd * (1.0 - alpha_obs)
            else:
                alpha_obs = torch.zeros_like(alpha_cmd)
                alpha_flat = alpha_cmd

        diff_sq = (pred_actions - teacher_actions).pow(2)
        if diff_sq.shape[-1] == 16 and (leg_weight != 1.0 or wheel_weight != 1.0):
            joint_w = torch.empty(16, device=diff_sq.device, dtype=diff_sq.dtype)
            joint_w[:12] = float(leg_weight)
            joint_w[12:] = float(wheel_weight)
            per_sample_sq = torch.sum(diff_sq * joint_w, dim=-1)
        else:
            per_sample_sq = torch.sum(diff_sq, dim=-1)

        if float(anchor_mse_hinge) > 0.0:
            hinged_flat_sq = torch.relu(per_sample_sq - float(anchor_mse_hinge))
        else:
            hinged_flat_sq = per_sample_sq

        if float(obstacle_anchor_hinge) > 0.0:
            hinged_obs_sq = torch.relu(per_sample_sq - float(obstacle_anchor_hinge))
        else:
            hinged_obs_sq = per_sample_sq

        denom_flat = torch.clamp(torch.sum(alpha_flat), min=0.25 * float(alpha_flat.numel()))
        flat_loss = torch.sum(alpha_flat * hinged_flat_sq) / denom_flat

        if float(obstacle_anchor_boost) > 0.0 and bool((alpha_obs > 0.0).any()):
            denom_obs = torch.clamp(torch.sum(alpha_obs), min=0.10 * float(alpha_obs.numel()))
            obs_loss = torch.sum(alpha_obs * hinged_obs_sq) / denom_obs
        else:
            obs_loss = pred_actions.sum() * 0.0

        loss = flat_loss + float(obstacle_anchor_boost) * obs_loss

        with torch.no_grad():
            alpha_any = torch.maximum(alpha_flat, alpha_obs)
            high_mask = alpha_any >= 0.5
            high_mse = (per_sample_sq[high_mask] / max(diff_sq.shape[-1], 1)).mean().item() if high_mask.any() else 0.0
            obs_mask = alpha_obs >= 0.5
            obs_mse = (per_sample_sq[obs_mask] / max(diff_sq.shape[-1], 1)).mean().item() if obs_mask.any() else 0.0
            metrics = {
                "anchor_alpha_mean": float(alpha_any.mean().item()),
                "anchor_mse_high": float(high_mse),
                "anchor_mse_obs": float(obs_mse),
            }
        return loss, metrics

    def compute_stuck_stepping_seed_loss(
        self,
        obs_policy: torch.Tensor,
        pred_actions: torch.Tensor,
        critic_obs: torch.Tensor | None,
        y_min: float = 0.032,
        y_max: float = 0.38,
        y_seed_pos: float = 0.36,
        y_seed_neg: float = 0.45,
        w_min: float = 0.032,
        w_max: float = 0.55,
        w_seed_pos: float = 0.55,
        w_seed_neg: float = 0.46,
        ortho_max: float = 0.02,
        stuck_vel_low: float = 0.01,
        stuck_vel_high: float = 0.032,
        stuck_vel_high_w: float = 0.030,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stuck-only asymmetric Factory-matched leg stepping seed for pure low-Y and low-Yaw.

        Uses Factory's verified symmetric-output command targets (+0.36 / -0.42 on Y to compensate
        S10's +5.73 cm left COM offset, and gentle +0.48 / -0.42 on Yaw shutting off by 0.025 rad/s
        so Yaw never triggers a 6x overspeed burst). Annealed strictly to 0.0.
        """
        zero_loss = pred_actions.sum() * 0.0
        if critic_obs is None or critic_obs.ndim != 2 or critic_obs.shape[-1] < 6:
            return zero_loss, {"seed_active_frac": 0.0}

        with torch.no_grad():
            cmd = obs_policy[:, 6:9]
            abs_x = torch.abs(cmd[:, 0])
            abs_y = torch.abs(cmd[:, 1])
            abs_w = torch.abs(cmd[:, 2])
            lin_xy_norm = torch.linalg.norm(cmd[:, :2], dim=-1)

            is_low_y = (abs_y >= float(y_min)) & (abs_y <= float(y_max)) & (abs_x < float(ortho_max)) & (abs_w < float(ortho_max))
            is_low_w = (abs_w >= float(w_min)) & (abs_w <= float(w_max)) & (lin_xy_norm < float(ortho_max))

            # CriticCfg scales base_lin_vel (0:3) and base_ang_vel (3:6) by 1.0 with zero noise
            vy_signed = critic_obs[:, 1] * torch.sign(cmd[:, 1])
            wz_signed = critic_obs[:, 5] * torch.sign(cmd[:, 2])

            w_y = is_low_y.float() * (1.0 - smoothstep(vy_signed, stuck_vel_low, stuck_vel_high))
            w_w = is_low_w.float() * (1.0 - smoothstep(wz_signed, stuck_vel_low, stuck_vel_high_w))
            w_seed = torch.maximum(w_y, w_w)

            active_sum = float(w_seed.sum().item())
            if active_sum < 1e-6:
                return zero_loss, {"seed_active_frac": 0.0}

            y_target = torch.where(
                cmd[:, 1] >= 0.0,
                torch.full_like(cmd[:, 1], float(y_seed_pos)),
                torch.full_like(cmd[:, 1], -float(y_seed_neg)),
            )
            w_target = torch.where(
                cmd[:, 2] >= 0.0,
                torch.full_like(cmd[:, 2], float(w_seed_pos)),
                torch.full_like(cmd[:, 2], -float(w_seed_neg)),
            )

            obs_seed = obs_policy.clone()
            obs_seed[:, 6] = torch.where(is_low_y | is_low_w, torch.zeros_like(obs_seed[:, 6]), obs_seed[:, 6])
            obs_seed[:, 7] = torch.where(is_low_y, y_target, obs_seed[:, 7])
            obs_seed[:, 7] = torch.where(is_low_w, torch.zeros_like(obs_seed[:, 7]), obs_seed[:, 7])
            obs_seed[:, 8] = torch.where(is_low_w, w_target, obs_seed[:, 8])
            obs_seed[:, 8] = torch.where(is_low_y, torch.zeros_like(obs_seed[:, 8]), obs_seed[:, 8])
            seed_actions = self.mlp(obs_seed)

        # Leg-only ([:12]) MSE so wheel standstill & zero-cmd braking stay completely untouched.
        # Floor at 2% of batch (min 1.0) so stuck +-0.05 envs keep full gradient once 0.25 breaks out!
        leg_dim = min(12, pred_actions.shape[-1])
        per_sample_leg_sq = torch.sum((pred_actions[:, :leg_dim] - seed_actions[:, :leg_dim]).pow(2), dim=-1)
        denom = torch.clamp(torch.sum(w_seed), min=max(1.0, 0.02 * float(w_seed.numel())))
        loss = torch.sum(w_seed * per_sample_leg_sq) / denom
        return loss, {"seed_active_frac": float((w_seed > 0.01).float().mean().item())}


# ---------------------------------------------------------------------------
# Verified Checkpoint -> ONNX Exporter (exact sdk_deploy 57->16 contract)
# ---------------------------------------------------------------------------

def extract_actor_mlp_from_checkpoint(checkpoint_path: str) -> tuple[nn.Sequential, int, int]:
    """Load an RSL-RL 5.x or legacy checkpoint and return ``(actor_mlp, obs_dim, action_dim)``."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "actor_state_dict" in ckpt:
        raw_sd = ckpt["actor_state_dict"]
        prefix = "mlp." if "mlp.0.weight" in raw_sd else ("actor." if "actor.0.weight" in raw_sd else "")
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw_sd = ckpt["model_state_dict"]
        prefix = "actor." if "actor.0.weight" in raw_sd else ("mlp." if "mlp.0.weight" in raw_sd else "")
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
        prefix = "mlp." if "mlp.0.weight" in raw_sd else ("actor." if "actor.0.weight" in raw_sd else "")
    else:
        raise ValueError(f"Unrecognized checkpoint object type: {type(ckpt)}")

    weights: list[tuple[torch.Tensor, torch.Tensor]] = []
    idx = 0
    while f"{prefix}{idx}.weight" in raw_sd:
        w = raw_sd[f"{prefix}{idx}.weight"].detach().cpu().float()
        b = raw_sd[f"{prefix}{idx}.bias"].detach().cpu().float()
        weights.append((w, b))
        idx += 2

    if not weights:
        raise KeyError(
            f"Could not find actor linear weights in {checkpoint_path}. "
            f"Available keys sample: {list(raw_sd.keys())[:10]}"
        )

    obs_dim = int(weights[0][0].shape[1])
    action_dim = int(weights[-1][0].shape[0])
    mlp = build_elu_mlp_from_weights(weights)
    mlp.eval()
    return mlp, obs_dim, action_dim


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _pb_float(field_num: int, val: float) -> bytes:
    return _encode_varint((field_num << 3) | 5) + struct.pack("<f", float(val))


def _pb_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    parts = [
        *(_pb_varint(1, int(d)) for d in arr_f32.shape),
        _pb_varint(2, 1),  # TensorProto.FLOAT = 1
        _pb_str(8, name),
        _pb_bytes(9, arr_f32.tobytes()),
    ]
    return b"".join(parts)


def _pb_value_info_f32(name: str, shape: Sequence[int]) -> bytes:
    dim_protos = b"".join(_pb_bytes(1, _pb_varint(1, int(d))) for d in shape)
    tensor_type = _pb_varint(1, 1) + _pb_bytes(2, dim_protos)  # elem_type=FLOAT(1), shape
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _pb_attr_int(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3, type=20 (INT=2)
    return _pb_str(1, name) + _pb_varint(3, int(val)) + _pb_varint(20, 2)


def _pb_attr_float(name: str, val: float) -> bytes:
    # AttributeProto: name=1, f=2, type=20 (FLOAT=1)
    return _pb_str(1, name) + _pb_float(2, float(val)) + _pb_varint(20, 1)


def _write_elu_mlp_onnx_fallback(
    mlp: nn.Sequential,
    out_path: str,
    opset_version: int = 17,
) -> None:
    """Emit a clean single-file ONNX Gemm+Elu graph directly in protobuf wire format.

    Produces a graph structurally identical to the official S10 policy.onnx (input 'obs' [1, obs_dim],
    output 'actions' [1, action_dim], Gemm(transB=1) + Elu(alpha=1.0)) without requiring the
    optional ``onnx`` or ``onnxscript`` pip packages.
    """
    linear_layers = [m for m in mlp if isinstance(m, nn.Linear)]
    if not linear_layers:
        raise ValueError("MLP contains no nn.Linear layers.")

    obs_dim = int(linear_layers[0].in_features)
    action_dim = int(linear_layers[-1].out_features)

    nodes: list[bytes] = []
    initializers: list[bytes] = []
    prev_tensor = "obs"

    for i, layer in enumerate(linear_layers):
        seq_idx = i * 2
        w_name = f"actor.{seq_idx}.weight"
        b_name = f"actor.{seq_idx}.bias"
        w_np = layer.weight.detach().cpu().numpy().astype(np.float32)
        b_np = layer.bias.detach().cpu().numpy().astype(np.float32)
        initializers.append(_pb_tensor_proto(w_name, w_np))
        initializers.append(_pb_tensor_proto(b_name, b_np))

        is_last = i == len(linear_layers) - 1
        gemm_out = "actions" if is_last else f"linear_{i}"
        gemm_node = b"".join([
            _pb_str(1, prev_tensor),
            _pb_str(1, w_name),
            _pb_str(1, b_name),
            _pb_str(2, gemm_out),
            _pb_str(3, f"Gemm_{i}"),
            _pb_str(4, "Gemm"),
            _pb_bytes(5, _pb_attr_float("alpha", 1.0)),
            _pb_bytes(5, _pb_attr_float("beta", 1.0)),
            _pb_bytes(5, _pb_attr_int("transA", 0)),
            _pb_bytes(5, _pb_attr_int("transB", 1)),
        ])
        nodes.append(_pb_bytes(1, gemm_node))

        if not is_last:
            elu_out = f"elu_{i}"
            elu_node = b"".join([
                _pb_str(1, gemm_out),
                _pb_str(2, elu_out),
                _pb_str(3, f"Elu_{i}"),
                _pb_str(4, "Elu"),
                _pb_bytes(5, _pb_attr_float("alpha", 1.0)),
            ])
            nodes.append(_pb_bytes(1, elu_node))
            prev_tensor = elu_out

    graph_proto = b"".join([
        *nodes,
        _pb_str(2, "s10_policy_graph"),
        *(_pb_bytes(5, init) for init in initializers),
        _pb_bytes(11, _pb_value_info_f32("obs", [1, obs_dim])),
        _pb_bytes(12, _pb_value_info_f32("actions", [1, action_dim])),
    ])

    ir_version = 10 if int(opset_version) >= 18 else 8
    opset_import = _pb_str(1, "") + _pb_varint(2, int(opset_version))
    model_proto = b"".join([
        _pb_varint(1, ir_version),
        _pb_str(2, "s10_bounty1_exporter"),
        _pb_str(3, "1.0"),
        _pb_bytes(7, graph_proto),
        _pb_bytes(8, opset_import),
    ])
    Path(out_path).write_bytes(model_proto)


def export_checkpoint_to_onnx(
    checkpoint_path: str,
    output_onnx_path: str,
    opset_version: int = 17,
    verify_ort: bool = True,
    expected_obs_dim: int = 57,
    expected_action_dim: int = 16,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Export an RSL-RL S10 checkpoint to a drop-in single-file ``policy.onnx``.

    Matches the exact ``sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp`` contract:
      - input name: ``obs``, shape ``[1, 57]``, ``float32``
      - output name: ``actions``, shape ``[1, 16]``, ``float32``
      - embedded weights (no external ``.data`` file)
    """
    mlp, obs_dim, action_dim = extract_actor_mlp_from_checkpoint(checkpoint_path)
    if expected_obs_dim is not None and obs_dim != expected_obs_dim:
        raise ValueError(f"Expected obs_dim={expected_obs_dim}, got {obs_dim}")
    if expected_action_dim is not None and action_dim != expected_action_dim:
        raise ValueError(f"Expected action_dim={expected_action_dim}, got {action_dim}")

    out_path = os.path.abspath(output_onnx_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dummy_obs = torch.zeros(1, obs_dim, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "input_names": ["obs"],
        "output_names": ["actions"],
    }
    # PyTorch >= 2.9 defaults to dynamo=True (which requires onnxscript and may emit external data).
    # Force legacy TorchScript exporter when available for clean single-file Gemm+Elu graphs.
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    exporter_backend = "torch.onnx.export"
    try:
        torch.onnx.export(mlp, dummy_obs, out_path, **export_kwargs)
    except Exception as exc:
        if "onnx" in str(exc).lower() or isinstance(exc, ModuleNotFoundError):
            _write_elu_mlp_onnx_fallback(mlp, out_path, opset_version=int(opset_version))
            exporter_backend = "protobuf_gemm_elu_fallback"
        else:
            raise

    # Ensure no dangling external data file was created
    external_data_file = out_path + ".data"
    if os.path.exists(external_data_file):
        raise RuntimeError(f"Unexpected external ONNX data sidecar generated: {external_data_file}")

    max_diff = 0.0
    io_contract: dict[str, Any] = {}
    if verify_ort:
        import onnxruntime as ort

        sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        ins = [(i.name, list(i.shape), i.type) for i in sess.get_inputs()]
        outs = [(o.name, list(o.shape), o.type) for o in sess.get_outputs()]
        if ins != [("obs", [1, obs_dim], "tensor(float)")]:
            raise AssertionError(f"ONNX input contract mismatch: {ins}")
        if outs != [("actions", [1, action_dim], "tensor(float)")]:
            raise AssertionError(f"ONNX output contract mismatch: {outs}")
        max_diff = verify_torch_vs_onnx(mlp, out_path, obs_dim=obs_dim, atol=atol)
        io_contract = {"inputs": ins, "outputs": outs}

    return {
        "output_path": out_path,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "opset_version": int(opset_version),
        "exporter_backend": exporter_backend,
        "file_size_bytes": os.path.getsize(out_path),
        "max_abs_diff": max_diff,
        **io_contract,
    }

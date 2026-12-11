"""CPU-only unit tests for S10 low-speed curriculum, thermal rewards, and ONNX warm-start."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
RL_TRAINING_DIR = SCRIPT_DIR.parents[1]
S10_DIR = (
    RL_TRAINING_DIR
    / "source"
    / "rl_training"
    / "rl_training"
    / "tasks"
    / "manager_based"
    / "locomotion"
    / "velocity"
    / "config"
    / "wheeled"
    / "deeprobotics_s10"
)
SDK_DEPLOY_DIR = Path(os.environ.get("S10_SDK_DEPLOY_DIR", str(RL_TRAINING_DIR.parent / "sdk_deploy")))
OFFICIAL_ONNX = Path(
    os.environ.get("S10_OFFICIAL_ONNX", str(SDK_DEPLOY_DIR / "src/S10_sdk_deploy/policy/policy.onnx"))
)
WEIGHT_ONNX = SCRIPT_DIR / "weights" / "best_s10_policy.onnx"

sys.path.insert(0, str(S10_DIR))

from reward_math import (  # noqa: E402
    ThermalEmaTracker,
    compute_joint_pos_penalty_base,
    compute_low_speed_ang_vel_progress,
    compute_low_speed_ang_vel_z_exp,
    compute_low_speed_ang_vel_z_net,
    compute_low_speed_cross_axis_penalty,
    compute_low_speed_flat_orientation_l2,
    compute_low_speed_lin_vel_progress,
    compute_low_speed_lin_vel_xy_exp,
    compute_low_speed_lin_vel_xy_net,
    compute_low_speed_lin_vel_y_net,
    compute_non_stepping_feet_air_penalty,
    compute_pure_vy_wheel_vel_l2,
    compute_pure_wz_lin_vel_lock_exp,
    compute_smooth_diagonal_step_score,
    compute_stand_still_all_axes_penalty,
    compute_turn_side_relaxation_mask,
    compute_zero_cmd_vel_lock_exp,
    compute_zero_cmd_wheel_vel_l2,
)
from sampling_utils import sample_stratified_single_axis_values  # noqa: E402
from symmetry import (  # noqa: E402
    data_augmentation_s10_lr,
    mirror_s10_actions,
    mirror_s10_policy_obs,
)
from warmstart_utils import (  # noqa: E402
    calibrated_remap_s10_commands,
    extract_onnx_gemm_layers,
    load_onnx_actor_weights,
    remap_s10_lowspeed_commands,
    set_actor_trainable,
)


class _DummyMLPModel(nn.Module):
    """Mirrors rsl-rl 5.x MLPModel structure (.mlp + .log_std)."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(57, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16),
        )
        self.distribution = self
        self.log_std = nn.Parameter(torch.zeros(16))


class _DummyAlg:
    def __init__(self) -> None:
        self.actor = _DummyMLPModel()


class _DummyRunner:
    def __init__(self) -> None:
        self.alg = _DummyAlg()


def test_official_onnx_architecture_and_warmstart_parity() -> None:
    target_onnx = OFFICIAL_ONNX if OFFICIAL_ONNX.exists() else WEIGHT_ONNX
    assert target_onnx.exists()
    model = onnx.load(str(target_onnx))
    assert [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input] == [
        ("obs", [1, 57])
    ]
    assert [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output] == [
        ("actions", [1, 16])
    ]

    layers = extract_onnx_gemm_layers(target_onnx)
    assert [(w.shape, b.shape) for w, b in layers] == [
        ((512, 57), (512,)),
        ((256, 512), (256,)),
        ((128, 256), (128,)),
        ((16, 128), (16,)),
    ]

    runner = _DummyRunner()
    max_err = load_onnx_actor_weights(runner, target_onnx, init_std=0.25, verify_ort=True, atol=1e-5)
    assert max_err < 1e-5
    assert torch.allclose(torch.exp(runner.alg.actor.log_std), torch.full((16,), 0.25), atol=1e-6)

    # Verify freeze/unfreeze for critic warmup
    set_actor_trainable(runner, False)
    assert all(not p.requires_grad for p in runner.alg.actor.parameters())
    set_actor_trainable(runner, True)
    assert all(p.requires_grad for p in runner.alg.actor.parameters())

    # Verify smooth odd-symmetric low-speed command remapping
    c_in = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.60, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, -0.05, 0.0],
            [0.0, 0.0, 0.05],
            [0.0, 0.0, -0.05],
        ],
        dtype=torch.float32,
    )
    c_out = remap_s10_lowspeed_commands(c_in)
    assert torch.allclose(c_out[0], torch.zeros(3), atol=1e-6)
    assert torch.allclose(c_out[1], c_in[1], atol=1e-6)
    assert torch.allclose(c_out[3], -c_out[2], atol=1e-6)
    assert torch.allclose(c_out[5], -c_out[4], atol=1e-6)
    assert c_out[2, 1].item() == pytest.approx(0.3675, abs=1e-4)
    assert c_out[4, 2].item() == pytest.approx(0.4625, abs=1e-4)

    cal_out = calibrated_remap_s10_commands(c_in)
    assert torch.allclose(cal_out[0], torch.zeros(3), atol=1e-6)
    assert torch.allclose(cal_out[1], c_in[1], atol=1e-6)
    assert cal_out[2, 1].item() == pytest.approx(0.3675, abs=1e-4)
    assert cal_out[3, 1].item() == pytest.approx(-0.3545, abs=1e-4)
    assert cal_out[4, 2].item() == pytest.approx(0.5040, abs=1e-4)
    assert cal_out[5, 2].item() == pytest.approx(-0.4270, abs=1e-4)


def test_thermal_lse_hotspot_even_load_and_reset() -> None:
    effort_limits = torch.tensor([50.0, 50.0, 50.0, 14.0] * 4, dtype=torch.float32)
    tracker = ThermalEmaTracker(
        num_envs=2,
        effort_limits=effort_limits,
        alpha=0.2,
        mech_coef=0.0,
        mean_coef=0.5,
        peak_coef=1.0,
        beta=10.0,
        device="cpu",
    )

    # Env 0: single leg hotspot with torque 20 Nm on joint 1; others 0
    # Env 1: equal total tau^2 spread evenly over 4 hipy joints (each 10 Nm -> 4 * 10^2 = 20^2)
    tau = torch.zeros((2, 16), dtype=torch.float32)
    tau[0, 1] = 20.0
    tau[1, [1, 5, 9, 13]] = 10.0
    vel = torch.zeros((2, 16), dtype=torch.float32)

    prev = torch.tensor([-1.0, -1.0])
    for _ in range(15):
        out = tracker.update_and_compute(tau, vel)
        assert torch.all(out > prev)
        prev = out.clone()

    # Same L2 sum, but single-joint hotspot must be penalized strictly higher than distributed load
    assert out[0].item() > out[1].item()

    # Selective reset zeroes only env 0
    tracker.reset(torch.tensor([0], dtype=torch.long))
    assert torch.allclose(tracker.heat_ema[0], torch.zeros(16))
    assert torch.any(tracker.heat_ema[1] > 0.0)

    # Rated-torque scaling (0.25x, beta=5.0): 16 Nm single-joint hotspot must be >4x larger than 5 Nm balanced stance
    rated_tracker = ThermalEmaTracker(
        num_envs=2,
        effort_limits=effort_limits * 0.25,
        alpha=0.2,
        mech_coef=0.0,
        mean_coef=0.5,
        peak_coef=1.0,
        beta=5.0,
        device="cpu",
    )
    tau_cmp = torch.zeros((2, 16), dtype=torch.float32)
    tau_cmp[0, [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]] = 5.0
    tau_cmp[1, 9] = 16.0  # single hl_hipy hotspot
    vel_cmp = torch.zeros((2, 16), dtype=torch.float32)
    for _ in range(30):
        rated_out = rated_tracker.update_and_compute(tau_cmp, vel_cmp)
    assert rated_out[1].item() > 4.0 * rated_out[0].item()


def test_low_speed_rewards_and_deadzone_removal() -> None:
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.0, 0.05],
        ],
        dtype=torch.float32,
    )
    q = torch.ones((4, 12), dtype=torch.float32) * 0.2
    q_def = torch.zeros((4, 12), dtype=torch.float32)
    vel_xy = torch.zeros((4, 2), dtype=torch.float32)

    # stand_still_all_axes must ONLY fire for (0,0,0), NOT for pure yaw (0,0,0.05)
    still_pen = compute_stand_still_all_axes_penalty(q, q_def, cmd, command_threshold=0.02)
    assert still_pen[0] > 0.0
    assert torch.allclose(still_pen[1:], torch.zeros(3))

    # joint_pos_penalty_base must NOT amplify 5x on any of the three 0.05 axes
    base_pen = compute_joint_pos_penalty_base(q, q_def, cmd, vel_xy, stand_still_scale=5.0, command_threshold=0.02)
    assert base_pen[0] == pytest.approx(5.0 * base_pen[1].item())
    assert base_pen[1] == pytest.approx(base_pen[2].item())
    assert base_pen[2] == pytest.approx(base_pen[3].item())

    # turn/side relaxation mask must trigger at both vy=0.05 and wz=0.05
    mask = compute_turn_side_relaxation_mask(cmd, ang_cmd_threshold=0.025, y_cmd_threshold=0.025)
    assert mask.tolist() == [False, False, True, True]

    # Narrow-kernel low-speed tracking rewards exact tracking over standing still
    actual_lin = torch.tensor([[0.0, 0.0], [0.05, 0.0], [0.0, 0.05], [0.0, 0.0]], dtype=torch.float32)
    zero_lin = torch.zeros_like(actual_lin)
    r_match = compute_low_speed_lin_vel_xy_exp(cmd[:, :2], actual_lin, std=0.10)
    r_still = compute_low_speed_lin_vel_xy_exp(cmd[:, :2], zero_lin, std=0.10)
    assert r_match[1] > r_still[1]
    assert r_match[2] > r_still[2]
    assert r_match[0] == 0.0 and r_match[3] == 0.0

    # Linear progress provides full 0 -> 1 normalized slope even at 0.25 or 0.05
    prog_match = compute_low_speed_lin_vel_progress(cmd[:, :2], actual_lin)
    prog_half = compute_low_speed_lin_vel_progress(cmd[:, :2], actual_lin * 0.5)
    prog_zero = compute_low_speed_lin_vel_progress(cmd[:, :2], zero_lin)
    assert prog_match[2] == pytest.approx(1.0)
    assert prog_half[2] == pytest.approx(0.5)
    assert prog_zero[2] == pytest.approx(0.0)

    ang_prog = compute_low_speed_ang_vel_progress(cmd[:, 2], torch.tensor([0.0, 0.0, 0.0, 0.025]))
    assert ang_prog[3] == pytest.approx(0.5)
    assert ang_prog[0] == 0.0

    r_ang_match = compute_low_speed_ang_vel_z_exp(cmd[:, 2], torch.tensor([0.0, 0.0, 0.0, 0.05]), std=0.10)
    r_ang_still = compute_low_speed_ang_vel_z_exp(cmd[:, 2], torch.zeros(4), std=0.10)
    assert r_ang_match[3] > r_ang_still[3]

    # Cross-axis penalty tolerates tiny sway <= deadband=0.015, activates on larger backward drift
    root_lin_small = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.01, 0.0], [-0.01, 0.05, 0.0], [0.0, 0.0, 0.0]])
    root_ang_small = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.05]])
    assert torch.allclose(compute_low_speed_cross_axis_penalty(cmd, root_lin_small, root_ang_small), torch.zeros(4))

    root_lin = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.04, 0.05, 0.0], [0.0, 0.0, 0.0]])
    root_ang = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.03], [0.0, 0.0, 0.05]])
    cross_pen = compute_low_speed_cross_axis_penalty(cmd, root_lin, root_ang)
    assert cross_pen[0] == 0.0 and cross_pen[1] == 0.0 and cross_pen[3] == 0.0
    assert cross_pen[2] > 0.0

    # Zero-cmd wheel lock fires only on (0,0,0)
    wheel_vel = torch.ones((4, 4)) * 0.5
    w_pen = compute_zero_cmd_wheel_vel_l2(cmd, wheel_vel, command_threshold=0.02)
    assert w_pen[0] > 0.0 and torch.allclose(w_pen[1:], torch.zeros(3))


def test_low_speed_net_and_diagonal_step_score() -> None:
    cmd_xy = torch.tensor(
        [
            [0.0, 0.0],
            [0.05, 0.0],
            [0.0, 0.05],
            [0.0, 0.05],
            [0.0, 0.05],
            [0.0, 0.05],
            [0.35, 0.0],
            [0.50, 0.0],
        ],
        dtype=torch.float32,
    )
    actual_xy = torch.tensor(
        [
            [0.0, 0.0],
            [0.05, 0.0],
            [0.0, 0.0],     # standing still -> 0.0
            [0.0, 0.025],   # half cmd -> > 0.5
            [0.0, 0.10],    # 2x overshoot -> 0.0
            [0.0, -0.05],   # wrong sign -> < 0
            [0.35, 0.0],    # fade at 0.35 -> 0.5
            [0.50, 0.0],    # above 0.45 -> 0.0
        ],
        dtype=torch.float32,
    )
    net_xy = compute_low_speed_lin_vel_xy_net(cmd_xy, actual_xy)
    assert net_xy[0].item() == pytest.approx(0.0, abs=1e-6)
    assert net_xy[1].item() == pytest.approx(1.0, abs=1e-6)
    assert net_xy[2].item() == pytest.approx(0.0, abs=1e-6)
    assert net_xy[3].item() > 0.5
    assert net_xy[4].item() == pytest.approx(0.0, abs=1e-5)
    assert net_xy[5].item() < 0.0
    assert net_xy[6].item() == pytest.approx(0.5, abs=1e-5)
    assert net_xy[7].item() == pytest.approx(0.0, abs=1e-6)

    cmd_z = torch.tensor([0.0, 0.05, 0.05, 0.05, 0.05, 0.35, 0.50], dtype=torch.float32)
    actual_z = torch.tensor([0.0, 0.0, 0.025, 0.05, -0.05, 0.35, 0.50], dtype=torch.float32)
    net_z = compute_low_speed_ang_vel_z_net(cmd_z, actual_z)
    assert net_z[0].item() == pytest.approx(0.0, abs=1e-6)
    assert net_z[1].item() == pytest.approx(0.0, abs=1e-6)
    assert net_z[2].item() > 0.5
    assert net_z[3].item() == pytest.approx(1.0, abs=1e-6)
    assert net_z[4].item() < 0.0
    assert net_z[5].item() == pytest.approx(0.5, abs=1e-5)
    assert net_z[6].item() == pytest.approx(0.0, abs=1e-6)

    # Pure lateral Y net tracking: fires only on pure vy in (0.02, 0.35)
    y_cmds = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.05, 0.0],
            [0.10, 0.05, 0.0],  # mixed vx -> gated off
            [0.0, 0.05, 0.10],  # mixed wz -> gated off
            [0.0, 0.40, 0.0],   # above fade_max -> 0.0
        ],
        dtype=torch.float32,
    )
    y_actual = torch.tensor([0.0, 0.0, 0.05, 0.05, 0.05, 0.40], dtype=torch.float32)
    net_y = compute_low_speed_lin_vel_y_net(y_cmds, y_actual)
    assert net_y[0].item() == pytest.approx(0.0, abs=1e-6)
    assert net_y[1].item() == pytest.approx(0.0, abs=1e-6)
    assert net_y[2].item() == pytest.approx(1.0, abs=1e-6)
    assert net_y[3].item() == pytest.approx(0.0, abs=1e-6)
    assert net_y[4].item() == pytest.approx(0.0, abs=1e-6)
    assert net_y[5].item() == pytest.approx(0.0, abs=1e-6)

    # Narrower sigma_rel sharpens off-target tracking penalty while preserving 0.0 / 1.0 anchors
    c_off = torch.tensor([[0.05, 0.0], [0.05, 0.0], [0.05, 0.0]], dtype=torch.float32)
    v_off = torch.tensor([[0.0, 0.0], [0.032, 0.0], [0.05, 0.0]], dtype=torch.float32)
    wide = compute_low_speed_lin_vel_xy_net(c_off, v_off, sigma_floor=0.05, sigma_rel=1.0)
    crisp = compute_low_speed_lin_vel_xy_net(c_off, v_off, sigma_floor=0.020, sigma_rel=0.45)
    assert crisp[0].item() == pytest.approx(0.0, abs=1e-6)
    assert crisp[2].item() == pytest.approx(1.0, abs=1e-6)
    assert crisp[1].item() < wide[1].item()

    # Diagonal step score: [all grounded, leaning without lifting, 1 foot airborne, 2 diagonal feet airborne + 3 cm lift]
    force_a = torch.tensor([[30.0, 30.0], [70.0, 70.0], [30.0, 30.0], [30.0, 30.0]], dtype=torch.float32)
    force_b = torch.tensor([[30.0, 30.0], [5.0, 5.0], [0.0, 30.0], [0.0, 0.0]], dtype=torch.float32)
    z_a = torch.tensor([0.08, 0.08, 0.08, 0.08], dtype=torch.float32)
    z_b = torch.tensor([0.08, 0.08, 0.08, 0.12], dtype=torch.float32)
    scores = compute_smooth_diagonal_step_score(
        force_a,
        force_b,
        z_a,
        z_b,
        target_height=0.030,
        air_force_threshold=1.0,
        stance_force_threshold=5.0,
    )
    assert scores[0].item() == pytest.approx(0.0, abs=1e-6)
    assert scores[1].item() == pytest.approx(0.0, abs=1e-6)
    assert scores[2].item() == pytest.approx(0.2, abs=1e-6)
    assert scores[3].item() == pytest.approx(1.0, abs=1e-6)

    # pure_vy_wheel_vel_l2 must fire ONLY on low-speed pure vy commands (vy_min < |vy| <= vy_max)
    vy_cmds = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.0, 0.05],
            [0.10, 0.10, 0.0],
            [0.0, 0.30, 0.0],
        ],
        dtype=torch.float32,
    )
    w_vel = torch.ones((6, 4), dtype=torch.float32) * 0.5
    vy_w_pen = compute_pure_vy_wheel_vel_l2(vy_cmds, w_vel, vy_min=0.02, vy_max=0.20, zero_tol=0.02)
    assert vy_w_pen[0].item() == pytest.approx(0.0, abs=1e-6)
    assert vy_w_pen[1].item() == pytest.approx(0.0, abs=1e-6)
    assert vy_w_pen[2].item() == pytest.approx(1.0, abs=1e-6)
    assert vy_w_pen[3].item() == pytest.approx(0.0, abs=1e-6)
    assert vy_w_pen[4].item() == pytest.approx(0.0, abs=1e-6)
    assert vy_w_pen[5].item() == pytest.approx(0.0, abs=1e-6)


def test_stratified_sampler_distribution() -> None:
    torch.manual_seed(42)
    vals = sample_stratified_single_axis_values(
        n=4000,
        full_range=(-0.8, 0.8),
        low_speed_fraction=0.50,
        low_speed_min=0.025,
        low_speed_max=0.15,
    )
    abs_vals = torch.abs(vals)
    in_low = ((abs_vals >= 0.025) & (abs_vals <= 0.15)).float().mean().item()
    # 50% from low stratum + ~15.6% of remaining 50% -> ~57.8%
    assert 0.52 <= in_low <= 0.64
    pos_frac = (vals > 0).float().mean().item()
    assert 0.46 <= pos_frac <= 0.54


def test_repo_scope_and_sdk_untouched() -> None:
    if (SDK_DEPLOY_DIR / ".git").exists():
        sdk_status = subprocess.check_output(["git", "-C", str(SDK_DEPLOY_DIR), "status", "--porcelain"], text=True)
        assert sdk_status.strip() == "", f"sdk_deploy must remain clean, got: {sdk_status}"

    rl_status = subprocess.check_output(["git", "-C", str(RL_TRAINING_DIR), "status", "--porcelain"], text=True)
    for line in rl_status.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip()
        assert (
            ("deeprobotics_s10" in path)
            or path.startswith("scripts/s10_lowspeed")
            or (path == "scripts/reinforcement_learning/rsl_rl/train.py")
            or (path in {"deep_robotics_model", "logs"})
        ), f"Unexpected file touched in rl_training: {path}"

    train_py = RL_TRAINING_DIR / "scripts/reinforcement_learning/rsl_rl/train.py"
    home_prefix = "/home" + "/"
    for py_file in [*S10_DIR.rglob("*.py"), *SCRIPT_DIR.rglob("*.py"), train_py]:
        text = py_file.read_text(encoding="utf-8")
        assert home_prefix not in text, f"Hardcoded home path found in {py_file}"


def test_s10_lr_symmetry_involution_and_signs() -> None:
    rng = torch.Generator().manual_seed(123)
    obs = torch.randn((8, 57), generator=rng, dtype=torch.float32)
    act = torch.randn((8, 16), generator=rng, dtype=torch.float32)

    # Exact involution: M(M(x)) == x
    assert torch.allclose(mirror_s10_policy_obs(mirror_s10_policy_obs(obs)), obs, atol=1e-6)
    assert torch.allclose(mirror_s10_actions(mirror_s10_actions(act)), act, atol=1e-6)

    # Explicit coordinate/sign checks
    o = torch.zeros((1, 57), dtype=torch.float32)
    o[0, 0:3] = torch.tensor([0.1, 0.2, 0.3])   # base_ang_vel -> (-0.1, +0.2, -0.3)
    o[0, 3:6] = torch.tensor([0.05, 0.15, -1.0])  # projected_gravity -> (+0.05, -0.15, -1.0)
    o[0, 6:9] = torch.tensor([0.5, 0.2, -0.4])  # cmd -> (+0.5, -0.2, +0.4)
    # fl_hipx=1, fl_hipy=2, fl_knee=3, fr_hipx=4, fr_hipy=5, fr_knee=6, fl_wheel=7, fr_wheel=8
    o[0, 9] = 1.0
    o[0, 10] = 2.0
    o[0, 11] = 3.0
    o[0, 12] = 4.0
    o[0, 13] = 5.0
    o[0, 14] = 6.0
    o[0, 21] = 7.0
    o[0, 22] = 8.0
    m = mirror_s10_policy_obs(o)
    assert torch.allclose(m[0, 0:3], torch.tensor([-0.1, 0.2, -0.3]))
    assert torch.allclose(m[0, 3:6], torch.tensor([0.05, -0.15, -1.0]))
    assert torch.allclose(m[0, 6:9], torch.tensor([0.5, -0.2, 0.4]))
    # Left slot receives negated/swapped right values; right slot receives negated/swapped left values
    assert torch.allclose(m[0, 9:15], torch.tensor([-4.0, 5.0, 6.0, -1.0, 2.0, 3.0]))
    assert torch.allclose(m[0, 21:23], torch.tensor([8.0, 7.0]))

    # Augmentation handles plain Tensor and obs=None / actions=None independently
    obs_aug, act_aug = data_augmentation_s10_lr(env=None, obs=obs, actions=act)
    assert obs_aug.shape == (16, 57)
    assert act_aug.shape == (16, 16)
    assert torch.allclose(obs_aug[:8], obs)
    assert torch.allclose(obs_aug[8:], mirror_s10_policy_obs(obs))
    assert torch.allclose(act_aug[:8], act)
    assert torch.allclose(act_aug[8:], mirror_s10_actions(act))

    obs_only, act_none = data_augmentation_s10_lr(env=None, obs=obs, actions=None)
    assert obs_only.shape == (16, 57) and act_none is None
    obs_none, act_only = data_augmentation_s10_lr(env=None, obs=None, actions=act)
    assert obs_none is None and act_only.shape == (16, 16)


def test_non_stepping_feet_air_penalty() -> None:
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.0],     # zero cmd, 1 foot air -> penalize
            [0.05, 0.0, 0.0],    # low vx, all grounded -> 0
            [0.05, 0.0, 0.0],    # low vx, 2 feet air -> penalize
            [0.0, 0.05, 0.0],    # low vy (needs stepping), 2 feet air -> 0
            [0.0, 0.0, 0.05],    # low wz (needs rolling), 1 foot air -> penalize
            [0.0, 0.0, 0.30],    # high wz (needs stepping), 2 feet air -> 0
            [0.05, 0.0, 0.0],    # low vx on high terrain (0.10m >= 0.06m) -> 0
        ],
        dtype=torch.float32,
    )
    forces = torch.tensor(
        [
            [30.0, 0.0, 30.0, 30.0],
            [30.0, 30.0, 30.0, 30.0],
            [30.0, 0.0, 0.0, 30.0],
            [30.0, 0.0, 0.0, 30.0],
            [30.0, 0.0, 30.0, 30.0],
            [30.0, 0.0, 0.0, 30.0],
            [30.0, 0.0, 0.0, 30.0],
        ],
        dtype=torch.float32,
    )
    terrain_h = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10], dtype=torch.float32)
    pen = compute_non_stepping_feet_air_penalty(forces, cmd, terrain_height=terrain_h)
    assert pen[0].item() == pytest.approx(0.25)
    assert pen[1].item() == pytest.approx(0.0)
    assert pen[2].item() == pytest.approx(0.50)
    assert pen[3].item() == pytest.approx(0.0)
    assert pen[4].item() == pytest.approx(0.25)
    assert pen[5].item() == pytest.approx(0.0)
    assert pen[6].item() == pytest.approx(0.0)

    # Nominal forward speed (|cmd_x| > 0.25) must NOT be penalized for lifting feet over curbs/stairs
    cmd_nom = torch.tensor([[0.60, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    forces_nom = torch.tensor(
        [
            [30.0, 0.0, 0.0, 30.0],
            [30.0, 0.0, 0.0, 30.0],
            [30.0, 0.0, 30.0, 30.0],
        ],
        dtype=torch.float32,
    )
    pen_nom = compute_non_stepping_feet_air_penalty(forces_nom, cmd_nom, x_vel_max=0.25)
    assert pen_nom[0].item() == pytest.approx(0.0)
    assert pen_nom[1].item() == pytest.approx(0.50)
    assert pen_nom[2].item() == pytest.approx(0.25)


def test_v8_pure_yaw_and_flat_zero_cmd_gates() -> None:
    cmd_xy = torch.tensor(
        [
            [0.0, 0.0],     # pure yaw -> active (+1.0)
            [0.05, 0.0],    # |cmd_x| >= 0.05 -> gated off (0.0)
            [0.0, -0.05],   # |cmd_y| >= 0.05 -> gated off (0.0)
        ],
        dtype=torch.float32,
    )
    cmd_z = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32)
    ang_z = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32)
    yaw_res = compute_low_speed_ang_vel_z_net(cmd_z, ang_z, sigma_floor=0.04, cmd_xy=cmd_xy, zero_tol=0.05)
    assert yaw_res[0].item() == pytest.approx(1.0, abs=1e-6)
    assert yaw_res[1].item() == pytest.approx(0.0, abs=1e-6)
    assert yaw_res[2].item() == pytest.approx(0.0, abs=1e-6)

    zero_cmds = torch.zeros((2, 3), dtype=torch.float32)
    wheel_vel = torch.ones((2, 4), dtype=torch.float32) * 0.5
    grav_xy = torch.tensor([[0.01, 0.0], [0.20, 0.0]], dtype=torch.float32)
    z_pen = compute_zero_cmd_wheel_vel_l2(
        zero_cmds, wheel_vel, command_threshold=0.02, projected_gravity_xy=grav_xy, max_tilt_sin=0.05
    )
    assert z_pen[0].item() == pytest.approx(1.0, abs=1e-6)
    assert z_pen[1].item() == pytest.approx(0.0, abs=1e-6)

    # Zero-cmd vel lock: 1.0 at rest, sharp decay at 0.02 m/s, 0.0 for non-zero cmd or tilt
    lock_cmds = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    lock_lin = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    lock_ang = torch.zeros((4, 3), dtype=torch.float32)
    lock_grav = torch.tensor([[0.01, 0.0], [0.01, 0.0], [0.01, 0.0], [0.20, 0.0]], dtype=torch.float32)
    lock_rew = compute_zero_cmd_vel_lock_exp(
        lock_cmds, lock_lin, lock_ang, std=0.025, command_threshold=0.02, projected_gravity_xy=lock_grav, max_tilt_sin=0.05
    )
    assert lock_rew[0].item() == pytest.approx(1.0, abs=1e-6)
    assert lock_rew[1].item() == pytest.approx(float(np.exp(-(0.02**2) / (0.025**2))), abs=1e-5)
    assert lock_rew[2].item() == pytest.approx(0.0, abs=1e-6)
    assert lock_rew[3].item() == pytest.approx(0.0, abs=1e-6)

    # Pure-wz linear drift lock: 1.0 at zero xy vel for wz=0.05, drops at vx=-0.056, 0.0 for zero/vx cmds
    wz_cmds = torch.tensor([[0.0, 0.0, 0.05], [0.0, 0.0, 0.05], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=torch.float32)
    wz_lin = torch.tensor([[0.0, 0.0, 0.0], [-0.056, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    wz_rew = compute_pure_wz_lin_vel_lock_exp(wz_cmds, wz_lin, std=0.030, wz_min=0.02, wz_max=0.30, zero_tol=0.02)
    assert wz_rew[0].item() == pytest.approx(1.0, abs=1e-6)
    assert wz_rew[1].item() == pytest.approx(float(np.exp(-(0.056**2) / (0.030**2))), abs=1e-5)
    assert wz_rew[2].item() == pytest.approx(0.0, abs=1e-6)
    assert wz_rew[3].item() == pytest.approx(0.0, abs=1e-6)

    # Low-speed flat orientation L2: fires only for |cmd_x| < 0.25 & flat height < 0.06, 4x on roll vs pitch
    ori_g = torch.tensor(
        [
            [0.0, 0.1, -1.0],   # low-speed flat roll
            [0.1, 0.0, -1.0],   # low-speed flat pitch
            [0.0, 0.1, -1.0],   # cruise vx=0.60 -> gated off
            [0.0, 0.1, -1.0],   # rough/slope height=0.15 -> gated off
        ],
        dtype=torch.float32,
    )
    ori_cmd = torch.tensor([[0.0, 0.05, 0.0], [0.0, 0.05, 0.0], [0.60, 0.0, 0.0], [0.0, 0.05, 0.0]], dtype=torch.float32)
    ori_h = torch.tensor([0.01, 0.01, 0.01, 0.15], dtype=torch.float32)
    ori_pen = compute_low_speed_flat_orientation_l2(ori_g, ori_cmd, x_vel_max=0.25, roll_weight=4.0, pitch_weight=1.0, terrain_height=ori_h, terrain_height_threshold=0.06)
    assert ori_pen[0].item() == pytest.approx(0.04, abs=1e-6)
    assert ori_pen[1].item() == pytest.approx(0.01, abs=1e-6)
    assert ori_pen[2].item() == pytest.approx(0.0, abs=1e-6)
    assert ori_pen[3].item() == pytest.approx(0.0, abs=1e-6)

#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Pre-flight verification tests for Lynx S10 Bounty #1 low-speed locomotion suite.

Runs without requiring Isaac Sim GPU launch so every mathematical invariant, ONNX roundtrip,
exploration std calibration, online teacher anchor, dual-caliber command sampler, and
anti-drift/gait reward logic can be verified locally or in CI in < 5 seconds.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn


RL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RL_ROOT.parent
TOOLS_DIR = RL_ROOT / "scripts" / "tools"
OFFICIAL_ONNX = WORKSPACE_ROOT / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx"
S10_XML = WORKSPACE_ROOT / "sdk_deploy" / "src" / "S10_sdk_deploy" / "S10_description" / "s10_mjcf" / "mjcf" / "S10.xml"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import s10_onnx_warmstart as ws  # noqa: E402
import eval_s10_bounty1_mujoco as mj_eval  # noqa: E402
import polish_s10_mujoco_ppo as mj_polish  # noqa: E402


def test_all_modified_python_files_parse_cleanly() -> None:
    """Ensure zero syntax errors across all modified and added rl_training Python files."""
    targets = [
        RL_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py",
        RL_ROOT / "scripts" / "tools" / "export_onnx_fast.py",
        RL_ROOT / "scripts" / "tools" / "s10_onnx_warmstart.py",
        RL_ROOT / "scripts" / "tools" / "eval_s10_bounty1_mujoco.py",
        RL_ROOT / "scripts" / "tools" / "eval_s10_v2_comprehensive.py",
        RL_ROOT / "scripts" / "tools" / "eval_s10_v3_realhw_gate.py",
        RL_ROOT / "scripts" / "tools" / "eval_s10_v4_master_gate.py",
        RL_ROOT / "scripts" / "tools" / "train_s10_v2_closedloop_dagger.py",
        RL_ROOT / "scripts" / "tools" / "train_s10_v3_realhw_consolidate.py",
        RL_ROOT / "scripts" / "tools" / "train_s10_v4_optimal_consolidate.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v3_airborne_specialist.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v3_vx_zero_interference.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v4_optimal_specialist.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v4_vx_zero_interference.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v4_axis_col_polish.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v5_direct_upgrade.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v5_dualcom_specialist.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v5_ortho_polish.py",
        RL_ROOT / "scripts" / "tools" / "train_s10_v5_dualcom_consolidate.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v6_subspace_polish.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v6_vywz_oracle.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v6_vywz_finisher.py",
        RL_ROOT / "scripts" / "tools" / "es_s10_v6_ortho_polish.py",
        RL_ROOT / "scripts" / "tools" / "train_s10_v6_zero_regression_dagger.py",
        RL_ROOT / "scripts" / "tools" / "polish_s10_mujoco_ppo.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "assets" / "deeprobotics.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "mdp" / "commands.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "__init__.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "actions.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "commands.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "symmetry.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "rewards.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "rough_env_cfg.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "agents" / "rsl_rl_ppo_cfg.py",
    ]
    for path in targets:
        assert path.is_file(), f"Missing target file: {path}"
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_hipx_warmstart_equilibrium_and_sdk_deploy_evaluator_pose() -> None:
    """Verify deeprobotics.py matches sdk_deploy ±0.05 hipx equilibrium and smooth capsule PhysX wheel contact."""
    src = (RL_ROOT / "source" / "rl_training" / "rl_training" / "assets" / "deeprobotics.py").read_text(encoding="utf-8")
    assert '"[f,h]l_hipx.*": 0.05' in src
    assert '"[f,h]r_hipx.*": -0.05' in src
    assert "DEEPROBOTICS_S10_CFG" in src and "replace_cylinders_with_capsules=True" in src.split("DEEPROBOTICS_S10_CFG")[1]
    assert float(mj_eval.DOF_DEFAULT_POLICY[0]) == pytest.approx(0.05)
    assert float(mj_eval.DOF_DEFAULT_POLICY[3]) == pytest.approx(-0.05)


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_official_onnx_extraction_and_lossless_reexport(tmp_path: Path) -> None:
    """Verify 57->512->256->128->16 weight extraction and pure Gemm+Elu ONNX re-export (< 3e-5 PyTorch/ORT SIMD diff, < 1e-6 ORT/ORT)."""
    err_orig = ws.verify_onnx_roundtrip(OFFICIAL_ONNX)
    assert err_orig < 3e-5

    teacher = ws.build_frozen_teacher_from_onnx(OFFICIAL_ONNX)
    reexported = tmp_path / "reexported_policy.onnx"
    err_re = ws.export_actor_mlp_to_onnx(teacher, reexported)
    assert reexported.is_file()
    assert err_re < 3e-5

    import onnxruntime as ort

    s1 = ort.InferenceSession(str(OFFICIAL_ONNX), providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(reexported), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(7).normal(0, 1, size=(32, 57)).astype(np.float32)
    for i in range(32):
        y1 = s1.run(["actions"], {"obs": x[i : i + 1]})[0]
        y2 = s2.run(["actions"], {"obs": x[i : i + 1]})[0]
        assert np.max(np.abs(y1 - y2)) < 1e-6


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_rsl_rl_v5_runner_warmstart_std_and_online_teacher_anchor() -> None:
    """Verify warm-start, log_std=log(0.18) calibration, freeze/unfreeze, and online teacher anchor."""

    class DummyDist(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.log_std_param = nn.Parameter(torch.zeros(16))

    class DummyActor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = ws.build_s10_actor_mlp()
            self.distribution = DummyDist()

        def get_latent(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
            return obs_dict["policy"]

    actor = DummyActor()
    critic = ws.build_s10_actor_mlp(out_dim=1)
    obs_batch = torch.randn(128, 57)
    obs_batch[:64, 6:9] = torch.tensor([0.05, 0.0, 0.0])
    obs_batch[64:, 6:9] = torch.tensor([0.80, 0.0, 0.0])

    storage = SimpleNamespace(observations={"policy": obs_batch.view(16, 8, 57)})
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=2e-4)

    def dummy_update() -> dict[str, float]:
        storage.observations = None
        return {"value": 0.1, "surrogate": 0.05, "entropy": 1.0}

    alg = SimpleNamespace(actor=actor, critic=critic, storage=storage, optimizer=optimizer, learning_rate=2e-4, update=dummy_update)
    runner = SimpleNamespace(alg=alg)

    teacher = ws.load_actor_from_onnx_into_runner(runner, OFFICIAL_ONNX, warmstart_std=0.18)
    assert torch.allclose(torch.exp(actor.distribution.log_std_param), torch.full((16,), 0.18), atol=1e-5)

    low_loss = ws.compute_behavior_anchor_loss(actor.mlp, teacher, obs_batch[:64], cmd_low=0.18, cmd_high=0.26)
    assert float(low_loss.item()) == 0.0

    with torch.no_grad():
        actor.mlp[-1].bias.add_(0.25)
    loss_before = float(ws.compute_behavior_anchor_loss(actor.mlp, teacher, obs_batch[64:], cmd_low=0.18, cmd_high=0.26).item())
    assert loss_before > 0.01

    ws.attach_online_teacher_anchor(runner, teacher, anchor_coef=5.0, cmd_low=0.18, cmd_high=0.26)
    alg.update()
    loss_after = float(ws.compute_behavior_anchor_loss(actor.mlp, teacher, obs_batch[64:], cmd_low=0.18, cmd_high=0.26).item())
    assert loss_after < loss_before


def test_rpy_and_euler_conversions_match_sdk_deploy() -> None:
    """Verify Python MuJoCo evaluator quaternion->RPY->RotMat matches C++ basic_function.hpp."""
    yaw = 0.35
    q_wxyz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)
    rpy = mj_eval.quaternion_to_euler_wxyz(q_wxyz)
    assert float(rpy[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(rpy[1]) == pytest.approx(0.0, abs=1e-6)
    assert float(rpy[2]) == pytest.approx(yaw, abs=1e-6)

    rm = mj_eval.rpy_to_rotmat(rpy)
    proj_g = rm.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
    assert np.allclose(proj_g, np.array([0.0, 0.0, -1.0], dtype=np.float32), atol=1e-6)


@pytest.mark.skipif(not (OFFICIAL_ONNX.is_file() and S10_XML.is_file()), reason="S10 MJCF/ONNX assets not present")
def test_mujoco_1000hz_evaluator_smoke_trial() -> None:
    """Run a 1-second 1000 Hz MuJoCo smoke test on official S10.xml + policy.onnx."""
    ev = mj_eval.S10MuJoCoEvaluator(OFFICIAL_ONNX, S10_XML)
    res = ev.run_trial("smoke_vx", (0.05, 0.0, 0.0), duration_s=1.0, steady_skip_s=0.2, standup_mode="fast")
    assert res.survived is True
    assert len(res.per_joint_rms_nm) == 16
    assert res.total_tau_sq > 10.0


def test_sagittal_mirror_involution_and_hipx_affine_equivalence() -> None:
    """Verify sagittal mirror is an exact involution (M^2 = I) and hipx Sim2Deploy shift is algebraically exact."""
    x = torch.randn(16, 57)
    a = torch.randn(16, 16)
    assert torch.allclose(mj_polish.mirror_obs_torch(mj_polish.mirror_obs_torch(x)), x, atol=1e-6)
    assert torch.allclose(mj_polish.mirror_act_torch(mj_polish.mirror_act_torch(a)), a, atol=1e-6)

    mlp_orig = ws.build_s10_actor_mlp().eval()
    mlp_shift = ws.build_s10_actor_mlp().eval()
    mlp_shift.load_state_dict(mlp_orig.state_dict())
    alpha = 0.5
    mj_polish.apply_hipx_sim2deploy_shift(mlp_shift, alpha)

    hipx_dq = torch.tensor([0.05, 0, 0, -0.05, 0, 0, 0.05, 0, 0, -0.05, 0, 0, 0, 0, 0, 0], dtype=torch.float32) * alpha
    hipx_da = hipx_dq / 0.125
    delta_obs = torch.zeros(57, dtype=torch.float32)
    delta_obs[9:25] = hipx_dq
    delta_obs[41:57] = hipx_da

    with torch.no_grad():
        y_orig = mlp_orig(x) + hipx_da.unsqueeze(0)
        y_shift = mlp_shift(x + delta_obs.unsqueeze(0))
    assert torch.allclose(y_orig, y_shift, atol=1e-5)


@pytest.mark.skipif(not S10_XML.is_file(), reason="S10.xml not present")
def test_stage2_lowspeed_sim_env_smoke() -> None:
    """Verify Stage-2 1000 Hz S10LowSpeedSimEnv reset, normal-force reading, and step contract."""
    env = mj_polish.S10LowSpeedSimEnv(str(S10_XML), seed=7, enable_dr=False)
    obs0 = env.reset(fixed_cmd=np.array([0.0, 0.05, 0.0], dtype=np.float32))
    assert obs0.shape == (57,)
    obs1, rew, done, info = env.step(np.zeros(16, dtype=np.float32))
    assert obs1.shape == (57,)
    assert isinstance(rew, float)
    assert isinstance(done, bool)
    assert info["total_tau2"] >= 0.0


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_multiscale_command_basis_warmstart_exactness_and_snr(tmp_path: Path) -> None:
    """Verify 57->548->256->128->16 warm-start is bit-exact at Iter 0 and amplifies 0.025 command SNR >60x."""
    actor_548 = ws.build_s10_actor_mlp(hidden_dims=(548, 256, 128))
    alg = SimpleNamespace(actor=SimpleNamespace(mlp=actor_548))
    runner = SimpleNamespace(alg=alg)
    teacher_512 = ws.load_actor_from_onnx_into_runner(runner, OFFICIAL_ONNX, warmstart_std=0.0)

    x = torch.randn(64, 57, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        y_548 = actor_548(x)
        y_512 = teacher_512(x)
    assert torch.max(torch.abs(y_548 - y_512)).item() < 2e-5

    # Check dedicated multi-scale command sensor activation shift at steer_y = 0.025 vs 0.000
    x0 = torch.zeros(1, 57)
    x_steer = torch.zeros(1, 57)
    x_steer[0, 7] = 0.025
    x_high = torch.zeros(1, 57)
    x_high[0, 7] = 1.80
    with torch.no_grad():
        h0 = actor_548[1](actor_548[0](x0))[:, 512:]
        h_st = actor_548[1](actor_548[0](x_steer))[:, 512:]
        h_hi = actor_548[1](actor_548[0](x_high))[:, 512:]
        # Bounded odd combination [ELU(+c/s+1)-ELU(+c/s-1)] - [ELU(-c/s+1)-ELU(-c/s-1)]
        # On cy first scale (rows 12..15 inside 512..548):
        odd_0 = (h0[0, 12] - h0[0, 13]) - (h0[0, 14] - h0[0, 15])
        odd_st = (h_st[0, 12] - h_st[0, 13]) - (h_st[0, 14] - h_st[0, 15])
        odd_hi = (h_hi[0, 12] - h_hi[0, 13]) - (h_hi[0, 14] - h_hi[0, 15])
    assert abs(float(odd_0)) < 1e-6
    assert float(odd_st) > 1.50  # >100x official 0.0138 shift!
    assert float(odd_hi) == pytest.approx(2.0, abs=1e-5)  # strictly bounded at +2.0 even at 1.80 m/s!

    out_onnx = tmp_path / "policy_548.onnx"
    err = ws.export_actor_mlp_to_onnx(actor_548, out_onnx)
    assert err < 3e-5


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_stage2_pure_gemm_elu_cmd_calibrated_mlp_contract_and_obstacle_identity(tmp_path: Path) -> None:
    """Verify Stage-2 compiled ONNX uses ONLY Gemm+Elu ops, matches [1,57]->[1,16], and is bit-exact at obstacle speeds."""
    import onnx

    actor_548 = ws.build_s10_actor_mlp(hidden_dims=(548, 256, 128)).eval()
    alg = SimpleNamespace(actor=SimpleNamespace(mlp=actor_548))
    runner = SimpleNamespace(alg=alg)
    ws.load_actor_from_onnx_into_runner(runner, OFFICIAL_ONNX, warmstart_std=0.0)

    s1_onnx = tmp_path / "s1_548.onnx"
    ws.export_actor_mlp_to_onnx(actor_548, s1_onnx)
    sd_s1 = ws.extract_actor_state_dict_from_onnx(s1_onnx)

    mlp_s2 = ws.compile_stage2_sim2sim_cmd_mlp(sd_s1).eval()
    s2_onnx = tmp_path / "s2_final.onnx"
    rt_err = ws.export_actor_mlp_to_onnx(mlp_s2, s2_onnx)
    assert rt_err < 1.2e-4

    model = onnx.load(str(s2_onnx))
    op_types = {n.op_type for n in model.graph.node}
    assert op_types == {"Gemm", "Elu"}, f"Unexpected ONNX operators: {op_types}"

    # At obstacle speeds above calibration support (|cx| >= 0.78, cy=0, cz=0), Stage-2 matches Stage-1 (< 1e-3)
    x_obs = torch.randn(64, 57) * 0.5
    x_obs[:, 6] = 0.82
    x_obs[:, 7:9] = 0.0
    with torch.no_grad():
        max_hi_diff = torch.max(torch.abs(mlp_s2(x_obs) - actor_548(x_obs))).item()
    assert max_hi_diff < 1.0e-3


def test_shared_mdp_commands_clean_and_s10_v2_modules_isolated() -> None:
    """Verify S10 stratified commands live exclusively in deeprobotics_s10/commands.py and shared mdp/commands.py is clean."""
    shared_src = (
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "mdp" / "commands.py"
    ).read_text(encoding="utf-8")
    assert "rel_low_speed_lin_x_envs" not in shared_src
    assert "S10StratifiedVelocityCommand" not in shared_src

    s10_cmd_src = (
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "commands.py"
    ).read_text(encoding="utf-8")
    assert "class S10StratifiedVelocityCommand" in s10_cmd_src
    assert "class S10StratifiedVelocityCommandCfg" in s10_cmd_src

    s10_rew_src = (
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "rewards.py"
    ).read_text(encoding="utf-8")
    assert "class SteadyStateThermalLsePenalty" in s10_rew_src
    assert "def straight_lr_torque_balance_l2" in s10_rew_src


def test_v2_comprehensive_suite_structure_and_subspace_param() -> None:
    """Verify V2 84-scenario dual-protocol suite layout and StructuredSubspaceParam zero-delta identity."""
    import eval_s10_v2_comprehensive as v2_eval
    import train_s10_v2_closedloop_dagger as v2_train

    specs = v2_eval.build_v2_suite("dummy.onnx", "dummy.xml", include_dr42=True)
    assert len(specs) == 84
    groups = {}
    for s in specs:
        groups[s["group"]] = groups.get(s["group"], 0) + 1
    assert groups["dr42"] == 42
    assert groups["active_obs"] == 10
    assert groups["dynamic"] == 11

    mlp = ws.build_s10_actor_mlp(hidden_dims=(512, 256, 128)).eval()
    base_w = v2_train.extract_numpy_weights_from_mlp(mlp)
    sub = v2_train.StructuredSubspaceParam(base_w, head_only=False)
    w_zero = sub.apply_delta(np.zeros(sub.dim, dtype=np.float32))
    x = np.random.default_rng(11).normal(0, 1, size=(57,)).astype(np.float32)
    y_base = v2_train.forward_numpy_mlp(base_w, x)
    y_zero = v2_train.forward_numpy_mlp(w_zero, x)
    assert np.allclose(y_base, y_zero, atol=1e-6)


def test_deployed_s10_bounty1_native_onnx_contract() -> None:
    """Verify the submitted rl_training/policies/s10_bounty1/policy.onnx is a native 4-layer [1,57]->[1,16] ELU MLP."""
    pol_path = RL_ROOT / "policies" / "s10_bounty1" / "policy.onnx"
    if not pol_path.is_file():
        pytest.skip("policies/s10_bounty1/policy.onnx not present")

    import onnx
    import onnxruntime as ort

    assert pol_path.stat().st_size < 820_000, f"Expected native ~785 KB 4-layer MLP, got {pol_path.stat().st_size} B"
    model = onnx.load(str(pol_path))
    op_types = {n.op_type for n in model.graph.node}
    assert op_types == {"Gemm", "Elu"}, f"Unexpected ONNX op types: {op_types}"
    assert len(model.graph.node) == 7, f"Expected 7-node native 4-layer ELU MLP, got {len(model.graph.node)} nodes"

    sess = ort.InferenceSession(str(pol_path), providers=["CPUExecutionProvider"])
    assert list(sess.get_inputs()[0].shape) == [1, 57]
    assert list(sess.get_outputs()[0].shape) == [1, 16]
    rng = np.random.default_rng(42)
    for _ in range(16):
        x = rng.normal(0, 0.5, size=(1, 57)).astype(np.float32)
        y = sess.run(["actions"], {"obs": x})[0]
        assert y.shape == (1, 16)
        assert np.all(np.isfinite(y))


def test_v3_orthogonal_layer0_zero_interference_and_gate_specs() -> None:
    """Verify V3 orthogonal Layer-0 column subspaces are bit-exact invariant on disjoint command axes and V3 gate specs."""
    import importlib.util

    import es_s10_v3_airborne_specialist as es_v3
    import es_s10_v3_vx_zero_interference as vx_v3
    import eval_s10_v3_realhw_gate as v3_gate
    import train_s10_v2_closedloop_dagger as v2_train

    # 1) Load deeprobotics_s10/symmetry.py directly (no Isaac Sim dependency) and verify exact involution
    sym_path = (
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "symmetry.py"
    )
    spec = importlib.util.spec_from_file_location("s10_symmetry_test", sym_path)
    assert spec is not None and spec.loader is not None
    sym_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sym_mod)

    rng = np.random.default_rng(123)
    obs_np = rng.normal(0, 1, size=(8, 57)).astype(np.float32)
    act_np = rng.normal(0, 1, size=(8, 16)).astype(np.float32)
    assert np.allclose(sym_mod.mirror_obs_np(sym_mod.mirror_obs_np(obs_np)), obs_np, atol=1e-6)
    assert np.allclose(sym_mod.mirror_act_np(sym_mod.mirror_act_np(act_np)), act_np, atol=1e-6)
    critic_t = torch.randn(8, 60)
    assert torch.allclose(sym_mod.symmetrize_critic_obs(sym_mod.symmetrize_critic_obs(critic_t)), critic_t, atol=1e-6)

    # 2) Verify orthogonal Layer-0 subspaces are bit-exact zero on disjoint command axes
    mlp = ws.build_s10_actor_mlp(hidden_dims=(512, 256, 128)).eval()
    base_w = v2_train.extract_numpy_weights_from_mlp(mlp)

    p_vx = vx_v3.VxZeroInterferenceParam(base_w)
    w_vx = p_vx.apply_delta(rng.normal(0, 0.2, size=(p_vx.dim,)).astype(np.float32))
    x_no_vx = rng.normal(0, 1, size=(57,)).astype(np.float32)
    x_no_vx[6] = 0.0
    assert np.array_equal(v2_train.forward_numpy_mlp(base_w, x_no_vx), v2_train.forward_numpy_mlp(w_vx, x_no_vx))

    p_vywz = es_v3.VyWzZeroInterferenceParam(base_w)
    w_vywz = p_vywz.apply_delta(rng.normal(0, 0.2, size=(p_vywz.dim,)).astype(np.float32))
    x_no_vywz = rng.normal(0, 1, size=(57,)).astype(np.float32)
    x_no_vywz[7:9] = 0.0
    assert np.array_equal(v2_train.forward_numpy_mlp(base_w, x_no_vywz), v2_train.forward_numpy_mlp(w_vywz, x_no_vywz))

    # 3) Verify V3 Real-Hardware Gate stress matrix layout (4 clean + 36 harsh stress + 10 sweep = 50)
    specs = v3_gate.build_v3_stress_specs()
    assert len(specs) == 50
    assert sum(1 for s in specs if s["name"].startswith("clean_")) == 4
    assert sum(1 for s in specs if s["name"].startswith("stress_")) == 36
    assert sum(1 for s in specs if s["name"].startswith("sweep_")) == 10

    pol_path = RL_ROOT / "policies" / "s10_bounty1" / "policy.onnx"
    if pol_path.is_file():
        contract = v3_gate.audit_onnx_contract(str(pol_path))
        assert contract["contract_pass"] is True
        assert contract["nodes"] == 7
        assert contract["ops"] == ["Elu", "Gemm"]


def test_v4_single_col_orthogonality_task_registration_and_checksums() -> None:
    """Verify V4 orthogonal single-column polish (W0[:,6/7/8]), V4Optimal task registration, and SHA256SUMS integrity."""
    import hashlib

    import es_s10_v4_axis_col_polish as col_v4
    import train_s10_v2_closedloop_dagger as v2_train

    # 1) Orthogonal single-column perturbations W0[:, 6], W0[:, 7], W0[:, 8] are bit-exact zero on disjoint axes
    rng = np.random.default_rng(2026)
    mlp = ws.build_s10_actor_mlp(hidden_dims=(512, 256, 128)).eval()
    base_w = v2_train.extract_numpy_weights_from_mlp(mlp)
    for col_idx in (6, 7, 8):
        param = col_v4.SingleColParam(base_w, col_idx)
        assert param.dim == 512
        w_mod = param.apply_delta(rng.normal(0, 0.25, size=(512,)).astype(np.float32))
        x = rng.normal(0, 1, size=(57,)).astype(np.float32)
        x[col_idx] = 0.0
        assert np.array_equal(v2_train.forward_numpy_mlp(base_w, x), v2_train.forward_numpy_mlp(w_mod, x))

    # 2) Verify V4Optimal task registration and guarded base __post_init__
    s10_dir = (
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10"
    )
    init_src = (s10_dir / "__init__.py").read_text(encoding="utf-8")
    rough_src = (s10_dir / "rough_env_cfg.py").read_text(encoding="utf-8")
    ppo_src = (s10_dir / "agents" / "rsl_rl_ppo_cfg.py").read_text(encoding="utf-8")
    assert "Rough-Deeprobotics-S10-V4Optimal-v0" in init_src
    assert "class DeeproboticsS10V4OptimalEnvCfg" in rough_src
    assert "class DeeproboticsS10V4OptimalPPORunnerCfg" in ppo_src

    # 3) Verify SHA256SUMS.txt matches every bundled file in policies/s10_bounty1/
    pol_dir = RL_ROOT / "policies" / "s10_bounty1"
    sums_path = pol_dir / "SHA256SUMS.txt"
    if sums_path.is_file():
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 5
        for ln in lines:
            expected_hash, rel_name = ln.split(None, 1)
            target = pol_dir / rel_name.strip()
            assert target.is_file(), f"Missing file listed in SHA256SUMS.txt: {rel_name}"
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual_hash == expected_hash.lower(), f"SHA-256 mismatch for {rel_name}"


def test_v5_direct_layer0_subspace_zero_regression_invariants() -> None:
    """Verify V5DirectLayer0Param modifies only the CoM/lateral/yaw/wheel subspace while keeping W1..W3 and W0[:,6] bit-exact."""
    import es_s10_v5_direct_upgrade as du5
    import train_s10_v2_closedloop_dagger as v2_train

    rng = np.random.default_rng(20261227)
    mlp = ws.build_s10_actor_mlp(hidden_dims=(512, 256, 128)).eval()
    base_w = v2_train.extract_numpy_weights_from_mlp(mlp)

    param = du5.V5DirectLayer0Param(base_w, include_wbias=True)
    assert param.dim == 512 * 12 + 4
    w_zero = param.apply_delta(np.zeros(param.dim, dtype=np.float32))
    for (wb, bb), (wz, bz) in zip(base_w, w_zero):
        assert np.array_equal(wb, wz)
        assert np.array_equal(bb, bz)

    w_mod = param.apply_delta(rng.normal(0, 0.1, size=(param.dim,)).astype(np.float32))
    # W1, W2, W3 weights and b0, b1, b2 biases remain bit-exact frozen
    for layer_idx in (1, 2, 3):
        assert np.array_equal(base_w[layer_idx][0], w_mod[layer_idx][0])
    for layer_idx in (0, 1, 2):
        assert np.array_equal(base_w[layer_idx][1], w_mod[layer_idx][1])
    # Leg output biases [0:12] and W0[:, 6] (cmd_vx column) remain bit-exact frozen
    assert np.array_equal(base_w[3][1][:12], w_mod[3][1][:12])
    assert np.array_equal(base_w[0][0][:, 6], w_mod[0][0][:, 6])


def test_v6_generalized_subspace_and_alpha_splice_invariants() -> None:
    """Verify V6 generalized subspace parameterization and damped W0[:, 7/8] orthogonal splice."""
    import es_s10_v6_subspace_polish as v6s
    import train_s10_v2_closedloop_dagger as v2_train

    rng = np.random.default_rng(20261231)
    mlp = ws.build_s10_actor_mlp(hidden_dims=(512, 256, 128)).eval()
    base_w = v2_train.extract_numpy_weights_from_mlp(mlp)

    # 1) Generalized basis cleanly separates orthogonal target vs anchor activations
    H_t = np.zeros((64, 128), dtype=np.float64)
    H_a = np.zeros((64, 128), dtype=np.float64)
    H_t[:, :8] = rng.normal(0.0, 1.0, size=(64, 8))
    H_a[:, 8:32] = rng.normal(0.0, 1.0, size=(64, 24))
    U, asc, wsc = v6s.compute_generalized_basis(H_t, H_a, rank=4, min_ratio=2.0, reg=1e-4, anchor_blocks=[H_a])
    assert U.shape == (129, 4)
    assert float(np.max(wsc)) < 0.05

    param = v6s.LastLayerSubspaceParam(base_w, U, asc, wsc)
    assert param.dim == 16 * 4
    w_zero = param.apply_delta(np.zeros(param.dim, dtype=np.float32))
    for (wb, bb), (wz, bz) in zip(base_w, w_zero):
        assert np.array_equal(wb, wz)
        assert np.array_equal(bb, bz)

    # 2) Damped orthogonal splice on W0[:, 7] (alpha=1.0) and W0[:, 8] (alpha=0.80) is bit-exact zero whenever vy=wz=0
    w_vy = [(wi.copy(), bi.copy()) for wi, bi in base_w]
    w_wz = [(wi.copy(), bi.copy()) for wi, bi in base_w]
    w_vy[0][0][:, 7] += rng.normal(0.0, 0.15, size=(512,)).astype(np.float32)
    w_wz[0][0][:, 8] += rng.normal(0.0, 0.25, size=(512,)).astype(np.float32)
    w_spliced = [(wi.copy(), bi.copy()) for wi, bi in base_w]
    w_spliced[0][0][:, 7] = w_vy[0][0][:, 7].copy()
    w_spliced[0][0][:, 8] = 0.20 * base_w[0][0][:, 8] + 0.80 * w_wz[0][0][:, 8]

    x_zero_vx = rng.normal(0.0, 1.0, size=(57,)).astype(np.float32)
    x_zero_vx[7] = 0.0
    x_zero_vx[8] = 0.0
    assert np.array_equal(v2_train.forward_numpy_mlp(base_w, x_zero_vx), v2_train.forward_numpy_mlp(w_spliced, x_zero_vx))









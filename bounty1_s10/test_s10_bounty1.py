# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Local pure-Python/PyTorch unit test suite for DeepRobotics S10 Bounty #1 patches.

Runs completely offline without IsaacLab / Isaac Sim installed.
Usage:
    python patches/test_s10_bounty1.py
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

PATCHES_DIR = pathlib.Path(__file__).resolve().parent
BOUNTY_ROOT = PATCHES_DIR.parent
SRC_ROOT = PATCHES_DIR / "src"
S10_PKG_DIR = (
    SRC_ROOT
    / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_s10"
)
OFFICIAL_ONNX = BOUNTY_ROOT / "repos/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx"
PATCH_FILE = PATCHES_DIR / "rl_training_s10_bounty1.patch"


def _load_s10_submodules():
    """Load patched S10 submodules cleanly as a synthetic package without importing IsaacLab."""
    pkg_name = "_test_s10_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(S10_PKG_DIR)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    loaded = {}
    for mod in ("warmstart_utils", "anchored_ppo", "rewards"):
        fq = f"{pkg_name}.{mod}"
        spec = importlib.util.spec_from_file_location(fq, S10_PKG_DIR / f"{mod}.py")
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        sys.modules[fq] = m
        spec.loader.exec_module(m)
        loaded[mod] = m
    return loaded["warmstart_utils"], loaded["anchored_ppo"], loaded["rewards"]


warmstart_utils, anchored_ppo, s10_rewards = _load_s10_submodules()


# ---------------------------------------------------------------------------
# Lightweight mocks for IsaacLab env & RSL-RL 5.0.1 MLPModel / RolloutStorage
# ---------------------------------------------------------------------------

class _MockScene(dict):
    def __init__(self, num_envs: int, device: str = "cpu"):
        super().__init__()
        self.num_envs = num_envs
        self.env_origins = torch.zeros(num_envs, 3, device=device)
        self.sensors = {}
        self.terrain = SimpleNamespace(
            cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0))),
            terrain_levels=torch.full((num_envs,), 3, dtype=torch.long, device=device),
            last_move_up=None,
            last_move_down=None,
        )

        def _update_origins(env_ids, move_up, move_down):
            self.terrain.last_move_up = move_up.clone()
            self.terrain.last_move_down = move_down.clone()

        self.terrain.update_env_origins = _update_origins


def _make_mock_env(num_envs: int = 8, device: str = "cpu"):
    joint_names = [
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
        "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
    ]
    wheel_bodies = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]

    robot_data = SimpleNamespace(
        root_pos_w=torch.zeros(num_envs, 3, device=device),
        root_lin_vel_b=torch.zeros(num_envs, 3, device=device),
        root_ang_vel_b=torch.zeros(num_envs, 3, device=device),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * num_envs, dtype=torch.float32, device=device),
        joint_pos=torch.zeros(num_envs, 16, device=device),
        default_joint_pos=torch.zeros(num_envs, 16, device=device),
        joint_vel=torch.zeros(num_envs, 16, device=device),
        applied_torque=torch.zeros(num_envs, 16, device=device),
        body_pos_w=torch.zeros(num_envs, 4, 3, device=device),
    )

    friction_log = {}

    def _write_friction(
        joint_friction_coeff,
        joint_dynamic_friction_coeff=None,
        joint_viscous_friction_coeff=None,
        joint_ids=None,
        env_ids=None,
    ):
        friction_log["static"] = joint_friction_coeff.clone()
        friction_log["dynamic"] = joint_dynamic_friction_coeff.clone()
        friction_log["viscous"] = joint_viscous_friction_coeff.clone()

    robot = SimpleNamespace(
        data=robot_data,
        device=torch.device(device),
        num_joints=16,
        joint_names=joint_names,
        find_bodies=lambda name: ([wheel_bodies.index(name)], [name]),
        write_joint_friction_coefficient_to_sim=_write_friction,
        friction_log=friction_log,
    )

    contact_sensor = SimpleNamespace(
        data=SimpleNamespace(
            current_contact_time=torch.ones(num_envs, 4, device=device) * 0.2,
            last_air_time=torch.zeros(num_envs, 4, device=device),
            net_forces_w=torch.tensor([[[0.0, 0.0, 50.0]] * 4] * num_envs, dtype=torch.float32, device=device),
        ),
        find_bodies=lambda name: ([wheel_bodies.index(name)], [name]),
        compute_first_contact=lambda dt: torch.zeros(num_envs, 4, dtype=torch.bool, device=device),
    )
    height_scanner = SimpleNamespace(
        data=SimpleNamespace(ray_hits_w=torch.zeros(num_envs, 16, 3, device=device))
    )
    height_scanner_base = SimpleNamespace(
        data=SimpleNamespace(ray_hits_w=torch.zeros(num_envs, 9, 3, device=device))
    )

    scene = _MockScene(num_envs, device)
    scene["robot"] = robot
    scene["height_scanner"] = height_scanner
    scene["height_scanner_base"] = height_scanner_base
    scene.sensors["contact_forces"] = contact_sensor

    cmd_buf = torch.zeros(num_envs, 3, device=device)
    cmd_mgr = SimpleNamespace(get_command=lambda name: cmd_buf)
    act_mgr = SimpleNamespace(action=torch.zeros(num_envs, 16, device=device))

    env = SimpleNamespace(
        num_envs=num_envs,
        device=device,
        step_dt=0.02,
        common_step_counter=10,
        max_episode_length_s=20.0,
        episode_length_buf=torch.full((num_envs,), 10, dtype=torch.long, device=device),
        scene=scene,
        command_manager=cmd_mgr,
        action_manager=act_mgr,
        obs_buf={"policy": torch.zeros(num_envs, 57, device=device)},
        _cmd_buf=cmd_buf,
        _mock_gait_level=1.0,
    )
    return env


class _MockTensorDict(dict):
    def __init__(self, mapping: dict[str, torch.Tensor]):
        super().__init__(mapping)
        first = next(iter(mapping.values()))
        self.batch_size = (first.shape[0],)


class _MockGaussianDist(nn.Module):
    def __init__(self, dim: int, init_std: float = 0.25):
        super().__init__()
        self.log_std_param = nn.Parameter(torch.log(torch.full((dim,), init_std)))
        self._dist = None

    def update(self, mean: torch.Tensor):
        std = torch.exp(self.log_std_param).expand_as(mean)
        self._dist = torch.distributions.Normal(mean, std)

    def sample(self) -> torch.Tensor:
        return self._dist.sample()

    @property
    def mean(self) -> torch.Tensor:
        return self._dist.mean

    @property
    def std(self) -> torch.Tensor:
        return self._dist.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self._dist.entropy().sum(dim=-1)

    @property
    def params(self):
        return (self.mean, self.std)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self._dist.log_prob(actions).sum(dim=-1)

    def kl_divergence(self, old_params, new_params) -> torch.Tensor:
        old_d = torch.distributions.Normal(*old_params)
        new_d = torch.distributions.Normal(*new_params)
        return torch.distributions.kl_divergence(old_d, new_d).sum(dim=-1)


class _MockActorMLP(nn.Module):
    is_recurrent = False

    def __init__(self, obs_dim: int = 57, action_dim: int = 16, hidden=(512, 256, 128), init_std: float = 0.25):
        super().__init__()
        layers: list[nn.Module] = []
        d_in = obs_dim
        for h in hidden:
            layers.append(nn.Linear(d_in, h))
            layers.append(nn.ELU())
            d_in = h
        layers.append(nn.Linear(d_in, action_dim))
        self.mlp = nn.Sequential(*layers)
        self.distribution = _MockGaussianDist(action_dim, init_std=init_std)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
        out = self.mlp(obs["policy"])
        if stochastic_output:
            self.distribution.update(out)
            return self.distribution.sample()
        return out

    @property
    def output_mean(self):
        return self.distribution.mean

    @property
    def output_std(self):
        return self.distribution.std

    @property
    def output_entropy(self):
        return self.distribution.entropy

    @property
    def output_distribution_params(self):
        return self.distribution.params

    def get_output_log_prob(self, actions):
        return self.distribution.log_prob(actions)

    def get_kl_divergence(self, old_p, new_p):
        return self.distribution.kl_divergence(old_p, new_p)


class _MockCriticMLP(nn.Module):
    is_recurrent = False

    def __init__(self, critic_dim: int = 247):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(critic_dim, 64), nn.ELU(), nn.Linear(64, 1))

    def forward(self, obs, masks=None, hidden_state=None):
        return self.mlp(obs["critic"])


class _MockStorage:
    def __init__(self, batches):
        self._batches = batches
        self.cleared = False

    def mini_batch_generator(self, num_mini_batches, num_learning_epochs):
        for _ in range(num_learning_epochs):
            for b in self._batches:
                yield b

    def clear(self):
        self.cleared = True


# ---------------------------------------------------------------------------
# Unit Test Suite
# ---------------------------------------------------------------------------

class TestS10Bounty1(unittest.TestCase):
    def test_01_onnx_warmstart_and_export_roundtrip(self):
        self.assertTrue(OFFICIAL_ONNX.is_file(), f"Missing official ONNX: {OFFICIAL_ONNX}")
        weights = warmstart_utils.extract_mlp_weights_from_onnx(str(OFFICIAL_ONNX))
        self.assertEqual([w.shape for w, _ in weights], [(512, 57), (256, 512), (128, 256), (16, 128)])

        # Load into mock RSL-RL 5.0.1 actor and verify exact parity (< 1e-5), including on CUDA w/ TF32 enabled!
        actor = _MockActorMLP()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            actor = actor.to("cuda")
        per_joint_std = [0.20] * 12 + [0.28] * 4
        max_diff = warmstart_utils.load_onnx_into_rsl_rl_actor(
            actor, str(OFFICIAL_ONNX), init_std=per_joint_std, verify_ort=True
        )
        self.assertLess(max_diff, 1e-5)
        loaded_std = torch.exp(actor.distribution.log_std_param).detach().cpu().numpy()
        np.testing.assert_allclose(loaded_std[:12], 0.20, atol=1e-5)
        np.testing.assert_allclose(loaded_std[12:], 0.28, atol=1e-5)

        # Save RSL-RL 5.0.1 actor_state_dict -> export back to ONNX -> verify contract & bit parity
        with tempfile.TemporaryDirectory() as td:
            pt_path = os.path.join(td, "warmstart.pt")
            onnx_out = os.path.join(td, "exported.onnx")
            sd = warmstart_utils.build_rsl_rl_actor_state_dict_from_onnx(str(OFFICIAL_ONNX), init_std=0.22)
            self.assertIn("mlp.0.weight", sd)
            self.assertIn("mlp.6.bias", sd)
            self.assertIn("distribution.log_std_param", sd)
            torch.save({"actor_state_dict": sd, "iter": 0, "infos": {"warmstart_actor_only": True}}, pt_path)

            report = warmstart_utils.export_checkpoint_to_onnx(pt_path, onnx_out, opset_version=17, verify_ort=True)
            self.assertLess(report["max_abs_diff"], 1e-5)
            self.assertEqual(report["inputs"], [("obs", [1, 57], "tensor(float)")])
            self.assertEqual(report["outputs"], [("actions", [1, 16], "tensor(float)")])
            self.assertFalse(os.path.exists(onnx_out + ".data"))

            # Verify exported ONNX matches official factory ONNX on 32 random inputs
            import onnxruntime as ort

            s_orig = ort.InferenceSession(str(OFFICIAL_ONNX), providers=["CPUExecutionProvider"])
            s_exp = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
            rng = np.random.default_rng(7)
            xs = rng.normal(0.0, 0.8, size=(32, 57)).astype(np.float32)
            diff = max(
                float(np.max(np.abs(s_orig.run(["actions"], {"obs": xs[i : i + 1]})[0] - s_exp.run(["actions"], {"obs": xs[i : i + 1]})[0])))
                for i in range(32)
            )
            self.assertLess(diff, 1e-5)

    def test_02_frozen_factory_teacher_axis_aware_gating(self):
        teacher = warmstart_utils.FrozenFactoryTeacher(str(OFFICIAL_ONNX), device="cpu")
        teacher.train(True)  # Must remain frozen & eval
        self.assertFalse(teacher.mlp.training)
        for p in teacher.parameters():
            self.assertFalse(p.requires_grad)

        cmds = torch.tensor(
            [
                [0.0, 0.0, 0.0],     # 0: zero -> 0.0 (zero_cmd_anchor=0.0 so zero drift is unconstrained!)
                [0.05, 0.0, 0.0],    # 1: low X -> 0.0
                [0.0, 0.05, 0.0],    # 2: low Y -> 0.0
                [0.0, 0.0, 0.05],    # 3: low Yaw -> 0.0
                [0.0, 0.38, 0.0],    # 4: bridge Y (below Wave 5 cmd_y_low=0.42; Factory -Y dead at 0.36!) -> 0.0
                [0.0, 0.0, 0.60],    # 5: bridge Yaw (below Wave 5 cmd_w_low=0.64; Factory +Yaw weak at 0.50..0.60!) -> 0.0
                [0.50, 0.0, 0.0],    # 6: nominal X=0.50 -> 1.0
                [1.00, 0.0, 0.0],    # 7: high X=1.00 -> 1.0
                [0.0, 0.52, 0.0],    # 8: high Y=0.52 -> 1.0 (above Factory deadzone!)
                [0.0, 0.0, 0.80],    # 9: high Yaw=0.80 -> 1.0 (above Factory deadzone!)
            ],
            dtype=torch.float32,
        )
        flat_rough = torch.zeros(cmds.shape[0])
        alpha_flat = teacher.compute_anchor_weight(cmds, terrain_roughness=flat_rough)

        self.assertAlmostEqual(float(alpha_flat[0]), 0.0, places=5)
        for idx in (1, 2, 3, 4, 5):
            self.assertAlmostEqual(float(alpha_flat[idx]), 0.0, places=5, msg=f"idx={idx} should be unanchored")
        for idx in (6, 7, 8, 9):
            self.assertAlmostEqual(float(alpha_flat[idx]), 1.0, places=5, msg=f"idx={idx} should be fully anchored")

        # Obstacle terrain (0.20m step span) must boost obstacle anchor ONLY on fast forward/backward X
        # (|vx| >= 0.55); low-speed commands AND deadzone Y/Yaw (0.36 / 0.55) MUST stay strictly 0.0!
        obs_cmds = torch.tensor(
            [[0.60, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.36, 0.0], [0.0, 0.0, 0.55]],
            dtype=torch.float32,
        )
        obs_rough = torch.tensor([0.20, 0.20, 0.20, 0.20], dtype=torch.float32)
        alpha_obs = teacher.compute_anchor_weight(obs_cmds, terrain_roughness=obs_rough)
        self.assertAlmostEqual(float(alpha_obs[0]), 1.0, places=5)
        self.assertAlmostEqual(float(alpha_obs[1]), 0.0, places=5)
        self.assertAlmostEqual(float(alpha_obs[2]), 0.0, places=5)
        self.assertAlmostEqual(float(alpha_obs[3]), 0.0, places=5)

        # Wave 5 anchor hinge: per-sample weighted squared error <= 0.025 MUST yield strictly 0.0 loss & grad!
        obs_h = torch.zeros(2, 57)
        obs_h[:, 5] = -1.0
        obs_h[:, 6] = 1.0  # alpha = 1.0
        with torch.no_grad():
            t_act = teacher.predict(obs_h)
        # Row 0: small delta (16 * 0.01^2 * <=1.25 = 0.002 < 0.025 -> inside hinge!)
        # Row 1: large delta (16 * 0.20^2 >= 0.64 > 0.025 -> outside hinge!)
        pred_h = t_act.clone()
        pred_h[0] += 0.01
        pred_h[1] += 0.20
        pred_h.requires_grad_(True)
        loss_h, _ = teacher.compute_anchor_loss(obs_h, pred_h, anchor_mse_hinge=0.025)
        self.assertGreater(float(loss_h.item()), 0.0)
        loss_h.backward()
        self.assertEqual(float(pred_h.grad[0].abs().sum()), 0.0)
        self.assertGreater(float(pred_h.grad[1].abs().sum()), 0.0)

    def test_03_critic_warmup_and_anchored_ppo_gradients(self):
        torch.manual_seed(0)
        actor = _MockActorMLP(init_std=0.22)
        warmstart_utils.load_onnx_into_rsl_rl_actor(actor, str(OFFICIAL_ONNX), init_std=0.22, verify_ort=False)
        # Perturb actor slightly so teacher anchor loss > 0 after warmup
        with torch.no_grad():
            actor.mlp[6].bias.add_(0.25)
        critic = _MockCriticMLP(critic_dim=247)

        B = 16
        obs_pol = torch.randn(B, 57) * 0.2
        obs_pol[:, 5] = -1.0
        obs_pol[:8, 6:9] = torch.tensor([1.0, 0.0, 0.0])  # high speed -> alpha = 1.0
        obs_pol[8:, 6:9] = torch.tensor([0.05, 0.0, 0.0])  # low speed -> alpha = 0.0
        obs_crit = torch.zeros(B, 247)
        obs_td = _MockTensorDict({"policy": obs_pol, "critic": obs_crit})

        with torch.no_grad():
            actions = actor(obs_td, stochastic_output=True)
            old_lp = actor.get_output_log_prob(actions).unsqueeze(-1)
            old_params = tuple(p.detach().clone() for p in actor.output_distribution_params)
            vals = critic(obs_td)

        batch = SimpleNamespace(
            observations=obs_td,
            actions=actions,
            old_actions_log_prob=old_lp,
            old_distribution_params=old_params,
            values=vals,
            returns=torch.ones(B, 1),
            advantages=torch.zeros(B, 1),  # zero RL advantage isolates anchor gradient!
            masks=None,
            hidden_states=(None, None),
        )
        storage = _MockStorage([batch])
        ppo = anchored_ppo.S10AnchoredPPO(
            actor=actor,
            critic=critic,
            storage=storage,
            num_learning_epochs=2,
            num_mini_batches=1,
            learning_rate=1e-3,
            schedule="fixed",
            critic_warmup_iters=2,
            teacher_onnx_path=str(OFFICIAL_ONNX),
            teacher_anchor_coef=2.0,
            min_action_std=0.05,
            min_leg_action_std=0.18,
            min_wheel_action_std=0.06,
            max_action_std=0.45,
            device="cpu",
        )

        actor_snap = [p.detach().clone() for p in actor.parameters()]
        critic_snap = [p.detach().clone() for p in critic.parameters()]

        # Iterations 0 and 1: critic warmup -> actor MUST be bit-exact unchanged!
        for _ in range(2):
            losses = ppo.update()
            self.assertEqual(losses["surrogate"], 0.0)
            self.assertEqual(losses["teacher_anchor"], 0.0)
            self.assertTrue(storage.cleared)
            for p_old, p_now in zip(actor_snap, actor.parameters()):
                self.assertTrue(torch.equal(p_old, p_now), "Actor parameter mutated during critic warmup!")

        critic_changed = any(not torch.equal(p_old, p_now) for p_old, p_now in zip(critic_snap, critic.parameters()))
        self.assertTrue(critic_changed, "Critic failed to update during critic warmup!")

        # Measure teacher MSE before & after post-warmup anchored update
        with torch.no_grad():
            mse_before = (actor.mlp(obs_pol[:8]) - ppo.teacher.predict(obs_pol[:8])).pow(2).mean().item()
        losses_post = ppo.update()
        self.assertGreater(losses_post["teacher_anchor"], 0.0)
        with torch.no_grad():
            mse_after = (actor.mlp(obs_pol[:8]) - ppo.teacher.predict(obs_pol[:8])).pow(2).mean().item()
        self.assertLess(mse_after, mse_before, "Anchored PPO failed to pull nominal-speed actions toward teacher!")

        # Verify split leg/wheel std bounds clamping
        with torch.no_grad():
            actor.distribution.log_std_param.fill_(math.log(0.02))
        ppo._clamp_actor_std()
        std_now = torch.exp(actor.distribution.log_std_param)
        self.assertTrue(torch.allclose(std_now[:12], torch.full((12,), 0.18), atol=1e-5))
        self.assertTrue(torch.allclose(std_now[12:], torch.full((4,), 0.06), atol=1e-5))
        self.assertTrue(torch.all(std_now <= 0.45 + 1e-6))

    def test_04_bug2_stand_still_and_zero_brake(self):
        env = _make_mock_env(num_envs=4)
        env._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.0, 0.0],    # zero
                [0.05, 0.0, 0.0],   # low X
                [0.0, 0.05, 0.0],   # low Y
                [0.0, 0.0, 0.05],   # low Yaw (broken in official!)
            ]
        )
        env.scene["robot"].data.joint_pos[:, :12] = 0.2
        env.scene["robot"].data.root_lin_vel_b[:, 0] = 0.006  # PR #47-like drift
        env.scene["robot"].data.joint_vel[:, 12:] = 0.5

        leg_cfg = SimpleNamespace(name="robot", joint_ids=list(range(12)))
        wheel_cfg = SimpleNamespace(name="robot", joint_ids=list(range(12, 16)))
        robot_cfg = SimpleNamespace(name="robot")

        r_stand = s10_rewards.stand_still_joint_deviation_l1_full_cmd(env, "base_velocity", leg_cfg)
        self.assertGreater(float(r_stand[0]), 2.0)
        self.assertEqual(float(r_stand[1]), 0.0)
        self.assertEqual(float(r_stand[2]), 0.0)
        self.assertEqual(float(r_stand[3]), 0.0)  # Bug #2 yaw-lock fixed!

        r_brake = s10_rewards.zero_cmd_velocity_brake(
            env, "base_velocity", robot_cfg, wheel_asset_cfg=wheel_cfg, height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertGreater(float(r_brake[0]), 0.01)
        self.assertTrue(torch.all(r_brake[1:] == 0.0))

        # Must turn OFF on steep slope (25 deg: cos(25)=0.906 < 0.985) so slope rolling never jams legs
        env.scene["robot"].data.projected_gravity_b[0] = torch.tensor([0.42, 0.0, -0.906])
        r_brake_slope = s10_rewards.zero_cmd_velocity_brake(
            env, "base_velocity", robot_cfg, wheel_asset_cfg=wheel_cfg, height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertEqual(float(r_brake_slope[0]), 0.0)

        # Verify sharp positive zero_cmd_stillness_exp cliff (high at standstill, ~0 at factory 0.019 m/s drift, 0 on slope/non-zero)
        env2 = _make_mock_env(num_envs=4)
        env2._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.0, 0.0],   # 0: true flat standstill -> ~1.0
                [0.0, 0.0, 0.0],   # 1: factory -0.019 m/s creep -> ~0.0
                [0.0, 0.0, 0.0],   # 2: 25 deg slope -> 0.0
                [0.05, 0.0, 0.0],  # 3: non-zero cmd -> 0.0
            ]
        )
        env2.scene["robot"].data.root_lin_vel_b[1, 0] = -0.019
        env2.scene["robot"].data.joint_vel[1, 12:] = -0.18
        env2.scene["robot"].data.projected_gravity_b[2] = torch.tensor([0.42, 0.0, -0.906])
        r_still = s10_rewards.zero_cmd_stillness_exp(
            env2, "base_velocity", robot_cfg, wheel_asset_cfg=wheel_cfg, height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertGreater(float(r_still[0]), 0.99)
        self.assertLess(float(r_still[1]), 0.02)
        self.assertEqual(float(r_still[2]), 0.0)
        self.assertEqual(float(r_still[3]), 0.0)

    def test_05_bug3_posture_penalty_5x_and_turn_side_relief(self):
        env = _make_mock_env(num_envs=4)
        env._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.0, 0.0],    # zero -> 5x
                [0.05, 0.0, 0.0],   # low X -> 1x
                [0.0, 0.05, 0.0],   # low Y -> 0.2x relief
                [0.0, 0.0, 0.05],   # low Yaw -> 0.2x relief
            ]
        )
        env.scene["robot"].data.joint_pos[:, :4] = 0.1
        hip_cfg = SimpleNamespace(name="robot", joint_ids=[0, 1, 2, 3])
        hs_cfg = SimpleNamespace(name="height_scanner_base")

        r_base = s10_rewards.joint_pos_penalty_s10(env, "base_velocity", hip_cfg)
        self.assertAlmostEqual(float(r_base[0] / r_base[1]), 5.0, places=5)
        self.assertAlmostEqual(float(r_base[1]), float(r_base[2]), places=5)
        self.assertAlmostEqual(float(r_base[1]), float(r_base[3]), places=5)

        r_ts = s10_rewards.joint_pos_penalty_turn_side(env, "base_velocity", hip_cfg, sensor_cfg=hs_cfg)
        self.assertAlmostEqual(float(r_ts[2] / r_ts[1]), 0.2, places=5)
        self.assertAlmostEqual(float(r_ts[3] / r_ts[1]), 0.2, places=5)

        # High terrain (> 0.06m) applies extra 0.1x relief
        env.scene["height_scanner_base"].data.ray_hits_w[..., 2] = 0.12
        r_hi = s10_rewards.joint_pos_penalty_turn_side(env, "base_velocity", hip_cfg, sensor_cfg=hs_cfg)
        self.assertAlmostEqual(float(r_hi[1] / r_ts[1]), 0.1, places=5)

    def test_06_bug5_fine_tracking_and_progress_alignment(self):
        env = _make_mock_env(num_envs=5)
        env._cmd_buf[:] = torch.tensor(
            [
                [0.05, 0.0, 0.0],  # 0: stalled (v=0.0)
                [0.05, 0.0, 0.0],  # 1: half-speed PR#48 (v=0.025)
                [0.05, 0.0, 0.0],  # 2: bullseye (v=0.050)
                [0.05, 0.0, 0.0],  # 3: overspeed (v=0.085)
                [0.50, 0.0, 0.0],  # 4: nominal -> fine kernel faded to 0
            ]
        )
        env.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([0.0, 0.025, 0.05, 0.085, 0.50])

        # Verify zero-baseline fine tracking: strictly 0.0 when stalled (v=0), huge gain at bullseye!
        r_fine = s10_rewards.track_lin_vel_xy_fine_exp(env, "base_velocity", std=0.032, zero_baseline=True)
        coarse_gain = 1.0 - math.exp(-(0.05**2) / 0.15)
        fine_gain = float(r_fine[2] - r_fine[0])
        self.assertAlmostEqual(float(r_fine[0]), 0.0, places=6)  # ZERO standstill bribe!
        self.assertGreater(float(r_fine[1]), 0.35)
        self.assertGreater(fine_gain / coarse_gain, 50.0)
        self.assertAlmostEqual(float(r_fine[4]), 0.0, places=5)

        r_prog = s10_rewards.low_speed_progress_alignment(env, "base_velocity")
        self.assertAlmostEqual(float(r_prog[0]), 0.0, places=5)
        self.assertAlmostEqual(float(r_prog[1]), 0.5, places=5)
        self.assertAlmostEqual(float(r_prog[2]), 1.0, places=5)
        self.assertLess(float(r_prog[3]), float(r_prog[2]))  # overspeed penalized
        self.assertAlmostEqual(float(r_prog[4]), 0.0, places=5)

    def test_07_pure_axis_yaw_decoupling_and_orthogonal_drift(self):
        env = _make_mock_env(num_envs=7)
        env._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.05, 0.0],  # 0: flat pure low Y MOVING with PR#47 yaw coupling (-0.037 rad/s)
                [0.0, 0.05, 0.0],  # 1: flat pure low Y MOVING with clean yaw (+0.002 rad/s, inside deadband!)
                [0.0, 0.0, 0.05],  # 2: pure Yaw (must NOT penalize intentional wz!)
                [0.05, 0.0, 0.0],  # 3: flat pure low X MOVING with lateral drift vy=0.03
                [0.0, 0.40, 0.0],  # 4: nominal vy=0.40 -> MUST be 0 (never inhibit stepping!)
                [0.0, 0.05, 0.0],  # 5: low Y on rough obstacle (h_span=0.12m) -> MUST be 0!
                [0.0, 0.05, 0.0],  # 6: flat pure low Y FROZEN at v=0 -> MUST get 0.0 standstill bribe!
            ]
        )
        env.scene["robot"].data.root_ang_vel_b[:, 2] = torch.tensor([-0.037, 0.002, 0.05, 0.0, -0.15, -0.15, 0.0])
        env.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
        env.scene["robot"].data.root_lin_vel_b[:, 1] = torch.tensor([0.05, 0.05, 0.02, 0.03, 0.40, 0.05, 0.0])
        env.scene["height_scanner"].data.ray_hits_w[5, 0, 2] = 0.12  # obstacle in env 5
        hs_cfg = SimpleNamespace(name="height_scanner")

        r_exp = s10_rewards.pure_axis_yaw_decoupling_exp(env, "base_velocity", std=0.015, height_sensor_cfg=hs_cfg)
        r_hub = s10_rewards.pure_axis_yaw_huber_penalty(env, "base_velocity", huber_eps=0.002, height_sensor_cfg=hs_cfg)

        self.assertLess(float(r_exp[0]), 0.01)    # PR #47 crushed
        self.assertGreater(float(r_exp[1]), 1.40) # Clean moving yaw rewarded
        self.assertGreater(float(r_hub[0]), 0.04) # PR #47 penalized
        self.assertEqual(float(r_hub[1]), 0.0)    # Within 0.003 deadband -> zero penalty!
        self.assertEqual(float(r_exp[2]), 0.0)    # Pure yaw not suppressed
        self.assertEqual(float(r_hub[2]), 0.0)
        self.assertEqual(float(r_exp[4]), 0.0)    # Nominal vy=0.40 completely exempt!
        self.assertEqual(float(r_hub[4]), 0.0)
        self.assertEqual(float(r_exp[5]), 0.0)    # Rough/obstacle terrain completely exempt!
        self.assertEqual(float(r_hub[5]), 0.0)
        self.assertEqual(float(r_exp[6]), 0.0)    # Frozen v=0 earns strictly 0.0 standstill bribe!

        r_orth = s10_rewards.pure_axis_orthogonal_vel_exp(env, "base_velocity", height_sensor_cfg=hs_cfg)
        self.assertAlmostEqual(float(r_orth[1]), 1.0, places=5)
        self.assertLess(float(r_orth[3]), 0.15)
        self.assertEqual(float(r_orth[4]), 0.0)
        self.assertEqual(float(r_orth[5]), 0.0)
        self.assertEqual(float(r_orth[6]), 0.0)   # Frozen v=0 earns strictly 0.0 standstill bribe!

    def test_08_per_joint_16dof_thermal_balance_and_spike_safety(self):
        env = _make_mock_env(num_envs=4)
        # Env 0: hl_hipx = 6.5 Nm (below 0.92 * 7.25 = 6.67 Nm factory left-COM budget -> ZERO excess!)
        env.scene["robot"].data.applied_torque[0, 6] = 6.5
        # Env 1: hl_hipy = 6.5 Nm (ABOVE 0.92 * 5.76 = 5.30 Nm factory budget -> penalized!)
        env.scene["robot"].data.applied_torque[1, 7] = 6.5
        # Env 2: extreme 50 Nm stair impact spike (must stay finite & bounded)
        env.scene["robot"].data.applied_torque[2, :12] = 50.0
        env.scene["robot"].data.applied_torque[2, 12:] = 14.0
        # Env 3: same as Env 1 but on obstacle terrain (h_span=0.12m) -> attenuated to 0.2x
        env.scene["robot"].data.applied_torque[3, 7] = 6.5
        env.scene["height_scanner"].data.ray_hits_w[3, 0, 2] = 0.12

        leg_cfg = SimpleNamespace(name="robot", joint_ids=list(range(12)))
        wheel_cfg = SimpleNamespace(name="robot", joint_ids=list(range(12, 16)))
        hs_cfg = SimpleNamespace(name="height_scanner")
        r_therm = s10_rewards.joint_torque_per_joint_balance(env, leg_cfg, wheel_cfg, height_sensor_cfg=hs_cfg)

        self.assertTrue(torch.all(torch.isfinite(r_therm)))
        self.assertEqual(float(r_therm[0]), 0.0)
        self.assertGreater(float(r_therm[1]), 0.04)
        self.assertLess(float(r_therm[2]), 10.0)
        self.assertAlmostEqual(float(r_therm[3] / r_therm[1]), 0.2, places=5)

        # Also verify feet_air_time_low_y_yaw touchdown catalyst gating
        env_step = _make_mock_env(num_envs=5)
        env_step._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.0, 0.0],    # 0: zero -> 0
                [0.05, 0.0, 0.0],   # 1: pure X -> 0
                [0.0, 0.05, 0.0],   # 2: low Y -> active!
                [0.0, 0.0, 0.05],   # 3: low Yaw -> active!
                [0.0, 0.45, 0.0],   # 4: nominal Y -> 0
            ]
        )
        cs = env_step.scene.sensors["contact_forces"]
        cs.data.last_air_time[:, 0] = 0.12
        cs.compute_first_contact = lambda dt: torch.tensor([[True, False, False, False]] * 5)
        r_air = s10_rewards.feet_air_time_low_y_yaw(env_step, "base_velocity", SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3]))
        self.assertEqual(float(r_air[0]), 0.0)
        self.assertEqual(float(r_air[1]), 0.0)
        self.assertAlmostEqual(float(r_air[2]), 0.08, places=5)
        self.assertAlmostEqual(float(r_air[3]), 0.08, places=5)
        self.assertEqual(float(r_air[4]), 0.0)

    def test_09_bug4_rotation_gait_and_anti_lift_x(self):
        env = _make_mock_env(num_envs=3)
        env._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.0, 0.0],   # 0: zero
                [0.0, 0.0, 0.05],  # 1: low yaw (BROKEN with official > 0.05!)
                [0.0, 0.0, 0.50],  # 2: nominal yaw
            ]
        )
        # Group A (fl=0, hr=3) grounded; Group B (fr=1, hl=2) lifted 3cm (> 2.2cm low target, < 5cm high target)
        env.scene.sensors["contact_forces"].data.current_contact_time[:, [0, 3]] = 0.2
        env.scene.sensors["contact_forces"].data.current_contact_time[:, [1, 2]] = 0.0
        env.scene["robot"].data.body_pos_w[:, [1, 2], 2] = 0.03

        scfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        acfg = SimpleNamespace(name="robot")
        r_rot = s10_rewards.rotation_gait_status_s10(
            env, "base_velocity", scfg, acfg, ["fl_wheel", "hr_wheel"], ["fr_wheel", "hl_wheel"]
        )
        self.assertEqual(float(r_rot[0]), 0.0)
        self.assertAlmostEqual(float(r_rot[1]), 0.35, places=5)  # Full 1.0 ramp at 0.05 (3cm >= 2.2cm)
        self.assertAlmostEqual(float(r_rot[2]), 0.6, places=5)   # Smooth partial ramp at 0.50 (3cm / 5cm = 0.6)!

        # Stepping catalyst: static 4-wheel leaning MUST earn 0.0 (no lean hack!), true lift earns clearance!
        env_cat = _make_mock_env(num_envs=5)
        env_cat._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.05, 0.0],  # 0: static 4-wheel stand -> 0.0
                [0.0, 0.05, 0.0],  # 1: static 4-wheel diagonal lean (no foot lifted!) -> MUST be 0.0!
                [0.0, 0.0, 0.05],  # 2: diagonal foot lifted 2cm (contact=0 on group B), stalled -> 1.0!
                [0.0, 0.0, 0.05],  # 3: same lift, already tracking target wz=0.05 -> attenuated to 0.25!
                [0.05, 0.0, 0.0],  # 4: pure X -> strictly 0.0!
            ]
        )
        nf = env_cat.scene.sensors["contact_forces"].data.net_forces_w
        nf[1, [0, 3], 2] = 80.0
        nf[1, [1, 2], 2] = 20.0
        # Envs 2 & 3 actually lift group B (fr=1, hl=2) off the ground
        env_cat.scene.sensors["contact_forces"].data.current_contact_time[2:4, [1, 2]] = 0.0
        env_cat.scene["robot"].data.body_pos_w[2:4, [1, 2], 2] = 0.02
        env_cat.scene["robot"].data.root_ang_vel_b[3, 2] = 0.05
        r_cat = s10_rewards.low_speed_y_yaw_stepping_catalyst(
            env_cat, "base_velocity", scfg, acfg, ["fl_wheel", "hr_wheel"], ["fr_wheel", "hl_wheel"]
        )
        self.assertAlmostEqual(float(r_cat[0]), 0.0, places=5)
        self.assertAlmostEqual(float(r_cat[1]), 0.0, places=5)   # Static lean hack eliminated!
        self.assertAlmostEqual(float(r_cat[2]), 1.0, places=5)   # True diagonal lift while stalled
        self.assertAlmostEqual(float(r_cat[3]), 0.25, places=5)  # Attenuated once velocity tracks target!
        self.assertEqual(float(r_cat[4]), 0.0)                   # Pure X strictly 0!

        # Anti-lift pure-X test: active on flat low-X, off on obstacle terrain and off on low-Y
        env._cmd_buf[:] = torch.tensor([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]])
        env.scene["height_scanner"].data.ray_hits_w[1, 0, 2] = 0.12  # obstacle in env 1
        r_anti = s10_rewards.anti_lift_low_speed_x_penalty(
            env, "base_velocity", scfg, height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertAlmostEqual(float(r_anti[0]), 0.5, places=5)  # 2/4 feet in air on flat low-X
        self.assertEqual(float(r_anti[1]), 0.0)  # obstacle terrain exempt
        self.assertEqual(float(r_anti[2]), 0.0)  # pure-Y exempt

    def test_10_stiction_zero_viscous_and_curriculum_no_demote(self):
        env = _make_mock_env(num_envs=32)
        acfg = SimpleNamespace(name="robot", joint_ids=list(range(16)))
        s10_rewards.randomize_joint_stiction(env, None, acfg, stiction_range=(0.1, 0.5), dynamic_ratio=0.7)
        log = env.scene["robot"].friction_log
        self.assertTrue(torch.all((log["static"] >= 0.1) & (log["static"] <= 0.5)))
        torch.testing.assert_close(log["dynamic"], log["static"] * 0.7)
        self.assertTrue(torch.all(log["viscous"] == 0.0))

        # Curriculum must NOT demote low-speed envs even when distance == 0
        env._cmd_buf[0] = torch.tensor([0.05, 0.0, 0.0])  # low-speed -> ineligible for demotion
        env._cmd_buf[1] = torch.tensor([1.0, 0.0, 0.0])   # high-speed, distance=0 -> demote!
        env._cmd_buf[2] = torch.tensor([1.0, 0.0, 0.0])   # high-speed, distance=5m -> promote!
        env.scene["robot"].data.root_pos_w[2, 0] = 5.0
        s10_rewards.terrain_levels_vel_s10(env, torch.arange(3), SimpleNamespace(name="robot"), min_eval_cmd=0.30)
        self.assertFalse(bool(env.scene.terrain.last_move_down[0]))
        self.assertTrue(bool(env.scene.terrain.last_move_down[1]))
        self.assertTrue(bool(env.scene.terrain.last_move_up[2]))

    def test_11_command_stratified_sampling_distribution(self):
        # Load _sample_signed_low_speed from patched commands.py text safely without isaaclab imports
        cmd_src = (
            SRC_ROOT / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/commands.py"
        ).read_text(encoding="utf-8")
        m = re.search(r"def _sample_signed_low_speed.*?(?=\nclass )", cmd_src, re.S)
        self.assertIsNotNone(m)
        ns = {"torch": torch}
        exec(m.group(0), ns)
        sample_fn = ns["_sample_signed_low_speed"]

        torch.manual_seed(42)
        vals = sample_fn(20000, (0.025, 0.28), 0.45, (0.04, 0.065), "cpu")
        abs_v = torch.abs(vals)
        self.assertTrue(torch.all((abs_v >= 0.025) & (abs_v <= 0.28)))
        # Both positive and negative signs balanced near 50/50
        pos_frac = float((vals > 0).float().mean())
        self.assertGreater(pos_frac, 0.48)
        self.assertLess(pos_frac, 0.52)
        # Focus band [0.04, 0.065] gets > 45% density
        focus_frac = float(((abs_v >= 0.04) & (abs_v <= 0.065)).float().mean())
        self.assertGreater(focus_frac, 0.45)

        # Confirm pure low-speed yaw forces is_heading_env = False (no P-control overwrite!)
        self.assertIn("self.is_heading_env[ids_low_ang] = False", cmd_src)
        # Confirm backwards-compatible defaults in UniformThresholdVelocityCommandCfg
        self.assertIn("lin_vel_threshold: float = 0.2", cmd_src)
        self.assertIn("rel_low_lin_x_envs: float = 0.0", cmd_src)

    def test_12_patch_scope_cleanliness_and_git_apply_check(self):
        self.assertTrue(PATCH_FILE.is_file(), f"Missing patch: {PATCH_FILE}")
        patch_text = PATCH_FILE.read_text(encoding="utf-8")
        touched_files = re.findall(r"^diff --git a/(.+?) b/(.+?)$", patch_text, re.M)
        self.assertGreater(len(touched_files), 0)

        forbidden_tokens = ("lite3", "m20", "dr02", "sdk_deploy", "/amp/", "/depth/")
        for a_path, b_path in touched_files:
            low = f"{a_path} {b_path}".lower()
            for tok in forbidden_tokens:
                self.assertNotIn(tok, low, f"Forbidden scope touched by patch: {a_path}")

        # Verify git apply --check on untouched repos/rl_training HEAD
        rl_repo = BOUNTY_ROOT / "repos/rl_training"
        sdk_repo = BOUNTY_ROOT / "repos/sdk_deploy"
        res = subprocess.run(
            ["git", "-C", str(rl_repo), "apply", "--check", str(PATCH_FILE)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"git apply --check failed: {res.stderr}")

        # Confirm neither upstream repo was modified
        for repo in (rl_repo, sdk_repo):
            st = subprocess.run(["git", "-C", str(repo), "status", "--short"], capture_output=True, text=True)
            self.assertEqual(st.stdout.strip(), "", f"Repo modified unexpectedly: {repo}\n{st.stdout}")

    def test_13_wave5_std_annealing_and_asymmetric_stepping_seed(self):
        teacher = warmstart_utils.FrozenFactoryTeacher(str(OFFICIAL_ONNX), device="cpu")
        obs_pol = torch.zeros(8, 57)
        obs_pol[:, 5] = -1.0
        obs_pol[0, 6:9] = torch.tensor([0.0, 0.05, 0.0])    # stuck pure +Y -> active (+0.36 target!)
        obs_pol[1, 6:9] = torch.tensor([0.0, 0.05, 0.0])    # moving pure +Y (vy=0.04) -> 0!
        obs_pol[2, 6:9] = torch.tensor([0.0, 0.0, 0.05])    # stuck pure +Yaw -> active (+0.58 target!)
        obs_pol[3, 6:9] = torch.tensor([0.0, 0.0, 0.05])    # moving pure +Yaw (wz=0.04) -> 0!
        obs_pol[4, 6:9] = torch.tensor([0.0, 0.0, 0.0])     # zero_cmd -> 0!
        obs_pol[5, 6:9] = torch.tensor([0.05, 0.0, 0.0])    # pure X -> 0!
        obs_pol[6, 6:9] = torch.tensor([0.0, -0.05, 0.0])   # stuck pure -Y -> active (-0.42 target!)
        obs_pol[7, 6:9] = torch.tensor([0.0, 0.0, -0.05])   # stuck pure -Yaw -> active (-0.48 target!)

        obs_crit = torch.zeros(8, 247)
        obs_crit[1, 1] = 0.04  # env 1 already stepping in +Y (>= stuck_vel_high=0.035)
        obs_crit[3, 5] = 0.04  # env 3 already rotating in +Yaw (>= stuck_vel_high=0.035)

        pred = torch.zeros(8, 16, requires_grad=True)
        loss, metrics = teacher.compute_stuck_stepping_seed_loss(obs_pol, pred, obs_crit)
        self.assertGreater(float(loss.item()), 0.0)
        self.assertAlmostEqual(metrics["seed_active_frac"], 4.0 / 8.0, places=5)
        loss.backward()
        # Only stuck rows 0, 2, 6, 7 get gradients, and ONLY on legs [:12] (wheels [12:] strictly 0!)
        for idx in (0, 2, 6, 7):
            self.assertGreater(float(pred.grad[idx, :12].abs().sum()), 0.0)
            self.assertEqual(float(pred.grad[idx, 12:].abs().sum()), 0.0)
        for idx in (1, 3, 4, 5):
            self.assertEqual(float(pred.grad[idx].abs().sum()), 0.0)

        # Verify asymmetric Factory-matched seed targets (+0.36/-0.45 on Y, active +0.55/-0.46 on Yaw):
        # passing exact expected Factory leg outputs must give strictly 0.0 loss!
        with torch.no_grad():
            obs_expected = obs_pol.clone()
            obs_expected[0, 6:9] = torch.tensor([0.0, 0.36, 0.0])
            obs_expected[2, 6:9] = torch.tensor([0.0, 0.0, 0.55])
            obs_expected[6, 6:9] = torch.tensor([0.0, -0.45, 0.0])
            obs_expected[7, 6:9] = torch.tensor([0.0, 0.0, -0.46])
            exact_pred = teacher.predict(obs_expected)
        loss_exact, _ = teacher.compute_stuck_stepping_seed_loss(obs_pol, exact_pred, obs_crit)
        self.assertAlmostEqual(float(loss_exact.item()), 0.0, places=6)

        # Verify zero-cmd guard band (y_min=0.032, w_min=0.032): cmd=0.025 gets strictly 0.0 seed grad!
        obs_guard = obs_pol[:2].clone()
        obs_guard[0, 6:9] = torch.tensor([0.0, -0.025, 0.0])
        obs_guard[1, 6:9] = torch.tensor([0.0, 0.0, 0.025])
        pred_g = torch.zeros(2, 16, requires_grad=True)
        loss_g, metrics_g = teacher.compute_stuck_stepping_seed_loss(obs_guard, pred_g, obs_crit[:2])
        self.assertEqual(float(loss_g.item()), 0.0)
        self.assertEqual(metrics_g["seed_active_frac"], 0.0)

        # Verify yaw seed shuts off strictly by |wz| = 0.030 (no 6x overspeed burst!)
        obs_crit_w = obs_crit.clone()
        obs_crit_w[2, 5] = 0.031   # +Yaw already >= 0.030 -> seed OFF!
        obs_crit_w[7, 5] = -0.031  # -Yaw already <= -0.030 -> seed OFF!
        pred_w = torch.zeros(8, 16, requires_grad=True)
        loss_w, _ = teacher.compute_stuck_stepping_seed_loss(obs_pol, pred_w, obs_crit_w)
        loss_w.backward()
        self.assertEqual(float(pred_w.grad[2].abs().sum()), 0.0)
        self.assertEqual(float(pred_w.grad[7].abs().sum()), 0.0)
        self.assertGreater(float(pred_w.grad[0, :12].abs().sum()), 0.0)  # Y still active!

        # Verify S10AnchoredPPO Wave 5 fast cosine std anneal (<=0.06 by iter 300 BEFORE seed ends at 320!)
        actor = _MockActorMLP(init_std=0.32)
        critic = _MockCriticMLP(critic_dim=247)
        ppo = anchored_ppo.S10AnchoredPPO(
            actor=actor,
            critic=critic,
            storage=_MockStorage([]),
            critic_warmup_iters=30,
            teacher_onnx_path=str(OFFICIAL_ONNX),
            teacher_anchor_coef=0.30,
            teacher_anchor_mse_hinge=0.025,
            min_action_std=0.035,
            min_leg_action_std=0.035,
            min_wheel_action_std=0.035,
            max_action_std=0.32,
            max_action_std_end=0.06,
            std_anneal_start_iter=30,
            std_anneal_end_iter=300,
            stepping_seed_coef=0.50,
            stepping_seed_anneal_start_iter=200,
            stepping_seed_anneal_end_iter=320,
            device="cpu",
        )
        self.assertAlmostEqual(ppo.get_current_max_action_std(0), 0.32, places=6)
        self.assertAlmostEqual(ppo.get_current_max_action_std(30), 0.32, places=6)
        self.assertAlmostEqual(ppo.get_current_max_action_std(165), 0.19, places=5)
        self.assertAlmostEqual(ppo.get_current_max_action_std(300), 0.06, places=6)
        self.assertAlmostEqual(ppo.get_current_max_action_std(799), 0.06, places=6)

        # Verify clamping enforces annealed cap <= 0.06 by iter 300
        with torch.no_grad():
            actor.distribution.log_std_param.fill_(math.log(0.30))
        ppo._clamp_actor_std(step_idx=300)
        self.assertTrue(torch.allclose(torch.exp(actor.distribution.log_std_param), torch.full((16,), 0.06), atol=1e-5))

        # Verify stepping seed schedule: 0 during warmup (<30), 0.50 in [30..200], 0.25 at 260, strictly 0 at >=320
        self.assertEqual(ppo.get_current_stepping_seed_coef(0), 0.0)
        self.assertEqual(ppo.get_current_stepping_seed_coef(29), 0.0)
        self.assertAlmostEqual(ppo.get_current_stepping_seed_coef(30), 0.50, places=6)
        self.assertAlmostEqual(ppo.get_current_stepping_seed_coef(200), 0.50, places=6)
        self.assertAlmostEqual(ppo.get_current_stepping_seed_coef(260), 0.25, places=6)
        self.assertEqual(ppo.get_current_stepping_seed_coef(320), 0.0)
        self.assertEqual(ppo.get_current_stepping_seed_coef(600), 0.0)

    def test_14_wave4_ema_tracker_single_update_reset_and_pulsatile_advantage(self):
        # (a) Verify shared EMA updates strictly ONCE per common_step_counter across 6 reward calls
        env = _make_mock_env(num_envs=3)
        env.common_step_counter = 1
        env.episode_length_buf[:] = 1  # fresh episode -> starts from 0
        env._cmd_buf[:] = torch.tensor([[0.0, 0.05, 0.0]] * 3)
        env.scene["robot"].data.root_lin_vel_b[:, 1] = torch.tensor([0.0, 0.20, 0.18])
        env.scene["robot"].data.root_ang_vel_b[:, 2] = torch.tensor([0.0, 0.04, 0.0])

        v1, w1 = s10_rewards._get_ema_base_velocities(env, "base_velocity", ema_tau=0.8)
        # Call 5 more low-speed reward functions at the EXACT same common_step_counter=1
        _ = s10_rewards.track_lin_vel_xy_fine_exp(env, "base_velocity", ema_tau=0.8)
        _ = s10_rewards.track_ang_vel_z_fine_exp(env, "base_velocity", ema_tau=0.8)
        _ = s10_rewards.low_speed_progress_alignment(env, "base_velocity", ema_tau=0.8)
        _ = s10_rewards.pure_axis_yaw_decoupling_exp(env, "base_velocity", ema_tau=0.8)
        _ = s10_rewards.pure_axis_orthogonal_vel_exp(env, "base_velocity", ema_tau=0.8)
        v2, w2 = s10_rewards._get_ema_base_velocities(env, "base_velocity", ema_tau=0.8)
        torch.testing.assert_close(v1, v2)
        torch.testing.assert_close(w1, w2)
        # Alpha = 0.02 / 0.8 = 0.025 -> env 1 vy_ema = 0.025 * 0.20 = 0.005
        self.assertAlmostEqual(float(v1[1, 1]), 0.005, places=6)

        # (b) Advance steps, then verify reset on BOTH episode_length_buf<=1 (env 1) AND cmd change (env 2)
        env.common_step_counter = 2
        env.episode_length_buf[:] = 2
        v_step2, _ = s10_rewards._get_ema_base_velocities(env, "base_velocity", ema_tau=0.8)
        self.assertGreater(float(v_step2[1, 1]), float(v1[1, 1]))
        self.assertGreater(float(v_step2[2, 1]), 0.008)

        env.common_step_counter = 3
        env.episode_length_buf[1] = 1  # env 1 reset!
        env._cmd_buf[2] = torch.tensor([0.0, 0.10, 0.0])  # env 2 command resampled (> 0.005)!
        env.scene["robot"].data.root_lin_vel_b[:, 1] = 0.0
        v_step3, _ = s10_rewards._get_ema_base_velocities(env, "base_velocity", ema_tau=0.8)
        self.assertAlmostEqual(float(v_step3[1, 1]), 0.0, places=6)  # reset via episode_length_buf <= 1
        self.assertAlmostEqual(float(v_step3[2, 1]), 0.0, places=6)  # reset via command change > 0.005

        # (c) Pulsatile +0.05 stepping (oscillating [-0.05, +0.25] w/ mean +0.05 & zero-mean AC yaw +-0.04)
        # MUST beat standstill massively under 0.8s EMA, while +0.18 average overspeed is STILL rejected!
        env_p = _make_mock_env(num_envs=3)
        env_p._cmd_buf[:] = torch.tensor([[0.0, 0.05, 0.0]] * 3)
        hs_cfg = SimpleNamespace(name="height_scanner")
        tot = torch.zeros(3)
        for step in range(1, 201):
            env_p.common_step_counter = step
            env_p.episode_length_buf[:] = step
            # Env 0: stand still (vy=0); Env 1: pulsatile stepping mean +0.05 (40-step cycle: 10 steps +0.20, 30 steps 0.0 -> mean 0.05!)
            # Env 2: too-fast overspeed mean +0.18
            vy1 = 0.20 if (step % 40) < 10 else 0.0
            wz1 = 0.04 if (step % 40) < 20 else -0.04  # zero-mean AC step wobble!
            env_p.scene["robot"].data.root_lin_vel_b[:, 1] = torch.tensor([0.0, vy1, 0.18])
            env_p.scene["robot"].data.root_ang_vel_b[:, 2] = torch.tensor([0.0, wz1, 0.0])
            r_step = (
                9.5 * s10_rewards.track_lin_vel_xy_fine_exp(env_p, "base_velocity", ema_tau=0.8)
                + 5.5 * s10_rewards.low_speed_progress_alignment(env_p, "base_velocity", ema_tau=0.8)
                + 1.8 * s10_rewards.pure_axis_yaw_decoupling_exp(env_p, "base_velocity", ema_tau=0.8, height_sensor_cfg=hs_cfg)
                - 3.0 * s10_rewards.pure_axis_yaw_huber_penalty(env_p, "base_velocity", ema_tau=0.8, height_sensor_cfg=hs_cfg)
                + 1.6 * s10_rewards.pure_axis_orthogonal_vel_exp(env_p, "base_velocity", ema_tau=0.8, height_sensor_cfg=hs_cfg)
            )
            if step >= 100:
                tot += r_step
        mean_r = tot / 101.0
        self.assertAlmostEqual(float(mean_r[0]), 0.0, places=4)     # Standstill earns strictly 0.0!
        self.assertGreater(float(mean_r[1]), 14.0)                  # Pulsatile 0.05 stepping earns > +14/step!
        self.assertLess(float(mean_r[2]), 0.0)                      # 0.18 overspeed strongly rejected (< 0)!

    def test_15_wave6_obstacle_lock_diff_wheel_yaw_and_neg_y_symmetry(self):
        # (a) Terrain-gated flat_orientation_l2_s10: 1.0x on flat (h_span <= 0.04m) -> 10/28 on obstacle (h_span >= 0.06m)
        env = _make_mock_env(num_envs=3)
        env.scene["robot"].data.projected_gravity_b[:] = torch.tensor([[0.37, 0.0, -0.929]] * 3)  # ~22 deg pitch
        env.scene["height_scanner"].data.ray_hits_w[1, 0, 2] = 0.05   # midpoint
        env.scene["height_scanner"].data.ray_hits_w[2, 0, 2] = 0.16   # 16cm step
        r_ori = s10_rewards.flat_orientation_l2_s10(
            env, SimpleNamespace(name="robot"), height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertAlmostEqual(float(r_ori[0]), 0.37**2, places=5)
        self.assertAlmostEqual(float(r_ori[2] / r_ori[0]), 10.0 / 28.0, places=5)
        self.assertGreater(float(r_ori[1]), float(r_ori[2]))
        self.assertLess(float(r_ori[1]), float(r_ori[0]))

        # (b) Two-tier hinged compute_anchor_loss (Wave 6b leak-free gate!):
        #     - Row 0: flat high speed inside hinge=0.025 -> 0 grad!
        #     - Row 1: steep forward obstacle (vx=0.8, h_span=0.20) outside obstacle_hinge=0.020 -> >0 grad!
        #     - Row 2: steep forward obstacle (vx=0.8, h_span=0.20) INSIDE obstacle_hinge=0.020 -> 0 grad!
        #     - Row 3: deadzone Y=0.36 on steep h_span=0.20 (large error!) -> MUST stay strictly 0 grad (no leak!)
        #     - Row 4: deadzone Yaw=0.55 on steep h_span=0.20 (large error!) -> MUST stay strictly 0 grad (no leak!)
        #     - Row 5: low-speed X=0.05 on steep h_span=0.20 (large error!) -> MUST stay strictly 0 grad!
        teacher = warmstart_utils.FrozenFactoryTeacher(str(OFFICIAL_ONNX), device="cpu")
        obs_pol = torch.zeros(6, 57)
        obs_pol[:, 5] = -1.0
        obs_pol[0, 6:9] = torch.tensor([1.0, 0.0, 0.0])
        obs_pol[1, 6:9] = torch.tensor([0.8, 0.0, 0.0])
        obs_pol[2, 6:9] = torch.tensor([0.8, 0.0, 0.0])
        obs_pol[3, 6:9] = torch.tensor([0.0, 0.36, 0.0])
        obs_pol[4, 6:9] = torch.tensor([0.0, 0.0, 0.55])
        obs_pol[5, 6:9] = torch.tensor([0.05, 0.0, 0.0])
        rough = torch.tensor([0.0, 0.20, 0.20, 0.20, 0.20, 0.20])
        with torch.no_grad():
            t_act = teacher.predict(obs_pol)
        pred = t_act.clone()
        pred[0] += 0.01   # inside flat hinge=0.025
        pred[1] += 0.20   # outside obs hinge=0.020 -> active!
        pred[2] += 0.01   # inside obs hinge=0.020 -> 0 grad!
        pred[3] += 0.50   # huge error on Y=0.36 steep terrain -> MUST stay 0 grad!
        pred[4] += 0.50   # huge error on Yaw=0.55 steep terrain -> MUST stay 0 grad!
        pred[5] += 0.50   # huge error on X=0.05 steep terrain -> MUST stay 0 grad!
        pred.requires_grad_(True)
        loss, metrics = teacher.compute_anchor_loss(
            obs_pol, pred, terrain_roughness=rough, anchor_mse_hinge=0.025,
            obstacle_anchor_boost=0.90 / 0.25, obstacle_anchor_hinge=0.015,
        )
        self.assertGreater(float(loss.item()), 0.0)
        self.assertGreater(metrics["anchor_mse_obs"], 0.0)
        loss.backward()
        self.assertEqual(float(pred.grad[0].abs().sum()), 0.0)
        self.assertGreater(float(pred.grad[1].abs().sum()), 0.0)
        self.assertEqual(float(pred.grad[2].abs().sum()), 0.0)
        self.assertEqual(float(pred.grad[3].abs().sum()), 0.0)
        self.assertEqual(float(pred.grad[4].abs().sum()), 0.0)
        self.assertEqual(float(pred.grad[5].abs().sum()), 0.0)

        # (c) Differential-wheel low-yaw reward: exact S10 skid-steer ratio (diff_gain=14.0 -> +-0.70 at +-0.05), 0 at standstill!
        env_w = _make_mock_env(num_envs=5)
        env_w._cmd_buf[:] = torch.tensor(
            [
                [0.0, 0.0, 0.05],   # 0: standstill (dq=0) -> strictly 0.0!
                [0.0, 0.0, 0.05],   # 1: exact +wz diff (fl=hl=+0.35, fr=hr=-0.35 -> diff=+0.70, mean=0) -> 1.0!
                [0.0, 0.0, -0.05],  # 2: exact -wz diff (fl=hl=-0.35, fr=hr=+0.35 -> diff=-0.70, mean=0) -> 1.0!
                [0.0, 0.0, 0.05],   # 3: WRONG sign diff (fl=hl=-0.35, fr=hr=+0.35) -> strictly 0.0!
                [0.0, 0.05, 0.0],   # 4: pure Y -> strictly 0.0!
            ]
        )
        env_w.scene["robot"].data.joint_vel[1, 12:16] = torch.tensor([+0.35, -0.35, +0.35, -0.35])
        env_w.scene["robot"].data.joint_vel[2, 12:16] = torch.tensor([-0.35, +0.35, -0.35, +0.35])
        env_w.scene["robot"].data.joint_vel[3, 12:16] = torch.tensor([-0.35, +0.35, -0.35, +0.35])
        env_w.scene["robot"].data.joint_vel[4, 12:16] = torch.tensor([+0.35, -0.35, +0.35, -0.35])
        wheel_cfg = SimpleNamespace(name="robot", joint_ids=[12, 13, 14, 15])
        r_dw = s10_rewards.low_speed_yaw_diff_wheel_exp(
            env_w, "base_velocity", wheel_cfg, height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertAlmostEqual(float(r_dw[0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_dw[1]), 1.0, places=5)
        self.assertAlmostEqual(float(r_dw[2]), 1.0, places=5)
        self.assertAlmostEqual(float(r_dw[3]), 0.0, places=6)
        self.assertAlmostEqual(float(r_dw[4]), 0.0, places=6)

        # (c2) Low-Y (0.15x) & obstacle (0.05x) thermal attenuation, pure progress_gate yaw_huber (prog_floor=0.0),
        #      and softened overspeed_slope=0.25 (moving in right direction ALWAYS beats standing still!)
        env_t = _make_mock_env(num_envs=3)
        env_t._cmd_buf[:] = torch.tensor([[0.50, 0.0, 0.0], [0.0, 0.05, 0.0], [0.80, 0.0, 0.0]])
        env_t.scene["robot"].data.applied_torque[:, 7] = 6.5  # hl_hipy above headroom
        env_t.scene["height_scanner"].data.ray_hits_w[2, 0, 2] = 0.12  # obstacle in env 2
        leg_cfg_t = SimpleNamespace(name="robot", joint_ids=list(range(12)))
        r_tb = s10_rewards.joint_torque_per_joint_balance(
            env_t, leg_cfg_t, wheel_cfg, height_sensor_cfg=SimpleNamespace(name="height_scanner"),
            rough_span_threshold=0.06, rough_attenuation=0.05,
            command_name="base_velocity", low_y_attenuation=0.15,
        )
        self.assertAlmostEqual(float(r_tb[1] / r_tb[0]), 0.15, places=5)
        self.assertAlmostEqual(float(r_tb[2] / r_tb[0]), 0.05, places=5)
        env_t.scene["robot"].data.root_ang_vel_b[1, 2] = -0.05  # yaw spin while frozen (vy=0)
        r_yh0 = s10_rewards.pure_axis_yaw_huber_penalty(
            env_t, "base_velocity", ema_tau=0.0, prog_floor=0.0, height_sensor_cfg=SimpleNamespace(name="height_scanner")
        )
        self.assertEqual(float(r_yh0[1]), 0.0)  # prog_floor=0.0 -> zero penalty when stalled!
        # Verify overspeed_slope=0.25 keeps moving at 3x speed strictly positive (> 0.0 standstill!)
        env_t.scene["robot"].data.root_lin_vel_b[1, 1] = 0.165
        r_ov = s10_rewards.low_speed_progress_alignment(env_t, "base_velocity", ema_tau=0.0, overspeed_slope=0.25)
        self.assertGreater(float(r_ov[1]), 0.4)

        # (d) -Y symmetry boost: pure -0.05 earns 1.35x of pure +0.05 at identical tracking!
        env_y = _make_mock_env(num_envs=2)
        env_y._cmd_buf[:] = torch.tensor([[0.0, 0.05, 0.0], [0.0, -0.05, 0.0]])
        env_y.scene["robot"].data.root_lin_vel_b[:, 1] = torch.tensor([0.05, -0.05])
        r_yf = s10_rewards.track_lin_vel_xy_fine_exp(
            env_y, "base_velocity", ema_tau=0.0, neg_y_boost=1.35, low_y_boost=1.20
        )
        self.assertAlmostEqual(float(r_yf[1] / r_yf[0]), 1.35, places=5)
        r_yp = s10_rewards.low_speed_progress_alignment(
            env_y, "base_velocity", ema_tau=0.0, neg_y_boost=1.35, low_y_boost=1.20
        )
        self.assertAlmostEqual(float(r_yp[1] / r_yp[0]), 1.35, places=5)

        # (e) Zero-seed polish schedule (W7-B): stepping_seed_coef == 0.0 returns strictly 0.0 at every step!
        ppo_w7 = anchored_ppo.S10AnchoredPPO(
            actor=_MockActorMLP(init_std=0.12),
            critic=_MockCriticMLP(critic_dim=247),
            storage=_MockStorage([]),
            critic_warmup_iters=25,
            teacher_onnx_path=str(OFFICIAL_ONNX),
            teacher_anchor_coef=0.25,
            teacher_obstacle_anchor_coef=0.90,
            teacher_anchor_mse_hinge=0.025,
            teacher_obstacle_anchor_mse_hinge=0.015,
            min_action_std=0.035,
            max_action_std=0.12,
            max_action_std_end=0.05,
            std_anneal_start_iter=25,
            std_anneal_end_iter=220,
            stepping_seed_coef=0.0,
            stepping_seed_anneal_start_iter=0,
            stepping_seed_anneal_end_iter=0,
            device="cpu",
        )
        for s in (0, 25, 100, 220, 499):
            self.assertEqual(ppo_w7.get_current_stepping_seed_coef(s), 0.0)
        self.assertAlmostEqual(ppo_w7.get_current_max_action_std(25), 0.12, places=6)
        self.assertAlmostEqual(ppo_w7.get_current_max_action_std(220), 0.05, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

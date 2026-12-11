#!/usr/bin/env python3
"""Distill CalibratedTeacher into a 57->512->256->128->16 ELU ONNX policy via 3-round GPU DAgger.

Collects closed-loop 1000 Hz MuJoCo flat, stress, and terrain trajectories, augments with
mirrored states and off-manifold jitter relabeled by the teacher (without contradictory L/R
loss_sym), trains via fast GPU AdamW worker subprocess, and exports verified `policy.onnx`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class S10ActorMLP(nn.Module):
    """Exact 57 -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> 16 feedforward policy."""

    def __init__(self) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(57, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def _run_gpu_train_worker(bundle_pt: Path, out_pt: Path) -> None:
    """Train S10ActorMLP on CUDA from a saved .pt bundle without MuJoCo/ONNX dependencies."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(str(bundle_pt), map_location="cpu", weights_only=False)

    student = S10ActorMLP().to(device)
    student.load_state_dict(bundle["state_dict"])
    obs_all = bundle["obs"].to(device=device, dtype=torch.float32)
    tgt_all = bundle["tgt"].to(device=device, dtype=torch.float32)
    weights = bundle["weights"].to(device=device, dtype=torch.float32).unsqueeze(1)

    epochs = int(bundle["epochs"])
    lr_start = float(bundle["lr_start"])
    eta_min = float(bundle["eta_min"])
    batch_size = int(bundle.get("batch_size", 1024))
    seed = int(bundle.get("seed", 42))

    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr_start, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=eta_min)

    n = obs_all.shape[0]
    student.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        ep_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            pred = student(obs_all[idx])
            loss = torch.mean(weights[idx] * torch.square(pred - tgt_all[idx]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            batches += 1
        scheduler.step()
        if (ep + 1) % 50 == 0 or ep == 0 or ep == epochs - 1:
            print(
                f"  [gpu:{device.type}] epoch {ep + 1:3d}/{epochs} | "
                f"weighted_mse={ep_loss / max(batches, 1):.6e} lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    student.eval()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, str(out_pt))


if "--gpu-train-worker" in sys.argv:
    worker_parser = argparse.ArgumentParser()
    worker_parser.add_argument("--gpu-train-worker", action="store_true")
    worker_parser.add_argument("--bundle-pt", type=Path, required=True)
    worker_parser.add_argument("--out-pt", type=Path, required=True)
    worker_args = worker_parser.parse_args()
    _run_gpu_train_worker(worker_args.bundle_pt, worker_args.out_pt)
    raise SystemExit(0)


import mujoco  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
S10_DIR = (
    REPO_ROOT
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
OFFICIAL_ONNX = Path(
    os.environ.get(
        "S10_OFFICIAL_ONNX",
        str(REPO_ROOT.parent / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx"),
    )
)

sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(S10_DIR))

import eval_s10_mujoco as base_eval  # noqa: E402
import eval_s10_terrains_and_videos as terrain_eval  # noqa: E402
from symmetry import mirror_s10_actions, mirror_s10_policy_obs  # noqa: E402
from warmstart_utils import calibrated_remap_s10_commands, extract_onnx_gemm_layers  # noqa: E402


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp(x, min=0.0, max=1.0)
    return t * t * (3.0 - 2.0 * t)


def load_official_actor(onnx_path: Path) -> S10ActorMLP:
    mlp = S10ActorMLP()
    layers = extract_onnx_gemm_layers(onnx_path)
    linears = [m for m in mlp.actor.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for (w_np, b_np), lin in zip(layers, linears):
            lin.weight.copy_(torch.from_numpy(w_np))
            lin.bias.copy_(torch.from_numpy(b_np))
    return mlp


class CalibratedTeacher:
    """CoM-compensated all-speed symmetrized Official S10 teacher with optional cruise thermal specialist."""

    def __init__(self, official_actor: S10ActorMLP, thermal_actor: S10ActorMLP | None = None) -> None:
        self.ref = official_actor
        self.ref.eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.thermal = thermal_actor
        if self.thermal is not None:
            self.thermal.eval()
            for p in self.thermal.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        obs_r = obs.clone()
        obs_r[:, 6:9] = calibrated_remap_s10_commands(obs_r[:, 6:9])
        a_raw = self.ref(obs_r)
        out = 0.5 * (a_raw + mirror_s10_actions(self.ref(mirror_s10_policy_obs(obs_r))))
        cmd_mag = torch.linalg.norm(obs[:, 6:9], dim=1, keepdim=True)
        wheel_scale = _smoothstep((cmd_mag - 0.006) / 0.014)
        out[:, 12:16] = out[:, 12:16] * wheel_scale
        if self.thermal is not None:
            a_hi = self.thermal(obs)
            vx = torch.abs(obs[:, 6:7])
            vy = torch.abs(obs[:, 7:8])
            wz = torch.abs(obs[:, 8:9])
            w_x = _smoothstep((vx - 0.25) / 0.15)
            w_turn = 1.0 - _smoothstep((wz - 0.12) / 0.15)
            w_y = 1.0 - _smoothstep((vy - 0.08) / 0.08)
            w_hi = w_x * w_turn * w_y
            out = (1.0 - w_hi) * out + w_hi * a_hi
        return out


class _TorchSessionProxy:
    """Minimal ORT-compatible session wrapper for MuJoCo closed-loop rollouts."""

    def __init__(self, policy_fn) -> None:
        self.policy_fn = policy_fn

    def run(self, _output_names, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        obs_t = torch.from_numpy(feed["obs"].astype(np.float32, copy=False))
        with torch.no_grad():
            act = self.policy_fn(obs_t).cpu().numpy()
        return [act]


def rollout_flat_obs(
    policy_fn,
    cmds: list[tuple[tuple[float, float, float], float, float]],
    duration_s: float = 6.0,
) -> np.ndarray:
    """Roll out flat MuJoCo scenarios (cmd, friction, joint_coulomb) and return all 57D obs."""
    s10_flat = terrain_eval.SDK_MJCF_DIR / "S10.xml"
    model = mujoco.MjModel.from_xml_path(str(s10_flat))
    orig_geom_friction = model.geom_friction[:, 0].copy()
    orig_dof_frictionloss = model.dof_frictionloss[6:22].copy()
    data = mujoco.MjData(model)
    sess = _TorchSessionProxy(policy_fn)
    total_steps = base_eval.WARMUP_STEPS + int(round(duration_s / 0.02))
    collected: list[np.ndarray] = []

    for cmd_val, fric, jfric in cmds:
        model.geom_friction[:, 0] = orig_geom_friction if fric <= 0 else fric
        model.dof_frictionloss[6:22] = orig_dof_frictionloss + jfric
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.43
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7:23] = base_eval.DOF_DEFAULT_ROBOT.copy()
        mujoco.mj_forward(model, data)

        last_action = np.zeros(16, dtype=np.float64)
        for policy_step in range(total_steps):
            measuring = policy_step >= base_eval.WARMUP_STEPS
            q_raw = data.qpos[7:23]
            dq_raw = data.qvel[6:22]
            q_world = data.sensordata[0:4].copy()
            roll, pitch, _ = base_eval.quat_wxyz_to_euler(q_world)
            rot = Rotation.from_quat([q_world[1], q_world[2], q_world[3], q_world[0]])
            projected_gravity = rot.as_matrix().T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            base_omega = data.sensordata[7:10].copy()
            cmd = np.array(cmd_val, dtype=np.float64) if measuring else np.zeros(3, dtype=np.float64)

            joint_pos_rl = q_raw[base_eval.ROBOT2POLICY_IDX].copy()
            joint_pos_rl[12:16] = 0.0
            joint_pos_rl -= base_eval.DOF_DEFAULT_POLICY
            joint_vel_rl = dq_raw[base_eval.ROBOT2POLICY_IDX] * 0.05

            obs = np.concatenate(
                [base_omega * 0.25, projected_gravity, cmd, joint_pos_rl, joint_vel_rl, last_action]
            ).astype(np.float32)
            if policy_step >= 50:
                collected.append(obs)

            action = sess.run(["actions"], {"obs": obs.reshape(1, 57)})[0][0].astype(np.float64)
            last_action = action.copy()

            if policy_step < base_eval.WARMUP_STEPS:
                ratio = policy_step / float(base_eval.WARMUP_STEPS)
                scaled_action = action * ratio
                kp = base_eval.KP_BASE * (0.2 + 0.8 * ratio)
                kd = base_eval.KD_BASE * 1.5
            else:
                scaled_action = action
                kp = base_eval.KP_BASE.copy()
                kd = base_eval.KD_BASE.copy()

            tmp_robot = scaled_action[base_eval.POLICY2ROBOT_IDX] * base_eval.ACTION_SCALE_ROBOT + base_eval.DOF_DEFAULT_ROBOT
            goal_pos_raw = np.zeros(16, dtype=np.float64)
            goal_vel_raw = np.zeros(16, dtype=np.float64)
            for leg in range(4):
                b = leg * 4
                goal_pos_raw[b : b + 3] = tmp_robot[b : b + 3]
                goal_vel_raw[b + 3] = tmp_robot[b + 3]

            for _ in range(base_eval.POLICY_DECIMATION):
                tau_cmd = kp * (goal_pos_raw - data.qpos[7:23]) + kd * (goal_vel_raw - data.qvel[6:22])
                data.ctrl[:] = tau_cmd
                mujoco.mj_step(model, data)

            if measuring and (data.qpos[2] < 0.14 or abs(roll) > 1.0 or abs(pitch) > 1.0):
                break

    return np.asarray(collected, dtype=np.float32)


def rollout_terrain_obs(policy_fn, scenario_names: set[str], stride: int = 1) -> np.ndarray:
    """Roll out terrain/track MuJoCo scenarios and collect 57D observations."""
    terrain_paths = terrain_eval.generate_all_terrains()
    eval_scenarios, _ = terrain_eval.build_scenarios(terrain_paths)
    sess = _TorchSessionProxy(policy_fn)
    collected: list[np.ndarray] = []

    for sc in eval_scenarios:
        if sc.name not in scenario_names:
            continue
        model, data, waypoints, base_id, wheel_ids = terrain_eval._init_sim(sc)
        state = terrain_eval.SimRunnerState(
            session=sess,  # type: ignore[arg-type]
            model=model,
            data=data,
            waypoints=waypoints,
            base_id=base_id,
            wheel_ids=wheel_ids,
        )
        total_steps = terrain_eval.WARMUP_STEPS + int(round(sc.duration_s / 0.02))
        for step in range(total_steps):
            q_raw = state.data.qpos[7:23]
            dq_raw = state.data.qvel[6:22]
            q_world = state.data.sensordata[0:4].copy()
            _, _, yaw = base_eval.quat_wxyz_to_euler(q_world)
            rot_mat = Rotation.from_quat([q_world[1], q_world[2], q_world[3], q_world[0]]).as_matrix()
            projected_gravity = rot_mat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            base_omega = state.data.sensordata[7:10].copy()

            if step < terrain_eval.WARMUP_STEPS:
                cmd = np.zeros(3, dtype=np.float64)
            elif sc.is_track and len(state.waypoints) > 0:
                wp_idx = min(state.wp_next, len(state.waypoints) - 1)
                target_wp = state.waypoints[wp_idx]
                desired_yaw = float(np.arctan2(target_wp[1] - state.data.qpos[1], target_wp[0] - state.data.qpos[0]))
                yaw_err = base_eval.wrap_to_pi(desired_yaw - yaw)
                cmd = np.array([sc.cmd[0], 0.0, float(np.clip(1.2 * yaw_err, -0.7, 0.7))], dtype=np.float64)
            else:
                cmd = np.array(sc.cmd, dtype=np.float64)

            joint_pos_rl = q_raw[terrain_eval.ROBOT2POLICY_IDX].copy()
            joint_pos_rl[12:16] = 0.0
            joint_pos_rl -= terrain_eval.DOF_DEFAULT_POLICY
            joint_vel_rl = dq_raw[terrain_eval.ROBOT2POLICY_IDX] * 0.05
            assert state.last_action is not None
            obs = np.concatenate(
                [base_omega * 0.25, projected_gravity, cmd, joint_pos_rl, joint_vel_rl, state.last_action]
            ).astype(np.float32)

            if step >= terrain_eval.WARMUP_STEPS and (step % stride == 0):
                collected.append(obs)
            terrain_eval.step_policy_once(state, sc, step)
            if state.fell:
                break

    return np.asarray(collected, dtype=np.float32)


def build_flat_specs(full: bool = True) -> list[tuple[tuple[float, float, float], float, float]]:
    specs: list[tuple[tuple[float, float, float], float, float]] = [
        ((0.0, 0.0, 0.0), -1.0, 0.0),
        ((0.0, 0.0, 0.0), 0.5, 0.0),
        ((0.0, 0.0, 0.0), 1.4, 0.0),
        ((0.0, 0.0, 0.0), 1.4, 0.35),
    ]
    if full:
        speeds_vx = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.35, 0.50, 0.80, 1.00]
        speeds_vy = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.30]
        speeds_wz = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.35, 0.50]
    else:
        speeds_vx = [0.03, 0.05, 0.10, 0.30, 0.50]
        speeds_vy = [0.03, 0.05, 0.10, 0.30]
        speeds_wz = [0.03, 0.05, 0.10, 0.30, 0.50]

    for v in speeds_vx:
        specs.append(((v, 0.0, 0.0), -1.0, 0.0))
        specs.append(((-v, 0.0, 0.0), -1.0, 0.0))
    for v in speeds_vy:
        specs.append(((0.0, v, 0.0), -1.0, 0.0))
        specs.append(((0.0, -v, 0.0), -1.0, 0.0))
    for v in speeds_wz:
        specs.append(((0.0, 0.0, v), -1.0, 0.0))
        specs.append(((0.0, 0.0, -v), -1.0, 0.0))
    if full:
        for wz in [-0.30, 0.30, -0.50, 0.50]:
            specs.append(((0.50, 0.0, wz), -1.0, 0.0))
        specs.append(((0.50, 0.0, 0.15), -1.0, 0.0))
        specs.append(((0.50, 0.0, -0.15), -1.0, 0.0))
        specs.append(((0.80, 0.0, 0.20), -1.0, 0.0))
        specs.append(((0.80, 0.0, -0.20), -1.0, 0.0))
        specs.append(((0.20, 0.0, 0.15), -1.0, 0.0))
        specs.append(((0.20, 0.0, -0.15), -1.0, 0.0))
    for c in [(0.05, 0.0, 0.0), (0.0, 0.05, 0.0), (0.0, 0.0, 0.05)]:
        specs.append((c, 1.4, 0.35))
    return specs


def build_augmented_labeled_dataset(
    obs_raw_np: np.ndarray,
    teacher: CalibratedTeacher,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirror, augment zero_cmd + off-manifold jitter, relabel with teacher, and weight."""
    gen = torch.Generator().manual_seed(seed)
    obs_raw = torch.from_numpy(obs_raw_np)
    obs_sym = torch.cat([obs_raw, mirror_s10_policy_obs(obs_raw)], dim=0)

    cmd_mag_sym = torch.linalg.norm(obs_sym[:, 6:9], dim=1)
    zero_obs = obs_sym[cmd_mag_sym < 0.010]
    parts = [obs_sym]
    if zero_obs.shape[0] > 0:
        for _ in range(2):
            noise = torch.randn(zero_obs.shape, generator=gen, dtype=zero_obs.dtype) * 0.015
            noise[:, 6:9] = 0.0
            parts.append(zero_obs + noise)

    n_jitter = obs_sym.shape[0] // 4
    if n_jitter > 0:
        perm = torch.randperm(obs_sym.shape[0], generator=gen)[:n_jitter]
        base_j = obs_sym[perm]
        noise = torch.randn(base_j.shape, generator=gen, dtype=base_j.dtype) * 0.012
        noise[:, 6:9] = 0.0
        parts.append(base_j + noise)

    obs_all = torch.cat(parts, dim=0)
    tgt_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, obs_all.shape[0], 4096):
            tgt_chunks.append(teacher(obs_all[start : start + 4096]))
    tgt_all = torch.cat(tgt_chunks, dim=0)

    cmd_mag = torch.linalg.norm(obs_all[:, 6:9], dim=1)
    weights = torch.ones_like(cmd_mag)
    weights[cmd_mag < 0.18] = 2.0
    weights[cmd_mag < 0.010] = 3.0
    weights = weights / torch.clamp(weights.mean(), min=1e-6)
    return obs_all, tgt_all, weights


def train_round(
    student: S10ActorMLP,
    obs_all: torch.Tensor,
    tgt_all: torch.Tensor,
    weights: torch.Tensor,
    epochs: int,
    lr_start: float,
    eta_min: float,
    seed: int,
    gpu_python: Path | None,
) -> None:
    if gpu_python is not None:
        with tempfile.TemporaryDirectory(prefix="s10_gpu_distill_") as tmpdir:
            tmp = Path(tmpdir)
            bundle_pt = tmp / "bundle.pt"
            out_pt = tmp / "trained_state.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                    "obs": obs_all.cpu(),
                    "tgt": tgt_all.cpu(),
                    "weights": weights.cpu(),
                    "epochs": epochs,
                    "lr_start": lr_start,
                    "eta_min": eta_min,
                    "batch_size": 1024,
                    "seed": seed,
                },
                str(bundle_pt),
            )
            env = os.environ.copy()
            env.pop("CUDA_VISIBLE_DEVICES", None)
            subprocess.run(
                [
                    str(gpu_python),
                    str(Path(__file__).resolve()),
                    "--gpu-train-worker",
                    "--bundle-pt",
                    str(bundle_pt),
                    "--out-pt",
                    str(out_pt),
                ],
                check=True,
                env=env,
            )
            student.load_state_dict(torch.load(str(out_pt), map_location="cpu", weights_only=True))
            student.eval()
        return

    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr_start, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=eta_min)
    w_col = weights.unsqueeze(1)
    n = obs_all.shape[0]
    student.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        batches = 0
        for start in range(0, n, 1024):
            idx = perm[start : start + 1024]
            loss = torch.mean(w_col[idx] * torch.square(student(obs_all[idx]) - tgt_all[idx]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            batches += 1
        scheduler.step()
        if (ep + 1) % 50 == 0 or ep == 0 or ep == epochs - 1:
            print(f"  [cpu] epoch {ep + 1:3d}/{epochs} | weighted_mse={ep_loss / max(batches, 1):.6e}", flush=True)
    student.eval()


def export_verified_onnx(student: S10ActorMLP, out_onnx: Path) -> float:
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    student.eval()
    dummy_obs = torch.zeros((1, 57), dtype=torch.float32)
    torch.onnx.export(
        student,
        dummy_obs,
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["actions"],
        dynamo=False,
    )
    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)
    in_dims = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
    assert in_dims == [1, 57], f"Unexpected ONNX input shape: {in_dims}"
    assert out_dims == [1, 16], f"Unexpected ONNX output shape: {out_dims}"

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    x_np = rng.normal(0.0, 0.5, size=(16, 57)).astype(np.float32)
    with torch.no_grad():
        pt_out = student(torch.from_numpy(x_np)).numpy()
    ort_out = np.concatenate([sess.run(["actions"], {"obs": x_np[i : i + 1]})[0] for i in range(16)], axis=0)
    max_err = float(np.max(np.abs(pt_out - ort_out)))
    if max_err >= 1e-5:
        raise AssertionError(f"ONNX parity check failed: max_abs_err={max_err:.3e}")
    return max_err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-onnx", type=Path, default=OFFICIAL_ONNX)
    parser.add_argument("--thermal-teacher-onnx", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "weights" / "best_s10_policy.onnx")
    parser.add_argument("--gpu-python", type=Path, default=None)
    parser.add_argument("--epochs-r1", type=int, default=300)
    parser.add_argument("--epochs-r2", type=int, default=300)
    parser.add_argument("--epochs-r3", type=int, default=250)
    args = parser.parse_args()

    torch.set_num_threads(8)
    official_actor = load_official_actor(args.official_onnx)
    thermal_actor = load_official_actor(args.thermal_teacher_onnx) if args.thermal_teacher_onnx is not None else None
    teacher = CalibratedTeacher(official_actor, thermal_actor=thermal_actor)
    student = load_official_actor(args.official_onnx)

    all_terrains_r1 = {
        "slope_15deg_up_down",
        "slope_22deg_up_down",
        "rough_cobbles",
        "curbs_and_boxes",
        "track_s10_050_60s",
        "track_s10_080_60s",
    }
    passable_terrains = {
        "slope_15deg_up_down",
        "slope_22deg_up_down",
        "rough_cobbles",
        "track_s10_050_60s",
        "track_s10_080_60s",
    }

    print("Round 1: Collecting CalibratedTeacher rollouts (full flat + stress + 6 terrains stride=1)...", flush=True)
    obs_flat_r1 = rollout_flat_obs(teacher, build_flat_specs(full=True), duration_s=6.0)
    obs_terr_r1 = rollout_terrain_obs(teacher, all_terrains_r1, stride=1)
    obs_r1, tgt_r1, w_r1 = build_augmented_labeled_dataset(
        np.concatenate([obs_flat_r1, obs_terr_r1], axis=0), teacher, seed=42
    )
    print(f"Round 1 dataset: raw_flat={len(obs_flat_r1)}, raw_terr={len(obs_terr_r1)}, aug_total={len(obs_r1)}", flush=True)
    train_round(student, obs_r1, tgt_r1, w_r1, epochs=args.epochs_r1, lr_start=5e-4, eta_min=5e-6, seed=42, gpu_python=args.gpu_python)

    print("Round 2 (DAgger): Collecting student rollouts (full flat + 5 passable terrains stride=1)...", flush=True)
    obs_flat_r2 = rollout_flat_obs(student, build_flat_specs(full=True), duration_s=6.0)
    obs_terr_r2 = rollout_terrain_obs(student, passable_terrains, stride=1)
    obs_r2, tgt_r2, w_r2 = build_augmented_labeled_dataset(
        np.concatenate([obs_flat_r2, obs_terr_r2], axis=0), teacher, seed=99
    )
    obs_12 = torch.cat([obs_r1, obs_r2], dim=0)
    tgt_12 = torch.cat([tgt_r1, tgt_r2], dim=0)
    w_12 = torch.cat([w_r1, w_r2], dim=0)
    w_12 = w_12 / torch.clamp(w_12.mean(), min=1e-6)
    print(f"Round 2 dataset: raw_flat={len(obs_flat_r2)}, raw_terr={len(obs_terr_r2)}, merged_total={len(obs_12)}", flush=True)
    train_round(student, obs_12, tgt_12, w_12, epochs=args.epochs_r2, lr_start=2.5e-4, eta_min=2e-6, seed=99, gpu_python=args.gpu_python)

    print("Round 3 (DAgger): Collecting student rollouts (key flat + stress + 5 passable terrains stride=1)...", flush=True)
    obs_flat_r3 = rollout_flat_obs(student, build_flat_specs(full=False), duration_s=6.0)
    obs_terr_r3 = rollout_terrain_obs(student, passable_terrains, stride=1)
    obs_r3, tgt_r3, w_r3 = build_augmented_labeled_dataset(
        np.concatenate([obs_flat_r3, obs_terr_r3], axis=0), teacher, seed=177
    )
    obs_123 = torch.cat([obs_12, obs_r3], dim=0)
    tgt_123 = torch.cat([tgt_12, tgt_r3], dim=0)
    w_123 = torch.cat([w_12, w_r3], dim=0)
    w_123 = w_123 / torch.clamp(w_123.mean(), min=1e-6)
    print(f"Round 3 dataset: raw_flat={len(obs_flat_r3)}, raw_terr={len(obs_terr_r3)}, merged_total={len(obs_123)}", flush=True)
    train_round(student, obs_123, tgt_123, w_123, epochs=args.epochs_r3, lr_start=1e-4, eta_min=1e-6, seed=177, gpu_python=args.gpu_python)

    max_err = export_verified_onnx(student, args.out)
    print(f"Exported {args.out} ({args.out.stat().st_size} B), PyTorch vs ORT max_abs_err={max_err:.3e}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V2.1 Closed-Loop 1000 Hz MuJoCo DR Specialist ES + Multi-Expert DAgger Distiller for Lynx S10.

Produces a single native ``57 -> 512 (ELU) -> 256 (ELU) -> 128 (ELU) -> 16`` (~785 KB) pure MLP
ONNX policy with zero ``sdk_deploy`` C++ changes:

  Stage 2A-0: Build a rock-solid, zero-covariate-shift native 785 KB stepping seed
              (``base_stepping_785k.onnx``) via 3-round closed-loop DAgger including the exact
              C++ ``StandUpState`` (4.0s) -> ``RLControlState`` (3.5s) gain ramp.
  Stage 2A:   Parallel Antithetic Rank-NES (OpenAI-ES) in exact 1000 Hz ``S10.xml`` MuJoCo
              over a structured closed-loop subspace (IMU + command + wheel-velocity input
              columns + full 128->16 output head) across 4 DR specialists:
                - ``expert_low_vx_dr``     (zero + low vx under friction/stiction/mass/CoM/delay)
                - ``expert_low_vy_pos_dr`` (pure +Y straight crab-walk under full DR)
                - ``expert_low_vy_neg_dr`` (pure -Y straight crab-walk under full DR, incl. com_y -2cm)
                - ``expert_low_wz_dr``     (symmetric +/-wz under full_fsm + fast + soft startup + DR)
  Stage 2B:   3-Round Closed-Loop Multi-Expert DAgger consolidating all 4 DR low-speed specialists,
              Thermal Cruise specialists, Obstacle Master (``obs_m135``), and exact C++ StandUpState
              ramp trajectories into one native 785 KB 4-layer ELU MLP.
  Stage 2C:   Final output-head micro-polish locking zero-hold drift, dual-protocol symmetry,
              startup smoothness, and 16/16 per-joint thermal headroom.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_s10_bounty1_mujoco as mj_eval
import eval_s10_v2_comprehensive as v2_eval
import s10_onnx_warmstart as ws


# ---------------------------------------------------------------------------
# Fast Pure-NumPy MLP Forward (arbitrary Gemm+Elu width -> ~0.015 ms/step)
# ---------------------------------------------------------------------------

def _elu_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


def extract_numpy_weights_from_mlp(mlp: nn.Sequential) -> list[tuple[np.ndarray, np.ndarray]]:
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for mod in mlp:
        if isinstance(mod, nn.Linear):
            layers.append(
                (
                    mod.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                    mod.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                )
            )
    return layers


def extract_numpy_weights_from_onnx(onnx_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    mlp = ws.build_frozen_teacher_from_onnx(onnx_path, device="cpu")
    return extract_numpy_weights_from_mlp(mlp)


def forward_numpy_mlp(weights: list[tuple[np.ndarray, np.ndarray]], obs: np.ndarray) -> np.ndarray:
    h = obs.astype(np.float32, copy=False)
    n_layers = len(weights)
    for idx, (w, b) in enumerate(weights):
        h = h @ w.T + b
        if idx < n_layers - 1:
            h = _elu_np(h)
    return h


def mlp_from_numpy_weights(weights: list[tuple[np.ndarray, np.ndarray]]) -> nn.Sequential:
    in_dim = weights[0][0].shape[1]
    hidden_dims = tuple(w.shape[0] for w, _ in weights[:-1])
    out_dim = weights[-1][0].shape[0]
    mlp = ws.build_s10_actor_mlp(in_dim=in_dim, hidden_dims=hidden_dims, out_dim=out_dim)
    with torch.no_grad():
        li = 0
        for mod in mlp:
            if isinstance(mod, nn.Linear):
                w, b = weights[li]
                mod.weight.copy_(torch.from_numpy(w))
                mod.bias.copy_(torch.from_numpy(b))
                li += 1
    return mlp


# ---------------------------------------------------------------------------
# Closed-Loop Subspace Parameterization (IMU + Cmd + WheelVel + Output Head)
# ---------------------------------------------------------------------------

# Input columns in 57-D obs:
#   0:3   base_omega (gyro)
#   3:6   projected_gravity (roll/pitch tilt)
#   6:9   velocity command [vx, vy, wz]
#   37:41 wheel velocities (critical for closed-loop 0.50 Nm stiction rejection!)
CL_OBS_COLS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 37, 38, 39, 40], dtype=np.int64)


class StructuredSubspaceParam:
    """Packs/unpacks a compact closed-loop subspace of native [57->512->256->128->16].

    Folded 100% losslessly into the standard 4-layer weights:
      - ``head_only=False``: layer0[:, CL_OBS_COLS] (512x13) + layer0.bias (512) + layer3 (16x128 + 16) = 9,232 params
      - ``head_only=True``:  layer3 (16x128 + 16) = 2,064 params
    """

    def __init__(self, base_weights: list[tuple[np.ndarray, np.ndarray]], head_only: bool = False):
        self.base_weights = [(w.copy(), b.copy()) for w, b in base_weights]
        self.head_only = head_only
        self.h0 = int(base_weights[0][0].shape[0])
        self.h_last = int(base_weights[-1][0].shape[1])
        self.out_dim = int(base_weights[-1][0].shape[0])
        self.n_cols = int(len(CL_OBS_COLS))
        if head_only:
            self.dim = self.out_dim * self.h_last + self.out_dim
        else:
            self.dim = self.h0 * self.n_cols + self.h0 + self.out_dim * self.h_last + self.out_dim

    def apply_delta(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        weights = [(w.copy(), b.copy()) for w, b in self.base_weights]
        off = 0
        if not self.head_only:
            n_w0 = self.h0 * self.n_cols
            weights[0][0][:, CL_OBS_COLS] += theta[off : off + n_w0].reshape(self.h0, self.n_cols)
            off += n_w0
            weights[0][1][:] += theta[off : off + self.h0]
            off += self.h0
        n_wl = self.out_dim * self.h_last
        weights[-1][0][:, :] += theta[off : off + n_wl].reshape(self.out_dim, self.h_last)
        off += n_wl
        weights[-1][1][:] += theta[off : off + self.out_dim]
        return weights


# ---------------------------------------------------------------------------
# Cached Worker MuJoCo Environments (Exact Bounty1 Obstacle Parity!)
# ---------------------------------------------------------------------------

_WORKER_CACHE: dict[str, Any] = {}


def _load_bounty1_or_v2_model(xml_path: str, terrain: str) -> mujoco.MjModel:
    """Use exact eval_s10_bounty1_mujoco obstacle scenes when available, else v2_eval."""
    if terrain in ("flat", "boxes_12cm", "stairs_08cm", "stairs_12cm", "stairs_16cm", "slope_15deg", "track"):
        xml_p = Path(xml_path).resolve()
        if terrain == "flat":
            m = mujoco.MjModel.from_xml_path(str(xml_p))
        elif terrain == "track":
            m = mujoco.MjModel.from_xml_path(str(xml_p.parent / "S10_track.xml"))
        else:
            # Reuse exact Bounty #1 scene XML builder!
            xml_str, work_dir = mj_eval.build_procedural_obstacle_xml(xml_p, terrain)
            cwd_prev = os.getcwd()
            try:
                os.chdir(str(work_dir))
                m = mujoco.MjModel.from_xml_string(xml_str)
            finally:
                os.chdir(cwd_prev)
        m.opt.timestep = mj_eval.DT_SIM
        return m
    return v2_eval._load_model(xml_path, terrain)


def _get_worker_env(xml_path: str, terrain: str = "flat") -> dict[str, Any]:
    key = f"env::{xml_path}::{terrain}"
    if key not in _WORKER_CACHE:
        base_model = _load_bounty1_or_v2_model(xml_path, terrain)
        work_model = _load_bounty1_or_v2_model(xml_path, terrain)
        data = mujoco.MjData(work_model)
        base_id = mujoco.mj_name2id(work_model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        _WORKER_CACHE[key] = {
            "base_model": base_model,
            "model": work_model,
            "data": data,
            "base_id": base_id,
            "orig_friction": base_model.geom_friction[:, 0].copy(),
            "orig_mass": float(base_model.body_mass[base_id]),
            "orig_ipos": base_model.body_ipos[base_id].copy(),
        }
    return _WORKER_CACHE[key]


def capture_settled_snapshots(
    xml_path: str, ref_weights: list[tuple[np.ndarray, np.ndarray]]
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Capture exact settled (qpos, qvel, last_act) for full_fsm (4.0s StandUp + 3.5s RL) and fast spawn."""
    snaps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mode in ("full_fsm", "fast"):
        model = _load_bounty1_or_v2_model(xml_path, "flat")
        data = mujoco.MjData(model)
        last_act = np.zeros(16, dtype=np.float32)
        pos_cmd = mj_eval.DOF_DEFAULT_ROBOT.copy()
        vel_cmd = np.zeros(16, dtype=np.float32)
        kp_cmd = mj_eval.KP_DEFAULT.copy()
        kd_cmd = mj_eval.KD_DEFAULT.copy()

        if mode == "full_fsm":
            data.qpos[:3] = np.array([0.0, 0.0, 0.20], dtype=np.float64)
            data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            data.qpos[7 : 7 + 16] = mj_eval.JOINT_INIT_CROUCH
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            stand_dur = 2.0
            init_q = data.qpos[7 : 7 + 16].astype(np.float32).copy()
            hy_pre, kn_pre = mj_eval._ik_hipy_knee(0.08)
            goal_pre = np.array(
                [0.0, hy_pre, kn_pre, 0.0, 0.0, hy_pre, kn_pre, 0.0, 0.0, -hy_pre, -kn_pre, 0.0, 0.0, -hy_pre, -kn_pre, 0.0],
                dtype=np.float32,
            )
            for s in range(int(round(4.0 / mj_eval.DT_SIM))):
                if s % mj_eval.FSM_SUBSTEPS == 0:
                    t = s * mj_eval.DT_SIM
                    kp_cmd[:] = np.array([120.0, 120.0, 120.0, 0.0] * 4, dtype=np.float32)
                    if t <= stand_dur:
                        kd_cmd[:] = np.array([2.0, 2.0, 2.0, 0.0] * 4, dtype=np.float32)
                        for j in range(16):
                            pos_cmd[j] = mj_eval._cubic_spline_pos(float(init_q[j]), 0.0, float(goal_pre[j]), 0.0, t, stand_dur)
                            vel_cmd[j] = mj_eval._cubic_spline_vel(float(init_q[j]), 0.0, float(goal_pre[j]), 0.0, t, stand_dur)
                    else:
                        nt = t - stand_dur
                        dt_f = 0.005
                        hn = mj_eval._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                        hx = mj_eval._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + dt_f, stand_dur)
                        hy, kn = mj_eval._ik_hipy_knee(hn)
                        hyn, knn = mj_eval._ik_hipy_knee(hx)
                        dhy, dkn = (hyn - hy) / dt_f, (knn - kn) / dt_f
                        pos_cmd[:] = np.array([0.0, hy, kn, 0.0, 0.0, hy, kn, 0.0, 0.0, -hy, -kn, 0.0, 0.0, -hy, -kn, 0.0], dtype=np.float32)
                        vel_cmd[:] = np.array([0.0, dhy, dkn, 0.0, 0.0, dhy, dkn, 0.0, 0.0, -dhy, -dkn, 0.0, 0.0, -dhy, -dkn, 0.0], dtype=np.float32)
                        kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
                q = data.qpos[7 : 7 + 16].astype(np.float32)
                dq = data.qvel[6 : 6 + 16].astype(np.float32)
                data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)

            # Also save the exact post-StandUpState pre-RL snapshot!
            snaps["pre_rl_standup"] = (data.qpos.copy(), data.qvel.copy(), np.zeros(16, dtype=np.float32))

            run_cnt = 0
            for s in range(int(round(3.5 / mj_eval.DT_SIM))):
                if s % 20 == 0:
                    obs = v2_eval._compute_obs(data, np.zeros(3, dtype=np.float32), last_act)
                    raw_act = forward_numpy_mlp(ref_weights, obs)
                    last_act = raw_act.copy()
                    eff = raw_act.copy()
                    if run_cnt < 150:
                        ratio = run_cnt / 150.0
                        eff *= ratio
                        kp_cmd[:] = mj_eval.KP_DEFAULT * (0.2 + 0.8 * ratio)
                        kd_cmd[:] = mj_eval.KD_DEFAULT * 1.5
                    else:
                        kp_cmd[:] = mj_eval.KP_DEFAULT
                        kd_cmd[:] = mj_eval.KD_DEFAULT
                    tmp = eff[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
                    for leg in range(4):
                        pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                        pos_cmd[leg * 4 + 3] = 0.0
                        vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                        vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]
                    run_cnt += 1
                q = data.qpos[7 : 7 + 16].astype(np.float32)
                dq = data.qvel[6 : 6 + 16].astype(np.float32)
                data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)
        else:
            data.qpos[:3] = np.array([0.0, 0.0, v2_eval.SPAWN_FAST_Z], dtype=np.float64)
            data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            data.qpos[7 : 7 + 16] = mj_eval.DOF_DEFAULT_ROBOT
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            for s in range(int(round(1.0 / mj_eval.DT_SIM))):
                if s % 20 == 0:
                    obs = v2_eval._compute_obs(data, np.zeros(3, dtype=np.float32), last_act)
                    raw_act = forward_numpy_mlp(ref_weights, obs)
                    last_act = raw_act.copy()
                    tmp = raw_act[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
                    for leg in range(4):
                        pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                        pos_cmd[leg * 4 + 3] = 0.0
                        vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                        vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]
                q = data.qpos[7 : 7 + 16].astype(np.float32)
                dq = data.qvel[6 : 6 + 16].astype(np.float32)
                data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                mujoco.mj_step(model, data)

        snaps[mode] = (data.qpos.copy(), data.qvel.copy(), last_act.copy())
    return snaps


def _rollout_fast_eval(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    snap: tuple[np.ndarray, np.ndarray, np.ndarray],
    case: dict[str, Any],
) -> dict[str, float]:
    """Run one fast 1000 Hz MuJoCo evaluation rollout from cached snapshot with exact DR."""
    terrain = case.get("terrain", "flat")
    env = _get_worker_env(xml_path, terrain)
    model: mujoco.MjModel = env["model"]
    data: mujoco.MjData = env["data"]
    base_id: int = env["base_id"]

    model.geom_friction[:, 0] = env["orig_friction"] * float(case.get("friction_scale", 1.0))
    model.dof_frictionloss[6 : 6 + 16] = float(case.get("joint_stiction_nm", 0.0))
    model.body_mass[base_id] = env["orig_mass"] + float(case.get("payload_kg", 0.0))
    model.body_ipos[base_id] = env["orig_ipos"] + np.array(
        [float(case.get("com_x", 0.0)), float(case.get("com_y", 0.0)), 0.0], dtype=np.float64
    )

    qpos0, qvel0, last_act0 = snap
    mujoco.mj_resetData(model, data)
    data.qpos[: len(qpos0)] = qpos0
    data.qvel[: len(qvel0)] = qvel0
    if terrain == "track":
        data.qpos[0] = 0.0
        data.qpos[1] = -2.5
        data.qpos[2] = v2_eval.SPAWN_FAST_Z
    elif terrain != "flat":
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
    mujoco.mj_forward(model, data)

    kp_run = mj_eval.KP_DEFAULT * float(case.get("kp_scale", 1.0))
    kd_run = mj_eval.KD_DEFAULT.copy()
    kp_cmd = kp_run.copy()
    kd_cmd = kd_run.copy()
    last_act = last_act0.copy()
    prev_act = last_act0.copy()
    pos_cmd = mj_eval.DOF_DEFAULT_ROBOT.copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    # Optional: run exact 3.5s StandUpState -> RLControlState gain ramp if requested!
    if case.get("run_standup_ramp", False):
        run_cnt = 0
        for s in range(int(round(3.5 / mj_eval.DT_SIM))):
            if s % 20 == 0:
                obs = v2_eval._compute_obs(data, np.zeros(3, dtype=np.float32), last_act)
                raw = forward_numpy_mlp(weights, obs)
                if (not np.all(np.isfinite(raw))) or float(np.max(np.abs(raw))) > 18.0:
                    return {"survived": 0.0}
                last_act = raw.copy()
                eff = raw.copy()
                if run_cnt < 150:
                    ratio = run_cnt / 150.0
                    eff *= ratio
                    kp_cmd[:] = kp_run * (0.2 + 0.8 * ratio)
                    kd_cmd[:] = kd_run * 1.5
                else:
                    kp_cmd[:] = kp_run
                    kd_cmd[:] = kd_run
                tmp = eff[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
                for leg in range(4):
                    pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                    pos_cmd[leg * 4 + 3] = 0.0
                    vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                    vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]
                run_cnt += 1
            q = data.qpos[7 : 7 + 16].astype(np.float32)
            dq = data.qvel[6 : 6 + 16].astype(np.float32)
            data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)
        prev_act = last_act.copy()

    delay_steps = int(case.get("delay", 0))
    delay_q = [last_act.copy() for _ in range(max(1, delay_steps + 1))]
    duration_s = float(case.get("duration_s", 6.0))
    steady_s = float(case.get("steady_s", 1.5))
    n_sim = int(round(duration_s / mj_eval.DT_SIM))
    steady_idx = int(round(steady_s / mj_eval.DT_SIM))
    cmd_sched = case["cmd_schedule"]

    # Brief 0.3s settle under DR mass/CoM shift
    if (not case.get("run_standup_ramp", False)) and (
        abs(case.get("payload_kg", 0.0)) > 1e-6 or abs(case.get("com_y", 0.0)) > 1e-6 or abs(case.get("com_x", 0.0)) > 1e-6
    ):
        for s in range(300):
            if s % 20 == 0:
                obs = v2_eval._compute_obs(data, np.zeros(3, dtype=np.float32), last_act)
                raw = forward_numpy_mlp(weights, obs)
                if (not np.all(np.isfinite(raw))) or float(np.max(np.abs(raw))) > 18.0:
                    return {"survived": 0.0}
                last_act = raw.copy()
                tmp = raw[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
                for leg in range(4):
                    pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                    pos_cmd[leg * 4 + 3] = 0.0
                    vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                    vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]
            q = data.qpos[7 : 7 + 16].astype(np.float32)
            dq = data.qvel[6 : 6 + 16].astype(np.float32)
            data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)
        prev_act = last_act.copy()
        delay_q = [last_act.copy() for _ in range(max(1, delay_steps + 1))]

    p0 = data.qpos[:3].copy()
    rpy0 = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
    yaw0 = float(rpy0[2])
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    prev_yaw = yaw0
    cum_yaw = 0.0

    survived = 1.0
    vx_l, vy_l, wz_l = [], [], []
    roll_l, pitch_l, jerk_l = [], [], []
    s0_wz_l, s1_wz_l, first2s_wz = [], [], []
    tau_sq = np.zeros(16, dtype=np.float64)
    tau_n = 0
    max_x = 0.0

    for s in range(n_sim):
        t = s * mj_eval.DT_SIM
        cur_cmd = cmd_sched[0][1]
        for t_sw, c_sw in cmd_sched:
            if t >= t_sw - 1e-9:
                cur_cmd = c_sw
        cmd_arr = np.asarray(cur_cmd, dtype=np.float32)

        if s % 20 == 0:
            obs = v2_eval._compute_obs(data, cmd_arr, last_act)
            raw = forward_numpy_mlp(weights, obs)
            if (not np.all(np.isfinite(raw))) or float(np.max(np.abs(raw))) > 18.0:
                survived = 0.0
                break
            if s >= steady_idx:
                jerk_l.append(float(np.sqrt(np.mean((raw - prev_act) ** 2))))
            prev_act = raw.copy()
            last_act = raw.copy()
            delay_q.append(raw.copy())
            eff = delay_q.pop(0) if delay_steps > 0 else raw
            tmp = eff[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
            for leg in range(4):
                pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                pos_cmd[leg * 4 + 3] = 0.0
                vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]

        q = data.qpos[7 : 7 + 16].astype(np.float32)
        dq = data.qvel[6 : 6 + 16].astype(np.float32)
        tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        tau_sq += tau.astype(np.float64) ** 2
        tau_n += 1

        if s % 10 == 0:
            rpy = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
            rot_m = mj_eval.rpy_to_rotmat(rpy)
            v_b = rot_m.T @ data.qvel[:3].astype(np.float32)
            w_b = data.sensordata[7:10].astype(np.float32)
            cum_yaw += (float(rpy[2]) - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi
            prev_yaw = float(rpy[2])

            dx_w = float(data.qpos[0] - p0[0])
            dy_w = float(data.qpos[1] - p0[1])
            dx_loc = c0 * dx_w + s0 * dy_w
            if dx_loc > max_x:
                max_x = dx_loc

            if t < 1.0:
                s0_wz_l.append(float(w_b[2]))
            elif t < 2.0:
                s1_wz_l.append(float(w_b[2]))
            if t < 2.0:
                first2s_wz.append(abs(float(w_b[2])))

            if s >= steady_idx:
                vx_l.append(float(v_b[0]))
                vy_l.append(float(v_b[1]))
                wz_l.append(float(w_b[2]))
                roll_l.append(math.degrees(float(rpy[0])))
                pitch_l.append(math.degrees(float(rpy[1])))

            if abs(math.degrees(float(rpy[0]))) > 55.0 or abs(math.degrees(float(rpy[1]))) > 55.0:
                survived = 0.0
                break
            if terrain == "flat" and float(data.qpos[2]) < 0.20:
                survived = 0.0
                break

    dx_w = float(data.qpos[0] - p0[0])
    dy_w = float(data.qpos[1] - p0[1])
    net_dx = c0 * dx_w + s0 * dy_w
    net_dy = -s0 * dx_w + c0 * dy_w
    mean_tau_sq = tau_sq / max(tau_n, 1)

    peak_250ms_wz = 0.0
    if len(first2s_wz) >= 25:
        arr_w = np.asarray(first2s_wz, dtype=np.float64)
        cs = np.cumsum(np.insert(arr_w, 0, 0.0))
        peak_250ms_wz = float(np.max((cs[25:] - cs[:-25]) / 25.0))

    return {
        "survived": survived,
        "mean_vx": float(np.mean(vx_l)) if vx_l else 0.0,
        "mean_vy": float(np.mean(vy_l)) if vy_l else 0.0,
        "mean_wz": float(np.mean(wz_l)) if wz_l else 0.0,
        "std_vx": float(np.std(vx_l)) if vx_l else 1.0,
        "std_vy": float(np.std(vy_l)) if vy_l else 1.0,
        "std_wz": float(np.std(wz_l)) if wz_l else 1.0,
        "net_dx": net_dx,
        "net_dy": net_dy,
        "max_x": max_x,
        "dyaw_deg": math.degrees(cum_yaw),
        "roll_rms": float(np.sqrt(np.mean(np.square(roll_l)))) if roll_l else 30.0,
        "pitch_rms": float(np.sqrt(np.mean(np.square(pitch_l)))) if pitch_l else 30.0,
        "jerk_rms": float(np.sqrt(np.mean(np.square(jerk_l)))) if jerk_l else 1.0,
        "total_tau_sq": float(np.sum(mean_tau_sq)),
        "max_rms": float(math.sqrt(float(np.max(mean_tau_sq)))),
        "s0_wz": float(np.mean(s0_wz_l)) if s0_wz_l else 0.0,
        "s1_wz": float(np.mean(s1_wz_l)) if s1_wz_l else 0.0,
        "peak_250ms_wz": peak_250ms_wz,
    }


def _score_case(role: str, case: dict[str, Any], m: dict[str, float]) -> float:
    if m.get("survived", 0.0) < 0.5:
        return -80.0
    cmd = case["cmd_schedule"][-1][1]
    cx, cy, cz = float(cmd[0]), float(cmd[1]), float(cmd[2])
    score = 0.0

    if role == "zero":
        score -= 220.0 * math.hypot(m["net_dx"], m["net_dy"])
        score -= 5.0 * abs(m["dyaw_deg"])
        score -= 120.0 * (abs(m["mean_vx"]) + abs(m["mean_vy"]) + abs(m["mean_wz"]))
        score -= 0.025 * m["total_tau_sq"] + 0.5 * max(0.0, m["max_rms"] - 5.0)
        score -= 1.8 * m["roll_rms"] + 1.8 * m["pitch_rms"]
        return score

    if role == "low_vx":
        err = abs(m["mean_vx"] - cx)
        score -= 80.0 * err + 10.0 * m["std_vx"]
        rel = (m["mean_vx"] / cx) if abs(cx) > 1e-4 else 0.0
        if rel < 0.72:
            score -= 35.0 * (0.72 - rel)
        elif rel > 1.25:
            score -= 25.0 * (rel - 1.25)
        score -= 25.0 * abs(m["mean_vy"]) + 25.0 * abs(m["mean_wz"]) + 1.0 * abs(m["dyaw_deg"])
        score -= 0.022 * m["total_tau_sq"] + 0.6 * max(0.0, m["max_rms"] - 5.2)
        score -= 1.5 * m["roll_rms"] + 1.5 * m["pitch_rms"]
        return score

    if role in ("low_vy_pos", "low_vy_neg"):
        err = abs(m["mean_vy"] - cy)
        score -= 85.0 * err + 5.0 * m["std_vy"]
        rel = (m["mean_vy"] / cy) if abs(cy) > 1e-4 else 0.0
        # Strict anti-freeze & anti-runaway guardrail!
        if rel < 0.45:
            score -= 55.0
        if rel < 0.78:
            score -= 38.0 * (0.78 - rel)
        elif rel > 1.22:
            score -= 38.0 * (rel - 1.22)
        # Straightness: zero forward/back creep & zero yaw drift
        score -= 32.0 * abs(m["net_dx"]) + 28.0 * abs(m["mean_vx"])
        score -= 1.8 * abs(m["dyaw_deg"]) + 24.0 * abs(m["mean_wz"])
        # Smooth upright gait + soft-startup + strong Gate-4 thermal lock (tau2 <= 320, maxRMS <= 8.5 Nm!)
        score -= 1.8 * m["roll_rms"] + 1.4 * m["pitch_rms"] + 12.0 * m["jerk_rms"]
        score -= 30.0 * max(0.0, m["peak_250ms_wz"] - 0.085)
        score -= 0.032 * m["total_tau_sq"] + 2.8 * max(0.0, m["max_rms"] - 8.2) + 0.06 * max(0.0, m["total_tau_sq"] - 320.0)
        return score

    if role == "low_wz":
        err = abs(m["mean_wz"] - cz)
        score -= 90.0 * err + 5.0 * m["std_wz"]
        rel = (m["mean_wz"] / cz) if abs(cz) > 1e-4 else 0.0
        if rel < 0.45:
            score -= 55.0
        if rel < 0.80:
            score -= 36.0 * (0.80 - rel)
        elif rel > 1.20:
            score -= 36.0 * (rel - 1.20)
        if abs(cz) <= 0.06:
            score -= 65.0 * max(0.0, m["peak_250ms_wz"] - 0.072)
            score -= 24.0 * abs(m["s0_wz"] - cz) + 20.0 * abs(m["s1_wz"] - cz)
        score -= 35.0 * math.hypot(m["net_dx"], m["net_dy"])
        score -= 26.0 * (abs(m["mean_vx"]) + abs(m["mean_vy"]))
        score -= 1.8 * m["roll_rms"] + 1.4 * m["pitch_rms"] + 12.0 * m["jerk_rms"]
        score -= 0.035 * m["total_tau_sq"] + 3.0 * max(0.0, m["max_rms"] - 6.8) + 0.08 * max(0.0, m["total_tau_sq"] - 195.0)
        return score

    if role == "cruise":
        score -= 28.0 * (abs(m["mean_vx"] - cx) + abs(m["mean_vy"] - cy) + abs(m["mean_wz"] - cz))
        if abs(cy) > 0.20 and abs(m["mean_vy"]) < 0.70 * abs(cy):
            score -= 30.0
        score -= 0.025 * m["total_tau_sq"] + 0.8 * max(0.0, m["max_rms"] - 6.5)
        score -= 1.8 * m["roll_rms"] + 0.8 * abs(m["dyaw_deg"])
        return score

    if role == "obs":
        target_x = float(case.get("target_x", 5.0))
        score += 3.5 * min(m["max_x"], target_x + 2.0)
        score -= 0.004 * m["total_tau_sq"]
        return score

    return score


def _eval_candidate_worker(args: tuple[Any, ...]) -> float:
    base_weights, head_only, theta, xml_path, snaps, cases = args
    param = StructuredSubspaceParam(base_weights, head_only=head_only)
    weights = param.apply_delta(theta)
    total = 0.0
    for c in cases:
        snap_key = "pre_rl_standup" if c.get("run_standup_ramp", False) else c.get("spawn_mode", "full_fsm")
        snap = snaps[snap_key]
        m = _rollout_fast_eval(weights, xml_path, snap, c)
        total += float(c.get("weight", 1.0)) * _score_case(c["role"], c, m)
    return total


def build_specialist_cases(specialist: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(role: str, cmd: list[float], spawn: str = "full_fsm", dur: float = 5.5, weight: float = 1.0, **dr: Any) -> None:
        c = {
            "role": role,
            "cmd_schedule": [(0.0, cmd)],
            "spawn_mode": spawn,
            "duration_s": dur,
            "steady_s": 1.5,
            "weight": weight,
        }
        c.update(dr)
        cases.append(c)

    if specialist == "low_vx_dr":
        add("zero", [0.0, 0.0, 0.0], "full_fsm", 4.5, 1.5, run_standup_ramp=True)
        add("zero", [0.0, 0.0, 0.0], "fast", 4.5, 1.0)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.6)
        add("low_vx", [-0.05, 0.0, 0.0], "full_fsm", 5.5, 1.6)
        add("low_vx", [0.025, 0.0, 0.0], "full_fsm", 5.5, 1.0)
        add("low_vx", [0.08, 0.0, 0.0], "fast", 5.0, 0.8)
        # Heavy emphasis on 0.50 Nm stiction rejection + full DR
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 2.8, joint_stiction_nm=0.50)
        add("low_vx", [-0.05, 0.0, 0.0], "full_fsm", 5.5, 1.6, joint_stiction_nm=0.50)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.2, friction_scale=0.40)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.2, payload_kg=5.0)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.1, delay=1)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.0, kp_scale=0.85)

    elif specialist == "low_vy_pos_dr":
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 2.2, run_standup_ramp=True)
        add("low_vy_pos", [0.0, 0.05, 0.0], "fast", 5.5, 1.4)
        add("low_vy_pos", [0.0, 0.025, 0.0], "full_fsm", 5.5, 1.0)
        add("low_vy_pos", [0.0, 0.08, 0.0], "fast", 5.0, 0.9)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.6, friction_scale=0.45)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.4, friction_scale=0.65)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.5, joint_stiction_nm=0.45)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.4, payload_kg=3.5)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.5, com_y=0.02)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.5, com_y=-0.02)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.8, delay=1)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.0, kp_scale=0.85)

    elif specialist == "low_vy_neg_dr":
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 2.2, run_standup_ramp=True)
        add("low_vy_neg", [0.0, -0.05, 0.0], "fast", 5.5, 1.4)
        add("low_vy_neg", [0.0, -0.025, 0.0], "full_fsm", 5.5, 1.0)
        add("low_vy_neg", [0.0, -0.08, 0.0], "fast", 5.0, 0.9)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.6, friction_scale=0.45)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.4, friction_scale=0.65)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.5, joint_stiction_nm=0.45)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.4, payload_kg=3.5)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 2.0, com_y=-0.02)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.4, com_y=0.02)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.8, delay=1)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.0, kp_scale=0.85)

    elif specialist == "low_wz_dr":
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 2.2, run_standup_ramp=True)
        add("low_wz", [0.0, 0.0, -0.05], "full_fsm", 5.5, 2.2, run_standup_ramp=True)
        add("low_wz", [0.0, 0.0, 0.05], "fast", 5.5, 1.6)
        add("low_wz", [0.0, 0.0, -0.05], "fast", 5.5, 1.6)
        add("low_wz", [0.0, 0.0, 0.030], "full_fsm", 5.5, 1.1)
        add("low_wz", [0.0, 0.0, -0.030], "full_fsm", 5.5, 1.1)
        add("low_wz", [0.0, 0.0, 0.08], "fast", 5.0, 0.8)
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 1.4, friction_scale=0.45)
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 1.4, friction_scale=1.40)
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 1.4, joint_stiction_nm=0.45)
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 1.3, payload_kg=3.5)
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 1.4, delay=1)

    elif specialist == "head_polish":
        add("zero", [0.0, 0.0, 0.0], "full_fsm", 6.0, 2.6, run_standup_ramp=True)
        add("zero", [0.0, 0.0, 0.0], "fast", 5.5, 1.8)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.5)
        add("low_vx", [-0.05, 0.0, 0.0], "full_fsm", 5.5, 1.5)
        add("low_vx", [0.05, 0.0, 0.0], "fast", 5.5, 1.3)
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 5.5, 1.4, joint_stiction_nm=0.50)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.8)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.8)
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 5.5, 1.2, delay=1)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 5.5, 1.2, com_y=-0.02)
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 5.5, 1.8)
        add("low_wz", [0.0, 0.0, -0.05], "full_fsm", 5.5, 2.0)
        add("low_wz", [0.0, 0.0, -0.05], "fast", 5.5, 1.5)
        add("cruise", [0.50, 0.0, 0.0], "full_fsm", 5.0, 1.6)
        add("cruise", [0.0, 0.40, 0.0], "full_fsm", 5.0, 1.6)
        add("obs", [0.60, 0.0, 0.0], "full_fsm", 8.0, 1.4, terrain="boxes_12cm", target_x=6.0)
        add("obs", [1.50, 0.0, 0.0], "fast", 8.0, 1.4, terrain="boxes_12cm", target_x=11.0)
        add("obs", [0.60, 0.0, 0.0], "full_fsm", 8.0, 1.4, terrain="stairs_08cm", target_x=4.8)
        add("obs", [1.50, 0.0, 0.0], "fast", 8.0, 1.4, terrain="stairs_12cm", target_x=6.0)
        add("obs", [0.65, 0.0, 0.0], "full_fsm", 8.0, 1.4, terrain="slope_15deg", target_x=7.0)

    return cases


def run_es_specialist(
    name: str,
    base_onnx: str,
    xml_path: str,
    out_onnx: str,
    gens: int = 70,
    pop_size: int = 32,
    sigma: float = 0.010,
    lr: float = 0.007,
    workers: int = 16,
    head_only: bool = False,
    seed: int = 42,
) -> str:
    """Train one closed-loop 1000 Hz MuJoCo DR specialist via antithetic rank-NES."""
    print(f"\n=== [Stage 2A] ES Specialist '{name}' (base={Path(base_onnx).name}, gens={gens}, pop={pop_size}, sigma={sigma}) ===")
    t0 = time.time()
    base_weights = extract_numpy_weights_from_onnx(base_onnx)
    snaps = capture_settled_snapshots(xml_path, base_weights)
    cases = build_specialist_cases(name)
    param = StructuredSubspaceParam(base_weights, head_only=head_only)
    rng = np.random.default_rng(seed)

    theta = np.zeros(param.dim, dtype=np.float32)
    m_adam = np.zeros(param.dim, dtype=np.float32)
    v_adam = np.zeros(param.dim, dtype=np.float32)

    best_score = _eval_candidate_worker((base_weights, head_only, theta, xml_path, snaps, cases))
    best_theta = theta.copy()
    print(f"  [gen 000] baseline score = {best_score:+.3f} (subspace dim={param.dim}, cases={len(cases)})")

    half_pop = max(4, pop_size // 2)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for g in range(1, gens + 1):
            cur_sigma = sigma * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * g / max(gens, 1))))
            eps = rng.standard_normal((half_pop, param.dim)).astype(np.float32)
            thetas = []
            for i in range(half_pop):
                thetas.append(theta + cur_sigma * eps[i])
                thetas.append(theta - cur_sigma * eps[i])

            tasks = [(base_weights, head_only, th, xml_path, snaps, cases) for th in thetas]
            scores = np.asarray(list(ex.map(_eval_candidate_worker, tasks)), dtype=np.float64)

            max_idx = int(np.argmax(scores))
            if float(scores[max_idx]) > best_score:
                best_score = float(scores[max_idx])
                best_theta = thetas[max_idx].copy()

            order = np.argsort(scores)
            ranks = np.empty_like(scores)
            ranks[order] = np.linspace(-0.5, 0.5, len(scores))
            diff_ranks = ranks[0::2] - ranks[1::2]
            grad = (diff_ranks[:, None] * eps).mean(axis=0).astype(np.float32) / max(cur_sigma, 1e-6)
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 1e-8:
                grad = grad / gnorm

            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            m_hat = m_adam / (1.0 - 0.9**g)
            v_hat = v_adam / (1.0 - 0.999**g)
            cur_lr = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * g / max(gens, 1))))
            theta += cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            if g % 10 == 0 or g == gens:
                mean_score = _eval_candidate_worker((base_weights, head_only, theta, xml_path, snaps, cases))
                if mean_score > best_score:
                    best_score = mean_score
                    best_theta = theta.copy()
                print(
                    f"  [gen {g:03d}/{gens:03d}] mean={mean_score:+.3f} pop_best={scores[max_idx]:+.3f} "
                    f"global_best={best_score:+.3f} | theta_l2={np.linalg.norm(theta):.3f} ({time.time()-t0:.1f}s)"
                )

    final_weights = param.apply_delta(best_theta)
    mlp = mlp_from_numpy_weights(final_weights)
    Path(out_onnx).parent.mkdir(parents=True, exist_ok=True)
    max_err = ws.export_actor_mlp_to_onnx(mlp, out_onnx)
    print(f"  [SAVED] {out_onnx} (best_score={best_score:+.3f}, ort_err={max_err:.2e}, elapsed={time.time()-t0:.1f}s)")
    return out_onnx


# ---------------------------------------------------------------------------
# Closed-Loop DAgger Episode Collector (supports StandUpState Ramp + Exact Obstacles!)
# ---------------------------------------------------------------------------

def _collect_dagger_episode_worker(args: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out mixed student/teacher trajectory and label every state with the active specialist teacher."""
    ep_spec, xml_path, snaps, teacher_map_weights, student_weights, beta = args
    terrain = ep_spec.get("terrain", "flat")
    env = _get_worker_env(xml_path, terrain)
    model: mujoco.MjModel = env["model"]
    data: mujoco.MjData = env["data"]
    base_id: int = env["base_id"]

    model.geom_friction[:, 0] = env["orig_friction"] * float(ep_spec.get("friction_scale", 1.0))
    model.dof_frictionloss[6 : 6 + 16] = float(ep_spec.get("joint_stiction_nm", 0.0))
    model.body_mass[base_id] = env["orig_mass"] + float(ep_spec.get("payload_kg", 0.0))
    model.body_ipos[base_id] = env["orig_ipos"] + np.array(
        [float(ep_spec.get("com_x", 0.0)), float(ep_spec.get("com_y", 0.0)), 0.0], dtype=np.float64
    )

    is_ramp = bool(ep_spec.get("is_standup_ramp", False))
    spawn = "pre_rl_standup" if is_ramp else ep_spec.get("spawn_mode", "full_fsm")
    q0, v0, la0 = snaps[spawn]
    mujoco.mj_resetData(model, data)
    data.qpos[: len(q0)] = q0
    data.qvel[: len(v0)] = v0
    if terrain == "track":
        data.qpos[0] = 0.0
        data.qpos[1] = -2.5
        data.qpos[2] = v2_eval.SPAWN_FAST_Z
    elif terrain != "flat":
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
    mujoco.mj_forward(model, data)

    kp_run = mj_eval.KP_DEFAULT * float(ep_spec.get("kp_scale", 1.0))
    kd_run = mj_eval.KD_DEFAULT.copy()
    kp_cmd = kp_run.copy()
    kd_cmd = kd_run.copy()
    last_act = la0.copy()
    pos_cmd = mj_eval.DOF_DEFAULT_ROBOT.copy()
    vel_cmd = np.zeros(16, dtype=np.float32)
    delay_steps = int(ep_spec.get("delay", 0))
    delay_q = [last_act.copy() for _ in range(max(1, delay_steps + 1))]

    duration_s = 3.5 if is_ramp else float(ep_spec.get("duration_s", 7.0))
    n_sim = int(round(duration_s / mj_eval.DT_SIM))
    cmd_sched = ep_spec["cmd_schedule"]
    sample_w = float(ep_spec.get("sample_weight", 1.0))
    teacher_route: str = ep_spec["teacher"]
    rng = np.random.default_rng(int(ep_spec.get("seed", 0)))
    use_teacher_rollout = (student_weights is None) or (float(rng.random()) < beta)

    obs_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []
    w_buf: list[float] = []

    def pick_teacher(cmd_v: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        if teacher_route != "auto_cmd":
            return teacher_map_weights[teacher_route]
        ax, ay, az = abs(float(cmd_v[0])), abs(float(cmd_v[1])), abs(float(cmd_v[2]))
        if ax < 0.014 and ay < 0.014 and az < 0.014:
            return teacher_map_weights["low_vx"]
        if ay >= 0.014 and ay <= 0.22 and ax < 0.08 and az < 0.08:
            return teacher_map_weights["low_vy_pos" if cmd_v[1] >= 0 else "low_vy_neg"]
        if az >= 0.014 and az <= 0.26 and ax < 0.08 and ay < 0.08:
            return teacher_map_weights["low_wz"]
        if ax >= 0.014 and ax <= 0.22 and ay < 0.08 and az < 0.08:
            return teacher_map_weights["low_vx"]
        if ay >= 0.22 or az >= 0.26:
            return teacher_map_weights["thermal_vywz"]
        return teacher_map_weights["thermal_vx"]

    run_cnt = 0
    for s in range(n_sim):
        t = s * mj_eval.DT_SIM
        cur_cmd = cmd_sched[0][1]
        for t_sw, c_sw in cmd_sched:
            if t >= t_sw - 1e-9:
                cur_cmd = c_sw
        cmd_arr = np.asarray(cur_cmd, dtype=np.float32)

        if s % 20 == 0:
            obs = v2_eval._compute_obs(data, cmd_arr, last_act)
            tw = pick_teacher(cmd_arr)
            t_act = forward_numpy_mlp(tw, obs)
            if (not np.all(np.isfinite(t_act))) or float(np.max(np.abs(t_act))) > 20.0:
                break

            obs_buf.append(obs)
            act_buf.append(t_act)
            w_buf.append(sample_w)

            exec_act = t_act if use_teacher_rollout else forward_numpy_mlp(student_weights, obs)
            if (not np.all(np.isfinite(exec_act))) or float(np.max(np.abs(exec_act))) > 20.0:
                break
            last_act = exec_act.copy()

            eff = exec_act.copy()
            if is_ramp:
                if run_cnt < 150:
                    ratio = run_cnt / 150.0
                    eff *= ratio
                    kp_cmd[:] = kp_run * (0.2 + 0.8 * ratio)
                    kd_cmd[:] = kd_run * 1.5
                else:
                    kp_cmd[:] = kp_run
                    kd_cmd[:] = kd_run
                run_cnt += 1
            else:
                delay_q.append(exec_act.copy())
                eff = delay_q.pop(0) if delay_steps > 0 else exec_act

            tmp = eff[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
            for leg in range(4):
                pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                pos_cmd[leg * 4 + 3] = 0.0
                vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]

        q = data.qpos[7 : 7 + 16].astype(np.float32)
        dq = data.qvel[6 : 6 + 16].astype(np.float32)
        data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)

        if s % 20 == 0:
            rpy = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
            if abs(math.degrees(float(rpy[0]))) > 65.0 or abs(math.degrees(float(rpy[1]))) > 65.0:
                break

    if not obs_buf:
        return np.zeros((0, 57), np.float32), np.zeros((0, 16), np.float32), np.zeros((0,), np.float32)
    return (
        np.asarray(obs_buf, dtype=np.float32),
        np.asarray(act_buf, dtype=np.float32),
        np.asarray(w_buf, dtype=np.float32),
    )


def build_clean_stepping_base_dagger(
    init_onnx: str,
    stepping_teacher_onnx: str,
    xml_path: str,
    out_onnx: str,
    workers: int = 16,
    device: str = "cuda",
) -> str:
    """Stage 2A-0: Distill stepping_teacher (e.g. V1 policy) into a rock-solid native 785KB MLP via 3-round DAgger."""
    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"\n=== [Stage 2A-0] Building Rock-Solid Native 785KB Stepping Base ({Path(stepping_teacher_onnx).name} -> 512/256/128) ===")
    t0 = time.time()
    init_w = extract_numpy_weights_from_onnx(init_onnx)
    step_w = extract_numpy_weights_from_onnx(stepping_teacher_onnx)
    snaps = capture_settled_snapshots(xml_path, step_w)
    teacher_map = {"step": step_w}

    eps: list[dict[str, Any]] = []
    si = 10
    def add(cmd: list[float], spawn: str = "full_fsm", dur: float = 6.5, sw: float = 1.5, **kw: Any) -> None:
        nonlocal si
        si += 1
        e = {"teacher": "step", "cmd_schedule": [(0.0, cmd)], "spawn_mode": spawn, "duration_s": dur, "sample_weight": sw, "seed": si}
        e.update(kw)
        eps.append(e)

    # Exact C++ StandUpState ramp trajectories (nominal + mass/CoM DR)
    for dr in ({}, {"payload_kg": 3.0}, {"com_y": 0.02}, {"com_y": -0.02}, {"joint_stiction_nm": 0.45}):
        add([0.0, 0.0, 0.0], "full_fsm", 3.5, 3.0, is_standup_ramp=True, **dr)
    for spawn in ("full_fsm", "fast"):
        add([0.0, 0.0, 0.0], spawn, 6.0, 2.5)
    for vy in (-0.25, -0.15, -0.08, -0.05, -0.03, -0.025, 0.025, 0.03, 0.05, 0.08, 0.15, 0.25):
        add([0.0, vy, 0.0], "full_fsm", 6.5, 2.5 if abs(vy) <= 0.06 else 1.5)
        add([0.0, vy, 0.0], "fast", 6.0, 1.8)
    for wz in (-0.25, -0.15, -0.08, -0.05, -0.03, 0.03, 0.05, 0.08, 0.15, 0.25):
        add([0.0, 0.0, wz], "full_fsm", 6.5, 2.5 if abs(wz) <= 0.06 else 1.5)
        add([0.0, 0.0, wz], "fast", 6.0, 1.8)
    for vx in (-0.15, -0.05, 0.05, 0.15):
        add([vx, 0.0, 0.0], "full_fsm", 5.5, 1.4)
    # Include mild DR so closed-loop stepping base already generalizes across perturbations
    for dr in ({"friction_scale": 0.65}, {"joint_stiction_nm": 0.35}, {"payload_kg": 2.0}, {"com_y": 0.02}, {"com_y": -0.02}, {"delay": 1}):
        add([0.0, 0.05, 0.0], "full_fsm", 6.0, 1.8, **dr)
        add([0.0, -0.05, 0.0], "full_fsm", 6.0, 1.8, **dr)
        add([0.0, 0.0, 0.05], "full_fsm", 6.0, 1.8, **dr)
        add([0.0, 0.0, -0.05], "full_fsm", 6.0, 1.8, **dr)

    student = mlp_from_numpy_weights(init_w).to(dev)
    all_X, all_Y, all_W = [], [], []
    for rd, (beta, lr) in enumerate([(1.0, 8e-4), (0.45, 4e-4), (0.15, 2e-4)]):
        stu_w = None if rd == 0 else extract_numpy_weights_from_mlp(student)
        tasks = [(ep, xml_path, snaps, teacher_map, stu_w, beta) for ep in eps]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_collect_dagger_episode_worker, tasks))
        all_X.append(np.concatenate([r[0] for r in res if len(r[0]) > 0], axis=0))
        all_Y.append(np.concatenate([r[1] for r in res if len(r[1]) > 0], axis=0))
        all_W.append(np.concatenate([r[2] for r in res if len(r[2]) > 0], axis=0))
        X_t = torch.from_numpy(np.concatenate(all_X, axis=0)).to(dev)
        Y_t = torch.from_numpy(np.concatenate(all_Y, axis=0)).to(dev)
        W_t = torch.from_numpy(np.concatenate(all_W, axis=0)).to(dev)
        W_t = W_t / torch.mean(W_t)
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=lr * 0.1)
        last_mse = 0.0
        for _ in range(30):
            perm = torch.randperm(X_t.shape[0], device=dev)
            tot_m, nb = 0.0, 0
            for i in range(0, X_t.shape[0], 1024):
                idx = perm[i : i + 1024]
                pred = student(X_t[idx])
                diff = pred - Y_t[idx]
                loss = torch.mean(torch.mean(diff * diff, dim=1) * W_t[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
                tot_m += float(torch.mean(diff * diff).item())
                nb += 1
            sched.step()
            last_mse = tot_m / max(nb, 1)
        print(f"  [SteppingBase R{rd+1}/3] buffer={X_t.shape[0]:,} mse={last_mse:.3e} ({time.time()-t0:.1f}s)")

    Path(out_onnx).parent.mkdir(parents=True, exist_ok=True)
    ws.export_actor_mlp_to_onnx(student.cpu(), out_onnx)

    # Immediate full_fsm verification so we KNOW base_stepping_785k moves & never explodes!
    chk_specs = [
        {"name": "zero", "onnx_path": out_onnx, "xml_path": xml_path, "cmd_schedule": [(0.0, [0, 0, 0])], "duration_s": 8.0, "steady_start_s": 2.0, "spawn_mode": "full_fsm", "terrain": "flat"},
        {"name": "vy+", "onnx_path": out_onnx, "xml_path": xml_path, "cmd_schedule": [(0.0, [0, 0.05, 0])], "duration_s": 8.0, "steady_start_s": 2.0, "spawn_mode": "full_fsm", "terrain": "flat"},
        {"name": "vy-", "onnx_path": out_onnx, "xml_path": xml_path, "cmd_schedule": [(0.0, [0, -0.05, 0])], "duration_s": 8.0, "steady_start_s": 2.0, "spawn_mode": "full_fsm", "terrain": "flat"},
        {"name": "wz+", "onnx_path": out_onnx, "xml_path": xml_path, "cmd_schedule": [(0.0, [0, 0, 0.05])], "duration_s": 8.0, "steady_start_s": 2.0, "spawn_mode": "full_fsm", "terrain": "flat"},
        {"name": "wz-", "onnx_path": out_onnx, "xml_path": xml_path, "cmd_schedule": [(0.0, [0, 0, -0.05])], "duration_s": 8.0, "steady_start_s": 2.0, "spawn_mode": "full_fsm", "terrain": "flat"},
    ]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(v2_eval.run_single_episode, chk_specs):
            print(f"  [BASE-VERIFY {r['name']:4s}] surv={r['survived']} vx={r['mean_vx']:+.4f} vy={r['mean_vy']:+.4f} wz={r['mean_wz']:+.4f} tau2={r['total_tau_sq']:.1f}")
    return out_onnx


# ---------------------------------------------------------------------------
# Stage 2B: Full Multi-Expert Closed-Loop DAgger Episodes
# ---------------------------------------------------------------------------

def build_dagger_episodes() -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    seed_i = 100

    def add(teacher: str, cmd: list[float], spawn: str = "full_fsm", dur: float = 6.5, sw: float = 1.0, **kw: Any) -> None:
        nonlocal seed_i
        seed_i += 1
        e = {
            "teacher": teacher,
            "cmd_schedule": [(0.0, cmd)],
            "spawn_mode": spawn,
            "duration_s": dur,
            "sample_weight": sw,
            "seed": seed_i,
        }
        e.update(kw)
        eps.append(e)

    # 0. Exact C++ StandUpState -> RLControlState 3.5s gain-ramp episodes (prevents any ramp instability!)
    for dr in ({}, {"payload_kg": 3.0}, {"payload_kg": 5.0}, {"com_y": 0.02}, {"com_y": -0.02}, {"joint_stiction_nm": 0.50}, {"kp_scale": 0.85}):
        add("low_vx", [0.0, 0.0, 0.0], "full_fsm", 3.5, 3.2, is_standup_ramp=True, **dr)

    # 1. Zero-hold (both protocols + DR) -> expert_low_vx_dr (~50 Nm^2!)
    for spawn in ("full_fsm", "fast"):
        add("low_vx", [0.0, 0.0, 0.0], spawn, 8.0, 3.2)
        add("low_vx", [0.0, 0.0, 0.0], spawn, 6.0, 1.8, payload_kg=3.0)
        add("low_vx", [0.0, 0.0, 0.0], spawn, 6.0, 1.8, com_y=0.02)
        add("low_vx", [0.0, 0.0, 0.0], spawn, 6.0, 1.8, com_y=-0.02)
        add("low_vx", [0.0, 0.0, 0.0], spawn, 6.0, 1.5, joint_stiction_nm=0.50)

    # 2. Low-speed vx sweep + full DR -> expert_low_vx_dr
    for vx in (-0.18, -0.12, -0.08, -0.05, -0.03, -0.025, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12, 0.18):
        add("low_vx", [vx, 0.0, 0.0], "full_fsm", 6.5, 2.4 if abs(vx) <= 0.06 else 1.4)
        add("low_vx", [vx, 0.0, 0.0], "fast", 6.0, 1.4)
    for dr in (
        {"friction_scale": 0.40}, {"friction_scale": 0.65}, {"friction_scale": 1.40},
        {"joint_stiction_nm": 0.25}, {"joint_stiction_nm": 0.50},
        {"payload_kg": 2.0}, {"payload_kg": 5.0},
        {"com_y": 0.02}, {"com_y": -0.02}, {"com_x": 0.02}, {"com_x": -0.02},
        {"delay": 1}, {"kp_scale": 0.85},
    ):
        add("low_vx", [0.05, 0.0, 0.0], "full_fsm", 6.0, 2.0, **dr)
        add("low_vx", [-0.05, 0.0, 0.0], "full_fsm", 6.0, 1.6, **dr)

    # 3. Low-speed vy+ and vy- sweep + full DR
    for vy in (0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12, 0.16, 0.20):
        add("low_vy_pos", [0.0, vy, 0.0], "full_fsm", 7.0, 3.0 if vy <= 0.06 else 1.6)
        add("low_vy_pos", [0.0, vy, 0.0], "fast", 6.5, 2.0)
        add("low_vy_neg", [0.0, -vy, 0.0], "full_fsm", 7.0, 3.0 if vy <= 0.06 else 1.6)
        add("low_vy_neg", [0.0, -vy, 0.0], "fast", 6.5, 2.0)
    for dr in (
        {"friction_scale": 0.40}, {"friction_scale": 0.65}, {"friction_scale": 1.40},
        {"joint_stiction_nm": 0.25}, {"joint_stiction_nm": 0.50},
        {"payload_kg": 2.0}, {"payload_kg": 3.0}, {"payload_kg": 5.0},
        {"com_y": 0.02}, {"com_y": -0.02}, {"com_x": 0.02}, {"com_x": -0.02},
        {"delay": 1}, {"kp_scale": 0.85},
    ):
        add("low_vy_pos", [0.0, 0.05, 0.0], "full_fsm", 6.5, 2.4, **dr)
        add("low_vy_neg", [0.0, -0.05, 0.0], "full_fsm", 6.5, 2.4, **dr)

    # 4. Low-speed wz± sweep + full DR
    for wz in (-0.25, -0.15, -0.10, -0.08, -0.06, -0.05, -0.04, -0.03, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12, 0.15, 0.25):
        add("low_wz", [0.0, 0.0, wz], "full_fsm", 7.0, 3.0 if abs(wz) <= 0.06 else 1.5)
        add("low_wz", [0.0, 0.0, wz], "fast", 6.5, 2.4 if abs(wz) <= 0.06 else 1.3)
    for dr in (
        {"friction_scale": 0.40}, {"friction_scale": 0.65}, {"friction_scale": 1.40},
        {"joint_stiction_nm": 0.25}, {"joint_stiction_nm": 0.50},
        {"payload_kg": 2.0}, {"payload_kg": 5.0},
        {"com_y": 0.02}, {"com_y": -0.02}, {"com_x": 0.02}, {"com_x": -0.02},
        {"delay": 1}, {"kp_scale": 0.85},
    ):
        add("low_wz", [0.0, 0.0, 0.05], "full_fsm", 6.5, 2.2, **dr)
        add("low_wz", [0.0, 0.0, -0.05], "full_fsm", 6.5, 2.2, **dr)

    # 5. Dynamic joystick transitions, E-STOP, reversals & diagonals
    add("auto_cmd", [1.0, 0.0, 0.0], "full_fsm", 7.0, 2.4, cmd_schedule=[(0.0, [1.0, 0.0, 0.0]), (3.0, [0.0, 0.0, 0.0])])
    add("auto_cmd", [1.0, 0.0, 0.0], "fast", 7.0, 2.4, cmd_schedule=[(0.0, [1.0, 0.0, 0.0]), (3.0, [0.0, 0.0, 0.0])])
    add(
        "auto_cmd", [0.05, 0.0, 0.0], "full_fsm", 11.0, 2.5,
        cmd_schedule=[(0.0, [0.05, 0.0, 0.0]), (3.0, [0.0, 0.05, 0.0]), (6.0, [0.0, 0.0, 0.05]), (9.0, [0.0, 0.0, 0.0])],
    )
    add("auto_cmd", [0.0, 0.05, 0.0], "full_fsm", 8.0, 2.2, cmd_schedule=[(0.0, [0.0, 0.05, 0.0]), (4.0, [0.0, -0.05, 0.0])])
    add("auto_cmd", [0.0, 0.0, 0.05], "full_fsm", 8.0, 2.2, cmd_schedule=[(0.0, [0.0, 0.0, 0.05]), (4.0, [0.0, 0.0, -0.05])])
    add("low_vy_pos", [0.05, 0.05, 0.0], "full_fsm", 7.0, 1.8)
    add("low_vy_neg", [0.05, -0.05, 0.0], "full_fsm", 7.0, 1.8)
    add("low_wz", [0.05, 0.0, 0.05], "full_fsm", 7.0, 1.8)
    add("low_wz", [0.05, 0.0, -0.05], "full_fsm", 7.0, 1.8)

    # 6. Flat cruise (ALL routed to single coherent UnifiedCruiseObs teacher -> ZERO conflict with obstacles!)
    for vx in (-1.2, -0.8, -0.5, -0.30, 0.30, 0.50, 0.80, 1.00, 1.40, 1.80):
        add("thermal_vx", [vx, 0.0, 0.0], "full_fsm", 7.0, 3.0 if vx in (0.50, 1.00) else 1.8)
        add("thermal_vx", [vx, 0.0, 0.0], "fast", 6.5, 1.8)
    for vy in (-0.50, -0.40, -0.30, 0.30, 0.40, 0.50):
        add("thermal_vywz", [0.0, vy, 0.0], "full_fsm", 7.0, 3.2 if abs(vy) == 0.40 else 1.8)
        add("thermal_vywz", [0.0, vy, 0.0], "fast", 6.5, 1.8)
    for wz in (-0.80, -0.50, -0.35, 0.35, 0.50, 0.80):
        add("thermal_vywz", [0.0, 0.0, wz], "full_fsm", 7.0, 2.6 if abs(wz) == 0.50 else 1.6)

    # 7. All Rough Obstacles using EXACT Bounty1 + V2 terrains -> obs_m135 Monster Teacher!
    add("obs_master", [0.60, 0.0, 0.0], "full_fsm", 10.0, 3.6, terrain="boxes_12cm")
    add("obs_master", [1.00, 0.0, 0.0], "fast", 10.0, 2.5, terrain="boxes_12cm")
    add("obs_master", [1.50, 0.0, 0.0], "fast", 10.0, 3.2, terrain="boxes_12cm")
    add("obs_master", [1.80, 0.0, 0.0], "fast", 10.0, 2.6, terrain="boxes_12cm")
    add("obs_master", [0.60, 0.0, 0.0], "full_fsm", 10.0, 3.6, terrain="stairs_08cm")
    add("obs_master", [0.65, 0.0, 0.0], "full_fsm", 10.0, 3.2, terrain="stairs_12cm")
    add("obs_master", [1.50, 0.0, 0.0], "fast", 10.0, 3.8, terrain="stairs_12cm")
    add("obs_master", [0.75, 0.0, 0.0], "full_fsm", 10.0, 2.8, terrain="stairs_16cm")
    add("obs_master", [1.20, 0.0, 0.0], "fast", 10.0, 2.8, terrain="stairs_16cm")
    add("obs_master", [0.65, 0.0, 0.0], "full_fsm", 10.0, 2.6, terrain="slope_15deg")
    add("obs_master", [0.80, 0.0, 0.0], "fast", 10.0, 2.4, terrain="slope_22deg")
    add("obs_master", [0.60, 0.0, 0.0], "full_fsm", 10.0, 2.2, terrain="cobbles")
    add("obs_master", [0.65, 0.0, 0.0], "full_fsm", 15.0, 2.4, terrain="track")
    add("obs_master", [0.80, 0.0, 0.0], "fast", 15.0, 2.2, terrain="track")

    return eps


def run_dagger_consolidation(
    teacher_paths: dict[str, str],
    xml_path: str,
    out_onnx: str,
    rounds: int = 3,
    epochs_per_round: int = 36,
    workers: int = 16,
    device: str = "cuda",
) -> str:
    """Run multi-round closed-loop DAgger into a single native [57->512->256->128->16] ONNX policy."""
    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"\n=== [Stage 2B] {rounds}-Round Multi-Expert DAgger -> Native 785KB MLP (device={dev}) ===")
    t0 = time.time()

    teacher_w = {k: extract_numpy_weights_from_onnx(p) for k, p in teacher_paths.items()}
    snaps = capture_settled_snapshots(xml_path, teacher_w["low_vx"])
    episodes = build_dagger_episodes()

    student = mlp_from_numpy_weights(teacher_w["thermal_vywz"]).to(dev)
    all_X: list[np.ndarray] = []
    all_Y: list[np.ndarray] = []
    all_W: list[np.ndarray] = []

    betas = [1.0, 0.45, 0.15][:rounds]
    lrs = [7e-4, 3.5e-4, 1.8e-4][:rounds]

    for rd in range(rounds):
        tr = time.time()
        beta = betas[rd] if rd < len(betas) else 0.15
        stu_w = None if rd == 0 else extract_numpy_weights_from_mlp(student)
        tasks = [(ep, xml_path, snaps, teacher_w, stu_w, beta) for ep in episodes]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_collect_dagger_episode_worker, tasks))

        rd_x = np.concatenate([r[0] for r in results if len(r[0]) > 0], axis=0)
        rd_y = np.concatenate([r[1] for r in results if len(r[1]) > 0], axis=0)
        rd_w = np.concatenate([r[2] for r in results if len(r[2]) > 0], axis=0)
        all_X.append(rd_x)
        all_Y.append(rd_y)
        all_W.append(rd_w)

        X_np = np.concatenate(all_X, axis=0)
        Y_np = np.concatenate(all_Y, axis=0)
        W_np = np.concatenate(all_W, axis=0)
        print(f"  [DAgger R{rd+1}/{rounds}] beta={beta:.2f}, collected={len(rd_x):,}, total_buffer={len(X_np):,} ({time.time()-tr:.1f}s)")

        X_t = torch.from_numpy(X_np).to(dev)
        Y_t = torch.from_numpy(Y_np).to(dev)
        W_t = torch.from_numpy(W_np).to(dev)
        W_t = W_t / torch.mean(W_t)

        opt = torch.optim.AdamW(student.parameters(), lr=lrs[rd], weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_round, eta_min=lrs[rd] * 0.1)
        bs = 2048
        n = X_t.shape[0]
        last_mse = 0.0
        for _ in range(epochs_per_round):
            perm = torch.randperm(n, device=dev)
            ep_loss = 0.0
            n_b = 0
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                pred = student(X_t[idx])
                diff = pred - Y_t[idx]
                per_s = 0.70 * torch.mean(diff * diff, dim=1) + 0.30 * torch.mean(
                    F.smooth_l1_loss(pred, Y_t[idx], beta=0.05, reduction="none"), dim=1
                )
                loss = torch.mean(per_s * W_t[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
                ep_loss += float(torch.mean(diff * diff).item())
                n_b += 1
            sched.step()
            last_mse = ep_loss / max(n_b, 1)

        rd_path = str(Path(out_onnx).with_name(f"{Path(out_onnx).stem}_r{rd+1}.onnx"))
        Path(rd_path).parent.mkdir(parents=True, exist_ok=True)
        ws.export_actor_mlp_to_onnx(student.cpu(), rd_path)
        student.to(dev)
        print(f"  [DAgger R{rd+1}/{rounds}] weighted_mse={last_mse:.3e}, exported {rd_path} ({time.time()-t0:.1f}s)")

    Path(out_onnx).parent.mkdir(parents=True, exist_ok=True)
    max_err = ws.export_actor_mlp_to_onnx(student.cpu(), out_onnx)
    print(f"  [SAVED] Final DAgger native 785KB ONNX: {out_onnx} (ort_err={max_err:.2e})")
    return out_onnx


def main() -> None:
    ap = argparse.ArgumentParser(description="Train S10 V2.1 closed-loop MuJoCo DR specialists + native 785KB DAgger.")
    ap.add_argument("--thermal-vx-onnx", required=True, help="Ultra-cool flat vx cruise specialist (e.g. stage1_thermal/model_90.onnx)")
    ap.add_argument("--thermal-vywz-onnx", required=True, help="Cool flat vy/wz cruise specialist (e.g. stage1_thermal/model_45.onnx)")
    ap.add_argument("--obstacle-onnx", required=True, help="All-terrain Obstacle Master (e.g. stage1_obstacle/model_135.onnx)")
    ap.add_argument("--stepping-seed-onnx", required=True, help="Working stepping policy for Stage 2A-0 closed-loop base (e.g. v1_policy.onnx)")
    ap.add_argument("--vx-init-onnx", default=None, help="Optional pre-trained low_vx_dr to refine further")
    ap.add_argument("--vyp-init-onnx", default=None, help="Optional pre-trained low_vy_pos_dr to thermal-polish further")
    ap.add_argument("--vyn-init-onnx", default=None, help="Optional pre-trained low_vy_neg_dr to thermal-polish further")
    ap.add_argument("--wz-init-onnx", default=None, help="Optional pre-trained low_wz_dr to thermal-polish further")
    ap.add_argument("--xml", required=True, help="Path to S10.xml")
    ap.add_argument("--out-dir", required=True, help="Output directory for specialists & final policy.onnx")
    ap.add_argument("--es-gens", type=int, default=70)
    ap.add_argument("--es-pop", type=int, default=32)
    ap.add_argument("--dagger-rounds", type=int, default=3)
    ap.add_argument("--dagger-epochs", type=int, default=36)
    ap.add_argument("--polish-gens", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4))))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-es", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    esp_dir = out_dir / "specialists"
    esp_dir.mkdir(parents=True, exist_ok=True)

    vx_onnx = str(esp_dir / "expert_low_vx_dr_v2.onnx")
    vy_pos_onnx = str(esp_dir / "expert_low_vy_pos_dr_v2.onnx")
    vy_neg_onnx = str(esp_dir / "expert_low_vy_neg_dr_v2.onnx")
    wz_onnx = str(esp_dir / "expert_low_wz_dr_v2.onnx")

    if not args.skip_es:
        # 1. Refine low_vx_dr for zero_hold drift < 5mm + 0.50 Nm stiction mastery
        vx_base = args.vx_init_onnx or args.thermal_vywz_onnx
        run_es_specialist(
            "low_vx_dr", vx_base, args.xml, vx_onnx,
            gens=max(35, args.es_gens - 10), pop_size=args.es_pop, sigma=0.006, lr=0.005, workers=args.workers, seed=112,
        )
        # 2. Build rock-solid stepping base only if not resuming from pre-converged vy/wz DR specialists
        if args.vyp_init_onnx and args.vyn_init_onnx and args.wz_init_onnx:
            vyp_base, vyn_base, wz_base = args.vyp_init_onnx, args.vyn_init_onnx, args.wz_init_onnx
            es_sig, es_lr = 0.006, 0.0045
        else:
            stepping_base = str(esp_dir / "base_stepping_785k.onnx")
            build_clean_stepping_base_dagger(
                args.thermal_vywz_onnx, args.stepping_seed_onnx, args.xml, stepping_base,
                workers=args.workers, device=args.device,
            )
            vyp_base = vyn_base = wz_base = stepping_base
            es_sig, es_lr = 0.009, 0.006
        # 3. Thermal-locked DR ES for vy+, vy-, wz±
        run_es_specialist(
            "low_vy_pos_dr", vyp_base, args.xml, vy_pos_onnx,
            gens=args.es_gens, pop_size=args.es_pop, sigma=es_sig, lr=es_lr, workers=args.workers, seed=223,
        )
        run_es_specialist(
            "low_vy_neg_dr", vyn_base, args.xml, vy_neg_onnx,
            gens=args.es_gens, pop_size=args.es_pop, sigma=es_sig, lr=es_lr, workers=args.workers, seed=334,
        )
        run_es_specialist(
            "low_wz_dr", wz_base, args.xml, wz_onnx,
            gens=args.es_gens, pop_size=args.es_pop, sigma=es_sig, lr=es_lr, workers=args.workers, seed=445,
        )

    dagger_onnx = str(out_dir / "policy_v2_dagger.onnx")
    teacher_paths = {
        "thermal_vx": args.thermal_vx_onnx,
        "thermal_vywz": args.thermal_vywz_onnx,
        "obs_master": args.obstacle_onnx,
        "low_vx": vx_onnx,
        "low_vy_pos": vy_pos_onnx,
        "low_vy_neg": vy_neg_onnx,
        "low_wz": wz_onnx,
    }
    run_dagger_consolidation(
        teacher_paths, args.xml, dagger_onnx,
        rounds=args.dagger_rounds, epochs_per_round=args.dagger_epochs,
        workers=args.workers, device=args.device,
    )

    final_onnx = str(out_dir / "policy_v2_final.onnx")
    if args.polish_gens > 0:
        run_es_specialist(
            "head_polish", dagger_onnx, args.xml, final_onnx,
            gens=args.polish_gens, pop_size=max(24, args.es_pop), sigma=0.0020, lr=0.0018,
            workers=args.workers, head_only=True, seed=555,
        )
    else:
        shutil.copy2(dagger_onnx, final_onnx)

    print(f"\n[DONE] V2.1 Final Native 785KB Policy Ready: {final_onnx}")


if __name__ == "__main__":
    main()

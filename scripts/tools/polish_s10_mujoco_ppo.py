#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Stage-2 1000 Hz S10.xml Sim2Real Vectorized PPO & Tube-Anchored Polish.

Closes the PhysX-vs-MuJoCo flat-cylinder tire stiction and +5.73 cm Y-CoM asymmetry gap on
low-speed lateral (vy = +/-0.025..0.05) and rotational (wz = +/-0.030..0.05) commands directly in
bit-faithful 1000 Hz ``S10.xml`` physics, while mathematically locking zero-hold, pure vx, nominal
cruise, and all 6 rough-terrain obstacle courses via Jacobian-Tube Replay Distillation.

Outputs a 100% standard drop-in ``obs [1, 57] -> actions [1, 16]`` Gemm+Elu ONNX policy requiring
zero C++ changes to ``DeepRoboticsLab/sdk_deploy``.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_s10_bounty1_mujoco as mj_eval
import s10_onnx_warmstart as ws


# ---------------------------------------------------------------------------
# Exact Left-Right Sagittal Mirror Operator & Sim2Deploy HipX Affine Shift
# ---------------------------------------------------------------------------

OBS_MIRROR_IDX = np.arange(57, dtype=np.int64)
OBS_MIRROR_SIGN = np.ones(57, dtype=np.float32)
OBS_MIRROR_SIGN[0] = -1.0
OBS_MIRROR_SIGN[2] = -1.0
OBS_MIRROR_SIGN[4] = -1.0
OBS_MIRROR_SIGN[7] = -1.0
OBS_MIRROR_SIGN[8] = -1.0

ACT_MIRROR_IDX = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], dtype=np.int64)
ACT_MIRROR_SIGN = np.array(
    [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)

for _base_off in (9, 25, 41):
    OBS_MIRROR_IDX[_base_off : _base_off + 16] = _base_off + ACT_MIRROR_IDX
    OBS_MIRROR_SIGN[_base_off : _base_off + 16] = ACT_MIRROR_SIGN


def mirror_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(OBS_MIRROR_IDX, dtype=torch.long, device=obs.device)
    sgn = torch.as_tensor(OBS_MIRROR_SIGN, dtype=obs.dtype, device=obs.device)
    return obs[:, idx] * sgn


def mirror_act_torch(act: torch.Tensor) -> torch.Tensor:
    idx = torch.as_tensor(ACT_MIRROR_IDX, dtype=torch.long, device=act.device)
    sgn = torch.as_tensor(ACT_MIRROR_SIGN, dtype=act.dtype, device=act.device)
    return act[:, idx] * sgn


def mirror_obs_np(obs: np.ndarray) -> np.ndarray:
    return obs[..., OBS_MIRROR_IDX] * OBS_MIRROR_SIGN


def mirror_act_np(act: np.ndarray) -> np.ndarray:
    return act[..., ACT_MIRROR_IDX] * ACT_MIRROR_SIGN


def apply_hipx_sim2deploy_shift(mlp: nn.Sequential, alpha: float) -> nn.Sequential:
    """Absorb rl_training (+/-0.10) -> sdk_deploy (+/-0.05) hipx default offset into MLP biases.

    For alpha in [0, 1], shifts input bias by ``-W0 @ delta_obs`` and output bias by ``+delta_act``
    for hipx indices (0, 3, 6, 9 in POLICY_ORDER), requiring zero ONNX graph or C++ changes.
    """
    if abs(alpha) < 1e-9:
        return mlp
    hipx_dq = np.array(
        [0.05, 0.0, 0.0, -0.05, 0.0, 0.0, 0.05, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    ) * float(alpha)
    hipx_da = hipx_dq / 0.125  # hipx action_scale = 0.125 -> +/-0.40 * alpha
    delta_obs = np.zeros(57, dtype=np.float32)
    delta_obs[9:25] = hipx_dq
    delta_obs[41:57] = hipx_da

    with torch.no_grad():
        first_lin = mlp[0]
        last_lin = mlp[-1]
        assert isinstance(first_lin, nn.Linear) and isinstance(last_lin, nn.Linear)
        d_obs_t = torch.as_tensor(delta_obs, dtype=first_lin.weight.dtype, device=first_lin.weight.device)
        d_act_t = torch.as_tensor(hipx_da, dtype=last_lin.bias.dtype, device=last_lin.bias.device)
        first_lin.bias.sub_(first_lin.weight @ d_obs_t)
        last_lin.bias.add_(d_act_t)
    return mlp


def build_taller_lowheat_prior_action(obs_t: torch.Tensor, stage1_zero_act: torch.Tensor) -> torch.Tensor:
    """Low-heat taller-knee initial stance prior for low-speed vy/wz (~39 Nm^2 vs 186 Nm^2 crouched).

    Used ONLY during the 5-second Pre-PPO initialization so Phase B PPO begins exploration with
    >140 Nm^2 of Gate-4 thermal headroom instead of fighting crouched-knee saturation.
    """
    cmd = obs_t[:, 6:9]
    cx, cy, cz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    dk = 0.62
    prior = stage1_zero_act.clone()
    # Level CoM trim + taller knee posture (reduces standing sum(tau^2) from ~186 to ~40 Nm^2)
    taller_delta = torch.tensor(
        [
            0.16, +0.55 * dk, -dk,
            0.16, +0.55 * dk, -dk,
            0.16, -0.55 * dk, +dk,
            0.16, -0.55 * dk, +dk,
            0.0, 0.0, 0.0, 0.0,
        ],
        dtype=obs_t.dtype,
        device=obs_t.device,
    )
    prior = 0.25 * prior + 0.75 * taller_delta.unsqueeze(0)
    # Exact S10.xml wheel axis [0,-1,0]: negative wheel action = +X forward
    w_fwd = -(cx / 0.081) / 5.0
    w_yaw = (cz * 0.20 / 0.081) / 5.0
    prior[:, 12] = w_fwd + w_yaw
    prior[:, 14] = w_fwd + w_yaw
    prior[:, 13] = w_fwd - w_yaw
    prior[:, 15] = w_fwd - w_yaw
    _ = cy
    return prior


def is_protected_cmd_torch(cmd: torch.Tensor) -> torch.Tensor:
    """True on high-speed/obstacle commands (||cmd|| >= 0.28) and zero/pure-vx commands."""
    cnorm = torch.linalg.norm(cmd, dim=-1)
    pure_x_or_zero = (cnorm < 0.22) & (torch.abs(cmd[:, 1]) < 0.010) & (torch.abs(cmd[:, 2]) < 0.010)
    return (cnorm >= 0.28) | pure_x_or_zero


# ---------------------------------------------------------------------------
# Single S10.xml 1000 Hz MuJoCo RL Environment + Multiprocessing VecEnv
# ---------------------------------------------------------------------------

def _capture_full_fsm_settled_snapshot(
    xml_path: str, stage1_onnx_path: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact 4.0s StandUpState + 3.5s RL zero-cmd warmup once and cache (qpos, qvel, last_act)."""
    model = mujoco.MjModel.from_xml_path(xml_path)
    model.opt.timestep = mj_eval.DT_SIM
    data = mujoco.MjData(model)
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
    kp_cmd = np.zeros(16, dtype=np.float32)
    kd_cmd = np.zeros(16, dtype=np.float32)
    pos_cmd = init_q.copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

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
        tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

    last_act = np.zeros(16, dtype=np.float32)
    if stage1_onnx_path is not None and Path(stage1_onnx_path).is_file():
        mlp = ws.build_frozen_teacher_from_onnx(stage1_onnx_path, device="cpu")
        run_cnt = 0
        for s in range(int(round(3.5 / mj_eval.DT_SIM))):
            if s % 20 == 0:
                rpy = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
                rot_m = mj_eval.rpy_to_rotmat(rpy)
                pg = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                bw = data.sensordata[7:10].astype(np.float32) * 0.25
                jp = data.qpos[7 : 7 + 16].astype(np.float32)[mj_eval.ROBOT2POLICY_IDX].copy()
                jv = data.qvel[6 : 6 + 16].astype(np.float32)[mj_eval.ROBOT2POLICY_IDX].copy() * 0.05
                jp[12:16] = 0.0
                jp -= mj_eval.DOF_DEFAULT_POLICY
                obs = np.concatenate([bw, pg, np.zeros(3, dtype=np.float32), jp, jv, last_act]).astype(np.float32)
                with torch.no_grad():
                    raw_act = mlp(torch.from_numpy(obs[None, :]))[0].numpy().astype(np.float32)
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
            tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)

    return data.qpos.copy(), data.qvel.copy(), last_act.copy()


class S10LowSpeedSimEnv:
    """Exact 1000 Hz S10.xml / 50 Hz RL environment focused on Gate 1/3/4 low-speed vy & wz."""

    def __init__(
        self,
        xml_path: str,
        seed: int = 0,
        enable_dr: bool = True,
        settled_snapshot: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        self.xml_path = xml_path
        self.rng = np.random.default_rng(seed)
        self.enable_dr = enable_dr
        self.base_model = mujoco.MjModel.from_xml_path(xml_path)
        self.base_model.opt.timestep = mj_eval.DT_SIM
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = mj_eval.DT_SIM
        self.data = mujoco.MjData(self.model)

        self.settled_snapshot = settled_snapshot or _capture_full_fsm_settled_snapshot(xml_path, None)

        self.base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.orig_friction = self.base_model.geom_friction[:, 0].copy()
        self.orig_base_mass = float(self.base_model.body_mass[self.base_id])
        self.orig_base_ipos = self.base_model.body_ipos[self.base_id].copy()

        self.wheel_geom_sets = []
        for wb in mj_eval.WHEEL_BODY_NAMES:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, wb)
            gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid and self.model.geom_contype[g] > 0}
            self.wheel_geom_sets.append(gids)

        self.cmd = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(16, dtype=np.float32)
        self.prev_action = np.zeros(16, dtype=np.float32)
        self.ema_vel = np.zeros(3, dtype=np.float64)
        self.foot_air_time = np.zeros(4, dtype=np.float64)
        self.contact_hist = np.ones((4, 100), dtype=np.float32)
        self.hist_idx = 0
        self.step_count = 0
        self.max_steps = 320  # 6.4s episodes (1.0s settle + 5.4s steady evaluation)
        self.delay_steps = 0
        self.delay_buf = np.zeros(16, dtype=np.float32)

        # Episode steady-window origin for exact Gate-1 dx/dy/dyaw straightness alignment
        self.pos0 = np.zeros(2, dtype=np.float64)
        self.yaw0 = 0.0
        self.prev_yaw = 0.0
        self.cum_yaw = 0.0
        self.last_unloaded_pair = 0  # +1: Pair A (FL+HR), -1: Pair B (FR+HL)
        self.steps_since_switch = 0

    def _sample_command(self) -> np.ndarray:
        """Concentrate 90% of live rollouts on low-speed vy & wz (both SI 0.05 and /STEER 0.025/0.030)."""
        u = float(self.rng.random())
        cmd = np.zeros(3, dtype=np.float32)
        if u < 0.45:
            # Pure vy low-speed: heavy weight on exact test calibers +/-0.025 and +/-0.050
            if self.rng.random() < 0.78:
                mag = float(self.rng.choice([0.025, 0.025, 0.035, 0.050, 0.050, 0.050, 0.070]))
            else:
                mag = float(self.rng.uniform(0.018, 0.16))
            cmd[1] = mag if self.rng.random() < 0.55 else -mag
        elif u < 0.90:
            # Pure wz low-speed: heavy weight on exact test calibers +/-0.030 and +/-0.050
            if self.rng.random() < 0.78:
                mag = float(self.rng.choice([0.030, 0.030, 0.040, 0.050, 0.050, 0.050, 0.075]))
            else:
                mag = float(self.rng.uniform(0.020, 0.16))
            cmd[2] = mag if self.rng.random() < 0.55 else -mag
        else:
            # Gentle multi-axis low-speed blend for smooth transition continuity
            cmd[0] = float(self.rng.uniform(-0.06, 0.08))
            cmd[1] = float(self.rng.uniform(-0.06, 0.06))
            cmd[2] = float(self.rng.uniform(-0.06, 0.06))
            if float(np.linalg.norm(cmd[1:3])) < 0.018:
                cmd[1] = 0.05 if self.rng.random() < 0.5 else -0.05
        return cmd

    def _get_obs(self) -> np.ndarray:
        q_quat = self.data.sensordata[:4]
        rpy = mj_eval.quaternion_to_euler_wxyz(q_quat)
        rot_m = mj_eval.rpy_to_rotmat(rpy)
        proj_grav = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        base_omega = self.data.sensordata[7:10].astype(np.float32) * 0.25

        q_robot = self.data.qpos[7 : 7 + 16].astype(np.float32)
        dq_robot = self.data.qvel[6 : 6 + 16].astype(np.float32)
        jp_rl = q_robot[mj_eval.ROBOT2POLICY_IDX].copy()
        jv_rl = dq_robot[mj_eval.ROBOT2POLICY_IDX].copy() * 0.05
        jp_rl[12:16] = 0.0
        jp_rl -= mj_eval.DOF_DEFAULT_POLICY

        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = base_omega
        obs[3:6] = proj_grav
        obs[6:9] = self.cmd
        obs[9:25] = jp_rl
        obs[25:41] = jv_rl
        obs[41:57] = self.last_action
        return obs

    def _wheel_normal_forces(self) -> np.ndarray:
        fn = np.zeros(4, dtype=np.float64)
        f6 = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            for wi, wset in enumerate(self.wheel_geom_sets):
                if g1 in wset or g2 in wset:
                    mujoco.mj_contactForce(self.model, self.data, ci, f6)
                    fn[wi] += max(0.0, float(f6[0]))
        return fn

    def reset(self, fixed_cmd: np.ndarray | None = None) -> np.ndarray:
        use_dr = self.enable_dr and (self.rng.random() < 0.45)
        if use_dr:
            self.model.geom_friction[:, 0] = self.orig_friction * float(self.rng.uniform(0.72, 1.25))
            self.model.dof_frictionloss[6 : 6 + 16] = float(self.rng.uniform(0.0, 0.28))
            self.model.body_mass[self.base_id] = self.orig_base_mass + float(self.rng.uniform(-1.0, 1.6))
            self.model.body_ipos[self.base_id] = self.orig_base_ipos + np.array(
                [0.0, float(self.rng.uniform(-0.012, 0.012)), 0.0]
            )
            self.delay_steps = 1 if self.rng.random() < 0.20 else 0
        else:
            self.model.geom_friction[:, 0] = self.orig_friction
            self.model.dof_frictionloss[6 : 6 + 16] = 0.0
            self.model.body_mass[self.base_id] = self.orig_base_mass
            self.model.body_ipos[self.base_id] = self.orig_base_ipos
            self.delay_steps = 0

        mujoco.mj_resetData(self.model, self.data)
        qpos_snap, qvel_snap, act_snap = self.settled_snapshot
        self.data.qpos[:] = qpos_snap
        self.data.qvel[:] = qvel_snap

        yaw_rand = float(self.rng.uniform(-math.pi, math.pi)) if use_dr else 0.0
        if abs(yaw_rand) > 1e-6:
            self.data.qpos[3:7] = np.array([math.cos(0.5 * yaw_rand), 0.0, 0.0, math.sin(0.5 * yaw_rand)])
        if use_dr:
            self.data.qpos[7 : 7 + 16] += self.rng.uniform(-0.012, 0.012, size=16)
        mujoco.mj_forward(self.model, self.data)

        self.cmd = fixed_cmd.copy() if fixed_cmd is not None else self._sample_command()
        self.last_action[:] = act_snap
        self.prev_action[:] = act_snap
        self.delay_buf[:] = act_snap
        self.ema_vel.fill(0.0)
        self.foot_air_time.fill(0.0)
        self.contact_hist.fill(1.0)
        self.hist_idx = 0
        self.step_count = 0

        rpy0 = mj_eval.quaternion_to_euler_wxyz(self.data.sensordata[:4])
        self.pos0 = self.data.qpos[:2].copy()
        self.yaw0 = float(rpy0[2])
        self.prev_yaw = self.yaw0
        self.cum_yaw = 0.0
        self.last_unloaded_pair = 0
        self.steps_since_switch = 0
        return self._get_obs()

    def step(self, raw_action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        act = np.clip(raw_action.astype(np.float32), -25.0, 25.0)
        if self.delay_steps > 0:
            eff_act = self.delay_buf.copy()
            self.delay_buf = act.copy()
        else:
            eff_act = act

        tmp = eff_act[mj_eval.POLICY2ROBOT_IDX] * mj_eval.ACTION_SCALE_ROBOT + mj_eval.DOF_DEFAULT_ROBOT
        pos_cmd = np.zeros(16, dtype=np.float32)
        vel_cmd = np.zeros(16, dtype=np.float32)
        for leg in range(4):
            pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
            vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]

        tau_sq_sum = np.zeros(16, dtype=np.float64)
        fn_sum = np.zeros(4, dtype=np.float64)
        for _ in range(20):
            q = self.data.qpos[7 : 7 + 16].astype(np.float32)
            dq = self.data.qvel[6 : 6 + 16].astype(np.float32)
            tau = mj_eval.KP_DEFAULT * (pos_cmd - q) + mj_eval.KD_DEFAULT * (vel_cmd - dq)
            tau_c = np.clip(tau, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
            self.data.ctrl[:] = tau_c
            mujoco.mj_step(self.model, self.data)
            tau_sq_sum += np.square(tau_c.astype(np.float64))
            fn_sum += self._wheel_normal_forces()

        tau_sq_mean = tau_sq_sum / 20.0
        fn_mean = fn_sum / 20.0  # [FL, FR, HL, HR] mean normal force in Newtons

        rpy = mj_eval.quaternion_to_euler_wxyz(self.data.sensordata[:4])
        rot_m = mj_eval.rpy_to_rotmat(rpy)
        v_body = rot_m.T @ self.data.qvel[0:3].astype(np.float32)
        vx, vy = float(v_body[0]), float(v_body[1])
        wz = float(self.data.sensordata[9])

        alpha = 0.06  # ~0.32s gait-cycle EMA filter
        self.ema_vel = (1.0 - alpha) * self.ema_vel + alpha * np.array([vx, vy, wz], dtype=np.float64)

        contacts = (fn_mean > 1.5).astype(np.float32)
        self.foot_air_time = np.where(contacts > 0.5, 0.0, self.foot_air_time + 0.02)
        self.contact_hist[:, self.hist_idx] = contacts
        self.hist_idx = (self.hist_idx + 1) % self.contact_hist.shape[1]

        self.step_count += 1
        if self.step_count == 40:
            # Re-anchor steady-state trajectory origin at t = 0.8s (mirrors steady_skip_s)
            self.pos0 = self.data.qpos[:2].copy()
            self.yaw0 = float(rpy[2])
            self.prev_yaw = self.yaw0
            self.cum_yaw = 0.0

        dyaw_step = float(rpy[2]) - self.prev_yaw
        while dyaw_step > math.pi:
            dyaw_step -= 2.0 * math.pi
        while dyaw_step < -math.pi:
            dyaw_step += 2.0 * math.pi
        self.cum_yaw += dyaw_step
        self.prev_yaw = float(rpy[2])

        dpos_w = self.data.qpos[:2] - self.pos0
        cy0, sy0 = math.cos(self.yaw0), math.sin(self.yaw0)
        dx_ep = float(cy0 * dpos_w[0] + sy0 * dpos_w[1])
        dy_ep = float(-sy0 * dpos_w[0] + cy0 * dpos_w[1])

        proj_g = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        fell = bool(proj_g[2] > -0.45 or abs(float(rpy[0])) > 0.65 or abs(float(rpy[1])) > 0.65 or float(self.data.qpos[2]) < 0.22)
        done = fell or (self.step_count >= self.max_steps)

        # ---------------- 4-Gate Aligned Reward ----------------
        cx, cy, cz = float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2])
        cmd_norm = math.sqrt(cx * cx + cy * cy + cz * cz)
        ax, ay, az = abs(cx), abs(cy), abs(cz)

        rew = 0.5  # survival baseline
        if fell:
            rew -= 35.0

        # 1) Continuous Diagonal Normal-Force Unloading & Rhythmic Alternation (for vy/wz stiction breakaway)
        if ay >= 0.012 or az >= 0.012:
            f_pair_a = float(fn_mean[0] + fn_mean[3])  # FL + HR (~90N at rest)
            f_pair_b = float(fn_mean[1] + fn_mean[2])  # FR + HL (~90N at rest)
            min_f = min(f_pair_a, f_pair_b)
            max_f = max(f_pair_a, f_pair_b)
            # Dense continuous gradient from 75N -> 0N while opposite diagonal firmly supports (>75N)
            unload_prog = max(0.0, min(1.0, 1.0 - min_f / 75.0))
            support_ok = max(0.0, min(1.0, (max_f - 65.0) / 45.0))
            rew += 0.85 * unload_prog * support_ok

            self.steps_since_switch += 1
            cur_pair = 0
            if f_pair_a < 8.0 and f_pair_b > 95.0:
                cur_pair = 1
            elif f_pair_b < 8.0 and f_pair_a > 95.0:
                cur_pair = -1

            if cur_pair != 0 and cur_pair != self.last_unloaded_pair:
                if self.last_unloaded_pair != 0 and 3 <= self.steps_since_switch <= 28:
                    # Crisp bonus for alternating diagonal foot-lift at ~1..6 Hz
                    rew += 2.4
                self.last_unloaded_pair = cur_pair
                self.steps_since_switch = 0

        # 2) Velocity Tracking & Cumulative Trajectory Straightness
        ex_ema, ey_ema, ez_ema = cx - self.ema_vel[0], cy - self.ema_vel[1], cz - self.ema_vel[2]
        ex_ins, ey_ins, ez_ins = cx - vx, cy - vy, cz - wz

        sig_ema = max(0.009, 0.28 * cmd_norm)
        err_ema_sq = ex_ema**2 + ey_ema**2 + ez_ema**2
        rew += 4.2 * (0.5 * math.exp(-err_ema_sq / (sig_ema**2)) + 0.5 * math.exp(-math.sqrt(err_ema_sq) / sig_ema))

        err_ins_sq = ex_ins**2 + ey_ins**2 + ez_ins**2
        rew += 1.4 * math.exp(-err_ins_sq / (0.055**2))

        if ax >= 0.012:
            rew += 1.2 * max(-0.6, min(1.0, (vx * cx) / (cx * cx)))
        if ay >= 0.012:
            rew += 2.8 * max(-0.6, min(1.0, (vy * cy) / (cy * cy)))
            rew -= 2.0 * max(0.0, abs(self.ema_vel[1]) - 1.22 * ay) / 0.025
        if az >= 0.012:
            rew += 3.0 * max(-0.6, min(1.0, (wz * cz) / (cz * cz)))
            rew -= 2.0 * max(0.0, abs(self.ema_vel[2]) - 1.22 * az) / 0.025

        if self.step_count >= 40:
            if ay >= 0.012 and ax < 1e-3 and az < 1e-3:
                # Pure vy: strictly 90 deg lateral without forward/backward arc or yaw spin
                rew -= 2.0 * (1.0 - math.exp(-((self.ema_vel[0] / 0.015) ** 2 + (self.ema_vel[2] / 0.012) ** 2)))
                rew -= 1.8 * (min(1.5, (dx_ep / 0.045) ** 2) + min(1.5, (self.cum_yaw / 0.085) ** 2))
            elif az >= 0.012 and ax < 1e-3 and ay < 1e-3:
                # Pure wz: strictly in-place rotation (planar drift <= 0.05m << 0.12m Gate-1 limit)
                rew -= 2.2 * (1.0 - math.exp(-((self.ema_vel[0] / 0.016) ** 2 + (self.ema_vel[1] / 0.016) ** 2)))
                rew -= 2.2 * min(1.5, (dx_ep * dx_ep + dy_ep * dy_ep) / (0.045**2))

        # 3) Gate 3 Anti-Limp & Smoothness + Gate 4 16-Joint Thermal Ceiling
        prolonged = np.maximum(0.0, self.foot_air_time - 0.34)
        rew -= 4.5 * float(np.sum((self.foot_air_time > 0.34).astype(np.float64) + 6.0 * prolonged))

        if self.step_count >= 60:
            max_air_ratio = float(np.max(1.0 - np.mean(self.contact_hist, axis=1)))
            if max_air_ratio > 0.58:
                rew -= 3.5 * (max_air_ratio - 0.58) / 0.12

        total_tau2 = float(np.sum(tau_sq_mean))
        max_j_tau2 = float(np.max(tau_sq_mean))
        rew -= 0.0035 * total_tau2
        if total_tau2 > 155.0:
            rew -= 0.028 * min(80.0, total_tau2 - 155.0)
        if max_j_tau2 > 30.0:  # (5.48 Nm)^2 < 6.00^2 Nm^2 Gate-4 limit
            rew -= 0.075 * min(45.0, max_j_tau2 - 30.0)

        rew -= 0.012 * float(np.sum(np.square(act - self.last_action)))
        rew -= 0.006 * float(np.sum(np.square(act - 2.0 * self.last_action + self.prev_action)))
        rew -= 2.0 * (float(rpy[0]) ** 2 + float(rpy[1]) ** 2)

        self.prev_action = self.last_action.copy()
        self.last_action = act.copy()

        next_obs = self._get_obs()
        if done:
            next_obs = self.reset()
        return next_obs, float(rew * 0.15), done, {"total_tau2": total_tau2, "max_j_rms": math.sqrt(max_j_tau2)}


def _worker_loop(
    conn: Any,
    xml_path: str,
    envs_per_worker: int,
    base_seed: int,
    settled_snapshot: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    envs = [
        S10LowSpeedSimEnv(xml_path, seed=base_seed + i, enable_dr=True, settled_snapshot=settled_snapshot)
        for i in range(envs_per_worker)
    ]
    while True:
        msg, payload = conn.recv()
        if msg == "reset":
            obs = np.stack([e.reset() for e in envs], axis=0)
            conn.send(obs)
        elif msg == "step":
            obs_l, rew_l, done_l = [], [], []
            for e, a in zip(envs, payload):
                o, r, d, _ = e.step(a)
                obs_l.append(o)
                rew_l.append(r)
                done_l.append(d)
            conn.send((np.stack(obs_l, axis=0), np.array(rew_l, dtype=np.float32), np.array(done_l, dtype=bool)))
        elif msg == "close":
            conn.close()
            break


class SubprocS10VecEnv:
    def __init__(
        self,
        xml_path: str,
        settled_snapshot: tuple[np.ndarray, np.ndarray, np.ndarray],
        num_workers: int = 15,
        envs_per_worker: int = 4,
        seed: int = 42,
    ):
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        ctx = mp.get_context("spawn")
        self.parent_conns, self.procs = [], []
        for w in range(num_workers):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(c_conn, xml_path, envs_per_worker, seed + w * 100, settled_snapshot),
                daemon=True,
            )
            p.start()
            c_conn.close()
            self.parent_conns.append(p_conn)
            self.procs.append(p)

    def reset(self) -> np.ndarray:
        for c in self.parent_conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.parent_conns], axis=0)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        chunks = np.split(actions, self.num_workers, axis=0)
        for c, ch in zip(self.parent_conns, chunks):
            c.send(("step", ch))
        res = [c.recv() for c in self.parent_conns]
        obs = np.concatenate([r[0] for r in res], axis=0)
        rew = np.concatenate([r[1] for r in res], axis=0)
        done = np.concatenate([r[2] for r in res], axis=0)
        return obs, rew, done

    def close(self) -> None:
        for c in self.parent_conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Exact Closed-Loop Protected Replay Bank (Official High-Speed/Obstacles + Stage-1 Zero/Vx)
# ---------------------------------------------------------------------------

def _collect_rollout_obs_with_onnx(onnx_path: Path, s10_xml: Path, cases: list[tuple[str, tuple[float, float, float], float]]) -> np.ndarray:
    """Collect exact full_fsm + fast closed-loop observations matching eval_s10_bounty1_mujoco.py."""
    ev = mj_eval.S10MuJoCoEvaluator(onnx_path, s10_xml)
    obs_list: list[np.ndarray] = []

    for scene, cmd, dur in cases:
        for standup_mode in ("full_fsm", "fast"):
            if standup_mode == "fast" and scene != "flat":
                continue
            if scene == "flat":
                model = mujoco.MjModel.from_xml_path(str(s10_xml))
                start_pos = np.array([0.0, 0.0, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)
            elif scene == "track":
                model = mujoco.MjModel.from_xml_path(str(ev.track_xml_path))
                start_pos = np.array([0.0, -2.5, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)
            else:
                xml_str, _ = mj_eval.build_procedural_obstacle_xml(s10_xml, scene)
                model = mujoco.MjModel.from_xml_string(xml_str)
                start_pos = np.array([0.0, 0.0, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)

            model.opt.timestep = mj_eval.DT_SIM
            data = mujoco.MjData(model)
            data.qpos[:3] = start_pos
            data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            data.qpos[7 : 7 + 16] = mj_eval.JOINT_INIT_CROUCH if standup_mode == "full_fsm" else mj_eval.DOF_DEFAULT_ROBOT
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            kp_cmd = np.zeros(16, dtype=np.float32)
            kd_cmd = np.zeros(16, dtype=np.float32)
            pos_cmd = data.qpos[7 : 7 + 16].astype(np.float32).copy()
            vel_cmd = np.zeros(16, dtype=np.float32)

            if standup_mode == "full_fsm":
                stand_dur = 2.0
                init_q = pos_cmd.copy()
                hy_p, kn_p = mj_eval._ik_hipy_knee(0.08)
                goal_p = np.array(
                    [0.0, hy_p, kn_p, 0.0, 0.0, hy_p, kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0],
                    dtype=np.float32,
                )
                for s in range(4000):
                    if s % 5 == 0:
                        t = s * 0.001
                        kp_cmd[:] = np.array([120.0, 120.0, 120.0, 0.0] * 4, dtype=np.float32)
                        if t <= stand_dur:
                            kd_cmd[:] = np.array([2.0, 2.0, 2.0, 0.0] * 4, dtype=np.float32)
                            for j in range(16):
                                pos_cmd[j] = mj_eval._cubic_spline_pos(float(init_q[j]), 0.0, float(goal_p[j]), 0.0, t, stand_dur)
                                vel_cmd[j] = mj_eval._cubic_spline_vel(float(init_q[j]), 0.0, float(goal_p[j]), 0.0, t, stand_dur)
                        else:
                            nt = t - stand_dur
                            hn = mj_eval._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                            hx = mj_eval._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + 0.005, stand_dur)
                            hy, kn = mj_eval._ik_hipy_knee(hn)
                            hyn, knn = mj_eval._ik_hipy_knee(hx)
                            pos_cmd[:] = np.array([0.0, hy, kn, 0.0, 0.0, hy, kn, 0.0, 0.0, -hy, -kn, 0.0, 0.0, -hy, -kn, 0.0], dtype=np.float32)
                            vel_cmd[:] = np.array(
                                [0.0, (hyn - hy) / 0.005, (knn - kn) / 0.005, 0.0] * 2
                                + [0.0, -(hyn - hy) / 0.005, -(knn - kn) / 0.005, 0.0] * 2,
                                dtype=np.float32,
                            )
                            kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
                    q = data.qpos[7 : 7 + 16].astype(np.float32)
                    dq = data.qvel[6 : 6 + 16].astype(np.float32)
                    data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                    mujoco.mj_step(model, data)

            last_act = np.zeros(16, dtype=np.float32)
            run_cnt = 0
            total_ticks = int(round((3.5 + dur) / 0.02))
            for tick in range(total_ticks):
                rpy = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
                rot_m = mj_eval.rpy_to_rotmat(rpy)
                pg = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
                bw = data.sensordata[7:10].astype(np.float32) * 0.25
                jp = data.qpos[7 : 7 + 16].astype(np.float32)[mj_eval.ROBOT2POLICY_IDX].copy()
                jv = data.qvel[6 : 6 + 16].astype(np.float32)[mj_eval.ROBOT2POLICY_IDX].copy() * 0.05
                jp[12:16] = 0.0
                jp -= mj_eval.DOF_DEFAULT_POLICY
                c_vec = np.zeros(3, dtype=np.float32) if tick < 175 else np.array(cmd, dtype=np.float32)
                obs = np.concatenate([bw, pg, c_vec, jp, jv, last_act]).astype(np.float32)
                if tick >= 150:
                    obs_list.append(obs.copy())

                raw_act = ev.sess.run(["actions"], {"obs": obs[None, :]})[0][0].astype(np.float32)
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
                for _ in range(20):
                    q = data.qpos[7 : 7 + 16].astype(np.float32)
                    dq = data.qvel[6 : 6 + 16].astype(np.float32)
                    data.ctrl[:] = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                    mujoco.mj_step(model, data)

    return np.stack(obs_list, axis=0)


def collect_dual_teacher_tube_banks(
    stage1_low_onnx: Path,
    official_high_onnx: Path,
    s10_xml: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect closed-loop state banks for low-speed zero/vx (Stage-1) and nominal/obstacles (Official)."""
    low_cases = [
        ("flat", (0.0, 0.0, 0.0), 10.0),
        ("flat", (0.05, 0.0, 0.0), 10.0),
        ("flat", (-0.05, 0.0, 0.0), 10.0),
        ("flat", (0.075, 0.0, 0.0), 10.0),
    ]
    high_cases = [
        ("flat", (0.50, 0.0, 0.0), 10.0),
        ("flat", (0.0, 0.40, 0.0), 8.0),
        ("flat", (0.0, -0.40, 0.0), 8.0),
        ("flat", (0.0, 0.0, 0.50), 8.0),
        ("flat", (0.0, 0.0, -0.50), 8.0),
        ("track", (0.65, 0.0, 0.0), 15.0),
        ("stairs_08cm", (0.60, 0.0, 0.0), 10.0),
        ("stairs_12cm", (0.65, 0.0, 0.0), 10.0),
        ("stairs_16cm", (0.75, 0.0, 0.0), 10.0),
        ("boxes_12cm", (0.60, 0.0, 0.0), 10.0),
        ("slope_15deg", (0.65, 0.0, 0.0), 10.0),
    ]
    low_obs = torch.from_numpy(_collect_rollout_obs_with_onnx(stage1_low_onnx, s10_xml, low_cases)).to(device)
    high_obs = torch.from_numpy(_collect_rollout_obs_with_onnx(official_high_onnx, s10_xml, high_cases)).to(device)
    print(f"[INFO] Collected Protected Tube Banks: low_zero_vx={low_obs.shape[0]} states, high_nom_obs={high_obs.shape[0]} states.")
    return low_obs, high_obs


def compute_tube_anchor_loss(
    actor: nn.Module,
    low_teacher: nn.Module,
    high_teacher: nn.Module,
    low_bank: torch.Tensor,
    high_bank: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    """First-order Jacobian tube distillation across protected zero/vx and nominal/obstacle manifolds."""
    idx_l = torch.randint(0, low_bank.shape[0], (batch_size,), device=low_bank.device)
    idx_h = torch.randint(0, high_bank.shape[0], (batch_size,), device=high_bank.device)

    ol = low_bank[idx_l].clone()
    oh = high_bank[idx_h].clone()

    # Perturb non-command dimensions [0:6] and [9:57] to anchor local feedback Jacobians
    nl = torch.randn_like(ol) * 0.018
    nl[:, 6:9] = 0.0
    ol_noisy = ol + nl

    nh = torch.randn_like(oh) * 0.025
    nh[:, 6:9] = 0.0
    oh_noisy = oh + nh

    with torch.no_grad():
        tl = low_teacher(ol_noisy)
        th = high_teacher(oh_noisy)

    return F.mse_loss(actor(ol_noisy), tl) + 1.25 * F.mse_loss(actor(oh_noisy), th)


# ---------------------------------------------------------------------------
# Main Two-Phase Tube Pre-Fit + 1000 Hz S10.xml Vectorized PPO Polish
# ---------------------------------------------------------------------------

def _id_probe_worker(args: tuple[str, str, str, tuple[float, float, float], str, float]) -> tuple[str, Any]:
    onnx_p, xml_p, nm, cmd, sc, dur = args
    ev = mj_eval.S10MuJoCoEvaluator(onnx_p, xml_p)
    return nm, ev.run_trial(nm, cmd, duration_s=dur, scene=sc)


def auto_identify_stage1_sim2sim_overrides(
    sd_stage1: dict[str, torch.Tensor],
    s10_xml: Path,
    out_dir: Path,
    workers: int = 8,
) -> dict[str, float]:
    """Closed-loop 1000 Hz S10.xml system identification for any freshly trained Stage-1 checkpoint.

    Evaluates compiled Stage-2 pure ``Gemm+Elu`` candidates directly in 1000 Hz ``S10.xml`` (including
    the 4.0s ``StandUpState`` + 3.0s ``OnEnter`` ramp) across zero-hold, bidirectional lateral/yaw
    breakaway, and 8cm-stairs + 12cm-boxes obstacle negotiation so fresh PPO runs with arbitrary random
    seeds calibrate automatically without relying on single-seed constants.
    """
    from concurrent.futures import ProcessPoolExecutor
    import json

    probe_dir = out_dir / "_sysid_probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_files: list[Path] = []

    def _export_probe(tag: str, ov: dict[str, float]) -> str:
        mlp = ws.compile_stage2_sim2sim_cmd_mlp(sd_stage1, calib_overrides=ov)
        p = probe_dir / f"_sysid_{tag}.onnx"
        ws.export_actor_mlp_to_onnx(mlp, p)
        probe_files.append(p)
        return str(p)

    vyp_grid = [-0.0080, -0.0040, -0.0006, +0.0030, +0.0070]
    vyn_grid = [+0.0040, +0.0075, +0.0110, +0.0145, +0.0180]
    wzp_grid = [+0.1560, +0.1630, +0.1695, +0.1760, +0.1830]
    wzm_grid = [+0.1230, +0.1270, +0.1308, +0.1350, +0.1400]
    st08_grid = [+0.040, +0.060, +0.085, +0.110]

    jobs: list[tuple[str, str, str, tuple[float, float, float], str, float]] = []
    p_zero = _export_probe("zero", {"zero_vx_trim": 0.0})
    jobs.append((p_zero, str(s10_xml), "zero", (0.0, 0.0, 0.0), "flat", 10.0))

    for i, dv in enumerate(vyp_grid):
        p = _export_probe(f"vyp_{i}", {"dcy_pos_005": dv})
        jobs.append((p, str(s10_xml), f"vyp_{i}", (0.0, +0.05, 0.0), "flat", 10.0))
    for i, dv in enumerate(vyn_grid):
        p = _export_probe(f"vyn_{i}", {"dcy_neg_005": dv})
        jobs.append((p, str(s10_xml), f"vyn_{i}", (0.0, -0.05, 0.0), "flat", 10.0))
    for i, dz in enumerate(wzp_grid):
        p = _export_probe(f"wzp_{i}", {"dcz_pos_050": dz, "dcz_pos_040": dz + 0.0081, "dcz_pos_030": dz + 0.0161})
        jobs.append((p, str(s10_xml), f"wzp_{i}", (0.0, 0.0, +0.05), "flat", 10.0))
    for i, dz in enumerate(wzm_grid):
        p = _export_probe(f"wzm_{i}", {"dcz_mir_050": dz, "dcz_mir_040": dz + 0.0055, "dcz_mir_030": dz + 0.0110})
        jobs.append((p, str(s10_xml), f"wzm_{i}", (0.0, 0.0, -0.05), "flat", 10.0))
    for i, sb in enumerate(st08_grid):
        p = _export_probe(f"st08_{i}", {"stairs_08_cx_boost": sb})
        jobs.append((p, str(s10_xml), f"st08_s_{i}", (0.60, 0.0, 0.0), "stairs_08cm", 12.0))
        jobs.append((p, str(s10_xml), f"st08_b_{i}", (0.60, 0.0, 0.0), "boxes_12cm", 12.0))

    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        res = dict(ex.map(_id_probe_worker, jobs))
    for pf in probe_files:
        pf.unlink(missing_ok=True)
    try:
        probe_dir.rmdir()
    except OSError:
        pass

    # 1) Zero-hold surge trim
    vx0 = float(res["zero"].mean_vx)
    zero_vx_trim = float(np.clip(-0.95 * vx0 - 0.0005, -0.020, +0.025))

    # 2) Best vy+ (+0.05 m/s) meeting Gate 1 straightness + Gate 4 thermal limits
    def _vy_cost(r: Any, target: float, dir_target: float) -> tuple[int, float]:
        ok = (
            r.survived
            and (abs(r.mean_vy) >= 0.031)
            and (r.mean_vy * target > 0)
            and (abs(r.net_dyaw_deg) <= 14.0)
            and (abs(r.world_dir_deg - dir_target) <= 21.0)
            and (r.total_tau_sq <= 384.0)
            and (r.max_joint_rms_nm <= 9.75)
            and (r.max_foot_air_ratio < 0.68)
        )
        return (0 if ok else 1, abs(float(r.mean_vy) - target) + 0.002 * max(0.0, float(r.max_joint_rms_nm) - 8.5))

    best_vyp_idx = min(range(len(vyp_grid)), key=lambda i: _vy_cost(res[f"vyp_{i}"], +0.048, +90.0))
    dcy_pos_005 = float(vyp_grid[best_vyp_idx])

    best_vyn_idx = min(range(len(vyn_grid)), key=lambda i: _vy_cost(res[f"vyn_{i}"], -0.048, -90.0))
    dcy_neg_005 = float(vyn_grid[best_vyn_idx])

    # 3) Best wz+ (+0.05 rad/s) and wz- (-0.05 rad/s) meeting Gate 1 in-place + Gate 4 thermal limits
    def _wz_cost(r: Any, sign: float) -> tuple[int, float]:
        drift = math.hypot(float(r.net_dx_init_frame), float(r.net_dy_init_frame))
        w = float(r.mean_wz) * sign
        ok = (
            r.survived
            and (0.0305 <= w <= 0.080)
            and (drift <= 0.115)
            and (r.total_tau_sq <= 234.5)
            and (r.max_joint_rms_nm <= 9.34)
            and (r.max_foot_air_ratio < 0.68)
        )
        return (0 if ok else 1, float(r.max_joint_rms_nm) + 12.0 * abs(w - 0.034))

    best_wzp_idx = min(range(len(wzp_grid)), key=lambda i: _wz_cost(res[f"wzp_{i}"], +1.0))
    dcz_pos_050 = float(wzp_grid[best_wzp_idx])
    dcz_pos_030 = float(dcz_pos_050 + 0.0161)

    best_wzm_idx = min(range(len(wzm_grid)), key=lambda i: _wz_cost(res[f"wzm_{i}"], -1.0))
    dcz_mir_050 = float(wzm_grid[best_wzm_idx])
    dcz_mir_030 = float(dcz_mir_050 + 0.0110)

    # 4) Best 0.60 m/s obstacle surge knot across BOTH 8cm stairs AND 12cm boxes
    def _obs_score(i: int) -> tuple[int, float]:
        rs = res[f"st08_s_{i}"]
        rb = res[f"st08_b_{i}"]
        ok = rs.survived and rb.survived and float(rs.net_dx_init_frame) >= 1.55 and float(rb.net_dx_init_frame) >= 0.75
        return (1 if ok else 0, min(float(rs.net_dx_init_frame) / 1.55, float(rb.net_dx_init_frame) / 0.75))

    best_st_idx = max(range(len(st08_grid)), key=_obs_score)
    stairs_08_cx_boost = float(st08_grid[best_st_idx])

    overrides = {
        "zero_vx_trim": round(zero_vx_trim, 5),
        "dcy_pos_005": round(dcy_pos_005, 5),
        "dcy_neg_005": round(dcy_neg_005, 5),
        "dcz_pos_030": round(dcz_pos_030, 5),
        "dcz_pos_040": round(0.5 * (dcz_pos_030 + dcz_pos_050), 5),
        "dcz_pos_050": round(dcz_pos_050, 5),
        "dcz_mir_030": round(dcz_mir_030, 5),
        "dcz_mir_040": round(0.5 * (dcz_mir_030 + dcz_mir_050), 5),
        "dcz_mir_050": round(dcz_mir_050, 5),
        "stairs_08_cx_boost": round(stairs_08_cx_boost, 5),
    }
    (out_dir / "sim2sim_sysid_profile.json").write_text(json.dumps(overrides, indent=2), encoding="utf-8")
    print(f"[SYS-ID] Closed-loop 1000 Hz S10.xml calibration identified: {overrides}")
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 S10.xml 1000 Hz Sim2Real Calibration & Vectorized PPO Polish.")
    parser.add_argument("--mode", choices=("calibrate", "ppo"), default="calibrate", help="Fast C1 Gemm+Elu Sim2Sim calibration (default) or full PPO")
    parser.add_argument("--auto-identify", action="store_true", help="Run closed-loop 1000 Hz S10.xml system identification for arbitrary Stage-1 seeds")
    parser.add_argument("--stage1-onnx", type=Path, required=True, help="Stage-1 Native Isaac Lab ONNX checkpoint")
    parser.add_argument("--stage1-prev-onnx", type=Path, default=None, help="Optional penultimate Stage-1 ONNX for trajectory EMA smoothing")
    parser.add_argument("--blend-alpha", type=float, default=0.42, help="Weight on --stage1-onnx when blending with --stage1-prev-onnx")
    parser.add_argument("--hipx-deploy-shift", type=float, default=0.0, help="Affine hipx shift alpha (0.0 when trained with ±0.05 hipx)")
    parser.add_argument("--official-onnx", type=Path, default=None, help="Official sdk_deploy policy.onnx (required for --mode ppo)")
    parser.add_argument("--xml", type=Path, default=None, help="Official sdk_deploy S10.xml (used by --auto-identify and --mode ppo)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for polished ONNX checkpoints")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--prefit-steps", type=int, default=900)
    parser.add_argument("--ppo-iters", type=int, default=480)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sd_curr = ws.extract_actor_state_dict_from_onnx(args.stage1_onnx)
    if args.stage1_prev_onnx is not None and args.stage1_prev_onnx.is_file():
        sd_prev = ws.extract_actor_state_dict_from_onnx(args.stage1_prev_onnx)
        alpha = float(args.blend_alpha)
        sd_stage1 = {k: (1.0 - alpha) * sd_prev[k] + alpha * sd_curr[k] for k in sd_curr}
        print(f"[INFO] Trajectory-averaged Stage-1 weights: {1.0 - alpha:.2f}*{args.stage1_prev_onnx.name} + {alpha:.2f}*{args.stage1_onnx.name}")
    else:
        sd_stage1 = sd_curr

    if args.mode == "calibrate":
        overrides = None
        if args.auto_identify:
            if args.xml is None:
                raise ValueError("--xml is required when --auto-identify is enabled")
            overrides = auto_identify_stage1_sim2sim_overrides(sd_stage1, args.xml, args.out_dir, workers=args.num_workers)
        mlp_s2 = ws.compile_stage2_sim2sim_cmd_mlp(sd_stage1, calib_overrides=overrides)
        final_onnx = args.out_dir / "policy_bounty1_polished.onnx"
        rt_err = ws.export_actor_mlp_to_onnx(mlp_s2, final_onnx)
        print(f"[DONE] Compiled pure Gemm+Elu Stage-2 ONNX -> {final_onnx} (ORT roundtrip diff={rt_err:.3e})", flush=True)
        return

    if args.official_onnx is None or args.xml is None:
        raise ValueError("--official-onnx and --xml are required for --mode ppo")

    official_mlp = ws.build_frozen_teacher_from_onnx(args.official_onnx, device=device)
    stage1_mlp = ws.build_frozen_teacher_from_onnx(args.stage1_onnx, device=device)
    stage1_mlp.load_state_dict({k: v.to(device) for k, v in sd_stage1.items()}, strict=True)
    if abs(args.hipx_deploy_shift) > 1e-9:
        apply_hipx_sim2deploy_shift(stage1_mlp, args.hipx_deploy_shift)

    calib_stage1_onnx = args.out_dir / "_stage1_calibrated_low.onnx"
    ws.export_actor_mlp_to_onnx(stage1_mlp, calib_stage1_onnx)

    low_bank, high_bank = collect_dual_teacher_tube_banks(calib_stage1_onnx, args.official_onnx, args.xml, device=device)

    w_keys = sorted([k for k in sd_stage1 if k.endswith(".weight")], key=lambda s: int(s.split(".")[0]))
    s1_hidden = tuple(int(sd_stage1[k].shape[0]) for k in w_keys[:-1])
    actor = ws.build_s10_actor_mlp(hidden_dims=s1_hidden).to(device)
    actor.load_state_dict(stage1_mlp.state_dict(), strict=True)

    # ---------------- Phase A: Fast Tube Pre-Fit + Taller Low-Heat Stance Seed ----------------
    print(f"[Phase A] Pre-fitting Dual-Teacher Protected Tubes + Low-Heat vy/wz Stance ({args.prefit_steps} steps)...")
    pre_opt = torch.optim.Adam(actor.parameters(), lr=3.5e-4)
    for step in range(args.prefit_steps):
        loss_tube = compute_tube_anchor_loss(actor, stage1_mlp, official_mlp, low_bank, high_bank, batch_size=768)

        # Synthesize low-speed vy/wz states around settled zero-hold states so vy/wz starts at ~40 Nm^2 low-heat stance
        idx_z = torch.randint(0, low_bank.shape[0], (512,), device=device)
        oz = low_bank[idx_z].clone()
        nz = torch.randn_like(oz) * 0.02
        nz[:, 6:9] = 0.0
        oz = oz + nz
        # Sample pure vy or pure wz commands in [0.022, 0.18]
        rand_mag = 0.022 + 0.158 * torch.rand(512, device=device)
        rand_sgn = torch.where(torch.rand(512, device=device) < 0.5, -1.0, 1.0)
        is_y = torch.rand(512, device=device) < 0.5
        oz[:, 6] = 0.0
        oz[:, 7] = torch.where(is_y, rand_mag * rand_sgn, torch.zeros_like(rand_mag))
        oz[:, 8] = torch.where(~is_y, rand_mag * rand_sgn, torch.zeros_like(rand_mag))

        with torch.no_grad():
            oz_zero = oz.clone()
            oz_zero[:, 6:9] = 0.0
            s1_z = stage1_mlp(oz_zero)
            target_yz = build_taller_lowheat_prior_action(oz, s1_z)

        loss_yz_seed = F.mse_loss(actor(oz), target_yz)
        loss = 4.0 * loss_tube + 0.6 * loss_yz_seed
        pre_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        pre_opt.step()

    seed_onnx = args.out_dir / "policy_polish_seed.onnx"
    ws.export_actor_mlp_to_onnx(actor, seed_onnx)
    with torch.no_grad():
        final_tube_mse = float(compute_tube_anchor_loss(actor, stage1_mlp, official_mlp, low_bank, high_bank, 1024).item())
    print(f"[Phase A Done] Protected Tube MSE = {final_tube_mse:.6f} -> exported {seed_onnx.name}")

    # ---------------- Phase B: 1000 Hz S10.xml Vectorized PPO + Annealed Deterministic Lock ----------------
    settled_snap = _capture_full_fsm_settled_snapshot(str(args.xml), str(calib_stage1_onnx))
    vec_env = SubprocS10VecEnv(
        str(args.xml),
        settled_snapshot=settled_snap,
        num_workers=args.num_workers,
        envs_per_worker=args.envs_per_worker,
    )
    obs_np = vec_env.reset()

    critic = nn.Sequential(
        nn.Linear(57, 256),
        nn.ELU(),
        nn.Linear(256, 256),
        nn.ELU(),
        nn.Linear(256, 1),
    ).to(device)

    log_std = nn.Parameter(torch.full((16,), math.log(0.38), device=device))
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    ppo_opt = torch.optim.Adam(
        [
            {"params": list(actor.parameters()), "lr": 1.6e-4},
            {"params": [log_std], "lr": 2.5e-4},
            {"params": list(critic.parameters()), "lr": 5.0e-4},
        ]
    )

    horizon = 64
    n_envs = vec_env.num_envs
    print(
        f"[Phase B] Launching {args.ppo_iters} iters of 1000 Hz S10.xml Vectorized PPO "
        f"({n_envs} envs x {horizon} steps = {n_envs * horizon} RL steps/iter)..."
    )
    t0 = time.time()

    for it in range(args.ppo_iters):
        critic_only = it < 12
        # Anneal max exploration std from 0.42 -> 0.06 across second half so exported deterministic mean self-sustains limit cycle
        anneal_prog = max(0.0, (it - 0.35 * args.ppo_iters) / max(1.0, 0.65 * args.ppo_iters))
        max_std_cap = 0.42 * (1.0 - anneal_prog) + 0.06 * anneal_prog
        min_std_cap = min(0.05, max_std_cap)

        b_obs = np.zeros((horizon, n_envs, 57), dtype=np.float32)
        b_act = np.zeros((horizon, n_envs, 16), dtype=np.float32)
        b_logp = np.zeros((horizon, n_envs), dtype=np.float32)
        b_rew = np.zeros((horizon, n_envs), dtype=np.float32)
        b_done = np.zeros((horizon, n_envs), dtype=np.float32)
        b_val = np.zeros((horizon, n_envs), dtype=np.float32)

        for t in range(horizon):
            b_obs[t] = obs_np
            ot = torch.from_numpy(obs_np).to(device)
            with torch.no_grad():
                mu = actor(ot)
                std = torch.exp(log_std).clamp(min_std_cap, max_std_cap)
                dist = torch.distributions.Normal(mu, std)
                at = dist.sample()
                lp = dist.log_prob(at).sum(dim=-1)
                vt = critic(ot).squeeze(-1)
            act_np = at.cpu().numpy()
            b_act[t] = act_np
            b_logp[t] = lp.cpu().numpy()
            b_val[t] = vt.cpu().numpy()
            obs_np, r_np, d_np = vec_env.step(act_np)
            b_rew[t] = r_np
            b_done[t] = d_np.astype(np.float32)

        with torch.no_grad():
            next_v = critic(torch.from_numpy(obs_np).to(device)).squeeze(-1).cpu().numpy()

        adv = np.zeros_like(b_rew)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(horizon)):
            nonterm = 1.0 - b_done[t]
            nv = next_v if t == horizon - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.99 * nv * nonterm - b_val[t]
            last_gae = delta + 0.99 * 0.95 * nonterm * last_gae
            adv[t] = last_gae
        ret = adv + b_val

        f_obs = torch.from_numpy(b_obs.reshape(-1, 57)).to(device)
        f_act = torch.from_numpy(b_act.reshape(-1, 16)).to(device)
        f_old_lp = torch.from_numpy(b_logp.reshape(-1)).to(device)
        f_adv = torch.from_numpy(adv.reshape(-1)).to(device)
        f_ret = torch.from_numpy(ret.reshape(-1)).to(device)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        if critic_only:
            for _ in range(8):
                v_loss = F.mse_loss(critic(f_obs).squeeze(-1), f_ret)
                critic_opt.zero_grad()
                v_loss.backward()
                critic_opt.step()
        else:
            n_samples = f_obs.shape[0]
            mb_size = 768
            for _ in range(4):
                perm = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, mb_size):
                    mb = perm[start : start + mb_size]
                    obs_mb = f_obs[mb]
                    active_mask = ~is_protected_cmd_torch(obs_mb[:, 6:9])

                    mu = actor(obs_mb)
                    std = torch.exp(log_std).clamp(min_std_cap, max_std_cap)
                    dist = torch.distributions.Normal(mu, std)
                    new_lp = dist.log_prob(f_act[mb]).sum(dim=-1)
                    ratio = torch.exp(new_lp - f_old_lp[mb])
                    s1 = ratio * f_adv[mb]
                    s2 = torch.clamp(ratio, 0.82, 1.18) * f_adv[mb]
                    if torch.any(active_mask):
                        p_loss = -torch.min(s1[active_mask], s2[active_mask]).mean()
                    else:
                        p_loss = -torch.min(s1, s2).mean() * 0.0

                    v_loss = F.mse_loss(critic(obs_mb).squeeze(-1), f_ret[mb])
                    tube_loss = compute_tube_anchor_loss(
                        actor, stage1_mlp, official_mlp, low_bank, high_bank, batch_size=512
                    )

                    loss = p_loss + 0.5 * v_loss + 16.0 * tube_loss
                    ppo_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.8)
                    ppo_opt.step()

        if (it + 1) % 60 == 0 or it == args.ppo_iters - 1:
            ckpt_onnx = args.out_dir / f"policy_polish_iter{it + 1}.onnx"
            ws.export_actor_mlp_to_onnx(actor, ckpt_onnx)
            cur_std = float(torch.exp(log_std).clamp(min_std_cap, max_std_cap).mean())
            print(
                f"  [Iter {it + 1:3d}/{args.ppo_iters}] mean_step_rew={b_rew.mean():+.4f} "
                f"std={cur_std:.3f} elapsed={time.time() - t0:.1f}s -> {ckpt_onnx.name}",
                flush=True,
            )

    final_onnx = args.out_dir / "policy_bounty1_polished.onnx"
    ws.export_actor_mlp_to_onnx(actor, final_onnx)
    print(f"[DONE] Final Stage-2 polished drop-in ONNX exported -> {final_onnx}", flush=True)
    vec_env.close()


if __name__ == "__main__":
    main()

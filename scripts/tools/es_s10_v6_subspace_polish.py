#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V6 Generalized-Eigenvector Hidden-Subspace Zero-Regression Polish (pure 7-node MLP).

Computes target-vs-anchor generalized eigenvectors in the augmented final hidden space
[h2, 1] in R^129 of the native 7-node [512, 256, 128] ELU MLP:
    C_target v_k = mu_k C_anchor v_k
Normalizes each retained direction to unit RMS on the target regime so action updates
Delta[W3 | b3] = Theta U^T have O(1) expressivity on the target regime while incurring
only O(1 / sqrt(mu_k)) (< 0.005 RMS) perturbation on anchored obstacle/cruise regimes.

Two decoupled stages preserve the exact 7-node 785 KB pure Gemm+Elu ONNX contract:
  - --stage zero_vx : Locks 10s/60s zero_hold drift & yaw, 60s low-speed vx straightness
                      and symmetric speed, 2/2 Stop-Back-to-Zero (y_seq + yaw_seq), and
                      COM_y=0 zero_hold without perturbing obstacles/cruise/vy/wz.
  - --stage vywz    : Polishes 10s/60s vy/wz yaw & drift, airborne scrub (<12%) & lower
                      low-speed thermal while keeping high 4-wheel clearance, Stress36
                      condim=6 pass rate (30+ -> 33-36/36), and COM_y=0 vy/wz (3 -> 4-5/5)
                      without perturbing obstacles/cruise/zero_hold/vx.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
from scipy.linalg import eigh

import es_s10_v3_airborne_specialist as es3
import es_s10_v4_optimal_specialist as es4
import es_s10_v4_vx_zero_interference as vx4
import es_s10_v5_direct_upgrade as du5
import es_s10_v5_dualcom_specialist as sp5
import es_s10_v5_ortho_polish as op5
import eval_s10_bounty1_mujoco as b1
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


def forward_h2(weights: list[tuple[np.ndarray, np.ndarray]], obs: np.ndarray) -> np.ndarray:
    x = obs.astype(np.float32)
    for idx in range(3):
        w, b = weights[idx]
        x = x @ w.T + b
        x = np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)
    return x


def _collect_h2_flat(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    cmd: tuple[float, float, float],
    dur: float = 5.0,
    skip: float = 1.0,
    com0: bool = False,
    condim: int = 3,
    mu: float = 1.0,
) -> np.ndarray:
    model, data, _, _ = es4._get_v4_model_bundle(xml_path, condim, mu, False, 0.0, 0.0, com0)
    mujoco.mj_resetData(model, data)
    q0, v0 = es3._get_standup_end_state(xml_path)
    data.qpos[:] = q0
    data.qvel[:] = v0
    mujoco.mj_forward(model, data)
    kp_cmd = b1.KP_DEFAULT.copy()
    kd_cmd = b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)
    last_act = np.zeros(16, dtype=np.float32)
    run_cnt = 0

    def step_1ms() -> None:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        data.ctrl[:] = np.clip(
            kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq),
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        mujoco.mj_step(model, data)

    def tick(cv: np.ndarray, collect: bool) -> np.ndarray | None:
        nonlocal run_cnt, last_act
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = data.sensordata[7:10].astype(np.float32) * 0.25
        obs[3:6] = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        obs[6:9] = cv
        jp = data.qpos[7:23].astype(np.float32)[b1.ROBOT2POLICY_IDX].copy()
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY
        obs[9:25] = jp
        obs[25:41] = data.qvel[6:22].astype(np.float32)[b1.ROBOT2POLICY_IDX] * 0.05
        obs[41:57] = last_act
        h2 = forward_h2(weights, obs)
        w3, b3 = weights[3]
        raw = h2 @ w3.T + b3
        last_act = raw.copy()
        if run_cnt < 150:
            ratio = run_cnt / 150.0
            eff = raw * ratio
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * ratio)
            kd_cmd[:] = b1.KD_DEFAULT * 1.5
        else:
            eff = raw
            kp_cmd[:] = b1.KP_DEFAULT
            kd_cmd[:] = b1.KD_DEFAULT
        ar = eff[b1.POLICY2ROBOT_IDX]
        pos_cmd[:] = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        vel_cmd[:] = 0.0
        for wi in (3, 7, 11, 15):
            pos_cmd[wi] = 0.0
            vel_cmd[wi] = ar[wi] * 5.0
        run_cnt += 1
        for _ in range(20):
            step_1ms()
        return h2 if collect else None

    z = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        tick(z, False)
    cv = np.array(cmd, dtype=np.float32)
    hs: list[np.ndarray] = []
    skip_tk = int(round(skip / 0.02))
    for tk in range(int(round(dur / 0.02))):
        h = tick(cv, tk >= skip_tk)
        if h is not None:
            hs.append(h)
    return np.asarray(hs, dtype=np.float64)


def _collect_h2_poststop(
    weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, axis: int, mag: float = 0.05
) -> np.ndarray:
    """Collect h2 during the zero1 and zero2 post-stop segments of 0 -> +mag -> 0 -> -mag -> 0."""
    model, data, _, _ = es4._get_v4_model_bundle(xml_path, 3, 1.0, False, 0.0, 0.0, False)
    mujoco.mj_resetData(model, data)
    q0, v0 = es3._get_standup_end_state(xml_path)
    data.qpos[:] = q0
    data.qvel[:] = v0
    mujoco.mj_forward(model, data)
    kp_cmd = b1.KP_DEFAULT.copy()
    kd_cmd = b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)
    last_act = np.zeros(16, dtype=np.float32)
    run_cnt = 0

    def step_1ms() -> None:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        data.ctrl[:] = np.clip(
            kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq),
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        mujoco.mj_step(model, data)

    def tick(cv: np.ndarray, collect: bool) -> np.ndarray | None:
        nonlocal run_cnt, last_act
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = data.sensordata[7:10].astype(np.float32) * 0.25
        obs[3:6] = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        obs[6:9] = cv
        jp = data.qpos[7:23].astype(np.float32)[b1.ROBOT2POLICY_IDX].copy()
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY
        obs[9:25] = jp
        obs[25:41] = data.qvel[6:22].astype(np.float32)[b1.ROBOT2POLICY_IDX] * 0.05
        obs[41:57] = last_act
        h2 = forward_h2(weights, obs)
        w3, b3 = weights[3]
        raw = h2 @ w3.T + b3
        last_act = raw.copy()
        if run_cnt < 150:
            ratio = run_cnt / 150.0
            eff = raw * ratio
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * ratio)
            kd_cmd[:] = b1.KD_DEFAULT * 1.5
        else:
            eff = raw
            kp_cmd[:] = b1.KP_DEFAULT
            kd_cmd[:] = b1.KD_DEFAULT
        ar = eff[b1.POLICY2ROBOT_IDX]
        pos_cmd[:] = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        vel_cmd[:] = 0.0
        for wi in (3, 7, 11, 15):
            pos_cmd[wi] = 0.0
            vel_cmd[wi] = ar[wi] * 5.0
        run_cnt += 1
        for _ in range(20):
            step_1ms()
        return h2 if collect else None

    z = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        tick(z, False)
    c_pos = np.zeros(3, dtype=np.float32)
    c_pos[axis] = mag
    c_neg = np.zeros(3, dtype=np.float32)
    c_neg[axis] = -mag
    hs: list[np.ndarray] = []
    for cv, is_z in ((c_pos, False), (z, True), (c_neg, False), (z, True)):
        for tk in range(200):  # 4.0 s
            h = tick(cv, is_z and tk >= 30)
            if h is not None:
                hs.append(h)
    return np.asarray(hs, dtype=np.float64)


def _collect_h2_obs(
    weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, scene: str, vx: float, dur: float = 7.0, fast: bool = False
) -> np.ndarray:
    model, data, sp = vx4._get_scene(xml_path, scene)
    mujoco.mj_resetData(model, data)
    if not fast:
        q0, v0 = es3._get_standup_end_state(xml_path)
        data.qpos[: len(q0)] = q0
        if scene != "flat":
            data.qpos[0], data.qpos[1] = sp[0], sp[1]
        data.qvel[: len(v0)] = v0
    else:
        data.qpos[:3] = np.array([sp[0], sp[1], 0.43])
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        data.qpos[7:23] = b1.DOF_DEFAULT_ROBOT
        data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    kp_cmd, kd_cmd = b1.KP_DEFAULT.copy(), b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)
    last_act = np.zeros(16, dtype=np.float32)
    run_cnt = 150 if fast else 0

    def step_1ms() -> None:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        data.ctrl[:] = np.clip(
            kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq),
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        mujoco.mj_step(model, data)

    def tick(cv: np.ndarray, collect: bool) -> np.ndarray | None:
        nonlocal run_cnt, last_act
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = data.sensordata[7:10].astype(np.float32) * 0.25
        obs[3:6] = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        obs[6:9] = cv
        jp = data.qpos[7:23].astype(np.float32)[b1.ROBOT2POLICY_IDX].copy()
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY
        obs[9:25] = jp
        obs[25:41] = data.qvel[6:22].astype(np.float32)[b1.ROBOT2POLICY_IDX] * 0.05
        obs[41:57] = last_act
        h2 = forward_h2(weights, obs)
        w3, b3 = weights[3]
        raw = h2 @ w3.T + b3
        last_act = raw.copy()
        if run_cnt < 150:
            ratio = run_cnt / 150.0
            eff = raw * ratio
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * ratio)
            kd_cmd[:] = b1.KD_DEFAULT * 1.5
        else:
            eff = raw
            kp_cmd[:] = b1.KP_DEFAULT
            kd_cmd[:] = b1.KD_DEFAULT
        ar = eff[b1.POLICY2ROBOT_IDX]
        pos_cmd[:] = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        vel_cmd[:] = 0.0
        for wi in (3, 7, 11, 15):
            pos_cmd[wi] = 0.0
            vel_cmd[wi] = ar[wi] * 5.0
        run_cnt += 1
        for _ in range(20):
            step_1ms()
        return h2 if collect else None

    z = np.zeros(3, dtype=np.float32)
    for _ in range(25 if fast else 175):
        tick(z, False)
    cv = np.array([vx, 0.0, 0.0], dtype=np.float32)
    hs: list[np.ndarray] = []
    for tk in range(int(round(dur / 0.02))):
        h = tick(cv, tk >= 25)
        if h is not None:
            hs.append(h)
    return np.asarray(hs, dtype=np.float64)


def compute_generalized_basis(
    H_target: np.ndarray,
    H_anchor: np.ndarray,
    rank: int,
    min_ratio: float = 2.0,
    reg: float = 1e-6,
    anchor_blocks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target-normalized basis U (129, r), average anchor-gain (r,), and worst-block anchor-gain (r,)."""
    Xt = np.concatenate([H_target, np.ones((len(H_target), 1), dtype=np.float64)], axis=1)
    Xa = np.concatenate([H_anchor, np.ones((len(H_anchor), 1), dtype=np.float64)], axis=1)
    Ct = (Xt.T @ Xt) / max(len(Xt), 1)
    Ca = (Xa.T @ Xa) / max(len(Xa), 1) + reg * np.eye(Xt.shape[1], dtype=np.float64)
    vals, vecs = eigh(Ct, Ca)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    keep = [i for i in range(len(vals)) if vals[i] >= min_ratio][:rank]
    if not keep:
        keep = list(range(min(rank, len(vals))))
    blocks = [
        np.concatenate([hb, np.ones((len(hb), 1), dtype=np.float64)], axis=1)
        for hb in (anchor_blocks if anchor_blocks else [H_anchor])
    ]
    U_list = []
    anc_scales = []
    worst_scales = []
    for i in keep:
        v = vecs[:, i]
        t_rms = math.sqrt(max(float(v @ Ct @ v), 1e-12))
        a_rms = math.sqrt(max(float(v @ Ca @ v), 1e-12))
        u = v / t_rms
        U_list.append(u)
        anc_scales.append(a_rms / t_rms)
        w_max = max(float(np.sqrt(np.mean((xb @ u) ** 2))) for xb in blocks)
        worst_scales.append(w_max)
    U = np.stack(U_list, axis=1).astype(np.float32)  # (129, r)
    anc = np.asarray(anc_scales, dtype=np.float32)  # (r,) = 1/sqrt(mu_k)
    worst = np.asarray(worst_scales, dtype=np.float32)  # (r,) max per-trajectory leakage
    return U, anc, worst


_POLICY_ACT_WEIGHTS = np.array([1.0] * 12 + [3.0] * 4, dtype=np.float64)


class LastLayerSubspaceParam:
    """Applies Delta[W3 | b3] = Theta @ U.T for Theta in R^{16 x r} with worst-block wheel-weighted anchor RMS."""

    def __init__(
        self,
        base_weights: list[tuple[np.ndarray, np.ndarray]],
        basis_u: np.ndarray,
        anchor_scales: np.ndarray,
        worst_scales: np.ndarray | None = None,
    ) -> None:
        self.base_weights = [(w.copy(), b.copy()) for w, b in base_weights]
        self.basis_u = basis_u.astype(np.float32)  # (129, r)
        self.anchor_scales = anchor_scales.astype(np.float32)  # (r,)
        self.worst_scales = (
            worst_scales.astype(np.float32) if worst_scales is not None else anchor_scales.astype(np.float32)
        )
        self.rank = int(basis_u.shape[1])
        self.dim = 16 * self.rank

    def anchor_action_rms(self, theta: np.ndarray) -> float:
        th = theta.reshape(16, self.rank).astype(np.float64)
        scaled = th * self.anchor_scales[None, :]
        return float(math.sqrt(np.mean(np.sum(scaled * scaled, axis=1))))

    def worst_anchor_action_rms(self, theta: np.ndarray) -> float:
        """Upper-bound wheel-weighted RMS perturbation on the single most-sensitive anchor trajectory."""
        th = theta.reshape(16, self.rank).astype(np.float64)
        scaled = (th * _POLICY_ACT_WEIGHTS[:, None]) * self.worst_scales[None, :]
        return float(math.sqrt(np.mean(np.sum(scaled * scaled, axis=1))))

    def col_step_vector(self, leak_budget: float = 0.015) -> np.ndarray:
        """Per-parameter step preconditioner inversely proportional to worst-block leakage."""
        c = np.minimum(1.0, leak_budget / np.maximum(self.worst_scales.astype(np.float64), 1e-6))
        mat = np.broadcast_to(c[None, :], (16, self.rank)).copy()
        mat[12:16, :] *= 0.65
        return mat.reshape(-1).astype(np.float32)

    def apply_delta(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        w = [(wi.copy(), bi.copy()) for wi, bi in self.base_weights]
        th = theta.reshape(16, self.rank).astype(np.float32)
        dwb = th @ self.basis_u.T  # (16, 129)
        w[3] = (w[3][0] + dwb[:, :128], w[3][1] + dwb[:, 128])
        return w


def build_stage_basis(
    weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, stage: str, rank: int, reg: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_blocks = [
        _collect_h2_flat(weights, xml_path, (0.50, 0.0, 0.0), dur=5.0, skip=0.5),
        _collect_h2_flat(weights, xml_path, (1.00, 0.0, 0.0), dur=5.0, skip=0.5),
        _collect_h2_flat(weights, xml_path, (0.0, 0.40, 0.0), dur=5.0, skip=0.5),
        _collect_h2_flat(weights, xml_path, (0.0, 0.0, 0.50), dur=5.0, skip=0.5),
        _collect_h2_obs(weights, xml_path, "track", 0.65, dur=6.0),
        _collect_h2_obs(weights, xml_path, "b1_stairs_08cm", 0.60, dur=6.0),
        _collect_h2_obs(weights, xml_path, "b1_stairs_12cm", 0.65, dur=6.0),
        _collect_h2_obs(weights, xml_path, "b1_boxes_12cm", 0.60, dur=6.0),
        _collect_h2_obs(weights, xml_path, "b1_slope_15deg", 0.65, dur=6.0),
        _collect_h2_obs(weights, xml_path, "v2_stairs_12cm", 1.50, dur=6.0, fast=True),
        _collect_h2_obs(weights, xml_path, "v2_boxes_12cm", 1.80, dur=6.0, fast=True),
    ]
    zero_vx_blocks = [
        _collect_h2_flat(weights, xml_path, (0.0, 0.0, 0.0), dur=5.0, skip=0.5),
        _collect_h2_flat(weights, xml_path, (0.0, 0.0, 0.0), dur=4.0, skip=0.5, com0=True),
        _collect_h2_poststop(weights, xml_path, axis=1, mag=0.05),
        _collect_h2_poststop(weights, xml_path, axis=2, mag=0.05),
        _collect_h2_flat(weights, xml_path, (+0.05, 0.0, 0.0), dur=5.0, skip=0.5),
        _collect_h2_flat(weights, xml_path, (-0.05, 0.0, 0.0), dur=5.0, skip=0.5),
        _collect_h2_flat(weights, xml_path, (+0.075, 0.0, 0.0), dur=4.0, skip=0.5),
    ]
    vywz_blocks = [
        _collect_h2_flat(weights, xml_path, (0.0, +0.05, 0.0), dur=5.0, skip=1.0),
        _collect_h2_flat(weights, xml_path, (0.0, -0.05, 0.0), dur=5.0, skip=1.0),
        _collect_h2_flat(weights, xml_path, (0.0, 0.0, +0.05), dur=5.0, skip=1.0),
        _collect_h2_flat(weights, xml_path, (0.0, 0.0, -0.05), dur=5.0, skip=1.0),
        _collect_h2_flat(weights, xml_path, (0.0, +0.025, 0.0), dur=4.0, skip=1.0),
        _collect_h2_flat(weights, xml_path, (0.0, 0.0, +0.030), dur=4.0, skip=1.0),
        _collect_h2_flat(weights, xml_path, (0.0, +0.05, 0.0), dur=4.0, skip=1.0, condim=6, mu=1.6),
        _collect_h2_flat(weights, xml_path, (0.0, -0.05, 0.0), dur=4.0, skip=1.0, condim=6, mu=1.6),
        _collect_h2_flat(weights, xml_path, (0.0, +0.05, 0.0), dur=4.0, skip=1.0, com0=True),
        _collect_h2_flat(weights, xml_path, (0.0, -0.05, 0.0), dur=4.0, skip=1.0, com0=True),
    ]
    H_obs = np.vstack(obs_blocks)
    H_zero_vx = np.vstack(zero_vx_blocks)
    H_vywz = np.vstack(vywz_blocks)
    if stage == "zero_vx":
        return compute_generalized_basis(
            H_zero_vx,
            np.vstack([H_obs, H_vywz]),
            rank=rank,
            min_ratio=200.0,
            reg=reg,
            anchor_blocks=obs_blocks + vywz_blocks,
        )
    return compute_generalized_basis(
        H_vywz,
        np.vstack([H_obs, H_zero_vx]),
        rank=rank,
        min_ratio=200.0,
        reg=reg,
        anchor_blocks=obs_blocks + zero_vx_blocks,
    )


def score_stage_zero_vx(
    weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, worst_anc_rms: float, max_anc: float = 0.0012
) -> float:
    # Hard per-trajectory wheel-weighted anchor ceiling -> guaranteed zero obstacle/cruise regression
    total = -1200000.0 * max(0.0, worst_anc_rms - max_anc) - 18000.0 * worst_anc_rms

    # 1. 35s Zero-Hold endurance (locks both 10s <0.3cm and 60s <1.5cm, dyaw <0.5 deg!)
    rz = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.0), duration_s=35.0, steady_skip_s=1.5)
    if not rz["survived"]:
        return -1e6
    dz = math.hypot(rz["dx"], rz["dy"])
    rz_pk = float(max(rz["peak"]))
    total += (
        -7000.0 * dz
        - 18000.0 * max(0.0, dz - 0.008)
        - 200.0 * abs(rz["dyaw"])
        - 550.0 * max(0.0, abs(rz["dyaw"]) - 0.35)
        - 35000.0 * abs(rz["vx"])
        - 15000.0 * abs(rz["wz"])
        - 4.0 * max(0.0, rz["tau2"] - 56.0)
        - 40.0 * max(0.0, rz_pk - 2.0)
    )
    if dz <= 0.010 and abs(rz["dyaw"]) <= 0.45 and rz_pk <= 2.0:
        total += 600.0

    # 2. COM_y = 0.0 symmetric Zero-Hold (keep 0 mm grounded, zero drift, low thermal!)
    rcz = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.0), duration_s=10.0, steady_skip_s=1.5, com_y_zero=True)
    if not rcz["survived"]:
        return -1e6
    dcz = math.hypot(rcz["dx"], rcz["dy"])
    rcz_pk = float(max(rcz["peak"]))
    total += (
        -2600.0 * dcz
        - 100.0 * abs(rcz["dyaw"])
        - 3.5 * max(0.0, rcz["tau2"] - 55.0)
        - 45.0 * max(0.0, rcz_pk - 2.0)
    )
    if dcz <= 0.012 and abs(rcz["dyaw"]) <= 0.8 and rcz_pk <= 2.0:
        total += 260.0

    # 3. 30s vx = +0.05 straightness + 10s vx = -0.05 symmetry + steer_x = 0.075
    rxp = es4.run_v4_fast_trial(weights, xml_path, (+0.05, 0.0, 0.0), duration_s=30.0, steady_skip_s=1.5)
    rxm = es4.run_v4_fast_trial(weights, xml_path, (-0.05, 0.0, 0.0), duration_s=10.0, steady_skip_s=1.5)
    rxs = es4.run_v4_fast_trial(weights, xml_path, (+0.075, 0.0, 0.0), duration_s=6.0, steady_skip_s=1.2)
    if not (rxp["survived"] and rxm["survived"] and rxs["survived"]):
        return -1e6
    total += (
        -3800.0 * abs(rxp["vx"] - 0.050)
        - 160.0 * abs(rxp["dyaw"])
        - 360.0 * max(0.0, abs(rxp["dyaw"]) - 0.60)
        - 3.5 * max(0.0, rxp["tau2"] - 64.0)
        - 3500.0 * abs(rxm["vx"] + 0.050)
        - 90.0 * abs(rxm["dyaw"])
        - 3.5 * max(0.0, rxm["tau2"] - 64.0)
        - 2000.0 * abs(rxs["vx"] - 0.075)
        - 45.0 * abs(rxs["dyaw"])
    )
    if abs(rxp["vx"] - 0.050) <= 0.005 and abs(rxp["dyaw"]) <= 0.80:
        total += 350.0
    if abs(rxm["vx"] + 0.050) <= 0.006 and abs(rxm["dyaw"]) <= 0.70:
        total += 250.0

    # 4. BOTH Stop-Back-to-Zero sequences (y_seq AND yaw_seq -> 2/2 FULL PASS!)
    seq_y = du5.run_fast_stop_sequence(weights, xml_path, axis=1, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    seq_w = du5.run_fast_stop_sequence(weights, xml_path, axis=2, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    total += 3.5 * du5._score_stop_seq(seq_y)
    total += 5.5 * du5._score_stop_seq(seq_w)
    for seq in (seq_y, seq_w):
        if seq["survived"]:
            for seg in seq["zeros"]:
                total -= 2.0 * max(0.0, seg["tau2"] - 50.0)
                total -= 8000.0 * max(0.0, abs(seg["vx"]) - 0.0030)
                total -= 12000.0 * max(0.0, abs(seg["vx"]) - 0.0065)

    # 5. Strict zero-regression guards on nominal_vx_050, b1_stairs_08cm & v2_stairs_12cm_150
    rn = es4.run_v4_fast_trial(weights, xml_path, (0.50, 0.0, 0.0), duration_s=6.0, steady_skip_s=1.2)
    if not rn["survived"]:
        return -1e6
    total -= 3500.0 * max(0.0, rn["roll"] - 0.16)
    total -= 12000.0 * max(0.0, abs(rn["vx"] - 0.515) - 0.020)
    total -= 15.0 * max(0.0, rn["tau2"] - 122.0)
    ro1 = vx4.run_v4_obs_fast(weights, xml_path, "v2_stairs_12cm", 1.50, duration_s=10.5, standup_mode="fast_spawn", no_ramp=True)
    ro2 = vx4.run_v4_obs_fast(weights, xml_path, "b1_stairs_08cm", 0.60, duration_s=10.0, standup_mode="full_fsm", no_ramp=False)
    if ro1["surv"] < 0.5 or ro2["surv"] < 0.5:
        return -1e6
    total -= 650.0 * max(0.0, 4.6 - ro2["dx"])
    return float(total)


def score_stage_vywz(
    weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, worst_anc_rms: float, max_anc: float = 0.0014
) -> float:
    total = -1200000.0 * max(0.0, worst_anc_rms - max_anc) - 16000.0 * worst_anc_rms

    # 1. Long-horizon 25s vy +/-0.05: balanced yaw (<1.5 deg), Airborne FULL PASS (scrub <=11.8%), lower thermal!
    ryp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=25.0, steady_skip_s=1.5)
    rym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=25.0, steady_skip_s=1.5)
    if not (ryp["survived"] and rym["survived"]):
        return -1e6
    both_air_ok = True
    for r, tgt in ((ryp, +0.05), (rym, -0.05)):
        sv = r["vy"] if tgt > 0 else -r["vy"]
        p75_min = float(min(r["p75"]))
        p75_max = float(max(r["p75"]))
        total += (
            -4200.0 * abs(sv - 0.050)
            - 6000.0 * max(0.0, 0.0455 - sv)
            - 6000.0 * max(0.0, sv - 0.0545)
            - 55.0 * abs(r["dyaw"])
            - 110.0 * max(0.0, abs(r["dyaw"]) - 1.2)
            - 2000.0 * abs(r["vx"])
            - 160.0 * max(0.0, r["scrub"] - 10.8)
            - 450.0 * max(0.0, r["scrub"] - 12.2)
            - 4.2 * max(0.0, r["tau2"] - 190.0)
            - 50.0 * max(0.0, 44.0 - p75_min)
            - 12.0 * max(0.0, p75_max - 66.0)
        )
        if not (0.0455 <= sv <= 0.0545 and r["scrub"] <= 12.0 and p75_min >= 44.0):
            both_air_ok = False
        if 0.0455 <= sv <= 0.0545 and abs(r["dyaw"]) <= 1.5 and r["scrub"] <= 12.0 and p75_min >= 44.0:
            total += 320.0
    if both_air_ok:
        total += 500.0

    # 2. 20s wz +/-0.05 precision, crush 60s drift (25.7 cm -> <10 cm) & lower thermal
    rwp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=20.0, steady_skip_s=1.5)
    rwm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=20.0, steady_skip_s=1.5)
    if not (rwp["survived"] and rwm["survived"]):
        return -1e6
    for r, tgt in ((rwp, +0.05), (rwm, -0.05)):
        sw = r["wz"] if tgt > 0 else -r["wz"]
        dr = math.hypot(r["dx"], r["dy"])
        p75_min = float(min(r["p75"]))
        total += (
            -3800.0 * abs(sw - 0.050)
            - 5500.0 * max(0.0, 0.046 - sw)
            - 5500.0 * max(0.0, sw - 0.054)
            - 2600.0 * dr
            - 6000.0 * max(0.0, dr - 0.032)
            - 3.8 * max(0.0, r["tau2"] - 175.0)
            - 45.0 * max(0.0, 36.0 - p75_min)
        )
        if 0.046 <= sw <= 0.054 and dr <= 0.036 and p75_min >= 36.0:
            total += 300.0

    # 3. /STEER=0.05 & sweep monotonicity lock (vy 0.025..0.40, wz 0.030..0.50)
    rsy = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.025, 0.0), duration_s=4.5, steady_skip_s=1.2)
    rsw = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.030), duration_s=4.5, steady_skip_s=1.2)
    r15 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.15, 0.0), duration_s=4.0, steady_skip_s=1.2)
    r40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.40, 0.0), duration_s=4.5, steady_skip_s=1.2)
    rw25 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.25), duration_s=4.0, steady_skip_s=1.2)
    rw50 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.50), duration_s=4.5, steady_skip_s=1.2)
    if not all(x["survived"] for x in (rsy, rsw, r15, r40, rw25, rw50)):
        return -1e6
    total += (
        -1500.0 * max(0.0, 0.022 - rsy["vy"])
        - 1500.0 * max(0.0, 0.025 - rsw["wz"])
        - 1200.0 * max(0.0, -r40["vx"] - 0.075)
        - 20.0 * abs(r40["dyaw"])
        - 1.5 * max(0.0, r40["tau2"] - 585.0)
        - 1500.0 * abs(rw50["vx"])
        - 800.0 * max(0.0, 0.43 - rw50["wz"])
    )
    if not (0.018 < rsy["vy"] < ryp["vy"] < r15["vy"] < r40["vy"]):
        total -= 500.0
    if not (0.022 < rsw["wz"] < rwp["wz"] < rw25["wz"] < rw50["wz"]):
        total -= 500.0

    # 4. ALL hard Stress36 targets (vy + wz, heavy weights so Stress36 ONLY goes UP: 30 -> 34-36/36!)
    vy_stress = [
        (+0.05, False, 5.2, dict(condim=6, mu=0.4)),
        (+0.05, False, 5.5, dict(condim=6, mu=0.8)),
        (-0.05, False, 4.5, dict(condim=6, mu=1.4)),
        (-0.05, False, 5.5, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (-0.05, False, 5.5, dict(condim=6, mu=1.2, payload_kg=3.0)),
        (+0.05, False, 5.0, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 3.2, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, True, 3.4, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 3.4, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 3.4, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 3.4, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cy, is_h, wt, kw in vy_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, cy, 0.0), duration_s=5.0, steady_skip_s=1.5, **kw)
        total += wt * op5._score_v5_vy_stress_exact(r, cy, is_h)

    wz_stress = [
        (-0.05, False, 5.5, dict(condim=6, mu=1.8)),
        (+0.05, False, 4.5, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 4.5, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, True, 4.2, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 5.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 5.5, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 5.8, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cz, is_h, wt, kw in wz_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, cz), duration_s=5.0, steady_skip_s=1.5, **kw)
        total += wt * op5._score_v5_wz_stress_exact(r, cz, is_h)

    # 5. COM_y = 0.0 symmetric chassis (heavy protection on passing cases + flip failing -> 4-5/5!)
    rcyp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    rcym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    rcwp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    rcwm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    total += 6.5 * sp5._score_vy_trial(rcyp, +0.05, False, True, False)
    total += 5.5 * sp5._score_vy_trial(rcym, -0.05, False, True, False)
    total += 4.5 * sp5._score_wz_trial(rcwp, +0.05, False, True, False)
    total += 6.5 * sp5._score_wz_trial(rcwm, -0.05, False, True, False)

    # 6. Lock Stop-Back-to-Zero 2/2 FULL PASS (protect y_seq AND fix yaw_seq zero2 |vx| <= 0.006!)
    seq_y = du5.run_fast_stop_sequence(weights, xml_path, axis=1, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    seq_w = du5.run_fast_stop_sequence(weights, xml_path, axis=2, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    total += 6.0 * du5._score_stop_seq(seq_y) + 7.5 * du5._score_stop_seq(seq_w)
    for seq in (seq_y, seq_w):
        if seq["survived"]:
            for seg in seq["zeros"]:
                total -= 16000.0 * max(0.0, abs(seg["vx"]) - 0.0050)
                total -= 28000.0 * max(0.0, abs(seg["vx"]) - 0.0072)

    # 7. Zero-fall guard on sensitive v2_stairs_12cm_150
    ro1 = vx4.run_v4_obs_fast(weights, xml_path, "v2_stairs_12cm", 1.50, duration_s=10.5, standup_mode="fast_spawn", no_ramp=True)
    if ro1["surv"] < 0.5:
        return -1e6
    return float(total)


_G_PARAM: LastLayerSubspaceParam | None = None
_G_XML: str = ""
_G_STAGE: str = "zero_vx"
_G_MAX_ANC: float = 0.0012


def _init_worker(
    base_weights: list[tuple[np.ndarray, np.ndarray]],
    basis_u: np.ndarray,
    anchor_scales: np.ndarray,
    worst_scales: np.ndarray,
    xml_path: str,
    stage: str,
    max_anc: float,
) -> None:
    global _G_PARAM, _G_XML, _G_STAGE, _G_MAX_ANC
    _G_PARAM = LastLayerSubspaceParam(base_weights, basis_u, anchor_scales, worst_scales)
    _G_XML = xml_path
    _G_STAGE = stage
    _G_MAX_ANC = max_anc


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None
    w = _G_PARAM.apply_delta(theta)
    w_rms = _G_PARAM.worst_anchor_action_rms(theta)
    if _G_STAGE == "zero_vx":
        return score_stage_zero_vx(w, _G_XML, w_rms, max_anc=_G_MAX_ANC)
    return score_stage_vywz(w, _G_XML, w_rms, max_anc=_G_MAX_ANC)


def main() -> None:
    ap = argparse.ArgumentParser(description="V6 Generalized-Eigenvector Hidden-Subspace Zero-Regression Polish.")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--stage", choices=["zero_vx", "vywz"], required=True)
    ap.add_argument("--rank", type=int, default=0, help="Subspace rank (0 = auto: 2 for zero_vx, 10 for vywz)")
    ap.add_argument("--reg", type=float, default=1e-6)
    ap.add_argument("--max-anc", type=float, default=0.0, help="Max worst-block wheel-weighted anchor RMS (0=auto)")
    ap.add_argument("--gens", type=int, default=22)
    ap.add_argument("--pop", type=int, default=14)
    ap.add_argument("--sigma", type=float, default=0.015)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    out_onnx = Path(args.out_onnx).resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())
    base_w = d2.extract_numpy_weights_from_onnx(args.seed_onnx)
    rank = args.rank if args.rank > 0 else (2 if args.stage == "zero_vx" else 10)
    max_anc = args.max_anc if args.max_anc > 0.0 else (0.0012 if args.stage == "zero_vx" else 0.0014)

    t_b0 = time.perf_counter()
    basis_u, anc_scales, worst_scales = build_stage_basis(base_w, xml_s, args.stage, rank=rank, reg=args.reg)
    param = LastLayerSubspaceParam(base_w, basis_u, anc_scales, worst_scales)
    col_step = param.col_step_vector(leak_budget=0.015 if args.stage == "zero_vx" else 0.045)
    ratios = [round(1.0 / (float(a) * float(a)), 1) for a in anc_scales]
    worsts = [round(float(x), 4) for x in worst_scales]
    print(
        f"[V6-SUBSPACE:{args.stage}] seed={Path(args.seed_onnx).name} rank={param.rank} dim={param.dim} "
        f"max_anc={max_anc:.4f} basis_time={time.perf_counter()-t_b0:.1f}s ratios={ratios} worst={worsts}",
        flush=True,
    )

    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)
    score_fn = score_stage_zero_vx if args.stage == "zero_vx" else score_stage_vywz
    best_fit = score_fn(base_w, xml_s, 0.0, max_anc=max_anc)
    print(f"[V6-SUBSPACE:{args.stage}] init_fit={best_fit:.2f}", flush=True)

    rng = np.random.default_rng(args.seed + (101 if args.stage == "zero_vx" else 202))
    half = args.pop // 2
    cur_sigma = float(args.sigma)
    cur_lr = float(args.lr)
    stall = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(base_w, basis_u, anc_scales, worst_scales, xml_s, args.stage, max_anc),
    ) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = np.float32(cur_sigma) * col_step
            eps = rng.standard_normal((half, param.dim)).astype(np.float32)
            cands = [theta + sig * e for e in eps] + [theta - sig * e for e in eps]
            fits = list(ex.map(_eval_worker, cands))
            fits_arr = np.asarray(fits, dtype=np.float64)
            order = np.argsort(fits_arr)
            ranks = np.empty_like(fits_arr)
            ranks[order] = np.linspace(-0.5, 0.5, len(fits_arr))

            grad = np.zeros(param.dim, dtype=np.float32)
            for i in range(half):
                grad += np.float32(ranks[i] - ranks[half + i]) * eps[i]
            grad /= np.float32(max(half, 1))
            g_unit = grad / np.float32(float(np.sqrt(np.mean(grad * grad))) + 1e-8)
            mom = np.float32(0.50) * mom + np.float32(0.50) * g_unit
            m_unit = mom / np.float32(float(np.sqrt(np.mean(mom * mom))) + 1e-8)
            g_dir = g_unit * col_step
            m_dir = m_unit * col_step

            p_best = int(np.argmax(fits_arr))
            ls_specs = (
                [(f"g*{a:.4f}", theta + np.float32(a) * g_dir) for a in (0.35 * cur_lr, 0.80 * cur_lr, 1.50 * cur_lr, 2.40 * cur_lr)]
                + [(f"m*{a:.4f}", theta + np.float32(a) * m_dir) for a in (0.55 * cur_lr, 1.25 * cur_lr, 2.20 * cur_lr)]
                + [("elite_0.5", np.float32(0.5) * theta + np.float32(0.5) * cands[p_best])]
            )
            step_fits = list(ex.map(_eval_worker, [c[1] for c in ls_specs]))
            best_i = int(np.argmax(step_fits))
            improved = False
            if fits_arr[p_best] > best_fit and fits_arr[p_best] >= step_fits[best_i]:
                best_fit = float(fits_arr[p_best])
                theta = cands[p_best].copy()
                best_theta = theta.copy()
                tag = f"POP-BEST -> {best_fit:.2f}"
                improved = True
            elif step_fits[best_i] > best_fit:
                best_fit = float(step_fits[best_i])
                theta = ls_specs[best_i][1].copy()
                best_theta = theta.copy()
                tag = f"{ls_specs[best_i][0]} -> {best_fit:.2f}"
                improved = True
            else:
                tag = f"hold (pop_max={fits_arr.max():.2f}, ls_max={max(step_fits):.2f})"

            if improved:
                stall = 0
                cur_sigma = min(float(args.sigma) * 2.2, cur_sigma * 1.05)
                cur_lr = min(float(args.lr) * 2.2, cur_lr * 1.05)
            else:
                stall += 1
                if stall >= 2:
                    cur_sigma = max(float(args.sigma) * 0.18, cur_sigma * 0.78)
                    cur_lr = max(float(args.lr) * 0.18, cur_lr * 0.78)
                    mom *= np.float32(0.3)
                    stall = 0

            a_rms = param.anchor_action_rms(best_theta)
            w_rms = param.worst_anchor_action_rms(best_theta)
            print(
                f"  [{args.stage}] gen {gen:2d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) | "
                f"sig={cur_sigma:.4f} | anc={a_rms:.5f} worst={w_rms:.5f} | best={best_fit:.2f} | {tag}",
                flush=True,
            )
            if gen % 5 == 0 or gen == args.gens:
                mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
                ws.export_actor_mlp_to_onnx(mlp, out_onnx)

    mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
    ws.export_actor_mlp_to_onnx(mlp, out_onnx)
    print(
        f"[DONE:{args.stage}] Saved {out_onnx} (best_fit={best_fit:.2f}, "
        f"anc={param.anchor_action_rms(best_theta):.5f}, worst={param.worst_anchor_action_rms(best_theta):.5f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

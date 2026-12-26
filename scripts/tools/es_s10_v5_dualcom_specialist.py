#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V5 Dedicated Specialist 1000 Hz MuJoCo Rank-NES Calibrator (s10 / com0 / stopzero).

Trains three conflict-free pure 7-node [57->512->256->128->16] ELU MLP teachers directly in
1000 Hz MuJoCo before V5 Multi-CoM Closed-Loop DAgger consolidation:
  1. --mode s10      : Official S10.xml (+5.73 cm CoM_y) lateral/yaw specialist targeting:
                       - Clean vy/wz +/-0.05 precision (|dyaw| <= 1.0 deg, sweet-spot lift
                         p75 in [38, 54] mm, low heating <= 210 / 195 Nm^2, scrub <= 12.5%).
                       - Eliminating normal-speed longitudinal drift on nominal_vy_040 (|vx| -> 0)
                         and nominal_wz_050 (|vx| -> 0).
                       - High condim=6 Stress36 pass rate (>= 33/36) and strict monotonic sweeps.
  2. --mode com0     : Dedicated symmetric physical chassis (COM_y = 0.0 m) specialist targeting
                       5/5 COM_y=0.0 pass, zero backward drift on vy=0.40/wz=0.50, and condim=6
                       rubber-floor robustness without destructive sagittal phase averaging.
  3. --mode stopzero : Dual-CoM zero-hold & post-release brake oracle trained directly on
                       stepping -> zero handoff transients (air=0.00, |vx| < 0.003 m/s,
                       |dyaw| < 1.5 deg, tau2 <= 55 Nm^2 on BOTH COM_y=+5.73 cm and 0.0 cm).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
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

import eval_s10_bounty1_mujoco as b1
import eval_s10_v4_master_gate as v4g
import es_s10_v3_airborne_specialist as es3
import es_s10_v4_optimal_specialist as es4
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


class V5SpecialistParam:
    """Compact 5,136-D subspace: gravity+cmd input columns W0[:, 3:9] + output head W3, b3."""

    def __init__(
        self,
        base_weights: list[tuple[np.ndarray, np.ndarray]],
        mode: str = "s10",
    ) -> None:
        self.base_weights = [(w.copy(), b.copy()) for w, b in base_weights]
        self.mode = mode
        h0 = int(base_weights[0][0].shape[0])
        h3_out, h3_in = base_weights[3][0].shape
        self.h0 = h0
        self.h3_out = int(h3_out)
        self.h3_in = int(h3_in)
        if mode == "stopzero":
            # W0[:, 3:6] (gravity) + W0[:, 37:41] (wheel vel) + W3 + b3
            self.n_grav = h0 * 3
            self.n_wvel = h0 * 4
            self.n_cmd = 0
            self.n_w3 = self.h3_out * self.h3_in
            self.n_b3 = self.h3_out
            self.dim = self.n_grav + self.n_wvel + self.n_w3 + self.n_b3
        else:
            # W0[:, 3:6] (gravity) + W0[:, 6:9] (cmd) + W3 + b3
            self.n_grav = h0 * 3
            self.n_wvel = 0
            self.n_cmd = h0 * 3
            self.n_w3 = self.h3_out * self.h3_in
            self.n_b3 = self.h3_out
            self.dim = self.n_grav + self.n_cmd + self.n_w3 + self.n_b3

    def apply_delta(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        w = [(wi.copy(), bi.copy()) for wi, bi in self.base_weights]
        idx = 0
        # Balanced preconditioning matched to input feature magnitudes (gravity~1.0, cmd~0.05..0.50)
        dg = theta[idx : idx + self.n_grav].reshape(self.h0, 3) * np.float32(1.5)
        w[0][0][:, 3:6] += dg
        idx += self.n_grav
        if self.n_wvel > 0:
            dwv = theta[idx : idx + self.n_wvel].reshape(self.h0, 4) * np.float32(3.0)
            w[0][0][:, 37:41] += dwv
            idx += self.n_wvel
        if self.n_cmd > 0:
            dc = theta[idx : idx + self.n_cmd].reshape(self.h0, 3) * np.float32(8.0)
            if self.mode == "s10":
                # Keep cmd_vx column untouched on s10 lateral/yaw specialist
                dc[:, 0] = 0.0
            w[0][0][:, 6:9] += dc
            idx += self.n_cmd
        dw3 = theta[idx : idx + self.n_w3].reshape(self.h3_out, self.h3_in)
        w[3][0][:] += dw3
        idx += self.n_w3
        db3 = theta[idx : idx + self.n_b3]
        w[3][1][:] += db3
        return w


def run_stop_handoff_trial(
    step_weights: list[tuple[np.ndarray, np.ndarray]],
    stop_weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    step_cmd: tuple[float, float, float],
    step_s: float = 3.6,
    stop_s: float = 4.2,
    settle_ignore_s: float = 0.8,
    com_y_zero: bool = False,
) -> dict[str, Any]:
    """Run stepping with step_weights, then release to (0,0,0) under stop_weights and score clean stop."""
    model, data, wheel_bids, wheel_gids = es4._get_v4_model_bundle(xml_path, 3, 1.0, False, 0.0, 0.0, com_y_zero)
    mujoco.mj_resetData(model, data)
    q0, v0 = es3._get_standup_end_state(xml_path)
    data.qpos[:] = q0
    data.qvel[:] = v0
    mujoco.mj_forward(model, data)

    kp_cmd = b1.KP_DEFAULT.copy()
    kd_cmd = b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)
    last_action = np.zeros(16, dtype=np.float32)
    run_cnt = 0

    def step_1ms() -> np.ndarray:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        return tau.astype(np.float64)

    def rl_tick(w_cur: list[tuple[np.ndarray, np.ndarray]], cvec: np.ndarray) -> float:
        nonlocal run_cnt, last_action
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = data.sensordata[7:10].astype(np.float32) * 0.25
        obs[3:6] = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        obs[6:9] = cvec
        jp = data.qpos[7:23].astype(np.float32)[b1.ROBOT2POLICY_IDX].copy()
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY
        obs[9:25] = jp
        obs[25:41] = data.qvel[6:22].astype(np.float32)[b1.ROBOT2POLICY_IDX] * 0.05
        obs[41:57] = last_action
        raw_act = d2.forward_numpy_mlp(w_cur, obs)
        last_action = raw_act.copy()
        if run_cnt < 150:
            ratio = run_cnt / 150.0
            eff = raw_act * ratio
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * ratio)
            kd_cmd[:] = b1.KD_DEFAULT * 1.5
        else:
            eff = raw_act
            kp_cmd[:] = b1.KP_DEFAULT
            kd_cmd[:] = b1.KD_DEFAULT
        ar = eff[b1.POLICY2ROBOT_IDX]
        pos_cmd[:] = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        vel_cmd[:] = 0.0
        for wi in (3, 7, 11, 15):
            pos_cmd[wi] = 0.0
            vel_cmd[wi] = ar[wi] * 5.0
        run_cnt += 1
        t2s = 0.0
        for _ in range(20):
            tau = step_1ms()
            t2s += float(np.sum(tau * tau))
        return t2s / 20.0

    z0 = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        rl_tick(stop_weights, z0)

    cv = np.array(step_cmd, dtype=np.float32)
    for _ in range(int(round(step_s / 0.02))):
        rl_tick(step_weights, cv)
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.17:
            return {"survived": False}

    # Release to zero under stop_weights
    n_stop = int(round(stop_s / 0.02))
    ign = int(round(settle_ignore_s / 0.02))
    vx_l, vy_l, wz_l, air_l, t2_l = [], [], [], [], []
    p_ref = None
    yaw_ref = 0.0
    prev_yaw = 0.0
    unwrapped = 0.0
    for tk in range(n_stop):
        t2 = rl_tick(stop_weights, z0)
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.17:
            return {"survived": False}
        if tk == ign:
            p_ref = data.qpos[:2].copy()
            yaw_ref = float(rpy[2])
            prev_yaw = yaw_ref
            unwrapped = yaw_ref
        if tk >= ign:
            dy = float(rpy[2]) - prev_yaw
            while dy > math.pi:
                dy -= 2.0 * math.pi
            while dy < -math.pi:
                dy += 2.0 * math.pi
            unwrapped += dy
            prev_yaw = float(rpy[2])
            rot_m = b1.rpy_to_rotmat(rpy)
            vb = rot_m.T @ data.qvel[:3]
            vx_l.append(float(vb[0]))
            vy_l.append(float(vb[1]))
            wz_l.append(float(data.sensordata[9]))
            t2_l.append(t2)
            in_c = [
                any(data.contact[ci].geom1 in wheel_gids[wi] or data.contact[ci].geom2 in wheel_gids[wi] for ci in range(data.ncon))
                for wi in range(4)
            ]
            air_l.append(sum(not x for x in in_c) / 4.0)

    drift = float(np.linalg.norm(data.qpos[:2] - p_ref)) if p_ref is not None else 0.0
    return {
        "survived": True,
        "vx": float(np.mean(vx_l)),
        "vy": float(np.mean(vy_l)),
        "wz": float(np.mean(wz_l)),
        "drift": drift,
        "dyaw": math.degrees(unwrapped - yaw_ref),
        "air": float(np.mean(air_l)),
        "tau2": float(np.mean(t2_l)),
    }


def _score_vy_trial(r: dict[str, Any], cmd_y: float, is_clean: bool, is_com0: bool, is_stress: bool) -> float:
    if not r["survived"]:
        return -85.0
    err_v = abs(r["vy"] - cmd_y)
    err_x = abs(r["vx"])
    err_dx = abs(r["dx"])
    err_yaw = abs(r["dyaw"])
    min_p75, max_p75 = min(r["p75"]), max(r["p75"])
    min_hz = min(r["hz"])
    is_nominal = abs(cmd_y) >= 0.30

    if is_nominal:
        # Strongly eliminate backward vx drift on nominal_vy_040!
        s = (
            -120.0 * err_v
            - 320.0 * err_x
            - 95.0 * err_dx
            - 2.2 * err_yaw
            - 4.5 * max(0.0, r["roll"] - 1.4)
            - 0.12 * max(0.0, r["tau2"] - 620.0)
        )
        if err_v <= 0.04 and err_x <= 0.035 and err_dx <= 0.22:
            s += 45.0
        return s

    s = (
        -220.0 * err_v
        - 75.0 * err_x
        - 40.0 * err_dx
        - (2.6 * err_yaw + 6.5 * max(0.0, err_yaw - 1.6) if (is_clean or is_com0) else 2.2 * err_yaw + 3.5 * max(0.0, err_yaw - 4.5))
        - 2.0 * max(0.0, r["roll"] - 1.2)
        - 6.5 * max(0.0, r["scrub"] - 11.0)
    )
    # Sweet-spot 4-wheel airborne clearance [36, 54] mm: natural gait + zero rubber drag!
    clr_lo = 34.0 if abs(cmd_y) >= 0.045 else 18.0
    if min_p75 < clr_lo:
        s -= 2.0 * (clr_lo - min_p75)
    if abs(cmd_y) <= 0.07 and max_p75 > 55.0:
        s -= 0.75 * (max_p75 - 55.0)
    if min_hz < 1.35:
        s -= 4.0 * (1.35 - min_hz)
    # Low-speed thermal compression target <= 210 Nm^2
    if abs(cmd_y) <= 0.08:
        s -= (0.30 if (is_clean or is_com0) else 0.08) * min(800.0, max(0.0, r["tau2"] - 190.0))
        s -= 5.0 * min(8.0, max(0.0, r["max_j_rms"] - 5.5))

    signed_v = (1.0 if cmd_y > 0 else -1.0) * r["vy"]
    if abs(abs(cmd_y) - 0.05) < 1e-4:
        if is_com0:
            if 0.043 <= signed_v <= 0.057 and err_yaw <= 3.5 and err_dx <= 0.065 and min_p75 >= 30.0:
                s += 55.0
        elif is_stress:
            if 0.039 <= signed_v <= 0.061 and err_yaw <= 5.5 and min_p75 >= 28.0:
                s += 32.0
        else:
            if 0.046 <= signed_v <= 0.054 and err_yaw <= 1.8 and min_p75 >= 33.0 and max_p75 <= 58.0:
                s += 38.0
                if r["tau2"] <= 220.0 and r["scrub"] <= 13.0:
                    s += 22.0
    return s


def _score_wz_trial(r: dict[str, Any], cmd_z: float, is_clean: bool, is_com0: bool, is_stress: bool) -> float:
    if not r["survived"]:
        return -85.0
    err_w = abs(r["wz"] - cmd_z)
    err_x = abs(r["vx"])
    drift = math.hypot(r["dx"], r["dy"])
    min_p75, max_p75 = min(r["p75"]), max(r["p75"])
    is_nominal = abs(cmd_z) >= 0.30

    if is_nominal:
        # Strongly eliminate backward vx circling on nominal_wz_050!
        s = (
            -115.0 * err_w
            - 260.0 * err_x
            - 110.0 * drift
            - 3.0 * max(0.0, r["roll"] - 1.5)
            - 0.10 * max(0.0, r["tau2"] - 420.0)
        )
        if err_w <= 0.06 and err_x <= 0.045 and drift <= 0.20:
            s += 45.0
        return s

    s = (
        -215.0 * err_w
        - 130.0 * drift
        - 220.0 * max(0.0, drift - 0.048)
        - 1.8 * max(0.0, r["roll"] - 1.3)
    )
    clr_lo = 26.0 if abs(cmd_z) >= 0.045 else 14.0
    if min_p75 < clr_lo:
        s -= 1.2 * (clr_lo - min_p75)
    if abs(cmd_z) <= 0.07 and max_p75 > 52.0:
        s -= 0.55 * (max_p75 - 52.0)
    if abs(cmd_z) <= 0.08:
        s -= (0.32 if (is_clean or is_com0) else 0.08) * min(800.0, max(0.0, r["tau2"] - 180.0))
        s -= 5.0 * min(8.0, max(0.0, r["max_j_rms"] - 5.2))

    signed_w = (1.0 if cmd_z > 0 else -1.0) * r["wz"]
    if abs(abs(cmd_z) - 0.05) < 1e-4:
        if is_com0:
            if 0.043 <= signed_w <= 0.057 and drift <= 0.070 and min_p75 >= 22.0:
                s += 55.0
        elif is_stress:
            if 0.039 <= signed_w <= 0.061 and drift <= 0.095 and min_p75 >= 20.0:
                s += 32.0
        else:
            if 0.046 <= signed_w <= 0.054 and drift <= 0.055 and min_p75 >= 24.0:
                s += 38.0
                if r["tau2"] <= 200.0:
                    s += 18.0
    return s


def score_v5_s10(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0
    # Clean S10.xml (+5.73 cm) +/-0.05
    r_yp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=3.6, steady_skip_s=1.2)
    r_ym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=3.6, steady_skip_s=1.2)
    r_zp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=3.6, steady_skip_s=1.2)
    r_zm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=3.6, steady_skip_s=1.2)
    total += 3.0 * _score_vy_trial(r_yp, +0.05, True, False, False)
    total += 3.0 * _score_vy_trial(r_ym, -0.05, True, False, False)
    total += 2.8 * _score_wz_trial(r_zp, +0.05, True, False, False)
    total += 2.8 * _score_wz_trial(r_zm, -0.05, True, False, False)

    # Normal-speed zero-backward-drift anchors + monotonic sweeps
    r_y025 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.025, 0.0), duration_s=3.2, steady_skip_s=1.0)
    r_y15 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.15, 0.0), duration_s=3.2, steady_skip_s=1.0)
    r_y40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.40, 0.0), duration_s=3.6, steady_skip_s=1.0)
    r_ym40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.40, 0.0), duration_s=3.6, steady_skip_s=1.0)
    total += 1.0 * _score_vy_trial(r_y025, +0.025, True, False, False)
    total += 0.9 * _score_vy_trial(r_y15, +0.15, True, False, False)
    total += 2.6 * _score_vy_trial(r_y40, +0.40, True, False, False)
    total += 2.2 * _score_vy_trial(r_ym40, -0.40, True, False, False)
    if not (0.015 < r_y025["vy"] < r_yp["vy"] < r_y15["vy"] < r_y40["vy"]):
        total -= 120.0

    r_z03 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.03), duration_s=3.2, steady_skip_s=1.0)
    r_z25 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.25), duration_s=3.2, steady_skip_s=1.0)
    r_z50 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.50), duration_s=3.6, steady_skip_s=1.0)
    r_zm50 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.50), duration_s=3.6, steady_skip_s=1.0)
    total += 1.1 * _score_wz_trial(r_z03, +0.03, True, False, False)
    total += 1.0 * _score_wz_trial(r_z25, +0.25, True, False, False)
    total += 2.6 * _score_wz_trial(r_z50, +0.50, True, False, False)
    total += 2.0 * _score_wz_trial(r_zm50, -0.50, True, False, False)
    if not (0.018 < r_z03["wz"] < r_zp["wz"] < r_z25["wz"] < r_z50["wz"]):
        total -= 120.0

    # Key Stress36 condim=6 scenarios (extra weight on V4's 8 misses!)
    vy_stress = [
        (+0.05, 2.2, dict(condim=6, mu=0.4)),
        (-0.05, 2.2, dict(condim=6, mu=1.4, soft_mat=True)),
        (-0.05, 2.4, dict(condim=6, mu=1.2, payload_kg=3.0)),
        (+0.05, 1.5, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (-0.05, 1.5, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, 1.8, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, 1.8, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cy, wt, kw in vy_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, cy, 0.0), duration_s=3.6, steady_skip_s=1.2, **kw)
        total += wt * _score_vy_trial(r, cy, False, False, True)

    wz_stress = [
        (+0.05, 2.0, dict(condim=6, mu=1.8)),
        (-0.05, 2.2, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, 1.8, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, 2.4, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, 2.2, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, 2.4, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cz, wt, kw in wz_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, cz), duration_s=3.6, steady_skip_s=1.2, **kw)
        total += wt * _score_wz_trial(r, cz, False, False, True)

    return float(total)


def score_v5_com0(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0
    # Zero hold on symmetric chassis COM_y = 0.0
    r0 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.0), duration_s=3.6, steady_skip_s=0.8, com_y_zero=True)
    if not r0["survived"]:
        return -500.0
    d0 = math.hypot(r0["dx"], r0["dy"])
    s0 = -200.0 * abs(r0["vx"]) - 150.0 * abs(r0["vy"]) - 180.0 * d0 - 4.0 * abs(r0["dyaw"]) - 0.30 * max(0.0, r0["tau2"] - 55.0)
    if max(r0["p75"]) > 1.0:
        s0 -= 30.0 * max(r0["p75"])
    if d0 <= 0.035 and abs(r0["dyaw"]) <= 1.8 and max(r0["p75"]) < 1.0 and r0["tau2"] <= 70.0:
        s0 += 80.0
    total += 2.5 * s0

    # Clean COM_y = 0.0 +/-0.05 vy & wz
    r_yp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=3.8, steady_skip_s=1.2, com_y_zero=True)
    r_ym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=3.8, steady_skip_s=1.2, com_y_zero=True)
    r_zp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=3.8, steady_skip_s=1.2, com_y_zero=True)
    r_zm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=3.8, steady_skip_s=1.2, com_y_zero=True)
    total += 3.6 * _score_vy_trial(r_yp, +0.05, False, True, False)
    total += 3.6 * _score_vy_trial(r_ym, -0.05, False, True, False)
    total += 3.2 * _score_wz_trial(r_zp, +0.05, False, True, False)
    total += 3.2 * _score_wz_trial(r_zm, -0.05, False, True, False)

    # Normal-speed COM_y=0.0 zero backward drift + sweep anchors
    r_y025 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.025, 0.0), duration_s=3.2, steady_skip_s=1.0, com_y_zero=True)
    r_y40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.40, 0.0), duration_s=3.6, steady_skip_s=1.0, com_y_zero=True)
    r_ym40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.40, 0.0), duration_s=3.6, steady_skip_s=1.0, com_y_zero=True)
    r_z03 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.03), duration_s=3.2, steady_skip_s=1.0, com_y_zero=True)
    r_z50 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.50), duration_s=3.6, steady_skip_s=1.0, com_y_zero=True)
    total += 1.0 * _score_vy_trial(r_y025, +0.025, False, True, False)
    total += 2.2 * _score_vy_trial(r_y40, +0.40, False, True, False)
    total += 1.8 * _score_vy_trial(r_ym40, -0.40, False, True, False)
    total += 1.0 * _score_wz_trial(r_z03, +0.03, False, True, False)
    total += 2.2 * _score_wz_trial(r_z50, +0.50, False, True, False)

    # Real rubber floor + delay on symmetric COM_y=0.0 chassis!
    for cy in (+0.05, -0.05):
        r = es4.run_v4_fast_trial(
            weights, xml_path, (0.0, cy, 0.0), duration_s=3.6, steady_skip_s=1.2,
            condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5, com_y_zero=True
        )
        total += 1.8 * _score_vy_trial(r, cy, False, False, True)
    for cz in (+0.05, -0.05):
        r = es4.run_v4_fast_trial(
            weights, xml_path, (0.0, 0.0, cz), duration_s=3.6, steady_skip_s=1.2,
            condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5, com_y_zero=True
        )
        total += 1.6 * _score_wz_trial(r, cz, False, False, True)
    return float(total)


def score_v5_stopzero(
    weights: list[tuple[np.ndarray, np.ndarray]],
    step_weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
) -> float:
    total = 0.0
    # Static zero-hold under BOTH COM_y = +5.73 cm and COM_y = 0.0 cm (full_fsm + fast_spawn)
    for com0 in (False, True):
        for smode in ("full_fsm", "fast_spawn"):
            r0 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.0), duration_s=4.0, steady_skip_s=0.8, standup_mode=smode, com_y_zero=com0)
            if not r0["survived"]:
                return -600.0
            d0 = math.hypot(r0["dx"], r0["dy"])
            s0 = (
                -260.0 * abs(r0["vx"])
                - 180.0 * abs(r0["vy"])
                - 240.0 * d0
                - 5.0 * abs(r0["dyaw"])
                - 0.35 * max(0.0, r0["tau2"] - 50.0)
                - 40.0 * max(r0["p75"])
            )
            if d0 <= 0.015 and abs(r0["dyaw"]) <= 1.2 and max(r0["p75"]) < 0.5 and r0["tau2"] <= 62.0:
                s0 += 60.0
            total += (2.2 if smode == "full_fsm" else 1.4) * s0

    # Stepping -> release-to-zero handoff on BOTH CoMs across vy+/-0.05 & wz+/-0.05!
    for com0 in (False, True):
        for scmd in ((0.0, +0.05, 0.0), (0.0, -0.05, 0.0), (0.0, 0.0, +0.05), (0.0, 0.0, -0.05)):
            rh = run_stop_handoff_trial(step_weights, weights, xml_path, scmd, step_s=2.8, stop_s=3.2, settle_ignore_s=0.7, com_y_zero=com0)
            if not rh["survived"]:
                total -= 250.0
                continue
            sh = (
                -180.0 * rh["air"]
                - 260.0 * abs(rh["vx"])
                - 200.0 * abs(rh["vy"])
                - 150.0 * abs(rh["wz"])
                - 160.0 * rh["drift"]
                - 8.0 * abs(rh["dyaw"])
                - 15.0 * max(0.0, abs(rh["dyaw"]) - 2.0)
                - 0.50 * max(0.0, rh["tau2"] - 58.0)
            )
            if (
                rh["air"] <= 0.02
                and abs(rh["vx"]) <= 0.005
                and abs(rh["vy"]) <= 0.004
                and abs(rh["wz"]) <= 0.003
                and abs(rh["dyaw"]) <= 2.2
                and rh["drift"] <= 0.030
                and rh["tau2"] <= 72.0
            ):
                sh += 65.0
            total += (2.4 if not com0 else 1.8) * sh
    return float(total)


_G_PARAM: V5SpecialistParam | None = None
_G_BASE_W: list[tuple[np.ndarray, np.ndarray]] | None = None
_G_XML: str = ""
_G_MODE: str = "s10"


def _init_worker(base_weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, mode: str) -> None:
    global _G_PARAM, _G_BASE_W, _G_XML, _G_MODE
    _G_BASE_W = base_weights
    _G_MODE = mode
    _G_PARAM = V5SpecialistParam(base_weights, mode=mode)
    _G_XML = xml_path


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None and _G_BASE_W is not None
    w = _G_PARAM.apply_delta(theta)
    if _G_MODE == "s10":
        return score_v5_s10(w, _G_XML)
    if _G_MODE == "com0":
        return score_v5_com0(w, _G_XML)
    return score_v5_stopzero(w, _G_BASE_W, _G_XML)


def main() -> None:
    ap = argparse.ArgumentParser(description="V5 Dedicated Specialist Rank-NES Calibrator (s10 / com0 / stopzero).")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--mode", choices=["s10", "com0", "stopzero"], required=True)
    ap.add_argument("--gens", type=int, default=35)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=0.0040)
    ap.add_argument("--lr", type=float, default=0.0035)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    out_onnx = Path(args.out_onnx).resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())
    base_w = d2.extract_numpy_weights_from_onnx(args.seed_onnx)
    param = V5SpecialistParam(base_w, mode=args.mode)

    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)

    if args.mode == "s10":
        best_fit = score_v5_s10(base_w, xml_s)
    elif args.mode == "com0":
        best_fit = score_v5_com0(base_w, xml_s)
    else:
        best_fit = score_v5_stopzero(base_w, base_w, xml_s)

    print(
        f"[V5-SPEC:{args.mode}] seed={Path(args.seed_onnx).name} dim={param.dim} workers={args.workers} init_fit={best_fit:.2f}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    half = args.pop // 2
    sigma_cur = float(args.sigma)
    lr_cur = float(args.lr)

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(base_w, xml_s, args.mode)
    ) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = np.float32(sigma_cur)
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
            mom = np.float32(0.55) * mom + np.float32(0.45) * g_unit
            m_unit = mom / np.float32(float(np.sqrt(np.mean(mom * mom))) + 1e-8)

            p_best = int(np.argmax(fits_arr))
            ls_specs = [
                (f"g*{a:.4f}", theta + np.float32(a) * g_unit) for a in (0.25 * lr_cur, 0.65 * lr_cur, 1.30 * lr_cur, 2.20 * lr_cur)
            ] + [
                (f"m*{a:.4f}", theta + np.float32(a) * m_unit) for a in (0.40 * lr_cur, 1.00 * lr_cur, 1.90 * lr_cur)
            ] + [("elite_0.5", np.float32(0.5) * theta + np.float32(0.5) * cands[p_best])]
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

            # Adaptive step-size control so Rank-NES never stalls on too-large perturbations
            if improved:
                sigma_cur = min(float(args.sigma) * 1.4, sigma_cur * 1.04)
                lr_cur = min(float(args.lr) * 1.4, lr_cur * 1.04)
            else:
                sigma_cur = max(float(args.sigma) * 0.22, sigma_cur * 0.84)
                lr_cur = max(float(args.lr) * 0.22, lr_cur * 0.86)

            print(
                f"  [{args.mode}] gen {gen:2d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) sig={sigma_cur:.4f} | best={best_fit:.2f} | {tag}",
                flush=True,
            )
            if gen % 10 == 0 or gen == args.gens:
                mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
                ws.export_actor_mlp_to_onnx(mlp, out_onnx)

    mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
    ws.export_actor_mlp_to_onnx(mlp, out_onnx)
    print(f"[DONE:{args.mode}] Saved {out_onnx} (best_fit={best_fit:.2f})", flush=True)


if __name__ == "__main__":
    main()

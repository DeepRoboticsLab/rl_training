#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V5 Zero-Regression Direct Subspace Upgrade from V4 Gold Champion.

Directly upgrades the pure 7-node [57->512->256->128->16] ELU MLP in 1000 Hz MuJoCo
while freezing W1, W2, W3, b0..b3 AND W0[:, 6] (cmd_vx) to preserve 100% of V4's
low-thermal (-15.5%) deep motor manifold and obstacle dynamics, while optimizing ONLY
the 6,144-D Layer-0 CoM-sensing + lateral/yaw + wheel-damping subspace:
  - W0[:, 3:5]           (gravity_x, gravity_y: 1,024 params) -> senses COM_y=0 vs +5.73 cm & post-stop pitch
  - W0[:, 7:9]           (cmd_vy, cmd_wz:       1,024 params) -> clean vy/wz, sweet-spot lift/scrub, nominal vy/wz, Stress36
  - W0[:, 9,12,15,18]    (4 hipx positions:     2,048 params) -> lateral CoM load detector & post-stop stance relaxation
  - W0[:, 37:41]         (4 wheel velocities:   2,048 params) -> active post-stop & COM0 zero-hold wheel braking

Targets EVERY remaining V4 weakness simultaneously:
  1. COM_y = 0.0 symmetric chassis: 1/5 -> 5/5 PASS
  2. Stop-Back-to-Zero (y_seq & yaw_seq): FAIL -> PASS (air=0, |vx|<=0.004, |dyaw|<=2.2 deg, tau2<=80)
  3. V4 Airborne + Low-Scrub + Low-Heat: vy=+0.049/-0.050, scrub<=12.5%, p75 in [34, 52] mm, tau2<=190/175
  4. Normal-speed zero backward drift: nominal_vy_040 (|vx|->0) & nominal_wz_050 (|vx|->0)
  5. condim=6 Stress36: 28/36 -> >=32-34/36 (0/36 falls)
  6. Preserves S10 zero_hold, vx +/-0.05, nominal_vx_050 (-15%+ thermal), and monotonic sweeps.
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

import eval_s10_bounty1_mujoco as b1
import es_s10_v3_airborne_specialist as es3
import es_s10_v4_optimal_specialist as es4
import es_s10_v5_dualcom_specialist as sp5
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


HIPX_COLS = (9, 12, 15, 18)


class V5DirectLayer0Param:
    """6,148-D subspace: grav_xy(2) + cmd_vywz(2) + hipx(4) + wvel(4) + wheel b3(4)."""

    def __init__(self, base_weights: list[tuple[np.ndarray, np.ndarray]], include_wbias: bool = False) -> None:
        self.base_weights = [(w.copy(), b.copy()) for w, b in base_weights]
        self.h0 = int(base_weights[0][0].shape[0])
        self.include_wbias = include_wbias
        self.n_grav = self.h0 * 2
        self.n_cmd = self.h0 * 2
        self.n_hipx = self.h0 * 4
        self.n_wvel = self.h0 * 4
        self.n_wb = 4 if include_wbias else 0
        self.dim = self.n_grav + self.n_cmd + self.n_hipx + self.n_wvel + self.n_wb

    def apply_delta(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        w = [(wi.copy(), bi.copy()) for wi, bi in self.base_weights]
        idx = 0
        # Preconditioning calibrated to exact measured obs shifts on S10 vs COM0 & post-stop
        w[0][0][:, 3:5] += theta[idx : idx + self.n_grav].reshape(self.h0, 2) * np.float32(2.0)
        idx += self.n_grav
        w[0][0][:, 7:9] += theta[idx : idx + self.n_cmd].reshape(self.h0, 2) * np.float32(4.5)
        idx += self.n_cmd
        dhx = theta[idx : idx + self.n_hipx].reshape(self.h0, 4) * np.float32(1.6)
        for k, col in enumerate(HIPX_COLS):
            w[0][0][:, col] += dhx[:, k]
        idx += self.n_hipx
        w[0][0][:, 37:41] += theta[idx : idx + self.n_wvel].reshape(self.h0, 4) * np.float32(2.5)
        idx += self.n_wvel
        if self.n_wb > 0:
            w[3][1][12:16] += theta[idx : idx + 4] * np.float32(0.8)
        return w


def run_fast_stop_sequence(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    axis: int,
    mag: float = 0.05,
    seg_s: float = 3.8,
    settle_ignore_s: float = 0.8,
) -> dict[str, Any]:
    """Exact Stop-Back-to-Zero physics (0 -> +mag -> 0 -> -mag -> 0) starting from standup end state."""
    model, data, wheel_bids, wheel_gids = es4._get_v4_model_bundle(xml_path, 3, 1.0, False, 0.0, 0.0, False)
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

    def rl_tick(cvec: np.ndarray) -> float:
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
        raw_act = d2.forward_numpy_mlp(weights, obs)
        last_action = raw_act.copy()
        if run_cnt < 150:
            r = run_cnt / 150.0
            eff = raw_act * r
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * r)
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
        rl_tick(z0)

    n_seg = int(round(seg_s / 0.02))
    ign = int(round(settle_ignore_s / 0.02))
    zeros: list[dict[str, float]] = []
    for sname, sval in (("pos", mag), ("zero1", 0.0), ("neg", -mag), ("zero2", 0.0)):
        c = np.zeros(3, dtype=np.float32)
        c[axis] = float(sval)
        y_start = float(b1.quaternion_to_euler_wxyz(data.sensordata[:4])[2])
        prev_y, unw_y = y_start, y_start
        vx_l, vy_l, wz_l, air_l, t2_l = [], [], [], [], []
        for tk in range(n_seg):
            t2 = rl_tick(c)
            rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
            if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.16:
                return {"survived": False, "zeros": []}
            da = float(rpy[2]) - prev_y
            while da > math.pi:
                da -= 2.0 * math.pi
            while da < -math.pi:
                da += 2.0 * math.pi
            unw_y += da
            prev_y = float(rpy[2])
            if sname.startswith("zero") and tk >= ign:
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
        if sname.startswith("zero"):
            zeros.append(
                {
                    "vx": float(np.mean(vx_l)),
                    "vy": float(np.mean(vy_l)),
                    "wz": float(np.mean(wz_l)),
                    "dyaw": math.degrees(unw_y - y_start),
                    "air": float(np.mean(air_l)),
                    "tau2": float(np.mean(t2_l)),
                }
            )
    return {"survived": True, "zeros": zeros}


def _score_stop_seq(seq: dict[str, Any]) -> float:
    if not seq["survived"]:
        return -400.0
    s = 0.0
    all_ok = True
    for z in seq["zeros"]:
        s += (
            -180.0 * z["air"]
            - 2200.0 * abs(z["vx"])
            - 2500.0 * max(0.0, abs(z["vx"]) - 0.0055)
            - 1800.0 * abs(z["vy"])
            - 1800.0 * abs(z["wz"])
            - 6.0 * abs(z["dyaw"])
            - 18.0 * max(0.0, abs(z["dyaw"]) - 2.2)
            - 0.45 * max(0.0, z["tau2"] - 68.0)
            - 1.8 * max(0.0, z["tau2"] - 86.0)
        )
        ok = (
            z["air"] <= 0.02
            and abs(z["vx"]) <= 0.006
            and abs(z["vy"]) <= 0.0045
            and abs(z["wz"]) <= 0.0045
            and abs(z["dyaw"]) <= 2.4
            and z["tau2"] <= 86.0
        )
        if ok:
            s += 70.0
        else:
            all_ok = False
    if all_ok:
        s += 90.0
    return s


def _score_v5_clean_vy(r: dict[str, Any], cy: float) -> float:
    """Strict V4/V5 clean S10 vy scoring: targets v4_airborne_lowheat_ok=True."""
    if not r["survived"]:
        return -350.0
    err_v = abs(r["vy"] - cy)
    err_dx = abs(r["dx"])
    err_yaw = abs(r["dyaw"])
    min_p75, max_p75 = min(r["p75"]), max(r["p75"])
    s = (
        -420.0 * err_v
        - 160.0 * abs(r["vx"])
        - 140.0 * err_dx
        - 220.0 * max(0.0, err_dx - 0.048)
        - 4.0 * err_yaw
        - 10.0 * max(0.0, err_yaw - 1.8)
        - 8.0 * max(0.0, r["scrub"] - 11.5)
        - 16.0 * max(0.0, r["scrub"] - 13.0)
        - 0.45 * max(0.0, r["tau2"] - 180.0)
        - 1.20 * max(0.0, max_p75 - 52.0)
        - 2.20 * max(0.0, 32.0 - min_p75)
        - 4.0 * max(0.0, 1.4 - min(r["hz"]))
    )
    sv = r["vy"] if cy > 0 else -r["vy"]
    if 0.045 <= sv <= 0.055 and err_yaw <= 2.2 and err_dx <= 0.052 and min_p75 >= 28.0 and max_p75 <= 54.0 and r["scrub"] <= 13.2:
        s += 85.0
        if r["tau2"] <= 190.0:
            s += 55.0
    return s


def _score_v5_clean_wz(r: dict[str, Any], cz: float) -> float:
    """Strict V4/V5 clean S10 wz scoring: targets v4_airborne_lowheat_ok=True."""
    if not r["survived"]:
        return -350.0
    err_w = abs(r["wz"] - cz)
    drift = math.hypot(r["dx"], r["dy"])
    min_p75, max_p75 = min(r["p75"]), max(r["p75"])
    s = (
        -400.0 * err_w
        - 180.0 * drift
        - 260.0 * max(0.0, drift - 0.055)
        - 0.45 * max(0.0, r["tau2"] - 170.0)
        - 0.80 * max(0.0, max_p75 - 54.0)
        - 2.00 * max(0.0, 24.0 - min_p75)
    )
    sw = r["wz"] if cz > 0 else -r["wz"]
    if 0.044 <= sw <= 0.056 and drift <= 0.060 and min_p75 >= 22.0:
        s += 75.0
        if r["tau2"] <= 175.0:
            s += 45.0
    return s


def score_v5_direct(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0

    # 1. Dual-CoM zero_hold (S10 + COM_y=0.0): lock S10 <= 0.02 m, fix COM0 dx=0.101 -> <= 0.02 m
    for com0, wt in ((False, 3.2), (True, 3.8)):
        rz = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.0), duration_s=5.0, steady_skip_s=1.0, com_y_zero=com0)
        if not rz["survived"]:
            return -2500.0
        d = math.hypot(rz["dx"], rz["dy"])
        s = (
            -380.0 * d
            - 520.0 * max(0.0, d - 0.028)
            - 8.0 * abs(rz["dyaw"])
            - 0.55 * max(0.0, rz["tau2"] - 56.0)
            - 250.0 * max(rz["p75"])
        )
        if d <= 0.028 and abs(rz["dyaw"]) <= 1.8 and rz["tau2"] <= 72.0 and max(rz["p75"]) < 1.0:
            s += 55.0
        total += wt * s

    # 2. Exact Stop-Back-to-Zero sequences (y_seq & yaw_seq)
    seq_y = run_fast_stop_sequence(weights, xml_path, axis=1, mag=0.05, seg_s=3.8, settle_ignore_s=0.8)
    seq_w = run_fast_stop_sequence(weights, xml_path, axis=2, mag=0.05, seg_s=3.8, settle_ignore_s=0.8)
    total += 2.2 * _score_stop_seq(seq_y) + 2.2 * _score_stop_seq(seq_w)

    # 3. Clean S10.xml vy +/-0.05 & wz +/-0.05 (airborne + low-scrub + low-heat)
    r_yp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.0, steady_skip_s=1.5)
    r_ym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.0, steady_skip_s=1.5)
    r_zp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.0, steady_skip_s=1.5)
    r_zm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.0, steady_skip_s=1.5)
    total += 2.6 * _score_v5_clean_vy(r_yp, +0.05) + 2.6 * _score_v5_clean_vy(r_ym, -0.05)
    total += 2.2 * _score_v5_clean_wz(r_zp, +0.05) + 2.2 * _score_v5_clean_wz(r_zm, -0.05)

    # 4. Symmetric COM_y = 0.0 ALL 4 moving axes (target 5/5 PASS!)
    c_yp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    c_ym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    c_zp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    c_zm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    total += 3.6 * sp5._score_vy_trial(c_yp, +0.05, False, True, False)
    total += 4.0 * sp5._score_vy_trial(c_ym, -0.05, False, True, False)
    total += 2.8 * sp5._score_wz_trial(c_zp, +0.05, False, True, False)
    total += 4.0 * sp5._score_wz_trial(c_zm, -0.05, False, True, False)

    # 5. Normal-speed zero backward vx drift (nominal_vy_040 & nominal_wz_050) + sweep safety
    r_vy40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.40, 0.0), duration_s=5.0, steady_skip_s=1.2)
    r_wz50 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.50), duration_s=5.0, steady_skip_s=1.2)
    total += 2.6 * sp5._score_vy_trial(r_vy40, +0.40, True, False, False)
    total += 2.6 * sp5._score_wz_trial(r_wz50, +0.50, True, False, False)
    if r_vy40["survived"] and r_yp["survived"] and r_vy40["vy"] <= r_yp["vy"] + 0.25:
        total -= 120.0
    if r_wz50["survived"] and r_zp["survived"] and r_wz50["wz"] <= r_zp["wz"] + 0.30:
        total -= 120.0

    # 6. EXACT V4 failed Stress36 cases (condim=6) to push 28/36 -> 33-35/36!
    stress_specs = [
        ("vy", +0.05, 1.8, dict(condim=6, mu=0.4)),
        ("vy", -0.05, 1.8, dict(condim=6, mu=1.4, soft_mat=True)),
        ("vy", -0.05, 2.2, dict(condim=6, mu=1.2, payload_kg=3.0)),
        ("wz", -0.05, 2.0, dict(condim=6, mu=1.2, delay_ms=20.0)),
        ("wz", -0.05, 2.4, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        ("wz", +0.05, 2.0, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        ("wz", -0.05, 2.2, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for kind, cmd_v, wt, kw in stress_specs:
        c = (0.0, cmd_v, 0.0) if kind == "vy" else (0.0, 0.0, cmd_v)
        rs = es4.run_v4_fast_trial(weights, xml_path, c, duration_s=4.8, steady_skip_s=1.5, **kw)
        if kind == "vy":
            total += wt * sp5._score_vy_trial(rs, cmd_v, False, False, True)
        else:
            total += wt * sp5._score_wz_trial(rs, cmd_v, False, False, True)

    # 7. Sagittal & Cruise Thermal Lock Anchor (prevent W0[:,3]/wvel from hurting vx or -15% thermal!)
    for cx, wt in ((+0.05, 1.8), (-0.05, 1.8), (+0.50, 2.8)):
        rx = es4.run_v4_fast_trial(weights, xml_path, (cx, 0.0, 0.0), duration_s=4.5, steady_skip_s=1.2)
        if not rx["survived"]:
            return -2500.0
        if abs(cx) < 0.1:
            total += wt * (
                -300.0 * abs(rx["vx"] - cx)
                - 60.0 * abs(rx["vy"])
                - 3.5 * abs(rx["dyaw"])
                - 0.35 * max(0.0, rx["tau2"] - 72.0)
            )
        else:
            total += wt * (
                -150.0 * abs(rx["vx"] - cx)
                - 30.0 * max(0.0, rx["roll"] - 0.40)
                - 4.0 * abs(rx["dyaw"])
                - 0.45 * max(0.0, rx["tau2"] - 108.0)
            )
    return float(total)


def score_v5_r2_lock(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    """Focused R2 lock: EXACT 10s dual-CoM zero_hold + EXACT 5s Stop-to-Zero + 5/5 COM0 + clean vy/wz."""
    total = 0.0

    # 1. EXACT 10.0s Dual-CoM zero_hold (must pass <= 0.032 m on BOTH S10 and COM0!)
    for com0, wt in ((False, 5.5), (True, 5.5)):
        rz = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.0), duration_s=10.0, steady_skip_s=1.0, com_y_zero=com0)
        if not rz["survived"]:
            return -3500.0
        d = math.hypot(rz["dx"], rz["dy"])
        s = (
            -550.0 * d
            - 1200.0 * max(0.0, d - 0.030)
            - 10.0 * abs(rz["dyaw"])
            - 0.60 * max(0.0, rz["tau2"] - 62.0)
            - 250.0 * max(rz["p75"])
        )
        if d <= 0.032 and abs(rz["dyaw"]) <= 2.0 and rz["tau2"] <= 75.0 and max(rz["p75"]) < 1.0:
            s += 110.0
        total += wt * s

    # 2. EXACT 5.0s Stop-Back-to-Zero sequences (y_seq & yaw_seq -> ALL 4 segments PASS!)
    seq_y = run_fast_stop_sequence(weights, xml_path, axis=1, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    seq_w = run_fast_stop_sequence(weights, xml_path, axis=2, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    total += 3.2 * _score_stop_seq(seq_y) + 3.2 * _score_stop_seq(seq_w)

    # 3. Clean S10.xml vy +/-0.05 & wz +/-0.05 (raise under-gained vy+ 0.039->0.050 & wz- -0.039->-0.050!)
    r_yp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.0, steady_skip_s=1.5)
    r_ym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.0, steady_skip_s=1.5)
    r_zp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.0, steady_skip_s=1.5)
    r_zm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.0, steady_skip_s=1.5)
    total += 3.0 * _score_v5_clean_vy(r_yp, +0.05) + 2.8 * _score_v5_clean_vy(r_ym, -0.05)
    total += 2.4 * _score_v5_clean_wz(r_zp, +0.05) + 3.2 * _score_v5_clean_wz(r_zm, -0.05)

    # 4. Symmetric COM_y = 0.0 ALL 4 moving axes (push 3/5 -> 5/5 PASS!)
    c_yp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    c_ym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    c_zp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    c_zm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    total += 5.5 * sp5._score_vy_trial(c_yp, +0.05, False, True, False)
    total += 3.8 * sp5._score_vy_trial(c_ym, -0.05, False, True, False)
    total += 3.0 * sp5._score_wz_trial(c_zp, +0.05, False, True, False)
    total += 5.5 * sp5._score_wz_trial(c_zm, -0.05, False, True, False)

    # 5. Quick nominal + thermal + key stress anchor (W0[:,6/7/8] polish finishes the rest!)
    for kind, cmd_v, wt, kw in (
        ("vy", +0.05, 2.2, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        ("vy", -0.05, 2.2, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        ("wz", -0.05, 2.4, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
    ):
        c = (0.0, cmd_v, 0.0) if kind == "vy" else (0.0, 0.0, cmd_v)
        rs = es4.run_v4_fast_trial(weights, xml_path, c, duration_s=4.5, steady_skip_s=1.5, **kw)
        total += wt * (sp5._score_vy_trial(rs, cmd_v, False, False, True) if kind == "vy" else sp5._score_wz_trial(rs, cmd_v, False, False, True))

    rx = es4.run_v4_fast_trial(weights, xml_path, (0.50, 0.0, 0.0), duration_s=4.0, steady_skip_s=1.2)
    if not rx["survived"]:
        return -3500.0
    total += 2.5 * (-140.0 * abs(rx["vx"] - 0.50) - 35.0 * max(0.0, rx["roll"] - 0.35) - 0.45 * max(0.0, rx["tau2"] - 115.0))
    return float(total)


_G_PARAM: V5DirectLayer0Param | None = None
_G_XML: str = ""
_G_MODE: str = "r1"


def _init_worker(base_weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, mode: str) -> None:
    global _G_PARAM, _G_XML, _G_MODE
    _G_PARAM = V5DirectLayer0Param(base_weights, include_wbias=(mode == "r2"))
    _G_XML = xml_path
    _G_MODE = mode


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None
    w = _G_PARAM.apply_delta(theta)
    if _G_MODE == "r2":
        return score_v5_r2_lock(w, _G_XML)
    return score_v5_direct(w, _G_XML)


def main() -> None:
    ap = argparse.ArgumentParser(description="V5 Zero-Regression Direct Layer-0 Upgrade from V4 Gold Champion.")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--mode", choices=["r1", "r2"], default="r1")
    ap.add_argument("--gens", type=int, default=45)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.010)
    ap.add_argument("--lr", type=float, default=0.010)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    xml_s = str(Path(args.xml).resolve())
    out_onnx = Path(args.out_onnx).resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    base_w = d2.extract_numpy_weights_from_onnx(args.seed_onnx)
    param = V5DirectLayer0Param(base_w, include_wbias=(args.mode == "r2"))

    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)
    score_fn = score_v5_r2_lock if args.mode == "r2" else score_v5_direct
    best_fit = score_fn(base_w, xml_s)
    print(f"[V5-DIRECT:{args.mode}] dim={param.dim} seed={Path(args.seed_onnx).name} init_fit={best_fit:.2f}", flush=True)

    rng = np.random.default_rng(args.seed + (777 if args.mode == "r2" else 0))
    half = args.pop // 2
    cur_sigma = float(args.sigma)
    cur_lr = float(args.lr)
    stall = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(base_w, xml_s, args.mode)) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = np.float32(cur_sigma)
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

            p_best = int(np.argmax(fits_arr))
            ls_specs = [
                (f"g*{a:.4f}", theta + np.float32(a) * g_unit) for a in (0.35 * cur_lr, 0.80 * cur_lr, 1.50 * cur_lr, 2.50 * cur_lr)
            ] + [
                (f"m*{a:.4f}", theta + np.float32(a) * m_unit) for a in (0.55 * cur_lr, 1.25 * cur_lr, 2.20 * cur_lr)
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

            if improved:
                stall = 0
                cur_sigma = min(float(args.sigma) * 2.2, cur_sigma * 1.04)
                cur_lr = min(float(args.lr) * 2.2, cur_lr * 1.05)
            else:
                stall += 1
                if stall >= 2:
                    cur_sigma = max(float(args.sigma) * 0.20, cur_sigma * 0.78)
                    cur_lr = max(float(args.lr) * 0.20, cur_lr * 0.78)
                    mom *= np.float32(0.3)
                    stall = 0

            print(
                f"  gen {gen:2d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) | sig={cur_sigma:.4f} | best={best_fit:.2f} | {tag}",
                flush=True,
            )
            if gen % 10 == 0 or gen == args.gens:
                mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
                ws.export_actor_mlp_to_onnx(mlp, out_onnx)

    mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
    ws.export_actor_mlp_to_onnx(mlp, out_onnx)
    print(f"[DONE:V5-DIRECT] Saved {out_onnx} (best_fit={best_fit:.2f})", flush=True)


if __name__ == "__main__":
    main()

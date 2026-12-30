#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V4 Stage-2A Dual-CoM Low-Heat Sweet-Spot 1000 Hz MuJoCo Rank-NES Calibrator.

Optimizes a pure 7-node [57->512->256->128->16] ELU MLP directly in 1000 Hz MuJoCo across:
  - Both S10.xml (+5.73 cm CoM_y) AND symmetric physical chassis (COM_y = 0.0 m).
  - Sweet-spot 4-wheel airborne clearance [28, 48] mm (vy) / [22, 42] mm (wz), slashing
    low-speed heating down to vy <= 165 Nm^2 and wz <= 150 Nm^2 while preserving zero drag.
  - Razor-sharp tracking: vy +/-0.05 within +/-0.004, |dyaw| <= 2.0 deg, |dx| <= 0.035 m,
    scrub <= 11%, wz +/-0.05 within +/-0.004, drift <= 0.05 m.
  - Full condim=6 Real-S10 Harsh Sim2Real Stress Suite (rubber mu=0.4/1.8, soft mat,
    0.60 Nm stiction, 10/20 ms delay, Kp -15%, +3 kg payload, combined harsh floor).
  - Explicit stop-back-to-zero (y_seq & yaw_seq) stability so Rank-NES preserves clean release.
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
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


_V4_MODEL_CACHE: dict[tuple[Any, ...], tuple[mujoco.MjModel, mujoco.MjData, list[int], list[set[int]]]] = {}


def _get_v4_model_bundle(
    xml_path: str,
    condim: int,
    mu: float,
    soft_mat: bool,
    stiction_nm: float,
    payload_kg: float,
    com_y_zero: bool,
) -> tuple[mujoco.MjModel, mujoco.MjData, list[int], list[set[int]]]:
    key = (xml_path, condim, round(mu, 4), soft_mat, round(stiction_nm, 4), round(payload_kg, 4), com_y_zero)
    if key not in _V4_MODEL_CACHE:
        model = mujoco.MjModel.from_xml_path(xml_path)
        model.opt.timestep = b1.DT_SIM
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        if com_y_zero:
            model.body_ipos[bid, 1] = 0.0
        if mu != 1.0:
            model.geom_friction[:, 0] = mu
        if condim == 6:
            model.geom_condim[:] = 6
            model.geom_friction[:, 1] = 0.02
            model.geom_friction[:, 2] = 0.005
        if soft_mat:
            model.geom_solref[0, 0] = 0.04
            model.geom_solref[0, 1] = 1.0
        if stiction_nm > 0.0:
            model.dof_frictionloss[6:22] = stiction_nm
        if payload_kg != 0.0:
            model.body_mass[bid] += payload_kg
        data = mujoco.MjData(model)
        wheel_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wb) for wb in b1.WHEEL_BODY_NAMES]
        wheel_gids = [
            set(g for g in range(model.ngeom) if model.geom_bodyid[g] == wb and model.geom_contype[g] > 0)
            for wb in wheel_bids
        ]
        _V4_MODEL_CACHE[key] = (model, data, wheel_bids, wheel_gids)
    return _V4_MODEL_CACHE[key]


def run_v4_fast_trial(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    cmd: tuple[float, float, float],
    duration_s: float = 5.0,
    steady_skip_s: float = 1.5,
    standup_mode: str = "full_fsm",
    condim: int = 3,
    mu: float = 1.0,
    soft_mat: bool = False,
    stiction_nm: float = 0.0,
    payload_kg: float = 0.0,
    kp_scale: float = 1.0,
    delay_ms: float = 0.0,
    com_y_zero: bool = False,
    release_zero_s: float = 0.0,
) -> dict[str, Any]:
    """Fast pure-NumPy 1000 Hz rollout with Dual-CoM and optional trailing stop-back-to-zero check."""
    model, data, wheel_bids, wheel_gids = _get_v4_model_bundle(
        xml_path, condim, mu, soft_mat, stiction_nm, payload_kg, com_y_zero
    )
    mujoco.mj_resetData(model, data)
    if standup_mode == "full_fsm":
        q0, v0 = es3._get_standup_end_state(xml_path)
        data.qpos[:] = q0
        data.qvel[:] = v0
    else:
        data.qpos[:3] = np.array([0.0, 0.0, 0.43], dtype=np.float64)
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        data.qpos[7:23] = b1.DOF_DEFAULT_ROBOT
        data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_cmd = b1.KP_DEFAULT.copy()
    kd_cmd = b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    last_action = np.zeros(16, dtype=np.float32)
    run_cnt = 0
    sim_ms = 0
    delay_int = max(0, int(round(delay_ms)))
    pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def step_1ms() -> np.ndarray:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        return tau.astype(np.float64)

    def apply_pending() -> None:
        while pending and pending[0][0] <= sim_ms:
            _, p_c, v_c, kp_c, kd_c = pending.pop(0)
            pos_cmd[:] = p_c
            vel_cmd[:] = v_c
            kp_cmd[:] = kp_c
            kd_cmd[:] = kd_c

    def rl_tick(cvec: np.ndarray) -> None:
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
            kp_n = b1.KP_DEFAULT * kp_scale * (0.2 + 0.8 * r)
            kd_n = b1.KD_DEFAULT * 1.5
        else:
            eff = raw_act
            kp_n = b1.KP_DEFAULT * kp_scale
            kd_n = b1.KD_DEFAULT.copy()
        ar = eff[b1.POLICY2ROBOT_IDX]
        p_n = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        v_n = np.zeros(16, dtype=np.float32)
        for wi in (3, 7, 11, 15):
            p_n[wi] = 0.0
            v_n[wi] = ar[wi] * 5.0
        d_app = 0 if run_cnt < 175 else delay_int
        if d_app == 0:
            pos_cmd[:] = p_n
            vel_cmd[:] = v_n
            kp_cmd[:] = kp_n
            kd_cmd[:] = kd_n
        else:
            pending.append((sim_ms + d_app, p_n, v_n, kp_n, kd_n))
        run_cnt += 1

    z0 = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        rl_tick(z0)
        for _ in range(20):
            apply_pending()
            step_1ms()
            sim_ms += 1

    z0_ref = float(np.median([float(data.xpos[bid, 2]) for bid in wheel_bids]))
    init_pos = data.qpos[:3].copy()
    init_yaw = float(b1.quaternion_to_euler_wxyz(data.sensordata[:4])[2])
    cy, sy = math.cos(init_yaw), math.sin(init_yaw)

    cmd_arr = np.array(cmd, dtype=np.float32)
    n_ticks = int(round(duration_s / 0.02))
    skip_ticks = int(round(steady_skip_s / 0.02))

    vx_h, vy_h, wz_h, roll_h = [], [], [], []
    tau_sq_vec = np.zeros(16, dtype=np.float64)
    tau_n = 0
    air_cnt = np.zeros(4, dtype=np.int64)
    swing_peaks: list[list[float]] = [[], [], [], []]
    cur_pk = np.zeros(4, dtype=np.float64)
    prev_air = np.zeros(4, dtype=bool)
    max_clr = np.zeros(4, dtype=np.float64)
    scrub_d, tot_d = 0.0, 0.0
    prev_wp = np.array([data.xpos[bid].copy() for bid in wheel_bids], dtype=np.float64)
    survived = True
    prev_yaw, unwrapped = init_yaw, init_yaw

    for tk in range(n_ticks):
        rl_tick(cmd_arr)
        for _ in range(20):
            apply_pending()
            tau = step_1ms()
            sim_ms += 1
            if tk >= skip_ticks:
                tau_sq_vec += tau * tau
                tau_n += 1
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.17:
            survived = False
            break
        da = float(rpy[2]) - prev_yaw
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi
        unwrapped += da
        prev_yaw = float(rpy[2])

        in_c = np.zeros(4, dtype=bool)
        for ci in range(data.ncon):
            g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            for wi in range(4):
                if g1 in wheel_gids[wi] or g2 in wheel_gids[wi]:
                    in_c[wi] = True

        cur_wp = np.array([data.xpos[bid].copy() for bid in wheel_bids], dtype=np.float64)
        rot_m = b1.rpy_to_rotmat(rpy)
        if tk >= skip_ticks:
            lb = rot_m.T @ data.qvel[:3]
            ab = data.sensordata[7:10]
            vx_h.append(float(lb[0]))
            vy_h.append(float(lb[1]))
            wz_h.append(float(ab[2]))
            roll_h.append(math.degrees(float(rpy[0])))
            for wi in range(4):
                clr = max(0.0, (float(cur_wp[wi, 2]) - z0_ref) * 1000.0)
                if clr > max_clr[wi]:
                    max_clr[wi] = clr
                is_air = not in_c[wi]
                if is_air:
                    air_cnt[wi] += 1
                    if clr > cur_pk[wi]:
                        cur_pk[wi] = clr
                else:
                    if prev_air[wi] and cur_pk[wi] >= 3.0:
                        swing_peaks[wi].append(float(cur_pk[wi]))
                    cur_pk[wi] = 0.0
                    dp_b = rot_m.T @ (cur_wp[wi] - prev_wp[wi])
                    scrub_d += abs(float(dp_b[1]))
                dp_a = rot_m.T @ (cur_wp[wi] - prev_wp[wi])
                tot_d += abs(float(dp_a[1]))
                prev_air[wi] = is_air
        prev_wp = cur_wp

    dp = data.qpos[:3] - init_pos
    dx = float(cy * dp[0] + sy * dp[1])
    dy = float(-sy * dp[0] + cy * dp[1])
    dyaw = math.degrees(unwrapped - init_yaw)

    # Optional trailing release-to-zero segment (measures stop-back-to-zero hysteresis!)
    stop_air, stop_tau2, stop_vel = 0.0, 0.0, 0.0
    if survived and release_zero_s > 0.0:
        n_rel = int(round(release_zero_s / 0.02))
        ign = int(round(0.8 / 0.02))
        sa_l, st_l, sv_l = [], [], []
        for tk in range(n_rel):
            rl_tick(z0)
            t2s = 0.0
            for _ in range(20):
                apply_pending()
                tau = step_1ms()
                sim_ms += 1
                t2s += float(np.sum(tau * tau))
            rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
            if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.17:
                survived = False
                break
            if tk >= ign:
                st_l.append(t2s / 20.0)
                in_c = [
                    any(data.contact[ci].geom1 in wheel_gids[wi] or data.contact[ci].geom2 in wheel_gids[wi] for ci in range(data.ncon))
                    for wi in range(4)
                ]
                sa_l.append(sum(not x for x in in_c) / 4.0)
                rot_m = b1.rpy_to_rotmat(rpy)
                vb = rot_m.T @ data.qvel[:3]
                sv_l.append(math.hypot(float(vb[0]), float(vb[1])) + abs(float(data.sensordata[9])))
        stop_air = float(np.mean(sa_l)) if sa_l else 0.0
        stop_tau2 = float(np.mean(st_l)) if st_l else 0.0
        stop_vel = float(np.mean(sv_l)) if sv_l else 0.0

    st = max(1, len(vx_h))
    ss = st * 0.02
    p75 = [float(np.percentile(sp, 75)) if sp else 0.0 for sp in swing_peaks]
    hz = [len(swing_peaks[wi]) / max(ss, 0.1) for wi in range(4)]
    mean_tau_sq = tau_sq_vec / max(1, tau_n)
    return {
        "survived": survived,
        "vx": float(np.mean(vx_h)) if vx_h else 0.0,
        "vy": float(np.mean(vy_h)) if vy_h else 0.0,
        "wz": float(np.mean(wz_h)) if wz_h else 0.0,
        "dx": dx,
        "dy": dy,
        "dyaw": dyaw,
        "roll": math.sqrt(float(np.mean(np.square(roll_h)))) if roll_h else 0.0,
        "tau2": float(np.sum(mean_tau_sq)),
        "max_j_rms": float(np.sqrt(np.max(mean_tau_sq))),
        "p75": p75,
        "peak": [float(x) for x in max_clr],
        "hz": hz,
        "scrub": 100.0 * scrub_d / max(tot_d, 1e-6),
        "stop_air": stop_air,
        "stop_tau2": stop_tau2,
        "stop_vel": stop_vel,
    }


def score_v4_candidate(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    focus: str = "vy_wz",
    use_stop_tail: bool = True,
) -> float:
    total = 0.0

    def eval_vy(cmd_y: float, weight: float, **kw: Any) -> float:
        r = run_v4_fast_trial(weights, xml_path, (0.0, cmd_y, 0.0), **kw)
        if not r["survived"]:
            return -65.0 * weight
        err_v = abs(r["vy"] - cmd_y)
        err_x = abs(r["vx"])
        err_dx = abs(r["dx"])
        err_yaw = abs(r["dyaw"])
        min_p75, max_p75 = min(r["p75"]), max(r["p75"])
        min_hz, max_hz = min(r["hz"]), max(r["hz"])
        is_clean = kw.get("condim", 3) == 3 and not kw.get("com_y_zero", False)

        s = 0.0
        s -= 180.0 * err_v
        s -= 55.0 * err_x
        s -= 25.0 * err_dx
        s -= 1.65 * err_yaw + (4.0 * max(0.0, err_yaw - 2.0) if is_clean else 1.8 * max(0.0, err_yaw - 4.2))
        s -= 1.5 * max(0.0, r["roll"] - 1.3)
        s -= 5.8 * max(0.0, r["scrub"] - 10.5)
        if is_clean and abs(abs(cmd_y) - 0.05) < 1e-4 and r["scrub"] <= 12.2:
            s += 15.0
        # Sweet-spot 4-wheel clearance [29, 48] mm: zero drag AND zero excess high-kick!
        clr_lo = 29.0 if abs(cmd_y) >= 0.045 else 16.0
        if min_p75 < clr_lo:
            s -= 1.35 * (clr_lo - min_p75)
        if abs(cmd_y) <= 0.07 and max_p75 > 49.0:
            s -= 0.45 * (max_p75 - 49.0)
        if min_hz < 1.3:
            s -= 4.0 * (1.3 - min_hz)
        if max_hz > 3.1:
            s -= 2.0 * (max_hz - 3.1)
        # Aggressive low-speed thermal target: vy <= 165 Nm^2, max_j <= 5.2 Nm!
        if abs(cmd_y) <= 0.08:
            s -= (0.28 if is_clean else 0.08) * min(900.0, max(0.0, r["tau2"] - 155.0))
            s -= 6.0 * min(10.0, max(0.0, r["max_j_rms"] - 5.1))
        else:
            s -= 0.06 * min(900.0, max(0.0, r["tau2"] - 650.0))
        # Trailing stop-back-to-zero hysteresis check
        if kw.get("release_zero_s", 0.0) > 0.0:
            s -= 40.0 * r["stop_air"] + 120.0 * r["stop_vel"] + 0.35 * max(0.0, r["stop_tau2"] - 85.0)
            if r["stop_air"] <= 0.04 and r["stop_vel"] <= 0.008 and r["stop_tau2"] <= 90.0:
                s += 24.0
        # Direct V4 pass bonus (both clean S10.xml AND COM_y=0.0!)
        signed_v = (1.0 if cmd_y > 0 else -1.0) * r["vy"]
        if abs(abs(cmd_y) - 0.05) < 1e-4:
            if kw.get("com_y_zero", False):
                if 0.039 <= signed_v <= 0.061 and err_yaw <= 4.6 and err_dx <= 0.095 and min_p75 >= 25.0:
                    s += 32.0
            else:
                v_lo, v_hi = (0.045, 0.055) if is_clean else (0.040, 0.060)
                y_lim = 2.4 if is_clean else 4.8
                if v_lo <= signed_v <= v_hi and err_yaw <= y_lim and min_p75 >= 27.0:
                    s += 14.0
                    if is_clean and r["tau2"] <= 240.0 and r["scrub"] <= 12.4:
                        s += 18.0
        return s * weight

    def eval_wz(cmd_z: float, weight: float, **kw: Any) -> float:
        r = run_v4_fast_trial(weights, xml_path, (0.0, 0.0, cmd_z), **kw)
        if not r["survived"]:
            return -65.0 * weight
        err_w = abs(r["wz"] - cmd_z)
        drift = math.hypot(r["dx"], r["dy"])
        min_p75, max_p75 = min(r["p75"]), max(r["p75"])
        is_clean = kw.get("condim", 3) == 3 and not kw.get("com_y_zero", False)
        s = 0.0
        s -= 175.0 * err_w
        s -= 120.0 * drift + 180.0 * max(0.0, drift - 0.045)
        s -= 1.4 * max(0.0, r["roll"] - 1.3)
        clr_lo = 22.0 if abs(cmd_z) >= 0.045 else 12.0
        if min_p75 < clr_lo:
            s -= 1.0 * (clr_lo - min_p75)
        if abs(cmd_z) <= 0.07 and max_p75 > 44.0:
            s -= 0.40 * (max_p75 - 44.0)
        if abs(cmd_z) <= 0.08:
            s -= (0.35 if is_clean else 0.10) * min(900.0, max(0.0, r["tau2"] - 145.0))
            s -= 6.0 * min(10.0, max(0.0, r["max_j_rms"] - 5.0))
        else:
            s -= 0.05 * min(900.0, max(0.0, r["tau2"] - 320.0))
        if kw.get("release_zero_s", 0.0) > 0.0:
            s -= 40.0 * r["stop_air"] + 120.0 * r["stop_vel"] + 0.35 * max(0.0, r["stop_tau2"] - 85.0)
            if r["stop_air"] <= 0.04 and r["stop_vel"] <= 0.008 and r["stop_tau2"] <= 90.0:
                s += 24.0
        signed_w = (1.0 if cmd_z > 0 else -1.0) * r["wz"]
        if abs(abs(cmd_z) - 0.05) < 1e-4:
            if kw.get("com_y_zero", False):
                if 0.039 <= signed_w <= 0.061 and drift <= 0.095 and min_p75 >= 19.0:
                    s += 32.0
            else:
                w_lo, w_hi = (0.045, 0.055) if is_clean else (0.040, 0.060)
                if w_lo <= signed_w <= w_hi and drift <= 0.058 and min_p75 >= 20.0:
                    s += 16.0
                    if is_clean and r["tau2"] <= 215.0:
                        s += 14.0
        return s * weight

    def eval_zero_vx(cmd_x: float, weight: float, **kw: Any) -> float:
        r = run_v4_fast_trial(weights, xml_path, (cmd_x, 0.0, 0.0), **kw)
        if not r["survived"]:
            return -65.0 * weight
        s = (
            -120.0 * abs(r["vx"] - cmd_x)
            - 45.0 * abs(r["vy"])
            - 1.2 * abs(r["dyaw"])
            - 0.08 * max(0.0, r["tau2"] - 75.0)
            - 4.0 * max(0.0, r["max_j_rms"] - 5.0)
        )
        if abs(cmd_x) < 1e-4:
            s -= 80.0 * math.hypot(r["dx"], r["dy"])
        return s * weight

    if focus != "vy_wz":
        total += eval_zero_vx(0.0, 1.8, duration_s=4.0, steady_skip_s=1.0)
        total += eval_zero_vx(0.0, 1.5, duration_s=4.0, steady_skip_s=1.0, com_y_zero=True)
        total += eval_zero_vx(0.05, 1.2, duration_s=4.0, steady_skip_s=1.2)
        total += eval_zero_vx(-0.05, 1.2, duration_s=4.0, steady_skip_s=1.2)

    # Clean S10.xml (+5.73 cm CoM) + optional trailing stop-back-to-zero
    rel_s = 2.2 if use_stop_tail else 0.0
    total += eval_vy(+0.05, 2.8, duration_s=4.5, steady_skip_s=1.5, release_zero_s=rel_s)
    total += eval_vy(-0.05, 2.8, duration_s=4.5, steady_skip_s=1.5, release_zero_s=rel_s)
    total += eval_wz(+0.05, 2.6, duration_s=4.5, steady_skip_s=1.5, release_zero_s=rel_s)
    total += eval_wz(-0.05, 2.6, duration_s=4.5, steady_skip_s=1.5, release_zero_s=rel_s)

    # Symmetric real chassis (COM_y = 0.0 m)
    total += eval_vy(+0.05, 2.0, duration_s=4.5, steady_skip_s=1.5, com_y_zero=True)
    total += eval_vy(-0.05, 2.0, duration_s=4.5, steady_skip_s=1.5, com_y_zero=True)
    total += eval_wz(+0.05, 1.8, duration_s=4.5, steady_skip_s=1.5, com_y_zero=True)
    total += eval_wz(-0.05, 1.8, duration_s=4.5, steady_skip_s=1.5, com_y_zero=True)

    # Calibration sweep anchors (explicitly enforces strict monotonic wz & vy sweeps!)
    total += eval_vy(+0.025, 0.9, duration_s=4.0, steady_skip_s=1.2)
    total += eval_vy(+0.15, 0.8, duration_s=4.0, steady_skip_s=1.2)
    total += eval_vy(+0.40, 0.8, duration_s=4.0, steady_skip_s=1.2)
    rwz_03 = run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.03), duration_s=4.0, steady_skip_s=1.2)
    rwz_12 = run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.12), duration_s=4.0, steady_skip_s=1.2)
    rwz_25 = run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.25), duration_s=4.0, steady_skip_s=1.2)
    rwz_50 = run_v4_fast_trial(weights, xml_path, (0.0, 0.0, 0.50), duration_s=4.0, steady_skip_s=1.2)
    wz_seq = [rwz_03["wz"], 0.05, rwz_12["wz"], rwz_25["wz"], rwz_50["wz"]]
    for r_sw, tgt, wt in ((rwz_03, 0.03, 1.4), (rwz_12, 0.12, 1.2), (rwz_25, 0.25, 2.2), (rwz_50, 0.50, 2.5)):
        if not r_sw["survived"]:
            total -= 80.0 * wt
        else:
            total -= wt * (140.0 * abs(r_sw["wz"] - tgt) + 30.0 * math.hypot(r_sw["dx"], r_sw["dy"]))
    # Direct monotonicity guardrail on wz sweep
    if rwz_03["wz"] >= 0.048:
        total -= 180.0 * (rwz_03["wz"] - 0.045)
    if rwz_12["wz"] <= 0.065:
        total -= 240.0 * (0.075 - rwz_12["wz"])
    if rwz_25["wz"] <= rwz_12["wz"] + 0.03:
        total -= 320.0 * (rwz_12["wz"] + 0.05 - rwz_25["wz"])
    if rwz_50["wz"] <= rwz_25["wz"] + 0.05:
        total -= 360.0 * (rwz_25["wz"] + 0.08 - rwz_50["wz"])
    if rwz_03["wz"] < 0.048 and 0.07 < rwz_12["wz"] < rwz_25["wz"] < rwz_50["wz"] and rwz_50["wz"] > 0.30:
        total += 65.0

    # Real-S10 Harsh condim=6 Stress Suite (explicitly targeting >= 34/36 Stress36!)
    total += eval_vy(+0.05, 1.6, condim=6, mu=0.4, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.6, condim=6, mu=1.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.6, condim=6, mu=1.4, soft_mat=True, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.6, condim=6, mu=1.4, soft_mat=True, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.6, condim=6, mu=1.2, stiction_nm=0.60, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.6, condim=6, mu=1.2, stiction_nm=0.60, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.8, condim=6, mu=1.2, delay_ms=20.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.8, condim=6, mu=1.2, delay_ms=20.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.5, condim=6, mu=1.2, kp_scale=0.85, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.5, condim=6, mu=1.2, payload_kg=3.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 2.0, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 2.0, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.05, 1.7, condim=6, mu=1.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(-0.05, 1.7, condim=6, mu=1.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.05, 1.8, condim=6, mu=1.2, delay_ms=20.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(-0.05, 1.8, condim=6, mu=1.2, delay_ms=20.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.05, 2.0, condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(-0.05, 2.0, condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.05, 2.0, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(-0.05, 2.0, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=4.5, steady_skip_s=1.5)

    return float(total)


_G_PARAM: Any = None
_G_XML: str = ""
_G_MODE: str = "joint"
_G_STOP_TAIL: bool = True


def _init_worker(base_weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, mode: str, use_stop_tail: bool) -> None:
    global _G_PARAM, _G_XML, _G_MODE, _G_STOP_TAIL
    _G_MODE = mode
    _G_STOP_TAIL = use_stop_tail
    if mode == "vy_wz":
        _G_PARAM = es3.VyWzZeroInterferenceParam(base_weights)
    elif mode == "joint":
        _G_PARAM = es3.JointPolishParam(base_weights, cmd_precond=25.0)
    else:
        _G_PARAM = d2.StructuredSubspaceParam(base_weights, head_only=(mode == "head"))
    _G_XML = xml_path


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None
    return score_v4_candidate(_G_PARAM.apply_delta(theta), _G_XML, focus=_G_MODE, use_stop_tail=_G_STOP_TAIL)


def main() -> None:
    ap = argparse.ArgumentParser(description="V4 Stage-2A Dual-CoM Low-Heat Sweet-Spot Rank-NES Calibrator.")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gens", type=int, default=45)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--sigma", type=float, default=0.0045)
    ap.add_argument("--lr", type=float, default=0.0035)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mode", choices=["joint", "vy_wz", "head", "all"], default="joint")
    ap.add_argument("--no-stop-tail", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())
    base_w = d2.extract_numpy_weights_from_onnx(args.seed_onnx)
    use_stop_tail = not args.no_stop_tail

    if args.mode == "vy_wz":
        param: Any = es3.VyWzZeroInterferenceParam(base_w)
    elif args.mode == "joint":
        param = es3.JointPolishParam(base_w, cmd_precond=25.0)
    else:
        param = d2.StructuredSubspaceParam(base_w, head_only=(args.mode == "head"))

    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)
    best_fit = score_v4_candidate(base_w, xml_s, focus=args.mode, use_stop_tail=use_stop_tail)
    print(f"[V4-ES] seed={Path(args.seed_onnx).name} mode={args.mode} dim={param.dim} stop_tail={use_stop_tail} init_fit={best_fit:.2f}", flush=True)

    rng = np.random.default_rng(20261225)
    half = args.pop // 2
    sigma0 = float(args.sigma)
    lr0 = float(args.lr)

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(base_w, xml_s, args.mode, use_stop_tail)
    ) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = np.float32(sigma0 * (0.35 + 0.65 * math.cos(0.5 * math.pi * (gen - 1) / max(1, args.gens))))
            eps = rng.standard_normal((half, param.dim)).astype(np.float32)
            cands = [theta + sig * e for e in eps] + [theta - sig * e for e in eps]
            fits = list(ex.map(_eval_worker, cands))
            fits_arr = np.asarray(fits, dtype=np.float64)
            # Centered rank utility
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

            # Dimension-invariant RMS-normalized line search along gradient, momentum, and elite blend
            p_best = int(np.argmax(fits_arr))
            ls_specs = [
                (f"g*{a:.4f}", theta + np.float32(a) * g_unit) for a in (0.25 * lr0, 0.60 * lr0, 1.20 * lr0, 2.20 * lr0)
            ] + [
                (f"m*{a:.4f}", theta + np.float32(a) * m_unit) for a in (0.40 * lr0, 1.00 * lr0, 2.00 * lr0)
            ] + [("elite_0.5", np.float32(0.5) * theta + np.float32(0.5) * cands[p_best])]
            step_fits = list(ex.map(_eval_worker, [c[1] for c in ls_specs]))
            best_i = int(np.argmax(step_fits))
            if fits_arr[p_best] > best_fit and fits_arr[p_best] >= step_fits[best_i]:
                best_fit = float(fits_arr[p_best])
                theta = cands[p_best].copy()
                best_theta = theta.copy()
                tag = f"POP-BEST -> {best_fit:.2f}"
            elif step_fits[best_i] > best_fit:
                best_fit = float(step_fits[best_i])
                theta = ls_specs[best_i][1].copy()
                best_theta = theta.copy()
                tag = f"{ls_specs[best_i][0]} -> {best_fit:.2f}"
            else:
                tag = f"hold (pop_max={fits_arr.max():.2f}, ls_max={max(step_fits):.2f})"

            print(
                f"  gen {gen:3d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) | best={best_fit:.2f} | {tag}",
                flush=True,
            )
            if gen % 10 == 0 or gen == args.gens:
                w_best = param.apply_delta(best_theta)
                mlp = d2.mlp_from_numpy_weights(w_best)
                ws.export_actor_mlp_to_onnx(mlp, out_dir / f"v4_es_gen{gen:03d}.onnx")

    w_final = param.apply_delta(best_theta)
    mlp = d2.mlp_from_numpy_weights(w_final)
    best_onnx = out_dir / "v4_es_best.onnx"
    ws.export_actor_mlp_to_onnx(mlp, best_onnx)
    print(f"[DONE] Saved {best_onnx} (best_fit={best_fit:.2f})", flush=True)

    rep = v4g.evaluate_v4_master_gate(best_onnx, xml_s, workers=args.workers, include_full_suite=False)
    v4g.print_v4_summary(rep)
    (out_dir / "v4_es_best_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

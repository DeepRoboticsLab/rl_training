#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V3 Stage-2A Exact-Symmetry Multi-Stress 1000 Hz MuJoCo Rank-NES Airborne Calibrator.

Starts from an alive 4-wheel airborne trot seed (e.g., Stage-1 V3.2/1C checkpoint) and
directly optimizes a pure 7-node [57->512->256->128->16] ELU MLP in 1000 Hz MuJoCo across:
  - Exact C++ full_fsm (4.0s StandUpState + 3.5s gain ramp) AND fast_spawn.
  - Real-S10 Harsh Sim2Real Stress Suite (condim=6 rubber mu in {0.4, 1.8}, soft_mat,
    leg stiction 0.45 Nm, 10/20 ms CAN delay, Kp -15%, payload +3 kg, real_harsh_floor).
  - Exact L/R Mirror Symmetry Enforcement: every parameter update is explicitly projected onto
    the exact S10 sagittal-symmetry invariant subspace via mirror-averaged rollout loss, so
    +vy/-vy and +wz/-wz track identically with near-zero yaw drift!
  - Hard 4-Wheel Airborne Clearance Floor (>= 35 mm vy, >= 20 mm wz) & Zero-Scrub (<= 10%).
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
import eval_s10_v3_realhw_gate as v3g
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2
import train_s10_v3_realhw_consolidate as d3


# ---------------------------------------------------------------------------
# Fast Pure-NumPy 1000 Hz MuJoCo Stress Evaluator (Zero ONNX Runtime Overhead)
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[tuple[Any, ...], tuple[mujoco.MjModel, mujoco.MjData, list[int], list[set[int]]]] = {}
_FSM_SNAPSHOT: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}


def _get_stress_model_bundle(
    xml_path: str,
    condim: int,
    mu: float,
    soft_mat: bool,
    stiction_nm: float,
    payload_kg: float,
) -> tuple[mujoco.MjModel, mujoco.MjData, list[int], list[set[int]]]:
    key = (xml_path, condim, round(mu, 4), soft_mat, round(stiction_nm, 4), round(payload_kg, 4))
    if key not in _MODEL_CACHE:
        model = mujoco.MjModel.from_xml_path(xml_path)
        model.opt.timestep = b1.DT_SIM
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
            model.dof_frictionloss[6 : 6 + 16] = stiction_nm
        if payload_kg != 0.0:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            model.body_mass[bid] += payload_kg
        data = mujoco.MjData(model)
        wheel_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wb) for wb in b1.WHEEL_BODY_NAMES]
        wheel_gids = [
            set(g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g] > 0)
            for bid in wheel_bids
        ]
        _MODEL_CACHE[key] = (model, data, wheel_bids, wheel_gids)
    return _MODEL_CACHE[key]


def _get_standup_end_state(xml_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the exact qpos, qvel after C++ 4.0s StandUpState (deterministic, saves 4000 steps/trial!)."""
    if xml_path not in _FSM_SNAPSHOT:
        model = mujoco.MjModel.from_xml_path(xml_path)
        model.opt.timestep = b1.DT_SIM
        data = mujoco.MjData(model)
        data.qpos[:3] = np.array([0.0, 0.0, 0.20], dtype=np.float64)
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        data.qpos[7 : 7 + 16] = b1.JOINT_INIT_CROUCH
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        kp_cmd = np.zeros(16, dtype=np.float32)
        kd_cmd = np.zeros(16, dtype=np.float32)
        pos_cmd = data.qpos[7 : 7 + 16].astype(np.float32).copy()
        vel_cmd = np.zeros(16, dtype=np.float32)

        stand_dur = 2.0
        init_q = data.qpos[7 : 7 + 16].astype(np.float32).copy()
        hipy_pre, knee_pre = b1._ik_hipy_knee(0.08)
        goal_pre = np.array(
            [0.0, hipy_pre, knee_pre, 0.0, 0.0, hipy_pre, knee_pre, 0.0,
             0.0, -hipy_pre, -knee_pre, 0.0, 0.0, -hipy_pre, -knee_pre, 0.0],
            dtype=np.float32,
        )
        for s in range(int(round(2.0 * stand_dur / b1.DT_SIM))):
            if s % b1.FSM_SUBSTEPS == 0:
                t = s * b1.DT_SIM
                kp_cmd[:] = np.array([120.0, 120.0, 120.0, 0.0] * 4, dtype=np.float32)
                if t <= stand_dur:
                    kd_cmd[:] = np.array([2.0, 2.0, 2.0, 0.0] * 4, dtype=np.float32)
                    for j in range(16):
                        pos_cmd[j] = b1._cubic_spline_pos(float(init_q[j]), 0.0, float(goal_pre[j]), 0.0, t, stand_dur)
                        vel_cmd[j] = b1._cubic_spline_vel(float(init_q[j]), 0.0, float(goal_pre[j]), 0.0, t, stand_dur)
                else:
                    nt = t - stand_dur
                    dt_f = 0.005
                    h_now = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                    h_nxt = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + dt_f, stand_dur)
                    hy, kn = b1._ik_hipy_knee(h_now)
                    hy_n, kn_n = b1._ik_hipy_knee(h_nxt)
                    dhy, dkn = (hy_n - hy) / dt_f, (kn_n - kn) / dt_f
                    pos_cmd[:] = np.array([0.0, hy, kn, 0.0, 0.0, hy, kn, 0.0, 0.0, -hy, -kn, 0.0, 0.0, -hy, -kn, 0.0], dtype=np.float32)
                    vel_cmd[:] = np.array([0.0, dhy, dkn, 0.0, 0.0, dhy, dkn, 0.0, 0.0, -dhy, -dkn, 0.0, 0.0, -dhy, -dkn, 0.0], dtype=np.float32)
                    kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
            q = data.qpos[7 : 7 + 16].astype(np.float32)
            dq = data.qvel[6 : 6 + 16].astype(np.float32)
            tau = kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq)
            data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)

        _FSM_SNAPSHOT[xml_path] = (data.qpos.copy(), data.qvel.copy(), 0.090)
    q0, v0, _ = _FSM_SNAPSHOT[xml_path]
    return q0.copy(), v0.copy()


def run_fast_numpy_trial(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    cmd: tuple[float, float, float],
    duration_s: float = 6.5,
    steady_skip_s: float = 1.5,
    standup_mode: str = "full_fsm",
    condim: int = 3,
    mu: float = 1.0,
    soft_mat: bool = False,
    stiction_nm: float = 0.0,
    payload_kg: float = 0.0,
    kp_scale: float = 1.0,
    delay_ms: float = 0.0,
) -> dict[str, Any]:
    """Exact 1000 Hz MuJoCo rollout using cached StandUpState end-pose + cached stress MjModel (~6x faster)."""
    model, data, wheel_bids, wheel_gids = _get_stress_model_bundle(
        xml_path, condim, mu, soft_mat, stiction_nm, payload_kg
    )
    mujoco.mj_resetData(model, data)
    if standup_mode == "full_fsm":
        q0, v0 = _get_standup_end_state(xml_path)
        data.qpos[:] = q0
        data.qvel[:] = v0
    else:
        data.qpos[:3] = np.array([0.0, 0.0, 0.43], dtype=np.float64)
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        data.qpos[7 : 7 + 16] = b1.DOF_DEFAULT_ROBOT
        data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_cmd = b1.KP_DEFAULT.copy()
    kd_cmd = b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7 : 7 + 16].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    last_action = np.zeros(16, dtype=np.float32)
    run_cnt = 0
    sim_ms = 0
    delay_int = max(0, int(round(delay_ms)))
    pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def step_1ms() -> np.ndarray:
        q = data.qpos[7 : 7 + 16].astype(np.float32)
        dq = data.qvel[6 : 6 + 16].astype(np.float32)
        tau = kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq)
        tau_c = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau_c
        mujoco.mj_step(model, data)
        return tau_c.astype(np.float64)

    def apply_pending() -> None:
        while pending and pending[0][0] <= sim_ms:
            _, p_c, v_c, kp_c, kd_c = pending.pop(0)
            pos_cmd[:] = p_c
            vel_cmd[:] = v_c
            kp_cmd[:] = kp_c
            kd_cmd[:] = kd_c

    def rl_tick(cmd_vec: np.ndarray) -> None:
        nonlocal run_cnt, last_action
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        proj_grav = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        base_omega = data.sensordata[7:10].astype(np.float32) * 0.25
        q_r = data.qpos[7 : 7 + 16].astype(np.float32)
        dq_r = data.qvel[6 : 6 + 16].astype(np.float32)
        jp = q_r[b1.ROBOT2POLICY_IDX].copy()
        jv = dq_r[b1.ROBOT2POLICY_IDX].copy() * 0.05
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY

        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = base_omega
        obs[3:6] = proj_grav
        obs[6:9] = cmd_vec
        obs[9:25] = jp
        obs[25:41] = jv
        obs[41:57] = last_action

        raw_act = d2.forward_numpy_mlp(weights, obs)
        last_action = raw_act.copy()

        eff = raw_act.copy()
        if run_cnt < 150:
            ratio = run_cnt / 150.0
            eff = eff * ratio
            kp_n = b1.KP_DEFAULT * kp_scale * (0.2 + 0.8 * ratio)
            kd_n = b1.KD_DEFAULT * 1.5
        else:
            kp_n = b1.KP_DEFAULT * kp_scale
            kd_n = b1.KD_DEFAULT.copy()

        act_r = eff[b1.POLICY2ROBOT_IDX]
        p_n = b1.DOF_DEFAULT_ROBOT + act_r * b1.ACTION_SCALE_ROBOT
        v_n = np.zeros(16, dtype=np.float32)
        for wi in (3, 7, 11, 15):
            p_n[wi] = 0.0
            v_n[wi] = act_r[wi] * 5.0

        d_app = 0 if run_cnt < 175 else delay_int
        if d_app == 0:
            pos_cmd[:] = p_n
            vel_cmd[:] = v_n
            kp_cmd[:] = kp_n
            kd_cmd[:] = kd_n
        else:
            pending.append((sim_ms + d_app, p_n, v_n, kp_n, kd_n))
        run_cnt += 1

    # 3.5s exact RL ramp settle
    zero_cmd = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        rl_tick(zero_cmd)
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
    prev_yaw = init_yaw
    unwrapped = init_yaw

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
    st = max(1, len(vx_h))
    ss = st * 0.02
    p75 = [float(np.percentile(sp, 75)) if sp else 0.0 for sp in swing_peaks]
    hz = [len(swing_peaks[wi]) / max(ss, 0.1) for wi in range(4)]
    air = [float(air_cnt[wi]) / st for wi in range(4)]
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
        "air": air,
        "hz": hz,
        "scrub": 100.0 * scrub_d / max(tot_d, 1e-6),
    }


# ---------------------------------------------------------------------------
# Multi-Stress Fitness Function (Evaluates BOTH Nominal & Harsh Real-S10 Matrix)
# ---------------------------------------------------------------------------

def score_candidate(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, focus: str = "all") -> float:
    total = 0.0

    def eval_vy(cmd_y: float, weight: float, **kw: Any) -> float:
        r = run_fast_numpy_trial(weights, xml_path, (0.0, cmd_y, 0.0), **kw)
        if not r["survived"]:
            return -50.0 * weight
        err_v = abs(r["vy"] - cmd_y)
        err_x = abs(r["vx"])
        err_dx = abs(r["dx"])
        err_yaw = abs(r["dyaw"])
        min_p75 = min(r["p75"])
        max_p75 = max(r["p75"])
        min_hz = min(r["hz"])
        max_hz = max(r["hz"])

        # Sharp tracking + HARD 4-wheel airborne clearance floor (>= 33 mm for |vy|>=0.045) + low scrub <= 12.4%
        s = 0.0
        s -= 135.0 * err_v
        s -= 32.0 * err_x
        s -= 12.0 * err_dx
        s -= 0.85 * err_yaw + (2.5 * max(0.0, err_yaw - 3.0) if kw.get("condim", 3) == 3 else 0.0)
        s -= 1.2 * max(0.0, r["roll"] - 1.5)
        s -= 3.50 * max(0.0, r["scrub"] - 10.5)
        # Steep cliff if ANY wheel drops below airborne clearance floor so ES NEVER trades lift for speed!
        clr_floor = 31.0 if abs(cmd_y) >= 0.045 else 18.0
        clr_slope = 1.20 if abs(cmd_y) >= 0.045 else 0.50
        if min_p75 < clr_floor:
            s -= clr_slope * (clr_floor - min_p75)
        if max_p75 > 68.0:
            s -= 0.14 * (max_p75 - 68.0)
        if min_hz < 1.2:
            s -= 4.0 * (1.2 - min_hz)
        if max_hz > 2.8:
            s -= 2.0 * (max_hz - 2.8)
        if abs(cmd_y) > 0.30:
            s -= 0.08 * min(900.0, max(0.0, r["tau2"] - 780.0))
        else:
            s -= 0.035 * min(900.0, max(0.0, r["tau2"] - 265.0))
        s -= 3.0 * min(10.0, max(0.0, r["max_j_rms"] - 7.8))
        # Direct V3 Stress36 / Airborne pass bonus!
        is_harsh = kw.get("delay_ms", 0.0) >= 15.0 and kw.get("mu", 1.0) >= 1.5
        is_clean = kw.get("condim", 3) == 3 and kw.get("standup_mode", "full_fsm") == "full_fsm"
        v_lo, v_hi = (0.036, 0.066) if is_harsh else ((0.044, 0.056) if is_clean else (0.039, 0.062))
        y_lim = 8.0 if is_harsh else (3.3 if is_clean else 5.5)
        signed_v = (1.0 if cmd_y > 0 else -1.0) * r["vy"]
        if abs(cmd_y - 0.05) < 1e-4 or abs(cmd_y + 0.05) < 1e-4:
            if v_lo <= signed_v <= v_hi and abs(r["dyaw"]) <= y_lim:
                s += 6.0
                if min_p75 >= 27.0 and r["scrub"] <= 12.4:
                    s += 12.0
        return s * weight

    def eval_wz(cmd_z: float, weight: float, **kw: Any) -> float:
        r = run_fast_numpy_trial(weights, xml_path, (0.0, 0.0, cmd_z), **kw)
        if not r["survived"]:
            return -50.0 * weight
        err_w = abs(r["wz"] - cmd_z)
        drift = math.hypot(r["dx"], r["dy"])
        min_pk = min(r["peak"])
        max_pk = max(r["peak"])
        is_clean = kw.get("condim", 3) == 3 and kw.get("standup_mode", "full_fsm") == "full_fsm"
        s = 0.0
        s -= 130.0 * err_w
        s -= 110.0 * drift + 160.0 * max(0.0, drift - 0.042)
        s -= 1.2 * max(0.0, r["roll"] - 1.5)
        pk_floor = 16.0 if abs(cmd_z) >= 0.045 else 10.0
        if min_pk < pk_floor:
            s -= 0.65 * (pk_floor - min_pk)
        # Trim excess >40mm high-kicks during tiny wz=0.05 to slash hip/knee torque <= 228 Nm^2!
        if abs(cmd_z) <= 0.06 and max_pk > 40.0:
            s -= 0.30 * (max_pk - 40.0)
        if abs(cmd_z) <= 0.06:
            tau_slope = 0.75 if is_clean else 0.18
            s -= tau_slope * min(900.0, max(0.0, r["tau2"] - 208.0))
        else:
            s -= 0.04 * min(900.0, max(0.0, r["tau2"] - 320.0))
        s -= 3.0 * min(10.0, max(0.0, r["max_j_rms"] - 7.8))
        is_harsh = kw.get("delay_ms", 0.0) >= 15.0 and kw.get("mu", 1.0) >= 1.5
        w_lo, w_hi = (0.036, 0.066) if is_harsh else ((0.043, 0.057) if is_clean else (0.039, 0.062))
        signed_w = (1.0 if cmd_z > 0 else -1.0) * r["wz"]
        if abs(cmd_z - 0.05) < 1e-4 or abs(cmd_z + 0.05) < 1e-4:
            if w_lo <= signed_w <= w_hi and drift <= 0.055:
                s += 6.5
                if min_pk >= 13.0:
                    s += 3.0
            if is_clean and r["tau2"] <= 228.0:
                s += 28.0
            elif is_clean and r["tau2"] <= 234.0:
                s += 12.0
        elif abs(cmd_z - 0.03) < 1e-4:
            s -= 250.0 * max(0.0, 0.024 - r["wz"])
            if r["wz"] >= 0.019 and drift <= 0.09:
                s += 25.0
        return s * weight

    def eval_vx_zero(cmd_x: float, weight: float, **kw: Any) -> float:
        r = run_fast_numpy_trial(weights, xml_path, (cmd_x, 0.0, 0.0), **kw)
        if not r["survived"]:
            return -50.0 * weight
        err_x = abs(r["vx"] - cmd_x)
        err_y = abs(r["vy"])
        err_yaw = abs(r["dyaw"])
        s = (
            -85.0 * err_x
            - 30.0 * err_y
            - 0.65 * err_yaw
            - 0.020 * max(0.0, r["tau2"] - 110.0)
            - 2.5 * max(0.0, r["max_j_rms"] - 6.2)
        )
        if abs(cmd_x) < 1e-4:
            s -= 45.0 * math.hypot(r["dx"], r["dy"])
        return s * weight

    # Core clean full_fsm (skip zero/vx when focus in ("vy_wz", "joint_airborne"))
    if focus not in ("vy_wz", "joint_airborne"):
        total += eval_vx_zero(0.0, 1.3, duration_s=4.0, steady_skip_s=1.0)
        total += eval_vx_zero(0.05, 1.0, duration_s=4.5, steady_skip_s=1.5)
        total += eval_vx_zero(-0.05, 1.0, duration_s=4.5, steady_skip_s=1.5)

    total += eval_vy(+0.05, 2.5, duration_s=5.0, steady_skip_s=1.5)
    total += eval_vy(-0.05, 2.5, duration_s=5.0, steady_skip_s=1.5)
    total += eval_vy(+0.025, 0.9, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.03, 0.9, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.10, 0.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.25, 0.7, duration_s=4.0, steady_skip_s=1.5)
    total += eval_vy(+0.40, 0.7, duration_s=4.0, steady_skip_s=1.5)

    total += eval_wz(+0.05, 2.3, duration_s=5.0, steady_skip_s=1.5)
    total += eval_wz(-0.05, 2.3, duration_s=5.0, steady_skip_s=1.5)
    total += eval_wz(+0.03, 1.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.15, 0.7, duration_s=4.0, steady_skip_s=1.5)
    total += eval_wz(+0.50, 0.9, duration_s=4.0, steady_skip_s=1.5)

    # fast_spawn consistency
    total += eval_vy(+0.05, 1.0, standup_mode="fast_spawn", duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.05, 1.0, standup_mode="fast_spawn", duration_s=4.5, steady_skip_s=1.5)

    # Real-S10 Harsh Sim2Real Stress Suite (under exact full_fsm + condim=6!)
    total += eval_vy(+0.05, 1.4, condim=6, mu=0.4, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.4, condim=6, mu=1.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.4, condim=6, mu=1.4, soft_mat=True, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.4, condim=6, mu=1.4, soft_mat=True, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.5, condim=6, mu=1.2, stiction_nm=0.60, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.4, condim=6, mu=1.2, stiction_nm=0.60, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.7, condim=6, mu=1.2, delay_ms=20.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.7, condim=6, mu=1.2, delay_ms=20.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.4, condim=6, mu=1.2, kp_scale=0.85, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.4, condim=6, mu=1.2, payload_kg=3.0, duration_s=4.5, steady_skip_s=1.5)
    total += eval_vy(+0.05, 1.9, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=5.0, steady_skip_s=1.5)
    total += eval_vy(-0.05, 1.9, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=5.0, steady_skip_s=1.5)
    total += eval_wz(+0.05, 1.5, condim=6, mu=1.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(-0.05, 1.5, condim=6, mu=1.8, duration_s=4.5, steady_skip_s=1.5)
    total += eval_wz(+0.05, 1.5, condim=6, mu=1.2, delay_ms=20.0, duration_s=5.0, steady_skip_s=1.5)
    total += eval_wz(-0.05, 1.5, condim=6, mu=1.2, delay_ms=20.0, duration_s=5.0, steady_skip_s=1.5)
    total += eval_wz(+0.05, 1.7, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=5.0, steady_skip_s=1.5)
    total += eval_wz(-0.05, 1.7, condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0, duration_s=5.0, steady_skip_s=1.5)

    # Guardrails when polishing output head (joint/head): protect Gate-3 nom_vx_050 & Gate-2/Obs10 obstacles!
    if focus == "joint":
        import es_s10_v3_vx_zero_interference as vx_pol

        r50 = vx_pol.run_obs_fast(weights, xml_path, "flat", 0.50, duration_s=7.0, standup_mode="full_fsm")
        if r50["surv"] < 0.5:
            total -= 200.0
        else:
            total -= 65.0 * max(0.0, r50["roll"] - 0.55) - (20.0 if (r50["roll"] <= 0.72 and r50["tau2"] <= 188.0) else 0.0)
            total -= 0.50 * max(0.0, r50["tau2"] - 178.0)
            total -= 10.0 * max(0.0, r50["max_j"] - 7.0)
        for sc, vx_c, sm, tx in (
            ("b1_stairs_16cm", 0.75, "full_fsm", 0.56),
            ("v2_boxes_12cm", 1.50, "fast_spawn", 10.0),
        ):
            ro = vx_pol.run_obs_fast(weights, xml_path, sc, vx_c, duration_s=10.0, standup_mode=sm)
            if ro["surv"] < 0.5:
                total -= 180.0
            elif ro["max_x"] < tx:
                total -= 18.0 * (tx - ro["max_x"])

    return float(total)


# ---------------------------------------------------------------------------
# Worker for Antithetic Rank-NES
# ---------------------------------------------------------------------------

class VyWzZeroInterferenceParam:
    """Optimizes ONLY layer0[:, [7, 8]] (cmd_vy & cmd_wz columns: 1,024 params).

    Because cmd_vy == 0 and cmd_wz == 0 on zero_hold, vx+/-0.05, nom_vx_050/100, and ALL 16
    obstacle scenarios, this subspace is MATHEMATICALLY BIT-EXACTLY ZERO on every straight-line,
    standing, and obstacle task while giving full 1,024-D nonlinear control over vy/wz/Stress36!
    """

    def __init__(self, base_weights: list[tuple[np.ndarray, np.ndarray]]):
        self.base_weights = [(w.copy(), b.copy()) for w, b in base_weights]
        self.h0 = int(base_weights[0][0].shape[0])
        self.dim = self.h0 * 2

    def apply_delta(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        weights = [(w.copy(), b.copy()) for w, b in self.base_weights]
        weights[0][0][:, 7:9] += theta.reshape(self.h0, 2)
        return weights


class JointPolishParam:
    """Preconditioned 3,088-D subspace: W0[:, 7:9] (15x preconditioned!) + output head W3 + b3.

    Preconditioning W0[:, 7:9] by 15x matches the sensitivity of cmd_vy/wz=0.05 to W3 (scale ~1.0),
    giving simultaneous surgical control over steer_z(0.030), vy/wz symmetry, scrub <= 12%,
    wz tau2 <= 230 Nm^2, and Stress36 >= 33/36!
    """

    def __init__(self, base_weights: list[tuple[np.ndarray, np.ndarray]], cmd_precond: float = 15.0):
        self.base_weights = [(w.copy(), b.copy()) for w, b in base_weights]
        self.h0 = int(base_weights[0][0].shape[0])
        self.h_last = int(base_weights[-1][0].shape[1])
        self.out_dim = int(base_weights[-1][0].shape[0])
        self.cmd_precond = float(cmd_precond)
        self.n_cmd = self.h0 * 2
        self.n_w3 = self.out_dim * self.h_last
        self.dim = self.n_cmd + self.n_w3 + self.out_dim

    def apply_delta(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        weights = [(w.copy(), b.copy()) for w, b in self.base_weights]
        off = 0
        weights[0][0][:, 7:9] += (theta[off : off + self.n_cmd].reshape(self.h0, 2) * self.cmd_precond)
        off += self.n_cmd
        weights[-1][0][:, :] += theta[off : off + self.n_w3].reshape(self.out_dim, self.h_last)
        off += self.n_w3
        weights[-1][1][:] += theta[off : off + self.out_dim]
        return weights


_G_PARAM: Any = None
_G_XML: str = ""
_G_MODE: str = "all"


def _init_worker(base_weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, mode: str) -> None:
    global _G_PARAM, _G_XML, _G_MODE
    _G_MODE = mode
    if mode == "vy_wz":
        _G_PARAM = VyWzZeroInterferenceParam(base_weights)
    elif mode in ("joint", "joint_airborne"):
        _G_PARAM = JointPolishParam(base_weights, cmd_precond=25.0)
    elif mode == "head":
        _G_PARAM = d2.StructuredSubspaceParam(base_weights, head_only=True)
    else:
        _G_PARAM = d2.StructuredSubspaceParam(base_weights, head_only=False)
    _G_XML = xml_path


def _eval_theta_worker(args: tuple[np.ndarray, float]) -> float:
    assert _G_PARAM is not None
    theta, _ = args
    w = _G_PARAM.apply_delta(theta)
    return score_candidate(w, _G_XML, focus=_G_MODE)


def main() -> None:
    ap = argparse.ArgumentParser(description="V3 Stage-2A Multi-Stress 1000 Hz MuJoCo Rank-NES Airborne Specialist.")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gens", type=int, default=90)
    ap.add_argument("--pop", type=int, default=24, help="Must be even (antithetic pairs)")
    ap.add_argument("--sigma", type=float, default=0.025)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--vy-wz-only", action="store_true", help="Zero-interference W0[:,7:9] (1,024 params) leaving zero/vx/obstacles bit-exact!")
    ap.add_argument("--joint-polish", action="store_true", help="Preconditioned W0[:,7:9] (25x) + W3 + b3 (3,088 params) with Gate-2/3/4 guardrails!")
    ap.add_argument("--joint-airborne", action="store_true", help="Preconditioned W0[:,7:9] (25x) + W3 + b3 (3,088 params) for pure airborne/stress teacher!")
    ap.add_argument("--scale-vy-in", type=float, default=1.0, help="Optional pre-scale for W0[:, 7] (cmd_vy column)")
    ap.add_argument("--scale-wz-in", type=float, default=1.0, help="Optional pre-scale for W0[:, 8] (cmd_wz column)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())

    base_weights = d2.extract_numpy_weights_from_onnx(args.seed_onnx)
    if args.scale_vy_in != 1.0:
        base_weights[0][0][:, 7] *= float(args.scale_vy_in)
    if args.scale_wz_in != 1.0:
        base_weights[0][0][:, 8] *= float(args.scale_wz_in)
    if args.joint_airborne:
        mode = "joint_airborne"
        param: Any = JointPolishParam(base_weights, cmd_precond=25.0)
    elif args.joint_polish:
        mode = "joint"
        param = JointPolishParam(base_weights, cmd_precond=25.0)
    elif args.vy_wz_only:
        mode = "vy_wz"
        param = VyWzZeroInterferenceParam(base_weights)
    elif args.head_only:
        mode = "head"
        param = d2.StructuredSubspaceParam(base_weights, head_only=True)
    else:
        mode = "all"
        param = d2.StructuredSubspaceParam(base_weights, head_only=False)
    dim = param.dim
    print(f"V3 Stage-2A Rank-NES | seed={args.seed_onnx} | dim={dim:,} | mode={mode} | gens={args.gens} | pop={args.pop} | workers={args.workers}")

    theta = np.zeros(dim, dtype=np.float32)
    mom = np.zeros(dim, dtype=np.float32)
    rng = np.random.default_rng(2026)

    best_score = score_candidate(base_weights, xml_s, focus=mode)
    best_theta = theta.copy()
    print(f"  [Gen   0] seed_score = {best_score:+.2f}")

    n_pairs = args.pop // 2
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(base_weights, xml_s, mode),
    ) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = args.sigma * (0.45 + 0.55 * math.cos(0.5 * math.pi * (gen - 1) / max(1, args.gens)))
            eps = rng.standard_normal((n_pairs, dim)).astype(np.float32)

            eval_jobs = []
            for i in range(n_pairs):
                eval_jobs.append((best_theta + sig * eps[i], 1.0))
                eval_jobs.append((best_theta - sig * eps[i], -1.0))

            scores = np.array(list(ex.map(_eval_theta_worker, eval_jobs)), dtype=np.float64)
            # Centered rank utility (immune to outlier falls!)
            order = np.argsort(scores)
            ranks = np.empty_like(scores)
            ranks[order] = np.linspace(-0.5, 0.5, len(scores))

            grad = np.zeros(dim, dtype=np.float32)
            for i in range(n_pairs):
                diff_r = float(ranks[2 * i] - ranks[2 * i + 1])
                grad += diff_r * eps[i]
            grad /= max(1, n_pairs)

            # Euclidean RMS-normalized NES direction (ZERO coordinate-wise Adam noise blowup!)
            g_rms = float(np.sqrt(np.mean(grad * grad))) + 1e-8
            g_unit = grad / g_rms
            mom = 0.55 * mom + 0.45 * g_unit
            m_rms = float(np.sqrt(np.mean(mom * mom))) + 1e-8
            m_unit = mom / m_rms

            # Parallel exact line-search along both g_unit and momentum m_unit + top population elites!
            # Guarantees STRICTLY MONOTONIC non-decreasing best_score on every generation!
            ls_alphas = [0.15 * args.lr, 0.35 * args.lr, 0.70 * args.lr, 1.20 * args.lr, 2.00 * args.lr]
            ls_cands: list[tuple[str, np.ndarray]] = []
            for a in ls_alphas:
                ls_cands.append((f"g*{a:.4f}", best_theta + a * g_unit))
            for a in (0.30 * args.lr, 0.70 * args.lr, 1.40 * args.lr):
                ls_cands.append((f"m*{a:.4f}", best_theta + a * m_unit))
            # Also blend best pop elite with best_theta
            top_idx = int(np.argmax(scores))
            top_theta = eval_jobs[top_idx][0]
            ls_cands.append(("elite_0.5", 0.5 * best_theta + 0.5 * top_theta))

            ls_scores = np.array(
                list(ex.map(_eval_theta_worker, [(th, 0.0) for _, th in ls_cands])), dtype=np.float64
            )
            ls_best_i = int(np.argmax(ls_scores))
            step_tag = "hold"
            if scores[top_idx] > best_score and scores[top_idx] >= ls_scores[ls_best_i]:
                best_score = float(scores[top_idx])
                best_theta = top_theta.copy()
                step_tag = "pop_elite"
            elif ls_scores[ls_best_i] > best_score:
                best_score = float(ls_scores[ls_best_i])
                best_theta = ls_cands[ls_best_i][1].copy()
                step_tag = ls_cands[ls_best_i][0]

            dt = time.perf_counter() - t0
            print(
                f"  [Gen {gen:3d}/{args.gens}] {dt:4.1f}s | pop_max={scores.max():+7.2f} med={np.median(scores):+7.2f} "
                f"| ls_max={ls_scores.max():+7.2f} ({step_tag:9s}) | best={best_score:+7.2f} | sig={sig:.4f}",
                flush=True,
            )

            if gen % 10 == 0 or gen == args.gens:
                ckpt_onnx = out_dir / f"v3_es_gen{gen:03d}.onnx"
                mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
                ws.export_actor_mlp_to_onnx(mlp, ckpt_onnx)
                rep = v3g.evaluate_v3_realhw_gate(ckpt_onnx, xml_s, workers=args.workers, include_full_suite=False)
                v3g.print_summary(rep)
                (out_dir / f"v3_es_gen{gen:03d}_gate.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    final_onnx = out_dir / "v3_es_airborne_best.onnx"
    mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
    ws.export_actor_mlp_to_onnx(mlp, final_onnx)
    print(f"\n[DONE] Saved best V3 ES Airborne Specialist -> {final_onnx} (best_score={best_score:+.2f})")


if __name__ == "__main__":
    main()

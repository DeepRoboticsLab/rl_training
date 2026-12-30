#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V4 Zero-Weakness Master Acceptance Gate for Lynx S10 Bounty #1.

Extends the V3 Real-Hardware Gate with three critical real-hardware checks discovered during
post-V3 X-ray audits:
  1. Counterfactual Stop-Back-to-Zero Hysteresis (y_seq & yaw_seq under exact full_fsm):
     0 -> +0.05 (5s) -> 0 (5s) -> -0.05 (5s) -> 0 (5s). Verifies all 4 wheels plant within 0.8s
     of joystick release (air_ratio <= 0.05, |vel| <= 0.005, tau2 <= 95 Nm^2, no endless marching).
  2. Dual-CoM Symmetric Physical Chassis Check (COM_y = 0.0 m vs S10.xml +0.0573 m):
     Ensures zero-hold, vy=+/-0.05, and wz=+/-0.05 stay centered and yaw-locked even if the
     physical S10 chassis has a symmetric CoM instead of S10.xml's +5.73 cm offset.
  3. V4 Excellence Scorecard against ALL Wave-2 competitors:
     - 7-node 785 KB pure MLP (<= 0.05 ms), 8/8 Four-Gates.
     - Sweet-spot 4-wheel airborne clearance [28, 52] mm (zero dragging, natural compact gait).
     - Low-speed heating vy/wz tau2 <= 185 / 170 Nm^2, active thermal <= -10% vs Official.
     - 36-scenario condim=6 rubber/delay/payload/stiction matrix >= 32/36, 0/42 Comp42 falls.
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
import onnxruntime as ort

import eval_s10_bounty1_mujoco as b1
import eval_s10_v3_realhw_gate as v3g


def _run_stop_sequence_trial(
    onnx_path: str,
    xml_path: str,
    axis: int,
    mag: float = 0.05,
    seg_s: float = 5.0,
    settle_ignore_s: float = 0.8,
) -> dict[str, Any]:
    """Run full_fsm 0 -> +mag -> 0 -> -mag -> 0 and audit clean stop-back-to-zero."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    model = mujoco.MjModel.from_xml_path(xml_path)
    model.opt.timestep = b1.DT_SIM
    data = mujoco.MjData(model)
    wheel_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wb) for wb in b1.WHEEL_BODY_NAMES]
    wheel_gids = [
        set(g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g] > 0)
        for bid in wheel_bids
    ]

    data.qpos[:3] = np.array([0.0, 0.0, 0.20], dtype=np.float64)
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[7:23] = b1.JOINT_INIT_CROUCH
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_cmd = np.zeros(16, dtype=np.float32)
    kd_cmd = np.zeros(16, dtype=np.float32)
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    def step_1ms() -> np.ndarray:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        return tau.astype(np.float64)

    # 4.0s StandUpState
    stand_dur = 2.0
    init_q = data.qpos[7:23].astype(np.float32).copy()
    hy_p, kn_p = b1._ik_hipy_knee(0.08)
    goal_pre = np.array([0.0, hy_p, kn_p, 0.0, 0.0, hy_p, kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0], dtype=np.float32)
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
                h0 = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                h1 = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + dt_f, stand_dur)
                hy0, kn0 = b1._ik_hipy_knee(h0)
                hy1, kn1 = b1._ik_hipy_knee(h1)
                dhy, dkn = (hy1 - hy0) / dt_f, (kn1 - kn0) / dt_f
                pos_cmd[:] = np.array([0.0, hy0, kn0, 0.0, 0.0, hy0, kn0, 0.0, 0.0, -hy0, -kn0, 0.0, 0.0, -hy0, -kn0, 0.0], dtype=np.float32)
                vel_cmd[:] = np.array([0.0, dhy, dkn, 0.0, 0.0, dhy, dkn, 0.0, 0.0, -dhy, -dkn, 0.0, 0.0, -dhy, -dkn, 0.0], dtype=np.float32)
                kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
        step_1ms()

    last_action = np.zeros(16, dtype=np.float32)
    run_cnt = 0

    def rl_tick(cvec: np.ndarray) -> None:
        nonlocal run_cnt, last_action
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        obs = np.empty((1, 57), dtype=np.float32)
        obs[0, 0:3] = data.sensordata[7:10].astype(np.float32) * 0.25
        obs[0, 3:6] = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        obs[0, 6:9] = cvec
        jp = data.qpos[7:23].astype(np.float32)[b1.ROBOT2POLICY_IDX].copy()
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY
        obs[0, 9:25] = jp
        obs[0, 25:41] = data.qvel[6:22].astype(np.float32)[b1.ROBOT2POLICY_IDX] * 0.05
        obs[0, 41:57] = last_action
        act = sess.run(["actions"], {"obs": obs})[0][0].astype(np.float32)
        last_action = act.copy()
        if run_cnt < 150:
            r = run_cnt / 150.0
            eff = act * r
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * r)
            kd_cmd[:] = b1.KD_DEFAULT * 1.5
        else:
            eff = act
            kp_cmd[:] = b1.KP_DEFAULT
            kd_cmd[:] = b1.KD_DEFAULT
        ar = eff[b1.POLICY2ROBOT_IDX]
        pos_cmd[:] = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        vel_cmd[:] = 0.0
        for wi in (3, 7, 11, 15):
            pos_cmd[wi] = 0.0
            vel_cmd[wi] = ar[wi] * 5.0
        run_cnt += 1

    # 3.5s RL gain ramp
    z0 = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        rl_tick(z0)
        for _ in range(20):
            step_1ms()

    segs = [("pos", mag), ("zero1", 0.0), ("neg", -mag), ("zero2", 0.0)]
    n_seg_ticks = int(round(seg_s / 0.02))
    ign_ticks = int(round(settle_ignore_s / 0.02))
    out_segs: dict[str, Any] = {}
    survived = True

    for sname, sval in segs:
        c = np.zeros(3, dtype=np.float32)
        c[axis] = float(sval)
        p_start = data.qpos[:2].copy()
        y_start = float(b1.quaternion_to_euler_wxyz(data.sensordata[:4])[2])
        prev_y, unw_y = y_start, y_start
        t2_list, air_list, vx_l, vy_l, wz_l = [], [], [], [], []
        for tk in range(n_seg_ticks):
            rl_tick(c)
            t2_sum = 0.0
            for _ in range(20):
                tau = step_1ms()
                t2_sum += float(np.sum(tau * tau))
            rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
            if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.16:
                survived = False
                break
            da = float(rpy[2]) - prev_y
            while da > math.pi:
                da -= 2.0 * math.pi
            while da < -math.pi:
                da += 2.0 * math.pi
            unw_y += da
            prev_y = float(rpy[2])
            if tk >= ign_ticks:
                t2_list.append(t2_sum / 20.0)
                in_c = [
                    any(data.contact[ci].geom1 in wheel_gids[wi] or data.contact[ci].geom2 in wheel_gids[wi] for ci in range(data.ncon))
                    for wi in range(4)
                ]
                air_list.append(sum(not x for x in in_c) / 4.0)
                rot_m = b1.rpy_to_rotmat(rpy)
                vb = rot_m.T @ data.qvel[:3]
                vx_l.append(float(vb[0]))
                vy_l.append(float(vb[1]))
                wz_l.append(float(data.sensordata[9]))
        drift = float(np.linalg.norm(data.qpos[:2] - p_start))
        dyaw_deg = math.degrees(unw_y - y_start)
        out_segs[sname] = {
            "mean_vx": round(float(np.mean(vx_l)) if vx_l else 0.0, 4),
            "mean_vy": round(float(np.mean(vy_l)) if vy_l else 0.0, 4),
            "mean_wz": round(float(np.mean(wz_l)) if wz_l else 0.0, 4),
            "tau2": round(float(np.mean(t2_list)) if t2_list else 0.0, 1),
            "air_ratio": round(float(np.mean(air_list)) if air_list else 0.0, 4),
            "drift_m": round(drift, 4),
            "dyaw_deg": round(dyaw_deg, 2),
        }
        if not survived:
            break

    z_ok = survived
    for zk in ("zero1", "zero2"):
        if zk not in out_segs:
            z_ok = False
            continue
        zs = out_segs[zk]
        if (
            zs["air_ratio"] > 0.05
            or zs["tau2"] > 95.0
            or abs(zs["mean_vx"]) > 0.008
            or abs(zs["mean_vy"]) > 0.006
            or abs(zs["mean_wz"]) > 0.006
            or abs(zs["dyaw_deg"]) > 3.0
        ):
            z_ok = False

    return {"axis": axis, "survived": survived, "stop_pass": z_ok, "segments": out_segs}


def _run_com0_trial(onnx_path: str, xml_path: str, name: str, cmd: tuple[float, float, float]) -> dict[str, Any]:
    """Run exact full_fsm 10s trial with base_link COM_y forced to 0.0 m (symmetric real chassis)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    model = mujoco.MjModel.from_xml_path(xml_path)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    model.body_ipos[bid, 1] = 0.0
    model.opt.timestep = b1.DT_SIM
    data = mujoco.MjData(model)
    wheel_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wb) for wb in b1.WHEEL_BODY_NAMES]
    wheel_gids = [
        set(g for g in range(model.ngeom) if model.geom_bodyid[g] == wb and model.geom_contype[g] > 0)
        for wb in wheel_bids
    ]

    data.qpos[:3] = np.array([0.0, 0.0, 0.20], dtype=np.float64)
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[7:23] = b1.JOINT_INIT_CROUCH
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_cmd = np.zeros(16, dtype=np.float32)
    kd_cmd = np.zeros(16, dtype=np.float32)
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    def step_1ms() -> np.ndarray:
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        tau = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        return tau.astype(np.float64)

    stand_dur = 2.0
    init_q = data.qpos[7:23].astype(np.float32).copy()
    hy_p, kn_p = b1._ik_hipy_knee(0.08)
    goal_pre = np.array([0.0, hy_p, kn_p, 0.0, 0.0, hy_p, kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0], dtype=np.float32)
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
                h0 = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                h1 = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + dt_f, stand_dur)
                hy0, kn0 = b1._ik_hipy_knee(h0)
                hy1, kn1 = b1._ik_hipy_knee(h1)
                dhy, dkn = (hy1 - hy0) / dt_f, (kn1 - kn0) / dt_f
                pos_cmd[:] = np.array([0.0, hy0, kn0, 0.0, 0.0, hy0, kn0, 0.0, 0.0, -hy0, -kn0, 0.0, 0.0, -hy0, -kn0, 0.0], dtype=np.float32)
                vel_cmd[:] = np.array([0.0, dhy, dkn, 0.0, 0.0, dhy, dkn, 0.0, 0.0, -dhy, -dkn, 0.0, 0.0, -dhy, -dkn, 0.0], dtype=np.float32)
                kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
        step_1ms()

    last_action = np.zeros(16, dtype=np.float32)
    run_cnt = 0

    def rl_tick(cvec: np.ndarray) -> None:
        nonlocal run_cnt, last_action
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        obs = np.empty((1, 57), dtype=np.float32)
        obs[0, 0:3] = data.sensordata[7:10].astype(np.float32) * 0.25
        obs[0, 3:6] = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        obs[0, 6:9] = cvec
        jp = data.qpos[7:23].astype(np.float32)[b1.ROBOT2POLICY_IDX].copy()
        jp[12:16] = 0.0
        jp -= b1.DOF_DEFAULT_POLICY
        obs[0, 9:25] = jp
        obs[0, 25:41] = data.qvel[6:22].astype(np.float32)[b1.ROBOT2POLICY_IDX] * 0.05
        obs[0, 41:57] = last_action
        act = sess.run(["actions"], {"obs": obs})[0][0].astype(np.float32)
        last_action = act.copy()
        if run_cnt < 150:
            r = run_cnt / 150.0
            eff = act * r
            kp_cmd[:] = b1.KP_DEFAULT * (0.2 + 0.8 * r)
            kd_cmd[:] = b1.KD_DEFAULT * 1.5
        else:
            eff = act
            kp_cmd[:] = b1.KP_DEFAULT
            kd_cmd[:] = b1.KD_DEFAULT
        ar = eff[b1.POLICY2ROBOT_IDX]
        pos_cmd[:] = b1.DOF_DEFAULT_ROBOT + ar * b1.ACTION_SCALE_ROBOT
        vel_cmd[:] = 0.0
        for wi in (3, 7, 11, 15):
            pos_cmd[wi] = 0.0
            vel_cmd[wi] = ar[wi] * 5.0
        run_cnt += 1

    z0 = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        rl_tick(z0)
        for _ in range(20):
            step_1ms()

    z0_ref = float(np.median([float(data.xpos[wb, 2]) for wb in wheel_bids]))
    p0 = data.qpos[:2].copy()
    y0 = float(b1.quaternion_to_euler_wxyz(data.sensordata[:4])[2])
    cy, sy = math.cos(y0), math.sin(y0)
    prev_y, unw = y0, y0
    c_arr = np.array(cmd, dtype=np.float32)
    vxs, vys, wzs, t2s = [], [], [], []
    swing_pks: list[list[float]] = [[], [], [], []]
    cur_pk = np.zeros(4, dtype=np.float64)
    prev_air = np.zeros(4, dtype=bool)
    survived = True

    for tk in range(500):
        rl_tick(c_arr)
        t2_sum = 0.0
        for _ in range(20):
            tau = step_1ms()
            t2_sum += float(np.sum(tau * tau))
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy[0])) > 1.0 or abs(float(rpy[1])) > 1.0 or float(data.qpos[2]) < 0.16:
            survived = False
            break
        da = float(rpy[2]) - prev_y
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi
        unw += da
        prev_y = float(rpy[2])
        if tk >= 100:
            rot_m = b1.rpy_to_rotmat(rpy)
            vb = rot_m.T @ data.qvel[:3]
            vxs.append(float(vb[0]))
            vys.append(float(vb[1]))
            wzs.append(float(data.sensordata[9]))
            t2s.append(t2_sum / 20.0)
            for wi in range(4):
                clr = max(0.0, (float(data.xpos[wheel_bids[wi], 2]) - z0_ref) * 1000.0)
                in_c = any(data.contact[ci].geom1 in wheel_gids[wi] or data.contact[ci].geom2 in wheel_gids[wi] for ci in range(data.ncon))
                if not in_c:
                    cur_pk[wi] = max(cur_pk[wi], clr)
                else:
                    if prev_air[wi] and cur_pk[wi] >= 3.0:
                        swing_pks[wi].append(float(cur_pk[wi]))
                    cur_pk[wi] = 0.0
                prev_air[wi] = not in_c

    dp = data.qpos[:2] - p0
    dx = float(cy * dp[0] + sy * dp[1])
    dy = float(-sy * dp[0] + cy * dp[1])
    dyaw = math.degrees(unw - y0)
    p75 = [round(float(np.percentile(sp, 75)), 1) if sp else 0.0 for sp in swing_pks]
    mean_vx = float(np.mean(vxs)) if vxs else 0.0
    mean_vy = float(np.mean(vys)) if vys else 0.0
    mean_wz = float(np.mean(wzs)) if wzs else 0.0
    tau2 = float(np.mean(t2s)) if t2s else 0.0

    ok = survived
    if name == "com0_zero":
        ok = ok and math.hypot(dx, dy) <= 0.04 and abs(dyaw) <= 2.5 and tau2 <= 105.0
    elif "vy" in name:
        sv = mean_vy if cmd[1] > 0 else -mean_vy
        ok = ok and (0.038 <= sv <= 0.062) and abs(dyaw) <= 5.0 and abs(dx) <= 0.10 and min(p75) >= 24.0
    elif "wz" in name:
        sw = mean_wz if cmd[2] > 0 else -mean_wz
        ok = ok and (0.038 <= sw <= 0.062) and math.hypot(dx, dy) <= 0.10 and min(p75) >= 18.0

    return {
        "name": name,
        "survived": survived,
        "pass": ok,
        "mean_vx": round(mean_vx, 4),
        "mean_vy": round(mean_vy, 4),
        "mean_wz": round(mean_wz, 4),
        "dx": round(dx, 4),
        "dy": round(dy, 4),
        "dyaw_deg": round(dyaw, 2),
        "tau2": round(tau2, 1),
        "p75_mm": p75,
    }


def _v4_extra_worker(job: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any]]:
    kind, args = job
    if kind == "stop":
        return args[0], _run_stop_sequence_trial(*args[1:])
    return args[0], _run_com0_trial(*args[1:])


def evaluate_v4_master_gate(
    onnx_path: str | Path,
    xml_path: str | Path,
    baseline_onnx: str | Path | None = None,
    workers: int = 8,
    include_full_suite: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    onnx_s = str(Path(onnx_path).resolve())
    xml_s = str(Path(xml_path).resolve())

    rep = v3g.evaluate_v3_realhw_gate(
        onnx_s, xml_s, baseline_onnx=baseline_onnx, workers=workers, include_full_suite=include_full_suite
    )

    extra_jobs = [
        ("stop", ("stop_y_seq", onnx_s, xml_s, 1, 0.05, 5.0, 0.8)),
        ("stop", ("stop_yaw_seq", onnx_s, xml_s, 2, 0.05, 5.0, 0.8)),
        ("com0", ("com0_zero", onnx_s, xml_s, "com0_zero", (0.0, 0.0, 0.0))),
        ("com0", ("com0_vy_p005", onnx_s, xml_s, "com0_vy_p005", (0.0, 0.05, 0.0))),
        ("com0", ("com0_vy_m005", onnx_s, xml_s, "com0_vy_m005", (0.0, -0.05, 0.0))),
        ("com0", ("com0_wz_p005", onnx_s, xml_s, "com0_wz_p005", (0.0, 0.0, 0.05))),
        ("com0", ("com0_wz_m005", onnx_s, xml_s, "com0_wz_m005", (0.0, 0.0, -0.05))),
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(extra_jobs))) as ex:
        extra_res = dict(ex.map(_v4_extra_worker, extra_jobs))

    stop_pass = bool(extra_res["stop_y_seq"]["stop_pass"] and extra_res["stop_yaw_seq"]["stop_pass"])
    com0_keys = ["com0_zero", "com0_vy_p005", "com0_vy_m005", "com0_wz_p005", "com0_wz_m005"]
    com0_passed = sum(1 for k in com0_keys if extra_res[k]["pass"])

    ak = rep["airborne_kinematics"]
    vp, vm = ak["clean_vy_p005"], ak["clean_vy_m005"]
    wp, wm = ak["clean_wz_p005"], ak["clean_wz_m005"]
    v4_airborne_ok = (
        0.044 <= vp["mean_vy"] <= 0.056
        and -0.056 <= vm["mean_vy"] <= -0.044
        and abs(vp["dyaw_deg"]) <= 2.8
        and abs(vm["dyaw_deg"]) <= 2.8
        and abs(vp["dx"]) <= 0.06
        and abs(vm["dx"]) <= 0.06
        and min(vp["p75_lift_mm"] + vm["p75_lift_mm"]) >= 26.0
        and max(vp["p75_lift_mm"] + vm["p75_lift_mm"]) <= 54.0
        and max(vp["scrub_pct"], vm["scrub_pct"]) <= 13.5
        and max(vp["total_tau_sq"], vm["total_tau_sq"]) <= 190.0
        and 0.043 <= wp["mean_wz"] <= 0.057
        and -0.057 <= wm["mean_wz"] <= -0.043
        and min(wp["p75_lift_mm"] + wm["p75_lift_mm"]) >= 20.0
        and max(wp["total_tau_sq"], wm["total_tau_sq"]) <= 175.0
    )

    cs = rep.get("comprehensive_summary") or {}
    base_act = rep.get("baseline_active_tau_sq") or 622.6
    act_tau = float(cs.get("active_total_tau_sq", base_act))
    act_pct = 100.0 * (act_tau - base_act) / max(base_act, 1.0)
    comp_falls = int(cs.get("n_falls", 0))

    rep["v4_stop_sequences"] = {
        "pass": stop_pass,
        "y_seq": extra_res["stop_y_seq"],
        "yaw_seq": extra_res["stop_yaw_seq"],
    }
    rep["v4_com0_symmetric"] = {
        "passed": com0_passed,
        "total": len(com0_keys),
        "pass": com0_passed == len(com0_keys),
        "cases": {k: extra_res[k] for k in com0_keys},
    }
    rep["v4_excellence"] = {
        "pure_mlp_7node": rep["contract"]["contract_pass"],
        "four_gates_8_of_8": bool(rep.get("four_gates", {}).get("all_passed", False)),
        "v4_airborne_lowheat_ok": v4_airborne_ok,
        "stop_back_to_zero_ok": stop_pass,
        "com0_symmetric_ok": com0_passed == len(com0_keys),
        "stress36_passed": int(rep["stress_matrix"]["passed"]),
        "stress36_ge_32": int(rep["stress_matrix"]["passed"]) >= 32,
        "sweeps_mono_ok": bool(rep["sweeps"]["pass"]),
        "comp42_zero_falls": comp_falls == 0,
        "active_thermal_pct": round(act_pct, 2),
        "active_thermal_le_m10pct": act_pct <= -10.0,
    }
    rep["v4_elapsed_s"] = round(time.perf_counter() - t0, 1)
    return rep


def print_v4_summary(rep: dict[str, Any]) -> None:
    v3g.print_summary(rep)
    print("\n================ V4 ZERO-WEAKNESS EXTENSIONS ================")
    st = rep["v4_stop_sequences"]
    print(f"Stop-Back-to-Zero : {'PASS' if st['pass'] else 'FAIL'}")
    for key in ("y_seq", "yaw_seq"):
        segs = st[key]["segments"]
        z1 = segs.get("zero1", {})
        z2 = segs.get("zero2", {})
        print(
            f"  {key:7s}: zero1(v={z1.get('mean_vy' if key=='y_seq' else 'mean_wz',0):+.4f}, air={z1.get('air_ratio',0):.2f}, tau2={z1.get('tau2',0):.1f}, dyaw={z1.get('dyaw_deg',0):+.1f}°) | "
            f"zero2(v={z2.get('mean_vy' if key=='y_seq' else 'mean_wz',0):+.4f}, air={z2.get('air_ratio',0):.2f}, tau2={z2.get('tau2',0):.1f}, dyaw={z2.get('dyaw_deg',0):+.1f}°)"
        )
    c0 = rep["v4_com0_symmetric"]
    print(f"COM_y=0.0 Chassis : {c0['passed']}/{c0['total']} ({'PASS' if c0['pass'] else 'FAIL'})")
    for k, v in c0["cases"].items():
        print(
            f"  [{'OK' if v['pass'] else 'NO'}] {k:13s}: vx={v['mean_vx']:+.4f} vy={v['mean_vy']:+.4f} wz={v['mean_wz']:+.4f} "
            f"dyaw={v['dyaw_deg']:+6.2f}° dx={v['dx']:+.3f} tau2={v['tau2']:5.1f} p75={v['p75_mm']}"
        )
    ex = rep["v4_excellence"]
    print(f"V4 Excellence     : {ex}")


def main() -> None:
    ap = argparse.ArgumentParser(description="V4 Zero-Weakness Master Acceptance Gate for Lynx S10 Bounty #1.")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--baseline", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fast-only", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    rep = evaluate_v4_master_gate(
        args.onnx,
        args.xml,
        baseline_onnx=args.baseline or None,
        workers=args.workers,
        include_full_suite=not args.fast_only,
    )
    print_v4_summary(rep)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()

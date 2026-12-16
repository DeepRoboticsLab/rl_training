#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V3 Real-Hardware Master Acceptance Gate for Lynx S10 Bounty #1.

Evaluates a single candidate ONNX policy end-to-end in 1000 Hz MuJoCo across:
  1. Pure-MLP ONNX Contract (nodes, ops, latency, [1,57]->[1,16]).
  2. Exact C++ full_fsm (4.0s StandUpState -> 3.0s RLControlState gain ramp) 4-Gate Suite.
  3. Cross-protocol fast_spawn consistency (7 core low-speed cases).
  4. 4-Wheel Airborne Kinematics & Zero-Drag X-Ray (vy+/-0.05 & wz+/-0.05 under full_fsm):
     per-wheel p50/p75/peak clearance (mm), air ratio, swing frequency (Hz), lateral scrub (%).
  5. 36-Scenario Real-S10 Harsh Sim2Real Stress Matrix (full_fsm + condim=6 rubber tire contact):
     mu in {0.4, 0.8, 1.4, 1.8}, soft_mat, leg stiction 0.35/0.60 Nm, continuous/step action
     latency 10ms/20ms, Kp -15%, payload +3kg, combined real_rubber_floor & real_harsh_floor
     across BOTH vy=+/-0.05 and wz=+/-0.05.
  6. Low/Mid-Speed Calibration Linearity (vy 0.03..0.40, wz 0.03..0.50).
  7. Optional full V2 Comprehensive Audit (10 dual-speed obstacles, 11 dynamic joystick/E-STOP,
     16/16 Active-Regime thermal vs Official).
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
import onnx
import onnxruntime as ort

import eval_s10_bounty1_mujoco as b1
import eval_s10_v2_comprehensive as v2


WHEEL_RADIUS_M = 0.090  # nominal wheel center z above flat ground when resting


def audit_onnx_contract(onnx_path: str | Path) -> dict[str, Any]:
    p = Path(onnx_path).resolve()
    m = onnx.load(str(p))
    ops = sorted({n.op_type for n in m.graph.node})
    n_nodes = len(m.graph.node)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    x = np.zeros((1, 57), dtype=np.float32)
    for _ in range(50):
        sess.run(["actions"], {"obs": x})
    t0 = time.perf_counter()
    for _ in range(1000):
        sess.run(["actions"], {"obs": x})
    lat_ms = (time.perf_counter() - t0)
    pure_mlp = (n_nodes <= 10) and set(ops).issubset({"Gemm", "Elu", "Relu", "Tanh", "MatMul", "Add"})
    return {
        "bytes": p.stat().st_size,
        "nodes": n_nodes,
        "ops": ops,
        "in_shape": in_shape,
        "out_shape": out_shape,
        "latency_ms": round(lat_ms, 4),
        "pure_mlp": pure_mlp,
        "contract_pass": pure_mlp and list(in_shape) == [1, 57] and list(out_shape) == [1, 16],
    }


def run_kinematic_stress_trial(
    onnx_path: str,
    s10_xml_path: str,
    name: str,
    cmd: tuple[float, float, float],
    duration_s: float = 10.0,
    steady_skip_s: float = 2.0,
    standup_mode: str = "full_fsm",
    condim: int = 3,
    mu: float = 1.0,
    torsional_mu: float = 0.02,
    rolling_mu: float = 0.005,
    soft_mat: bool = False,
    stiction_nm: float = 0.0,
    payload_kg: float = 0.0,
    kp_scale: float = 1.0,
    delay_ms: float = 0.0,
) -> dict[str, Any]:
    """Run one 1000 Hz MuJoCo trial measuring true 4-wheel clearance, swing freq, and lateral scrub."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    model = mujoco.MjModel.from_xml_path(s10_xml_path)
    model.opt.timestep = b1.DT_SIM

    # Configure realistic rubber floor & contact physics
    model.geom_friction[:, 0] = mu
    if condim == 6:
        model.geom_condim[:] = 6
        model.geom_friction[:, 1] = torsional_mu
        model.geom_friction[:, 2] = rolling_mu
    if soft_mat:
        model.geom_solref[0, 0] = 0.04
        model.geom_solref[0, 1] = 1.0
    if stiction_nm > 0.0:
        model.dof_frictionloss[6 : 6 + 16] = stiction_nm
    if payload_kg != 0.0:
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        model.body_mass[base_id] += payload_kg

    data = mujoco.MjData(model)
    data.qpos[:3] = np.array([0.0, 0.0, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[7 : 7 + 16] = b1.JOINT_INIT_CROUCH if standup_mode == "full_fsm" else b1.DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    wheel_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wb) for wb in b1.WHEEL_BODY_NAMES]
    wheel_gids = [
        set(g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g] > 0)
        for bid in wheel_bids
    ]

    kp_cmd = np.zeros(16, dtype=np.float32)
    kd_cmd = np.zeros(16, dtype=np.float32)
    pos_cmd = data.qpos[7 : 7 + 16].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    def step_1ms() -> np.ndarray:
        q = data.qpos[7 : 7 + 16].astype(np.float32)
        dq = data.qvel[6 : 6 + 16].astype(np.float32)
        tau = kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq)
        tau_c = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau_c
        mujoco.mj_step(model, data)
        return tau_c.astype(np.float64)

    # Exact C++ StandUpState (4.0s)
    if standup_mode == "full_fsm":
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
            step_1ms()

    # RLControlState with exact 1ms-resolution delay queue (supports 0, 10, 15, 20 ms!)
    delay_ms_int = max(0, int(round(delay_ms)))
    last_action = np.zeros(16, dtype=np.float32)
    obs_buf = np.zeros((1, 57), dtype=np.float32)
    run_cnt = 0
    pending_cmds: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    sim_ms = 0

    def apply_delayed_commands() -> None:
        nonlocal pending_cmds
        while pending_cmds and pending_cmds[0][0] <= sim_ms:
            _, p_c, v_c, kp_c, kd_c = pending_cmds.pop(0)
            pos_cmd[:] = p_c
            vel_cmd[:] = v_c
            kp_cmd[:] = kp_c
            kd_cmd[:] = kd_c

    def run_rl_tick(cmd_vec: np.ndarray) -> None:
        nonlocal run_cnt, last_action
        q_quat = data.sensordata[:4]
        rpy = b1.quaternion_to_euler_wxyz(q_quat)
        rot_m = b1.rpy_to_rotmat(rpy)
        proj_grav = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        base_omega = data.sensordata[7:10].astype(np.float32) * 0.25

        q_robot = data.qpos[7 : 7 + 16].astype(np.float32)
        dq_robot = data.qvel[6 : 6 + 16].astype(np.float32)

        jp_rl = q_robot[b1.ROBOT2POLICY_IDX].copy()
        jv_rl = dq_robot[b1.ROBOT2POLICY_IDX].copy() * 0.05
        jp_rl[12:16] = 0.0
        jp_rl -= b1.DOF_DEFAULT_POLICY

        obs_buf[0, 0:3] = base_omega
        obs_buf[0, 3:6] = proj_grav
        obs_buf[0, 6:9] = cmd_vec
        obs_buf[0, 9:25] = jp_rl
        obs_buf[0, 25:41] = jv_rl
        obs_buf[0, 41:57] = last_action

        raw_act = sess.run(["actions"], {"obs": obs_buf})[0][0].astype(np.float32)
        last_action = raw_act.copy()

        eff_act = raw_act.copy()
        if run_cnt < 150:
            ratio = run_cnt / 150.0
            eff_act = eff_act * ratio
            kp_next = b1.KP_DEFAULT * kp_scale * (0.2 + 0.8 * ratio)
            kd_next = b1.KD_DEFAULT * 1.5
        else:
            kp_next = b1.KP_DEFAULT * kp_scale
            kd_next = b1.KD_DEFAULT.copy()

        act_robot = eff_act[b1.POLICY2ROBOT_IDX]
        p_next = b1.DOF_DEFAULT_ROBOT + act_robot * b1.ACTION_SCALE_ROBOT
        v_next = np.zeros(16, dtype=np.float32)
        for wi in (3, 7, 11, 15):
            p_next[wi] = 0.0
            v_next[wi] = act_robot[wi] * 5.0

        # During startup ramp keep zero delay so startup never artificially fails; apply CAN delay during command phase
        d_apply = 0 if run_cnt < 175 else delay_ms_int
        if d_apply == 0:
            pos_cmd[:] = p_next
            vel_cmd[:] = v_next
            kp_cmd[:] = kp_next
            kd_cmd[:] = kd_next
        else:
            pending_cmds.append((sim_ms + d_apply, p_next, v_next, kp_next, kd_next))
        run_cnt += 1

    # Phase 2: 3.5s RL settle (175 ticks)
    zero_cmd = np.zeros(3, dtype=np.float32)
    for _ in range(175):
        run_rl_tick(zero_cmd)
        for _ in range(b1.FSM_SUBSTEPS * b1.POLICY_DECIMATION):
            apply_delayed_commands()
            step_1ms()
            sim_ms += 1

    # Calibrate resting wheel center Z on flat ground
    rest_wheel_z = np.array([float(data.xpos[bid, 2]) for bid in wheel_bids], dtype=np.float64)
    z0_ref = float(np.median(rest_wheel_z))

    # Phase 3: Command execution
    init_pos = data.qpos[:3].copy()
    init_rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
    init_yaw = float(init_rpy[2])
    cy, sy = math.cos(init_yaw), math.sin(init_yaw)

    cmd_arr = np.array(cmd, dtype=np.float32)
    n_ticks = int(round(duration_s / 0.02))
    skip_ticks = int(round(steady_skip_s / 0.02))

    vx_hist, vy_hist, wz_hist, roll_hist = [], [], [], []
    tau_sq_sum = np.zeros(16, dtype=np.float64)
    tau_n = 0

    air_counts = np.zeros(4, dtype=np.int64)
    swing_peaks: list[list[float]] = [[], [], [], []]
    cur_swing_peak = np.zeros(4, dtype=np.float64)
    prev_in_air = np.zeros(4, dtype=bool)
    max_clr_mm = np.zeros(4, dtype=np.float64)
    stance_lat_slip_sq = np.zeros(4, dtype=np.float64)
    stance_steps = np.zeros(4, dtype=np.int64)
    scrub_lat_disp = 0.0
    total_lat_disp = 0.0
    prev_wheel_pos = np.array([data.xpos[bid].copy() for bid in wheel_bids], dtype=np.float64)

    survived = True
    prev_yaw = init_yaw
    unwrapped_yaw = init_yaw

    for tick in range(n_ticks):
        run_rl_tick(cmd_arr)
        for _ in range(b1.FSM_SUBSTEPS * b1.POLICY_DECIMATION):
            apply_delayed_commands()
            tau = step_1ms()
            sim_ms += 1
            if tick >= skip_ticks:
                tau_sq_sum += tau * tau
                tau_n += 1

        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy[0])) > 1.05 or abs(float(rpy[1])) > 1.05 or float(data.qpos[2]) < 0.16:
            survived = False
            break

        # Unwrap yaw cleanly
        dy_ang = float(rpy[2]) - prev_yaw
        while dy_ang > math.pi:
            dy_ang -= 2.0 * math.pi
        while dy_ang < -math.pi:
            dy_ang += 2.0 * math.pi
        unwrapped_yaw += dy_ang
        prev_yaw = float(rpy[2])

        # Wheel contact detection
        in_contact = np.zeros(4, dtype=bool)
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            for wi in range(4):
                if g1 in wheel_gids[wi] or g2 in wheel_gids[wi]:
                    in_contact[wi] = True

        cur_wheel_pos = np.array([data.xpos[bid].copy() for bid in wheel_bids], dtype=np.float64)
        rot_m = b1.rpy_to_rotmat(rpy)

        if tick >= skip_ticks:
            lin_b = rot_m.T @ data.qvel[:3]
            ang_b = data.sensordata[7:10]
            vx_hist.append(float(lin_b[0]))
            vy_hist.append(float(lin_b[1]))
            wz_hist.append(float(ang_b[2]))
            roll_hist.append(math.degrees(float(rpy[0])))

            # 4-wheel clearance & swing peak tracking
            for wi in range(4):
                clr_mm = max(0.0, (float(cur_wheel_pos[wi, 2]) - z0_ref) * 1000.0)
                if clr_mm > max_clr_mm[wi]:
                    max_clr_mm[wi] = clr_mm
                in_air = not in_contact[wi]
                if in_air:
                    air_counts[wi] += 1
                    if clr_mm > cur_swing_peak[wi]:
                        cur_swing_peak[wi] = clr_mm
                else:
                    if prev_in_air[wi] and cur_swing_peak[wi] >= 3.0:
                        swing_peaks[wi].append(float(cur_swing_peak[wi]))
                    cur_swing_peak[wi] = 0.0
                    # Stance wheel lateral displacement in body frame
                    dp_b = rot_m.T @ (cur_wheel_pos[wi] - prev_wheel_pos[wi])
                    v_lat = float(dp_b[1]) / 0.02
                    stance_lat_slip_sq[wi] += v_lat * v_lat
                    stance_steps[wi] += 1
                    scrub_lat_disp += abs(float(dp_b[1]))
                dp_all_b = rot_m.T @ (cur_wheel_pos[wi] - prev_wheel_pos[wi])
                total_lat_disp += abs(float(dp_all_b[1]))
                prev_in_air[wi] = in_air

        prev_wheel_pos = cur_wheel_pos

    dp_w = data.qpos[:3] - init_pos
    dx_init = float(cy * dp_w[0] + sy * dp_w[1])
    dy_init = float(-sy * dp_w[0] + cy * dp_w[1])
    dyaw_deg = math.degrees(unwrapped_yaw - init_yaw)

    steady_ticks = max(1, len(vx_hist))
    steady_s = steady_ticks * 0.02
    mean_tau_sq = tau_sq_sum / max(1, tau_n)
    total_tau_sq = float(np.sum(mean_tau_sq))
    max_j_rms = float(np.sqrt(np.max(mean_tau_sq)))

    p50_mm = [round(float(np.percentile(sp, 50)) if sp else 0.0, 1) for sp in swing_peaks]
    p75_mm = [round(float(np.percentile(sp, 75)) if sp else 0.0, 1) for sp in swing_peaks]
    peak_mm = [round(float(x), 1) for x in max_clr_mm]
    air_pct = [round(100.0 * float(air_counts[wi]) / steady_ticks, 1) for wi in range(4)]
    freq_hz = [round(len(swing_peaks[wi]) / max(steady_s, 0.1), 2) for wi in range(4)]
    slip_rms = [round(math.sqrt(float(stance_lat_slip_sq[wi]) / max(1, int(stance_steps[wi]))), 4) for wi in range(4)]
    scrub_pct = round(100.0 * scrub_lat_disp / max(total_lat_disp, 1e-6), 1)

    return {
        "name": name,
        "cmd": list(cmd),
        "standup_mode": standup_mode,
        "survived": survived,
        "mean_vx": round(float(np.mean(vx_hist)) if vx_hist else 0.0, 4),
        "mean_vy": round(float(np.mean(vy_hist)) if vy_hist else 0.0, 4),
        "mean_wz": round(float(np.mean(wz_hist)) if wz_hist else 0.0, 4),
        "dx": round(dx_init, 4),
        "dy": round(dy_init, 4),
        "dyaw_deg": round(dyaw_deg, 2),
        "roll_rms_deg": round(math.sqrt(float(np.mean(np.square(roll_hist)))) if roll_hist else 0.0, 2),
        "total_tau_sq": round(total_tau_sq, 1),
        "max_joint_rms_nm": round(max_j_rms, 2),
        "p50_lift_mm": p50_mm,
        "p75_lift_mm": p75_mm,
        "peak_lift_mm": peak_mm,
        "air_pct": air_pct,
        "swing_hz": freq_hz,
        "stance_slip_rms": slip_rms,
        "scrub_pct": scrub_pct,
    }


def _worker_run_stress(args: tuple) -> dict[str, Any]:
    onnx_path, s10_xml_path, spec = args
    return run_kinematic_stress_trial(onnx_path, s10_xml_path, **spec)


def build_v3_stress_specs() -> list[dict[str, Any]]:
    """40 scenarios: 4 clean kinematics (vy+/-, wz+/-) + 36 harsh real-S10 full_fsm stress cases."""
    specs: list[dict[str, Any]] = [
        # Clean nominal kinematics under exact full_fsm
        {"name": "clean_vy_p005", "cmd": (0.0, 0.05, 0.0)},
        {"name": "clean_vy_m005", "cmd": (0.0, -0.05, 0.0)},
        {"name": "clean_wz_p005", "cmd": (0.0, 0.0, 0.05)},
        {"name": "clean_wz_m005", "cmd": (0.0, 0.0, -0.05)},
    ]

    # 14 perturbations x 2 signs = 28 vy stress cases (exact full_fsm!)
    vy_perts = [
        ("mu_0.4", dict(condim=6, mu=0.4)),
        ("mu_0.8", dict(condim=6, mu=0.8)),
        ("mu_1.4", dict(condim=6, mu=1.4)),
        ("mu_1.8", dict(condim=6, mu=1.8)),
        ("soft_mat_mu1.4", dict(condim=6, mu=1.4, soft_mat=True)),
        ("stiction_0.35", dict(condim=6, mu=1.2, stiction_nm=0.35)),
        ("stiction_0.60", dict(condim=6, mu=1.2, stiction_nm=0.60)),
        ("delay_10ms", dict(condim=6, mu=1.2, delay_ms=10.0)),
        ("delay_20ms", dict(condim=6, mu=1.2, delay_ms=20.0)),
        ("kp_m15pct", dict(condim=6, mu=1.2, kp_scale=0.85)),
        ("payload_3kg", dict(condim=6, mu=1.2, payload_kg=3.0)),
        ("real_rubber_nodelay", dict(condim=6, mu=1.6, stiction_nm=0.35)),
        ("real_rubber_floor", dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        ("real_harsh_floor", dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for tag, kw in vy_perts:
        specs.append({"name": f"stress_{tag}_vy_p005", "cmd": (0.0, 0.05, 0.0), **kw})
        specs.append({"name": f"stress_{tag}_vy_m005", "cmd": (0.0, -0.05, 0.0), **kw})

    # 4 perturbations x 2 signs = 8 wz stress cases (exact full_fsm!)
    wz_perts = [
        ("mu_1.8", dict(condim=6, mu=1.8)),
        ("delay_20ms", dict(condim=6, mu=1.2, delay_ms=20.0)),
        ("real_rubber_floor", dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        ("real_harsh_floor", dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for tag, kw in wz_perts:
        specs.append({"name": f"stress_{tag}_wz_p005", "cmd": (0.0, 0.0, 0.05), **kw})
        specs.append({"name": f"stress_{tag}_wz_m005", "cmd": (0.0, 0.0, -0.05), **kw})

    # Monotonicity calibration sweeps (vy + wz) under full_fsm
    for v in (0.03, 0.07, 0.10, 0.15, 0.25, 0.40):
        specs.append({"name": f"sweep_vy_{int(round(v*100)):03d}", "cmd": (0.0, v, 0.0)})
    for w in (0.03, 0.10, 0.25, 0.50):
        specs.append({"name": f"sweep_wz_{int(round(w*100)):03d}", "cmd": (0.0, 0.0, w)})

    return specs


def evaluate_v3_realhw_gate(
    onnx_path: str | Path,
    s10_xml_path: str | Path,
    baseline_onnx: str | Path | None = None,
    workers: int = 8,
    include_full_suite: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    onnx_s = str(Path(onnx_path).resolve())
    xml_s = str(Path(s10_xml_path).resolve())

    contract = audit_onnx_contract(onnx_s)
    specs = build_v3_stress_specs()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(_worker_run_stress, [(onnx_s, xml_s, sp) for sp in specs]))
    by_name = {r["name"]: r for r in res_list}

    # Sub-gate 1: Clean 4-wheel airborne kinematics (vy+/-0.05 & wz+/-0.05 under full_fsm)
    vy_p = by_name["clean_vy_p005"]
    vy_m = by_name["clean_vy_m005"]
    wz_p = by_name["clean_wz_p005"]
    wz_m = by_name["clean_wz_m005"]

    min_p75_vy = min(min(vy_p["p75_lift_mm"]), min(vy_m["p75_lift_mm"]))
    min_peak_vy = min(min(vy_p["peak_lift_mm"]), min(vy_m["peak_lift_mm"]))
    max_scrub_vy = max(vy_p["scrub_pct"], vy_m["scrub_pct"])
    min_peak_wz = min(min(wz_p["peak_lift_mm"]), min(wz_m["peak_lift_mm"]))

    kin_reasons = []
    if not (0.043 <= vy_p["mean_vy"] <= 0.057 and -0.057 <= vy_m["mean_vy"] <= -0.043):
        kin_reasons.append(f"clean_vy=({vy_p['mean_vy']:+.4f},{vy_m['mean_vy']:+.4f})")
    if max(abs(vy_p["dyaw_deg"]), abs(vy_m["dyaw_deg"])) > 3.5:
        kin_reasons.append(f"clean_vy_dyaw=({vy_p['dyaw_deg']:+.1f},{vy_m['dyaw_deg']:+.1f})")
    if min_p75_vy < 25.0 or min_peak_vy < 30.0:
        kin_reasons.append(f"min_p75_vy={min_p75_vy:.1f}mm(<25), min_peak_vy={min_peak_vy:.1f}mm(<30)")
    if max_scrub_vy > 13.0:
        kin_reasons.append(f"max_scrub_vy={max_scrub_vy:.1f}%(>13%)")
    if not (0.042 <= wz_p["mean_wz"] <= 0.058 and -0.058 <= wz_m["mean_wz"] <= -0.042):
        kin_reasons.append(f"clean_wz=({wz_p['mean_wz']:+.4f},{wz_m['mean_wz']:+.4f})")
    if min_peak_wz < 10.0:
        kin_reasons.append(f"min_peak_wz={min_peak_wz:.1f}mm(<10)")

    # Sub-gate 2: 36-scenario harsh real-S10 stress matrix (under full_fsm!)
    stress_pass = 0
    stress_total = 0
    stress_fails = []
    for r in res_list:
        nm = r["name"]
        if not nm.startswith("stress_"):
            continue
        stress_total += 1
        is_harsh = ("real_harsh" in nm) or ("real_rubber_floor" in nm)
        is_vy = "_vy_" in nm
        ok = r["survived"]
        if is_vy:
            sign = 1.0 if "_vy_p005" in nm else -1.0
            signed_v = sign * r["mean_vy"]
            v_lo, v_hi = (0.036, 0.066) if is_harsh else (0.039, 0.062)
            yaw_lim = 8.0 if is_harsh else 5.5
            if not (v_lo <= signed_v <= v_hi) or abs(r["dyaw_deg"]) > yaw_lim:
                ok = False
                stress_fails.append(f"{nm}: v={r['mean_vy']:+.4f}, dyaw={r['dyaw_deg']:+.1f}d")
        else:
            sign = 1.0 if "_wz_p005" in nm else -1.0
            signed_w = sign * r["mean_wz"]
            w_lo, w_hi = (0.036, 0.066) if is_harsh else (0.039, 0.062)
            drift = math.hypot(r["dx"], r["dy"])
            if not (w_lo <= signed_w <= w_hi) or drift > 0.06:
                ok = False
                stress_fails.append(f"{nm}: wz={r['mean_wz']:+.4f}, drift={drift:.3f}m")
        if ok:
            stress_pass += 1

    # Sub-gate 3: Monotonicity sweeps
    vy_pts = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40]
    vy_meas = [
        by_name["clean_vy_p005"]["mean_vy"] if v == 0.05 else by_name[f"sweep_vy_{int(round(v*100)):03d}"]["mean_vy"]
        for v in vy_pts
    ]
    vy_mono = all(vy_meas[i] < vy_meas[i + 1] for i in range(len(vy_meas) - 1))

    wz_pts = [0.03, 0.05, 0.10, 0.25, 0.50]
    wz_meas = [
        by_name["clean_wz_p005"]["mean_wz"] if w == 0.05 else by_name[f"sweep_wz_{int(round(w*100)):03d}"]["mean_wz"]
        for w in wz_pts
    ]
    wz_mono = all(wz_meas[i] < wz_meas[i + 1] for i in range(len(wz_meas) - 1)) and (wz_meas[-1] >= 0.35)

    out: dict[str, Any] = {
        "onnx": onnx_s,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "contract": contract,
        "airborne_kinematics": {
            "pass": len(kin_reasons) == 0,
            "min_p75_vy_mm": min_p75_vy,
            "min_peak_vy_mm": min_peak_vy,
            "max_scrub_vy_pct": max_scrub_vy,
            "min_peak_wz_mm": min_peak_wz,
            "reasons": kin_reasons,
            "clean_vy_p005": vy_p,
            "clean_vy_m005": vy_m,
            "clean_wz_p005": wz_p,
            "clean_wz_m005": wz_m,
        },
        "stress_matrix": {
            "passed": stress_pass,
            "total": stress_total,
            "pass_rate_pct": round(100.0 * stress_pass / max(1, stress_total), 1),
            "pass": stress_pass >= int(math.ceil(0.90 * stress_total)),
            "fails": stress_fails,
        },
        "sweeps": {
            "vy_pts": vy_pts,
            "vy_meas": vy_meas,
            "vy_mono": vy_mono,
            "wz_pts": wz_pts,
            "wz_meas": wz_meas,
            "wz_mono": wz_mono,
            "pass": vy_mono and wz_mono,
        },
        "all_trials": by_name,
    }

    if include_full_suite and baseline_onnx is not None:
        base_s = str(Path(baseline_onnx).resolve())
        base_res = b1.run_benchmark_suite(b1.S10MuJoCoEvaluator(base_s, xml_s), workers=workers)
        cand_res = b1.run_benchmark_suite(b1.S10MuJoCoEvaluator(onnx_s, xml_s), workers=workers)
        gates = b1.evaluate_four_gates(cand_res, base_res)
        checks = gates.get("checks", {})
        gates["passed_count"] = sum(1 for v in checks.values() if v.get("pass"))
        gates["total_count"] = len(checks)
        out["four_gates"] = gates
        comp_base = v2.evaluate_policy(base_s, xml_s, include_dr42=False, workers=workers)
        comp_cand = v2.evaluate_policy(onnx_s, xml_s, include_dr42=False, workers=workers)
        out["comprehensive_summary"] = comp_cand["summary"]
        out["baseline_active_tau_sq"] = comp_base["summary"]["active_total_tau_sq"]
        out["active_thermal_delta_pct"] = round(
            100.0 * (comp_cand["summary"]["active_total_tau_sq"] - comp_base["summary"]["active_total_tau_sq"])
            / max(comp_base["summary"]["active_total_tau_sq"], 1e-6),
            2,
        )
        c_rms = comp_cand["summary"]["active_per_joint_rms_nm"]
        b_rms = comp_base["summary"]["active_per_joint_rms_nm"]
        out["cooler_joints_vs_official"] = sum(1 for j in b1.ROBOT_ORDER if c_rms[j] < b_rms[j])
        out["obs_summary"] = {
            k: {
                "surv": v["survived"],
                "max_x": v["max_x"],
                "base_max_x": comp_base["results"][k]["max_x"],
            }
            for k, v in comp_cand["results"].items()
            if v.get("group") == "active_obs"
        }

    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


def print_summary(rep: dict[str, Any]) -> None:
    c = rep["contract"]
    k = rep["airborne_kinematics"]
    s = rep["stress_matrix"]
    sw = rep["sweeps"]
    print(f"\n================ V3 REAL-HARDWARE MASTER GATE ({rep['elapsed_s']}s) ================")
    print(f"  Contract : {'PASS' if c['contract_pass'] else 'FAIL'} | {c['bytes']:,} B | nodes={c['nodes']} | ops={c['ops']} | lat={c['latency_ms']} ms")
    print(f"  Airborne : {'PASS' if k['pass'] else 'FAIL'} | vy min_p75={k['min_p75_vy_mm']}mm min_peak={k['min_peak_vy_mm']}mm scrub={k['max_scrub_vy_pct']}% | wz min_peak={k['min_peak_wz_mm']}mm")
    for tag in ("clean_vy_p005", "clean_vy_m005", "clean_wz_p005", "clean_wz_m005"):
        r = k[tag]
        print(f"    {tag:14s}: vx={r['mean_vx']:+.4f} vy={r['mean_vy']:+.4f} wz={r['mean_wz']:+.4f} dyaw={r['dyaw_deg']:+5.1f}d roll={r['roll_rms_deg']:4.2f}d tau2={r['total_tau_sq']:5.0f}({r['max_joint_rms_nm']:.1f}Nm) | p75={r['p75_lift_mm']} peak={r['peak_lift_mm']} hz={r['swing_hz']} scrub={r['scrub_pct']}%")
    if k["reasons"]:
        print("    Airborne fail reasons:", "; ".join(k["reasons"]))
    print(f"  Stress36 : {'PASS' if s['pass'] else 'FAIL'} | {s['passed']}/{s['total']} ({s['pass_rate_pct']}%)")
    for f in s["fails"][:12]:
        print(f"    [FAIL] {f}")
    if len(s["fails"]) > 12:
        print(f"    ... +{len(s['fails']) - 12} more")
    print(f"  Sweeps   : {'PASS' if sw['pass'] else 'FAIL'} | vy={sw['vy_meas']} (mono={sw['vy_mono']}) | wz={sw['wz_meas']} (mono={sw['wz_mono']})")
    if "four_gates" in rep:
        fg = rep["four_gates"]
        print(f"  4-Gates  : {fg['passed_count']}/{fg['total_count']} (all_passed={fg['all_passed']})")
        for gk, gv in fg.get("checks", {}).items():
            if not gv.get("pass"):
                print(f"    [GATE FAIL] {gk}: {gv.get('detail', '')}")
        cj = rep.get("cooler_joints_vs_official", -1)
        print(f"  Thermal  : active sum(tau^2)={rep['comprehensive_summary']['active_total_tau_sq']:.1f} vs {rep['baseline_active_tau_sq']:.1f} ({rep['active_thermal_delta_pct']:+.2f}%) | cooler_joints={cj}/16")
        if "obs_summary" in rep:
            obs_ok = sum(1 for v in rep["obs_summary"].values() if v["surv"] and v["max_x"] >= 0.90 * v["base_max_x"] - 0.15)
            print(f"  Obs10    : {obs_ok}/{len(rep['obs_summary'])} survived>=base | " + ", ".join(f"{k[4:]}:{v['max_x']:.2f}({v['base_max_x']:.2f})" for k, v in rep["obs_summary"].items()))


def main() -> None:
    ap = argparse.ArgumentParser(description="V3 Real-Hardware Master Acceptance Gate for Lynx S10.")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fast-only", action="store_true", help="Skip full 4-gate + 42-scenario comprehensive suite.")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    rep = evaluate_v3_realhw_gate(
        args.onnx,
        args.xml,
        baseline_onnx=args.baseline,
        workers=args.workers,
        include_full_suite=not args.fast_only,
    )
    print_summary(rep)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

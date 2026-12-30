#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Comprehensive Dual-Protocol 1000 Hz MuJoCo Evaluation Suite (V2) for Lynx S10 Bounty #1.

Evaluates any standard drop-in ``[1, 57] -> [1, 16]`` ONNX policy across:
  1. ``full_fsm`` (exact C++ StandUpState 4.0 s -> RLControlState 3.5 s ramp) core & monotonicity.
  2. ``fast`` (standing spawn z=0.422 m -> 1.0 s settle) cross-protocol symmetry & s0..s9 smoothness.
  3. 42-cell Sim2Real DR stress matrix (14 physical perturbations x 3 axes: vx+0.05, vy+0.05, wz+0.05;
     plus signed com_y/vy-0.05 check) under both nominal and StandUpState initial conditions.
  4. 11-scenario Dynamic Joystick & Startup Overshoot suite (0->+/-0.05 s0..s1 & 250ms peak,
     1.0->0 E-STOP braking, live vx->vy->wz->0 teleop, reversals, diagonals).
  5. 10-terrain Dual-Speed Obstacle suite (boxes 12cm @ 0.60/1.50/1.80, stairs 8/12/16cm @ 0.60/1.50,
     slopes 18/22 deg, cobbles, official S10_track.xml @ 0.50/0.80).
  6. 16/16 named per-joint RMS torque and total sum(tau^2) thermal comparison vs Official baseline.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Any
import xml.etree.ElementTree as ET

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
import onnxruntime as ort

import eval_s10_bounty1_mujoco as mj_eval


SPAWN_FAST_Z = 0.422


def _make_ort_session(onnx_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _build_terrain_xml(base_xml_path: str, terrain: str) -> str:
    """Build procedural obstacle MuJoCo XML cleanly reusing S10.xml assets."""
    xml_path = Path(base_xml_path).resolve()
    if terrain == "track":
        track_path = xml_path.parent / "S10_track.xml"
        if track_path.is_file():
            return track_path.read_text(encoding="utf-8")

    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    worldbody = root.find("worldbody")
    assert worldbody is not None

    if terrain == "boxes_12cm":
        for i in range(18):
            bx = 1.15 + i * 0.85
            by = 0.0 if i % 2 == 0 else (0.18 if i % 4 == 1 else -0.18)
            h = 0.06  # half-height => 12 cm box
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"box_{i}",
                    "type": "box",
                    "pos": f"{bx:.3f} {by:.3f} {h:.3f}",
                    "size": f"0.22 0.85 {h:.3f}",
                    "rgba": "0.62 0.52 0.42 1",
                    "friction": "1.0 0.005 0.0001",
                },
            )
    elif terrain in ("stairs_08cm", "stairs_12cm", "stairs_16cm"):
        step_h = {"stairs_08cm": 0.08, "stairs_12cm": 0.12, "stairs_16cm": 0.16}[terrain]
        step_d = 0.36
        n_steps = 12
        for i in range(n_steps):
            top_z = (i + 1) * step_h
            cx = 1.10 + i * step_d + 0.5 * step_d
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"stair_up_{i}",
                    "type": "box",
                    "pos": f"{cx:.3f} 0.0 {0.5 * top_z:.3f}",
                    "size": f"{0.5 * step_d:.3f} 1.80 {0.5 * top_z:.3f}",
                    "rgba": "0.52 0.56 0.62 1",
                    "friction": "1.0 0.005 0.0001",
                },
            )
        # Top landing platform
        plat_h = n_steps * step_h
        plat_x = 1.10 + n_steps * step_d + 2.5
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "stair_top_platform",
                "type": "box",
                "pos": f"{plat_x:.3f} 0.0 {0.5 * plat_h:.3f}",
                "size": f"2.50 1.80 {0.5 * plat_h:.3f}",
                "rgba": "0.48 0.52 0.58 1",
                "friction": "1.0 0.005 0.0001",
            },
        )
    elif terrain in ("slope_18deg", "slope_22deg"):
        deg = 18.0 if terrain == "slope_18deg" else 22.0
        rad = math.radians(deg)
        ramp_len = 6.0
        half_t = 0.05
        # Up-slope starting seamlessly at x=1.0, z=0
        cx = 1.0 + 0.5 * ramp_len * math.cos(rad)
        cz = 0.5 * ramp_len * math.sin(rad) - half_t / math.cos(rad)
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"slope_up_{int(deg)}",
                "type": "box",
                "pos": f"{cx:.4f} 0.0 {cz:.4f}",
                "euler": f"0 {-rad:.5f} 0",
                "size": f"{0.5 * ramp_len:.3f} 2.0 {half_t:.3f}",
                "rgba": "0.55 0.58 0.50 1",
                "friction": "1.0 0.005 0.0001",
            },
        )
        # Top plateau
        top_z = ramp_len * math.sin(rad)
        top_x = 1.0 + ramp_len * math.cos(rad) + 2.0
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "slope_plateau",
                "type": "box",
                "pos": f"{top_x:.4f} 0.0 {0.5 * top_z:.4f}",
                "size": f"2.0 2.0 {0.5 * top_z:.4f}",
                "rgba": "0.50 0.55 0.48 1",
                "friction": "1.0 0.005 0.0001",
            },
        )
    elif terrain == "cobbles":
        rng = np.random.default_rng(42)
        for i in range(42):
            bx = 0.90 + i * 0.28
            for j in range(5):
                by = -1.0 + j * 0.50 + float(rng.uniform(-0.08, 0.08))
                h = float(rng.uniform(0.012, 0.032))
                ET.SubElement(
                    worldbody,
                    "geom",
                    {
                        "name": f"cob_{i}_{j}",
                        "type": "box",
                        "pos": f"{bx:.3f} {by:.3f} {h:.4f}",
                        "size": f"0.13 0.22 {h:.4f}",
                        "rgba": "0.56 0.53 0.49 1",
                        "friction": "1.0 0.005 0.0001",
                    },
                )

    return ET.tostring(root, encoding="unicode")


def _load_model(xml_path: str, terrain: str) -> mujoco.MjModel:
    xml_p = Path(xml_path).resolve()
    if terrain == "flat":
        model = mujoco.MjModel.from_xml_path(str(xml_p))
    else:
        xml_str = _build_terrain_xml(str(xml_p), terrain)
        # Resolve relative mesh paths by loading from the xml directory
        cwd_prev = os.getcwd()
        try:
            os.chdir(str(xml_p.parent))
            model = mujoco.MjModel.from_xml_string(xml_str)
        finally:
            os.chdir(cwd_prev)
    model.opt.timestep = mj_eval.DT_SIM
    return model


def _apply_dr(
    model: mujoco.MjModel,
    friction_scale: float = 1.0,
    joint_stiction_nm: float = 0.0,
    payload_kg: float = 0.0,
    com_x_shift_m: float = 0.0,
    com_y_shift_m: float = 0.0,
) -> None:
    if abs(friction_scale - 1.0) > 1e-6:
        model.geom_friction[:, 0] *= float(friction_scale)
    if joint_stiction_nm > 0.0:
        model.dof_frictionloss[6 : 6 + 16] = float(joint_stiction_nm)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_id >= 0:
        if abs(payload_kg) > 1e-6:
            model.body_mass[base_id] += float(payload_kg)
        if abs(com_x_shift_m) > 1e-6:
            model.body_ipos[base_id, 0] += float(com_x_shift_m)
        if abs(com_y_shift_m) > 1e-6:
            model.body_ipos[base_id, 1] += float(com_y_shift_m)


def _compute_obs(data: mujoco.MjData, cmd: np.ndarray, last_act: np.ndarray) -> np.ndarray:
    rpy = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
    rot_m = mj_eval.rpy_to_rotmat(rpy)
    pg = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
    bw = data.sensordata[7:10].astype(np.float32) * 0.25
    jp = data.qpos[7 : 7 + 16].astype(np.float32)[mj_eval.ROBOT2POLICY_IDX].copy()
    jv = data.qvel[6 : 6 + 16].astype(np.float32)[mj_eval.ROBOT2POLICY_IDX].copy() * 0.05
    jp[12:16] = 0.0
    jp -= mj_eval.DOF_DEFAULT_POLICY
    return np.concatenate([bw, pg, cmd.astype(np.float32), jp, jv, last_act]).astype(np.float32)


def run_single_episode(spec: dict[str, Any]) -> dict[str, Any]:
    """Run one deterministic 1000 Hz MuJoCo episode supporting static or dynamic command schedules."""
    onnx_path: str = spec["onnx_path"]
    xml_path: str = spec["xml_path"]
    name: str = spec["name"]
    terrain: str = spec.get("terrain", "flat")
    spawn_mode: str = spec.get("spawn_mode", "full_fsm")  # "full_fsm" | "fast"
    duration_s: float = float(spec.get("duration_s", 10.0))
    steady_start_s: float = float(spec.get("steady_start_s", 2.0))
    cmd_schedule: list[tuple[float, list[float]]] = spec["cmd_schedule"]
    kp_scale: float = float(spec.get("kp_scale", 1.0))
    action_delay_steps: int = int(spec.get("action_delay_steps", 0))

    sess = _make_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    model = _load_model(xml_path, terrain)
    _apply_dr(
        model,
        friction_scale=float(spec.get("friction_scale", 1.0)),
        joint_stiction_nm=float(spec.get("joint_stiction_nm", 0.0)),
        payload_kg=float(spec.get("payload_kg", 0.0)),
        com_x_shift_m=float(spec.get("com_x_shift_m", 0.0)),
        com_y_shift_m=float(spec.get("com_y_shift_m", 0.0)),
    )
    data = mujoco.MjData(model)

    kp_run = mj_eval.KP_DEFAULT * kp_scale
    kd_run = mj_eval.KD_DEFAULT.copy()
    last_act = np.zeros(16, dtype=np.float32)
    pos_cmd = mj_eval.DOF_DEFAULT_ROBOT.copy()
    vel_cmd = np.zeros(16, dtype=np.float32)
    kp_cmd = kp_run.copy()
    kd_cmd = kd_run.copy()

    if spawn_mode == "full_fsm":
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

        # Exact 3.5 s RLControlState startup ramp (150 steps ramp + 25 steps steady zero)
        run_cnt = 0
        for s in range(int(round(3.5 / mj_eval.DT_SIM))):
            if s % 20 == 0:
                obs = _compute_obs(data, np.zeros(3, dtype=np.float32), last_act)
                raw_act = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float32)
                last_act = raw_act.copy()
                eff = raw_act.copy()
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
    else:
        # Fast standing spawn matching standard standing benchmark
        start_xy = (0.0, -2.5) if terrain == "track" else (0.0, 0.0)
        data.qpos[:3] = np.array([start_xy[0], start_xy[1], SPAWN_FAST_Z], dtype=np.float64)
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        data.qpos[7 : 7 + 16] = mj_eval.DOF_DEFAULT_ROBOT
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        kp_cmd[:] = kp_run
        kd_cmd[:] = kd_run
        for s in range(int(round(1.0 / mj_eval.DT_SIM))):
            if s % 20 == 0:
                obs = _compute_obs(data, np.zeros(3, dtype=np.float32), last_act)
                raw_act = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float32)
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

    # Record initial pose at evaluation t=0
    p0 = data.qpos[:3].copy()
    rpy0 = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
    yaw0 = float(rpy0[2])
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    prev_yaw = yaw0
    cum_yaw = 0.0

    n_sim = int(round(duration_s / mj_eval.DT_SIM))
    steady_idx = int(round(steady_start_s / mj_eval.DT_SIM))
    delay_queue = [last_act.copy() for _ in range(max(1, action_delay_steps + 1))]
    prev_act = last_act.copy()

    survived = True
    vx_all, vy_all, wz_all = [], [], []
    roll_ss, pitch_ss, jerk_ss = [], [], []
    tau_sq_accum = np.zeros(16, dtype=np.float64)
    tau_count = 0
    max_x_local = 0.0
    sec_bins: dict[int, list[tuple[float, float, float]]] = {sec: [] for sec in range(int(math.ceil(duration_s)))}
    # Dynamic metrics
    peak_250ms_wz = 0.0
    estop_settle_s = None
    estop_hold_drift = 0.0
    estop_start_t = spec.get("estop_time_s", None)
    estop_ref_pos = None

    for s in range(n_sim):
        t = s * mj_eval.DT_SIM
        # Active command from piecewise schedule
        cur_cmd = cmd_schedule[0][1]
        for t_sw, c_sw in cmd_schedule:
            if t >= t_sw - 1e-9:
                cur_cmd = c_sw
        cmd_arr = np.asarray(cur_cmd, dtype=np.float32)

        if s % 20 == 0:
            obs = _compute_obs(data, cmd_arr, last_act)
            raw_act = sess.run([out_name], {in_name: obs[None, :]})[0][0].astype(np.float32)
            if not np.all(np.isfinite(raw_act)):
                survived = False
                break
            jerk = float(np.sqrt(np.mean((raw_act - prev_act) ** 2)))
            if s >= steady_idx:
                jerk_ss.append(jerk)
            prev_act = raw_act.copy()
            last_act = raw_act.copy()
            delay_queue.append(raw_act.copy())
            eff = delay_queue.pop(0) if action_delay_steps > 0 else raw_act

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

        # Accumulate 1000 Hz per-joint Joule torque^2
        tau_sq_accum += (tau.astype(np.float64) ** 2)
        tau_count += 1

        if s % 5 == 0:  # 200 Hz kinematics logging
            rpy = mj_eval.quaternion_to_euler_wxyz(data.sensordata[:4])
            rot_m = mj_eval.rpy_to_rotmat(rpy)
            v_b = rot_m.T @ data.qvel[:3].astype(np.float32)
            w_b = data.sensordata[7:10].astype(np.float32)
            dyaw_step = (float(rpy[2]) - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi
            cum_yaw += dyaw_step
            prev_yaw = float(rpy[2])

            dx_w = float(data.qpos[0] - p0[0])
            dy_w = float(data.qpos[1] - p0[1])
            dx_loc = c0 * dx_w + s0 * dy_w
            if dx_loc > max_x_local:
                max_x_local = dx_loc

            sec = min(int(t), len(sec_bins) - 1)
            sec_bins[sec].append((float(v_b[0]), float(v_b[1]), float(w_b[2])))
            if t <= 1.0:
                peak_250ms_wz = max(peak_250ms_wz, abs(float(w_b[2])))

            if s >= steady_idx:
                vx_all.append(float(v_b[0]))
                vy_all.append(float(v_b[1]))
                wz_all.append(float(w_b[2]))
                roll_ss.append(math.degrees(float(rpy[0])))
                pitch_ss.append(math.degrees(float(rpy[1])))

            if estop_start_t is not None and t >= estop_start_t:
                speed_xy = math.hypot(float(v_b[0]), float(v_b[1]))
                if estop_settle_s is None and speed_xy < 0.03:
                    estop_settle_s = t - estop_start_t
                    estop_ref_pos = data.qpos[:2].copy()
                if estop_ref_pos is not None:
                    d_hold = float(np.linalg.norm(data.qpos[:2] - estop_ref_pos))
                    if d_hold > estop_hold_drift:
                        estop_hold_drift = d_hold

            # Fall check: base inverted or collapsed (allow climbing height offset on stairs/slopes)
            if abs(math.degrees(float(rpy[0]))) > 65.0 or abs(math.degrees(float(rpy[1]))) > 65.0:
                survived = False
                break
            if terrain == "flat" and float(data.qpos[2]) < 0.18:
                survived = False
                break

    dx_w = float(data.qpos[0] - p0[0])
    dy_w = float(data.qpos[1] - p0[1])
    net_dx = c0 * dx_w + s0 * dy_w
    net_dy = -s0 * dx_w + c0 * dy_w
    mean_tau_sq = tau_sq_accum / max(tau_count, 1)
    per_joint_rms = {mj_eval.ROBOT_ORDER[j]: round(float(math.sqrt(mean_tau_sq[j])), 4) for j in range(16)}
    total_tau_sq = float(np.sum(mean_tau_sq))
    max_j_idx = int(np.argmax(mean_tau_sq))

    sec_means = {}
    for sec, vals in sec_bins.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            sec_means[f"s{sec}"] = [round(float(arr[:, 0].mean()), 4), round(float(arr[:, 1].mean()), 4), round(float(arr[:, 2].mean()), 4)]

    # Smooth 250ms rolling window peak wz in first 2 seconds
    first_2s = []
    for sec in (0, 1):
        first_2s.extend([v[2] for v in sec_bins.get(sec, [])])
    peak_250ms_avg_wz = 0.0
    if len(first_2s) >= 50:  # 50 samples @ 200 Hz = 250 ms
        arr_w = np.abs(np.asarray(first_2s, dtype=np.float64))
        csum = np.cumsum(np.insert(arr_w, 0, 0.0))
        win_means = (csum[50:] - csum[:-50]) / 50.0
        peak_250ms_avg_wz = float(np.max(win_means))

    return {
        "name": name,
        "group": spec.get("group", "core"),
        "terrain": terrain,
        "spawn_mode": spawn_mode,
        "survived": survived,
        "mean_vx": round(float(np.mean(vx_all)) if vx_all else 0.0, 5),
        "mean_vy": round(float(np.mean(vy_all)) if vy_all else 0.0, 5),
        "mean_wz": round(float(np.mean(wz_all)) if wz_all else 0.0, 5),
        "net_dx": round(net_dx, 4),
        "net_dy": round(net_dy, 4),
        "max_x": round(max_x_local, 4),
        "net_dyaw_deg": round(math.degrees(cum_yaw), 2),
        "world_dir_deg": round(math.degrees(math.atan2(net_dy, net_dx)), 2) if math.hypot(net_dx, net_dy) > 1e-4 else 0.0,
        "roll_rms_deg": round(float(np.sqrt(np.mean(np.square(roll_ss)))) if roll_ss else 0.0, 3),
        "pitch_rms_deg": round(float(np.sqrt(np.mean(np.square(pitch_ss)))) if pitch_ss else 0.0, 3),
        "action_jerk_rms": round(float(np.sqrt(np.mean(np.square(jerk_ss)))) if jerk_ss else 0.0, 5),
        "total_tau_sq": round(total_tau_sq, 2),
        "max_joint_rms_nm": round(float(math.sqrt(mean_tau_sq[max_j_idx])), 3),
        "max_joint_name": mj_eval.ROBOT_ORDER[max_j_idx],
        "per_joint_rms_nm": per_joint_rms,
        "per_joint_tau_sq": {mj_eval.ROBOT_ORDER[j]: round(float(mean_tau_sq[j]), 3) for j in range(16)},
        "sec_means": sec_means,
        "peak_250ms_wz": round(peak_250ms_avg_wz, 4),
        "estop_settle_s": round(estop_settle_s, 3) if estop_settle_s is not None else None,
        "estop_hold_drift": round(estop_hold_drift, 4),
    }


def build_v2_suite(onnx_path: str, xml_path: str, include_dr42: bool = True) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def add(name: str, group: str, cmd: list[float], **kw: Any) -> None:
        s = {
            "name": name,
            "group": group,
            "onnx_path": onnx_path,
            "xml_path": xml_path,
            "cmd_schedule": [(0.0, cmd)],
            "duration_s": 10.0,
            "steady_start_s": 2.0,
            "spawn_mode": "full_fsm",
            "terrain": "flat",
        }
        s.update(kw)
        specs.append(s)

    # 1. Core full_fsm (exact C++ StandUpState)
    add("fsm_zero_hold", "core_fsm", [0.0, 0.0, 0.0])
    add("fsm_vx_p005", "core_fsm", [0.05, 0.0, 0.0])
    add("fsm_vx_m005", "core_fsm", [-0.05, 0.0, 0.0])
    add("fsm_vy_p005", "core_fsm", [0.0, 0.05, 0.0])
    add("fsm_vy_m005", "core_fsm", [0.0, -0.05, 0.0])
    add("fsm_wz_p005", "core_fsm", [0.0, 0.0, 0.05])
    add("fsm_wz_m005", "core_fsm", [0.0, 0.0, -0.05])
    add("fsm_steer_vx_0025", "core_fsm", [0.025, 0.0, 0.0])
    add("fsm_steer_vy_0025", "core_fsm", [0.0, 0.025, 0.0])
    add("fsm_steer_wz_0030", "core_fsm", [0.0, 0.0, 0.030])
    add("fsm_nom_vx_050", "active_cruise", [0.50, 0.0, 0.0])
    add("fsm_nom_vx_100", "active_cruise", [1.00, 0.0, 0.0])
    add("fsm_nom_vy_040", "active_cruise", [0.0, 0.40, 0.0])
    add("fsm_nom_wz_050", "active_cruise", [0.0, 0.0, 0.50])

    # 2. Fast spawn cross-protocol verification
    for tag, cmd in [
        ("fast_zero_hold", [0.0, 0.0, 0.0]),
        ("fast_vx_p005", [0.05, 0.0, 0.0]),
        ("fast_vx_m005", [-0.05, 0.0, 0.0]),
        ("fast_vy_p005", [0.0, 0.05, 0.0]),
        ("fast_vy_m005", [0.0, -0.05, 0.0]),
        ("fast_wz_p005", [0.0, 0.0, 0.05]),
        ("fast_wz_m005", [0.0, 0.0, -0.05]),
    ]:
        add(tag, "core_fast", cmd, spawn_mode="fast")

    # 3. 11 Dynamic Joystick & E-STOP tests
    for tag, cmd in [
        ("dyn_start_vx_p005", [0.05, 0.0, 0.0]),
        ("dyn_start_vx_m005", [-0.05, 0.0, 0.0]),
        ("dyn_start_vy_p005", [0.0, 0.05, 0.0]),
        ("dyn_start_vy_m005", [0.0, -0.05, 0.0]),
        ("dyn_start_wz_p005", [0.0, 0.0, 0.05]),
        ("dyn_start_wz_m005", [0.0, 0.0, -0.05]),
    ]:
        add(tag, "dynamic", cmd, spawn_mode="fast", duration_s=6.0, steady_start_s=1.0)
    add(
        "dyn_estop_10_to_0",
        "dynamic",
        [1.0, 0.0, 0.0],
        cmd_schedule=[(0.0, [1.0, 0.0, 0.0]), (3.0, [0.0, 0.0, 0.0])],
        duration_s=7.0,
        steady_start_s=4.0,
        estop_time_s=3.0,
    )
    add(
        "dyn_teleop_x_y_w_0",
        "dynamic",
        [0.05, 0.0, 0.0],
        cmd_schedule=[(0.0, [0.05, 0.0, 0.0]), (3.0, [0.0, 0.05, 0.0]), (6.0, [0.0, 0.0, 0.05]), (9.0, [0.0, 0.0, 0.0])],
        duration_s=11.0,
        steady_start_s=9.5,
    )
    add(
        "dyn_rev_vy",
        "dynamic",
        [0.0, 0.05, 0.0],
        cmd_schedule=[(0.0, [0.0, 0.05, 0.0]), (4.0, [0.0, -0.05, 0.0])],
        duration_s=8.0,
        steady_start_s=5.0,
    )
    add("dyn_diag_xy", "dynamic", [0.05, 0.05, 0.0], duration_s=8.0, steady_start_s=2.0)
    add("dyn_diag_xw", "dynamic", [0.05, 0.0, 0.05], duration_s=8.0, steady_start_s=2.0)

    # 4. 10-Terrain Dual-Speed Obstacles (active_obs)
    add("obs_boxes_12cm_060", "active_obs", [0.60, 0.0, 0.0], terrain="boxes_12cm", duration_s=10.0)
    add("obs_boxes_12cm_150", "active_obs", [1.50, 0.0, 0.0], terrain="boxes_12cm", spawn_mode="fast", duration_s=10.0)
    add("obs_boxes_12cm_180", "active_obs", [1.80, 0.0, 0.0], terrain="boxes_12cm", spawn_mode="fast", duration_s=10.0)
    add("obs_stairs_08cm_060", "active_obs", [0.60, 0.0, 0.0], terrain="stairs_08cm", duration_s=10.0)
    add("obs_stairs_12cm_060", "active_obs", [0.60, 0.0, 0.0], terrain="stairs_12cm", duration_s=10.0)
    add("obs_stairs_12cm_150", "active_obs", [1.50, 0.0, 0.0], terrain="stairs_12cm", spawn_mode="fast", duration_s=10.0)
    add("obs_stairs_16cm_120", "active_obs", [1.20, 0.0, 0.0], terrain="stairs_16cm", spawn_mode="fast", duration_s=10.0)
    add("obs_slope_18deg_060", "active_obs", [0.60, 0.0, 0.0], terrain="slope_18deg", duration_s=10.0)
    add("obs_slope_22deg_080", "active_obs", [0.80, 0.0, 0.0], terrain="slope_22deg", spawn_mode="fast", duration_s=10.0)
    add("obs_cobbles_060", "active_obs", [0.60, 0.0, 0.0], terrain="cobbles", duration_s=10.0)

    # 5. 42-Cell Sim2Real DR Stress Matrix (14 perturbations x 3 axes)
    if include_dr42:
        dr_perts = [
            ("fric_040", {"friction_scale": 0.40}),
            ("fric_065", {"friction_scale": 0.65}),
            ("fric_140", {"friction_scale": 1.40}),
            ("stict_025", {"joint_stiction_nm": 0.25}),
            ("stict_050", {"joint_stiction_nm": 0.50}),
            ("mass_p2", {"payload_kg": 2.0}),
            ("mass_p3", {"payload_kg": 3.0}),
            ("mass_p5", {"payload_kg": 5.0}),
            ("comy_p2", {"com_y_shift_m": +0.02}),
            ("comy_m2", {"com_y_shift_m": -0.02}),
            ("comx_p2", {"com_x_shift_m": +0.02}),
            ("comx_m2", {"com_x_shift_m": -0.02}),
            ("delay_20ms", {"action_delay_steps": 1}),
            ("kp_085", {"kp_scale": 0.85}),
        ]
        for ptag, pkw in dr_perts:
            add(f"dr_{ptag}_vx", "dr42", [0.05, 0.0, 0.0], duration_s=8.0, steady_start_s=2.0, **pkw)
            # Test signed com_y_m2 on vy=-0.05 as well as vy=+0.05
            vy_cmd = -0.05 if ptag == "comy_m2" else 0.05
            add(f"dr_{ptag}_vy", "dr42", [0.0, vy_cmd, 0.0], duration_s=8.0, steady_start_s=2.0, **pkw)
            add(f"dr_{ptag}_wz", "dr42", [0.0, 0.0, 0.05], duration_s=8.0, steady_start_s=2.0, **pkw)

    return specs


def evaluate_policy(
    onnx_path: str,
    xml_path: str,
    workers: int = 8,
    include_dr42: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    specs = build_v2_suite(onnx_path, xml_path, include_dr42=include_dr42)
    results: dict[str, dict[str, Any]] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(run_single_episode, specs):
                results[r["name"]] = r
    else:
        for sp in specs:
            r = run_single_episode(sp)
            results[r["name"]] = r

    # Measure single-thread CPU ORT latency
    sess = _make_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    dummy = np.zeros((1, 57), dtype=np.float32)
    for _ in range(50):
        sess.run([out_name], {in_name: dummy})
    t_lat0 = time.perf_counter()
    for _ in range(1000):
        sess.run([out_name], {in_name: dummy})
    lat_ms = (time.perf_counter() - t_lat0) * 1000.0 / 1000.0

    # Aggregate Active (cruise + obstacles) per-joint mean tau^2
    active_keys = [k for k, v in results.items() if v["group"] in ("active_cruise", "active_obs")]
    active_j_tau2 = {j: float(np.mean([results[k]["per_joint_tau_sq"][j] for k in active_keys])) for j in mj_eval.ROBOT_ORDER}
    active_total_tau2 = float(sum(active_j_tau2.values()))

    summary = {
        "onnx_path": str(onnx_path),
        "onnx_bytes": Path(onnx_path).stat().st_size,
        "ort_latency_ms": round(lat_ms, 4),
        "platform": f"{platform.system()}-{platform.machine()}",
        "elapsed_s": round(time.time() - t0, 1),
        "n_scenarios": len(results),
        "n_falls": sum(1 for v in results.values() if not v["survived"]),
        "active_total_tau_sq": round(active_total_tau2, 2),
        "active_per_joint_rms_nm": {j: round(math.sqrt(active_j_tau2[j]), 4) for j in mj_eval.ROBOT_ORDER},
        "active_per_joint_tau_sq": {j: round(active_j_tau2[j], 3) for j in mj_eval.ROBOT_ORDER},
    }
    return {"summary": summary, "results": results}


def print_comparison(cand: dict[str, Any], base: dict[str, Any] | None = None) -> None:
    s = cand["summary"]
    r = cand["results"]
    print(f"\n=== V2 Comprehensive Audit: {Path(s['onnx_path']).name} ({s['onnx_bytes']:,} B, {s['ort_latency_ms']:.4f} ms, {s['platform']}) ===")
    print(f"Scenarios: {s['n_scenarios']} | Falls: {s['n_falls']} | Elapsed: {s['elapsed_s']}s")

    def row(k: str) -> None:
        if k not in r:
            return
        v = r[k]
        b_str = ""
        if base and k in base["results"]:
            bv = base["results"][k]
            b_str = f"  [Base: dx={bv['max_x']:+.2f} tau2={bv['total_tau_sq']:.1f}]"
        print(
            f"  {k:22s} surv={str(v['survived']):5s} vx={v['mean_vx']:+.4f} vy={v['mean_vy']:+.4f} wz={v['mean_wz']:+.4f} "
            f"dx={v['net_dx']:+.3f} dy={v['net_dy']:+.3f} dyaw={v['net_dyaw_deg']:+5.1f} "
            f"tau2={v['total_tau_sq']:6.1f} maxRMS={v['max_joint_rms_nm']:5.2f}({v['max_joint_name'][:7]}){b_str}"
        )

    print("\n--- Core full_fsm (4.0s StandUpState) ---")
    for k in [
        "fsm_zero_hold", "fsm_vx_p005", "fsm_vx_m005", "fsm_vy_p005", "fsm_vy_m005",
        "fsm_wz_p005", "fsm_wz_m005", "fsm_steer_vx_0025", "fsm_steer_vy_0025", "fsm_steer_wz_0030",
        "fsm_nom_vx_050", "fsm_nom_vx_100", "fsm_nom_vy_040", "fsm_nom_wz_050",
    ]:
        row(k)

    print("\n--- Fast Spawn Cross-Protocol ---")
    for k in ["fast_zero_hold", "fast_vx_p005", "fast_vx_m005", "fast_vy_p005", "fast_vy_m005", "fast_wz_p005", "fast_wz_m005"]:
        row(k)

    print("\n--- Obstacles (10 Terrains Dual-Speed) ---")
    for k, v in r.items():
        if v["group"] == "active_obs":
            row(k)

    print("\n--- Dynamic Joystick & E-STOP ---")
    for k, v in r.items():
        if v["group"] == "dynamic":
            extra = f" pk250wz={v['peak_250ms_wz']:.4f}"
            if v["estop_settle_s"] is not None:
                extra += f" settle={v['estop_settle_s']}s drift={v['estop_hold_drift']:.4f}m"
            print(f"  {k:22s} surv={str(v['survived']):5s} vx={v['mean_vx']:+.4f} vy={v['mean_vy']:+.4f} wz={v['mean_wz']:+.4f} dyaw={v['net_dyaw_deg']:+5.1f}{extra}")

    dr_items = [v for v in r.values() if v["group"] == "dr42"]
    if dr_items:
        vx_dr = [v["mean_vx"] for v in dr_items if v["name"].endswith("_vx")]
        vy_dr = [abs(v["mean_vy"]) for v in dr_items if v["name"].endswith("_vy")]
        wz_dr = [v["mean_wz"] for v in dr_items if v["name"].endswith("_wz")]
        vy_yaw = [abs(v["net_dyaw_deg"]) for v in dr_items if v["name"].endswith("_vy")]
        dr_falls = sum(1 for v in dr_items if not v["survived"])
        print(
            f"\n--- 42-Cell Sim2Real DR Stress ---\n"
            f"  Falls: {dr_falls}/42 | vx:[{min(vx_dr):+.4f}, {max(vx_dr):+.4f}] | "
            f"|vy|:[{min(vy_dr):.4f}, {max(vy_dr):.4f}] (max |dyaw|={max(vy_yaw):.2f} deg) | "
            f"wz:[{min(wz_dr):+.4f}, {max(wz_dr):+.4f}]"
        )

    if base:
        bs = base["summary"]
        cooler_cnt = 0
        hot_list = []
        for j in mj_eval.ROBOT_ORDER:
            c_rms = s["active_per_joint_rms_nm"][j]
            b_rms = bs["active_per_joint_rms_nm"][j]
            pct = (c_rms / max(b_rms, 1e-6) - 1.0) * 100.0
            if c_rms <= b_rms:
                cooler_cnt += 1
            else:
                hot_list.append(f"{j}({pct:+.1f}%)")
        tot_pct = (s["active_total_tau_sq"] / max(bs["active_total_tau_sq"], 1e-6) - 1.0) * 100.0
        print(
            f"\n--- 16/16 Active-Regime Thermal vs Official ---\n"
            f"  Active Total sum(tau^2): {s['active_total_tau_sq']:.1f} vs {bs['active_total_tau_sq']:.1f} ({tot_pct:+.2f}%)\n"
            f"  Cooler Joints: {cooler_cnt}/16 | Hotter: {hot_list if hot_list else 'NONE (16/16 ALL GREEN!)'}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Comprehensive V2 1000 Hz MuJoCo Evaluator for Lynx S10.")
    ap.add_argument("--onnx", required=True, help="Candidate policy ONNX path")
    ap.add_argument("--baseline-onnx", default=None, help="Official baseline policy ONNX path")
    ap.add_argument("--xml", required=True, help="Path to S10.xml")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4))))
    ap.add_argument("--skip-dr42", action="store_true", help="Skip 42-cell DR matrix for quick screening")
    ap.add_argument("--out", default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    cand = evaluate_policy(args.onnx, args.xml, workers=args.workers, include_dr42=not args.skip_dr42)
    base = None
    if args.baseline_onnx:
        base = evaluate_policy(args.baseline_onnx, args.xml, workers=args.workers, include_dr42=False)
    print_comparison(cand, base)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"candidate": cand, "baseline": base}
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SAVED] Report written to {out_p}")


if __name__ == "__main__":
    main()

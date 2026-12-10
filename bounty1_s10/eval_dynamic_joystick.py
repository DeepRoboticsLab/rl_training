#!/usr/bin/env python3
"""
1000 Hz MuJoCo Dynamic Joystick & Transient Benchmark for DeepRobotics Lynx S10 (Bounty #1 V2).

Tests real-world dynamic teleoperation behaviors that static constant-command suites miss:
  1. 6-Axis Startup Overshoot Audit (0 -> +-0.05 X/Y/Yaw):
     Measures s0..s1.5 moving-average & per-second peak overshoot vs V2 gate (<= 0.075 rad/s
     per-second mean on s0..s1, <= 0.085 250ms peak — directly catching elastic startup kicks!).
  2. Longitudinal Step & E-STOP (0 -> +0.05 -> 0 -> +0.50 -> +1.00 -> 0 E-STOP -> -0.05 -> 0)
  3. Lateral Step & Reversal (0 -> +0.05 -> 0 -> -0.05 -> 0 -> +0.40 -> 0)
  4. Yaw Step & Reversal (0 -> +0.05 -> 0 -> -0.05 -> 0 -> +0.50 -> 0)
  5. Seamless Multi-Axis Low-Speed Jogging (0 -> +X -> +Y -> +Yaw -> -X -> -Y -> -Yaw -> 0)
  6. Low-Speed Diagonal & Slow Circle (0 -> (+0.05,+0.05,0) -> (+0.05,-0.05,0) -> (+0.05,0,+0.05) -> (0.20,0,0.20) -> 0)

Uses exact s10_policy_runner.hpp 50 Hz policy / 1000 Hz PD physics and exact sensor sync
imported from eval/eval_s10_mujoco.py. Portable across Windows & Linux/Colab.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_s10_mujoco as ev


@dataclass
class Segment:
    label: str
    cmd: Tuple[float, float, float]
    duration_s: float
    primary_axis: Optional[str] = None  # "x", "y", "yaw", "xy", "xz", None
    is_estop: bool = False
    check_startup: bool = False


@dataclass
class DynamicScenario:
    name: str
    category: str  # "startup", "profile"
    segments: List[Segment]
    settle_s: float = 2.0


def build_dynamic_scenarios() -> List[DynamicScenario]:
    scenarios: List[DynamicScenario] = []

    # 1. Startup overshoot & step response audit on all 6 single-axis +-0.05 commands
    for name, cmd, axis in [
        ("startup_x_p005", (0.05, 0.0, 0.0), "x"),
        ("startup_x_m005", (-0.05, 0.0, 0.0), "x"),
        ("startup_y_p005", (0.0, 0.05, 0.0), "y"),
        ("startup_y_m005", (0.0, -0.05, 0.0), "y"),
        ("startup_yaw_p005", (0.0, 0.0, 0.05), "yaw"),
        ("startup_yaw_m005", (0.0, 0.0, -0.05), "yaw"),
    ]:
        scenarios.append(DynamicScenario(
            name=name,
            category="startup",
            settle_s=2.0,
            segments=[Segment(label=name, cmd=cmd, duration_s=8.0, primary_axis=axis, check_startup=True)],
        ))

    # 2. Longitudinal step + 1.0 -> 0 E-STOP + reverse low-speed
    scenarios.append(DynamicScenario(
        name="dyn_estop_x",
        category="profile",
        settle_s=2.0,
        segments=[
            Segment("x_p005", (0.05, 0.0, 0.0), 4.0, "x", check_startup=True),
            Segment("stop_1", (0.0, 0.0, 0.0), 3.0, None),
            Segment("x_p050", (0.50, 0.0, 0.0), 4.0, "x"),
            Segment("x_p100", (1.00, 0.0, 0.0), 4.0, "x"),
            Segment("estop_100_to_0", (0.0, 0.0, 0.0), 4.0, None, is_estop=True),
            Segment("x_m005", (-0.05, 0.0, 0.0), 4.0, "x", check_startup=True),
            Segment("stop_final", (0.0, 0.0, 0.0), 3.0, None),
        ],
    ))

    # 3. Lateral step & reversal (+0.05 -> 0 -> -0.05 -> 0 -> +0.40 -> 0)
    scenarios.append(DynamicScenario(
        name="dyn_reversal_y",
        category="profile",
        settle_s=2.0,
        segments=[
            Segment("y_p005", (0.0, 0.05, 0.0), 5.0, "y", check_startup=True),
            Segment("stop_1", (0.0, 0.0, 0.0), 3.0, None),
            Segment("y_m005", (0.0, -0.05, 0.0), 5.0, "y", check_startup=True),
            Segment("stop_2", (0.0, 0.0, 0.0), 3.0, None),
            Segment("y_p040", (0.0, 0.40, 0.0), 4.0, "y"),
            Segment("stop_final", (0.0, 0.0, 0.0), 3.0, None, is_estop=True),
        ],
    ))

    # 4. Yaw step & reversal (+0.05 -> 0 -> -0.05 -> 0 -> +0.50 -> 0)
    scenarios.append(DynamicScenario(
        name="dyn_reversal_yaw",
        category="profile",
        settle_s=2.0,
        segments=[
            Segment("yaw_p005", (0.0, 0.0, 0.05), 5.0, "yaw", check_startup=True),
            Segment("stop_1", (0.0, 0.0, 0.0), 3.0, None),
            Segment("yaw_m005", (0.0, 0.0, -0.05), 5.0, "yaw", check_startup=True),
            Segment("stop_2", (0.0, 0.0, 0.0), 3.0, None),
            Segment("yaw_p050", (0.0, 0.0, 0.50), 4.0, "yaw"),
            Segment("stop_final", (0.0, 0.0, 0.0), 3.0, None, is_estop=True),
        ],
    ))

    # 5. Seamless multi-axis low-speed joystick jogging (no intermediate stops!)
    scenarios.append(DynamicScenario(
        name="dyn_axis_switch_low",
        category="profile",
        settle_s=2.0,
        segments=[
            Segment("jog_x_p005", (0.05, 0.0, 0.0), 4.0, "x", check_startup=True),
            Segment("jog_y_p005", (0.0, 0.05, 0.0), 4.0, "y", check_startup=True),
            Segment("jog_yaw_p005", (0.0, 0.0, 0.05), 4.0, "yaw", check_startup=True),
            Segment("jog_x_m005", (-0.05, 0.0, 0.0), 4.0, "x", check_startup=True),
            Segment("jog_y_m005", (0.0, -0.05, 0.0), 4.0, "y", check_startup=True),
            Segment("jog_yaw_m005", (0.0, 0.0, -0.05), 4.0, "yaw", check_startup=True),
            Segment("stop_final", (0.0, 0.0, 0.0), 3.0, None),
        ],
    ))

    # 6. Low-speed diagonals & curved circle teleop
    scenarios.append(DynamicScenario(
        name="dyn_diag_and_circle",
        category="profile",
        settle_s=2.0,
        segments=[
            Segment("diag_pp", (0.05, 0.05, 0.0), 5.0, "xy"),
            Segment("diag_pm", (0.05, -0.05, 0.0), 5.0, "xy"),
            Segment("curve_low", (0.05, 0.0, 0.05), 5.0, "xz"),
            Segment("circle_slow", (0.20, 0.0, 0.20), 5.0, "xz"),
            Segment("stop_final", (0.0, 0.0, 0.0), 3.0, None),
        ],
    ))

    return scenarios


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    if len(arr) < win:
        return arr.copy()
    c = np.cumsum(np.insert(arr, 0, 0.0))
    return (c[win:] - c[:-win]) / float(win)


def run_dynamic_scenario(args: Tuple[DynamicScenario, str, str, str, str]) -> Dict[str, Any]:
    scen, onnx_path, s10_xml_path, track_xml_path, mesh_dir = args
    cache = ev._get_worker_resources(onnx_path, s10_xml_path, track_xml_path, mesh_dir)
    sess = cache["sess"]
    model = ev._get_terrain_model(cache, "flat", has_perturb=False)
    model.opt.timestep = ev.DT

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, ev.SPAWN_BASE_Z]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = ev.DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    settle_steps = int(round(scen.settle_s / ev.DT))
    seg_bounds: List[Tuple[int, int, Segment]] = []
    cur = settle_steps
    for seg in scen.segments:
        n_st = int(round(seg.duration_s / ev.DT))
        seg_bounds.append((cur, cur + n_st, seg))
        cur += n_st
    total_steps = cur

    last_action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
    goal_pos = ev.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(ev.ACTION_DIM, dtype=np.float64)

    n_eval = total_steps - settle_steps
    vx_tr = np.zeros(n_eval, dtype=np.float64)
    vy_tr = np.zeros(n_eval, dtype=np.float64)
    wz_tr = np.zeros(n_eval, dtype=np.float64)
    pos_tr = np.zeros((n_eval, 3), dtype=np.float64)
    yaw_tr = np.zeros(n_eval, dtype=np.float64)
    roll_tr = np.zeros(n_eval, dtype=np.float64)
    pitch_tr = np.zeros(n_eval, dtype=np.float64)
    tau2_tr = np.zeros(n_eval, dtype=np.float64)
    action_hist: List[np.ndarray] = []

    fallen = False
    nan_detected = False
    seg_idx = 0

    for step in range(total_steps):
        while seg_idx < len(seg_bounds) and step >= seg_bounds[seg_idx][1]:
            seg_idx += 1

        if step % ev.POLICY_DECIMATION == 0:
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_sensorPos(model, data)
            mujoco.mj_sensorVel(model, data)
            R_wb = ev.quat_to_rotmat(data.sensordata[0:4])
            proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            omega = data.sensordata[7:10]
            q_j = data.qpos[7:23]
            dq_j = data.qvel[6:22]
            jpos_rl = q_j[ev.ROBOT2POLICY_IDX].astype(np.float32)
            jpos_rl[12:16] = 0.0
            jpos_rl -= ev.DOF_DEFAULT_POLICY
            jvel_rl = (dq_j[ev.ROBOT2POLICY_IDX] * ev.DOF_VEL_SCALE).astype(np.float32)

            if step < settle_steps or seg_idx >= len(seg_bounds):
                cmd_vec = np.zeros(3, dtype=np.float32)
            else:
                cmd_vec = np.array(seg_bounds[seg_idx][2].cmd, dtype=np.float32)

            obs = np.concatenate([
                (omega * ev.OMEGA_SCALE).astype(np.float32),
                proj_g.astype(np.float32),
                cmd_vec,
                jpos_rl,
                jvel_rl,
                last_action,
            ])[None, :]
            action = sess.run([ev.ONNX_OUTPUT_NAME], {ev.ONNX_INPUT_NAME: obs})[0][0].astype(np.float32)
            if not np.all(np.isfinite(action)):
                nan_detected = True
                action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
            last_action = action.copy()
            if step >= settle_steps:
                action_hist.append(action.copy())

            tmp = action[ev.POLICY2ROBOT_IDX] * ev.ACTION_SCALE_ROBOT + ev.DOF_DEFAULT_ROBOT
            goal_pos = np.where(ev.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
            goal_vel = np.where(ev.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)

        tau_cmd = ev.KP_ROBOT * (goal_pos - data.qpos[7:23]) + ev.KD_ROBOT * (goal_vel - data.qvel[6:22])
        data.ctrl[:] = tau_cmd
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            nan_detected = True
            fallen = True
            break

        if step >= settle_steps:
            idx = step - settle_steps
            R_cur = ev.quat_to_rotmat(data.qpos[3:7])
            v_b = R_cur.T @ data.qvel[0:3]
            r_ang, p_ang, y_ang = ev.rotmat_to_rpy(R_cur)
            vx_tr[idx] = v_b[0]
            vy_tr[idx] = v_b[1]
            wz_tr[idx] = data.qvel[5]
            pos_tr[idx] = data.qpos[0:3]
            yaw_tr[idx] = y_ang
            roll_tr[idx] = r_ang
            pitch_tr[idx] = p_ang
            af = data.actuator_force
            tau2_tr[idx] = float(np.dot(af, af))
            if float(R_cur[2, 2]) < 0.42 or float(data.qpos[2]) < 0.16:
                fallen = True

    yaw_unwrapped = np.unwrap(yaw_tr)
    seg_results: List[Dict[str, Any]] = []

    for s_abs, e_abs, seg in seg_bounds:
        s0 = s_abs - settle_steps
        e0 = e_abs - settle_steps
        vx_s = vx_tr[s0:e0]
        vy_s = vy_tr[s0:e0]
        wz_s = wz_tr[s0:e0]
        yaw_s = yaw_unwrapped[s0:e0]
        pos_s = pos_tr[s0:e0]

        # Steady-state window = [2.0s, end] (or last 50% if segment < 4s)
        ss_off = min(int(round(2.0 / ev.DT)), len(vx_s) // 2)
        ss_vx = float(np.mean(vx_s[ss_off:]))
        ss_vy = float(np.mean(vy_s[ss_off:]))
        ss_wz = float(np.mean(wz_s[ss_off:]))
        dyaw_deg = math.degrees(float(yaw_s[-1] - yaw_s[0]))
        disp_xy = float(np.linalg.norm(pos_s[-1, :2] - pos_s[0, :2]))

        sr: Dict[str, Any] = {
            "label": seg.label,
            "cmd": list(seg.cmd),
            "duration_s": seg.duration_s,
            "primary_axis": seg.primary_axis,
            "ss_vx": round(ss_vx, 5),
            "ss_vy": round(ss_vy, 5),
            "ss_wz": round(ss_wz, 5),
            "dyaw_deg": round(dyaw_deg, 3),
            "disp_xy_m": round(disp_xy, 4),
            "roll_max_deg": round(math.degrees(float(np.max(np.abs(roll_tr[s0:e0])))), 2),
            "pitch_max_deg": round(math.degrees(float(np.max(np.abs(pitch_tr[s0:e0])))), 2),
            "sum_tau2": round(float(np.sum(tau2_tr[s0:e0]) * ev.DT), 1),
        }

        # Startup s0..s1.5 overshoot audit
        if seg.check_startup and seg.primary_axis in ("x", "y", "yaw"):
            sig = {"x": vx_s, "y": vy_s, "yaw": wz_s}[seg.primary_axis]
            cmd_val = {"x": seg.cmd[0], "y": seg.cmd[1], "yaw": seg.cmd[2]}[seg.primary_axis]
            sgn = 1.0 if cmd_val >= 0 else -1.0
            n_sec = int(seg.duration_s)
            per_sec = [round(float(np.mean(sig[k * 1000 : (k + 1) * 1000])), 4) for k in range(n_sec)]
            s0_mean = per_sec[0] if n_sec >= 1 else 0.0
            s1_mean = per_sec[1] if n_sec >= 2 else 0.0
            win_1500 = sig[: min(1500, len(sig))]
            ma250 = _moving_avg(win_1500, 250)
            peak_250ms_abs = float(np.max(np.abs(ma250)))
            peak_raw_abs = float(np.max(np.abs(win_1500)))
            max_s01_abs = max(abs(s0_mean), abs(s1_mean))
            ss_mean = float(np.mean(sig[ss_off:]))
            ss_signed_mag = ss_mean * sgn
            peak_lim = 0.100 if seg.primary_axis == "y" else 0.085
            no_kick = (max_s01_abs <= 0.075) and (peak_250ms_abs <= peak_lim)
            sr.update({
                "per_sec_mean": per_sec,
                "s0_mean": s0_mean,
                "s1_mean": s1_mean,
                "ss_mean": round(ss_mean, 5),
                "max_s01_abs": round(max_s01_abs, 4),
                "peak_250ms_0_15s": round(peak_250ms_abs, 4),
                "peak_raw_0_15s": round(peak_raw_abs, 4),
                "ss_signed_mag": round(ss_signed_mag, 5),
                "startup_no_kick": no_kick,
                "startup_smooth_pass": no_kick and (ss_signed_mag >= 0.032),
            })

        # E-STOP braking metrics (1.0 -> 0 or high-speed -> 0)
        if seg.is_estop:
            speed_norm = np.sqrt(vx_s ** 2 + vy_s ** 2 + (0.25 * wz_s) ** 2)
            # Settling time = earliest t after which speed stays < 0.025 for 0.5s
            settle_t = seg.duration_s
            for idx_t in range(0, len(speed_norm) - 500, 20):
                if float(np.max(speed_norm[idx_t : idx_t + 500])) < 0.025:
                    settle_t = idx_t * ev.DT
                    break
            # True braking excursion = max displacement from start during braking phase
            brake_end = min(len(pos_s), max(int(round(settle_t / ev.DT)), 1000))
            braking_dist = float(np.max(np.linalg.norm(pos_s[:brake_end, :2] - pos_s[0, :2], axis=1)))
            # Post-stop hold drift (last 1.5s)
            hold_start = max(0, len(pos_s) - 1500)
            hold_drift = float(np.linalg.norm(pos_s[-1, :2] - pos_s[hold_start, :2]))
            sr.update({
                "estop_settle_time_s": round(settle_t, 3),
                "estop_braking_dist_m": round(braking_dist, 4),
                "estop_post_hold_drift_m": round(hold_drift, 4),
            })

        seg_results.append(sr)

    if len(action_hist) >= 3:
        A = np.stack(action_hist, axis=0)
        da = np.diff(A, axis=0) / ev.POLICY_DT
        dda = np.diff(A, n=2, axis=0) / (ev.POLICY_DT ** 2)
        action_rate_rms = float(np.sqrt(np.mean(da * da)))
        action_jerk_rms = float(np.sqrt(np.mean(dda * dda)))
    else:
        action_rate_rms = 0.0
        action_jerk_rms = 0.0

    return {
        "name": scen.name,
        "category": scen.category,
        "total_duration_s": round(n_eval * ev.DT, 2),
        "fallen": bool(fallen),
        "nan_detected": bool(nan_detected),
        "roll_rms_deg": round(math.degrees(float(np.sqrt(np.mean(roll_tr ** 2)))), 3),
        "pitch_rms_deg": round(math.degrees(float(np.sqrt(np.mean(pitch_tr ** 2)))), 3),
        "roll_max_deg": round(math.degrees(float(np.max(np.abs(roll_tr)))), 2),
        "pitch_max_deg": round(math.degrees(float(np.max(np.abs(pitch_tr)))), 2),
        "action_rate_rms": round(action_rate_rms, 3),
        "action_jerk_rms": round(action_jerk_rms, 1),
        "total_sum_tau2": round(float(np.sum(tau2_tr) * ev.DT), 1),
        "segments": seg_results,
    }


def build_dynamic_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    rmap = {r["name"]: r for r in results}
    falls = sum(1 for r in results if r["fallen"])
    nans = sum(1 for r in results if r["nan_detected"])

    startup_axes = {}
    max_yaw_s01 = 0.0
    max_yaw_250ms = 0.0
    yaw_both_moving = True
    all_startup_smooth = True
    for k in ["startup_x_p005", "startup_x_m005", "startup_y_p005", "startup_y_m005", "startup_yaw_p005", "startup_yaw_m005"]:
        if k in rmap:
            seg = rmap[k]["segments"][0]
            startup_axes[k] = {
                "s0_mean": seg["s0_mean"],
                "s1_mean": seg["s1_mean"],
                "ss_mean": seg["ss_mean"],
                "max_s01_abs": seg["max_s01_abs"],
                "peak_250ms_0_15s": seg["peak_250ms_0_15s"],
                "ss_signed_mag": seg["ss_signed_mag"],
                "dyaw_deg": seg["dyaw_deg"],
                "no_kick": seg["startup_no_kick"],
                "smooth_pass": seg["startup_smooth_pass"],
            }
            all_startup_smooth = all_startup_smooth and seg["startup_smooth_pass"]
            if "yaw" in k:
                max_yaw_s01 = max(max_yaw_s01, seg["max_s01_abs"])
                max_yaw_250ms = max(max_yaw_250ms, seg["peak_250ms_0_15s"])
                yaw_both_moving = yaw_both_moving and (seg["ss_signed_mag"] >= 0.032)

    estop_info = {}
    if "dyn_estop_x" in rmap:
        es = next((s for s in rmap["dyn_estop_x"]["segments"] if s["label"] == "estop_100_to_0"), None)
        if es:
            estop_info = {
                "settle_time_s": es["estop_settle_time_s"],
                "braking_dist_m": es["estop_braking_dist_m"],
                "post_hold_drift_m": es["estop_post_hold_drift_m"],
            }

    # Additional dynamic profile highlights
    jog_min_signed = None
    if "dyn_axis_switch_low" in rmap:
        mags = [
            s["ss_signed_mag"]
            for s in rmap["dyn_axis_switch_low"]["segments"]
            if "ss_signed_mag" in s
        ]
        if mags:
            jog_min_signed = round(min(mags), 4)

    yaw_rebound_deg = None
    if "dyn_reversal_yaw" in rmap:
        s1 = next((s for s in rmap["dyn_reversal_yaw"]["segments"] if s["label"] == "stop_1"), None)
        if s1:
            yaw_rebound_deg = s1["dyaw_deg"]

    circle_info = {}
    if "dyn_diag_and_circle" in rmap:
        cs = next((s for s in rmap["dyn_diag_and_circle"]["segments"] if s["label"] == "circle_slow"), None)
        if cs:
            circle_info = {"ss_vx": cs["ss_vx"], "ss_wz": cs["ss_wz"], "dyaw_deg": cs["dyaw_deg"]}

    return {
        "total_scenarios": len(results),
        "total_falls": falls,
        "total_nans": nans,
        "startup_all6_smooth_pass": (falls == 0) and all_startup_smooth,
        "max_yaw_s01_abs_rad_s": round(max_yaw_s01, 4),
        "max_yaw_peak_250ms_rad_s": round(max_yaw_250ms, 4),
        "yaw_startup_kick_pass": (falls == 0) and yaw_both_moving and (max_yaw_s01 <= 0.075) and (max_yaw_250ms <= 0.085),
        "estop_100_to_0": estop_info,
        "jog_min_signed_speed": jog_min_signed,
        "yaw_stop1_rebound_deg": yaw_rebound_deg,
        "circle_slow": circle_info,
        "startup_axes": startup_axes,
        "overall_dynamic_pass": (falls == 0) and (nans == 0) and all_startup_smooth,
    }


def render_dynamic_md(report: Dict[str, Any], compare_reports: Optional[List[Tuple[str, Dict[str, Any]]]] = None) -> str:
    lines: List[str] = []
    c = report["contract"]
    s = report["summary"]
    lines.append("# DeepRobotics Lynx S10 — 1000 Hz Dynamic Joystick & Startup Overshoot Benchmark\n")
    lines.append(f"- **Policy**: `{c['policy_path']}` (CPU latency `{c['cpu_latency_ms']:.3f} ms`)")
    lines.append(f"- **Safety**: Falls = `{s['total_falls']}/{s['total_scenarios']}`, NaNs = `{s['total_nans']}`")
    lines.append(f"- **V2 Startup Kick Gate (`max |wz(s0..s1)| <= 0.075`, `250ms peak <= 0.085`)**: "
                 f"**{'PASS' if s['yaw_startup_kick_pass'] else 'FAIL'}** "
                 f"(max `|wz(s0..s1)| = {s['max_yaw_s01_abs_rad_s']:.4f}`, 250ms peak = `{s['max_yaw_peak_250ms_rad_s']:.4f}`)")
    if s["estop_100_to_0"]:
        es = s["estop_100_to_0"]
        lines.append(f"- **E-STOP (`1.0 -> 0.0 m/s`)**: settle `{es['settle_time_s']:.2f}s`, "
                     f"braking dist `{es['braking_dist_m']:.3f}m`, post-stop hold drift `{es['post_hold_drift_m']:.4f}m`")
    lines.append("")

    # Optional side-by-side comparison table across multiple policies (e.g. Factory vs V1 vs V2)
    if compare_reports:
        lines.append("## 0. Side-by-Side Dynamic Benchmark Comparison\n")
        cols = [lbl for lbl, _ in compare_reports]
        lines.append("| Metric | " + " | ".join(cols) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(cols)) + " |")
        rows_spec = [
            ("Total Falls (11 scenarios)", lambda r: f"{r['summary']['total_falls']}"),
            ("Startup `yaw+0.05` `s0 / s1 / ss` (rad/s)", lambda r: f"{r['summary']['startup_axes']['startup_yaw_p005']['s0_mean']:+.3f} / {r['summary']['startup_axes']['startup_yaw_p005']['s1_mean']:+.3f} / {r['summary']['startup_axes']['startup_yaw_p005']['ss_mean']:+.3f}"),
            ("Startup `yaw-0.05` `s0 / s1 / ss` (rad/s)", lambda r: f"{r['summary']['startup_axes']['startup_yaw_m005']['s0_mean']:+.3f} / {r['summary']['startup_axes']['startup_yaw_m005']['s1_mean']:+.3f} / {r['summary']['startup_axes']['startup_yaw_m005']['ss_mean']:+.3f}"),
            ("Max `|wz(s0..s1)|` (`<= 0.075` & moving)", lambda r: f"{r['summary']['max_yaw_s01_abs_rad_s']:.4f} ({'PASS' if r['summary']['yaw_startup_kick_pass'] else 'FAIL'})"),
            ("Max Yaw 250ms Peak (`<= 0.085` gate)", lambda r: f"{r['summary']['max_yaw_peak_250ms_rad_s']:.4f}"),
            ("Startup `y+0.05` `s0 / s1 / ss` (m/s)", lambda r: f"{r['summary']['startup_axes']['startup_y_p005']['s0_mean']:+.3f} / {r['summary']['startup_axes']['startup_y_p005']['s1_mean']:+.3f} / {r['summary']['startup_axes']['startup_y_p005']['ss_mean']:+.3f}"),
            ("Startup `y-0.05` `s0 / s1 / ss` (m/s)", lambda r: f"{r['summary']['startup_axes']['startup_y_m005']['s0_mean']:+.3f} / {r['summary']['startup_axes']['startup_y_m005']['s1_mean']:+.3f} / {r['summary']['startup_axes']['startup_y_m005']['ss_mean']:+.3f}"),
            ("Seamless 6-Axis Jog Min Active Speed", lambda r: f"{r['summary']['jog_min_signed_speed']:+.4f}" if r['summary'].get('jog_min_signed_speed') is not None else "n/a"),
            ("Yaw `+0.05 -> 0` Stop Rebound (deg)", lambda r: f"{r['summary']['yaw_stop1_rebound_deg']:+.2f}" if r['summary'].get('yaw_stop1_rebound_deg') is not None else "n/a"),
            ("Slow Circle `(0.20,0,0.20)` `vx / wz`", lambda r: f"{r['summary']['circle_slow']['ss_vx']:+.3f} / {r['summary']['circle_slow']['ss_wz']:+.3f}" if r['summary'].get('circle_slow') else "n/a"),
            ("E-STOP `1.0->0` Settle Time (s)", lambda r: f"{r['summary']['estop_100_to_0']['settle_time_s']:.2f}s"),
            ("E-STOP `1.0->0` Peak Braking Dist (m)", lambda r: f"{r['summary']['estop_100_to_0']['braking_dist_m']:.3f}m"),
            ("E-STOP Post-Stop 1.5s Hold Drift (m)", lambda r: f"{r['summary']['estop_100_to_0']['post_hold_drift_m']:.4f}m"),
        ]
        for label, fn in rows_spec:
            vals = [fn(rep) for _, rep in compare_reports]
            lines.append(f"| {label} | " + " | ".join(vals) + " |")
        lines.append("")

    # Section 1: Startup overshoot table
    lines.append("## 1. Single-Axis `0 -> ±0.05` Startup Overshoot Audit (`s0..s1.5` vs `s2..s8`)\n")
    lines.append("| Axis | `s0` Mean | `s1` Mean | `max(|s0|,|s1|)` | 250ms Peak (0–1.5s) | SS (2–8s) | 8s `dyaw` (deg) | Smooth & Moving |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in report["scenarios"]:
        if r["category"] != "startup":
            continue
        seg = r["segments"][0]
        st = "PASS" if seg["startup_smooth_pass"] else "**FAIL**"
        lines.append(
            f"| `{r['name']}` | {seg['s0_mean']:+.4f} | {seg['s1_mean']:+.4f} | {seg['max_s01_abs']:.4f} | "
            f"{seg['peak_250ms_0_15s']:.4f} | {seg['ss_mean']:+.4f} | {seg['dyaw_deg']:+.2f} | {st} |"
        )
    lines.append("")

    # Section 2: Dynamic teleop profiles
    lines.append("## 2. Dynamic Teleop Profiles (Step, Reversal, E-STOP, Jogging, Diagonal/Circle)\n")
    for r in report["scenarios"]:
        if r["category"] != "profile":
            continue
        lines.append(
            f"### `{r['name']}` ({r['total_duration_s']}s | fallen=`{r['fallen']}` | "
            f"roll/pitch max=`{r['roll_max_deg']}/{r['pitch_max_deg']} deg` | jerk=`{r['action_jerk_rms']}` | sum_tau2=`{r['total_sum_tau2']}`)\n"
        )
        lines.append("| Segment | Cmd `(vx,vy,wz)` | Dur | SS `(vx, vy, wz)` | `dyaw` (deg) | Disp (m) | Max R/P (deg) | Notes |")
        lines.append("| --- | --- | ---: | --- | ---: | ---: | --- | --- |")
        for seg in r["segments"]:
            cmd_s = f"({seg['cmd'][0]:+.2f},{seg['cmd'][1]:+.2f},{seg['cmd'][2]:+.2f})"
            ss_s = f"({seg['ss_vx']:+.3f},{seg['ss_vy']:+.3f},{seg['ss_wz']:+.3f})"
            notes = []
            if "max_s01_abs" in seg:
                notes.append(f"s01={seg['max_s01_abs']:.3f} pk250={seg['peak_250ms_0_15s']:.3f}")
            if "estop_settle_time_s" in seg:
                notes.append(f"settle={seg['estop_settle_time_s']:.2f}s hold={seg['estop_post_hold_drift_m']:.4f}m")
            lines.append(
                f"| `{seg['label']}` | `{cmd_s}` | {seg['duration_s']:.0f}s | `{ss_s}` | "
                f"{seg['dyaw_deg']:+.2f} | {seg['disp_xy_m']:.3f} | {seg['roll_max_deg']:.1f}/{seg['pitch_max_deg']:.1f} | {'; '.join(notes)} |"
            )
        lines.append("")

    return "\n".join(lines)


def evaluate_policy(policy_path: Path, sdk_dir: Path, workers: int) -> Dict[str, Any]:
    assets = ev.get_s10_asset_paths(sdk_dir)
    contract = ev.validate_onnx_contract(policy_path)
    if not contract["contract_ok"]:
        raise RuntimeError(f"ONNX contract failed for {policy_path}: {contract['errors']}")

    t0 = time.perf_counter()
    scenarios = build_dynamic_scenarios()
    task_args = [
        (sc, str(policy_path), str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))
        for sc in scenarios
    ]
    if workers <= 1:
        results = [run_dynamic_scenario(ta) for ta in task_args]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_dynamic_scenario, task_args))

    return {
        "schema_version": "1.0-dynamic",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "env": {
            "platform": f"{platform.system()} {platform.machine()}",
            "mujoco_version": mujoco.__version__,
        },
        "contract": contract,
        "summary": build_dynamic_summary(results),
        "scenarios": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="1000 Hz MuJoCo Dynamic Joystick Benchmark for Lynx S10.")
    parser.add_argument("--policy", type=str, default=None, help="Path to policy.onnx (default: official factory).")
    parser.add_argument("--label", type=str, default=None, help="Display label for this policy in comparison tables.")
    parser.add_argument("--compare", type=str, nargs="*", default=None,
                        help="Optional list of label=json_path pairs to include in side-by-side comparison table.")
    parser.add_argument("--sdk-deploy-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-md", type=str, default=None)
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()

    sdk_dir = ev.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = ev.get_s10_asset_paths(sdk_dir)
    policy_path = Path(args.policy).resolve() if args.policy else assets["factory_onnx"]

    report = evaluate_policy(policy_path, sdk_dir, args.workers)
    comp_list: Optional[List[Tuple[str, Dict[str, Any]]]] = None
    if args.compare:
        comp_list = []
        for item in args.compare:
            lbl, jpath = item.split("=", 1)
            comp_list.append((lbl, json.loads(Path(jpath).read_text(encoding="utf-8"))))
        comp_list.append((args.label or policy_path.stem, report))

    md = render_dynamic_md(report, comp_list)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval_dynamic_joystick] Saved JSON -> {p}", flush=True)
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
        print(f"[eval_dynamic_joystick] Saved Markdown -> {p}", flush=True)
    else:
        print(md)
    print(f"[eval_dynamic_joystick] Done in {report['elapsed_s']:.1f}s | falls={report['summary']['total_falls']} | "
          f"yaw_s01_max={report['summary']['max_yaw_s01_abs_rad_s']:.4f} | yaw_pk250={report['summary']['max_yaw_peak_250ms_rad_s']:.4f}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

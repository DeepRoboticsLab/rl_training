#!/usr/bin/env python3
"""
1000 Hz MuJoCo Lateral Sim-to-Real Physics X-Ray for DeepRobotics Lynx S10 (V3 Sprint).

Diagnoses WHY a policy loses lateral tracking accuracy on real S10 hardware:
  Part 1: Per-wheel kinematics, ground clearance, airborne stepping vs stance lateral
          wheel slip/drag (contact-patch scrubbing), gait phase symmetry, vy(t) waveform
          stability, and joint torque profiles on low_y_p005, low_y_m005, and sweep_y.
  Part 2: Harsh Real-S10 Lateral Stress Matrix on Y=+0.05 and Y=-0.05:
          - Floor friction mu in {0.4, 0.8, 1.0, 1.4, 1.8, 2.2}
          - Torsional & rolling rubber tire friction (condim=6) + soft rubber mat (solref)
          - Leg joint Coulomb friction (0.3, 0.6, 1.0, 1.5 Nm) + motor armature
          - PD stiffness sag (-10%, -20%), action delay (10ms, 20ms, 30ms), payload (+3/+5kg), COM Y-shift
          - Real-floor compound combos (real_rubber_floor, real_harsh_floor, real_slick_delay)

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
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_s10_mujoco as ev

WHEEL_BODIES = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
WHEEL_LABELS = ["FL", "FR", "HL", "HR"]
LEG_DOF_IDX = [6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]
WHEEL_DOF_IDX = [9, 13, 17, 21]


@dataclass
class LatScenario:
    name: str
    section: str  # "kinematics", "sweep_y", "stress_pos", "stress_neg"
    cmd: Tuple[float, float, float]
    duration_s: float = 10.0
    settle_s: float = 2.0
    ss_start_s: float = 2.0
    # Physical perturbations
    friction: Optional[float] = None
    condim6: bool = False
    fric_torsional: Optional[float] = None
    fric_rolling: Optional[float] = None
    floor_solref: Optional[Tuple[float, float]] = None
    leg_frictionloss: float = 0.0
    wheel_frictionloss: float = 0.0
    leg_armature: float = 0.0
    wheel_armature: float = 0.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    delay_ms: int = 0
    payload_kg: float = 0.0
    com_shift_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_scale: float = 1.0


def build_part1_scenarios() -> List[LatScenario]:
    scens: List[LatScenario] = [
        LatScenario("low_y_p005", "kinematics", (0.0, 0.05, 0.0), duration_s=10.0),
        LatScenario("low_y_m005", "kinematics", (0.0, -0.05, 0.0), duration_s=10.0),
    ]
    for v in [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40]:
        scens.append(LatScenario(f"sweep_y_{v:.2f}", "sweep_y", (0.0, v, 0.0), duration_s=10.0))
    return scens


def build_stress_conditions() -> List[Tuple[str, Dict[str, Any]]]:
    return [
        ("clean_mu1.0", {}),
        ("mu_0.4", {"friction": 0.4}),
        ("mu_0.8", {"friction": 0.8}),
        ("mu_1.4", {"friction": 1.4}),
        ("mu_1.8", {"friction": 1.8}),
        ("mu_2.2", {"friction": 2.2}),
        ("torsional_rubber_mu1.4", {"friction": 1.4, "condim6": True, "fric_torsional": 0.08, "fric_rolling": 0.01}),
        ("soft_mat_mu1.4", {"friction": 1.4, "floor_solref": (0.04, 0.85)}),
        ("leg_fric_0.3Nm", {"leg_frictionloss": 0.3}),
        ("leg_fric_0.6Nm", {"leg_frictionloss": 0.6}),
        ("leg_fric_1.0Nm", {"leg_frictionloss": 1.0}),
        ("leg_fric_1.5Nm", {"leg_frictionloss": 1.5}),
        ("all_fric_0.5Nm", {"leg_frictionloss": 0.5, "wheel_frictionloss": 0.5}),
        ("armature_leg0.02", {"leg_armature": 0.02, "wheel_armature": 0.005}),
        ("kp_m10pct", {"kp_scale": 0.90}),
        ("kp_m20pct", {"kp_scale": 0.80}),
        ("delay_10ms", {"delay_ms": 10}),
        ("delay_20ms", {"delay_ms": 20}),
        ("delay_30ms", {"delay_ms": 30}),
        ("payload_3kg", {"payload_kg": 3.0}),
        ("payload_5kg", {"payload_kg": 5.0}),
        ("com_y_p2cm", {"com_shift_xyz": (0.0, 0.02, 0.0)}),
        ("com_y_m2cm", {"com_shift_xyz": (0.0, -0.02, 0.0)}),
        (
            "real_rubber_nodelay",
            {
                "friction": 1.6,
                "condim6": True,
                "fric_torsional": 0.06,
                "fric_rolling": 0.008,
                "leg_frictionloss": 0.6,
                "kp_scale": 0.90,
            },
        ),
        (
            "real_rubber_floor",
            {
                "friction": 1.6,
                "condim6": True,
                "fric_torsional": 0.06,
                "fric_rolling": 0.008,
                "leg_frictionloss": 0.6,
                "delay_ms": 20,
                "kp_scale": 0.90,
            },
        ),
        (
            "real_harsh_floor",
            {
                "friction": 1.8,
                "condim6": True,
                "fric_torsional": 0.08,
                "fric_rolling": 0.010,
                "leg_frictionloss": 1.0,
                "delay_ms": 20,
                "kp_scale": 0.85,
                "payload_kg": 3.0,
            },
        ),
        (
            "real_slick_delay",
            {
                "friction": 0.5,
                "leg_frictionloss": 0.3,
                "delay_ms": 20,
            },
        ),
    ]


def build_part2_scenarios(both_signs: bool = True) -> List[LatScenario]:
    scens: List[LatScenario] = []
    conds = build_stress_conditions()
    for tag, kw in conds:
        scens.append(LatScenario(f"stress_yp_{tag}", "stress_pos", (0.0, 0.05, 0.0), duration_s=10.0, **kw))
        if both_signs:
            scens.append(LatScenario(f"stress_ym_{tag}", "stress_neg", (0.0, -0.05, 0.0), duration_s=10.0, **kw))
    return scens


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    if len(arr) < win:
        return arr.copy()
    c = np.cumsum(np.insert(arr, 0, 0.0))
    return (c[win:] - c[:-win]) / float(win)


def _find_wheel_geoms(model: mujoco.MjModel) -> Tuple[List[int], List[int], List[float], List[float]]:
    body_ids: List[int] = []
    geom_ids: List[int] = []
    radii: List[float] = []
    half_widths: List[float] = []
    for bname in WHEEL_BODIES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        assert bid >= 0, f"Wheel body not found: {bname}"
        gid_found = -1
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) == bid and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0):
                gid_found = g
                break
        assert gid_found >= 0, f"Collidable geom not found for {bname}"
        body_ids.append(bid)
        geom_ids.append(gid_found)
        radii.append(float(model.geom_size[gid_found, 0]))
        half_widths.append(float(model.geom_size[gid_found, 1]))
    return body_ids, geom_ids, radii, half_widths


def _analyze_wheel_steps(
    in_contact: np.ndarray,
    z_bot: np.ndarray,
    dt: float,
    min_swing_ms: int = 25,
) -> Dict[str, Any]:
    air = ~in_contact
    n = len(air)
    dur_s = n * dt
    airborne_frac = float(np.mean(air))
    airborne_3mm_frac = float(np.mean(z_bot > 0.003))

    # Extract contiguous airborne intervals >= min_swing_ms
    peaks_m: List[float] = []
    durations_ms: List[int] = []
    i = 0
    while i < n:
        if air[i]:
            j = i + 1
            while j < n and air[j]:
                j += 1
            if (j - i) >= min_swing_ms:
                peaks_m.append(float(np.max(z_bot[i:j])))
                durations_ms.append(j - i)
            i = j
        else:
            i += 1

    n_steps = len(peaks_m)
    if n_steps > 0:
        p_arr = np.array(peaks_m, dtype=np.float64)
        mean_peak_mm = float(np.mean(p_arr) * 1000.0)
        p90_peak_mm = float(np.percentile(p_arr, 90) * 1000.0)
        frac_1cm = float(np.mean(p_arr >= 0.010))
        frac_2cm = float(np.mean(p_arr >= 0.020))
        frac_3cm = float(np.mean(p_arr >= 0.030))
        mean_swing_ms = float(np.mean(durations_ms))
    else:
        mean_peak_mm = 0.0
        p90_peak_mm = 0.0
        frac_1cm = 0.0
        frac_2cm = 0.0
        frac_3cm = 0.0
        mean_swing_ms = 0.0

    return {
        "z_min_mm": round(float(np.min(z_bot) * 1000.0), 2),
        "z_max_mm": round(float(np.max(z_bot) * 1000.0), 2),
        "z_swing_peak_mean_mm": round(mean_peak_mm, 2),
        "z_swing_peak_p90_mm": round(p90_peak_mm, 2),
        "airborne_frac": round(airborne_frac, 4),
        "airborne_3mm_frac": round(airborne_3mm_frac, 4),
        "n_steps": n_steps,
        "step_freq_hz": round(n_steps / max(1e-6, dur_s), 2),
        "mean_swing_ms": round(mean_swing_ms, 1),
        "frac_steps_ge_1cm": round(frac_1cm, 3),
        "frac_steps_ge_2cm": round(frac_2cm, 3),
        "frac_steps_ge_3cm": round(frac_3cm, 3),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_lat_scenario(args: Tuple[LatScenario, str, str, str, str]) -> Dict[str, Any]:
    spec, onnx_path, s10_xml_path, track_xml_path, mesh_dir = args
    cache = ev._get_worker_resources(onnx_path, s10_xml_path, track_xml_path, mesh_dir)
    sess = cache["sess"]
    model = ev._get_terrain_model(cache, "flat", has_perturb=True)
    model.opt.timestep = ev.DT

    body_ids, wheel_gids, wheel_radii, wheel_hw = _find_wheel_geoms(model)
    wheel_gid_to_idx = {gid: idx for idx, gid in enumerate(wheel_gids)}
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    # Apply physical perturbations
    if spec.friction is not None:
        for g in range(model.ngeom):
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
                model.geom_friction[g, 0] = float(spec.friction)
    if spec.condim6:
        for g in [floor_gid] + wheel_gids:
            if g >= 0:
                model.geom_condim[g] = 6
    if spec.fric_torsional is not None:
        for g in [floor_gid] + wheel_gids:
            if g >= 0:
                model.geom_friction[g, 1] = float(spec.fric_torsional)
    if spec.fric_rolling is not None:
        for g in [floor_gid] + wheel_gids:
            if g >= 0:
                model.geom_friction[g, 2] = float(spec.fric_rolling)
    if spec.floor_solref is not None and floor_gid >= 0:
        model.geom_solref[floor_gid, 0] = float(spec.floor_solref[0])
        model.geom_solref[floor_gid, 1] = float(spec.floor_solref[1])
    if spec.leg_frictionloss > 0.0:
        for d in LEG_DOF_IDX:
            model.dof_frictionloss[d] = float(spec.leg_frictionloss)
    if spec.wheel_frictionloss > 0.0:
        for d in WHEEL_DOF_IDX:
            model.dof_frictionloss[d] = float(spec.wheel_frictionloss)
    if spec.leg_armature > 0.0:
        for d in LEG_DOF_IDX:
            model.dof_armature[d] = float(spec.leg_armature)
    if spec.wheel_armature > 0.0:
        for d in WHEEL_DOF_IDX:
            model.dof_armature[d] = float(spec.wheel_armature)
    if spec.payload_kg != 0.0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        orig_m = float(model.body_mass[bid])
        new_m = orig_m + float(spec.payload_kg)
        model.body_mass[bid] = new_m
        model.body_inertia[bid] *= (new_m / orig_m)
    if spec.com_shift_xyz != (0.0, 0.0, 0.0):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        model.body_ipos[bid] += np.array(spec.com_shift_xyz, dtype=np.float64)
    if spec.torque_scale != 1.0:
        model.actuator_ctrlrange[:] *= float(spec.torque_scale)

    kp_vec = ev.KP_ROBOT * float(spec.kp_scale)
    kd_vec = ev.KD_ROBOT * float(spec.kd_scale)

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, ev.SPAWN_BASE_Z]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = ev.DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    settle_steps = int(round(spec.settle_s / ev.DT))
    eval_steps = int(round(spec.duration_s / ev.DT))
    total_steps = settle_steps + eval_steps
    ss_idx = int(round(spec.ss_start_s / ev.DT))

    last_action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
    goal_pos = ev.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(ev.ACTION_DIM, dtype=np.float64)
    pending_goals: List[Tuple[int, np.ndarray, np.ndarray]] = []

    # Telemetry arrays over eval_steps
    vx_tr = np.zeros(eval_steps, dtype=np.float64)
    vy_tr = np.zeros(eval_steps, dtype=np.float64)
    wz_tr = np.zeros(eval_steps, dtype=np.float64)
    pos_tr = np.zeros((eval_steps, 3), dtype=np.float64)
    yaw_tr = np.zeros(eval_steps, dtype=np.float64)
    roll_tr = np.zeros(eval_steps, dtype=np.float64)
    pitch_tr = np.zeros(eval_steps, dtype=np.float64)
    tau_tr = np.zeros((eval_steps, ev.ACTION_DIM), dtype=np.float64)

    z_bot_tr = np.zeros((eval_steps, 4), dtype=np.float64)
    fn_tr = np.zeros((eval_steps, 4), dtype=np.float64)
    slip_y_tr = np.zeros((eval_steps, 4), dtype=np.float64)

    c_force = np.zeros(6, dtype=np.float64)
    fallen = False
    nan_detected = False
    cmd_arr = np.array(spec.cmd, dtype=np.float32)
    zero_cmd = np.zeros(3, dtype=np.float32)
    root_ids = [int(model.body_rootid[b]) for b in body_ids]

    for step in range(total_steps):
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

            obs = np.concatenate([
                (omega * ev.OMEGA_SCALE).astype(np.float32),
                proj_g.astype(np.float32),
                zero_cmd if step < settle_steps else cmd_arr,
                jpos_rl,
                jvel_rl,
                last_action,
            ])[None, :]
            action = sess.run([ev.ONNX_OUTPUT_NAME], {ev.ONNX_INPUT_NAME: obs})[0][0].astype(np.float32)
            if not np.all(np.isfinite(action)):
                nan_detected = True
                action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
            last_action = action.copy()

            tmp = action[ev.POLICY2ROBOT_IDX] * ev.ACTION_SCALE_ROBOT + ev.DOF_DEFAULT_ROBOT
            new_gp = np.where(ev.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
            new_gv = np.where(ev.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)
            pending_goals.append((step + int(spec.delay_ms), new_gp, new_gv))

        while pending_goals and step >= pending_goals[0][0]:
            _, goal_pos, goal_vel = pending_goals.pop(0)

        tau_cmd = kp_vec * (goal_pos - data.qpos[7:23]) + kd_vec * (goal_vel - data.qvel[6:22])
        data.ctrl[:] = tau_cmd
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            nan_detected = True
            fallen = True
            break

        if step >= settle_steps:
            idx = step - settle_steps
            # Sync kinematics & body velocities to current step for exact wheel/contact metrics
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)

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
            tau_tr[idx] = data.actuator_force
            if float(R_cur[2, 2]) < 0.42 or float(data.qpos[2]) < 0.16:
                fallen = True

            y_hat = R_cur[:, 1]
            # Per-wheel exact bottom clearance
            for wi in range(4):
                gid = wheel_gids[wi]
                uz = float(data.geom_xmat[gid, 8])  # column 2, row 2 = axis Z component
                z_bot_tr[idx, wi] = (
                    float(data.geom_xpos[gid, 2])
                    - wheel_radii[wi] * math.sqrt(max(0.0, 1.0 - uz * uz))
                    - wheel_hw[wi] * abs(uz)
                )

            # Per-wheel contact normal force & contact-patch lateral slip velocity
            w_fn = [0.0, 0.0, 0.0, 0.0]
            w_slip_num = [0.0, 0.0, 0.0, 0.0]
            for k in range(int(data.ncon)):
                con = data.contact[k]
                wi = wheel_gid_to_idx.get(int(con.geom1), -1)
                if wi < 0:
                    wi = wheel_gid_to_idx.get(int(con.geom2), -1)
                if wi < 0:
                    continue
                mujoco.mj_contactForce(model, data, k, c_force)
                fn = abs(float(c_force[0]))
                if fn <= 0.0:
                    continue
                bid = body_ids[wi]
                rid = root_ids[wi]
                cvel = data.cvel[bid]
                r_vec = con.pos - data.subtree_com[rid]
                v_pt = cvel[3:6] + np.cross(cvel[0:3], r_vec)
                v_lat = float(np.dot(v_pt, y_hat))
                w_fn[wi] += fn
                w_slip_num[wi] += fn * v_lat

            for wi in range(4):
                fn_tr[idx, wi] = w_fn[wi]
                if w_fn[wi] > 1.0:
                    slip_y_tr[idx, wi] = w_slip_num[wi] / w_fn[wi]

    # Steady-state window [ss_start_s .. duration_s]
    yaw_unw = np.unwrap(yaw_tr)
    vy_ss = vy_tr[ss_idx:]
    vx_ss = vx_tr[ss_idx:]
    wz_ss = wz_tr[ss_idx:]
    cmd_y = float(spec.cmd[1])
    sgn = 1.0 if cmd_y >= 0.0 else -1.0

    # Base displacement in initial body frame (aligns with +Y command)
    R0 = ev.quat_to_rotmat(np.array([math.cos(yaw_tr[0] / 2), 0.0, 0.0, math.sin(yaw_tr[0] / 2)]))
    dpos_10s = R0.T @ (pos_tr[-1] - pos_tr[0])
    dpos_ss = R0.T @ (pos_tr[-1] - pos_tr[ss_idx])
    dyaw_10s_deg = math.degrees(float(yaw_unw[-1] - yaw_unw[0]))

    # 1-second windows over SS (s2..s9)
    n_ss_sec = max(1, (eval_steps - ss_idx) // 1000)
    vy_1s = [float(np.mean(vy_ss[k * 1000 : (k + 1) * 1000])) for k in range(n_ss_sec)]
    # Startup rise time (250ms MA first crosses 80% of target)
    ma250 = _moving_avg(vy_tr[: min(4000, eval_steps)] * sgn, 250)
    target_80 = 0.80 * abs(cmd_y)
    rise_hits = np.where(ma250 >= target_80)[0]
    rise_time_s = round(float(rise_hits[0] * ev.DT), 3) if len(rise_hits) > 0 else None

    # Per-wheel kinematics & stance slip over SS [2..10s]
    in_con_ss = fn_tr[ss_idx:] > 1.0
    z_ss = z_bot_tr[ss_idx:]
    slip_ss = slip_y_tr[ss_idx:]

    per_wheel: Dict[str, Any] = {}
    slip_abs_dists: List[float] = []
    slip_net_signed_dists: List[float] = []
    slip_rms_list: List[float] = []

    for wi, lbl in enumerate(WHEEL_LABELS):
        st = _analyze_wheel_steps(in_con_ss[:, wi], z_ss[:, wi], ev.DT)
        cmask = in_con_ss[:, wi]
        if np.any(cmask):
            sv = slip_ss[cmask, wi]
            s_rms = float(np.sqrt(np.mean(sv * sv)))
            s_mean_signed = float(np.mean(sv) * sgn)
            s_abs_d = float(np.sum(np.abs(sv)) * ev.DT)
            s_net_d = float(np.sum(sv * sgn) * ev.DT)
        else:
            s_rms = 0.0
            s_mean_signed = 0.0
            s_abs_d = 0.0
            s_net_d = 0.0
        st.update({
            "stance_slip_y_rms_m_s": round(s_rms, 4),
            "stance_slip_y_mean_signed_m_s": round(s_mean_signed, 4),
            "stance_slip_abs_dist_m": round(s_abs_d, 4),
            "stance_slip_net_signed_dist_m": round(s_net_d, 4),
        })
        per_wheel[lbl] = st
        slip_abs_dists.append(s_abs_d)
        slip_net_signed_dists.append(s_net_d)
        slip_rms_list.append(s_rms)

    base_disp_y_ss_signed = float(dpos_ss[1] * sgn)
    mean_slip_net = float(np.mean(slip_net_signed_dists))
    mean_slip_abs = float(np.mean(slip_abs_dists))
    denom = max(0.01, abs(base_disp_y_ss_signed))
    slip_to_disp_ratio = mean_slip_net / denom
    abs_slip_to_disp_ratio = mean_slip_abs / denom

    # Gait phase symmetry correlations
    c_flt = in_con_ss.astype(np.float64)
    gait_sym = {
        "corr_FL_HR_diag1": round(_safe_corr(c_flt[:, 0], c_flt[:, 3]), 3),
        "corr_FR_HL_diag2": round(_safe_corr(c_flt[:, 1], c_flt[:, 2]), 3),
        "corr_FL_FR_lr": round(_safe_corr(c_flt[:, 0], c_flt[:, 1]), 3),
        "mean_airborne_frac": round(float(np.mean([per_wheel[k]["airborne_frac"] for k in WHEEL_LABELS])), 4),
        "min_wheel_swing_peak_mm": round(min(per_wheel[k]["z_swing_peak_mean_mm"] for k in WHEEL_LABELS), 2),
        "mean_wheel_swing_peak_mm": round(float(np.mean([per_wheel[k]["z_swing_peak_mean_mm"] for k in WHEEL_LABELS])), 2),
        "mean_step_freq_hz": round(float(np.mean([per_wheel[k]["step_freq_hz"] for k in WHEEL_LABELS])), 2),
    }

    # Joint-group torques (RMS & Peak over SS)
    tau_ss = tau_tr[ss_idx:]
    grp_idx = {
        "hipx": [0, 4, 8, 12],
        "hipy": [1, 5, 9, 13],
        "knee": [2, 6, 10, 14],
        "wheel": [3, 7, 11, 15],
    }
    torques = {
        g: {
            "rms_nm": round(float(np.sqrt(np.mean(tau_ss[:, idxs] ** 2))), 2),
            "peak_nm": round(float(np.max(np.abs(tau_ss[:, idxs]))), 2),
        }
        for g, idxs in grp_idx.items()
    }
    sum_tau2 = float(np.sum(tau_tr * tau_tr) * ev.DT)

    vy_mean = float(np.mean(vy_ss))
    vy_err_pct = ((vy_mean - cmd_y) / abs(cmd_y) * 100.0) if abs(cmd_y) > 1e-6 else 0.0

    return {
        "name": spec.name,
        "section": spec.section,
        "cmd_y": cmd_y,
        "fallen": bool(fallen),
        "nan_detected": bool(nan_detected),
        "vy_mean": round(vy_mean, 5),
        "vy_signed_mag": round(vy_mean * sgn, 5),
        "vy_err_pct": round(vy_err_pct, 1),
        "vy_std_inst": round(float(np.std(vy_ss)), 4),
        "vy_1s_min": round(min(vy_1s), 4),
        "vy_1s_max": round(max(vy_1s), 4),
        "vy_1s_std": round(float(np.std(vy_1s)), 4),
        "startup_rise_time_s": rise_time_s,
        "vx_mean": round(float(np.mean(vx_ss)), 5),
        "wz_mean": round(float(np.mean(wz_ss)), 5),
        "disp_x_10s_m": round(float(dpos_10s[0]), 4),
        "disp_y_10s_m": round(float(dpos_10s[1]), 4),
        "dyaw_10s_deg": round(dyaw_10s_deg, 2),
        "roll_rms_deg": round(math.degrees(float(np.sqrt(np.mean(roll_tr[ss_idx:] ** 2)))), 2),
        "roll_peak_deg": round(math.degrees(float(np.max(np.abs(roll_tr[ss_idx:])))), 2),
        "pitch_rms_deg": round(math.degrees(float(np.sqrt(np.mean(pitch_tr[ss_idx:] ** 2)))), 2),
        "pitch_peak_deg": round(math.degrees(float(np.max(np.abs(pitch_tr[ss_idx:])))), 2),
        "sum_tau2": round(sum_tau2, 1),
        "stance_slip_rms_mean_m_s": round(float(np.mean(slip_rms_list)), 4),
        "stance_slip_net_dist_m": round(mean_slip_net, 4),
        "stance_slip_abs_dist_m": round(mean_slip_abs, 4),
        "slip_to_disp_ratio": round(slip_to_disp_ratio, 3),
        "abs_slip_to_disp_ratio": round(abs_slip_to_disp_ratio, 3),
        "gait": gait_sym,
        "per_wheel": per_wheel,
        "torques": torques,
    }


def evaluate_policy_xray(
    label: str,
    policy_path: Path,
    sdk_dir: Path,
    workers: int,
    include_full_stress: bool,
) -> Dict[str, Any]:
    assets = ev.get_s10_asset_paths(sdk_dir)
    contract = ev.validate_onnx_contract(policy_path)
    if not contract["contract_ok"]:
        raise RuntimeError(f"ONNX contract failed for {label} ({policy_path}): {contract['errors']}")

    t0 = time.perf_counter()
    scens = build_part1_scenarios()
    if include_full_stress:
        scens += build_part2_scenarios(both_signs=True)
    else:
        # Key subset for rival comparison (clean + mu0.4 + mu1.8 + leg_fric0.6 + delay20 + real_rubber_floor + real_harsh_floor)
        keep_tags = {
            "mu_0.4", "mu_1.4", "mu_1.8", "torsional_rubber_mu1.4",
            "leg_fric_0.6Nm", "leg_fric_1.0Nm", "delay_20ms",
            "real_rubber_nodelay", "real_rubber_floor", "real_harsh_floor", "real_slick_delay",
        }
        for s in build_part2_scenarios(both_signs=False):
            tag = s.name.replace("stress_yp_", "")
            if tag in keep_tags:
                scens.append(s)

    task_args = [
        (sc, str(policy_path), str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))
        for sc in scens
    ]
    if workers <= 1:
        results = [run_lat_scenario(ta) for ta in task_args]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_lat_scenario, task_args))

    return {
        "label": label,
        "policy_path": str(policy_path.resolve()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "contract": contract,
        "results": {r["name"]: r for r in results},
    }


def render_markdown(reports: Dict[str, Dict[str, Any]], primary_label: str) -> str:
    lines: List[str] = []
    prim = reports[primary_label]
    pres = prim["results"]

    lines.append("# DeepRobotics Lynx S10 — V3 Lateral Sim-to-Real Physics X-Ray\n")
    lines.append(f"- **Primary Policy Audited**: `{primary_label}` (`{prim['policy_path']}`)")
    lines.append(f"- **Compared Policies**: {', '.join(f'`{k}`' for k in reports.keys())}")
    lines.append(f"- **Physics Engine**: 1000 Hz MuJoCo (`{mujoco.__version__}`), 50 Hz Policy, exact `s10_policy_runner.hpp` sensor sync & wheel cylinder geometry (`R=81 mm`, `w=37 mm`)")
    lines.append("")

    # Executive Diagnosis Summary
    yp = pres["low_y_p005"]
    ym = pres["low_y_m005"]
    s_mu18_p = pres.get("stress_yp_mu_1.8")
    s_soft_p = pres.get("stress_yp_soft_mat_mu1.4")
    s_del20_p = pres.get("stress_yp_delay_20ms")
    s_rubnd_p = pres.get("stress_yp_real_rubber_nodelay")
    s_rubber_p = pres.get("stress_yp_real_rubber_floor")
    s_harsh_p = pres.get("stress_yp_real_harsh_floor")
    s_slick_p = pres.get("stress_yp_real_slick_delay")

    lines.append(f"## 0. Executive Lateral Physics Summary (`{primary_label}`)\n")
    pw_p = yp["per_wheel"]
    pw_m = ym["per_wheel"]
    min_clr_p = min(pw_p[w]["z_swing_peak_mean_mm"] for w in WHEEL_LABELS)
    mean_clr_p = float(np.mean([pw_p[w]["z_swing_peak_mean_mm"] for w in WHEEL_LABELS]))
    min_clr_m = min(pw_m[w]["z_swing_peak_mean_mm"] for w in WHEEL_LABELS)
    mean_clr_m = float(np.mean([pw_m[w]["z_swing_peak_mean_mm"] for w in WHEEL_LABELS]))
    if min_clr_p >= 15.0 and min_clr_m >= 15.0:
        lines.append(
            f"1. **True All-4-Wheel Airborne Stepping Achieved on `Y = ±0.05`**: "
            f"`{primary_label}` achieves `Y=+0.05 -> {yp['vy_mean']:+.4f} m/s` (`{yp['vy_err_pct']:+.1f}%`), "
            f"`dx={yp['disp_x_10s_m']:+.4f} m`, `dyaw={yp['dyaw_10s_deg']:+.2f} deg`, Roll RMS `{yp['roll_rms_deg']:.2f} deg`, "
            f"mean airborne `{yp['gait']['mean_airborne_frac']*100:.1f}%`, per-wheel swing peaks "
            f"`FL={pw_p['FL']['z_swing_peak_mean_mm']:.1f}, FR={pw_p['FR']['z_swing_peak_mean_mm']:.1f}, "
            f"HL={pw_p['HL']['z_swing_peak_mean_mm']:.1f}, HR={pw_p['HR']['z_swing_peak_mean_mm']:.1f} mm` "
            f"(mean `{mean_clr_p:.1f} mm`, min `{min_clr_p:.1f} mm`), with low stance scrubbing "
            f"(`slip_to_disp = {yp['slip_to_disp_ratio']*100:.1f}%`, `abs = {yp['abs_slip_to_disp_ratio']*100:.1f}%`). "
            f"On `Y=-0.05`: `{ym['vy_mean']:+.4f} m/s` (`{ym['vy_err_pct']:+.1f}%`), `dx={ym['disp_x_10s_m']:+.4f} m`, "
            f"`dyaw={ym['dyaw_10s_deg']:+.2f} deg`, Roll RMS `{ym['roll_rms_deg']:.2f} deg`, "
            f"mean swing `{mean_clr_m:.1f} mm` (min `{min_clr_m:.1f} mm`), `slip_to_disp = {ym['slip_to_disp_ratio']*100:.1f}%`."
        )
    else:
        lines.append(
            f"1. **Shallow Lift / Floor-Scrubbing Detected on `Y = ±0.05`**: "
            f"On ideal flat `mu=1.0`, `{primary_label}` achieves `Y=+0.05 -> {yp['vy_mean']:+.4f} m/s` (`{yp['vy_err_pct']:+.1f}%`), "
            f"per-wheel swing peaks `FL={pw_p['FL']['z_swing_peak_mean_mm']:.1f}, FR={pw_p['FR']['z_swing_peak_mean_mm']:.1f}, "
            f"HL={pw_p['HL']['z_swing_peak_mean_mm']:.1f}, HR={pw_p['HR']['z_swing_peak_mean_mm']:.1f} mm` (mean `{mean_clr_p:.1f} mm`), "
            f"airborne `{yp['gait']['mean_airborne_frac']*100:.1f}%`, stance slip RMS `{yp['stance_slip_rms_mean_m_s']:.4f} m/s`, "
            f"net `slip_to_disp = {yp['slip_to_disp_ratio']*100:.1f}%` (`abs = {yp['abs_slip_to_disp_ratio']*100:.1f}%`), "
            f"Roll RMS `{yp['roll_rms_deg']:.2f} deg` (peak `{yp['roll_peak_deg']:.2f} deg`), X cross-drift `{yp['disp_x_10s_m']:+.4f} m`. "
            f"On `Y=-0.05`: `{ym['vy_mean']:+.4f} m/s` (`{ym['vy_err_pct']:+.1f}%`), mean swing `{mean_clr_m:.1f} mm`, `slip_to_disp = {ym['slip_to_disp_ratio']*100:.1f}%`."
        )
    if s_mu18_p and s_soft_p and s_del20_p and s_rubnd_p and s_rubber_p and s_harsh_p and s_slick_p:
        lines.append(
            f"2. **Real-S10 Contact & Floor-Friction Stress Summary (`{primary_label}`, `Y=+0.05`)**: "
            f"`clean_mu1.0`: `{yp['vy_mean']:+.4f}` (`{yp['vy_err_pct']:+.1f}%`) | "
            f"`mu=1.8`: `{s_mu18_p['vy_mean']:+.4f}` (`{s_mu18_p['vy_err_pct']:+.1f}%`, `dyaw={s_mu18_p['dyaw_10s_deg']:+.1f}d`) | "
            f"`soft_mat_mu1.4`: `{s_soft_p['vy_mean']:+.4f}` (`{s_soft_p['vy_err_pct']:+.1f}%`, `dyaw={s_soft_p['dyaw_10s_deg']:+.1f}d`) | "
            f"`real_rubber_nodelay`: `{s_rubnd_p['vy_mean']:+.4f}` (`{s_rubnd_p['vy_err_pct']:+.1f}%`) | "
            f"`real_rubber_floor`: `{s_rubber_p['vy_mean']:+.4f}` (`{s_rubber_p['vy_err_pct']:+.1f}%`) | "
            f"`real_harsh_floor`: `{s_harsh_p['vy_mean']:+.4f}` (`{s_harsh_p['vy_err_pct']:+.1f}%`) | "
            f"`delay_20ms`: `{s_del20_p['vy_mean']:+.4f}` (`{s_del20_p['vy_err_pct']:+.1f}%`) | "
            f"`real_slick_delay`: `{s_slick_p['vy_mean']:+.4f}` (`{s_slick_p['vy_err_pct']:+.1f}%`)."
        )
    lines.append("")

    # Section 1: Cross-Policy Comparison on low_y_p005 & low_y_m005
    lines.append("## 1. Cross-Policy Lateral Kinematics & Contact-Slip X-Ray (`low_y_p005` & `low_y_m005`)\n")
    for scen_key, title in [("low_y_p005", "Y = +0.05 m/s (10s, SS 2–10s)"), ("low_y_m005", "Y = -0.05 m/s (10s, SS 2–10s)")]:
        lines.append(f"### 1.{1 if scen_key=='low_y_p005' else 2} `{scen_key}` — {title}\n")
        lines.append("| Policy | SS `vy` (err%) | `vy` std (1s min/max) | Rise (s) | 10s `dx` (m) | `dyaw` (deg) | Roll RMS/Pk | Air% | Min/Mean Swing (mm) | Freq (Hz) | Slip RMS | Net/Abs Slip/Disp |")
        lines.append("| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |")
        for lbl, rep in reports.items():
            r = rep["results"][scen_key]
            rt = f"{r['startup_rise_time_s']:.2f}" if r["startup_rise_time_s"] is not None else "N/A"
            lines.append(
                f"| `{lbl}` | `{r['vy_mean']:+.4f}` ({r['vy_err_pct']:+.1f}%) | "
                f"{r['vy_std_inst']:.3f} (`{r['vy_1s_min']:+.3f}`..`{r['vy_1s_max']:+.3f}`) | {rt} | "
                f"{r['disp_x_10s_m']:+.4f} | {r['dyaw_10s_deg']:+.2f} | "
                f"{r['roll_rms_deg']:.2f}/{r['roll_peak_deg']:.1f} | "
                f"{r['gait']['mean_airborne_frac']*100:.1f}% | "
                f"{r['gait']['min_wheel_swing_peak_mm']:.1f}/{r['gait']['mean_wheel_swing_peak_mm']:.1f} | "
                f"{r['gait']['mean_step_freq_hz']:.2f} | {r['stance_slip_rms_mean_m_s']:.4f} | "
                f"{r['slip_to_disp_ratio']*100:.0f}% / {r['abs_slip_to_disp_ratio']*100:.0f}% |"
            )
        lines.append("")

    # Section 2: Per-Wheel Anatomy of Primary Policy (V2) on low_y_p005 & low_y_m005
    lines.append(f"## 2. Per-Wheel Contact & Clearance Anatomy (`{primary_label}`)\n")
    for scen_key in ["low_y_p005", "low_y_m005"]:
        r = pres[scen_key]
        g = r["gait"]
        tq = r["torques"]
        lines.append(
            f"### `{scen_key}` — Trot Corr `FL-HR={g['corr_FL_HR_diag1']:+.2f}`, `FR-HL={g['corr_FR_HL_diag2']:+.2f}`, "
            f"`FL-FR={g['corr_FL_FR_lr']:+.2f}` | Torques RMS/Pk: "
            f"`hipx={tq['hipx']['rms_nm']}/{tq['hipx']['peak_nm']}`, `hipy={tq['hipy']['rms_nm']}/{tq['hipy']['peak_nm']}`, "
            f"`knee={tq['knee']['rms_nm']}/{tq['knee']['peak_nm']}`, `wheel={tq['wheel']['rms_nm']}/{tq['wheel']['peak_nm']} Nm`\n"
        )
        lines.append("| Wheel | `z_min/max` (mm) | Swing Peak Mean/P90 (mm) | Air% (`>3mm%`) | Steps (Hz) | `>=1cm / >=2cm / >=3cm` | Stance Slip RMS | Net/Abs Slip Dist (m) |")
        lines.append("| --- | --- | --- | --- | --- | --- | ---: | --- |")
        for w in WHEEL_LABELS:
            pw = r["per_wheel"][w]
            lines.append(
                f"| `{w}` | {pw['z_min_mm']:.1f} / {pw['z_max_mm']:.1f} | "
                f"{pw['z_swing_peak_mean_mm']:.1f} / {pw['z_swing_peak_p90_mm']:.1f} | "
                f"{pw['airborne_frac']*100:.1f}% ({pw['airborne_3mm_frac']*100:.1f}%) | "
                f"{pw['n_steps']} ({pw['step_freq_hz']:.2f} Hz) | "
                f"{pw['frac_steps_ge_1cm']*100:.0f}% / {pw['frac_steps_ge_2cm']*100:.0f}% / {pw['frac_steps_ge_3cm']*100:.0f}% | "
                f"{pw['stance_slip_y_rms_m_s']:.4f} | {pw['stance_slip_net_signed_dist_m']:+.3f} / {pw['stance_slip_abs_dist_m']:.3f} |"
            )
        lines.append("")

    # Section 3: Sweep Y Linearity & Mechanics (V2)
    lines.append(f"## 3. Lateral Calibration & Gait Mechanics Across `sweep_y` (`{primary_label}`)\n")
    lines.append("| Cmd `vy` | Actual `vy` (err%) | `vy` 1s min..max | `dx` 10s (m) | `dyaw` (deg) | Roll RMS | Air% | Min/Mean Swing (mm) | Freq (Hz) | Slip RMS | Net/Abs Slip/Disp |")
    lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |")
    for v in [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40]:
        r = pres[f"sweep_y_{v:.2f}"]
        lines.append(
            f"| {v:.2f} | `{r['vy_mean']:+.4f}` ({r['vy_err_pct']:+.1f}%) | "
            f"`{r['vy_1s_min']:+.3f}`..`{r['vy_1s_max']:+.3f}` | {r['disp_x_10s_m']:+.4f} | "
            f"{r['dyaw_10s_deg']:+.2f} | {r['roll_rms_deg']:.2f} | "
            f"{r['gait']['mean_airborne_frac']*100:.1f}% | "
            f"{r['gait']['min_wheel_swing_peak_mm']:.1f}/{r['gait']['mean_wheel_swing_peak_mm']:.1f} | "
            f"{r['gait']['mean_step_freq_hz']:.2f} | {r['stance_slip_rms_mean_m_s']:.4f} | "
            f"{r['slip_to_disp_ratio']*100:.0f}% / {r['abs_slip_to_disp_ratio']*100:.0f}% |"
        )
    lines.append("")

    # Section 4: Real-S10 Harsh Lateral Stress Matrix (V2, both +0.05 and -0.05)
    lines.append(f"## 4. Real-S10 Harsh Lateral Stress Matrix (`{primary_label}`, `Y = +0.05` & `Y = -0.05`)\n")
    lines.append("| Stress Condition | `Y=+0.05` `vy` (err%) | `+0.05` `dx` / `dyaw` | `+0.05` Air% / Swing (mm) | `+0.05` Slip/Disp | `Y=-0.05` `vy` (err%) | `-0.05` `dx` / `dyaw` | Fall |")
    lines.append("| --- | ---: | --- | --- | ---: | ---: | --- | --- |")
    for tag, _ in build_stress_conditions():
        rp = pres[f"stress_yp_{tag}"]
        rm = pres.get(f"stress_ym_{tag}")
        rm_vy = f"`{rm['vy_mean']:+.4f}` ({rm['vy_err_pct']:+.1f}%)" if rm else "-"
        rm_xy = f"{rm['disp_x_10s_m']:+.3f}m / {rm['dyaw_10s_deg']:+.2f}d" if rm else "-"
        fall = rp["fallen"] or (rm["fallen"] if rm else False)
        lines.append(
            f"| `{tag}` | `{rp['vy_mean']:+.4f}` ({rp['vy_err_pct']:+.1f}%) | "
            f"{rp['disp_x_10s_m']:+.3f}m / {rp['dyaw_10s_deg']:+.2f}d | "
            f"{rp['gait']['mean_airborne_frac']*100:.1f}% / {rp['gait']['mean_wheel_swing_peak_mm']:.1f} | "
            f"{rp['slip_to_disp_ratio']*100:.0f}% | {rm_vy} | {rm_xy} | {fall} |"
        )
    lines.append("")

    # Section 5: Cross-Policy Harsh Stress Comparison (Y = +0.05)
    other_labels = [k for k in reports.keys() if k != primary_label]
    if other_labels:
        lines.append("## 5. Cross-Policy Real-Floor Stress Comparison (`Y = +0.05 m/s`)\n")
        comp_tags = [
            "mu_0.4", "mu_1.4", "mu_1.8", "torsional_rubber_mu1.4",
            "leg_fric_0.6Nm", "leg_fric_1.0Nm", "delay_20ms",
            "real_rubber_nodelay", "real_rubber_floor", "real_harsh_floor", "real_slick_delay",
        ]
        cols = list(reports.keys())
        lines.append("| Condition | " + " | ".join(f"`{c}` (`vy` / `dyaw` / Air%)" for c in cols) + " |")
        lines.append("| --- | " + " | ".join(["---"] * len(cols)) + " |")
        for tag in comp_tags:
            vals = []
            for c in cols:
                r = reports[c]["results"].get(f"stress_yp_{tag}")
                if r:
                    vals.append(f"`{r['vy_mean']:+.4f}` ({r['vy_err_pct']:+.0f}%) / {r['dyaw_10s_deg']:+.1f}d / {r['gait']['mean_airborne_frac']*100:.0f}%")
                else:
                    vals.append("-")
            lines.append(f"| `{tag}` | " + " | ".join(vals) + " |")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="1000 Hz MuJoCo Lateral Sim-to-Real Physics X-Ray for Lynx S10.")
    parser.add_argument(
        "--policies",
        type=str,
        nargs="*",
        default=None,
        help="Optional Label=path pairs. Default evaluates V2, Factory, V1, and local PR50/PR51 if present.",
    )
    parser.add_argument("--sdk-deploy-dir", type=str, default=None)
    parser.add_argument("--out-md", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()

    sdk_dir = ev.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = ev.get_s10_asset_paths(sdk_dir)
    root = THIS_DIR.parent

    policies: List[Tuple[str, Path]] = []
    if args.policies:
        for item in args.policies:
            lbl, pstr = item.split("=", 1)
            p = assets["factory_onnx"] if pstr.upper() == "FACTORY" else Path(pstr).resolve()
            policies.append((lbl, p))
    else:
        defaults = [
            ("V2", root / "release/s10_bounty1_v2/policy.onnx"),
            ("Factory", assets["factory_onnx"]),
            ("V1", root / "release/s10_bounty1/policy.onnx"),
            ("PR50", root / "reports/pr50_scout/policy.onnx"),
            ("PR51", root / "reports/pr51_scout/best_s10_policy_latest.onnx"),
        ]
        for lbl, p in defaults:
            if p.exists():
                c = ev.validate_onnx_contract(p)
                if c["contract_ok"]:
                    policies.append((lbl, p))
                else:
                    print(f"[skip] {lbl} ({p}) contract mismatch: {c['errors']}", flush=True)

    primary_label = policies[0][0]
    reports: Dict[str, Dict[str, Any]] = {}
    for idx, (lbl, ppath) in enumerate(policies):
        full_stress = (idx == 0)  # Full 26x2=52 stress matrix on primary (V2), focused 10-cell stress on comparison policies
        print(f"[xray] Evaluating {lbl} ({ppath.name}, full_stress={full_stress})...", flush=True)
        rep = evaluate_policy_xray(lbl, ppath, sdk_dir, args.workers, include_full_stress=full_stress)
        reports[lbl] = rep
        yp = rep["results"]["low_y_p005"]
        ym = rep["results"]["low_y_m005"]
        print(
            f"[xray] Done {lbl} in {rep['elapsed_s']}s | "
            f"Y+0.05={yp['vy_mean']:+.4f} (air={yp['gait']['mean_airborne_frac']*100:.1f}%, "
            f"swing={yp['gait']['min_wheel_swing_peak_mm']:.1f}/{yp['gait']['mean_wheel_swing_peak_mm']:.1f}mm, "
            f"slip/disp={yp['slip_to_disp_ratio']*100:.0f}%) | "
            f"Y-0.05={ym['vy_mean']:+.4f} (air={ym['gait']['mean_airborne_frac']*100:.1f}%)",
            flush=True,
        )

    md = render_markdown(reports, primary_label)
    payload = {
        "schema_version": "1.0-lateral-xray",
        "env": {"platform": f"{platform.system()} {platform.machine()}", "mujoco_version": mujoco.__version__},
        "primary": primary_label,
        "policies": reports,
    }
    if args.out_json:
        pj = Path(args.out_json)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[xray] Saved JSON -> {pj}", flush=True)
    if args.out_md:
        pm = Path(args.out_md)
        pm.parent.mkdir(parents=True, exist_ok=True)
        pm.write_text(md, encoding="utf-8")
        print(f"[xray] Saved Markdown -> {pm}", flush=True)
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

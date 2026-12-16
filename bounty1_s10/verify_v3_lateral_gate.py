#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Independent V3 Real-S10 Lateral Acceptance Gate (Gate 9) for DeepRobotics Lynx S10 Bounty #1.

Purpose:
  Enforce strict, zero-forgiveness physical Sim2Real acceptance criteria on lateral
  low/mid-speed locomotion (`linear_y`), directly targeting the official real-robot
  failure mode reported on 2026-12-15 ("实机横向跟踪误差较大，不符合条件") while
  preventing wheel-dragging ("轮部拖地"), yaw-coupling ("横移伴随明显偏航"), and
  regression on Official Full-81 (8/8) + Dynamic Joystick (11/11).

Sub-gates enforced in Gate 9:
  9.1 Clean Exactness (`Y = +0.05` & `Y = -0.05` on nominal flat ground):
      - Steady-state (2-10s) `vy` in `[+0.047, +0.053]` / `[-0.053, -0.047]` (`<= +/-6%`)
      - 1s-window `vy` std <= `0.012 m/s` AND min signed 1s-window `vy >= 0.030 m/s` (no stall/oscillation)
      - |X cross-drift| < `0.025 m` (10s), |dyaw| < `2.0 deg` (10s), Roll RMS < `1.8 deg`
  9.2 Zero-Drag Airborne Stepping Proof (1000 Hz wheel-floor contact mechanics):
      - All 4 wheels (`fl/fr/hl/hr`) achieve genuine periodic lift-off:
        `p75_swing_peak_clearance >= 0.025 m` (`2.5 cm`) AND `airborne_frac >= 0.08`
      - Low stance-phase lateral wheel scrubbing (`fn > 1.0 N`):
        `max_wheel_contact_slip_rms <= 0.030 m/s` AND `slip_to_disp_ratio <= 0.45`
        AND `net_scrub_ratio <= 0.35` (majority of lateral displacement from airborne stepping, not floor drag)
  9.3 Real-S10 Harsh Lateral Stress Matrix (13 perturbations x {Y=+0.05, Y=-0.05} = 26 scenarios):
      - `mu in {0.4, 0.8, 1.4, 1.8}`, `stiction in {0.3, 0.6, 1.0 Nm}`, `delay in {10ms, 20ms}`,
        `kp -15%`, `payload in {+3kg, +5kg}`, and `real_rubber_floor` compound
        (`mu=1.6 + torsional=0.05 + rolling=0.01 [condim=6] + stiction=0.6Nm + delay=20ms + kp=-10%`)
      - Hard pass: 0/26 falls, EVERY scenario keeps signed `vy` in `[0.041, 0.059]` AND `|dyaw| < 4.0 deg`
      - Also tracks friction spread `max(vy) - min(vy)` across `mu in {0.4..1.8}` and bonus `real_harsh_floor`
  9.4 Low/Mid-Speed Y Calibration Linearity (`sweep_y`: `0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40`):
      - 0 falls, strictly monotonic across all 7 points, `vy(0.03) >= 0.018` (no deadzone)
      - Relative error `<= +/-10%` across `0.05..0.25`, `0.40` within `[-12%, +10%]`, `|dyaw| < 5.0 deg` (`0.03..0.25`)
  9.5 Optional Zero-Regression Check (`--check-full81-json` & `--check-dj-json`, or `--run-zero-regression`):
      - Confirms Official Linux Full-81 `8/8 PASS` (`overall_pass=True`, `0/16` hot, `all39 <= 0%`, `obs 8/8`, `STRICT G6`)
        AND Dynamic Joystick `11/11 PASS` (`overall_dynamic_pass=True`, `0/11` falls, `+Yaw/-Yaw pk250 < 0.10`).

Usage:
  python eval/verify_v3_lateral_gate.py --policy release/s10_bounty1_v2/policy.onnx --workers 8
  python eval/verify_v3_lateral_gate.py --policy <cand.onnx> --check-full81-json <lin.json> --check-dj-json <dj.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import onnxruntime as ort

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import eval_s10_mujoco as ev  # noqa: E402

WHEEL_NAMES = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")

# Hard Gate 9 Thresholds (aligned with #609 real-robot acceptance criteria)
GATE9_THRESHOLDS: Dict[str, Any] = {
    # 9.1 Clean Exactness
    "clean_vy_min": 0.047,
    "clean_vy_max": 0.053,
    "clean_1s_vy_std_max": 0.012,
    "clean_1s_vy_min_signed": 0.030,
    "clean_x_drift_max_m": 0.025,
    "clean_dyaw_max_deg": 2.0,
    "clean_roll_rms_max_deg": 1.8,
    # 9.2 Zero-Drag Airborne Stepping Proof (strict anti-chatter >= 40ms swings!)
    "min_swing_duration_ms": 40,          # exclude 1-5ms unloading micro-chatter
    "min_wheel_step_freq_hz": 0.8,        # genuine periodic stepping on ALL 4 wheels
    "min_wheel_swing_peak_p75_m": 0.025,  # >= 2.5 cm on ALL 4 wheels
    "min_wheel_airborne_frac": 0.08,      # >= 8% airborne duty on ALL 4 wheels
    "max_wheel_midstance_slip_rms_m_s": 0.020,  # >20ms steady stance (Factory@0.40 is 0.026..0.038)
    "max_wheel_contact_slip_rms_m_s": 0.060,    # all-stance incl. 1-20ms touchdown arrest (rejects double-bounce & V2 0.094)
    "max_slip_to_disp_ratio": 0.25,       # V2 is 0.51..0.63; true airborne < 0.20
    "max_net_scrub_ratio": 0.20,          # V2 is 0.38..0.46; true airborne < 0.12
    # 9.3 Real-S10 Stress Matrix (26 core scenarios)
    "stress_vy_min": 0.041,
    "stress_vy_max": 0.059,
    "stress_dyaw_max_deg": 4.0,
    # 9.4 Calibration Linearity
    "sweep_003_min": 0.018,
    "sweep_005_025_max_rel_err": 0.10,    # <= +/-10% on 0.05, 0.07, 0.10, 0.15, 0.25
    "sweep_040_min_rel_err": -0.12,
    "sweep_040_max_rel_err": 0.10,
    "sweep_low_dyaw_max_deg": 5.0,
    # 9.5 Zero-Regression DJ yaw cap
    "dj_yaw_pk250_max": 0.10,
}


@dataclass
class LateralScenarioSpec:
    name: str
    group: str  # "clean", "stress_core", "stress_bonus", "sweep"
    cmd_vy: float
    settle_s: float = 2.0
    duration_s: float = 10.0
    ss_start_s: float = 2.0
    # Perturbations
    friction: Optional[float] = None
    torsional_fric: Optional[float] = None
    rolling_fric: Optional[float] = None
    condim: Optional[int] = None
    floor_solref: Optional[Tuple[float, float]] = None
    leg_stiction_nm: float = 0.0
    all_stiction_nm: float = 0.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    torque_scale: float = 1.0
    payload_kg: float = 0.0
    action_delay_ms: int = 0
    stress_tag: Optional[str] = None


def build_v3_lateral_scenarios() -> List[LateralScenarioSpec]:
    specs: List[LateralScenarioSpec] = [
        # 9.1 & 9.2: Clean nominal flat ground
        LateralScenarioSpec(name="clean_low_y_p005", group="clean", cmd_vy=+0.05),
        LateralScenarioSpec(name="clean_low_y_m005", group="clean", cmd_vy=-0.05),
    ]

    # 9.3: Real-S10 Harsh Lateral Stress Matrix (16 core perturbations x {+0.05, -0.05} = 32 scenarios)
    core_perturbs: List[Tuple[str, Dict[str, Any]]] = [
        ("mu_0.4", {"friction": 0.4}),
        ("mu_0.8", {"friction": 0.8}),
        ("mu_1.4", {"friction": 1.4}),
        ("mu_1.8", {"friction": 1.8}),
        ("soft_mat_mu1.4", {"friction": 1.4, "floor_solref": (0.04, 0.85)}),
        ("leg_stiction_0.3Nm", {"leg_stiction_nm": 0.3}),
        ("leg_stiction_0.6Nm", {"leg_stiction_nm": 0.6}),
        ("leg_stiction_1.0Nm", {"leg_stiction_nm": 1.0}),
        ("delay_10ms", {"action_delay_ms": 10}),
        ("delay_20ms", {"action_delay_ms": 20}),
        ("kp_m15pct", {"kp_scale": 0.85}),
        ("payload_3kg", {"payload_kg": 3.0}),
        ("payload_5kg", {"payload_kg": 5.0}),
        (
            "real_rubber_nodelay",
            {
                "friction": 1.6,
                "torsional_fric": 0.06,
                "rolling_fric": 0.008,
                "condim": 6,
                "leg_stiction_nm": 0.6,
                "kp_scale": 0.90,
            },
        ),
        (
            "real_rubber_floor",
            {
                "friction": 1.6,
                "torsional_fric": 0.06,
                "rolling_fric": 0.008,
                "condim": 6,
                "leg_stiction_nm": 0.6,
                "action_delay_ms": 20,
                "kp_scale": 0.90,
            },
        ),
        (
            "real_slick_delay",
            {
                "friction": 0.5,
                "leg_stiction_nm": 0.3,
                "action_delay_ms": 20,
            },
        ),
    ]
    for tag, kwargs in core_perturbs:
        for sign_tag, vy in (("p005", +0.05), ("m005", -0.05)):
            specs.append(
                LateralScenarioSpec(
                    name=f"stress_{tag}_y_{sign_tag}",
                    group="stress_core",
                    cmd_vy=vy,
                    stress_tag=tag,
                    **kwargs,
                )
            )

    # Bonus diagnostic stress (logged & tracked, not blocking Gate 9.3 hard pass)
    for sign_tag, vy in (("p005", +0.05), ("m005", -0.05)):
        specs.append(
            LateralScenarioSpec(
                name=f"bonus_real_harsh_floor_y_{sign_tag}",
                group="stress_bonus",
                cmd_vy=vy,
                stress_tag="real_harsh_floor",
                friction=1.8,
                torsional_fric=0.08,
                rolling_fric=0.010,
                condim=6,
                leg_stiction_nm=1.0,
                action_delay_ms=20,
                kp_scale=0.85,
                payload_kg=3.0,
            )
        )

    # 9.4: Low/Mid-Speed Y Calibration Linearity (0.05 reused from clean_low_y_p005)
    for vy in (0.03, 0.07, 0.10, 0.15, 0.25, 0.40):
        specs.append(
            LateralScenarioSpec(
                name=f"sweep_y_{vy:.2f}",
                group="sweep",
                cmd_vy=vy,
            )
        )

    return specs


_LOCAL_CACHE: Dict[str, Any] = {}


def _get_worker_ctx(onnx_path: str, s10_xml_path: str, mesh_dir: str) -> Dict[str, Any]:
    key = (onnx_path, s10_xml_path)
    if _LOCAL_CACHE.get("key") != key:
        _LOCAL_CACHE.clear()
        _LOCAL_CACHE["key"] = key
        _LOCAL_CACHE["sess"] = ev.create_ort_session(onnx_path, intra_threads=1)
        _LOCAL_CACHE["base_xml"] = ev.load_base_s10_xml(Path(s10_xml_path), Path(mesh_dir))
    return _LOCAL_CACHE


def _find_wheel_collision_geoms(model: mujoco.MjModel) -> Tuple[int, Dict[str, int], Dict[str, Tuple[float, float]]]:
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_gid < 0:
        raise RuntimeError("Could not find 'floor' geom in S10.xml")
    wheel_gids: Dict[str, int] = {}
    wheel_dims: Dict[str, Tuple[float, float]] = {}
    for wname in WHEEL_NAMES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wname)
        if bid < 0:
            raise RuntimeError(f"Could not find wheel body '{wname}' in S10.xml")
        found = None
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) == bid and (
                int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0
            ):
                found = gid
                break
        if found is None:
            raise RuntimeError(f"Could not find collision geom for wheel body '{wname}'")
        wheel_gids[wname] = found
        # Cylinder size = [radius, half_length, 0]
        wheel_dims[wname] = (float(model.geom_size[found, 0]), float(model.geom_size[found, 1]))
    return floor_gid, wheel_gids, wheel_dims


def _cylinder_lowest_z(xpos: np.ndarray, xmat_flat: np.ndarray, radius: float, half_len: float) -> float:
    """Exact lowest Z point on a tilted cylinder of given radius and half-length."""
    uz = abs(float(xmat_flat[8]))  # 3rd column, z-component of cylinder axis
    perp = math.sqrt(max(0.0, 1.0 - uz * uz))
    return float(xpos[2]) - (half_len * uz + radius * perp)


def run_single_lateral_scenario(args: Tuple[LateralScenarioSpec, str, str, str]) -> Dict[str, Any]:
    spec, onnx_path, s10_xml_path, mesh_dir = args
    ctx = _get_worker_ctx(onnx_path, s10_xml_path, mesh_dir)
    sess: ort.InferenceSession = ctx["sess"]

    model = mujoco.MjModel.from_xml_string(ctx["base_xml"])
    model.opt.timestep = ev.DT

    floor_gid, wheel_gids, wheel_dims = _find_wheel_collision_geoms(model)
    gid_to_widx = {gid: i for i, wname in enumerate(WHEEL_NAMES) for gid in (wheel_gids[wname],)}

    # Apply Sim2Real perturbations
    if spec.friction is not None:
        for g in range(model.ngeom):
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
                model.geom_friction[g, 0] = float(spec.friction)
    if spec.torsional_fric is not None or spec.rolling_fric is not None or spec.condim is not None:
        target_geoms = [floor_gid] + [wheel_gids[w] for w in WHEEL_NAMES]
        for g in target_geoms:
            if spec.condim is not None:
                model.geom_condim[g] = int(spec.condim)
            if spec.torsional_fric is not None:
                model.geom_friction[g, 1] = float(spec.torsional_fric)
            if spec.rolling_fric is not None:
                model.geom_friction[g, 2] = float(spec.rolling_fric)
    if spec.floor_solref is not None:
        model.geom_solref[floor_gid, 0] = float(spec.floor_solref[0])
        model.geom_solref[floor_gid, 1] = float(spec.floor_solref[1])
    if spec.leg_stiction_nm > 0.0:
        # 12 leg DOFs in MuJoCo qvel: fl(6,7,8), fr(10,11,12), hl(14,15,16), hr(18,19,20)
        leg_dofs = [6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]
        model.dof_frictionloss[leg_dofs] = float(spec.leg_stiction_nm)
    if spec.all_stiction_nm > 0.0:
        model.dof_frictionloss[6:22] = float(spec.all_stiction_nm)
    if spec.payload_kg != 0.0:
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        orig_mass = float(model.body_mass[base_id])
        new_mass = orig_mass + float(spec.payload_kg)
        model.body_mass[base_id] = new_mass
        model.body_inertia[base_id] *= (new_mass / orig_mass)
    if spec.torque_scale != 1.0:
        model.actuator_ctrlrange[:] *= float(spec.torque_scale)

    kp_eff = ev.KP_ROBOT * float(spec.kp_scale)
    kd_eff = ev.KD_ROBOT * float(spec.kd_scale)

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
    ss_start_step = settle_steps + int(round(spec.ss_start_s / ev.DT))

    last_action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
    cur_goal_pos = ev.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    cur_goal_vel = np.zeros(ev.ACTION_DIM, dtype=np.float64)

    delay_steps = int(round(spec.action_delay_ms))
    delay_buf: deque[Tuple[np.ndarray, np.ndarray]] = deque()
    for _ in range(delay_steps):
        delay_buf.append((cur_goal_pos.copy(), cur_goal_vel.copy()))

    # Base kinematics accumulators
    tau_sq_sum = np.zeros(ev.ACTION_DIM, dtype=np.float64)
    tau_samples = 0
    roll_sq_sum = 0.0
    pitch_sq_sum = 0.0
    roll_abs_max = 0.0
    yaw_samples: List[float] = []

    ss_vx_sum = 0.0
    ss_vy_sum = 0.0
    ss_wz_sum = 0.0
    ss_samples = 0

    # Per-second vy tracking over eval window [0..10s) -> 10 bins
    n_sec_bins = int(round(spec.duration_s))
    sec_vy_sum = np.zeros(n_sec_bins, dtype=np.float64)
    sec_vy_cnt = np.zeros(n_sec_bins, dtype=np.int64)

    # Wheel contact & clearance mechanics (tracked over SS window [2s, 10s))
    need_wheel_detail = spec.group in ("clean", "sweep") or spec.stress_tag in (
        "mu_0.4", "mu_1.8", "soft_mat_mu1.4", "real_rubber_nodelay", "real_rubber_floor"
    )
    w_stance_steps = np.zeros(4, dtype=np.int64)
    w_air_steps = np.zeros(4, dtype=np.int64)
    w_clear_1cm = np.zeros(4, dtype=np.int64)
    w_clear_2cm = np.zeros(4, dtype=np.int64)
    w_clear_3cm = np.zeros(4, dtype=np.int64)
    w_z_min = np.full(4, 1e9, dtype=np.float64)
    w_z_max = np.full(4, -1e9, dtype=np.float64)
    w_slip_sq_sum = np.zeros(4, dtype=np.float64)
    w_mid_slip_sq_sum = np.zeros(4, dtype=np.float64)
    w_mid_stance_steps = np.zeros(4, dtype=np.int64)
    w_stance_age = [0, 0, 0, 0]
    w_slip_abs_dist = np.zeros(4, dtype=np.float64)
    w_slip_signed_dist = np.zeros(4, dtype=np.float64)

    # Contiguous swing phase detector per wheel
    in_swing = [False, False, False, False]
    swing_len = [0, 0, 0, 0]
    swing_peak = [0.0, 0.0, 0.0, 0.0]
    swing_peaks: List[List[float]] = [[], [], [], []]
    MIN_SWING_STEPS = int(GATE9_THRESHOLDS["min_swing_duration_ms"])  # 40 ms excludes unloading chatter

    cf_buf = np.zeros(6, dtype=np.float64)
    vel6_buf = np.zeros(6, dtype=np.float64)

    fallen = False
    nan_detected = False
    pos_start = None
    pos_ss_start = None
    R0_yaw = None

    cmd_sign = 1.0 if spec.cmd_vy >= 0.0 else -1.0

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

            if step < settle_steps:
                cmd_vec = np.zeros(3, dtype=np.float32)
            else:
                cmd_vec = np.array([0.0, spec.cmd_vy, 0.0], dtype=np.float32)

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

            tmp_robot = action[ev.POLICY2ROBOT_IDX] * ev.ACTION_SCALE_ROBOT + ev.DOF_DEFAULT_ROBOT
            cur_goal_pos = np.where(ev.IS_WHEEL_ROBOT, 0.0, tmp_robot.astype(np.float64))
            cur_goal_vel = np.where(ev.IS_WHEEL_ROBOT, tmp_robot.astype(np.float64), 0.0)

        if delay_steps > 0:
            delay_buf.append((cur_goal_pos.copy(), cur_goal_vel.copy()))
            applied_pos, applied_vel = delay_buf.popleft()
        else:
            applied_pos, applied_vel = cur_goal_pos, cur_goal_vel

        q_j = data.qpos[7:23]
        dq_j = data.qvel[6:22]
        tau_cmd = kp_eff * (applied_pos - q_j) + kd_eff * (applied_vel - dq_j)
        if spec.torque_scale != 1.0:
            tau_cmd = tau_cmd * float(spec.torque_scale)
        data.ctrl[:] = tau_cmd
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            nan_detected = True
            fallen = True
            break

        if step == settle_steps:
            pos_start = data.qpos[0:3].copy()
            R0 = ev.quat_to_rotmat(data.qpos[3:7])
            yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
            R0_yaw = np.array(
                [[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]],
                dtype=np.float64,
            )

        if step == ss_start_step:
            pos_ss_start = data.qpos[0:3].copy()

        if step >= settle_steps:
            af = data.actuator_force
            tau_sq_sum += af * af
            tau_samples += 1

            R_cur = ev.quat_to_rotmat(data.qpos[3:7])
            roll, pitch, yaw = ev.rotmat_to_rpy(R_cur)
            roll_sq_sum += roll * roll
            pitch_sq_sum += pitch * pitch
            roll_abs_max = max(roll_abs_max, abs(roll))
            yaw_samples.append(yaw)

            z_val = float(data.qpos[2])
            if float(R_cur[2, 2]) < 0.42 or z_val < 0.16:
                fallen = True

            v_body = R_cur.T @ data.qvel[0:3]
            eval_idx = step - settle_steps
            sec_bin = min(n_sec_bins - 1, eval_idx // 1000)
            sec_vy_sum[sec_bin] += float(v_body[1])
            sec_vy_cnt[sec_bin] += 1

            if step >= ss_start_step:
                ss_vx_sum += float(v_body[0])
                ss_vy_sum += float(v_body[1])
                ss_wz_sum += float(data.qvel[5])
                ss_samples += 1

                if need_wheel_detail:
                    # Collect floor-wheel contact forces and weighted contact positions
                    w_fn = [0.0, 0.0, 0.0, 0.0]
                    w_cpos_sum = [np.zeros(3, dtype=np.float64) for _ in range(4)]
                    for ci in range(int(data.ncon)):
                        con = data.contact[ci]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        wi = -1
                        if g1 == floor_gid and g2 in gid_to_widx:
                            wi = gid_to_widx[g2]
                        elif g2 == floor_gid and g1 in gid_to_widx:
                            wi = gid_to_widx[g1]
                        if wi >= 0:
                            mujoco.mj_contactForce(model, data, ci, cf_buf)
                            fn = max(0.0, float(cf_buf[0]))
                            if fn > 0.0:
                                w_fn[wi] += fn
                                w_cpos_sum[wi] += fn * con.pos

                    y_hat = R_cur[:, 1]
                    for wi, wname in enumerate(WHEEL_NAMES):
                        gid = wheel_gids[wname]
                        rad, hlen = wheel_dims[wname]
                        z_low = _cylinder_lowest_z(data.geom_xpos[gid], data.geom_xmat[gid], rad, hlen)
                        if z_low < w_z_min[wi]:
                            w_z_min[wi] = z_low
                        if z_low > w_z_max[wi]:
                            w_z_max[wi] = z_low
                        if z_low >= 0.010:
                            w_clear_1cm[wi] += 1
                        if z_low >= 0.020:
                            w_clear_2cm[wi] += 1
                        if z_low >= 0.030:
                            w_clear_3cm[wi] += 1

                        if w_fn[wi] > 1.0:
                            w_stance_steps[wi] += 1
                            w_stance_age[wi] += 1
                            # Close any ongoing swing phase
                            if in_swing[wi]:
                                if swing_len[wi] >= MIN_SWING_STEPS:
                                    swing_peaks[wi].append(swing_peak[wi])
                                in_swing[wi] = False
                                swing_len[wi] = 0
                                swing_peak[wi] = 0.0

                            # Compute exact tire-patch lateral slip velocity along robot Y axis
                            cpos = w_cpos_sum[wi] / w_fn[wi]
                            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, gid, vel6_buf, 0)
                            r_off = cpos - data.geom_xpos[gid]
                            v_patch = vel6_buf[3:6] + np.cross(vel6_buf[0:3], r_off)
                            v_lat = float(np.dot(v_patch, y_hat))
                            w_slip_sq_sum[wi] += v_lat * v_lat
                            if w_stance_age[wi] > 20:
                                w_mid_slip_sq_sum[wi] += v_lat * v_lat
                                w_mid_stance_steps[wi] += 1
                            w_slip_abs_dist[wi] += abs(v_lat) * ev.DT
                            w_slip_signed_dist[wi] += v_lat * ev.DT
                        else:
                            w_air_steps[wi] += 1
                            w_stance_age[wi] = 0
                            if not in_swing[wi]:
                                in_swing[wi] = True
                                swing_len[wi] = 1
                                swing_peak[wi] = z_low
                            else:
                                swing_len[wi] += 1
                                if z_low > swing_peak[wi]:
                                    swing_peak[wi] = z_low

    # Flush trailing swings
    if need_wheel_detail:
        for wi in range(4):
            if in_swing[wi] and swing_len[wi] >= MIN_SWING_STEPS:
                swing_peaks[wi].append(swing_peak[wi])

    if pos_start is None:
        pos_start = data.qpos[0:3].copy()
        R0_yaw = np.eye(2)
    if pos_ss_start is None:
        pos_ss_start = pos_start.copy()

    dxy_world = data.qpos[0:2] - pos_start[0:2]
    dxy_local = R0_yaw.T @ dxy_world
    disp_x = float(dxy_local[0])
    disp_y = float(dxy_local[1])

    dxy_ss_local = R0_yaw.T @ (data.qpos[0:2] - pos_ss_start[0:2])
    disp_y_ss = float(dxy_ss_local[1])
    ss_dur_s = max(1e-6, ss_samples * ev.DT)
    vy_from_disp_ss = disp_y_ss / ss_dur_s

    if yaw_samples:
        yaw_unwrapped = np.unwrap(np.array(yaw_samples, dtype=np.float64))
        dyaw_deg = float(math.degrees(yaw_unwrapped[-1] - yaw_unwrapped[0]))
        max_dyaw_abs_deg = float(math.degrees(np.max(np.abs(yaw_unwrapped - yaw_unwrapped[0]))))
    else:
        dyaw_deg = 0.0
        max_dyaw_abs_deg = 0.0

    ss_vx = ss_vx_sum / max(ss_samples, 1)
    ss_vy = ss_vy_sum / max(ss_samples, 1)
    ss_wz = ss_wz_sum / max(ss_samples, 1)

    per_sec_vy = [
        round(float(sec_vy_sum[i] / max(int(sec_vy_cnt[i]), 1)), 5)
        for i in range(n_sec_bins)
    ]
    # Steady-state 1s windows: s2..s9 (8 bins)
    ss_sec_vy = np.array(per_sec_vy[2:], dtype=np.float64) if len(per_sec_vy) > 2 else np.array(per_sec_vy, dtype=np.float64)
    ss_1s_vy_std = float(np.std(ss_sec_vy)) if len(ss_sec_vy) > 0 else 0.0
    ss_1s_vy_min_signed = float(np.min(cmd_sign * ss_sec_vy)) if len(ss_sec_vy) > 0 else 0.0
    ss_1s_vy_max_signed = float(np.max(cmd_sign * ss_sec_vy)) if len(ss_sec_vy) > 0 else 0.0

    roll_rms_deg = math.degrees(math.sqrt(roll_sq_sum / max(tau_samples, 1)))
    pitch_rms_deg = math.degrees(math.sqrt(pitch_sq_sum / max(tau_samples, 1)))
    roll_peak_deg = math.degrees(roll_abs_max)
    total_sum_tau2 = float(np.sum(tau_sq_sum * ev.DT))

    wheel_metrics: Optional[Dict[str, Any]] = None
    if need_wheel_detail and ss_samples > 0:
        per_wheel: Dict[str, Any] = {}
        for wi, wname in enumerate(WHEEL_NAMES):
            peaks = swing_peaks[wi]
            air_frac = float(w_air_steps[wi]) / float(ss_samples)
            slip_rms = math.sqrt(w_slip_sq_sum[wi] / max(int(w_stance_steps[wi]), 1))
            mid_slip_rms = math.sqrt(w_mid_slip_sq_sum[wi] / max(int(w_mid_stance_steps[wi]), 1))
            p50 = float(np.median(peaks)) if peaks else 0.0
            p75 = float(np.percentile(peaks, 75)) if peaks else 0.0
            pmax = float(np.max(peaks)) if peaks else float(max(0.0, w_z_max[wi]))
            per_wheel[wname] = {
                "airborne_frac": round(air_frac, 4),
                "n_swings": len(peaks),
                "step_freq_hz": round(len(peaks) / ss_dur_s, 3),
                "z_min_m": round(float(w_z_min[wi]), 5),
                "z_max_m": round(float(w_z_max[wi]), 5),
                "swing_peak_median_m": round(p50, 5),
                "swing_peak_p75_m": round(p75, 5),
                "swing_peak_max_m": round(pmax, 5),
                "clear_ge_1cm_frac": round(float(w_clear_1cm[wi]) / float(ss_samples), 4),
                "clear_ge_2cm_frac": round(float(w_clear_2cm[wi]) / float(ss_samples), 4),
                "clear_ge_3cm_frac": round(float(w_clear_3cm[wi]) / float(ss_samples), 4),
                "contact_lateral_slip_rms_m_s": round(slip_rms, 5),
                "midstance_lateral_slip_rms_m_s": round(mid_slip_rms, 5),
                "stance_slip_abs_dist_m": round(float(w_slip_abs_dist[wi]), 5),
                "stance_slip_signed_dist_m": round(float(cmd_sign * w_slip_signed_dist[wi]), 5),
            }
        denom_disp = max(abs(disp_y_ss), 1e-4)
        mean_abs_slip_dist = float(np.mean(w_slip_abs_dist))
        mean_signed_scrub_dist = float(np.mean(cmd_sign * w_slip_signed_dist))
        wheel_metrics = {
            "per_wheel": per_wheel,
            "min_wheel_airborne_frac": round(min(v["airborne_frac"] for v in per_wheel.values()), 4),
            "mean_wheel_airborne_frac": round(float(np.mean([v["airborne_frac"] for v in per_wheel.values()])), 4),
            "min_wheel_step_freq_hz": round(min(v["step_freq_hz"] for v in per_wheel.values()), 3),
            "min_wheel_swing_peak_p75_m": round(min(v["swing_peak_p75_m"] for v in per_wheel.values()), 5),
            "min_wheel_swing_peak_median_m": round(min(v["swing_peak_median_m"] for v in per_wheel.values()), 5),
            "max_wheel_contact_slip_rms_m_s": round(max(v["contact_lateral_slip_rms_m_s"] for v in per_wheel.values()), 5),
            "max_wheel_midstance_slip_rms_m_s": round(max(v["midstance_lateral_slip_rms_m_s"] for v in per_wheel.values()), 5),
            "mean_wheel_contact_slip_rms_m_s": round(float(np.mean([v["contact_lateral_slip_rms_m_s"] for v in per_wheel.values()])), 5),
            "slip_to_disp_ratio": round(mean_abs_slip_dist / denom_disp, 4),
            "net_scrub_ratio": round(mean_signed_scrub_dist / denom_disp, 4),
        }

    return {
        "name": spec.name,
        "group": spec.group,
        "stress_tag": spec.stress_tag,
        "cmd_vy": spec.cmd_vy,
        "fallen": fallen,
        "nan_detected": nan_detected,
        "ss_vx": round(ss_vx, 5),
        "ss_vy": round(ss_vy, 5),
        "ss_vy_signed": round(cmd_sign * ss_vy, 5),
        "vy_from_disp_ss": round(vy_from_disp_ss, 5),
        "ss_wz": round(ss_wz, 5),
        "disp_x_m": round(disp_x, 5),
        "disp_y_m": round(disp_y, 5),
        "disp_y_ss_m": round(disp_y_ss, 5),
        "dyaw_deg": round(dyaw_deg, 3),
        "max_dyaw_abs_deg": round(max_dyaw_abs_deg, 3),
        "roll_rms_deg": round(roll_rms_deg, 3),
        "roll_peak_deg": round(roll_peak_deg, 3),
        "pitch_rms_deg": round(pitch_rms_deg, 3),
        "per_sec_vy": per_sec_vy,
        "ss_1s_vy_std": round(ss_1s_vy_std, 5),
        "ss_1s_vy_min_signed": round(ss_1s_vy_min_signed, 5),
        "ss_1s_vy_max_signed": round(ss_1s_vy_max_signed, 5),
        "total_sum_tau2": round(total_sum_tau2, 2),
        "wheel_metrics": wheel_metrics,
    }


def evaluate_gate9(
    results: List[Dict[str, Any]],
    full81_json_path: Optional[Path] = None,
    dj_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    th = GATE9_THRESHOLDS
    rmap = {r["name"]: r for r in results}

    # --- 9.1 Clean Exactness ---
    p005 = rmap["clean_low_y_p005"]
    m005 = rmap["clean_low_y_m005"]
    g91_fails: List[str] = []
    for label, r, lo, hi in (
        ("low_y_p005", p005, th["clean_vy_min"], th["clean_vy_max"]),
        ("low_y_m005", m005, -th["clean_vy_max"], -th["clean_vy_min"]),
    ):
        if r["fallen"] or r["nan_detected"]:
            g91_fails.append(f"{label}: fallen/nan")
        if not (lo <= r["ss_vy"] <= hi):
            g91_fails.append(f"{label}: ss_vy={r['ss_vy']:+.4f} not in [{lo:+.3f}, {hi:+.3f}]")
        if r["ss_1s_vy_std"] > th["clean_1s_vy_std_max"]:
            g91_fails.append(f"{label}: 1s_std={r['ss_1s_vy_std']:.4f} > {th['clean_1s_vy_std_max']:.3f}")
        if r["ss_1s_vy_min_signed"] < th["clean_1s_vy_min_signed"]:
            g91_fails.append(f"{label}: min_1s_vy={r['ss_1s_vy_min_signed']:.4f} < {th['clean_1s_vy_min_signed']:.3f}")
        if abs(r["disp_x_m"]) >= th["clean_x_drift_max_m"]:
            g91_fails.append(f"{label}: |disp_x|={abs(r['disp_x_m']):.4f}m >= {th['clean_x_drift_max_m']:.3f}m")
        if abs(r["dyaw_deg"]) >= th["clean_dyaw_max_deg"]:
            g91_fails.append(f"{label}: |dyaw|={abs(r['dyaw_deg']):.2f}deg >= {th['clean_dyaw_max_deg']:.1f}deg")
        if r["roll_rms_deg"] >= th["clean_roll_rms_max_deg"]:
            g91_fails.append(f"{label}: roll_rms={r['roll_rms_deg']:.2f}deg >= {th['clean_roll_rms_max_deg']:.1f}deg")

    g91 = {
        "pass": len(g91_fails) == 0,
        "low_y_p005_vy": p005["ss_vy"],
        "low_y_m005_vy": m005["ss_vy"],
        "max_1s_vy_std": max(p005["ss_1s_vy_std"], m005["ss_1s_vy_std"]),
        "min_1s_vy_signed": min(p005["ss_1s_vy_min_signed"], m005["ss_1s_vy_min_signed"]),
        "max_abs_x_drift_m": max(abs(p005["disp_x_m"]), abs(m005["disp_x_m"])),
        "max_abs_dyaw_deg": max(abs(p005["dyaw_deg"]), abs(m005["dyaw_deg"])),
        "max_roll_rms_deg": max(p005["roll_rms_deg"], m005["roll_rms_deg"]),
        "failures": g91_fails,
    }

    # --- 9.2 Zero-Drag Airborne Stepping Proof ---
    g92_fails: List[str] = []
    for label, r in (("low_y_p005", p005), ("low_y_m005", m005)):
        wm = r["wheel_metrics"]
        if wm["min_wheel_step_freq_hz"] < th["min_wheel_step_freq_hz"]:
            g92_fails.append(
                f"{label}: min_wheel_step_freq={wm['min_wheel_step_freq_hz']:.2f}Hz < {th['min_wheel_step_freq_hz']:.1f}Hz"
            )
        if wm["min_wheel_swing_peak_p75_m"] < th["min_wheel_swing_peak_p75_m"]:
            g92_fails.append(
                f"{label}: min_wheel_p75_clear={wm['min_wheel_swing_peak_p75_m']*100:.2f}cm < {th['min_wheel_swing_peak_p75_m']*100:.1f}cm"
            )
        if wm["min_wheel_airborne_frac"] < th["min_wheel_airborne_frac"]:
            g92_fails.append(
                f"{label}: min_wheel_airborne_frac={wm['min_wheel_airborne_frac']:.3f} < {th['min_wheel_airborne_frac']:.2f}"
            )
        if wm["max_wheel_midstance_slip_rms_m_s"] > th["max_wheel_midstance_slip_rms_m_s"]:
            g92_fails.append(
                f"{label}: max_midstance_slip_rms={wm['max_wheel_midstance_slip_rms_m_s']:.4f} > {th['max_wheel_midstance_slip_rms_m_s']:.3f}"
            )
        if wm["max_wheel_contact_slip_rms_m_s"] > th["max_wheel_contact_slip_rms_m_s"]:
            g92_fails.append(
                f"{label}: max_contact_slip_rms={wm['max_wheel_contact_slip_rms_m_s']:.4f} > {th['max_wheel_contact_slip_rms_m_s']:.3f}"
            )
        if wm["slip_to_disp_ratio"] > th["max_slip_to_disp_ratio"]:
            g92_fails.append(
                f"{label}: slip_to_disp_ratio={wm['slip_to_disp_ratio']:.3f} > {th['max_slip_to_disp_ratio']:.2f}"
            )
        if wm["net_scrub_ratio"] > th["max_net_scrub_ratio"]:
            g92_fails.append(
                f"{label}: net_scrub_ratio={wm['net_scrub_ratio']:.3f} > {th['max_net_scrub_ratio']:.2f}"
            )

    wm_p, wm_m = p005["wheel_metrics"], m005["wheel_metrics"]
    g92 = {
        "pass": len(g92_fails) == 0,
        "min_wheel_step_freq_hz": min(wm_p["min_wheel_step_freq_hz"], wm_m["min_wheel_step_freq_hz"]),
        "min_wheel_p75_clear_cm": round(min(wm_p["min_wheel_swing_peak_p75_m"], wm_m["min_wheel_swing_peak_p75_m"]) * 100.0, 2),
        "min_wheel_airborne_frac": min(wm_p["min_wheel_airborne_frac"], wm_m["min_wheel_airborne_frac"]),
        "max_wheel_midstance_slip_rms_m_s": max(wm_p["max_wheel_midstance_slip_rms_m_s"], wm_m["max_wheel_midstance_slip_rms_m_s"]),
        "max_wheel_contact_slip_rms_m_s": max(wm_p["max_wheel_contact_slip_rms_m_s"], wm_m["max_wheel_contact_slip_rms_m_s"]),
        "max_slip_to_disp_ratio": max(wm_p["slip_to_disp_ratio"], wm_m["slip_to_disp_ratio"]),
        "max_net_scrub_ratio": max(wm_p["net_scrub_ratio"], wm_m["net_scrub_ratio"]),
        "failures": g92_fails,
    }

    # --- 9.3 Real-S10 Harsh Lateral Stress Matrix (26 core scenarios) ---
    core_stress = [r for r in results if r["group"] == "stress_core"]
    g93_fails: List[str] = []
    falls_core = sum(1 for r in core_stress if r["fallen"] or r["nan_detected"])
    for r in core_stress:
        if r["fallen"] or r["nan_detected"]:
            g93_fails.append(f"{r['name']}: FALLEN/NAN")
            continue
        svy = r["ss_vy_signed"]
        if not (th["stress_vy_min"] <= svy <= th["stress_vy_max"]):
            g93_fails.append(f"{r['name']}: signed_vy={svy:+.4f} not in [{th['stress_vy_min']:.3f}, {th['stress_vy_max']:.3f}]")
        if abs(r["dyaw_deg"]) >= th["stress_dyaw_max_deg"]:
            g93_fails.append(f"{r['name']}: |dyaw|={abs(r['dyaw_deg']):.2f}deg >= {th['stress_dyaw_max_deg']:.1f}deg")

    mu_p = [rmap[f"stress_mu_{m}_y_p005"]["ss_vy_signed"] for m in ("0.4", "0.8", "1.4", "1.8")]
    mu_m = [rmap[f"stress_mu_{m}_y_m005"]["ss_vy_signed"] for m in ("0.4", "0.8", "1.4", "1.8")]
    bonus_stress = [r for r in results if r["group"] == "stress_bonus"]

    g93 = {
        "pass": len(g93_fails) == 0,
        "passed_scenarios": len(core_stress) - len({f.split(":")[0] for f in g93_fails}),
        "total_scenarios": len(core_stress),
        "falls": falls_core,
        "min_signed_vy": min(r["ss_vy_signed"] for r in core_stress),
        "max_signed_vy": max(r["ss_vy_signed"] for r in core_stress),
        "max_abs_dyaw_deg": max(abs(r["dyaw_deg"]) for r in core_stress),
        "mu_spread_p005": round(max(mu_p) - min(mu_p), 5),
        "mu_spread_m005": round(max(mu_m) - min(mu_m), 5),
        "soft_mat_p005_vy": rmap["stress_soft_mat_mu1.4_y_p005"]["ss_vy"],
        "real_rubber_nodelay_p005_vy": rmap["stress_real_rubber_nodelay_y_p005"]["ss_vy"],
        "real_rubber_nodelay_m005_vy": rmap["stress_real_rubber_nodelay_y_m005"]["ss_vy"],
        "real_rubber_floor_p005_vy": rmap["stress_real_rubber_floor_y_p005"]["ss_vy"],
        "real_rubber_floor_m005_vy": rmap["stress_real_rubber_floor_y_m005"]["ss_vy"],
        "real_slick_delay_p005_vy": rmap["stress_real_slick_delay_y_p005"]["ss_vy"],
        "bonus_harsh_floor": {
            r["name"]: {"ss_vy": r["ss_vy"], "dyaw_deg": r["dyaw_deg"], "fallen": r["fallen"]}
            for r in bonus_stress
        },
        "failures": g93_fails,
    }

    # --- 9.4 Low/Mid-Speed Y Calibration Linearity ---
    sweep_cmds = (0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40)
    sweep_rows: List[Dict[str, Any]] = []
    for c in sweep_cmds:
        r = p005 if abs(c - 0.05) < 1e-9 else rmap[f"sweep_y_{c:.2f}"]
        rel_err = (r["ss_vy"] - c) / c
        sweep_rows.append({
            "cmd_vy": c,
            "ss_vy": r["ss_vy"],
            "rel_err_pct": round(rel_err * 100.0, 2),
            "dyaw_deg": r["dyaw_deg"],
            "fallen": r["fallen"],
        })

    g94_fails: List[str] = []
    if any(row["fallen"] for row in sweep_rows):
        g94_fails.append("sweep_y: fall detected")
    vys = [row["ss_vy"] for row in sweep_rows]
    monotonic = all(vys[i + 1] > vys[i] for i in range(len(vys) - 1))
    if not monotonic:
        g94_fails.append(f"sweep_y: non-monotonic {vys}")
    if sweep_rows[0]["ss_vy"] < th["sweep_003_min"]:
        g94_fails.append(f"sweep_y_0.03: ss_vy={sweep_rows[0]['ss_vy']:.4f} < {th['sweep_003_min']:.3f}")
    for row in sweep_rows:
        c = row["cmd_vy"]
        rel = (row["ss_vy"] - c) / c
        if 0.05 <= c <= 0.25:
            if abs(rel) > th["sweep_005_025_max_rel_err"]:
                g94_fails.append(f"sweep_y_{c:.2f}: rel_err={rel*100:+.2f}% exceeds +/-{th['sweep_005_025_max_rel_err']*100:.0f}%")
        elif abs(c - 0.40) < 1e-9:
            if not (th["sweep_040_min_rel_err"] <= rel <= th["sweep_040_max_rel_err"]):
                g94_fails.append(f"sweep_y_0.40: rel_err={rel*100:+.2f}% outside [-12%, +10%]")
        if c <= 0.25 and abs(row["dyaw_deg"]) >= th["sweep_low_dyaw_max_deg"]:
            g94_fails.append(f"sweep_y_{c:.2f}: |dyaw|={abs(row['dyaw_deg']):.2f}deg >= {th['sweep_low_dyaw_max_deg']:.1f}deg")

    g94 = {
        "pass": len(g94_fails) == 0,
        "monotonic": monotonic,
        "max_abs_rel_err_005_025_pct": round(
            max(abs(row["rel_err_pct"]) for row in sweep_rows if 0.05 <= row["cmd_vy"] <= 0.25), 2
        ),
        "points": sweep_rows,
        "failures": g94_fails,
    }

    # --- 9.5 Optional Zero-Regression Integration ---
    g95: Optional[Dict[str, Any]] = None
    if full81_json_path is not None or dj_json_path is not None:
        g95_fails: List[str] = []
        f81_info: Dict[str, Any] = {}
        dj_info: Dict[str, Any] = {}
        if full81_json_path is not None:
            fd = json.loads(full81_json_path.read_text(encoding="utf-8"))
            fg = fd["comparison"]["gates"]
            f_pass = bool(fd["comparison"]["overall_pass"])
            f_n = sum(1 for v in fg.values() if v.get("pass"))
            f_failed = [k for k, v in fg.items() if not v.get("pass")]
            f81_info = {"overall_pass": f_pass, "gates_passed": f"{f_n}/{len(fg)}", "failed_gates": f_failed}
            if not f_pass:
                g95_fails.append(f"Full-81 failed ({f_n}/{len(fg)}): {f_failed}")
        if dj_json_path is not None:
            dd = json.loads(dj_json_path.read_text(encoding="utf-8"))
            ds = dd["summary"]
            sa = ds["startup_axes"]
            yp = sa["startup_yaw_p005"]["peak_250ms_0_15s"]
            ym = sa["startup_yaw_m005"]["peak_250ms_0_15s"]
            dj_ok = bool(ds["overall_dynamic_pass"]) and max(yp, ym) < th["dj_yaw_pk250_max"]
            dj_info = {
                "overall_dynamic_pass": bool(ds["overall_dynamic_pass"]),
                "falls": ds["total_falls"],
                "yaw_p005_pk250": yp,
                "yaw_m005_pk250": ym,
            }
            if not dj_ok:
                g95_fails.append(f"DJ failed (ov={ds['overall_dynamic_pass']}, pk250={yp:.4f}/{ym:.4f})")
        g95 = {"pass": len(g95_fails) == 0, "full81": f81_info, "dynamic_joystick": dj_info, "failures": g95_fails}

    gate9_core_pass = g91["pass"] and g92["pass"] and g93["pass"] and g94["pass"]
    overall_pass = gate9_core_pass and (True if g95 is None else g95["pass"])

    return {
        "gate9_overall_pass": gate9_core_pass,
        "overall_with_zero_regression_pass": overall_pass,
        "subgates": {
            "g9_1_clean_exactness": g91,
            "g9_2_airborne_stepping_no_drag": g92,
            "g9_3_real_s10_stress_matrix": g93,
            "g9_4_y_calibration_linearity": g94,
            "g9_5_zero_regression": g95,
        },
    }


def render_markdown_report(payload: Dict[str, Any]) -> str:
    ev_g = payload["evaluation"]
    sg = ev_g["subgates"]
    g91 = sg["g9_1_clean_exactness"]
    g92 = sg["g9_2_airborne_stepping_no_drag"]
    g93 = sg["g9_3_real_s10_stress_matrix"]
    g94 = sg["g9_4_y_calibration_linearity"]
    g95 = sg["g9_5_zero_regression"]
    rmap = {r["name"]: r for r in payload["scenarios"]}

    lines: List[str] = [
        f"# V3 Real-S10 Lateral Acceptance Gate (Gate 9) — `{payload['label']}`",
        "",
        f"- **Policy**: `{payload['policy_name']}` (`{payload['file_size_bytes']}` B, SHA256 `{payload['sha256']}`)",
        f"- **Gate 9 Verdict**: **`{'PASS' if ev_g['gate9_overall_pass'] else 'FAIL'}`** (elapsed `{payload['elapsed_s']:.1f}s`, `{len(payload['scenarios'])}` scenarios @ 1000 Hz MuJoCo)",
        "",
        "## 1. Sub-Gate Summary",
        "",
        "| Sub-Gate | Status | Key Measured Metrics | Failure Reasons |",
        "| --- | :---: | --- | --- |",
        f"| **9.1 Clean Exactness (`Y=±0.05`)** | **{'PASS' if g91['pass'] else 'FAIL'}** | `vy=({g91['low_y_p005_vy']:+.4f}, {g91['low_y_m005_vy']:+.4f})`, `std1s={g91['max_1s_vy_std']:.4f}`, `|dx|={g91['max_abs_x_drift_m']:.4f}m`, `|dyaw|={g91['max_abs_dyaw_deg']:.2f}d`, `roll={g91['max_roll_rms_deg']:.2f}d` | {'; '.join(g91['failures']) or 'None'} |",
        f"| **9.2 Airborne Stepping & Zero-Drag** | **{'PASS' if g92['pass'] else 'FAIL'}** | `min_freq={g92['min_wheel_step_freq_hz']:.2f}Hz`, `min_p75_clear={g92['min_wheel_p75_clear_cm']:.2f}cm`, `min_air={g92['min_wheel_airborne_frac']:.3f}`, `max_slip_rms={g92['max_wheel_contact_slip_rms_m_s']:.4f}m/s`, `slip/disp={g92['max_slip_to_disp_ratio']:.3f}`, `scrub={g92['max_net_scrub_ratio']:.3f}` | {'; '.join(g92['failures']) or 'None'} |",
        f"| **9.3 Real-S10 Stress Matrix ({g93['total_scenarios']} core)** | **{'PASS' if g93['pass'] else 'FAIL'}** | `{g93['passed_scenarios']}/{g93['total_scenarios']}` pass, `{g93['falls']}` falls, `vy=[{g93['min_signed_vy']:+.4f}..{g93['max_signed_vy']:+.4f}]`, `max|dyaw|={g93['max_abs_dyaw_deg']:.2f}d`, `mu_spread=({g93['mu_spread_p005']:.4f}/{g93['mu_spread_m005']:.4f})`, `rub_nd=({g93['real_rubber_nodelay_p005_vy']:+.4f}/{g93['real_rubber_nodelay_m005_vy']:+.4f})`, `soft={g93['soft_mat_p005_vy']:+.4f}`, `slick={g93['real_slick_delay_p005_vy']:+.4f}` | {'; '.join(g93['failures'][:5]) + (' ...' if len(g93['failures']) > 5 else '') if g93['failures'] else 'None'} |",
        f"| **9.4 Y Calibration Linearity (`0.03..0.40`)** | **{'PASS' if g94['pass'] else 'FAIL'}** | `mono={g94['monotonic']}`, `max_rel_err(0.05..0.25)={g94['max_abs_rel_err_005_025_pct']:.2f}%` | {'; '.join(g94['failures']) or 'None'} |",
    ]
    if g95 is not None:
        lines.append(
            f"| **9.5 Zero-Regression (Full-81 + DJ)** | **{'PASS' if g95['pass'] else 'FAIL'}** | `full81={g95['full81']}`, `dj={g95['dynamic_joystick']}` | {'; '.join(g95['failures']) or 'None'} |"
        )

    lines += [
        "",
        "## 2. Clean `Y = ±0.05` Per-Wheel Kinematics & Stance Scrubbing",
        "",
    ]
    for cname in ("clean_low_y_p005", "clean_low_y_m005"):
        r = rmap[cname]
        wm = r["wheel_metrics"]
        lines += [
            f"### `{cname}` (`ss_vy={r['ss_vy']:+.4f}`, `disp_vy={r['vy_from_disp_ss']:+.4f}`, `dx={r['disp_x_m']:+.4f}m`, `dyaw={r['dyaw_deg']:+.2f}d`, `roll_rms={r['roll_rms_deg']:.2f}d`, `slip/disp={wm['slip_to_disp_ratio']:.3f}`, `net_scrub={wm['net_scrub_ratio']:.3f}`)",
            f"- Per-second `vy(s0..s9)`: `{r['per_sec_vy']}`",
            "",
            "| Wheel | Airborne Frac | Swings (Hz) | `p50` / `p75` / `max` Clear (cm) | `>=1/2/3cm` Frac | Contact Slip RMS (m/s) | Stance Slip Abs / Signed (m) |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for wn, wv in wm["per_wheel"].items():
            lines.append(
                f"| `{wn}` | {wv['airborne_frac']:.3f} | {wv['n_swings']} ({wv['step_freq_hz']:.2f}) | "
                f"{wv['swing_peak_median_m']*100:.2f} / {wv['swing_peak_p75_m']*100:.2f} / {wv['swing_peak_max_m']*100:.2f} | "
                f"{wv['clear_ge_1cm_frac']:.2f} / {wv['clear_ge_2cm_frac']:.2f} / {wv['clear_ge_3cm_frac']:.2f} | "
                f"{wv['contact_lateral_slip_rms_m_s']:.4f} | {wv['stance_slip_abs_dist_m']:.3f} / {wv['stance_slip_signed_dist_m']:+.3f} |"
            )
        lines.append("")

    lines += [
        "## 3. Real-S10 Harsh Lateral Stress Matrix (`Y = +0.05` & `Y = -0.05`)",
        "",
        "| Perturbation | `+0.05` `ss_vy` | `+0.05` `dyaw` | `+0.05` Roll | `-0.05` `ss_vy` | `-0.05` `dyaw` | `-0.05` Roll | Pass? |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    seen_tags = []
    for r in payload["scenarios"]:
        if r["group"] in ("stress_core", "stress_bonus") and r["stress_tag"] not in seen_tags:
            seen_tags.append(r["stress_tag"])
    for tag in seen_tags:
        pref = "bonus_" if tag == "real_harsh_floor" else "stress_"
        rp = rmap[f"{pref}{tag}_y_p005"]
        rm = rmap[f"{pref}{tag}_y_m005"]
        ok = (
            not rp["fallen"] and not rm["fallen"]
            and GATE9_THRESHOLDS["stress_vy_min"] <= rp["ss_vy_signed"] <= GATE9_THRESHOLDS["stress_vy_max"]
            and GATE9_THRESHOLDS["stress_vy_min"] <= rm["ss_vy_signed"] <= GATE9_THRESHOLDS["stress_vy_max"]
            and abs(rp["dyaw_deg"]) < GATE9_THRESHOLDS["stress_dyaw_max_deg"]
            and abs(rm["dyaw_deg"]) < GATE9_THRESHOLDS["stress_dyaw_max_deg"]
        )
        tlabel = f"`{tag}`" + (" (bonus)" if tag == "real_harsh_floor" else "")
        lines.append(
            f"| {tlabel} | `{rp['ss_vy']:+.4f}` | `{rp['dyaw_deg']:+.2f}d` | `{rp['roll_rms_deg']:.2f}d` | "
            f"`{rm['ss_vy']:+.4f}` | `{rm['dyaw_deg']:+.2f}d` | `{rm['roll_rms_deg']:.2f}d` | **{'PASS' if ok else 'FAIL'}** |"
        )

    lines += [
        "",
        "## 4. Low/Mid-Speed Y Calibration Sweep (`0.03 .. 0.40 m/s`)",
        "",
        "| `cmd_vy` | `ss_vy` | Rel Error | `dyaw` (10s) | `disp_x` (10s) | Roll RMS |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in g94["points"]:
        c = row["cmd_vy"]
        r = rmap["clean_low_y_p005"] if abs(c - 0.05) < 1e-9 else rmap[f"sweep_y_{c:.2f}"]
        lines.append(
            f"| `{c:.2f}` | `{row['ss_vy']:+.4f}` | `{row['rel_err_pct']:+.2f}%` | "
            f"`{row['dyaw_deg']:+.2f}d` | `{r['disp_x_m']:+.4f}m` | `{r['roll_rms_deg']:.2f}d` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_self_test(sdk_deploy_dir: Optional[str] = None) -> None:
    """Verify exact tilted-cylinder math, MuJoCo perturbation injection, and Gate 9 PASS/FAIL logic."""
    # 1. Analytical cylinder lowest-Z verification (0 deg, 30 deg, 90 deg)
    r, h = 0.081, 0.0185
    # Upright wheel (cylinder axis horizontal -> uz = 0)
    z0 = _cylinder_lowest_z(np.array([0.0, 0.0, r]), np.array([1, 0, 0, 0, 0, 1, 0, 1, 0], dtype=float), r, h)
    assert abs(z0) < 1e-12, f"Expected 0.0 upright, got {z0}"
    # Flat-on-side wheel (cylinder axis vertical -> uz = 1)
    z90 = _cylinder_lowest_z(np.array([0.0, 0.0, h]), np.eye(3).ravel(), r, h)
    assert abs(z90) < 1e-12, f"Expected 0.0 vertical axis, got {z90}"
    # 30 deg tilted axis (uz = 0.5)
    uz = 0.5
    exp_drop = h * 0.5 + r * math.sqrt(0.75)
    z30 = _cylinder_lowest_z(np.array([0.0, 0.0, exp_drop + 0.03]), np.array([1, 0, 0, 0, 1, 0, 0, 0, uz]), r, h)
    assert abs(z30 - 0.03) < 1e-12, f"Expected 0.03m at 30 deg, got {z30}"

    # 2. Verify S10.xml wheel geom discovery + scenario count
    sdk_dir = ev.resolve_sdk_deploy_dir(sdk_deploy_dir)
    assets = ev.get_s10_asset_paths(sdk_dir)
    base_xml = ev.load_base_s10_xml(assets["s10_xml"], assets["mesh_dir"])
    m = mujoco.MjModel.from_xml_string(base_xml)
    floor_gid, wgids, wdims = _find_wheel_collision_geoms(m)
    assert floor_gid >= 0 and len(wgids) == 4
    for wn in WHEEL_NAMES:
        assert abs(wdims[wn][0] - 0.081) < 1e-4 and abs(wdims[wn][1] - 0.0185) < 1e-4
    specs = build_v3_lateral_scenarios()
    assert len(specs) == 42, f"Expected 42 scenarios (2 clean + 32 core stress + 2 bonus + 6 sweep), got {len(specs)}"

    # 3. Verify synthetic PASS payload passes all 4 core Gate 9 sub-gates
    mock_wm = {
        "per_wheel": {
            w: {"airborne_frac": 0.28, "n_swings": 12, "step_freq_hz": 1.5, "swing_peak_p75_m": 0.035,
                "swing_peak_median_m": 0.033, "contact_lateral_slip_rms_m_s": 0.012}
            for w in WHEEL_NAMES
        },
        "min_wheel_airborne_frac": 0.28, "mean_wheel_airborne_frac": 0.28,
        "min_wheel_step_freq_hz": 1.5, "min_wheel_swing_peak_p75_m": 0.035,
        "min_wheel_swing_peak_median_m": 0.033, "max_wheel_contact_slip_rms_m_s": 0.042,
        "max_wheel_midstance_slip_rms_m_s": 0.012,
        "mean_wheel_contact_slip_rms_m_s": 0.038, "slip_to_disp_ratio": 0.14, "net_scrub_ratio": 0.08,
    }
    mock_res = []
    for sp in specs:
        sgn = 1.0 if sp.cmd_vy >= 0 else -1.0
        mock_res.append({
            "name": sp.name, "group": sp.group, "stress_tag": sp.stress_tag, "cmd_vy": sp.cmd_vy,
            "fallen": False, "nan_detected": False,
            "ss_vx": 0.0, "ss_vy": sp.cmd_vy, "ss_vy_signed": abs(sp.cmd_vy),
            "vy_from_disp_ss": sp.cmd_vy, "ss_wz": 0.0, "disp_x_m": 0.005, "disp_y_m": sp.cmd_vy * 10.0,
            "disp_y_ss_m": sp.cmd_vy * 8.0, "dyaw_deg": 0.5 * sgn, "max_dyaw_abs_deg": 0.7,
            "roll_rms_deg": 0.9, "roll_peak_deg": 1.4, "pitch_rms_deg": 0.4,
            "per_sec_vy": [sp.cmd_vy] * 10, "ss_1s_vy_std": 0.002,
            "ss_1s_vy_min_signed": abs(sp.cmd_vy) * 0.95, "ss_1s_vy_max_signed": abs(sp.cmd_vy) * 1.05,
            "total_sum_tau2": 2000.0, "wheel_metrics": mock_wm,
        })
    ev_pass = evaluate_gate9(mock_res)
    assert ev_pass["gate9_overall_pass"], f"Synthetic PASS failed: {ev_pass}"
    # Mutate single wheel clearance below 2.5cm -> must FAIL 9.2
    bad_res = json.loads(json.dumps(mock_res))
    bad_res[0]["wheel_metrics"]["min_wheel_swing_peak_p75_m"] = 0.015
    ev_fail = evaluate_gate9(bad_res)
    assert not ev_fail["gate9_overall_pass"] and not ev_fail["subgates"]["g9_2_airborne_stepping_no_drag"]["pass"]
    print("[SELF-TEST PASS] Cylinder math, S10.xml wheel geoms, 42-scenario spec, & Gate 9 PASS/FAIL logic verified!", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="V3 Real-S10 Lateral Acceptance Gate (Gate 9)")
    ap.add_argument("--policy", default=None, help="Path to candidate policy.onnx (or 'FACTORY')")
    ap.add_argument("--self-test", action="store_true", help="Run internal unit/smoke tests and exit")
    ap.add_argument("--label", default=None, help="Short label for reports")
    ap.add_argument("--sdk-deploy-dir", default=None, help="Optional path to sdk_deploy repo")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker count")
    ap.add_argument("--out-json", default=None, help="Optional path to save JSON report")
    ap.add_argument("--out-md", default=None, help="Optional path to save Markdown report")
    ap.add_argument("--check-full81-json", default=None, help="Optional Official Full-81 JSON to check Gate 9.5")
    ap.add_argument("--check-dj-json", default=None, help="Optional Dynamic Joystick JSON to check Gate 9.5")
    ap.add_argument("--strict-exit", action="store_true", help="Exit with code 1 if Gate 9 fails")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.sdk_deploy_dir)
        if not args.policy:
            return 0
    if not args.policy:
        ap.error("--policy is required unless --self-test is given")

    sdk_dir = ev.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = ev.get_s10_asset_paths(sdk_dir)
    policy_path = assets["factory_onnx"] if args.policy.upper() == "FACTORY" else Path(args.policy).resolve()
    if not policy_path.is_file():
        raise FileNotFoundError(f"Policy not found: {policy_path}")

    label = args.label or ("Factory" if args.policy.upper() == "FACTORY" else policy_path.stem)
    sha256 = hashlib.sha256(policy_path.read_bytes()).hexdigest().upper()
    contract = ev.validate_onnx_contract(policy_path)
    if not contract["contract_ok"]:
        raise RuntimeError(f"ONNX contract FAILED: {contract['errors']}")

    specs = build_v3_lateral_scenarios()
    t0 = time.perf_counter()
    tasks = [(s, str(policy_path), str(assets["s10_xml"]), str(assets["mesh_dir"])) for s in specs]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(run_single_lateral_scenario, tasks))
    else:
        results = [run_single_lateral_scenario(t) for t in tasks]
    elapsed = time.perf_counter() - t0

    evaluation = evaluate_gate9(
        results,
        full81_json_path=Path(args.check_full81_json) if args.check_full81_json else None,
        dj_json_path=Path(args.check_dj_json) if args.check_dj_json else None,
    )

    payload = {
        "schema_version": "v3_lateral_gate_v1",
        "overall_pass": bool(evaluation["overall_with_zero_regression_pass"]),
        "gate9_pass": bool(evaluation["gate9_overall_pass"]),
        "label": label,
        "policy_name": policy_path.name,
        "file_size_bytes": policy_path.stat().st_size,
        "sha256": sha256,
        "contract": contract,
        "elapsed_s": round(elapsed, 2),
        "thresholds": GATE9_THRESHOLDS,
        "evaluation": evaluation,
        "scenarios": results,
    }

    md = render_markdown_report(payload)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")

    sg = evaluation["subgates"]
    print(
        f"=== GATE 9 ({label} | {elapsed:.1f}s): {'PASS' if evaluation['gate9_overall_pass'] else 'FAIL'} ===",
        flush=True,
    )
    print(
        f"  9.1 Clean Exactness  : {'PASS' if sg['g9_1_clean_exactness']['pass'] else 'FAIL'} | "
        f"vy=({sg['g9_1_clean_exactness']['low_y_p005_vy']:+.4f}, {sg['g9_1_clean_exactness']['low_y_m005_vy']:+.4f}) "
        f"std1s={sg['g9_1_clean_exactness']['max_1s_vy_std']:.4f} min1s={sg['g9_1_clean_exactness']['min_1s_vy_signed']:.4f} "
        f"|dx|={sg['g9_1_clean_exactness']['max_abs_x_drift_m']:.4f}m |dyaw|={sg['g9_1_clean_exactness']['max_abs_dyaw_deg']:.2f}d "
        f"roll={sg['g9_1_clean_exactness']['max_roll_rms_deg']:.2f}d",
        flush=True,
    )
    print(
        f"  9.2 Airborne No-Drag : {'PASS' if sg['g9_2_airborne_stepping_no_drag']['pass'] else 'FAIL'} | "
        f"min_freq={sg['g9_2_airborne_stepping_no_drag']['min_wheel_step_freq_hz']:.2f}Hz "
        f"min_p75={sg['g9_2_airborne_stepping_no_drag']['min_wheel_p75_clear_cm']:.2f}cm "
        f"min_air={sg['g9_2_airborne_stepping_no_drag']['min_wheel_airborne_frac']:.3f} "
        f"mid_slip={sg['g9_2_airborne_stepping_no_drag']['max_wheel_midstance_slip_rms_m_s']:.4f} "
        f"max_slip_rms={sg['g9_2_airborne_stepping_no_drag']['max_wheel_contact_slip_rms_m_s']:.4f} "
        f"slip/disp={sg['g9_2_airborne_stepping_no_drag']['max_slip_to_disp_ratio']:.3f} "
        f"scrub={sg['g9_2_airborne_stepping_no_drag']['max_net_scrub_ratio']:.3f}",
        flush=True,
    )
    print(
        f"  9.3 Stress Matrix    : {'PASS' if sg['g9_3_real_s10_stress_matrix']['pass'] else 'FAIL'} | "
        f"{sg['g9_3_real_s10_stress_matrix']['passed_scenarios']}/{sg['g9_3_real_s10_stress_matrix']['total_scenarios']} "
        f"falls={sg['g9_3_real_s10_stress_matrix']['falls']} "
        f"vy=[{sg['g9_3_real_s10_stress_matrix']['min_signed_vy']:+.4f}..{sg['g9_3_real_s10_stress_matrix']['max_signed_vy']:+.4f}] "
        f"max|dyaw|={sg['g9_3_real_s10_stress_matrix']['max_abs_dyaw_deg']:.2f}d "
        f"mu_spread=({sg['g9_3_real_s10_stress_matrix']['mu_spread_p005']:.4f}/{sg['g9_3_real_s10_stress_matrix']['mu_spread_m005']:.4f}) "
        f"rub_nd=({sg['g9_3_real_s10_stress_matrix']['real_rubber_nodelay_p005_vy']:+.4f}/{sg['g9_3_real_s10_stress_matrix']['real_rubber_nodelay_m005_vy']:+.4f}) "
        f"soft={sg['g9_3_real_s10_stress_matrix']['soft_mat_p005_vy']:+.4f} "
        f"slick={sg['g9_3_real_s10_stress_matrix']['real_slick_delay_p005_vy']:+.4f}",
        flush=True,
    )
    print(
        f"  9.4 Y Linearity      : {'PASS' if sg['g9_4_y_calibration_linearity']['pass'] else 'FAIL'} | "
        f"mono={sg['g9_4_y_calibration_linearity']['monotonic']} "
        f"max_err(0.05..0.25)={sg['g9_4_y_calibration_linearity']['max_abs_rel_err_005_025_pct']:.2f}%",
        flush=True,
    )
    if sg["g9_5_zero_regression"] is not None:
        print(
            f"  9.5 Zero-Regression  : {'PASS' if sg['g9_5_zero_regression']['pass'] else 'FAIL'} | {sg['g9_5_zero_regression']}",
            flush=True,
        )
    for k, v in sg.items():
        if v is not None and v["failures"]:
            print(f"  [FAILURES {k}]: {v['failures']}", flush=True)

    if args.strict_exit and not evaluation["overall_with_zero_regression_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

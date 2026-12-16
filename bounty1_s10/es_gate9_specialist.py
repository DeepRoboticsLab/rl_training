#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""48-vCPU Direct Gate-9 Closed-Loop Evolution Strategies (ES) Specialist Polisher (#657).

Directly optimizes the exact 1000 Hz MuJoCo contact-patch mechanics & Real-S10 stress matrix
of `eval/verify_v3_lateral_gate.py` (Gate 9.1 / 9.2 / 9.3 / 9.4) using persistent pure-NumPy
MuJoCo workers (ZERO ONNX/ORT spawn overhead inside inner ES loops!) + Antithetic OpenAI-ES
with centered rank shaping, Adam momentum, adaptive sigma, and full-10s Gate-9 verification.

Supports:
  - `--sign pos`  (24 directional +Y scenarios + optional zero anchor)
  - `--sign neg`  (24 directional -Y scenarios + optional zero anchor)
  - `--sign both` (all 42 Gate-9 scenarios + optional zero anchor — for post-graft polish!)
  - `--layers fc3 | fc2_fc3 | full` (multi-scale layer-wise noise preserving limit-cycle stability)
  - `--eval-only` (verify bit-exact parity vs `eval/verify_v3_lateral_gate.py` on any ONNX)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_BOUNTY_DIR = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import mujoco_replay_polish as mrp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402

Weights = List[Tuple[np.ndarray, np.ndarray]]
WHEEL_NAMES = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")


@dataclass(frozen=True)
class Gate9Scenario:
    name: str
    group: str  # "clean" | "stress_core" | "stress_bonus" | "sweep" | "zero"
    cmd_vy: float
    duration_s: float = 10.0
    settle_s: float = 2.0
    ss_start_s: float = 2.0
    stress_tag: str = "clean"
    friction: Optional[float] = None
    torsional_fric: Optional[float] = None
    rolling_fric: Optional[float] = None
    condim: Optional[int] = None
    floor_solref: Optional[Tuple[float, float]] = None
    leg_stiction_nm: float = 0.0
    all_stiction_nm: float = 0.0
    action_delay_ms: float = 0.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    payload_kg: float = 0.0
    torque_scale: float = 1.0
    com_shift_x: float = 0.0
    com_shift_y: float = 0.0


def build_gate9_scenarios(
    sign: str = "pos",
    duration_s: float = 10.0,
    include_zero: bool = True,
    include_high_sweep: bool = True,
    include_g6_torque: bool = False,
    include_full_g6y: bool = False,
) -> List[Gate9Scenario]:
    """Build exact Gate 9 scenario list (bit-exact with eval/verify_v3_lateral_gate.py)."""
    specs: List[Gate9Scenario] = []
    signs: List[Tuple[str, float]] = []
    if sign in ("pos", "both"):
        signs.append(("p005", +0.05))
    if sign in ("neg", "both"):
        signs.append(("m005", -0.05))

    if include_zero:
        specs.append(Gate9Scenario(name="zero_anchor", group="zero", cmd_vy=0.0, duration_s=min(4.0, duration_s)))

    for stag, vy in signs:
        specs.append(Gate9Scenario(name=f"clean_low_y_{stag}", group="clean", cmd_vy=vy, duration_s=duration_s))

    core_perturbs: List[Tuple[str, Dict[str, Any]]] = [
        ("mu_0.4", {"friction": 0.4}),
        ("mu_0.8", {"friction": 0.8}),
        ("mu_1.4", {"friction": 1.4}),
        ("mu_1.8", {"friction": 1.8}),
        ("soft_mat_mu1.4", {"friction": 1.4, "floor_solref": (0.04, 0.85)}),
        ("leg_stiction_0.3Nm", {"leg_stiction_nm": 0.3}),
        ("leg_stiction_0.6Nm", {"leg_stiction_nm": 0.6}),
        ("leg_stiction_1.0Nm", {"leg_stiction_nm": 1.0}),
        ("delay_10ms", {"action_delay_ms": 10.0}),
        ("delay_20ms", {"action_delay_ms": 20.0}),
        ("kp_m15pct", {"kp_scale": 0.85}),
        ("payload_3kg", {"payload_kg": 3.0}),
        ("payload_5kg", {"payload_kg": 5.0}),
        (
            "real_rubber_nodelay",
            {
                "friction": 1.6, "torsional_fric": 0.06, "rolling_fric": 0.008,
                "condim": 6, "leg_stiction_nm": 0.6, "action_delay_ms": 0.0, "kp_scale": 0.90,
            },
        ),
        (
            "real_rubber_floor",
            {
                "friction": 1.6, "torsional_fric": 0.06, "rolling_fric": 0.008,
                "condim": 6, "leg_stiction_nm": 0.6, "action_delay_ms": 20.0, "kp_scale": 0.90,
            },
        ),
        (
            "real_slick_delay",
            {"friction": 0.5, "leg_stiction_nm": 0.3, "action_delay_ms": 20.0},
        ),
    ]
    for tag, kw in core_perturbs:
        for stag, vy in signs:
            specs.append(
                Gate9Scenario(
                    name=f"stress_{tag}_y_{stag}",
                    group="stress_core",
                    cmd_vy=vy,
                    duration_s=duration_s,
                    stress_tag=tag,
                    **kw,
                )
            )

    if include_full_g6y:
        # ALL 8 Full-81 Gate-6 Y scenarios not already in the 16 Gate-9.3 cells (exact 14/14 G6-Y coverage #743!)
        for stag, vy in signs:
            specs.append(Gate9Scenario(name=f"stress_torque_m15pct_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="torque_m15pct", torque_scale=0.85))
            specs.append(Gate9Scenario(name=f"stress_stiction_0.3Nm_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="stiction_0.3Nm", all_stiction_nm=0.30))
            specs.append(Gate9Scenario(name=f"stress_stiction_0.5Nm_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="stiction_0.5Nm", all_stiction_nm=0.50))
            specs.append(Gate9Scenario(name=f"stress_g6_harsh_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="g6_harsh", friction=0.8, all_stiction_nm=0.3, payload_kg=3.0, torque_scale=0.90, action_delay_ms=20.0))
            specs.append(Gate9Scenario(name=f"stress_com_xp2_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="com_xp2", com_shift_x=0.02))
            specs.append(Gate9Scenario(name=f"stress_com_xm2_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="com_xm2", com_shift_x=-0.02))
            specs.append(Gate9Scenario(name=f"stress_com_yp2_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="com_yp2", com_shift_y=0.02))
            specs.append(Gate9Scenario(name=f"stress_com_ym2_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="com_ym2", com_shift_y=-0.02))
    elif include_g6_torque:
        # Official Full-81 Gate 6 torque_m15pct_y & combined_harsh_y (closes 41/42 -> 42/42 Gate 6!)
        for stag, vy in signs:
            specs.append(Gate9Scenario(name=f"stress_torque_m15pct_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="torque_m15pct", torque_scale=0.85))
            specs.append(Gate9Scenario(name=f"stress_g6_harsh_y_{stag}", group="stress_core", cmd_vy=vy, duration_s=duration_s, stress_tag="g6_harsh", friction=0.8, all_stiction_nm=0.3, payload_kg=3.0, torque_scale=0.90, action_delay_ms=20.0))

    for stag, vy in signs:
        specs.append(
            Gate9Scenario(
                name=f"bonus_real_harsh_floor_y_{stag}",
                group="stress_bonus",
                cmd_vy=vy,
                duration_s=duration_s,
                stress_tag="real_harsh_floor",
                friction=1.8, torsional_fric=0.08, rolling_fric=0.010, condim=6,
                leg_stiction_nm=1.0, action_delay_ms=20.0, kp_scale=0.85, payload_kg=3.0,
            )
        )

    sweep_sign = -1.0 if sign == "neg" else +1.0
    sweep_mags = (0.03, 0.07, 0.10, 0.15, 0.25, 0.40) if include_high_sweep else (0.03, 0.07, 0.10, 0.15)
    for vy_mag in sweep_mags:
        specs.append(
            Gate9Scenario(
                name=f"sweep_y_{vy_mag:.2f}",
                group="sweep",
                cmd_vy=sweep_sign * vy_mag,
                duration_s=duration_s,
            )
        )
    return specs


# =============================================================================
# PERSISTENT MUJOCO WORKER (Bit-Exact Parity with verify_v3_lateral_gate.py!)
# =============================================================================

_ES_W: Dict[str, Any] = {}


def _init_es_worker(s10_xml_path: str, mesh_dir: str, settle_ws: Optional[Weights] = None) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import mujoco

    base_xml = mrp.load_base_s10_xml(Path(s10_xml_path), Path(mesh_dir))
    model = mujoco.MjModel.from_xml_string(base_xml)
    model.opt.timestep = mrp.DT
    data = mujoco.MjData(model)

    base_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"))
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    wheel_gids: List[int] = []
    wheel_dims: List[Tuple[float, float]] = []
    for wname in WHEEL_NAMES:
        bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wname))
        g_hit = next(
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == bid
            and (int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0)
        )
        wheel_gids.append(int(g_hit))
        wheel_dims.append((float(model.geom_size[g_hit, 0]), float(model.geom_size[g_hit, 1])))

    contact_geoms = np.array(
        [g for g in range(model.ngeom) if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0],
        dtype=np.int32,
    )
    wf_geoms = np.array([floor_gid] + wheel_gids, dtype=np.int32)
    leg_dofs = np.array([6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20], dtype=np.int32)

    _ES_W.clear()
    _ES_W.update({
        "model": model,
        "data": data,
        "base_id": base_id,
        "floor_gid": floor_gid,
        "wheel_gids": wheel_gids,
        "gid_to_widx": {g: i for i, g in enumerate(wheel_gids)},
        "wheel_dims": wheel_dims,
        "contact_geoms": contact_geoms,
        "wf_geoms": wf_geoms,
        "leg_dofs": leg_dofs,
        "orig_friction": model.geom_friction.copy(),
        "orig_condim": model.geom_condim.copy(),
        "orig_solref": model.geom_solref.copy(),
        "orig_frictionloss": model.dof_frictionloss.copy(),
        "orig_mass": float(model.body_mass[base_id]),
        "orig_inertia": model.body_inertia[base_id].copy(),
        "orig_ipos": model.body_ipos[base_id].copy(),
        "orig_ctrlrange": model.actuator_ctrlrange.copy(),
        "const_dirty": False,
        "settle_ws": settle_ws,
    })


def _cylinder_lowest_z(xpos: np.ndarray, xmat_flat: np.ndarray, rad: float, hlen: float) -> float:
    uz = abs(float(xmat_flat[8]))
    return float(xpos[2]) - (hlen * uz + rad * math.sqrt(max(0.0, 1.0 - uz * uz)))


def _run_es_scenario(args: Tuple[int, Gate9Scenario, Weights]) -> Tuple[int, Dict[str, Any]]:
    """Run one 1000 Hz Gate-9 scenario in pure NumPy (bit-exact with verify_v3_lateral_gate.py)."""
    import mujoco

    cand_id, spec, ws = args
    model = _ES_W["model"]
    data = _ES_W["data"]
    base_id = _ES_W["base_id"]
    floor_gid = _ES_W["floor_gid"]
    wheel_gids = _ES_W["wheel_gids"]
    gid_to_widx = _ES_W["gid_to_widx"]
    wheel_dims = _ES_W["wheel_dims"]

    # Restore exact pristine model parameters
    model.geom_friction[:] = _ES_W["orig_friction"]
    model.geom_condim[:] = _ES_W["orig_condim"]
    model.geom_solref[:] = _ES_W["orig_solref"]
    model.dof_frictionloss[:] = _ES_W["orig_frictionloss"]
    model.body_mass[base_id] = _ES_W["orig_mass"]
    model.body_inertia[base_id] = _ES_W["orig_inertia"]
    model.body_ipos[base_id] = _ES_W["orig_ipos"]
    model.actuator_ctrlrange[:] = _ES_W["orig_ctrlrange"]

    # Apply exact verify_v3_lateral_gate.py / eval_s10_mujoco.py perturbations
    if spec.friction is not None:
        model.geom_friction[_ES_W["contact_geoms"], 0] = float(spec.friction)
    if spec.torsional_fric is not None or spec.rolling_fric is not None or spec.condim is not None:
        wf = _ES_W["wf_geoms"]
        if spec.condim is not None:
            model.geom_condim[wf] = int(spec.condim)
        if spec.torsional_fric is not None:
            model.geom_friction[wf, 1] = float(spec.torsional_fric)
        if spec.rolling_fric is not None:
            model.geom_friction[wf, 2] = float(spec.rolling_fric)
    if spec.floor_solref is not None:
        model.geom_solref[floor_gid, 0] = float(spec.floor_solref[0])
        model.geom_solref[floor_gid, 1] = float(spec.floor_solref[1])
    if spec.leg_stiction_nm > 0.0:
        model.dof_frictionloss[_ES_W["leg_dofs"]] = float(spec.leg_stiction_nm)
    if spec.all_stiction_nm > 0.0:
        model.dof_frictionloss[6:22] = float(spec.all_stiction_nm)
    if spec.payload_kg != 0.0:
        new_m = _ES_W["orig_mass"] + float(spec.payload_kg)
        model.body_mass[base_id] = new_m
        model.body_inertia[base_id] = _ES_W["orig_inertia"] * (new_m / _ES_W["orig_mass"])
    if spec.torque_scale != 1.0:
        model.actuator_ctrlrange[:] = _ES_W["orig_ctrlrange"] * float(spec.torque_scale)
    if spec.com_shift_x != 0.0 or spec.com_shift_y != 0.0:
        model.body_ipos[base_id, 0] = _ES_W["orig_ipos"][0] + float(spec.com_shift_x)
        model.body_ipos[base_id, 1] = _ES_W["orig_ipos"][1] + float(spec.com_shift_y)
    # Note (#811): Do NOT call mj_setConst here! Official eval_s10_mujoco.py constructs MjData(model)
    # after mutating body_mass/body_ipos WITHOUT calling mj_setConst, keeping compiled invweight0 intact -> 0.00 deg exact parity!

    kp_eff = mrp.KP_ROBOT * float(spec.kp_scale)
    kd_eff = mrp.KD_ROBOT * float(spec.kd_scale)

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, mrp.SPAWN_BASE_Z]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    settle_steps = int(round(spec.settle_s / mrp.DT))
    eval_steps = int(round(spec.duration_s / mrp.DT))
    total_steps = settle_steps + eval_steps
    ss_start_step = settle_steps + int(round(spec.ss_start_s / mrp.DT))

    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)
    cur_goal_pos = mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    cur_goal_vel = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    delay_steps = int(round(spec.action_delay_ms))
    delay_buf: deque = deque((cur_goal_pos.copy(), cur_goal_vel.copy()) for _ in range(delay_steps))

    zero_cmd = np.zeros(3, dtype=np.float32)
    active_cmd = np.array([0.0, spec.cmd_vy, 0.0], dtype=np.float32)

    roll_sq_sum = 0.0
    yaw_samples: List[float] = []
    ss_vy_sum = 0.0
    ss_wz_sum = 0.0
    ss_samples = 0
    n_sec_bins = max(1, int(round(spec.duration_s)))
    sec_vy_sum = np.zeros(n_sec_bins, dtype=np.float64)
    sec_vy_cnt = np.zeros(n_sec_bins, dtype=np.int64)
    vy_first1500 = np.zeros(1500, dtype=np.float64) if spec.group == "clean" else None
    vy_first1500_n = 0

    need_wheel_detail = (spec.group == "clean")
    w_stance_steps = np.zeros(4, dtype=np.int64)
    w_stance_age = np.zeros(4, dtype=np.int64)
    w_mid_stance_steps = np.zeros(4, dtype=np.int64)
    w_air_steps = np.zeros(4, dtype=np.int64)
    w_slip_sq_sum = np.zeros(4, dtype=np.float64)
    w_mid_slip_sq_sum = np.zeros(4, dtype=np.float64)
    w_slip_abs_dist = np.zeros(4, dtype=np.float64)
    w_slip_signed_dist = np.zeros(4, dtype=np.float64)
    in_swing = [False, False, False, False]
    swing_len = [0, 0, 0, 0]
    swing_peak = [0.0, 0.0, 0.0, 0.0]
    swing_peaks: List[List[float]] = [[], [], [], []]
    MIN_SWING_STEPS = 40

    cf_buf = np.zeros(6, dtype=np.float64)
    vel6_buf = np.zeros(6, dtype=np.float64)
    fallen = False
    pos_start: Optional[np.ndarray] = None
    pos_ss_start: Optional[np.ndarray] = None
    R0_yaw: Optional[np.ndarray] = None
    cmd_sign = 1.0 if spec.cmd_vy >= 0.0 else -1.0

    for step in range(total_steps):
        if step % mrp.POLICY_DECIMATION == 0:
            c_vec = zero_cmd if step < settle_steps else active_cmd
            obs, _, _ = mrp._build_obs_57(mujoco, model, data, c_vec, last_action)
            settle_ws = _ES_W.get("settle_ws")
            pol_ws = settle_ws if (step < settle_steps and settle_ws is not None) else ws
            act = mrp.mlp_forward_np(obs, pol_ws)
            if not np.all(np.isfinite(act)):
                fallen = True
                break
            last_action = act.copy()
            tmp = act[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
            cur_goal_pos = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
            cur_goal_vel = np.where(mrp.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)

        if delay_steps > 0:
            delay_buf.append((cur_goal_pos.copy(), cur_goal_vel.copy()))
            ap, av = delay_buf.popleft()
        else:
            ap, av = cur_goal_pos, cur_goal_vel

        tau = kp_eff * (ap - data.qpos[7:23]) + kd_eff * (av - data.qvel[6:22])
        if spec.torque_scale != 1.0:
            tau = tau * float(spec.torque_scale)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            fallen = True
            break

        if step == settle_steps:
            pos_start = data.qpos[0:3].copy()
            R0 = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
            yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
            R0_yaw = np.array([[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]], dtype=np.float64)

        if step == ss_start_step:
            pos_ss_start = data.qpos[0:3].copy()

        if step >= settle_steps:
            R_cur = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
            roll = math.atan2(float(R_cur[2, 1]), float(R_cur[2, 2]))
            yaw = math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0]))
            roll_sq_sum += roll * roll
            yaw_samples.append(yaw)

            if float(R_cur[2, 2]) < 0.42 or float(data.qpos[2]) < 0.16:
                fallen = True
                break

            v_b = R_cur.T @ data.qvel[0:3]
            step_rel = step - settle_steps
            if vy_first1500 is not None and step_rel < 1500:
                vy_first1500[step_rel] = float(v_b[1])
                vy_first1500_n = step_rel + 1
            sb = min(n_sec_bins - 1, step_rel // 1000)
            sec_vy_sum[sb] += float(v_b[1])
            sec_vy_cnt[sb] += 1

            if step >= ss_start_step:
                ss_vy_sum += float(v_b[1])
                ss_wz_sum += float(data.qvel[5])
                ss_samples += 1

                if need_wheel_detail:
                    w_fn = [0.0, 0.0, 0.0, 0.0]
                    w_cpos_sum = [np.zeros(3, dtype=np.float64) for _ in range(4)]
                    for ci in range(int(data.ncon)):
                        con = data.contact[ci]
                        g1, g2 = int(con.geom1), int(con.geom2)
                        wi = gid_to_widx.get(g2, -1) if g1 == floor_gid else (gid_to_widx.get(g1, -1) if g2 == floor_gid else -1)
                        if wi >= 0:
                            mujoco.mj_contactForce(model, data, ci, cf_buf)
                            fn = max(0.0, float(cf_buf[0]))
                            if fn > 0.0:
                                w_fn[wi] += fn
                                w_cpos_sum[wi] += fn * con.pos

                    y_hat = R_cur[:, 1]
                    for wi in range(4):
                        gid = wheel_gids[wi]
                        rad, hlen = wheel_dims[wi]
                        z_low = _cylinder_lowest_z(data.geom_xpos[gid], data.geom_xmat[gid], rad, hlen)
                        if w_fn[wi] > 1.0:
                            w_stance_steps[wi] += 1
                            w_stance_age[wi] += 1
                            if in_swing[wi]:
                                if swing_len[wi] >= MIN_SWING_STEPS:
                                    swing_peaks[wi].append(swing_peak[wi])
                                in_swing[wi] = False
                                swing_len[wi] = 0
                                swing_peak[wi] = 0.0
                            cpos = w_cpos_sum[wi] / w_fn[wi]
                            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, gid, vel6_buf, 0)
                            v_patch = vel6_buf[3:6] + np.cross(vel6_buf[0:3], cpos - data.geom_xpos[gid])
                            v_lat = float(np.dot(v_patch, y_hat))
                            w_slip_sq_sum[wi] += v_lat * v_lat
                            if w_stance_age[wi] > 20:
                                w_mid_slip_sq_sum[wi] += v_lat * v_lat
                                w_mid_stance_steps[wi] += 1
                            w_slip_abs_dist[wi] += abs(v_lat) * mrp.DT
                            w_slip_signed_dist[wi] += v_lat * mrp.DT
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

    if need_wheel_detail:
        for wi in range(4):
            if in_swing[wi] and swing_len[wi] >= MIN_SWING_STEPS:
                swing_peaks[wi].append(swing_peak[wi])

    ss_vy = ss_vy_sum / max(ss_samples, 1)
    ss_wz = ss_wz_sum / max(ss_samples, 1)
    yaw_arr = np.unwrap(np.array(yaw_samples, dtype=np.float64)) if yaw_samples else np.zeros(1)
    dyaw_deg = math.degrees(float(yaw_arr[-1] - yaw_arr[0]))
    dyaw_2s_deg = math.degrees(float(yaw_arr[min(2000, len(yaw_arr) - 1)] - yaw_arr[0]))
    roll_rms_deg = math.degrees(math.sqrt(roll_sq_sum / max(len(yaw_samples), 1)))
    if pos_start is not None and R0_yaw is not None:
        dxy = R0_yaw.T @ (data.qpos[0:2] - pos_start[0:2])
        dx_m, dy_m = float(dxy[0]), float(dxy[1])
        disp_xy_m = float(np.linalg.norm(dxy))
    else:
        dx_m, dy_m, disp_xy_m = 0.0, 0.0, 0.0

    # 1s steady-state bins [2..duration_s)
    ss_bins = [float(sec_vy_sum[b] / sec_vy_cnt[b]) for b in range(2, n_sec_bins) if sec_vy_cnt[b] > 0]
    std1s = float(np.std(ss_bins)) if len(ss_bins) >= 2 else 0.0
    min1s = float(min(cmd_sign * v for v in ss_bins)) if ss_bins else 0.0

    pk250 = 0.0
    if vy_first1500 is not None and vy_first1500_n > 0:
        arr_w = vy_first1500[:vy_first1500_n]
        if vy_first1500_n >= 250:
            cs = np.cumsum(np.insert(arr_w, 0, 0.0))
            ma250 = (cs[250:] - cs[:-250]) / 250.0
            pk250 = float(np.max(np.abs(ma250)))
        else:
            pk250 = float(np.max(np.abs(arr_w)))

    out: Dict[str, Any] = {
        "name": spec.name,
        "group": spec.group,
        "cmd_vy": spec.cmd_vy,
        "stress_tag": spec.stress_tag,
        "fallen": fallen,
        "ss_vy": ss_vy,
        "ss_wz": ss_wz,
        "dyaw_deg": dyaw_deg,
        "dyaw_2s_deg": dyaw_2s_deg,
        "dx_m": dx_m,
        "dy_m": dy_m,
        "disp_xy_m": disp_xy_m,
        "roll_rms_deg": roll_rms_deg,
        "std1s": std1s,
        "min1s": min1s,
        "pk250": pk250,
    }

    if need_wheel_detail:
        ss_dur = max(1e-6, float(ss_samples) * mrp.DT)
        ss_disp_y = abs(float((R0_yaw.T @ (data.qpos[0:2] - pos_ss_start[0:2]))[1])) if (pos_ss_start is not None and R0_yaw is not None) else 1e-6
        p75_4: List[float] = []
        freq_4: List[float] = []
        air_4: List[float] = []
        slip_4: List[float] = []
        mid_slip_4: List[float] = []
        for wi in range(4):
            tot_w = max(1, int(w_stance_steps[wi] + w_air_steps[wi]))
            air_4.append(float(w_air_steps[wi]) / tot_w)
            freq_4.append(float(len(swing_peaks[wi])) / ss_dur)
            p75_4.append(float(np.percentile(swing_peaks[wi], 75)) if swing_peaks[wi] else 0.0)
            slip_4.append(math.sqrt(float(w_slip_sq_sum[wi]) / max(1, int(w_stance_steps[wi]))))
            mid_slip_4.append(math.sqrt(float(w_mid_slip_sq_sum[wi]) / max(1, int(w_mid_stance_steps[wi]))))
        mean_abs_slip_dist = float(np.mean(w_slip_abs_dist))
        mean_signed_slip = float(np.mean(w_slip_signed_dist)) * cmd_sign
        out.update({
            "p75_4": p75_4,
            "min_p75_m": min(p75_4),
            "freq_4": freq_4,
            "min_freq_hz": min(freq_4),
            "air_4": air_4,
            "min_air": min(air_4),
            "slip_4": slip_4,
            "max_slip_rms": max(slip_4),
            "mid_slip_4": mid_slip_4,
            "max_mid_slip_rms": max(mid_slip_4),
            "slip_to_disp": mean_abs_slip_dist / max(ss_disp_y, 1e-4),
            "net_scrub": mean_signed_slip / max(ss_disp_y, 1e-4),
        })

    return cand_id, out


# =============================================================================
# SMOOTH CONTINUOUS GATE-9 FITNESS FUNCTION (Zero Plateaus, Margin-Buffered!)
# =============================================================================

def score_gate9_results(results: List[Dict[str, Any]], sign: str, stress_focus: bool = False) -> Dict[str, Any]:
    """Compute smooth ES objective + exact Gate 9.1/9.2/9.3/9.4 pass breakdown."""
    rmap = {r["name"]: r for r in results}
    score = 0.0
    falls = sum(1 for r in results if r["fallen"])
    if falls > 0:
        score -= 10000.0 * falls

    # Zero anchor (if included)
    if "zero_anchor" in rmap:
        rz = rmap["zero_anchor"]
        if not rz["fallen"]:
            score -= 600.0 * max(rz["disp_xy_m"] - 0.005, 0.0)
            score -= 18.0 * max(abs(rz["dyaw_deg"]) - 0.8, 0.0)

    clean_rows = [r for r in results if r["group"] == "clean"]
    g91_ok = True
    g92_ok = True
    clean_diag: Dict[str, Any] = {}

    for rc in clean_rows:
        sgn = 1.0 if rc["cmd_vy"] >= 0.0 else -1.0
        svy = sgn * rc["ss_vy"]
        adx = abs(rc["dx_m"])
        ady = abs(rc["dyaw_deg"])
        rr = rc["roll_rms_deg"]
        std1s = rc["std1s"]
        min1s = rc["min1s"]

        # 9.1 Clean exactness (razor-tight margin-buffered around +-0.0500 so Graft #8 lands inside [0.047,0.053]!)
        score -= (4000.0 if stress_focus else 1800.0) * abs(svy - 0.0500) + (70000.0 if stress_focus else 9000.0) * max(abs(svy - 0.0500) - 0.0015, 0.0)
        score -= 350.0 * std1s + 3000.0 * max(std1s - 0.009, 0.0)
        score -= 4000.0 * max(0.036 - min1s, 0.0)
        score -= 600.0 * adx + (18000.0 if stress_focus else 4500.0) * max(adx - 0.014, 0.0)
        score -= 28.0 * ady + 260.0 * max(ady - 1.1, 0.0)
        # Lock BOTH t=0..2s V2-settle startup yaw kick (<1.5d) AND 2..10s steady-state ss_wz (<0.004 ideal, <0.009 Full-81 hard!)
        awz_c = abs(float(rc.get("ss_wz", 0.0)))
        ady2_c = abs(float(rc.get("dyaw_2s_deg", 0.0)))
        if stress_focus:
            score -= 18000.0 * awz_c + 220000.0 * max(awz_c - 0.0038, 0.0)
            score -= 260.0 * max(ady2_c - 1.2, 0.0)
        else:
            score -= 6000.0 * awz_c + 60000.0 * max(awz_c - 0.0040, 0.0)
            score -= 35.0 * max(ady2_c - 1.0, 0.0)
        score -= 45.0 * max(rr - 1.0, 0.0) + 420.0 * max(rr - 1.55, 0.0)

        c91 = (
            (not rc["fallen"])
            and (0.047 <= svy <= 0.053)
            and (std1s <= 0.012)
            and (min1s >= 0.030)
            and (adx < 0.025)
            and (ady < 2.0)
            and (rr < 1.8)
        )
        g91_ok = g91_ok and c91

        # 9.2 Zero-drag airborne stepping (calibrated Gate 9.2 #658 + 10x p75/slip anti-relapse barrier #666!)
        p75_4 = rc["p75_4"]
        min_p75 = rc["min_p75_m"]
        min_freq = rc["min_freq_hz"]
        min_air = rc["min_air"]
        slip_4 = rc["slip_4"]
        max_slip = rc["max_slip_rms"]
        mid_slip_4 = rc["mid_slip_4"]
        max_mid_slip = rc["max_mid_slip_rms"]
        sd = rc["slip_to_disp"]
        scrub = rc["net_scrub"]

        score -= 350.0 * max(1.10 - min_freq, 0.0)
        score -= 1200.0 * max(0.15 - min_air, 0.0)
        # Hard anti-collapse p75 barrier: dropping any wheel 2cm costs -1,900 pts -> ES NEVER trades lift for yaw!
        score -= sum(38000.0 * max(0.0275 - p, 0.0) for p in p75_4)
        score -= 58000.0 * max(0.0265 - min_p75, 0.0)
        # Dual slip penalty: crushes hl double-bounce (all<=0.060, margin 0.052) AND midstance (>20ms <=0.020, margin 0.016)
        slip_buf = 0.052 if stress_focus else 0.054
        score -= 3400.0 * max_slip + 34000.0 * max(max_slip - slip_buf, 0.0)
        score -= 3000.0 * sum(max(ws - 0.049, 0.0) for ws in slip_4)
        score -= 4200.0 * max_mid_slip + 28000.0 * max(max_mid_slip - 0.0165, 0.0)
        score -= 1200.0 * max(sd - 0.21, 0.0)
        score -= 1200.0 * max(abs(scrub) - 0.16, 0.0)

        c92 = (
            (not rc["fallen"])
            and (min_freq >= 0.8)
            and (min_p75 >= 0.025)
            and (min_air >= 0.08)
            and (max_slip <= 0.060)
            and (max_mid_slip <= 0.020)
            and (sd <= 0.25)
            and (abs(scrub) <= 0.20)
        )
        g92_ok = g92_ok and c92
        clean_diag = {
            "vy": round(rc["ss_vy"], 4),
            "wz": round(float(rc.get("ss_wz", 0.0)), 4),
            "dx": round(rc["dx_m"], 3),
            "dy": round(rc["dyaw_deg"], 2),
            "dy2s": round(float(rc.get("dyaw_2s_deg", 0.0)), 2),
            "roll": round(rr, 2),
            "p75_cm": round(min_p75 * 100.0, 2),
            "p75_4": [round(x * 100.0, 2) for x in p75_4],
            "slip": round(max_slip, 4),
            "mid_slip": round(max_mid_slip, 4),
            "slip_4": [round(x, 4) for x in slip_4],
            "sd": round(sd, 3),
            "scrub": round(scrub, 3),
            "freq": round(min_freq, 2),
        }

    # 9.3 Real-S10 Stress Matrix (normalized mean + L-inf barrier so all 4 sub-gates stay harmoniously balanced!)
    stress_core = [r for r in results if r["group"] == "stress_core"]
    stress_bonus = [r for r in results if r["group"] == "stress_bonus"]
    str_pass = 0
    worst_min_vy = 1e9
    worst_max_vy = -1e9
    worst_dyaw = 0.0
    n_sc = max(1, len(stress_core))
    str_pen_sum = 0.0
    per_cell_pens: List[float] = []
    for rs in stress_core:
        sgn = 1.0 if rs["cmd_vy"] >= 0.0 else -1.0
        svy = sgn * rs["ss_vy"]
        ady = abs(rs["dyaw_deg"])
        worst_min_vy = min(worst_min_vy, svy)
        worst_max_vy = max(worst_max_vy, svy)
        worst_dyaw = max(worst_dyaw, ady)
        ok_s = (not rs["fallen"]) and (0.041 <= svy <= 0.059) and (ady < 4.0)
        if ok_s:
            str_pass += 1
            score += 65.0 if stress_focus else 18.0
        if stress_focus:
            v_lo_exc = max(0.0420 - svy, 0.0)
            v_hi_exc = max(svy - 0.0580, 0.0)
            dy_exc = max(ady - 2.8, 0.0)
            awz_s = abs(float(rs.get("ss_wz", 0.0)))
            ady2_s = abs(float(rs.get("dyaw_2s_deg", 0.0)))
            # Extra Full-81 Gate-6 Y hard <7.0d yaw wall (crushes stiction_0.3/0.5Nm & com_y_m2 straight < 6.0d!)
            is_g6_extra = rs.get("stress_tag") in ("stiction_0.3Nm", "stiction_0.5Nm", "com_ym2", "com_yp2", "com_xp2", "com_xm2", "torque_m15pct", "g6_harsh")
            g6_yaw_extra = 420.0 * max(ady - 5.5, 0.0) if is_g6_extra else 0.0
            cp = (
                1500.0 * abs(svy - 0.0500)
                + 15000.0 * (v_lo_exc + v_hi_exc)
                + 280000.0 * (v_lo_exc * v_lo_exc + v_hi_exc * v_hi_exc)
                + 24.0 * ady
                + 195.0 * dy_exc
                + 12.0 * (dy_exc * dy_exc)
                + g6_yaw_extra
                + 28.0 * max(ady2_s - 2.5, 0.0)
                + 18000.0 * max(awz_s - 0.006, 0.0)
                + 24.0 * max(rs["roll_rms_deg"] - 2.2, 0.0)
            )
            str_pen_sum += cp
            per_cell_pens.append(cp)
        else:
            cp = (
                1200.0 * abs(svy - 0.0500)
                + 11000.0 * max(0.043 - svy, 0.0) + 11000.0 * max(svy - 0.057, 0.0)
                + 14.0 * ady + 95.0 * max(ady - 2.8, 0.0)
                + 22.0 * max(rs["roll_rms_deg"] - 2.2, 0.0)
            )
            str_pen_sum += cp
            per_cell_pens.append(cp)

    if stress_core:
        if stress_focus:
            score -= 5.2 * (str_pen_sum / float(n_sc))
            # Top-3 CVaR worst-cell laser focus (crushes remaining stubborn cells once easy mu cells pass!)
            top3 = sorted(per_cell_pens, reverse=True)[: min(3, len(per_cell_pens))]
            score -= 1.35 * (sum(top3) / float(len(top3)))
            # L-infinity worst-cell barrier + EXPLICIT SPREAD KILLER (zero reward for global gain shift!)
            score -= 6500.0 * max(0.0425 - worst_min_vy, 0.0)
            score -= 6500.0 * max(worst_max_vy - 0.0575, 0.0)
            score -= 5200.0 * max((worst_max_vy - worst_min_vy) - 0.012, 0.0)
            score -= 65.0 * max(worst_dyaw - 3.2, 0.0)
        else:
            score -= 2.5 * (str_pen_sum / float(n_sc))
            # L-infinity worst-cell barrier prevents ES from leaving 1 stubborn outlier behind!
            score -= 2200.0 * max(0.042 - worst_min_vy, 0.0)
            score -= 2200.0 * max(worst_max_vy - 0.058, 0.0)
            score -= 18.0 * max(worst_dyaw - 3.5, 0.0)
    for rb in stress_bonus:
        sgn = 1.0 if rb["cmd_vy"] >= 0.0 else -1.0
        svy = sgn * rb["ss_vy"]
        ady = abs(rb["dyaw_deg"])
        score -= 0.35 * (200.0 * abs(svy - 0.0500) + 1200.0 * max(0.041 - svy, 0.0) + 1200.0 * max(svy - 0.059, 0.0) + 2.5 * ady)
    g93_ok = (falls == 0) and (str_pass == len(stress_core)) and (len(stress_core) > 0)

    # 9.4 Linearity Sweep
    sweep_rows = [r for r in results if r["group"] == "sweep"]
    g94_ok = True
    max_rel_pct = 0.0
    if sweep_rows:
        # Combine clean 0.05 of the sweep's sign + 6 sweep rows sorted by |cmd_vy|
        sw_sign = -1.0 if sign == "neg" else +1.0
        c05_name = "clean_low_y_m005" if sign == "neg" else "clean_low_y_p005"
        pts = sorted([rmap[c05_name]] + sweep_rows, key=lambda r: abs(r["cmd_vy"]))
        svys = [sw_sign * r["ss_vy"] for r in pts]
        mono = all(svys[i + 1] > svys[i] for i in range(len(svys) - 1))
        for i in range(len(svys) - 1):
            score -= 1200.0 * max(0.004 - (svys[i + 1] - svys[i]), 0.0)
        if not mono:
            g94_ok = False
        for r in pts:
            mag = abs(r["cmd_vy"])
            svy = sw_sign * r["ss_vy"]
            rel = (svy - mag) / mag
            ady = abs(r["dyaw_deg"])
            if r["fallen"]:
                g94_ok = False
            if abs(mag - 0.03) < 1e-6:
                if stress_focus:
                    score -= 6000.0 * max(0.024 - svy, 0.0) + 6000.0 * max(svy - 0.036, 0.0)
                else:
                    score -= 1200.0 * max(0.023 - svy, 0.0)
                if svy < 0.018:
                    g94_ok = False
            elif 0.05 <= mag <= 0.25:
                max_rel_pct = max(max_rel_pct, abs(rel) * 100.0)
                if stress_focus:
                    # Sharp 9.4 linearity lock (#743/#747: pulls 0.15 -18.5% -> <+-6% while holding 0.07/0.10!)
                    w_sw = 20000.0 if abs(mag - 0.15) < 1e-6 else 12000.0
                    score -= 1400.0 * abs(rel) + w_sw * max(abs(rel) - 0.060, 0.0)
                else:
                    score -= 180.0 * abs(rel) + 950.0 * max(abs(rel) - 0.075, 0.0)
                if abs(rel) > 0.10:
                    g94_ok = False
            elif abs(mag - 0.40) < 1e-6:
                score -= 130.0 * abs(rel) + 750.0 * max(-0.09 - rel, 0.0) + 750.0 * max(rel - 0.07, 0.0)
                if not (-0.12 <= rel <= 0.10):
                    g94_ok = False
            if mag <= 0.25:
                if stress_focus:
                    score -= 18.0 * ady + 260.0 * max(ady - 3.0, 0.0)
                else:
                    score -= 3.2 * ady + 28.0 * max(ady - 3.5, 0.0)
                if ady >= 5.0:
                    g94_ok = False

    if g91_ok:
        score += 80.0
    if g92_ok:
        score += 80.0
    if g93_ok:
        score += 120.0
    if g94_ok:
        score += 60.0

    return {
        "score": round(score, 2),
        "all_pass": bool(g91_ok and g92_ok and g93_ok and g94_ok and falls == 0),
        "g91": g91_ok,
        "g92": g92_ok,
        "g93": g93_ok,
        "g94": g94_ok,
        "falls": falls,
        "str_pass": str_pass,
        "str_total": len(stress_core),
        "str_min": round(worst_min_vy, 4) if stress_core else 0.0,
        "str_max": round(worst_max_vy, 4) if stress_core else 0.0,
        "str_maxdy": round(worst_dyaw, 1),
        "max_rel_pct": round(max_rel_pct, 1),
        "clean": clean_diag,
    }


# =============================================================================
# LAYER-SELECTIVE WEIGHT FLATTENING & ANTITHETIC OPENAI-ES + ADAM
# =============================================================================

def _active_layer_spec(layers_mode: str) -> List[Tuple[int, float, Optional[np.ndarray]]]:
    """Return list of (layer_idx, scale, optional_col_indices_for_W).

    - fc3:      output head only (2,064 params) — ultra-high SNR bias/gain/bounce trim
    - io_head:  fc0[:, 0:9] (omega, proj_g, cmd) + fc3 (6,672 params) — direct closed-loop wz yaw damping,
                roll/payload compensation, & 0.03..0.40 cmd_vy linearity WITHOUT disturbing 512->256->128 oscillator!
    - io_delay: fc0[:, 0:9] + fc0[:, 41:57] (last_act delay phase!) + fc3 (14,864 params) — kills 10/20ms delay DR!
    - io_all:   ALL 57 cols of fc0 (omega+proj_g+cmd+q_j sag+dq_j stiction+last_act delay!) + fc3 (31,248 params) —
                full observability of all 16 Gate-9.3 stress cells while keeping fc1->fc2 hidden trunk 100% shared!
    - fc2_fc3:  last two layers (34,960 params)
    - full:     all 4 layers with decaying relative noise scales
    """
    if layers_mode == "fc3":
        return [(3, 1.0, None)]
    if layers_mode == "io_head":
        return [(0, 0.38, np.arange(0, 9, dtype=np.int32)), (3, 1.0, None)]
    if layers_mode == "io_delay":
        cols = np.concatenate([np.arange(0, 9, dtype=np.int32), np.arange(41, 57, dtype=np.int32)])
        return [(0, 0.35, cols), (3, 1.0, None)]
    if layers_mode == "io_all":
        return [(0, 0.28, np.arange(0, 57, dtype=np.int32)), (3, 1.0, None)]
    if layers_mode == "fc2_fc3":
        return [(2, 0.65, None), (3, 1.0, None)]
    if layers_mode == "full":
        return [(0, 0.42, None), (1, 0.50, None), (2, 0.72, None), (3, 1.0, None)]
    raise ValueError(f"Unknown --layers mode: {layers_mode}")


def _pack_theta(
    ws: Weights,
    layer_spec: List[Tuple[int, float, Optional[np.ndarray]]],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, str, Tuple[int, ...], int, Optional[np.ndarray]]]]:
    parts: List[np.ndarray] = []
    scale_parts: List[np.ndarray] = []
    meta: List[Tuple[int, str, Tuple[int, ...], int, Optional[np.ndarray]]] = []
    for li, sc, cols in layer_spec:
        W, b = ws[li]
        w_rms = max(0.03, float(np.sqrt(np.mean(W * W))))
        b_rms = max(0.03, float(np.sqrt(np.mean(b * b))))
        if cols is not None:
            # Column-slice of W only (e.g., fc0[:, 0:9] for omega/proj_g/cmd_vy — zero disruption to jpos/jvel oscillator!)
            sub = np.ascontiguousarray(W[:, cols], dtype=np.float32)
            wf = sub.reshape(-1)
            # Slightly boost cmd_vy (col 7) & wz (col 2) sensitivity!
            col_m = np.ones(len(cols), dtype=np.float32)
            for ci_pos, orig_c in enumerate(cols):
                if int(orig_c) == 2:
                    col_m[ci_pos] = 1.55  # wz direct closed-loop yaw damping
                elif int(orig_c) == 7:
                    col_m[ci_pos] = 1.35  # cmd_vy linearity
                elif int(orig_c) in (0, 3, 4, 5):
                    col_m[ci_pos] = 1.20  # roll/pitch/gravity sag
                elif 9 <= int(orig_c) < 21 or 41 <= int(orig_c) < 57:
                    col_m[ci_pos] = 1.15  # q_j sag (kp/payload) & last_act (delay phase)
            w_sc = (np.broadcast_to(col_m[None, :], sub.shape).reshape(-1) * (sc * w_rms)).astype(np.float32)
            parts.append(wf)
            scale_parts.append(w_sc)
            meta.append((li, "W_cols", sub.shape, wf.size, cols))
            continue

        wf = W.reshape(-1).astype(np.float32)
        bf = b.reshape(-1).astype(np.float32)
        if li == 3 and W.shape[0] == 16:
            row_m = np.array([1.10, 0.85, 0.85, 1.10, 0.85, 0.85, 1.10, 0.85, 0.85, 1.10, 0.85, 0.85, 1.25, 1.25, 1.25, 1.25], dtype=np.float32)
            w_sc = (np.broadcast_to(row_m[:, None], W.shape).reshape(-1) * (sc * w_rms)).astype(np.float32)
            b_sc = (row_m * (sc * b_rms)).astype(np.float32)
        else:
            w_sc = np.full(wf.shape, sc * w_rms, dtype=np.float32)
            b_sc = np.full(bf.shape, sc * b_rms, dtype=np.float32)
        parts.append(wf)
        scale_parts.append(w_sc)
        meta.append((li, "W", W.shape, wf.size, None))
        parts.append(bf)
        scale_parts.append(b_sc)
        meta.append((li, "b", b.shape, bf.size, None))
    return np.concatenate(parts), np.concatenate(scale_parts), meta


def _unpack_theta(
    base_ws: Weights,
    theta: np.ndarray,
    meta: List[Tuple[int, str, Tuple[int, ...], int, Optional[np.ndarray]]],
) -> Weights:
    out: List[List[np.ndarray]] = [[W.copy(), b.copy()] for W, b in base_ws]
    off = 0
    for li, kind, shape, sz, cols in meta:
        arr = np.ascontiguousarray(theta[off : off + sz].reshape(shape), dtype=np.float32)
        off += sz
        if kind == "W_cols" and cols is not None:
            out[li][0][:, cols] = arr
        elif kind == "W":
            out[li][0] = arr
        else:
            out[li][1] = arr
    return [(pair[0], pair[1]) for pair in out]


def _centered_ranks(scores: np.ndarray) -> np.ndarray:
    n = scores.size
    order = np.argsort(scores)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (ranks / max(1, n - 1)) - 0.5


def _export_weights_to_onnx(ws: Weights, out_onnx: Path, gen: int, meta_info: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from warmstart_utils import build_elu_mlp_from_weights

    actor = build_elu_mlp_from_weights(ws).cpu()
    log_std = nn.Parameter(torch.full((mrp.ACTION_DIM,), math.log(0.02)))
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    ckpt_pt = out_onnx.with_suffix(".pt")
    return mrp._export_and_verify(actor, log_std, ckpt_pt, out_onnx, gen, meta_info)


def _eval_batch(
    pool: Any,
    cand_weights: List[Weights],
    specs: List[Gate9Scenario],
    sign: str,
    stress_focus: bool = False,
) -> List[Dict[str, Any]]:
    jobs: List[Tuple[int, Gate9Scenario, Weights]] = []
    for cid, ws in enumerate(cand_weights):
        for sp in specs:
            jobs.append((cid, sp, ws))
    raw = pool.map(_run_es_scenario, jobs)
    grouped: List[List[Dict[str, Any]]] = [[] for _ in range(len(cand_weights))]
    for cid, res in raw:
        grouped[cid].append(res)
    return [score_gate9_results(g, sign, stress_focus=stress_focus) for g in grouped]


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="48-vCPU Direct Gate-9 Closed-Loop ES Specialist Polisher.")
    p.add_argument("--init-onnx", type=str, required=True)
    p.add_argument("--settle-onnx", type=str, default=None, help="Optional frozen V2 policy ONNX used ONLY during 0..2s settle so specialist learns exact 0-shock V2_stand -> V3_trot launch (#727)!")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sdk-deploy-dir", type=str, default=None)
    p.add_argument("--sign", choices=["pos", "neg", "both"], default="pos")
    p.add_argument("--layers", choices=["fc3", "io_head", "io_delay", "io_all", "fc2_fc3", "full"], default="fc3")
    p.add_argument("--gens", type=int, default=60)
    p.add_argument("--pairs", type=int, default=12, help="Antithetic pairs per gen (2*pairs perturbed candidates).")
    p.add_argument("--sigma", type=float, default=0.040, help="Relative noise std (scaled by per-layer RMS).")
    p.add_argument("--sigma-min", type=float, default=0.012)
    p.add_argument("--sigma-decay", type=float, default=0.988)
    p.add_argument("--lr", type=float, default=0.015, help="Relative Adam step size (scaled by per-layer RMS).")
    p.add_argument("--fast-dur", type=float, default=6.0, help="Eval duration (s) inside ES generations (settle=2s + fast-dur).")
    p.add_argument("--full-eval-interval", type=int, default=5, help="Run full 10.0s official Gate-9 verification every N gens.")
    p.add_argument("--include-zero", action="store_true", default=True)
    p.add_argument("--no-zero", dest="include_zero", action="store_false")
    p.add_argument("--no-high-sweep", action="store_true", default=False, help="Skip sweep_y 0.25/0.40 (handed to V2 in Stage-3 Graft!).")
    p.add_argument("--include-g6-torque", action="store_true", default=False, help="Include Full-81 Gate 6 torque_m15pct_y & combined_harsh_y in stress matrix.")
    p.add_argument("--include-full-g6y", action="store_true", default=False, help="Include ALL 8 extra Full-81 Gate-6 Y cells (torque_m15, all_stiction 0.3/0.5, com_x/y +-2cm, g6_harsh) for 14/14 G6-Y parity (#743).")
    p.add_argument("--stress-focus", action="store_true", default=False, help="Enable 5.2x Gate-9.3 stress + Top-3 CVaR + explicit spread killer objective.")
    p.add_argument("--adaptive-sigma", action="store_true", default=False, help="1/5th-rule adaptive sigma with automatic reheat on 5-gen stall (prevents premature freeze!).")
    p.add_argument("--workers", type=int, default=44)
    p.add_argument("--seed", type=int, default=3200)
    p.add_argument("--eval-only", action="store_true", help="Evaluate --init-onnx at full 10.0s Gate-9 and exit.")
    args = p.parse_args(argv)

    init_onnx = Path(args.init_onnx).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk_dir = mrp.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = mrp.get_s10_asset_paths(sdk_dir)

    base_ws = _extract_onnx_weights_pure_np(init_onnx)
    settle_ws = _extract_onnx_weights_pure_np(Path(args.settle_onnx).resolve()) if args.settle_onnx else None
    layer_spec = _active_layer_spec(args.layers)
    theta, rel_scales, meta = _pack_theta(base_ws, layer_spec)

    inc_hi = not bool(args.no_high_sweep)
    inc_g6t = bool(args.include_g6_torque)
    inc_fg6y = bool(args.include_full_g6y)
    sf = bool(args.stress_focus)
    fast_specs = build_gate9_scenarios(sign=args.sign, duration_s=float(args.fast_dur), include_zero=args.include_zero, include_high_sweep=inc_hi, include_g6_torque=inc_g6t, include_full_g6y=inc_fg6y)
    full_specs = build_gate9_scenarios(sign=args.sign, duration_s=10.0, include_zero=args.include_zero, include_high_sweep=inc_hi, include_g6_torque=inc_g6t, include_full_g6y=inc_fg6y)

    print(
        f"[es-gate9] init={init_onnx.name} settle={Path(args.settle_onnx).name if args.settle_onnx else 'self'} sign={args.sign} layers={args.layers} dim={theta.size} "
        f"pairs={args.pairs} gens={args.gens} fast_dur={args.fast_dur}s scens={len(fast_specs)} "
        f"stress_focus={sf} high_sweep={inc_hi} workers={args.workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_es_worker, initargs=(str(assets["s10_xml"]), str(assets["mesh_dir"]), settle_ws)) as pool:
        # Initial full 10.0s baseline
        s_init_full = _eval_batch(pool, [base_ws], full_specs, args.sign, stress_focus=sf)[0]
        print(
            f"[es-gate9 INIT-10s] score={s_init_full['score']:+.1f} pass={s_init_full['all_pass']} "
            f"(9.1={int(s_init_full['g91'])} 9.2={int(s_init_full['g92'])} 9.3={s_init_full['str_pass']}/{s_init_full['str_total']} 9.4={int(s_init_full['g94'])}) "
            f"clean={s_init_full['clean']} str_rng=[{s_init_full['str_min']:+.3f},{s_init_full['str_max']:+.3f}] maxdy={s_init_full['str_maxdy']}d",
            flush=True,
        )
        if args.eval_only:
            (out_dir / "eval_only_gate9.json").write_text(json.dumps(s_init_full, indent=2), encoding="utf-8")
            return 0

        best_full_score = s_init_full["score"]
        best_full_metrics = s_init_full
        best_theta = theta.copy()
        best_onnx = out_dir / f"best_es_gate9_{args.sign}.onnx"
        _export_weights_to_onnx(base_ws, best_onnx, 0, s_init_full)

        # Adam state in normalized (unit-scale) parameter coordinates
        m_adam = np.zeros_like(theta, dtype=np.float64)
        v_adam = np.zeros_like(theta, dtype=np.float64)
        beta1, beta2, eps_adam = 0.80, 0.99, 1e-8
        rng = np.random.default_rng(args.seed)
        sigma = float(args.sigma)
        sigma_max = float(args.sigma) * 1.35
        consec_keeps = 0
        consec_wins = 0
        history: List[Dict[str, Any]] = [{"gen": 0, "full10s": s_init_full}]

        for gen in range(1, int(args.gens) + 1):
            gt0 = time.perf_counter()
            K = int(args.pairs)
            Z = rng.standard_normal((K, theta.size)).astype(np.float32)
            cand_ws: List[Weights] = [_unpack_theta(base_ws, theta, meta)]  # idx 0 = current mean
            for k in range(K):
                step_k = (sigma * rel_scales) * Z[k]
                cand_ws.append(_unpack_theta(base_ws, theta + step_k, meta))
                cand_ws.append(_unpack_theta(base_ws, theta - step_k, meta))

            mets = _eval_batch(pool, cand_ws, fast_specs, args.sign, stress_focus=sf)
            m_base = mets[0]
            pert_scores = np.array([m["score"] for m in mets[1:]], dtype=np.float64)
            u_ranks = _centered_ranks(pert_scores)

            # Antithetic rank-normalized natural gradient + Top-4 Elite Recombination + 3-scale parallel line-search (#661)
            grad_norm = np.zeros(theta.size, dtype=np.float64)
            for k in range(K):
                diff_u = u_ranks[2 * k] - u_ranks[2 * k + 1]
                grad_norm += diff_u * Z[k].astype(np.float64)
            grad_norm /= max(1.0, float(np.linalg.norm(grad_norm))) * (1.0 / math.sqrt(float(theta.size)))

            # Momentum-smoothed raw ES direction (unit RMS, NO destructive elementwise Adam sign-clipping!)
            m_adam = beta1 * m_adam + (1.0 - beta1) * grad_norm
            m_hat = m_adam / (1.0 - beta1 ** gen)
            m_rms = float(np.sqrt(np.mean(m_hat * m_hat)))
            dir_u = (m_hat / max(m_rms, 1e-12)).astype(np.float32)

            # Top-4 weighted elite recombination in noise space (CMA-ES style — rock-solid in 2k..35k dims!)
            top_idx = np.argsort(pert_scores)[::-1][: min(4, pert_scores.size)]
            top_sc = pert_scores[top_idx]
            el_w = np.array([0.45, 0.28, 0.17, 0.10][: len(top_idx)], dtype=np.float32)
            # Only blend elites that beat or stay near base
            el_delta = np.zeros(theta.size, dtype=np.float32)
            w_sum = 0.0
            for wi_e, pidx in enumerate(top_idx):
                if pert_scores[int(pidx)] >= m_base["score"] - 250.0 or wi_e == 0:
                    kk = int(pidx) // 2
                    ss = +1.0 if (int(pidx) % 2 == 0) else -1.0
                    el_delta += el_w[wi_e] * (ss * Z[kk])
                    w_sum += float(el_w[wi_e])
            if w_sum > 0.0:
                el_delta /= w_sum
            theta_recomb = theta + (sigma * rel_scales) * el_delta

            best_pert_idx = int(top_idx[0])
            best_k = best_pert_idx // 2
            best_sgn = +1.0 if (best_pert_idx % 2 == 0) else -1.0
            theta_elite = theta + (best_sgn * sigma * rel_scales) * Z[best_k]
            m_elite = mets[1 + best_pert_idx]

            # Evaluate 4 candidate updates in ONE parallel wave (3 gradient scales + top-4 recombination!)
            lr_g = float(args.lr) * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * (gen - 1) / max(1, args.gens - 1))))
            cand_updates = [
                ("g_0.5", theta + (0.50 * lr_g * rel_scales) * dir_u),
                ("g_1.0", theta + (1.00 * lr_g * rel_scales) * dir_u),
                ("g_2.0", theta + (2.00 * lr_g * rel_scales) * dir_u),
                ("recmb", theta_recomb),
            ]
            upd_mets = _eval_batch(pool, [_unpack_theta(base_ws, th_u, meta) for _, th_u in cand_updates], fast_specs, args.sign, stress_focus=sf)

            # Pick strictly best among {base, best_elite, 3 gradient scales, top-4 recombination}
            best_tag = "keep"
            best_th_g = theta
            m_cur = m_base
            if m_elite["score"] > m_cur["score"] + 0.5:
                best_tag, best_th_g, m_cur = "elite", theta_elite, m_elite
            for (utag, uth), umet in zip(cand_updates, upd_mets):
                if umet["score"] > m_cur["score"] + 0.5:
                    best_tag, best_th_g, m_cur = utag, uth, umet
            theta = best_th_g
            picked = best_tag

            # Adaptive sigma: 1/5th-rule expansion on wins + gentle 8-keep local reheat (NO 0.70*sigma0 sawtooth!)
            if args.adaptive_sigma:
                if picked == "keep":
                    consec_keeps += 1
                    consec_wins = 0
                    if consec_keeps >= 8:
                        sigma = min(sigma_max, max(float(args.sigma_min) * 2.0, sigma * 1.25))
                        consec_keeps = 0
                    else:
                        sigma = max(float(args.sigma_min), sigma * 0.86)
                else:
                    consec_keeps = 0
                    consec_wins += 1
                    if consec_wins >= 2:
                        sigma = min(sigma_max, sigma * 1.04)
                        consec_wins = 0
                    else:
                        sigma = max(float(args.sigma_min), sigma * float(args.sigma_decay))
            else:
                if picked == "keep":
                    sigma = max(float(args.sigma_min), sigma * 0.94)
                else:
                    sigma = max(float(args.sigma_min), sigma * float(args.sigma_decay))
            dt_g = time.perf_counter() - gt0
            c = m_cur["clean"]
            print(
                f"[ES {gen:03d}/{args.gens}] t={dt_g:4.1f}s pick={picked:5s} sig={sigma:.3f} "
                f"sc={m_cur['score']:+7.1f} (base={m_base['score']:+7.1f} top={m_elite['score']:+7.1f}) "
                f"vy={c.get('vy',0):+.4f} dx={c.get('dx',0):+.3f} dy={c.get('dy',0):+.2f}d roll={c.get('roll',0):.2f}d "
                f"p75={c.get('p75_cm',0):.2f}cm slip={c.get('slip',0):.4f} "
                f"str={m_cur['str_pass']}/{m_cur['str_total']}([{m_cur['str_min']:+.3f},{m_cur['str_max']:+.3f}],mdy={m_cur['str_maxdy']}d)",
                flush=True,
            )

            rec: Dict[str, Any] = {"gen": gen, "dt_s": round(dt_g, 1), "pick": picked, "sigma": round(sigma, 4), "fast": m_cur}

            # Periodic or breakthrough FULL 10.0s verification & ONNX checkpoint save!
            is_exact_10s = abs(float(args.fast_dur) - 10.0) < 1e-6
            need_full = (
                (is_exact_10s and m_cur["score"] > best_full_score)
                or (gen % int(args.full_eval_interval) == 0)
                or (gen == int(args.gens))
                or m_cur["all_pass"]
            )
            if need_full:
                ws_cur = _unpack_theta(base_ws, theta, meta)
                s_full = m_cur if is_exact_10s else _eval_batch(pool, [ws_cur], full_specs, args.sign, stress_focus=sf)[0]
                rec["full10s"] = s_full
                improved = s_full["score"] > best_full_score
                if improved:
                    best_full_score = s_full["score"]
                    best_full_metrics = s_full
                    best_theta = theta.copy()
                    exp_info = _export_weights_to_onnx(ws_cur, best_onnx, gen, s_full)
                    rec["saved_best"] = True
                    rec["ort_diff"] = exp_info["max_abs_diff"]
                if (not is_exact_10s) or improved or (gen % int(args.full_eval_interval) == 0) or (gen == int(args.gens)):
                    print(
                        f"  >>> [FULL-10s g{gen:03d}] sc={s_full['score']:+.1f} {'*NEW BEST*' if improved else ''} "
                        f"pass={s_full['all_pass']} (9.1={int(s_full['g91'])} 9.2={int(s_full['g92'])} "
                        f"9.3={s_full['str_pass']}/{s_full['str_total']} 9.4={int(s_full['g94'])}) "
                        f"clean={s_full['clean']} str=[{s_full['str_min']:+.3f},{s_full['str_max']:+.3f}] mdy={s_full['str_maxdy']}d",
                        flush=True,
                    )
                if s_full["all_pass"] and gen >= 10:
                    # Keep polishing a bit for extra margin unless already super strong (> +260)
                    if s_full["score"] >= 260.0:
                        history.append(rec)
                        print(f"  *** EARLY CONVERGENCE: ALL 4 GATE-9 SUBGATES PASSED WITH MARGIN (sc={s_full['score']:+.1f})! ***", flush=True)
                        break

            history.append(rec)

    summary = {
        "args": vars(args),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "best_onnx": str(best_onnx),
        "best_full10s": best_full_metrics,
        "init_full10s": s_init_full,
        "history": history,
    }
    (out_dir / f"es_gate9_{args.sign}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[es-gate9] DONE in {summary['elapsed_s']:.1f}s | best_score={best_full_score:+.1f} | best={best_onnx}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

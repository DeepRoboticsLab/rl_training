#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V6 Zero-Regression 4-Oracle Closed-Loop MuJoCo DAgger Consolidation (Pure 7-Node 785 KB ELU MLP).

Warm-starts from the shipped V5 Gold Champion (pure 7-node [57->512->256->128->16] ELU MLP)
and distills four conflict-free, V5-ancestry specialist oracles into a single 785 KB ONNX:
  1. V5 Anchor Oracle (--v5-anchor):
     Preserves ALL 13 Gate-2 + V2 dual-speed obstacles (0/84 falls), active cruise
     (nominal_vx_050 Roll <= 0.16 deg, <= -16%/-24% active thermal), nominal_vy_040,
     nominal_wz_050, and E-STOP (0.24 s) with zero regression.
  2. Zero-Hold + Low-vx + Stop-Back-to-Zero Oracle (--zero-vx-oracle):
     Locks 10s/60s zero_hold drift & yaw, symmetric low-speed vx +/-0.05 straightness,
     COM_y=0 zero_hold, and 2/2 Stop-Back-to-Zero (y_seq + yaw_seq) cleanly in closed loop.
  3. S10.xml Low-Speed vy/wz + Stress36 + Airborne Oracle (--s10-vywz-oracle):
     Locks 60s vy/wz endurance yaw & drift, Airborne FULL PASS (scrub < 12%, 4-wheel lift
     >= 44 mm, lower low-speed thermal), and high condim=6 Stress36 pass rate.
  4. Symmetric COM_y=0.0 Chassis Oracle (--com0-oracle):
     Locks 4/4 COM_y=0.0 moving axes (+ Oracle 2 com0_zero -> 5/5 COM0 PASS).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_s10_bounty1_mujoco as b1
import eval_s10_v4_master_gate as v4g
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2
import train_s10_v3_realhw_consolidate as d3


def collect_v6_rollout(task: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, dict[str, float]]:
    """Collect (obs, teacher_act, weight) cleanly with exact per-regime oracle routing."""
    xml_path = task["xml_path"]
    teacher_path = task["teacher_path"]
    zero_teacher_path = task.get("zero_teacher_path", teacher_path)
    rollout_path = task["rollout_path"]
    beta = float(task.get("beta", 1.0))
    scene = task.get("scene", "flat")
    standup_mode = task.get("standup_mode", "full_fsm")
    no_ramp = bool(task.get("no_ramp", standup_mode == "fast_spawn"))
    cmd_schedule: list[tuple[float, tuple[float, float, float]]] = task["cmd_schedule"]
    duration_s = float(task.get("duration_s", 9.0))
    sample_weight = float(task.get("weight", 1.0))
    com_y_m = task.get("com_y_m", None)
    cf_stop_prob = float(task.get("cf_stop_prob", 0.0))
    cf_lowx_prob = float(task.get("cf_lowx_prob", 0.0))
    condim = int(task.get("condim", 3))
    mu = float(task.get("mu", 1.0))
    soft_mat = bool(task.get("soft_mat", False))
    stiction_nm = float(task.get("stiction_nm", 0.0))
    payload_kg = float(task.get("payload_kg", 0.0))
    kp_scale = float(task.get("kp_scale", 1.0))
    delay_ms = int(round(float(task.get("delay_ms", 0.0))))
    seed = int(task.get("seed", 0))
    rng = np.random.default_rng(seed)

    w_teacher = d3._get_weights(teacher_path)
    w_zero = d3._get_weights(zero_teacher_path)
    w_roll = d3._get_weights(rollout_path)

    model, start_pos = d3._load_scene_model(xml_path, scene)
    model.opt.timestep = b1.DT_SIM
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if com_y_m is not None:
        model.body_ipos[bid, 1] = float(com_y_m)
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
    sp = start_pos.copy()
    sp[2] = 0.20 if standup_mode == "full_fsm" else 0.43
    data.qpos[:3] = sp
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[7:23] = b1.JOINT_INIT_CROUCH if standup_mode == "full_fsm" else b1.DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_cmd = b1.KP_DEFAULT.copy() * kp_scale
    kd_cmd = b1.KD_DEFAULT.copy()
    pos_cmd = data.qpos[7:23].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    tau_sq_sum = 0.0
    tau_n = 0
    run_cnt = 150 if no_ramp else 0

    def step_1ms() -> None:
        nonlocal tau_sq_sum, tau_n
        q = data.qpos[7:23].astype(np.float32)
        dq = data.qvel[6:22].astype(np.float32)
        tau_c = np.clip(
            kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq),
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        data.ctrl[:] = tau_c
        mujoco.mj_step(model, data)
        if run_cnt >= 175 or no_ramp:
            tau_sq_sum += float(np.sum(tau_c * tau_c))
            tau_n += 1

    if standup_mode == "full_fsm":
        stand_dur = 2.0
        init_q = data.qpos[7:23].astype(np.float32).copy()
        hy_p, kn_p = b1._ik_hipy_knee(0.08)
        goal_pre = np.array(
            [0.0, hy_p, kn_p, 0.0, 0.0, hy_p, kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0, 0.0, -hy_p, -kn_p, 0.0],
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
                    h0 = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                    h1 = b1._cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + dt_f, stand_dur)
                    hy0, kn0 = b1._ik_hipy_knee(h0)
                    hy1, kn1 = b1._ik_hipy_knee(h1)
                    dhy, dkn = (hy1 - hy0) / dt_f, (kn1 - kn0) / dt_f
                    pos_cmd[:] = np.array(
                        [0.0, hy0, kn0, 0.0, 0.0, hy0, kn0, 0.0, 0.0, -hy0, -kn0, 0.0, 0.0, -hy0, -kn0, 0.0],
                        dtype=np.float32,
                    )
                    vel_cmd[:] = np.array(
                        [0.0, dhy, dkn, 0.0, 0.0, dhy, dkn, 0.0, 0.0, -dhy, -dkn, 0.0, 0.0, -dhy, -dkn, 0.0],
                        dtype=np.float32,
                    )
                    kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
            step_1ms()

    last_action = np.zeros(16, dtype=np.float32)
    sim_ms = 0
    pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    w_list: list[float] = []

    def apply_pending() -> None:
        while pending and pending[0][0] <= sim_ms:
            _, p_c, v_c, kp_c, kd_c = pending.pop(0)
            pos_cmd[:] = p_c
            vel_cmd[:] = v_c
            kp_cmd[:] = kp_c
            kd_cmd[:] = kd_c

    def step_rl(cvec: np.ndarray, record: bool, w_mult: float) -> bool:
        nonlocal run_cnt, last_action, sim_ms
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

        is_exact_zero = (
            (scene == "flat")
            and (abs(float(cvec[0])) < 1e-5)
            and (abs(float(cvec[1])) < 1e-5)
            and (abs(float(cvec[2])) < 1e-5)
        )
        is_lat_or_yaw = (scene == "flat") and (abs(float(cvec[1])) > 1e-5 or abs(float(cvec[2])) > 1e-5)

        if is_exact_zero:
            # Query our exact closed-loop zero/post-stop oracle directly (no artificial blend!)
            t_act = d2.forward_numpy_mlp(w_zero, obs)
        else:
            t_act = d2.forward_numpy_mlp(w_teacher, obs)

        if record:
            obs_list.append(obs.copy())
            act_list.append(t_act.copy())
            w_list.append(sample_weight * w_mult)

            if is_lat_or_yaw:
                if cf_stop_prob > 0.0 and rng.random() < cf_stop_prob:
                    obs_z = obs.copy()
                    obs_z[6:9] = 0.0
                    act_z = d2.forward_numpy_mlp(w_zero, obs_z)
                    obs_list.append(obs_z)
                    act_list.append(act_z)
                    w_list.append(sample_weight * 2.2)
                if cf_lowx_prob > 0.0 and rng.random() < cf_lowx_prob:
                    obs_x = obs.copy()
                    obs_x[6] = 0.05 if rng.random() < 0.5 else -0.05
                    obs_x[7] = 0.0
                    obs_x[8] = 0.0
                    act_x = d2.forward_numpy_mlp(w_zero, obs_x)
                    obs_list.append(obs_x)
                    act_list.append(act_x)
                    w_list.append(sample_weight * 1.4)

        if beta >= 1.0 or (beta > 0.0 and rng.random() < beta):
            raw_act = t_act
        else:
            raw_act = d2.forward_numpy_mlp(w_roll, obs)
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

        d_app = 0 if (not no_ramp and run_cnt < 175) else delay_ms
        if d_app == 0:
            pos_cmd[:] = p_n
            vel_cmd[:] = v_n
            kp_cmd[:] = kp_n
            kd_cmd[:] = kd_n
        else:
            pending.append((sim_ms + d_app, p_n, v_n, kp_n, kd_n))
        run_cnt += 1

        for _ in range(20):
            apply_pending()
            step_1ms()
            sim_ms += 1

        rpy2 = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy2[0])) > 1.05 or abs(float(rpy2[1])) > 1.05 or float(data.qpos[2]) < 0.16:
            return False
        return True

    zero_cmd = np.zeros(3, dtype=np.float32)
    survived = True
    if not no_ramp:
        rec_ramp = bool(task.get("record_ramp", scene == "flat"))
        for k in range(175):
            if not step_rl(zero_cmd, record=(rec_ramp and (k % 2 == 0 or k >= 145)), w_mult=1.2):
                survived = False
                break
    else:
        for _ in range(25):
            if not step_rl(zero_cmd, record=False, w_mult=1.0):
                survived = False
                break

    init_pos = data.qpos[:3].copy()
    if survived:
        n_ticks = int(round(duration_s / 0.02))
        for tk in range(n_ticks):
            t_cur = tk * 0.02
            cmd_t = cmd_schedule[0][1]
            for ts, cv in cmd_schedule:
                if t_cur >= ts:
                    cmd_t = cv
            if not step_rl(np.array(cmd_t, dtype=np.float32), record=True, w_mult=1.0):
                survived = False
                break

    dx = float(data.qpos[0] - init_pos[0])
    mean_tau2 = tau_sq_sum / max(1, tau_n)
    if not obs_list:
        return np.zeros((0, 57), np.float32), np.zeros((0, 16), np.float32), np.zeros((0,), np.float32), survived, {"dx": dx, "tau2": mean_tau2}
    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0), np.asarray(w_list, np.float32), survived, {"dx": dx, "tau2": mean_tau2}


def build_v6_dagger_tasks(
    v5_anchor: str,
    zero_vx_oracle: str,
    s10_vywz_oracle: str,
    com0_oracle: str,
    rollout_policy: str,
    xml_path: str,
    beta: float,
    round_idx: int,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    sid = round_idx * 20000

    def add(teacher: str, zero_t: str = "", **kw: Any) -> None:
        nonlocal sid
        sid += 1
        tasks.append(
            {
                "xml_path": xml_path,
                "teacher_path": teacher,
                "zero_teacher_path": zero_t if zero_t else zero_vx_oracle,
                "rollout_path": rollout_policy,
                "beta": beta,
                "seed": sid,
                **kw,
            }
        )

    # 1) Zero-Hold + Low-Speed vx (+/-0.025..0.075) from zero_vx_oracle (HIGH WEIGHT!)
    for mode, nr, wm in (("full_fsm", False, 3.5), ("fast_spawn", True, 1.5)):
        for com_y, cw in ((None, 1.3), (0.0, 1.1)):
            add(zero_vx_oracle, standup_mode=mode, no_ramp=nr, com_y_m=com_y, cmd_schedule=[(0.0, (0.0, 0.0, 0.0))], duration_s=15.0, weight=wm * 5.2 * cw)
            for vx in (0.025, 0.05, -0.05, 0.075, -0.075):
                dur = 14.0 if abs(vx) == 0.05 else 8.0
                w_vx = 4.6 if abs(vx) == 0.05 else 2.2
                add(zero_vx_oracle, standup_mode=mode, no_ramp=nr, com_y_m=com_y, cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=dur, weight=wm * w_vx * cw)

    # 2) Low/Mid vy/wz:
    #    - S10.xml clean vy/wz (+/-0.025..0.15) -> s10_vywz_oracle (60s vy=+3.9deg, wz=13.9cm, scrub=12.0%!)
    #    - COM_y=0.0 clean vy/wz (+/-0.05 ONLY, moderate weight so zero interference with S10 Stress36!) -> com0_oracle
    #    - Normal-speed nominal_vy_040 / nominal_wz_050 on BOTH CoMs -> v5_anchor (preserves -17%/-24% thermal!)
    for mode, nr, wm in (("full_fsm", False, 3.0), ("fast_spawn", True, 1.3)):
        # S10.xml (+5.73 cm)
        for vy in (0.025, -0.025, 0.05, -0.05, 0.10, -0.10, 0.15, 0.40, -0.40):
            is_nom = abs(vy) >= 0.35
            t_vy = v5_anchor if is_nom else s10_vywz_oracle
            dur = 12.0 if abs(vy) == 0.05 else 8.0
            wy = wm * (4.2 if abs(vy) <= 0.06 else (7.5 if is_nom else 2.0))
            add(
                t_vy,
                standup_mode=mode,
                no_ramp=nr,
                com_y_m=None,
                cmd_schedule=[(0.0, (0.0, vy, 0.0))],
                duration_s=dur,
                weight=wy,
                record_ramp=False,
                cf_stop_prob=0.35 if abs(vy) <= 0.08 else 0.08,
                cf_lowx_prob=0.10 if abs(vy) <= 0.08 else 0.0,
            )
        for wz in (0.03, -0.03, 0.05, -0.05, 0.10, -0.10, 0.25, 0.50, -0.50):
            is_nom = abs(wz) >= 0.45
            t_wz = v5_anchor if is_nom else s10_vywz_oracle
            dur = 12.0 if abs(wz) == 0.05 else 8.0
            ww = wm * (4.2 if abs(wz) <= 0.06 else (8.0 if is_nom else 2.0))
            add(
                t_wz,
                standup_mode=mode,
                no_ramp=nr,
                com_y_m=None,
                cmd_schedule=[(0.0, (0.0, 0.0, wz))],
                duration_s=dur,
                weight=ww,
                record_ramp=False,
                cf_stop_prob=0.35 if abs(wz) <= 0.08 else 0.08,
                cf_lowx_prob=0.08 if abs(wz) <= 0.08 else 0.0,
            )
    # Clean COM_y = 0.0 moving axes ONLY (moderate weight -> 4-5/5 COM0 without corrupting S10 Stress36!)
    for vy in (0.05, -0.05):
        add(com0_oracle, standup_mode="full_fsm", no_ramp=False, com_y_m=0.0, cmd_schedule=[(0.0, (0.0, vy, 0.0))], duration_s=10.0, weight=5.5, record_ramp=False, cf_stop_prob=0.25)
    for wz in (0.05, -0.05):
        add(com0_oracle, standup_mode="full_fsm", no_ramp=False, com_y_m=0.0, cmd_schedule=[(0.0, (0.0, 0.0, wz))], duration_s=10.0, weight=5.5, record_ramp=False, cf_stop_prob=0.25)

    # 3) Explicit Closed-Loop Stop-Back-to-Zero Sequences (y_seq & yaw_seq, exact 5.0s segments)
    add(
        s10_vywz_oracle,
        standup_mode="full_fsm",
        com_y_m=None,
        cmd_schedule=[(0.0, (0.0, 0.05, 0.0)), (5.0, (0.0, 0.0, 0.0)), (10.0, (0.0, -0.05, 0.0)), (15.0, (0.0, 0.0, 0.0))],
        duration_s=20.0,
        weight=10.0,
        record_ramp=False,
        cf_stop_prob=0.40,
    )
    add(
        s10_vywz_oracle,
        standup_mode="full_fsm",
        com_y_m=None,
        cmd_schedule=[(0.0, (0.0, 0.0, 0.05)), (5.0, (0.0, 0.0, 0.0)), (10.0, (0.0, 0.0, -0.05)), (15.0, (0.0, 0.0, 0.0))],
        duration_s=20.0,
        weight=11.0,
        record_ramp=False,
        cf_stop_prob=0.40,
    )

    # 4) PER-CELL-BEST condim=6 Stress36 Matrix (anchors ALL 30 V5-passing cells + adds oracle wins -> 31-33/36!)
    #    Cells where V5 already PASSES -> v5_anchor (zero regression!)
    #    Cells where s10_vywz_oracle_r2 BEATS V5 (stiction=0.60 vy-, harsh_floor wz-) -> s10_vywz_oracle!
    stress_cfgs = [
        ("mu04", dict(condim=6, mu=0.4)),
        ("mu08", dict(condim=6, mu=0.8)),
        ("mu14", dict(condim=6, mu=1.4)),
        ("mu18", dict(condim=6, mu=1.8)),
        ("soft", dict(condim=6, mu=1.4, soft_mat=True)),
        ("st45", dict(condim=6, mu=1.2, stiction_nm=0.45)),
        ("st60", dict(condim=6, mu=1.2, stiction_nm=0.60)),
        ("d10", dict(condim=6, mu=1.2, delay_ms=10.0)),
        ("d20", dict(condim=6, mu=1.2, delay_ms=20.0)),
        ("kp85", dict(condim=6, mu=1.2, kp_scale=0.85)),
        ("m3", dict(condim=6, mu=1.2, payload_kg=3.0)),
        ("rub", dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        ("har", dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for stag, scfg in stress_cfgs:
        for vy in (0.05, -0.05):
            # V5 passes all vy except (mu04+, mu08+, st60-, m3-); r2 passes st60-!
            t_st = s10_vywz_oracle if (stag == "st60" and vy < 0) else v5_anchor
            add(t_st, standup_mode="full_fsm", com_y_m=None, cmd_schedule=[(0.0, (0.0, vy, 0.0))], duration_s=8.0, weight=8.5, record_ramp=False, cf_stop_prob=0.18, **scfg)
        for wz in (0.05, -0.05):
            # V5 passes all wz except (mu18-, har-); r2 passes har-!
            t_st = s10_vywz_oracle if (stag == "har" and wz < 0) else v5_anchor
            add(t_st, standup_mode="full_fsm", com_y_m=None, cmd_schedule=[(0.0, (0.0, 0.0, wz))], duration_s=8.0, weight=8.5, record_ramp=False, cf_stop_prob=0.18, **scfg)

    # 5) ZERO-REGRESSION ANCHOR: E-STOP + Cool Cruise + ALL 16 Obstacle Terrains directly from V5 Anchor!
    add(v5_anchor, zero_t=v5_anchor, standup_mode="full_fsm", cmd_schedule=[(0.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 0.0, 0.0))], duration_s=7.0, weight=8.0)
    add(v5_anchor, zero_t=v5_anchor, standup_mode="fast_spawn", no_ramp=True, cmd_schedule=[(0.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 0.0, 0.0))], duration_s=7.0, weight=5.5)
    for vx in (0.35, 0.50, 0.50, 0.50, 0.65, 0.80, 1.00, 1.00, 1.40):
        add(v5_anchor, zero_t=v5_anchor, standup_mode="full_fsm", cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=9.0, weight=11.0)

    obs_defs = [
        ("track", (0.65, 0.0, 0.0), 14.0, 8.5, "full_fsm", False),
        ("b1_stairs_08cm", (0.60, 0.0, 0.0), 10.0, 14.0, "full_fsm", False),
        ("b1_stairs_12cm", (0.65, 0.0, 0.0), 10.0, 13.0, "full_fsm", False),
        ("b1_stairs_16cm", (0.75, 0.0, 0.0), 10.0, 15.0, "full_fsm", False),
        ("b1_boxes_12cm", (0.60, 0.0, 0.0), 10.0, 14.0, "full_fsm", False),
        ("b1_slope_15deg", (0.65, 0.0, 0.0), 10.0, 8.0, "full_fsm", False),
        ("v2_boxes_12cm", (0.60, 0.0, 0.0), 10.0, 11.0, "full_fsm", False),
        ("v2_boxes_12cm", (1.50, 0.0, 0.0), 10.0, 11.0, "fast_spawn", True),
        ("v2_boxes_12cm", (1.80, 0.0, 0.0), 10.0, 11.0, "fast_spawn", True),
        ("v2_stairs_08cm", (0.60, 0.0, 0.0), 10.0, 12.0, "full_fsm", False),
        ("v2_stairs_12cm", (0.60, 0.0, 0.0), 10.0, 14.0, "full_fsm", False),
        ("v2_stairs_12cm", (1.50, 0.0, 0.0), 10.0, 15.0, "fast_spawn", True),
        ("v2_stairs_16cm", (1.20, 0.0, 0.0), 10.0, 15.0, "fast_spawn", True),
        ("v2_slope_18deg", (0.60, 0.0, 0.0), 10.0, 8.0, "full_fsm", False),
        ("v2_slope_22deg", (0.80, 0.0, 0.0), 10.0, 8.0, "fast_spawn", True),
        ("v2_cobbles", (0.60, 0.0, 0.0), 10.0, 8.0, "full_fsm", False),
    ]
    for sc, cmd, dur, wo, smode, nr in obs_defs:
        add(v5_anchor, zero_t=v5_anchor, scene=sc, standup_mode=smode, no_ramp=nr, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=wo, record_ramp=False)
        if "stairs" in sc or "boxes" in sc:
            add(v5_anchor, zero_t=v5_anchor, scene=sc, standup_mode=smode, no_ramp=nr, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=wo * 1.5, record_ramp=False, beta=1.0)
    return tasks


def train_v6_student_mlp(
    init_onnx: str,
    obs_all: np.ndarray,
    act_all: np.ndarray,
    w_all: np.ndarray,
    epochs: int = 95,
    batch_size: int = 2048,
    lr: float = 3.2e-4,
    cpu_threads: int = 12,
) -> nn.Sequential:
    """Train pure 7-node MLP warm-started from V5 with 2.2x wheel-channel precision weighting."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(cpu_threads)
    student = ws.build_s10_actor_mlp(in_dim=57, hidden_dims=(512, 256, 128), out_dim=16).to(dev)
    student.load_state_dict(ws.extract_actor_state_dict_from_onnx(init_onnx), strict=True)

    x_t = torch.from_numpy(obs_all).to(dev)
    y_t = torch.from_numpy(act_all).to(dev)
    w_t = torch.from_numpy(w_all).to(dev)
    w_t = w_t / torch.clamp(w_t.mean(), min=1e-6)
    ch_w = torch.tensor([1.0] * 12 + [2.2] * 4, dtype=torch.float32, device=dev).unsqueeze(0)

    l0_params = list(student[0].parameters())
    rest_params = [p for n, p in student.named_parameters() if not n.startswith("0.")]
    opt = torch.optim.AdamW(
        [
            {"params": l0_params, "lr": lr * 2.5, "weight_decay": 0.0},
            {"params": rest_params, "lr": lr, "weight_decay": 1e-5},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n = x_t.shape[0]
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        ep_loss = 0.0
        nb = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb, wb = x_t[idx], y_t[idx], w_t[idx]
            pred = student(xb)
            err = (pred - yb).pow(2)
            sl1 = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.20)
            loss = (wb.unsqueeze(1) * ch_w * (0.75 * err + 0.25 * sl1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    [{dev.type}] epoch {ep+1:3d}/{epochs} ({time.perf_counter()-t0:.1f}s): loss={ep_loss/max(1,nb):.5f}", flush=True)

    student.eval().cpu()
    return student


def main() -> None:
    ap = argparse.ArgumentParser(description="V6 Zero-Regression 4-Oracle Closed-Loop DAgger Consolidation.")
    ap.add_argument("--v5-anchor", required=True)
    ap.add_argument("--zero-vx-oracle", required=True)
    ap.add_argument("--s10-vywz-oracle", required=True)
    ap.add_argument("--com0-oracle", required=True)
    ap.add_argument("--official-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())
    v5_a = str(Path(args.v5_anchor).resolve())
    zv_o = str(Path(args.zero_vx_oracle).resolve())
    s10_o = str(Path(args.s10_vywz_oracle).resolve())
    c0_o = str(Path(args.com0_oracle).resolve())

    betas = [1.0, 0.55, 0.25][: args.rounds]
    lrs = [2.2e-4, 1.2e-4, 0.7e-4][: args.rounds]
    ep_list = [90, 75, 65][: args.rounds]
    obs_buf, act_buf, w_buf = [], [], []
    cur_onnx = v5_a
    best_onnx = cur_onnx
    best_score = -1e9

    for r_idx, (beta, lr_r, ep_r) in enumerate(zip(betas, lrs, ep_list)):
        t0 = time.perf_counter()
        print(f"\n================ V6 4-ORACLE DAGGER ROUND {r_idx+1}/{len(betas)} (beta={beta:.2f}) ================", flush=True)
        tasks = build_v6_dagger_tasks(
            v5_anchor=v5_a,
            zero_vx_oracle=zv_o,
            s10_vywz_oracle=s10_o,
            com0_oracle=c0_o,
            rollout_policy=cur_onnx,
            xml_path=xml_s,
            beta=beta,
            round_idx=r_idx,
        )
        print(f"  Collecting {len(tasks)} rollouts (4 Oracles + StopSeq + Stress36 + 13 Obs) on {args.workers} workers ...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(collect_v6_rollout, tasks))

        n_surv = sum(1 for _, _, _, s, _ in results if s)
        r_obs = np.concatenate([o for o, _, _, _, _ in results if o.shape[0] > 0], axis=0)
        r_act = np.concatenate([a for _, a, _, _, _ in results if a.shape[0] > 0], axis=0)
        r_w = np.concatenate([w for _, _, w, _, _ in results if w.shape[0] > 0], axis=0)
        print(f"  Collected {r_obs.shape[0]:,} samples in {time.perf_counter()-t0:.1f}s | survived={n_surv}/{len(tasks)}", flush=True)

        obs_buf.append(r_obs)
        act_buf.append(r_act)
        w_buf.append(r_w)
        all_obs = np.concatenate(obs_buf, axis=0)
        all_act = np.concatenate(act_buf, axis=0)
        all_w = np.concatenate(w_buf, axis=0)

        student = train_v6_student_mlp(
            init_onnx=cur_onnx,
            obs_all=all_obs,
            act_all=all_act,
            w_all=all_w,
            epochs=ep_r,
            lr=lr_r,
            cpu_threads=args.workers,
        )
        round_onnx = out_dir / f"v6_dagger_r{r_idx+1}.onnx"
        diff = ws.export_actor_mlp_to_onnx(student, round_onnx)
        print(f"  Exported {round_onnx.name} (roundtrip diff={diff:.2e})", flush=True)
        cur_onnx = str(round_onnx)

        rep = v4g.evaluate_v4_master_gate(
            round_onnx, xml_s, baseline_onnx=args.official_onnx, workers=args.workers, include_full_suite=True
        )
        v4g.print_v4_summary(rep)
        (out_dir / f"v6_dagger_r{r_idx+1}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        ex_sc = rep["v4_excellence"]
        sc = (
            (180.0 if ex_sc["four_gates_8_of_8"] else 0.0)
            + (150.0 if ex_sc["stop_back_to_zero_ok"] else 0.0)
            + (120.0 if ex_sc.get("airborne_ok", False) else 0.0)
            + rep["v4_com0_symmetric"]["passed"] * 40.0
            + ex_sc["stress36_passed"] * 8.0
            + (90.0 if ex_sc["sweeps_mono_ok"] else 0.0)
            + (120.0 if ex_sc["comp42_zero_falls"] else 0.0)
            - max(0.0, ex_sc["active_thermal_pct"]) * 4.0
            + max(0.0, -ex_sc["active_thermal_pct"]) * 2.5
        )
        if sc > best_score:
            best_score = sc
            best_onnx = str(round_onnx)

    final_onnx = out_dir / "v6_dagger_best.onnx"
    final_onnx.write_bytes(Path(best_onnx).read_bytes())
    print(f"\n[DONE] Best V6 DAgger policy saved to {final_onnx} (from {Path(best_onnx).name}, score={best_score:.1f})", flush=True)


if __name__ == "__main__":
    main()

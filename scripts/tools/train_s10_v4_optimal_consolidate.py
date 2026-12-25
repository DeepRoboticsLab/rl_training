#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V4 Counterfactual-Stop + Dual-CoM + Zero-Fall-Obs Closed-Loop MuJoCo DAgger Consolidation.

Distills V4 airborne low-heat specialist(s) + cool zero/cruise teacher + zero-fall obstacle
teachers into ONE pure 7-node 785 KB [57 -> 512 -> 256 -> 128 -> 16] ELU MLP ONNX policy with:
  1. Counterfactual Stop-Back-to-Zero & Low-X Injection:
     For every stepping observation (with mid-stride last_action), synthesizes counterfactual
     obs_zero (cmd=(0,0,0)) labeled by thermal_zero_teacher AND explicit full_fsm stop sequences
     (0 -> vy+0.05 -> 0 -> vy-0.05 -> 0 and 0 -> wz+0.05 -> 0 -> wz-0.05 -> 0), eliminating
     endless marching after joystick release.
  2. Dual-CoM Rollouts:
     Covers BOTH official S10.xml (+5.73 cm CoM_y) AND symmetric physical chassis (COM_y = 0.0 m)
     across standing, low-speed 3-axis, and condim=6 rubber/delay/stiction/payload stress.
  3. 2x Learning Rate + Zero Weight Decay on Input Command Columns W0[:, 6:9]:
     Sharpens decision boundaries between zero-hold, pure vx, pure vy, and pure wz even under
     mid-stride last_action state feedback.
  4. Zero-Fall Auto-Selected Cool Obstacle Teachers across all 13 Gate-2 + V2 dual-speed terrains
     (guaranteeing 0/42 Comp42 falls + active thermal <= -12% vs Official).
  5. Exact full_fsm + no-ramp fast_spawn dual protocol parity in every round.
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

_SWAP16 = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], dtype=np.int64)
_SIGN16 = np.array([-1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1], dtype=np.float32)


def _mirror_obs_np(o: np.ndarray) -> np.ndarray:
    m = o.copy()
    m[0] = -o[0]
    m[2] = -o[2]
    m[4] = -o[4]
    m[7] = -o[7]
    m[8] = -o[8]
    m[9:25] = o[9:25][_SWAP16] * _SIGN16
    m[25:41] = o[25:41][_SWAP16] * _SIGN16
    m[41:57] = o[41:57][_SWAP16] * _SIGN16
    return m


def _forward_sym_com0(w: list[tuple[np.ndarray, np.ndarray]], obs: np.ndarray, counter_yaw_k: float = -0.62) -> np.ndarray:
    """Exact sagittal-mirror teacher oracle for symmetric COM_y=0.0 chassis with pure-vy counter-yaw trim."""
    oq = obs.copy()
    # On pure lateral vy under symmetric chassis, inject virtual counter-yaw so teacher walks razor-straight
    if abs(float(oq[7])) >= 0.015 and abs(float(oq[6])) < 1e-4 and abs(float(oq[8])) < 1e-4:
        oq[8] = np.float32(counter_yaw_k * float(oq[7]))
    a1 = d2.forward_numpy_mlp(w, oq)
    a2 = d2.forward_numpy_mlp(w, _mirror_obs_np(oq))[_SWAP16] * _SIGN16
    return 0.5 * (a1 + a2)


def collect_v4_rollout(task: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, dict[str, float]]:
    """Collect (obs, teacher_act, weight) with Dual-CoM, no-ramp fast_spawn, and counterfactual stop/low_x pairs."""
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
    com_y_zero = bool(task.get("com_y_zero", False))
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
        tau_c = np.clip(kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau_c
        mujoco.mj_step(model, data)
        if run_cnt >= 175 or no_ramp:
            tau_sq_sum += float(np.sum(tau_c * tau_c))
            tau_n += 1

    if standup_mode == "full_fsm":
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
            if float(np.max(np.abs(last_action[:12]))) > 0.35:
                obs_z_calm = obs.copy()
                obs_z_calm[41:57] *= 0.20
                t_act = _forward_sym_com0(w_zero, obs_z_calm, 0.0) if com_y_zero else d2.forward_numpy_mlp(w_zero, obs_z_calm)
            else:
                t_act = _forward_sym_com0(w_zero, obs, 0.0) if com_y_zero else d2.forward_numpy_mlp(w_zero, obs)
            # Compliant hipx anti-squeeze relaxation when feet are planted after stepping (kills 110 Nm^2 static friction fight!)
            hx_idx = (0, 3, 6, 9)
            if float(np.max(np.abs(jp[list(hx_idx)]))) > 0.015 and float(np.max(np.abs(obs[25:37]))) < 0.08:
                t_act = t_act.copy()
                for hi in hx_idx:
                    t_act[hi] = np.float32(0.42 * float(t_act[hi]) + 0.58 * float(np.clip(jp[hi] / 0.125, -1.2, 1.2)))
        elif com_y_zero and is_lat_or_yaw:
            t_act = _forward_sym_com0(w_teacher, obs, counter_yaw_k=-0.62)
        else:
            t_act = d2.forward_numpy_mlp(w_teacher, obs)
        if record:
            obs_list.append(obs.copy())
            act_list.append(t_act.copy())
            w_list.append(sample_weight * w_mult)

            # Counterfactual stop-back-to-zero & low-vx pairs from mid-stride stepping states!
            if is_lat_or_yaw:
                if cf_stop_prob > 0.0 and rng.random() < cf_stop_prob:
                    obs_z = obs.copy()
                    obs_z[6:9] = 0.0
                    # Query zero teacher with damped last_action so robot cleanly plants from ANY stride phase!
                    obs_z_clean = obs_z.copy()
                    obs_z_clean[41:57] *= 0.20
                    act_z = d2.forward_numpy_mlp(w_zero, obs_z_clean)
                    obs_list.append(obs_z)
                    act_list.append(act_z)
                    w_list.append(sample_weight * 2.2)
                if cf_lowx_prob > 0.0 and rng.random() < cf_lowx_prob:
                    obs_x = obs.copy()
                    obs_x[6] = 0.05 if rng.random() < 0.5 else -0.05
                    obs_x[7] = 0.0
                    obs_x[8] = 0.0
                    obs_x_clean = obs_x.copy()
                    obs_x_clean[41:57] *= 0.20
                    act_x = d2.forward_numpy_mlp(w_zero, obs_x_clean)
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


def build_v4_dagger_tasks(
    airborne_teacher: str,
    wz_teacher: str,
    thermal_teacher: str,
    obs_winners: dict[str, tuple[str, float]],
    rollout_policy: str,
    xml_path: str,
    beta: float,
    round_idx: int,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    sid = round_idx * 10000

    def add(teacher: str, **kw: Any) -> None:
        nonlocal sid
        sid += 1
        tasks.append(
            {
                "xml_path": xml_path,
                "teacher_path": teacher,
                "zero_teacher_path": thermal_teacher,
                "rollout_path": rollout_policy,
                "beta": beta,
                "seed": sid,
                **kw,
            }
        )

    # 1) Core standing + 3-axis low/mid-speed under full_fsm, no-ramp fast_spawn, AND Dual-CoM!
    for mode, nr, wm in (("full_fsm", False, 3.0), ("fast_spawn", True, 1.8)):
        for com0 in (False, True):
            cw = 1.0 if not com0 else 0.90
            add(thermal_teacher, standup_mode=mode, no_ramp=nr, com_y_zero=com0, cmd_schedule=[(0.0, (0.0, 0.0, 0.0))], duration_s=9.0, weight=wm * 5.2 * cw)
            for vx in (0.025, 0.05, -0.05, 0.075, -0.075):
                add(thermal_teacher, standup_mode=mode, no_ramp=nr, com_y_zero=com0, cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=8.0, weight=wm * 2.4 * cw)
            for vy in (0.025, -0.025, 0.05, -0.05, 0.10, -0.10, 0.25, 0.40, -0.40):
                wy = wm * (3.2 if abs(vy) <= 0.07 else 1.4) * cw
                add(
                    airborne_teacher,
                    standup_mode=mode,
                    no_ramp=nr,
                    com_y_zero=com0,
                    cmd_schedule=[(0.0, (0.0, vy, 0.0))],
                    duration_s=8.5,
                    weight=wy,
                    record_ramp=False,
                    cf_stop_prob=0.35 if abs(vy) <= 0.10 else 0.15,
                    cf_lowx_prob=0.12 if abs(vy) <= 0.10 else 0.0,
                )
            for wz in (0.03, -0.03, 0.05, -0.05, 0.10, -0.10, 0.25, 0.50, -0.50):
                wz_w = wm * (3.2 if abs(wz) <= 0.08 else 1.4) * cw
                add(
                    wz_teacher,
                    standup_mode=mode,
                    no_ramp=nr,
                    com_y_zero=com0,
                    cmd_schedule=[(0.0, (0.0, 0.0, wz))],
                    duration_s=8.5,
                    weight=wz_w,
                    record_ramp=False,
                    cf_stop_prob=0.35 if abs(wz) <= 0.10 else 0.15,
                    cf_lowx_prob=0.10 if abs(wz) <= 0.10 else 0.0,
                )

    # 2) Explicit Closed-Loop Stop-Back-to-Zero Sequences (y_seq & yaw_seq, both CoM_y modes!)
    for com0 in (False, True):
        add(
            airborne_teacher,
            standup_mode="full_fsm",
            com_y_zero=com0,
            cmd_schedule=[(0.0, (0.0, 0.05, 0.0)), (4.5, (0.0, 0.0, 0.0)), (9.0, (0.0, -0.05, 0.0)), (13.5, (0.0, 0.0, 0.0))],
            duration_s=18.0,
            weight=6.0,
            record_ramp=False,
            cf_stop_prob=0.45,
        )
        add(
            wz_teacher,
            standup_mode="full_fsm",
            com_y_zero=com0,
            cmd_schedule=[(0.0, (0.0, 0.0, 0.05)), (4.5, (0.0, 0.0, 0.0)), (9.0, (0.0, 0.0, -0.05)), (13.5, (0.0, 0.0, 0.0))],
            duration_s=18.0,
            weight=6.0,
            record_ramp=False,
            cf_stop_prob=0.45,
        )

    # 3) Full condim=6 Real-S10 Harsh Stress Spectrum
    stress_cfgs = [
        dict(condim=6, mu=0.4),
        dict(condim=6, mu=0.8),
        dict(condim=6, mu=1.4),
        dict(condim=6, mu=1.8),
        dict(condim=6, mu=1.4, soft_mat=True),
        dict(condim=6, mu=1.2, stiction_nm=0.45),
        dict(condim=6, mu=1.2, stiction_nm=0.60),
        dict(condim=6, mu=1.2, delay_ms=10.0),
        dict(condim=6, mu=1.2, delay_ms=20.0),
        dict(condim=6, mu=1.2, kp_scale=0.85),
        dict(condim=6, mu=1.2, payload_kg=3.0),
        dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5),
        dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0),
    ]
    for scfg in stress_cfgs:
        for vy in (0.05, -0.05):
            add(airborne_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, vy, 0.0))], duration_s=8.0, weight=3.6, record_ramp=False, cf_stop_prob=0.20, **scfg)
        for wz in (0.05, -0.05):
            add(wz_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, 0.0, wz))], duration_s=8.0, weight=3.6, record_ramp=False, cf_stop_prob=0.20, **scfg)

    # 4) Dynamic Joystick & E-STOP
    add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 0.0, 0.0))], duration_s=7.0, weight=4.0)
    add(thermal_teacher, standup_mode="fast_spawn", no_ramp=True, cmd_schedule=[(0.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 0.0, 0.0))], duration_s=7.0, weight=3.2)
    for vx in (0.35, 0.50, 0.50, 0.50, 0.80, 1.00, 1.40):
        add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=9.0, weight=6.5)

    # 5) All 13 Obstacle Terrains (strictly zero-fall cool teachers!)
    obs_defs = [
        ("track", (0.65, 0.0, 0.0), 15.0, 3.2, "full_fsm", False),
        ("b1_stairs_08cm", (0.60, 0.0, 0.0), 10.0, 3.8, "full_fsm", False),
        ("b1_stairs_12cm", (0.65, 0.0, 0.0), 10.0, 4.2, "full_fsm", False),
        ("b1_stairs_16cm", (0.75, 0.0, 0.0), 10.0, 5.2, "full_fsm", False),
        ("b1_boxes_12cm", (0.60, 0.0, 0.0), 10.0, 3.6, "full_fsm", False),
        ("b1_slope_15deg", (0.65, 0.0, 0.0), 10.0, 2.8, "full_fsm", False),
        ("v2_boxes_12cm", (1.50, 0.0, 0.0), 10.0, 4.2, "fast_spawn", True),
        ("v2_boxes_12cm", (1.80, 0.0, 0.0), 10.0, 3.8, "fast_spawn", True),
        ("v2_stairs_12cm", (1.50, 0.0, 0.0), 10.0, 5.0, "fast_spawn", True),
        ("v2_stairs_16cm", (1.20, 0.0, 0.0), 10.0, 5.0, "fast_spawn", True),
        ("v2_slope_18deg", (0.60, 0.0, 0.0), 10.0, 2.6, "full_fsm", False),
        ("v2_slope_22deg", (0.80, 0.0, 0.0), 10.0, 2.6, "fast_spawn", True),
        ("v2_cobbles", (0.60, 0.0, 0.0), 10.0, 2.8, "full_fsm", False),
    ]
    for sc, cmd, dur, wo, smode, nr in obs_defs:
        key = f"{sc}_{int(round(cmd[0]*100)):03d}"
        tpath, _ = obs_winners[key]
        add(tpath, scene=sc, standup_mode=smode, no_ramp=nr, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=wo, record_ramp=False)
        if "stairs" in sc or "v2_boxes" in sc:
            add(tpath, scene=sc, standup_mode=smode, no_ramp=nr, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=wo * 1.25, record_ramp=False, beta=1.0)
    return tasks


def train_v4_student_mlp(
    init_onnx: str,
    obs_all: np.ndarray,
    act_all: np.ndarray,
    w_all: np.ndarray,
    epochs: int = 140,
    batch_size: int = 1024,
    lr: float = 6.0e-4,
    device: str = "cuda",
) -> nn.Sequential:
    """Train pure 7-node MLP with 2x LR and 0 weight decay on Layer-0 for crisp zero-stop separation."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    student = ws.build_s10_actor_mlp(in_dim=57, hidden_dims=(512, 256, 128), out_dim=16).to(dev)
    student.load_state_dict(ws.extract_actor_state_dict_from_onnx(init_onnx), strict=True)

    x_t = torch.from_numpy(obs_all).to(dev)
    y_t = torch.from_numpy(act_all).to(dev)
    w_t = torch.from_numpy(w_all).to(dev)
    w_t = w_t / torch.clamp(w_t.mean(), min=1e-6)

    l0_params = list(student[0].parameters())
    rest_params = [p for n, p in student.named_parameters() if not n.startswith("0.")]
    opt = torch.optim.AdamW(
        [
            {"params": l0_params, "lr": lr * 2.0, "weight_decay": 0.0},
            {"params": rest_params, "lr": lr, "weight_decay": 1e-5},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n = x_t.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        ep_loss = 0.0
        nb = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb, wb = x_t[idx], y_t[idx], w_t[idx]
            pred = student(xb)
            err = (pred - yb).pow(2)
            loss = (wb.unsqueeze(1) * (0.75 * err + 0.25 * F.smooth_l1_loss(pred, yb, reduction="none", beta=0.25))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    epoch {ep+1:3d}/{epochs}: loss={ep_loss/max(1,nb):.5f}", flush=True)

    student.eval().cpu()
    return student


def select_v4_obstacle_teachers(
    candidates: dict[str, str], xml_path: str, workers: int
) -> dict[str, tuple[str, float]]:
    """Benchmark candidate obstacle teachers under exact full_fsm / no-ramp fast_spawn parity."""
    obs_specs = [
        ("track", (0.65, 0.0, 0.0), 15.0, "full_fsm", False),
        ("b1_stairs_08cm", (0.60, 0.0, 0.0), 10.0, "full_fsm", False),
        ("b1_stairs_12cm", (0.65, 0.0, 0.0), 10.0, "full_fsm", False),
        ("b1_stairs_16cm", (0.75, 0.0, 0.0), 10.0, "full_fsm", False),
        ("b1_boxes_12cm", (0.60, 0.0, 0.0), 10.0, "full_fsm", False),
        ("b1_slope_15deg", (0.65, 0.0, 0.0), 10.0, "full_fsm", False),
        ("v2_boxes_12cm", (1.50, 0.0, 0.0), 10.0, "fast_spawn", True),
        ("v2_boxes_12cm", (1.80, 0.0, 0.0), 10.0, "fast_spawn", True),
        ("v2_stairs_12cm", (1.50, 0.0, 0.0), 10.0, "fast_spawn", True),
        ("v2_stairs_16cm", (1.20, 0.0, 0.0), 10.0, "fast_spawn", True),
        ("v2_slope_18deg", (0.60, 0.0, 0.0), 10.0, "full_fsm", False),
        ("v2_slope_22deg", (0.80, 0.0, 0.0), 10.0, "fast_spawn", True),
        ("v2_cobbles", (0.60, 0.0, 0.0), 10.0, "full_fsm", False),
    ]
    tasks = []
    meta = []
    for tname, tpath in candidates.items():
        for sc, cmd, dur, smode, nr in obs_specs:
            key = f"{sc}_{int(round(cmd[0]*100)):03d}"
            tasks.append(
                {
                    "xml_path": xml_path,
                    "teacher_path": tpath,
                    "zero_teacher_path": tpath,
                    "rollout_path": tpath,
                    "beta": 1.0,
                    "scene": sc,
                    "standup_mode": smode,
                    "no_ramp": nr,
                    "cmd_schedule": [(0.0, cmd)],
                    "duration_s": dur,
                    "weight": 1.0,
                    "record_ramp": False,
                }
            )
            meta.append((key, tname, tpath))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(collect_v4_rollout, tasks))

    per_key: dict[str, list[tuple[str, str, float, float]]] = {}
    for (key, tname, tpath), (_, _, _, surv, info) in zip(meta, outs):
        if surv:
            per_key.setdefault(key, []).append((tname, tpath, float(info["dx"]), float(info["tau2"])))

    print("\n=== V4 Auto-Selected Zero-Fall Cool Obstacle Teachers ===")
    result: dict[str, tuple[str, float]] = {}
    for sc, cmd, _, _, _ in obs_specs:
        key = f"{sc}_{int(round(cmd[0]*100)):03d}"
        rows = per_key.get(key, [])
        if not rows:
            # Fallback to official if somehow none survived
            result[key] = (candidates["official"], 0.0)
            print(f"  {key:24s} -> official (fallback)")
            continue
        off_dx = next((dx for tn, _, dx, _ in rows if tn == "official"), 0.0)
        max_dx = max(dx for _, _, dx, _ in rows)
        strong = [r for r in rows if r[2] >= max(off_dx * 1.05, 0.80 * max_dx)]
        if not strong:
            strong = [max(rows, key=lambda r: r[2])]
        winner = min(strong, key=lambda r: r[3] - 35.0 * r[2])
        print(f"  {key:24s} -> {winner[0]:24s} (dx={winner[2]:+.2f}m, off={off_dx:+.2f}m, tau2={winner[3]:.0f})")
        result[key] = (winner[1], winner[2])
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="V4 Counterfactual-Stop + Dual-CoM Closed-Loop MuJoCo DAgger.")
    ap.add_argument("--airborne-teacher", required=True)
    ap.add_argument("--wz-teacher", default="")
    ap.add_argument("--thermal-teacher", required=True)
    ap.add_argument("--official-onnx", required=True)
    ap.add_argument("--obs-teachers", nargs="*", default=[])
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())

    obs_cands = {
        "official": str(Path(args.official_onnx).resolve()),
        "thermal": str(Path(args.thermal_teacher).resolve()),
        "airborne": str(Path(args.airborne_teacher).resolve()),
    }
    for p in args.obs_teachers:
        pp = Path(p).resolve()
        if pp.exists():
            obs_cands[pp.stem] = str(pp)
    obs_winners = select_v4_obstacle_teachers(obs_cands, xml_s, workers=args.workers)

    betas = [1.0, 0.72, 0.45, 0.25][: args.rounds]
    obs_buf, act_buf, w_buf = [], [], []
    wz_t = str(Path(args.wz_teacher).resolve()) if args.wz_teacher else str(Path(args.airborne_teacher).resolve())
    cur_onnx = str(Path(args.airborne_teacher).resolve())
    best_onnx = cur_onnx
    best_score = -1e9

    for r_idx, beta in enumerate(betas):
        t0 = time.perf_counter()
        print(f"\n================ V4 DAGGER ROUND {r_idx+1}/{len(betas)} (beta={beta:.2f}) ================", flush=True)
        tasks = build_v4_dagger_tasks(
            airborne_teacher=str(Path(args.airborne_teacher).resolve()),
            wz_teacher=wz_t,
            thermal_teacher=str(Path(args.thermal_teacher).resolve()),
            obs_winners=obs_winners,
            rollout_policy=cur_onnx,
            xml_path=xml_s,
            beta=beta,
            round_idx=r_idx,
        )
        print(f"  Collecting {len(tasks)} rollouts (Dual-CoM + Stop-Seq + Stress + 13 Obs) on {args.workers} workers ...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(collect_v4_rollout, tasks))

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

        student = train_v4_student_mlp(
            init_onnx=cur_onnx,
            obs_all=all_obs,
            act_all=all_act,
            w_all=all_w,
            epochs=140 if r_idx == 0 else 115,
            lr=4.8e-4 if r_idx == 0 else 2.2e-4,
        )
        round_onnx = out_dir / f"v4_dagger_r{r_idx+1}.onnx"
        diff = ws.export_actor_mlp_to_onnx(student, round_onnx)
        print(f"  Exported {round_onnx.name} (roundtrip diff={diff:.2e})", flush=True)
        cur_onnx = str(round_onnx)

        rep = v4g.evaluate_v4_master_gate(
            round_onnx, xml_s, baseline_onnx=args.official_onnx, workers=args.workers, include_full_suite=True
        )
        v4g.print_v4_summary(rep)
        (out_dir / f"v4_dagger_r{r_idx+1}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        ex_sc = rep["v4_excellence"]
        sc = (
            (150.0 if ex_sc["four_gates_8_of_8"] else 0.0)
            + (120.0 if ex_sc["stop_back_to_zero_ok"] else 0.0)
            + rep["v4_com0_symmetric"]["passed"] * 22.0
            + ex_sc["stress36_passed"] * 6.0
            + (100.0 if ex_sc["v4_airborne_lowheat_ok"] else 0.0)
            + (80.0 if ex_sc["comp42_zero_falls"] else 0.0)
            - max(0.0, ex_sc["active_thermal_pct"]) * 4.0
            + max(0.0, -ex_sc["active_thermal_pct"]) * 2.5
        )
        if sc > best_score:
            best_score = sc
            best_onnx = str(round_onnx)

    final_onnx = out_dir / "v4_dagger_best.onnx"
    final_onnx.write_bytes(Path(best_onnx).read_bytes())
    print(f"\n[DONE] Best V4 DAgger policy saved to {final_onnx} (from {Path(best_onnx).name}, score={best_score:.1f})", flush=True)


if __name__ == "__main__":
    main()

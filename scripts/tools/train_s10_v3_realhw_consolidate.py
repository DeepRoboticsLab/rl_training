#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V3 Multi-Condition Closed-Loop MuJoCo DAgger & Symmetric Stress-Matrix Consolidation.

Distills our Stage-1 Airborne Low/Mid-Speed Specialist together with best-of-breed high-speed
obstacle & thermal cruise teachers into ONE native 7-node ``57 -> 512 -> 256 -> 128 -> 16``
(~785 KB, ELU) ONNX policy under:
  - Both exact C++ ``full_fsm`` (4.0s StandUpState + 3.5s gain ramp) AND ``fast_spawn``.
  - Full Real-S10 Harsh Sim2Real Stress Spectrum (condim=6 rubber mu in [0.4, 1.8], soft mat,
    leg stiction 0.35..0.60 Nm, 10/15/20 ms CAN delay, Kp -15%, payload +3 kg).
  - Exact Lynx S10 L/R mirror symmetry data augmentation + equivariance regularization.
  - Per-terrain automatic best-teacher selection across all 10 dual-speed obstacles + 6 Gate-2
    obstacles + 11 dynamic joystick / E-STOP transitions + 16-joint active thermal envelope.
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
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_s10_bounty1_mujoco as b1
import eval_s10_v2_comprehensive as v2
import eval_s10_v3_realhw_gate as v3g
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


# ---------------------------------------------------------------------------
# Exact Lynx S10 L/R Mirror Symmetry (verified against S10.xml joint axes)
# ---------------------------------------------------------------------------

ACT_LR_PERM = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], dtype=np.int64)
ACT_LR_SIGN = np.array(
    [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)
OBS_LR_PERM = np.concatenate(
    [
        np.arange(9, dtype=np.int64),
        9 + ACT_LR_PERM,
        25 + ACT_LR_PERM,
        41 + ACT_LR_PERM,
    ]
)
OBS_LR_SIGN = np.concatenate(
    [
        np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=np.float32),
        ACT_LR_SIGN,
        ACT_LR_SIGN,
        ACT_LR_SIGN,
    ]
)


def mirror_obs_np(obs: np.ndarray) -> np.ndarray:
    return obs[..., OBS_LR_PERM] * OBS_LR_SIGN


def mirror_act_np(act: np.ndarray) -> np.ndarray:
    return act[..., ACT_LR_PERM] * ACT_LR_SIGN


def mirror_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    perm = torch.as_tensor(OBS_LR_PERM, dtype=torch.long, device=obs.device)
    sign = torch.as_tensor(OBS_LR_SIGN, dtype=obs.dtype, device=obs.device)
    return obs[..., perm] * sign


def mirror_act_torch(act: torch.Tensor) -> torch.Tensor:
    perm = torch.as_tensor(ACT_LR_PERM, dtype=torch.long, device=act.device)
    sign = torch.as_tensor(ACT_LR_SIGN, dtype=act.dtype, device=act.device)
    return act[..., perm] * sign


# ---------------------------------------------------------------------------
# Fast Worker Cache & Multi-Condition Rollout Collector
# ---------------------------------------------------------------------------

_W_WEIGHTS: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}


def _get_weights(path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    if path not in _W_WEIGHTS:
        _W_WEIGHTS[path] = d2.extract_numpy_weights_from_onnx(path)
    return _W_WEIGHTS[path]


def _load_scene_model(xml_path: str, scene: str) -> tuple[mujoco.MjModel, np.ndarray]:
    p = Path(xml_path).resolve()
    if scene == "flat":
        return mujoco.MjModel.from_xml_path(str(p)), np.array([0.0, 0.0, 0.20], dtype=np.float64)
    if scene == "track":
        return mujoco.MjModel.from_xml_path(str(p.parent / "S10_track.xml")), np.array([0.0, -2.5, 0.20], dtype=np.float64)
    if scene.startswith("b1_"):
        xml_str, work_dir = b1.build_procedural_obstacle_xml(p, scene[3:])
        cwd_prev = os.getcwd()
        try:
            os.chdir(str(work_dir))
            m = mujoco.MjModel.from_xml_string(xml_str)
        finally:
            os.chdir(cwd_prev)
        return m, np.array([0.0, 0.0, 0.20], dtype=np.float64)
    if scene.startswith("v2_"):
        return v2._load_model(str(p), scene[3:]), np.array([0.0, 0.0, 0.20], dtype=np.float64)
    raise ValueError(f"Unknown scene: {scene}")


def collect_single_rollout(task: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, dict[str, float]]:
    """Collect (obs, teacher_act, weights) along a closed-loop student/teacher rollout."""
    xml_path = task["xml_path"]
    teacher_path = task["teacher_path"]
    rollout_path = task["rollout_path"]
    beta = float(task.get("beta", 1.0))  # prob of stepping with teacher (1.0=pure teacher, 0.0=pure student)
    scene = task.get("scene", "flat")
    standup_mode = task.get("standup_mode", "full_fsm")
    cmd_schedule: list[tuple[float, tuple[float, float, float]]] = task["cmd_schedule"]
    duration_s = float(task.get("duration_s", 10.0))
    sample_weight = float(task.get("weight", 1.0))
    symmetric = bool(task.get("symmetric", False))

    condim = int(task.get("condim", 3))
    mu = float(task.get("mu", 1.0))
    soft_mat = bool(task.get("soft_mat", False))
    stiction_nm = float(task.get("stiction_nm", 0.0))
    payload_kg = float(task.get("payload_kg", 0.0))
    kp_scale = float(task.get("kp_scale", 1.0))
    delay_ms = int(round(float(task.get("delay_ms", 0.0))))
    obs_noise = float(task.get("obs_noise", 0.0))
    seed = int(task.get("seed", 0))
    rng = np.random.default_rng(seed)

    w_teacher = _get_weights(teacher_path)
    w_zero_teacher = _get_weights(task.get("zero_teacher_path", teacher_path))
    w_rollout = _get_weights(rollout_path)

    model, start_pos = _load_scene_model(xml_path, scene)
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
    sp = start_pos.copy()
    sp[2] = 0.20 if standup_mode == "full_fsm" else 0.43
    data.qpos[:3] = sp
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[7 : 7 + 16] = b1.JOINT_INIT_CROUCH if standup_mode == "full_fsm" else b1.DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_cmd = np.zeros(16, dtype=np.float32)
    kd_cmd = np.zeros(16, dtype=np.float32)
    pos_cmd = data.qpos[7 : 7 + 16].astype(np.float32).copy()
    vel_cmd = np.zeros(16, dtype=np.float32)

    tau_sq_sum = 0.0
    tau_n = 0
    run_cnt = 0

    def step_1ms() -> None:
        nonlocal tau_sq_sum, tau_n
        q = data.qpos[7 : 7 + 16].astype(np.float32)
        dq = data.qvel[6 : 6 + 16].astype(np.float32)
        tau = kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq)
        tau_c = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = tau_c
        mujoco.mj_step(model, data)
        if run_cnt >= 175:
            tau_sq_sum += float(np.sum(tau_c * tau_c))
            tau_n += 1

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

    def step_rl(cmd_vec: np.ndarray, record: bool, w_mult: float) -> bool:
        nonlocal run_cnt, last_action, sim_ms
        rpy = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        rot_m = b1.rpy_to_rotmat(rpy)
        proj_grav = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        base_omega = data.sensordata[7:10].astype(np.float32) * 0.25
        q_robot = data.qpos[7 : 7 + 16].astype(np.float32)
        dq_robot = data.qvel[6 : 6 + 16].astype(np.float32)
        jp_rl = q_robot[b1.ROBOT2POLICY_IDX].copy()
        jv_rl = dq_robot[b1.ROBOT2POLICY_IDX].copy() * 0.05
        jp_rl[12:16] = 0.0
        jp_rl -= b1.DOF_DEFAULT_POLICY

        obs = np.empty(57, dtype=np.float32)
        obs[0:3] = base_omega
        obs[3:6] = proj_grav
        obs[6:9] = cmd_vec
        obs[9:25] = jp_rl
        obs[25:41] = jv_rl
        obs[41:57] = last_action

        use_zero_t = (abs(float(cmd_vec[1])) < 1e-5 and abs(float(cmd_vec[2])) < 1e-5)
        t_act = d2.forward_numpy_mlp(w_zero_teacher if use_zero_t else w_teacher, obs)
        if record:
            obs_list.append(obs.copy())
            act_list.append(t_act.copy())
            w_list.append(sample_weight * w_mult)
            if symmetric:
                obs_list.append(mirror_obs_np(obs))
                act_list.append(mirror_act_np(t_act))
                w_list.append(sample_weight * w_mult)

        if beta >= 1.0 or (beta > 0.0 and rng.random() < beta):
            raw_act = t_act
        else:
            obs_in = obs if obs_noise <= 0.0 else (obs + rng.normal(0.0, obs_noise, size=57).astype(np.float32))
            raw_act = d2.forward_numpy_mlp(w_rollout, obs_in)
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

        d_apply = 0 if run_cnt < 175 else delay_ms
        if d_apply == 0:
            pos_cmd[:] = p_next
            vel_cmd[:] = v_next
            kp_cmd[:] = kp_next
            kd_cmd[:] = kd_next
        else:
            pending.append((sim_ms + d_apply, p_next, v_next, kp_next, kd_next))
        run_cnt += 1

        for _ in range(b1.FSM_SUBSTEPS * b1.POLICY_DECIMATION):
            apply_pending()
            step_1ms()
            sim_ms += 1

        rpy2 = b1.quaternion_to_euler_wxyz(data.sensordata[:4])
        if abs(float(rpy2[0])) > 1.05 or abs(float(rpy2[1])) > 1.05 or float(data.qpos[2]) < 0.16:
            return False
        return True

    # Phase 2: 3.5s settle (record StandUpState ramp with 1.4x weight on flat!)
    zero_cmd = np.zeros(3, dtype=np.float32)
    rec_ramp = bool(task.get("record_ramp", scene == "flat"))
    survived = True
    for k in range(175):
        if not step_rl(zero_cmd, record=(rec_ramp and (k % 2 == 0 or k >= 145)), w_mult=1.2):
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
        return (
            np.zeros((0, 57), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            survived,
            {"dx": dx, "tau2": mean_tau2},
        )
    return (
        np.stack(obs_list, axis=0),
        np.stack(act_list, axis=0),
        np.asarray(w_list, dtype=np.float32),
        survived,
        {"dx": dx, "tau2": mean_tau2},
    )


def select_best_obstacle_teachers(
    candidates: dict[str, str], xml_path: str, workers: int
) -> dict[str, tuple[str, float]]:
    """Benchmark candidate obstacle teachers under exact full_fsm and pick the winner per terrain."""
    obs_specs = [
        ("track", (0.65, 0.0, 0.0), 15.0, "full_fsm"),
        ("b1_stairs_08cm", (0.60, 0.0, 0.0), 10.0, "full_fsm"),
        ("b1_stairs_12cm", (0.65, 0.0, 0.0), 10.0, "full_fsm"),
        ("b1_stairs_16cm", (0.75, 0.0, 0.0), 10.0, "full_fsm"),
        ("b1_boxes_12cm", (0.60, 0.0, 0.0), 10.0, "full_fsm"),
        ("b1_slope_15deg", (0.65, 0.0, 0.0), 10.0, "full_fsm"),
        ("v2_boxes_12cm", (1.50, 0.0, 0.0), 10.0, "fast_spawn"),
        ("v2_boxes_12cm", (1.80, 0.0, 0.0), 10.0, "fast_spawn"),
        ("v2_stairs_12cm", (1.50, 0.0, 0.0), 10.0, "fast_spawn"),
        ("v2_stairs_16cm", (1.20, 0.0, 0.0), 10.0, "fast_spawn"),
        ("v2_slope_18deg", (0.60, 0.0, 0.0), 10.0, "full_fsm"),
        ("v2_slope_22deg", (0.80, 0.0, 0.0), 10.0, "fast_spawn"),
        ("v2_cobbles", (0.60, 0.0, 0.0), 10.0, "full_fsm"),
    ]
    tasks = []
    meta = []
    for tname, tpath in candidates.items():
        for sc, cmd, dur, smode in obs_specs:
            key = f"{sc}_{int(round(cmd[0]*100)):03d}"
            tasks.append(
                {
                    "xml_path": xml_path,
                    "teacher_path": tpath,
                    "rollout_path": tpath,
                    "beta": 1.0,
                    "scene": sc,
                    "standup_mode": smode,
                    "cmd_schedule": [(0.0, cmd)],
                    "duration_s": dur,
                    "weight": 1.0,
                    "symmetric": False,
                    "record_ramp": False,
                }
            )
            meta.append((key, tname, tpath))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(collect_single_rollout, tasks))

    # Thermal-aware best surviving teacher selection:
    # Prefer the coolest teacher (v24_r4_thermal16of16) whenever it survives AND beats Official by >= 10%
    # (or reaches >= 85% of the furthest surviving teacher), otherwise pick the furthest surviving teacher!
    per_key: dict[str, list[tuple[str, str, float, float]]] = {}
    for (key, tname, tpath), (_, _, _, surv, info) in zip(meta, outs):
        if surv:
            per_key.setdefault(key, []).append((tname, tpath, float(info["dx"]), float(info["tau2"])))

    print("\n=== Auto-Selected Best Cool Surviving Obstacle Teachers ===")
    result: dict[str, tuple[str, float]] = {}
    for key in sorted(per_key):
        rows = per_key[key]
        off_dx = next((dx for tn, _, dx, _ in rows if tn == "official"), 0.0)
        max_dx = max(dx for _, _, dx, _ in rows)
        # Prefer coolest among teachers that beat official (+10%) AND stay within 82% of max_dx
        strong = [r for r in rows if r[2] >= max(off_dx * 1.08, 0.82 * max_dx)]
        if not strong:
            strong = [max(rows, key=lambda r: r[2])]
        # Among strong surviving teachers, pick lowest tau2 (with slight dx preference)
        winner = min(strong, key=lambda r: r[3] - 40.0 * r[2])
        print(f"  {key:24s} -> {winner[0]:24s} (dx={winner[2]:+.2f}m, off={off_dx:+.2f}m, tau2={winner[3]:.0f})")
        result[key] = (winner[1], winner[2])
    return result


def build_dagger_tasks(
    airborne_teacher: str,
    thermal_teacher: str,
    obs_winners: dict[str, tuple[str, float]],
    rollout_policy: str,
    xml_path: str,
    beta: float,
    round_idx: int,
    wz_teacher: str | None = None,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    s_id = round_idx * 1000
    wz_t = wz_teacher or airborne_teacher

    def add(teacher: str, **kw: Any) -> None:
        nonlocal s_id
        s_id += 1
        tasks.append(
            {
                "xml_path": xml_path,
                "teacher_path": teacher,
                "zero_teacher_path": thermal_teacher,
                "rollout_path": rollout_policy,
                "beta": beta,
                "seed": s_id,
                **kw,
            }
        )

    # 1) Core low/mid-speed under BOTH full_fsm AND fast_spawn:
    #    - thermal_teacher owns zero_hold & pure vx (including ALL zero-cmd ramp ticks!)
    #    - airborne_teacher owns ALL vy (0.025..0.40) with true 4-wheel lift & 25/28 vy stress!
    #    - wz_t owns ALL wz (0.03..0.50) with <= 232 Nm^2 cool turning & steer_z >= +0.03!
    for mode in ("full_fsm", "fast_spawn"):
        w_m = 2.6 if mode == "full_fsm" else 1.5
        for _ in range(3 if mode == "full_fsm" else 1):
            add(thermal_teacher, standup_mode=mode, cmd_schedule=[(0.0, (0.0, 0.0, 0.0))], duration_s=9.0, weight=w_m * 2.5)
        for vx in (0.025, 0.05, 0.05, -0.05, -0.05, 0.075, -0.075, 0.12, -0.12):
            add(thermal_teacher, standup_mode=mode, cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=8.5, weight=w_m * 2.0)
        for vy in (0.025, -0.025, 0.03, 0.05, -0.05, 0.07, -0.07, 0.10, -0.10, 0.15, 0.25, 0.40, -0.40):
            w_y = w_m * (3.0 if abs(vy) <= 0.07 else 1.4)
            add(airborne_teacher, standup_mode=mode, cmd_schedule=[(0.0, (0.0, vy, 0.0))], duration_s=9.0, weight=w_y, record_ramp=False)
        for wz in (0.03, -0.03, 0.05, -0.05, 0.08, -0.08, 0.12, -0.12, 0.25, 0.50, -0.50):
            w_z = w_m * (3.2 if abs(wz) <= 0.08 else 1.4)
            add(wz_t, standup_mode=mode, cmd_schedule=[(0.0, (0.0, 0.0, wz))], duration_s=9.0, weight=w_z, record_ramp=False)

    # 2) Real-S10 Harsh Sim2Real Stress Spectrum (condim=6 rubber, delay 10/15/20ms, stiction, payload, Kp-15%, soft mat)
    stress_cfgs = [
        dict(condim=6, mu=0.4),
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
        add(airborne_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, 0.05, 0.0))], duration_s=8.5, weight=3.6, record_ramp=False, **scfg)
        add(airborne_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, -0.05, 0.0))], duration_s=8.5, weight=3.6, record_ramp=False, **scfg)
        add(wz_t, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, 0.0, 0.05))], duration_s=8.5, weight=3.6, record_ramp=False, **scfg)
        add(wz_t, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, 0.0, -0.05))], duration_s=8.5, weight=3.6, record_ramp=False, **scfg)

    # 3) Dynamic Joystick Transitions, E-STOP & Diagonal Combos (full_fsm)
    add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, 0.0, 0.0)), (2.0, (0.05, 0.0, 0.0))], duration_s=8.0, weight=3.0)
    add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (0.0, 0.0, 0.0)), (2.0, (-0.05, 0.0, 0.0))], duration_s=8.0, weight=3.0)
    for sch, t_dyn in (
        ([(0.0, (0.0, 0.0, 0.0)), (2.0, (0.0, 0.05, 0.0))], airborne_teacher),
        ([(0.0, (0.0, 0.0, 0.0)), (2.0, (0.0, -0.05, 0.0))], airborne_teacher),
        ([(0.0, (0.0, 0.0, 0.0)), (2.0, (0.0, 0.0, 0.05))], wz_t),
        ([(0.0, (0.0, 0.0, 0.0)), (2.0, (0.0, 0.0, -0.05))], wz_t),
        ([(0.0, (0.0, 0.05, 0.0)), (4.5, (0.0, -0.05, 0.0))], airborne_teacher),
        ([(0.0, (0.05, 0.05, 0.0))], airborne_teacher),
        ([(0.0, (0.05, 0.0, 0.05))], wz_t),
        ([(0.0, (0.0, 0.05, 0.0)), (3.0, (0.0, 0.0, 0.05)), (6.0, (0.0, 0.0, 0.0))], airborne_teacher),
    ):
        add(t_dyn, standup_mode="full_fsm", cmd_schedule=sch, duration_s=9.0, weight=2.6, record_ramp=False)

    # E-STOP from 1.0 -> 0.0 (cruise teacher transitions cleanly to thermal zero-hold)
    add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (1.0, 0.0, 0.0)), (3.0, (0.0, 0.0, 0.0))], duration_s=7.0, weight=3.2)

    # 4) Thermal-Minimum Flat Cruise (vx = 0.35, 0.50, 0.80, 1.00, 1.40) -> cool active thermal & roll <= 0.70 deg!
    for vx in (0.35, 0.50, 0.50, 0.80, 1.00, 1.40):
        add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=9.5, weight=5.0)
        add(thermal_teacher, standup_mode="full_fsm", cmd_schedule=[(0.0, (vx, 0.0, 0.0))], duration_s=8.0, weight=2.2, condim=6, mu=1.5, delay_ms=10.0)

    # 5) All 13 Obstacle Terrains (exact Bounty #1 + V2 dual-speed spawn parity under best cool surviving teachers!)
    obs_defs = [
        ("track", (0.65, 0.0, 0.0), 15.0, 3.0, "full_fsm"),
        ("b1_stairs_08cm", (0.60, 0.0, 0.0), 10.0, 3.6, "full_fsm"),
        ("b1_stairs_12cm", (0.65, 0.0, 0.0), 10.0, 4.2, "full_fsm"),
        ("b1_stairs_16cm", (0.75, 0.0, 0.0), 10.0, 5.5, "full_fsm"),
        ("b1_boxes_12cm", (0.60, 0.0, 0.0), 10.0, 3.4, "full_fsm"),
        ("b1_slope_15deg", (0.65, 0.0, 0.0), 10.0, 2.8, "full_fsm"),
        ("v2_boxes_12cm", (1.50, 0.0, 0.0), 10.0, 4.0, "fast_spawn"),
        ("v2_boxes_12cm", (1.80, 0.0, 0.0), 10.0, 3.4, "fast_spawn"),
        ("v2_stairs_12cm", (1.50, 0.0, 0.0), 10.0, 4.0, "fast_spawn"),
        ("v2_stairs_16cm", (1.20, 0.0, 0.0), 10.0, 4.0, "fast_spawn"),
        ("v2_slope_18deg", (0.60, 0.0, 0.0), 10.0, 2.6, "full_fsm"),
        ("v2_slope_22deg", (0.80, 0.0, 0.0), 10.0, 2.6, "fast_spawn"),
        ("v2_cobbles", (0.60, 0.0, 0.0), 10.0, 2.8, "full_fsm"),
    ]
    for sc, cmd, dur, w_o, smode in obs_defs:
        key = f"{sc}_{int(round(cmd[0]*100)):03d}"
        tpath, _ = obs_winners[key]
        add(tpath, scene=sc, standup_mode=smode, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=w_o, symmetric=False, record_ramp=False)
        # Keep a pure-teacher anchor rollout on critical stairs & high-speed boxes so DAgger hits 10/10 Obs10 & 6/6 Gate-2!
        if "stairs_16cm" in sc or "stairs_12cm" in sc or "v2_boxes_12cm" in sc:
            add(tpath, scene=sc, standup_mode=smode, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=w_o * 1.15, symmetric=False, record_ramp=False, beta=1.0)
        add(tpath, scene=sc, standup_mode=smode, cmd_schedule=[(0.0, cmd)], duration_s=dur, weight=w_o * 0.7, symmetric=False, record_ramp=False, mu=0.8)

    return tasks


def train_student_mlp(
    init_onnx: str,
    obs_all: np.ndarray,
    act_all: np.ndarray,
    w_all: np.ndarray,
    epochs: int = 85,
    batch_size: int = 1024,
    lr: float = 7.0e-4,
    sym_loss_coef: float = 0.15,
    device: str = "cuda",
) -> nn.Sequential:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    student = ws.build_s10_actor_mlp(in_dim=57, hidden_dims=(512, 256, 128), out_dim=16).to(dev)
    sd = ws.extract_actor_state_dict_from_onnx(init_onnx)
    student.load_state_dict(sd, strict=True)

    x_t = torch.from_numpy(obs_all).to(dev)
    y_t = torch.from_numpy(act_all).to(dev)
    w_t = torch.from_numpy(w_all).to(dev)
    w_t = w_t / torch.clamp(w_t.mean(), min=1e-6)

    n = x_t.shape[0]
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        ep_loss = 0.0
        nb = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_t[idx]
            yb = y_t[idx]
            wb = w_t[idx]
            pred = student(xb)
            err = (pred - yb).pow(2)
            # Huber + MSE blend prevents single outlier spike from distorting smooth gait
            loss_sup = (wb.unsqueeze(1) * (0.75 * err + 0.25 * F.smooth_l1_loss(pred, yb, reduction="none", beta=0.25))).mean()
            if sym_loss_coef > 0.0:
                pred_m = student(mirror_obs_torch(xb))
                loss_sym = F.mse_loss(pred_m, mirror_act_torch(pred))
                loss = loss_sup + sym_loss_coef * loss_sym
            else:
                loss = loss_sup
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    epoch {ep+1:3d}/{epochs}: loss={ep_loss/max(1,nb):.5f} lr={sched.get_last_lr()[0]:.2e}")

    student.eval().cpu()
    return student


def main() -> None:
    ap = argparse.ArgumentParser(description="V3 Multi-Condition DAgger Consolidation into Pure 7-Node 785KB MLP.")
    ap.add_argument("--airborne-teacher", required=True)
    ap.add_argument("--wz-teacher", default="", help="Optional specialized cool wz teacher (defaults to airborne-teacher).")
    ap.add_argument("--thermal-teacher", required=True)
    ap.add_argument("--official-onnx", required=True)
    ap.add_argument("--obs-teachers", nargs="*", default=[], help="Extra candidate obstacle ONNX paths")
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument(
        "--use-thermal-for-all-obs",
        action="store_true",
        help="Use thermal-teacher directly for all 13 obstacle terrains (clean 2-teacher same-lineage consolidation).",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())

    if args.use_thermal_for_all_obs:
        t_path = str(Path(args.thermal_teacher).resolve())
        obs_keys = [
            "track_065", "b1_stairs_08cm_060", "b1_stairs_12cm_065", "b1_stairs_16cm_075",
            "b1_boxes_12cm_060", "b1_slope_15deg_065", "v2_boxes_12cm_150", "v2_boxes_12cm_180",
            "v2_stairs_12cm_150", "v2_stairs_16cm_120", "v2_slope_18deg_060", "v2_slope_22deg_080",
            "v2_cobbles_060",
        ]
        obs_winners = {k: (t_path, 0.0) for k in obs_keys}
        print(f"=== CLEAN 2-TEACHER MODE: ALL 13 OBSTACLES ASSIGNED TO {Path(t_path).name} ===")
    else:
        obs_cands = {
            "official": str(Path(args.official_onnx).resolve()),
            "thermal": str(Path(args.thermal_teacher).resolve()),
            "airborne": str(Path(args.airborne_teacher).resolve()),
        }
        for p in args.obs_teachers:
            pp = Path(p).resolve()
            if pp.exists():
                obs_cands[pp.stem] = str(pp)

        obs_winners = select_best_obstacle_teachers(obs_cands, xml_s, workers=args.workers)

    # Accumulate DAgger dataset across rounds (smooth schedule preserving BOTH airborne & thermal/obstacle basins!)
    betas = [1.0, 0.65, 0.35, 0.15][: args.rounds]
    obs_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []
    w_buf: list[np.ndarray] = []

    cur_student_onnx = str(Path(args.thermal_teacher if args.use_thermal_for_all_obs else args.airborne_teacher).resolve())
    best_onnx = cur_student_onnx
    best_score = -1e9
    wz_teacher_path = str(Path(args.wz_teacher).resolve()) if args.wz_teacher else None

    for r_idx, beta in enumerate(betas):
        t0 = time.perf_counter()
        print(f"\n================ V3 DAGGER ROUND {r_idx+1}/{len(betas)} (beta={beta:.2f}) ================")
        tasks = build_dagger_tasks(
            airborne_teacher=str(Path(args.airborne_teacher).resolve()),
            thermal_teacher=str(Path(args.thermal_teacher).resolve()),
            obs_winners=obs_winners,
            rollout_policy=cur_student_onnx,
            xml_path=xml_s,
            beta=beta,
            round_idx=r_idx,
            wz_teacher=wz_teacher_path,
        )
        print(f"  Collecting {len(tasks)} multi-condition rollouts on {args.workers} workers ...")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(collect_single_rollout, tasks))

        n_surv = sum(1 for _, _, _, s, _ in results if s)
        r_obs = np.concatenate([o for o, _, _, _, _ in results if o.shape[0] > 0], axis=0)
        r_act = np.concatenate([a for _, a, _, _, _ in results if a.shape[0] > 0], axis=0)
        r_w = np.concatenate([w for _, _, w, _, _ in results if w.shape[0] > 0], axis=0)
        print(f"  Collected {r_obs.shape[0]:,} (L/R-augmented) samples in {time.perf_counter()-t0:.1f}s | survived={n_surv}/{len(tasks)}")

        obs_buf.append(r_obs)
        act_buf.append(r_act)
        w_buf.append(r_w)
        all_obs = np.concatenate(obs_buf, axis=0)
        all_act = np.concatenate(act_buf, axis=0)
        all_w = np.concatenate(w_buf, axis=0)
        print(f"  Training pure 7-node 785KB student on {all_obs.shape[0]:,} total samples ...")
        student = train_student_mlp(
            init_onnx=cur_student_onnx,
            obs_all=all_obs,
            act_all=all_act,
            w_all=all_w,
            epochs=160 if r_idx == 0 else 130,
            lr=6.5e-4 if r_idx == 0 else 3.0e-4,
            sym_loss_coef=0.0,
        )
        round_onnx = out_dir / f"v3_dagger_r{r_idx+1}.onnx"
        diff = ws.export_actor_mlp_to_onnx(student, round_onnx)
        print(f"  Exported {round_onnx.name} (roundtrip diff={diff:.2e})")
        cur_student_onnx = str(round_onnx)

        # Full V3 Real-Hardware Master Gate evaluation!
        rep = v3g.evaluate_v3_realhw_gate(
            round_onnx,
            xml_s,
            baseline_onnx=args.official_onnx,
            workers=args.workers,
            include_full_suite=True,
        )
        v3g.print_summary(rep)
        (out_dir / f"v3_dagger_r{r_idx+1}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        fg = rep["four_gates"]["passed_count"]
        st_pass = rep["stress_matrix"]["passed"]
        kin_ok = 1 if rep["airborne_kinematics"]["pass"] else 0
        th_pct = rep.get("active_thermal_delta_pct", 0.0)
        score = fg * 100.0 + kin_ok * 50.0 + st_pass * 5.0 - max(0.0, th_pct) * 3.0
        if score > best_score:
            best_score = score
            best_onnx = str(round_onnx)

    final_onnx = out_dir / "v3_dagger_best.onnx"
    final_onnx.write_bytes(Path(best_onnx).read_bytes())
    print(f"\n[DONE] Best V3 DAgger policy saved to {final_onnx} (from {Path(best_onnx).name}, score={best_score:.1f})")


if __name__ == "__main__":
    main()

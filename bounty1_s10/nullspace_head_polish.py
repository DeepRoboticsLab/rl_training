#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Frozen-Trunk Convex Closed-Form Nullspace Head Polish for DeepRobotics Lynx S10 (#506).

Given a verified 57->512->256->128->16 ELU ONNX policy (e.g. `stage3_v2_run6e_G4_round21.onnx`),
freezes 100% of hidden layers (`fc0`, `fc1`, `fc2`) AND 14/16 output rows (`j not in target_rows`)
BIT-FOR-BIT, solving the exact strictly-convex 129-parameter quadratic program (unique global
optimum via `np.linalg.solve` in float64) for each target joint row (default: `4=fr_hipy`,
`5=fr_knee` in `POLICY_JOINT_ORDER`):

    min_{dtheta}  E_anchor[ w * (phi^T dtheta)^2 ]
                + lam * E_shave[ (tau0 / g + phi^T dtheta)^2 ]
                + reg * ||dtheta||_2^2

where `phi = [h_128, 1]`, `g = KP_POLICY[j] * ACTION_SCALE_POLICY[j]` (= 80 * 0.25 = 20 Nm/act),
and `tau0` is the exact 1000 Hz MuJoCo PD torque matching `s10_policy_runner.hpp` &
`eval_s10_mujoco.py`. Exports byte-exact single-file opset-17 `policy.onnx` candidates verified
via `onnxruntime` (`max_abs_diff < 1e-5` and `0.0` diff on all 14 untouched output joints).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import distill_s10_specialists as ds  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402

Weights = List[Tuple[np.ndarray, np.ndarray]]


def forward_penultimate_np(obs: np.ndarray, weights: Weights) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact float32 penultimate 128D ELU feature `h` and 16D action `act`."""
    x = obs.astype(np.float32, copy=False)
    for w, b in weights[:-1]:
        x = x @ w.T + b
        x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0))).astype(np.float32)
    w_last, b_last = weights[-1]
    act = (x @ w_last.T + b_last).astype(np.float32)
    return x, act


def exact_pd_torque_policy_np(obs_batch: np.ndarray, act_batch: np.ndarray) -> np.ndarray:
    """Bit-exact 16-DOF MuJoCo PD motor torque (Nm) in POLICY_JOINT_ORDER."""
    sc = ds.ACTION_SCALE_POLICY
    kp = ds.KP_POLICY
    kd = ds.KD_POLICY
    dq = obs_batch[:, 25:41] / float(mrp.DOF_VEL_SCALE)
    tau_leg = kp[:12] * (sc[:12] * act_batch[:, :12] - obs_batch[:, 9:21]) - kd[:12] * dq[:, :12]
    tau_whl = kd[12:16] * (sc[12:16] * act_batch[:, 12:16] - dq[:, 12:16])
    return np.concatenate([tau_leg, tau_whl], axis=-1).astype(np.float64)


def patch_onnx_head_rows(
    src_onnx: Path,
    dst_onnx: Path,
    target_rows: Sequence[int],
    dtheta_by_row: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    """Patch ONLY `target_rows` of the final Linear (16x128 weight + 16 bias) in-place in raw ONNX bytes.

    Preserves exact graph, opset, tensor names, hidden layers, and all untouched output rows bit-for-bit.
    """
    import onnxruntime as ort

    raw = src_onnx.read_bytes()
    ws = _extract_onnx_weights_pure_np(src_onnx)
    w3, b3 = ws[-1]
    if w3.shape != (16, 128) or b3.shape != (16,):
        raise ValueError(f"Expected final Linear (16, 128)+(16,), got {w3.shape}, {b3.shape}")

    w3_old_bytes = np.ascontiguousarray(w3, np.float32).tobytes()
    b3_old_bytes = np.ascontiguousarray(b3, np.float32).tobytes()
    if raw.count(w3_old_bytes) != 1 or raw.count(b3_old_bytes) != 1:
        raise RuntimeError(
            f"Non-unique raw tensor bytes in {src_onnx}: W3 count={raw.count(w3_old_bytes)}, b3 count={raw.count(b3_old_bytes)}"
        )
    w_off = raw.find(w3_old_bytes)
    b_off = raw.find(b3_old_bytes)

    w3_new = w3.copy().astype(np.float32)
    b3_new = b3.copy().astype(np.float32)
    for r in target_rows:
        dt = dtheta_by_row[int(r)].astype(np.float64)
        w3_new[int(r), :] = (w3[int(r), :].astype(np.float64) + dt[:128]).astype(np.float32)
        b3_new[int(r)] = np.float32(float(b3[int(r)]) + float(dt[128]))

    buf = bytearray(raw)
    buf[w_off:w_off + len(w3_old_bytes)] = np.ascontiguousarray(w3_new, np.float32).tobytes()
    buf[b_off:b_off + len(b3_old_bytes)] = np.ascontiguousarray(b3_new, np.float32).tobytes()
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    dst_onnx.write_bytes(bytes(buf))

    # Strict ONNX Runtime parity + bit-exact invariance verification on untouched 14/16 joints
    sess_base = ort.InferenceSession(str(src_onnx), providers=["CPUExecutionProvider"])
    sess_new = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    in_name = sess_new.get_inputs()[0].name
    out_name = sess_new.get_outputs()[0].name
    rng = np.random.default_rng(777)
    x_test = rng.normal(0.0, 0.4, size=(128, 57)).astype(np.float32)
    x_test[:, 5] = -1.0
    y_base = np.stack([sess_base.run([out_name], {in_name: x_test[i:i + 1]})[0][0] for i in range(len(x_test))])
    y_new = np.stack([sess_new.run([out_name], {in_name: x_test[i:i + 1]})[0][0] for i in range(len(x_test))])

    ws_new = ws[:-1] + [(w3_new, b3_new)]
    _, y_np = forward_penultimate_np(x_test, ws_new)
    max_ort_np_diff = float(np.max(np.abs(y_new - y_np)))
    untouched = [j for j in range(16) if j not in set(int(r) for r in target_rows)]
    max_untouched_diff = float(np.max(np.abs(y_new[:, untouched] - y_base[:, untouched]))) if untouched else 0.0
    max_target_diff = float(np.max(np.abs(y_new[:, list(target_rows)] - y_base[:, list(target_rows)]))) if target_rows else 0.0

    if max_ort_np_diff >= 1e-5:
        raise RuntimeError(f"ORT vs NumPy mismatch on {dst_onnx}: {max_ort_np_diff:.3e}")
    if max_untouched_diff != 0.0:
        raise RuntimeError(f"Untouched output rows modified on {dst_onnx}: {max_untouched_diff:.3e}")
    return {
        "file": str(dst_onnx),
        "size_bytes": dst_onnx.stat().st_size,
        "max_ort_np_diff": max_ort_np_diff,
        "max_untouched_diff": max_untouched_diff,
        "max_target_diff": max_target_diff,
    }


def _rollout_episode(
    weights: Weights,
    terrain: str,
    cmd: Tuple[float, float, float],
    duration_s: float,
    settle_s: float = 1.5,
    x0: float = 0.0,
    dr: Optional[mrp.DRParams] = None,
    weight_active: float = 1.0,
    weight_startup: Optional[float] = None,
    startup_steps: int = 50,
    collect_features: bool = True,
) -> Dict[str, Any]:
    """Run one deterministic 1000 Hz MuJoCo episode matching eval_s10_mujoco.py bit-for-bit."""
    import mujoco

    dr_p = dr if dr is not None else mrp.DRParams()
    if terrain == "flat":
        model, data = mrp._apply_dr_to_flat_model(mujoco, dr_p)
        data.qpos[0:3] = [x0, 0.0, mrp.SPAWN_BASE_Z]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        waypoints = None
    elif terrain == "track":
        model = ds._get_terrain_model(mujoco, "track")
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = mrp.TRACK_START_POS
        data.qpos[3:7] = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        waypoints = None
    else:
        model = ds._get_terrain_model(mujoco, terrain)
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [x0, 0.0, mrp.SPAWN_BASE_Z]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        waypoints = None

    data.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT.copy()
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if terrain == "track":
        waypoints = mrp._extract_track_waypoints(mujoco, model, data)

    settle_pol = int(round(settle_s / mrp.POLICY_DT))
    active_pol = int(round(duration_s / mrp.POLICY_DT))
    delay_steps = int(dr_p.action_delay_ms)
    goal_pos = mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    from collections import deque
    delay_buf: deque = deque((goal_pos.copy(), goal_vel.copy()) for _ in range(delay_steps))
    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)

    h_list: List[np.ndarray] = []
    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    w_list: List[float] = []
    wp_idx = 0
    max_x = float(data.qpos[0])
    max_z = float(data.qpos[2])
    fallen = False
    sum_tau2_robot = np.zeros(16, dtype=np.float64)
    active_sim_steps = 0
    cmd_arr = np.array(cmd, dtype=np.float32)
    z_cmd = np.zeros(3, dtype=np.float32)

    for t in range(settle_pol + active_pol):
        active = t >= settle_pol
        if not active:
            c = z_cmd
        elif waypoints is not None:
            c, wp_idx = ds._track_cmd(mujoco, model, data, waypoints, wp_idx)
        else:
            c = cmd_arr

        obs, R_wb, _ = mrp._build_obs_57(mujoco, model, data, c, last_action)
        h, act = forward_penultimate_np(obs, weights)
        if collect_features:
            if active:
                t_act = t - settle_pol
                ws = weight_startup if (weight_startup is not None and t_act < startup_steps) else weight_active
                h_list.append(h)
                obs_list.append(obs)
                act_list.append(act)
                w_list.append(float(ws))
            elif terrain == "flat" and np.all(cmd_arr == 0.0):
                h_list.append(h)
                obs_list.append(obs)
                act_list.append(act)
                w_list.append(float(weight_active))

        last_action = act.copy()
        tmp = act[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
        gp = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
        gv = np.where(mrp.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)
        for _ in range(mrp.POLICY_DECIMATION):
            if delay_steps > 0:
                delay_buf.append((gp.copy(), gv.copy()))
                ap, av = delay_buf.popleft()
            else:
                ap, av = gp, gv
            tau = mrp.KP_ROBOT * (ap - data.qpos[7:23]) + mrp.KD_ROBOT * (av - data.qvel[6:22])
            if dr_p.torque_scale != 1.0:
                tau = tau * dr_p.torque_scale
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            if active:
                af = data.actuator_force.copy()
                sum_tau2_robot += (af * af) * mrp.DT
                active_sim_steps += 1
        max_x = max(max_x, float(data.qpos[0]))
        max_z = max(max_z, float(data.qpos[2]))
        R = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
        if float(R[2, 2]) < 0.42 or (terrain == "flat" and float(data.qpos[2]) < 0.16):
            fallen = True
            break

    sum_tau2_policy = sum_tau2_robot[mrp.ROBOT2POLICY_IDX]
    return {
        "h": np.stack(h_list).astype(np.float64) if h_list else np.zeros((0, 128), np.float64),
        "obs": np.stack(obs_list).astype(np.float32) if obs_list else np.zeros((0, 57), np.float32),
        "act": np.stack(act_list).astype(np.float32) if act_list else np.zeros((0, 16), np.float32),
        "w": np.asarray(w_list, dtype=np.float64),
        "max_x": max_x,
        "max_z": max_z,
        "wp_idx": wp_idx,
        "fallen": fallen,
        "sum_tau2_policy": sum_tau2_policy,
        "total_sum_tau2": float(np.sum(sum_tau2_policy)),
        "active_sim_steps": active_sim_steps,
    }


def solve_nullspace_qp(
    phi_anc: np.ndarray,
    w_anc: np.ndarray,
    phi_shv: np.ndarray,
    tau0_shv: np.ndarray,
    target_rows: Sequence[int],
    lam: float,
    reg: float = 1e-3,
    w_shv: Optional[np.ndarray] = None,
    target_frac: float = 0.85,
    tau_floor: float = 0.0,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Exact float64 closed-form global optimum pulling shave torque smoothly toward `target_frac * tau0` (or spike-only above `tau_floor`)."""
    w_a = w_anc / max(float(np.sum(w_anc)), 1e-12)
    A_anc = (phi_anc.T * w_a) @ phi_anc  # [129, 129]
    if w_shv is None:
        w_s = np.full(phi_shv.shape[0], 1.0 / max(phi_shv.shape[0], 1), dtype=np.float64)
    else:
        w_s = w_shv / max(float(np.sum(w_shv)), 1e-12)
    A_shv = (phi_shv.T * w_s) @ phi_shv  # [129, 129]

    M = A_anc + float(lam) * A_shv + float(reg) * np.eye(phi_anc.shape[1], dtype=np.float64)
    shave_delta = 1.0 - float(target_frac)
    t_fl = float(tau_floor)
    dtheta_by_row: Dict[int, np.ndarray] = {}
    stats: Dict[str, Any] = {"lam": float(lam), "reg": float(reg), "target_frac": float(target_frac), "tau_floor": t_fl, "rows": {}}
    for r in target_rows:
        j = int(r)
        g_j = float(ds.KP_POLICY[j] * ds.ACTION_SCALE_POLICY[j]) if j < 12 else float(ds.KD_POLICY[j] * ds.ACTION_SCALE_POLICY[j])
        if g_j <= 0.0:
            raise ValueError(f"Non-positive torque gain for policy joint {j}: {g_j}")
        if t_fl > 0.0:
            # Gravity-safe spike-only shaving: 0.0 target shift when |tau0| <= tau_floor!
            excess = np.sign(tau0_shv[:, j]) * np.maximum(0.0, np.abs(tau0_shv[:, j]) - t_fl)
            u_j = shave_delta * (excess / g_j)
        else:
            # Target tau_new = target_frac * tau0  =>  g_j * da = -(1 - target_frac) * tau0
            u_j = shave_delta * (tau0_shv[:, j] / g_j)  # [N_shv]
        rhs = -float(lam) * (phi_shv.T @ (w_s * u_j))
        dt = np.linalg.solve(M, rhs)
        dtheta_by_row[j] = dt

        da_anc = phi_anc @ dt
        da_shv = phi_shv @ dt
        tau_new = tau0_shv[:, j] + g_j * da_shv
        t2_0 = float(np.sum(w_s * (tau0_shv[:, j] ** 2)))
        t2_1 = float(np.sum(w_s * (tau_new ** 2)))
        stats["rows"][mrp.POLICY_JOINT_ORDER[j]] = {
            "anchor_rmse": float(np.sqrt(np.sum(w_a * (da_anc ** 2)))),
            "anchor_max_abs": float(np.max(np.abs(da_anc))),
            "shave_tau2_pred_delta_pct": 100.0 * (t2_1 - t2_0) / max(t2_0, 1e-12),
            "dtheta_norm": float(np.linalg.norm(dt)),
        }
    return dtheta_by_row, stats


def collect_anchor_and_shave_features(
    weights: Weights,
    sdk_dir: Path,
    include_sweep_x_shave: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Roll out base policy across full anchor suite + full 45s obs_track_official shave set."""
    assets = mrp.get_s10_asset_paths(sdk_dir)
    mrp._init_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))

    anc_h: List[np.ndarray] = []
    anc_w: List[np.ndarray] = []
    shv_h: List[np.ndarray] = []
    shv_tau0: List[np.ndarray] = []
    shv_w: List[np.ndarray] = []
    meta: Dict[str, Any] = {}

    def _add_anc(name: str, tr: Dict[str, Any]) -> None:
        anc_h.append(tr["h"])
        anc_w.append(tr["w"])
        meta[f"anc_{name}"] = {"rows": int(tr["h"].shape[0]), "max_x": round(tr["max_x"], 2), "fallen": tr["fallen"]}

    # 1. Zero standstill (high lock)
    _add_anc("zero", _rollout_episode(weights, "flat", (0.0, 0.0, 0.0), 6.0, settle_s=1.5, weight_active=8.0))

    # 2. All 6 +-0.05 low-speed axes (10x lock on first 1.0s startup ramp for DJ pk250 invariance!)
    for tag, cmd in (
        ("lx_p", (0.05, 0, 0)), ("lx_m", (-0.05, 0, 0)),
        ("ly_p", (0, 0.05, 0)), ("ly_m", (0, -0.05, 0)),
        ("lw_p", (0, 0, 0.05)), ("lw_m", (0, 0, -0.05)),
    ):
        _add_anc(tag, _rollout_episode(weights, "flat", cmd, 5.0, settle_s=1.5, weight_active=3.5, weight_startup=12.0, startup_steps=50))

    # 3. Representative STRICT Gate 6 stress states (high 15x lock so min_v>=0.033 never budges!)
    for tag, cmd, dr in (
        ("st05_x", (0.05, 0, 0), mrp.DRParams(stiction_nm=0.5)),
        ("st05_y", (0, 0.05, 0), mrp.DRParams(stiction_nm=0.5)),
        ("st05_w", (0, 0, 0.05), mrp.DRParams(stiction_nm=0.5)),
        ("harsh_y", (0, 0.05, 0), mrp.DRParams(friction=0.5, stiction_nm=0.3, payload_kg=3.0, torque_scale=0.88, action_delay_ms=15)),
        ("harsh_w", (0, 0, 0.05), mrp.DRParams(friction=0.5, stiction_nm=0.3, payload_kg=3.0, torque_scale=0.88, action_delay_ms=15)),
    ):
        _add_anc(tag, _rollout_episode(weights, "flat", cmd, 4.0, settle_s=1.5, dr=dr, weight_active=15.0))

    # 4. Nominal calibration & monotonicity points
    for tag, cmd in (
        ("nx05", (0.5, 0, 0)), ("nx10", (1.0, 0, 0)),
        ("ny04", (0, 0.4, 0)), ("nw05", (0, 0, 0.5)), ("nw06", (0, 0, 0.6)),
    ):
        _add_anc(tag, _rollout_episode(weights, "flat", cmd, 4.0, settle_s=1.5, weight_active=3.0))

    # 5. ALL 7 non-track obstacles (nominal x0=0 + +-0.008 jitter on hard steps/boxes to lock Win+Lin trajectories!)
    obs_jobs = [
        ("step08", "step_0.08", (1.5, 0, 0), 10.0, 0.0, 5.0),
        ("step12", "step_0.12", (1.5, 0, 0), 10.0, 0.0, 6.0),
        ("step12_p", "step_0.12", (1.5, 0, 0), 10.0, 0.008, 3.0),
        ("step12_m", "step_0.12", (1.5, 0, 0), 10.0, -0.008, 3.0),
        ("step16", "step_0.16", (1.5, 0, 0), 10.0, 0.0, 6.0),
        ("step16_p", "step_0.16", (1.5, 0, 0), 10.0, 0.008, 3.0),
        ("step16_m", "step_0.16", (1.5, 0, 0), 10.0, -0.008, 3.0),
        ("boxes15", "obs_boxes_12cm", (1.5, 0, 0), 10.0, 0.0, 7.0),
        ("boxes15_p", "obs_boxes_12cm", (1.5, 0, 0), 10.0, 0.008, 3.5),
        ("boxes15_m", "obs_boxes_12cm", (1.5, 0, 0), 10.0, -0.008, 3.5),
        ("boxes18", "obs_boxes_12cm", (1.8, 0, 0), 10.0, 0.0, 7.0),
        ("boxes18_p", "obs_boxes_12cm", (1.8, 0, 0), 10.0, 0.008, 3.5),
        ("boxes18_m", "obs_boxes_12cm", (1.8, 0, 0), 10.0, -0.008, 3.5),
        ("slope15", "slope_15", (1.0, 0, 0), 12.0, 0.0, 5.0),
        ("slope25", "slope_25", (1.0, 0, 0), 12.0, 0.0, 6.0),
    ]
    for tag, terr, cmd, dur, x0, wt in obs_jobs:
        _add_anc(tag, _rollout_episode(weights, terr, cmd, dur, settle_s=1.5, x0=x0, weight_active=wt))

    # 6. SAFE SHAVE SET: Full 45.0s obs_track_official (zero stall risk, ~1,938 Nm^2*s on fr_hipy + fr_knee!)
    tr_trk = _rollout_episode(weights, "track", (0.8, 0.0, 0.0), 45.0, settle_s=1.5, weight_active=1.0)
    shv_h.append(tr_trk["h"])
    shv_tau0.append(exact_pd_torque_policy_np(tr_trk["obs"], tr_trk["act"]))
    shv_w.append(np.ones(tr_trk["h"].shape[0], dtype=np.float64))
    meta["shv_track_base"] = {
        "rows": int(tr_trk["h"].shape[0]),
        "wp_idx": int(tr_trk["wp_idx"]),
        "fallen": tr_trk["fallen"],
        "total_sum_tau2": round(tr_trk["total_sum_tau2"], 1),
        "fr_hipy_s2": round(float(tr_trk["sum_tau2_policy"][4]), 1),
        "fr_knee_s2": round(float(tr_trk["sum_tau2_policy"][5]), 1),
    }

    if include_sweep_x_shave:
        for vx in (0.5, 0.75, 1.0):
            tr_sx = _rollout_episode(weights, "flat", (vx, 0.0, 0.0), 5.0, settle_s=1.5, weight_active=1.0)
            shv_h.append(tr_sx["h"])
            shv_tau0.append(exact_pd_torque_policy_np(tr_sx["obs"], tr_sx["act"]))
            shv_w.append(np.full(tr_sx["h"].shape[0], 0.35, dtype=np.float64))

    H_anc = np.concatenate(anc_h, axis=0)
    phi_anc = np.concatenate([H_anc, np.ones((H_anc.shape[0], 1), dtype=np.float64)], axis=1)
    w_anc = np.concatenate(anc_w, axis=0)

    H_shv = np.concatenate(shv_h, axis=0)
    phi_shv = np.concatenate([H_shv, np.ones((H_shv.shape[0], 1), dtype=np.float64)], axis=1)
    tau0_shv = np.concatenate(shv_tau0, axis=0)
    w_shv = np.concatenate(shv_w, axis=0)
    meta["shv_w_sum"] = float(np.sum(w_shv))
    return phi_anc, w_anc, phi_shv, tau0_shv, {"meta": meta, "w_shv": w_shv}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Closed-form 258-param frozen-trunk nullspace head polish (#506).")
    p.add_argument("--base-onnx", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sdk-deploy-dir", type=str, default=None)
    p.add_argument("--target-rows", type=str, default="4,5", help="Comma-separated POLICY_JOINT_ORDER indices (4=fr_hipy, 5=fr_knee).")
    p.add_argument("--lambdas", type=str, default="0.01,0.03,0.08,0.20,0.50,1.20")
    p.add_argument("--reg", type=float, default=1e-3)
    p.add_argument("--target-frac", type=float, default=0.85, help="Target fraction of baseline PD torque on shave set (0.85 = gentle -15% tau / -28% tau^2).")
    p.add_argument("--tau-floor", type=float, default=0.0, help="Gravity-safe torque floor (Nm): only shave spikes |tau0| > tau_floor (0 disables).")
    p.add_argument("--include-sweep-x", action="store_true")
    p.add_argument("--prefix", type=str, default="ns_r21")
    args = p.parse_args(argv)

    base_onnx = Path(args.base_onnx).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk_dir = mrp.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    target_rows = [int(x.strip()) for x in args.target_rows.split(",") if x.strip()]
    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]

    t0 = time.perf_counter()
    ws_base = _extract_onnx_weights_pure_np(base_onnx)
    print(f"[nullspace] Collecting exact 1000 Hz MuJoCo anchor + 45s obs_track features from {base_onnx.name}...", flush=True)
    phi_anc, w_anc, phi_shv, tau0_shv, extra = collect_anchor_and_shave_features(
        ws_base, sdk_dir, include_sweep_x_shave=args.include_sweep_x
    )
    w_shv = extra["w_shv"]
    base_trk = extra["meta"]["shv_track_base"]
    print(
        f"[nullspace] Collected anchor={phi_anc.shape[0]} rows, shave={phi_shv.shape[0]} rows in {time.perf_counter()-t0:.1f}s | "
        f"base track: wp={base_trk['wp_idx']} tot={base_trk['total_sum_tau2']} fr_hipy={base_trk['fr_hipy_s2']} fr_knee={base_trk['fr_knee_s2']}",
        flush=True,
    )

    results: List[Dict[str, Any]] = []
    for lam in lambdas:
        dtheta_by_row, qstats = solve_nullspace_qp(
            phi_anc, w_anc, phi_shv, tau0_shv, target_rows, lam=lam, reg=args.reg, w_shv=w_shv,
            target_frac=args.target_frac, tau_floor=args.tau_floor,
        )
        tag = f"{args.prefix}_lam{str(lam).replace('.', 'p')}"
        dst = out_dir / f"{tag}.onnx"
        exp_info = patch_onnx_head_rows(base_onnx, dst, target_rows, dtheta_by_row)

        # Closed-loop 1000 Hz MuJoCo verification on full 45s obs_track + boxes15 + boxes18 + step16!
        ws_new = _extract_onnx_weights_pure_np(dst)
        cl_trk = _rollout_episode(ws_new, "track", (0.8, 0.0, 0.0), 45.0, settle_s=1.5, collect_features=False)
        cl_b15 = _rollout_episode(ws_new, "obs_boxes_12cm", (1.5, 0.0, 0.0), 10.0, settle_s=1.5, collect_features=False)
        cl_b18 = _rollout_episode(ws_new, "obs_boxes_12cm", (1.8, 0.0, 0.0), 10.0, settle_s=1.5, collect_features=False)
        cl_s16 = _rollout_episode(ws_new, "step_0.16", (1.5, 0.0, 0.0), 10.0, settle_s=1.5, collect_features=False)

        d_hy = float(cl_trk["sum_tau2_policy"][4]) - float(base_trk["fr_hipy_s2"])
        d_kn = float(cl_trk["sum_tau2_policy"][5]) - float(base_trk["fr_knee_s2"])
        d_tot = float(cl_trk["total_sum_tau2"]) - float(base_trk["total_sum_tau2"])
        row_rec = {
            "tag": tag,
            "onnx": str(dst),
            "lam": lam,
            "qp_stats": qstats,
            "export": exp_info,
            "closed_loop": {
                "track_wp": int(cl_trk["wp_idx"]),
                "track_fallen": cl_trk["fallen"],
                "track_tot": round(cl_trk["total_sum_tau2"], 1),
                "track_d_tot": round(d_tot, 1),
                "track_d_fr_hipy": round(d_hy, 1),
                "track_d_fr_knee": round(d_kn, 1),
                "boxes15_x": round(cl_b15["max_x"], 2),
                "boxes18_x": round(cl_b18["max_x"], 2),
                "step16_x": round(cl_s16["max_x"], 2),
            },
        }
        results.append(row_rec)
        ar_hy = qstats["rows"]["fr_hipy_joint"]["anchor_rmse"]
        ar_kn = qstats["rows"]["fr_knee_joint"]["anchor_rmse"]
        print(
            f"  {tag:18s}: anc_rmse=({ar_hy:.4f},{ar_kn:.4f}) | track wp={cl_trk['wp_idx']} d_tot={d_tot:+7.1f} "
            f"d_fr_hy={d_hy:+6.1f} d_fr_kn={d_kn:+6.1f} | b15={cl_b15['max_x']:5.2f} b18={cl_b18['max_x']:5.2f} s16={cl_s16['max_x']:5.2f} "
            f"| ort_diff={exp_info['max_ort_np_diff']:.1e} untouched={exp_info['max_untouched_diff']:.1e}",
            flush=True,
        )

    summary_path = out_dir / f"{args.prefix}_summary.json"
    summary_path.write_text(json.dumps({"base_onnx": str(base_onnx), "target_rows": target_rows, "base_meta": extra["meta"], "candidates": results}, indent=2), encoding="utf-8")
    print(f"[nullspace] Done in {time.perf_counter()-t0:.1f}s -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

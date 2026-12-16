#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Closed-Loop Multi-Offset (1+lambda)-ES / Centered-Rank ARS Head Refiner for Lynx S10 (#544/#545/#546/#551).

Key algorithmic guarantees:
  1. Stage A1 (Fast Smooth Deterministic Guards): 0 falls, zero drift, exact DJ +-Yaw pk250,
     exact STRICT Gate 6 sentinels, step_0.12@0, step_0.16@0, slope_25@0.
  2. Exact 23/23 Official Active-23 Thermal Minimax at x0=0.0:
     Evaluates ALL 23 Active-23 scenarios (zero, low_x+-, sweep_x 0.03..1.00, sweep_y 0.40/0.50,
     sweep_yaw 0.50/0.60, and all 8 obstacles at x0=0.0), minimizing BOTH duration-normalized
     `max_j sum_tau2_delta_pct[j]` AND equal-weight `max_j rms_delta_pct[j]` plus `all_s2_pct`
     against official `factory_baseline.json` — zero proxy mismatch!
  3. Separate Smooth Multi-Offset Robustness Funnel (`x0 in {-0.005, 0.0, +0.005}` + CRN jitter)
     on `boxes_12cm_1.5/1.8` & `step_0.12/0.16`: rewards wide Win+Lin contact basins without
     polluting x0=0.0 thermal or trapping ES on discrete box cliffs.
  4. Centered-Rank Antithetic ARS (Salimans 2017) + Top-K Passing Centroid (`elite_mu`) +
     1-D `zero_cmd` standing-equilibrium orthogonal projection (`--zero-ortho`): completely
     immune to Stage-A1 failure cliffs while preserving zero-command stability at larger sigmas.
  5. Per-generation Official Full-81 Auto-Screening (`--screen-top-n`): screens the best passing
     *perturbed* candidates every generation via `eval/eval_s10_mujoco.py`, saving EVERY `8/8`
     winner to `es_best_8of8_gen*.onnx` and feeding true Full-81 winners back into elitist tracking.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import distill_s10_specialists as ds  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
import nullspace_head_polish as nhp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402

Weights = List[Tuple[np.ndarray, np.ndarray]]


def parse_subspace_rows(subspace: str) -> List[int]:
    if subspace == "fr":
        return [4, 5]
    if subspace == "legs":
        return list(range(12))
    if subspace == "all":
        return list(range(16))
    if subspace == "cmd_x_col":
        return [6]
    if subspace == "cmd_xw_col":
        return [6, 8]
    return [int(x.strip()) for x in subspace.split(",") if x.strip()]


def is_fc0_col_subspace(subspace: str) -> bool:
    return subspace in ("cmd_x_col", "cmd_xw_col")


def build_sigma_mask(
    target_rows: Sequence[int],
    fr_mult: float = 2.5,
    wheel_mult: float = 0.35,
    fc0_cols: bool = False,
) -> np.ndarray:
    """Per-parameter scale mask of shape (len(target_rows), 129 or 512)."""
    if fc0_cols:
        return np.ones((len(target_rows), 512), dtype=np.float64)
    mask = np.ones((len(target_rows), 129), dtype=np.float64)
    for idx, r in enumerate(target_rows):
        if r in (4, 5):  # fr_hipy, fr_knee
            mask[idx, :] = float(fr_mult)
        elif r >= 12:  # wheels
            mask[idx, :] = float(wheel_mult)
    return mask


def compute_centered_ranks(values: np.ndarray) -> np.ndarray:
    """Centered rank transform in [-0.5, +0.5] (Salimans et al. 2017) — immune to failure-cliff outliers."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return ranks / float(n - 1) - 0.5


def project_orthogonal_rows(mat: np.ndarray, unit_vec: Optional[np.ndarray]) -> np.ndarray:
    """Project each row of `mat` (R, 129) orthogonal to unit vector `unit_vec` (129,) to preserve standing equilibrium."""
    if unit_vec is None:
        return mat
    proj = (mat @ unit_vec)[:, None] * unit_vec[None, :]
    return mat - proj


def compute_zero_standing_feature_unit(base_weights: Weights, assets: Dict[str, Path]) -> np.ndarray:
    """Compute unit-norm mean augmented penultimate feature [h, 1] in R^129 during zero_cmd standing."""
    import mujoco

    mrp._init_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))
    model, data = mrp._apply_dr_to_flat_model(mujoco, mrp.DRParams())
    data.qpos[0:3] = [0.0, 0.0, mrp.SPAWN_BASE_Z]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT.copy()
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)
    z_cmd = np.zeros(3, dtype=np.float32)
    feats: List[np.ndarray] = []
    for t in range(150):  # 3.0s standing
        obs, _, _ = mrp._build_obs_57(mujoco, model, data, z_cmd, last_action)
        h, act = nhp.forward_penultimate_np(obs, base_weights)
        if t >= 75:  # after 1.5s settle
            feats.append(np.concatenate([h.astype(np.float64), [1.0]]))
        last_action = act.copy()
        tmp = act[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
        gp = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
        gv = np.where(mrp.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)
        for _ in range(mrp.POLICY_DECIMATION):
            data.ctrl[:] = mrp.KP_ROBOT * (gp - data.qpos[7:23]) + mrp.KD_ROBOT * (gv - data.qvel[6:22])
            mujoco.mj_step(model, data)
    v = np.mean(np.stack(feats, axis=0), axis=0)
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-12)


def _moving_avg(arr: np.ndarray, win: int) -> np.ndarray:
    if len(arr) < win:
        return arr.copy()
    c = np.cumsum(np.insert(arr, 0, 0.0))
    return (c[win:] - c[:-win]) / float(win)


def load_factory_refs(baseline_json: Optional[Path]) -> Dict[str, Any]:
    """Load exact Factory obstacle targets, durations, and 16-joint sum(tau^2) & rms^2 from factory_baseline.json."""
    refs: Dict[str, Any] = {
        "obs_req": {
            "obs_step_0.08m": (12.94, 0.657),
            "obs_step_0.12m": (10.14, 0.777),
            "obs_step_0.16m": (9.92, 0.737),
            "obs_boxes_12cm_1.5": (7.15, 0.495),
            "obs_boxes_12cm_1.8": (5.91, 0.502),
            "obs_slope_15deg": (11.82, 1.974),
            "obs_slope_25deg": (11.10, 2.956),
            "obs_track_official": (31.51, 0.885),
        },
        "track_wp_req": 5,
        "fac_s2_by_scen": {},
        "fac_rms2_by_scen": {},
        "fac_dur_by_scen": {},
    }
    if baseline_json is None or not baseline_json.is_file():
        return refs
    data = json.loads(baseline_json.read_text(encoding="utf-8"))
    for sc in data.get("scenarios", []):
        name = sc.get("name", "")
        if sc.get("group") == "obstacle":
            if name == "obs_track_official":
                mx = float(sc.get("track_progress_m") or sc.get("max_x_m") or 0.0)
                refs["track_wp_req"] = int(sc.get("waypoints_reached", 5))
            else:
                mx = float(sc.get("max_x_m", 0.0))
            mz = float(sc.get("max_z_m", 0.0))
            if mx > 0.0:
                refs["obs_req"][name] = (mx, mz)
        if "per_joint_sum_tau2" in sc:
            pj_s2 = sc["per_joint_sum_tau2"]
            refs["fac_s2_by_scen"][name] = np.array(
                [float(pj_s2[j]) for j in mrp.POLICY_JOINT_ORDER], dtype=np.float64
            )
            refs["fac_dur_by_scen"][name] = float(sc.get("duration_s", 10.0))
        if "per_joint_rms_nm" in sc:
            pj_rms = sc["per_joint_rms_nm"]
            rms_v = np.array([float(pj_rms[j]) for j in mrp.POLICY_JOINT_ORDER], dtype=np.float64)
            refs["fac_rms2_by_scen"][name] = rms_v * rms_v
    return refs


# =============================================================================
# SPAWNED MUJOCO WORKER (Pure NumPy + MuJoCo, Exact eval_s10_mujoco + DJ Parity)
# =============================================================================

_ES_STATE: Dict[str, Any] = {}


def _init_es_worker(
    s10_xml: str,
    track_xml: str,
    mesh_dir: str,
    base_weights: Weights,
    target_rows: List[int],
    fac_refs: Dict[str, Any],
    offsets: List[float],
    l2_anchor: float,
    fast_mode: bool,
) -> None:
    mrp._init_worker(s10_xml, track_xml, mesh_dir)
    _ES_STATE.clear()
    _ES_STATE["base_weights"] = base_weights
    _ES_STATE["target_rows"] = list(target_rows)
    _ES_STATE["fac_refs"] = fac_refs
    _ES_STATE["offsets"] = list(offsets)
    _ES_STATE["l2_anchor"] = float(l2_anchor)
    _ES_STATE["fast_mode"] = bool(fast_mode)


def _apply_delta_to_weights(base_weights: Weights, target_rows: Sequence[int], delta_mat: np.ndarray) -> Weights:
    if delta_mat.ndim == 2 and delta_mat.shape[1] == int(base_weights[0][0].shape[0]):
        # Input-layer column surgery (cmd_x_col=[6] or cmd_xw_col=[6,8]): 0.0e+00 change on ALL pure-Y & zero_cmd!
        w0, b0 = base_weights[0]
        w0_n = w0.copy().astype(np.float32)
        for idx, col in enumerate(target_rows):
            w0_n[:, int(col)] = (w0[:, int(col)].astype(np.float64) + delta_mat[idx, :]).astype(np.float32)
        return [(w0_n, b0)] + list(base_weights[1:])
    w3, b3 = base_weights[-1]
    w3_n = w3.copy().astype(np.float32)
    b3_n = b3.copy().astype(np.float32)
    for idx, r in enumerate(target_rows):
        w3_n[int(r), :] = (w3[int(r), :].astype(np.float64) + delta_mat[idx, :128]).astype(np.float32)
        b3_n[int(r)] = np.float32(float(b3[int(r)]) + float(delta_mat[idx, 128]))
    return base_weights[:-1] + [(w3_n, b3_n)]


def _export_delta_onnx(
    base_onnx: Path,
    out_onnx: Path,
    base_weights: Weights,
    target_rows: Sequence[int],
    delta_mat: np.ndarray,
) -> Dict[str, Any]:
    if delta_mat.ndim == 2 and delta_mat.shape[1] == int(base_weights[0][0].shape[0]):
        # Patch ONLY columns `target_rows` of W_0 in-place in raw ONNX float32 bytes (#829):
        # 100% crash-proof (no PyTorch 5e-5 ORT assert!), preserves exact graph/opset/784,849B size
        # and guarantees BIT-EXACT 0.0e+00 change on ALL pure-Y & zero_cmd scenarios!
        import onnxruntime as ort

        raw = base_onnx.read_bytes()
        w0, _ = base_weights[0]
        w0_f32 = np.ascontiguousarray(w0, dtype=np.float32)
        w0_n = w0_f32.copy()
        for idx, col in enumerate(target_rows):
            w0_n[:, int(col)] = (w0_f32[:, int(col)].astype(np.float64) + delta_mat[idx, :]).astype(np.float32)

        w0_old_b = w0_f32.tobytes()
        w0_old_bt = np.ascontiguousarray(w0_f32.T, dtype=np.float32).tobytes()
        if raw.count(w0_old_b) == 1:
            off = raw.find(w0_old_b)
            new_b = np.ascontiguousarray(w0_n, dtype=np.float32).tobytes()
        elif raw.count(w0_old_bt) == 1:
            off = raw.find(w0_old_bt)
            new_b = np.ascontiguousarray(w0_n.T, dtype=np.float32).tobytes()
        else:
            # Fallback to torch export if proto layout is compressed/external
            import es_gate9_specialist as esg9
            ws_n = _apply_delta_to_weights(base_weights, target_rows, delta_mat)
            return esg9._export_weights_to_onnx(ws_n, out_onnx, 0, {"mode": "fc0_cols", "cols": list(target_rows)})

        buf = bytearray(raw)
        buf[off : off + len(new_b)] = new_b
        out_onnx.parent.mkdir(parents=True, exist_ok=True)
        out_onnx.write_bytes(bytes(buf))

        # Verify bit-exact 0.0e+00 pure-Y invariance in ONNX Runtime!
        sess_b = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
        sess_n = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        in_n, out_n = sess_n.get_inputs()[0].name, sess_n.get_outputs()[0].name
        rng = np.random.default_rng(777)
        x_py = rng.normal(0.0, 0.4, size=(16, 57)).astype(np.float32)
        for col in target_rows:
            x_py[:, int(col)] = 0.0
        max_py_diff = max(
            float(np.max(np.abs(sess_n.run([out_n], {in_n: x_py[i:i + 1]})[0] - sess_b.run([out_n], {in_n: x_py[i:i + 1]})[0])))
            for i in range(len(x_py))
        )
        if max_py_diff != 0.0:
            raise RuntimeError(f"fc0_cols patch altered zeroed-column output on {out_onnx}: {max_py_diff:.3e}")
        return {"file": str(out_onnx), "size_bytes": out_onnx.stat().st_size, "max_pure_y_diff": max_py_diff}
    d_map = {r: delta_mat[idx] for idx, r in enumerate(target_rows)}
    return nhp.patch_onnx_head_rows(base_onnx, out_onnx, target_rows, d_map)


def _sim_scenario(
    weights: Weights,
    terrain: str,
    cmd: Tuple[float, float, float],
    duration_s: float,
    settle_s: float = 2.0,
    x0: float = 0.0,
    dr: Optional[mrp.DRParams] = None,
    ss_start_s: float = 2.0,
    track_pk250: bool = False,
) -> Dict[str, Any]:
    """Exact 1000 Hz MuJoCo rollout matching eval_s10_mujoco.py & eval_dynamic_joystick.py."""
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
    track_seg_lengths = None
    if terrain == "track":
        waypoints = mrp._extract_track_waypoints(mujoco, model, data)
        if len(waypoints) >= 2:
            track_seg_lengths = np.linalg.norm(np.diff(waypoints[:, :2], axis=0), axis=1)

    settle_pol = int(round(settle_s / mrp.POLICY_DT))
    active_pol = int(round(duration_s / mrp.POLICY_DT))
    ss_pol = int(round(ss_start_s / mrp.POLICY_DT))
    delay_steps = int(dr_p.action_delay_ms)
    goal_pos = mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    delay_buf: deque = deque((goal_pos.copy(), goal_vel.copy()) for _ in range(delay_steps))
    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)

    wp_idx = 0
    max_x = float(data.qpos[0])
    max_z = float(data.qpos[2])
    fallen = False
    sum_tau2_robot = np.zeros(16, dtype=np.float64)
    active_sim_steps = 0
    cmd_arr = np.array(cmd, dtype=np.float32)
    z_cmd = np.zeros(3, dtype=np.float32)

    pos_settle = None
    yaw_settle = 0.0
    max_dyaw = 0.0
    ss_v_sum = np.zeros(3, dtype=np.float64)
    ss_n = 0
    n_active_sim = active_pol * mrp.POLICY_DECIMATION
    wz_trace = np.zeros(min(2000, n_active_sim), dtype=np.float64) if track_pk250 else None

    for t in range(settle_pol + active_pol):
        active = t >= settle_pol
        if active and pos_settle is None:
            pos_settle = data.qpos[0:2].copy()
            R0 = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
            yaw_settle = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
        if not active:
            c = z_cmd
        elif waypoints is not None:
            c, wp_idx = ds._track_cmd(mujoco, model, data, waypoints, wp_idx)
        else:
            c = cmd_arr

        obs, _, _ = mrp._build_obs_57(mujoco, model, data, c, last_action)
        act = mrp.mlp_forward_np(obs, weights)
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
                af = data.actuator_force
                sum_tau2_robot += (af * af) * mrp.DT
                if wz_trace is not None and active_sim_steps < len(wz_trace):
                    wz_trace[active_sim_steps] = float(data.qvel[5])
                active_sim_steps += 1

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            fallen = True
            break
        R = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
        if active:
            max_x = max(max_x, float(data.qpos[0]))
            max_z = max(max_z, float(data.qpos[2]))
            yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            dyaw = abs((yaw - yaw_settle + math.pi) % (2.0 * math.pi) - math.pi)
            max_dyaw = max(max_dyaw, math.degrees(dyaw))
            if (t - settle_pol) >= ss_pol:
                vb = R.T @ data.qvel[0:3]
                ss_v_sum += np.array([vb[0], vb[1], data.qvel[5]])
                ss_n += 1
        if float(R[2, 2]) < 0.42 or (terrain == "flat" and float(data.qpos[2]) < 0.16):
            fallen = True
            break

    # Exact projected track progress matching eval_s10_mujoco.py
    progress_m = 0.0
    if terrain == "track" and waypoints is not None and track_seg_lengths is not None:
        completed = float(track_seg_lengths[: max(0, wp_idx - 1)].sum()) if wp_idx > 1 else 0.0
        if 1 <= wp_idx < len(waypoints):
            prev_wp = waypoints[wp_idx - 1, :2]
            next_wp = waypoints[wp_idx, :2]
            seg = next_wp - prev_wp
            seg_len = float(np.linalg.norm(seg))
            if seg_len > 1e-6:
                proj = float(np.dot(data.qpos[0:2] - prev_wp, seg) / seg_len)
                completed += max(0.0, min(seg_len, proj))
        progress_m = completed

    # Exact eval_dynamic_joystick.py 250ms moving-average peak over s0..s1.5 + s0/s1 means
    pk250 = 0.0
    s0_w = 0.0
    s1_w = 0.0
    if wz_trace is not None and active_sim_steps > 0:
        n_w = min(active_sim_steps, len(wz_trace))
        win_1500 = wz_trace[: min(1500, n_w)]
        pk250 = float(np.max(np.abs(_moving_avg(win_1500, 250)))) if len(win_1500) > 0 else 0.0
        if n_w >= 1000:
            s0_w = float(np.mean(wz_trace[:1000]))
        if n_w >= 2000:
            s1_w = float(np.mean(wz_trace[1000:2000]))

    ss_v = ss_v_sum / max(ss_n, 1)
    drift_m = float(np.linalg.norm(data.qpos[0:2] - pos_settle)) if pos_settle is not None else 9.9
    dur_actual = max(active_sim_steps * mrp.DT, mrp.DT)
    s2_policy = sum_tau2_robot[mrp.ROBOT2POLICY_IDX]
    return {
        "fallen": fallen,
        "max_x": max_x,
        "max_z": max_z,
        "progress_m": progress_m,
        "wp_idx": wp_idx,
        "drift_m": drift_m,
        "max_dyaw_deg": max_dyaw,
        "ss_v": ss_v,
        "pk250": pk250,
        "s0_w": s0_w,
        "s1_w": s1_w,
        "dur_s": dur_actual,
        "s2_policy": s2_policy,
        "rms2_policy": s2_policy / dur_actual,
    }


def _fail_dict(cand_id: int, fitness: float, fail: str, pk250: float = 1.0, min_sv: float = 0.0, obs_rate: float = 0.0) -> Dict[str, Any]:
    return {
        "id": cand_id,
        "fitness": float(fitness),
        "stage_a_pass": False,
        "worst_s2_pct": 999.0,
        "worst_rms_pct": 999.0,
        "worst_joint": "?",
        "all_s2_pct": 999.0,
        "pk250_max": float(pk250),
        "min_stress_v": float(min_sv),
        "obs_pass_rate": float(obs_rate),
        "boxes_pass_rate": 0.0,
        "x0_boxes_ok": False,
        "fail": fail,
    }


def _eval_candidate_worker(args: Tuple[int, np.ndarray, float]) -> Dict[str, Any]:
    """Two-stage closed-loop evaluator:
      Stage A1: Smooth deterministic guards (zero, DJ +-Yaw pk250, STRICT G6, step12@0, step16@0, slope25@0).
      Stage B : Exact 23/23 Active-23 thermal minimax at x0=0.0 + separate smooth multi-offset robustness
                funnel across `offsets` on boxes15/18 & step12/16!
    """
    cand_id, delta_mat, crn_jitter = args
    ws = _apply_delta_to_weights(_ES_STATE["base_weights"], _ES_STATE["target_rows"], delta_mat)
    fac_refs = _ES_STATE["fac_refs"]
    obs_req = fac_refs["obs_req"]
    fac_s2 = fac_refs["fac_s2_by_scen"]
    fac_rms2 = fac_refs["fac_rms2_by_scen"]
    fac_dur = fac_refs["fac_dur_by_scen"]
    offsets = _ES_STATE["offsets"]
    l2_anchor = _ES_STATE["l2_anchor"]
    fast_mode = _ES_STATE["fast_mode"]

    cand_s2: Dict[str, Tuple[np.ndarray, float]] = {}
    cand_rms2: Dict[str, np.ndarray] = {}

    # -------------------------------------------------------------------------
    # STAGE A1: Fast Smooth Deterministic Guards (zero, DJ pk250, STRICT G6, step12/16, slope25)
    # -------------------------------------------------------------------------
    is_xw_cols = (delta_mat.ndim == 2 and delta_mat.shape[1] == int(ws[0][0].shape[0]))
    r_z = _sim_scenario(ws, "flat", (0.0, 0.0, 0.0), 3.0 if fast_mode else 6.0, settle_s=2.0)
    cand_s2["zero_cmd"] = (r_z["s2_policy"], r_z["dur_s"])
    cand_rms2["zero_cmd"] = r_z["rms2_policy"]
    zero_lim = 0.0096 if is_xw_cols else 0.0088
    if not fast_mode and (r_z["fallen"] or r_z["drift_m"] > zero_lim or r_z["max_dyaw_deg"] > 2.85):
        return _fail_dict(cand_id, -3000.0 - 20000.0 * max(0.0, r_z["drift_m"] - 0.008), f"zero:{r_z['drift_m']:.4f}m")

    # Exact eval_dynamic_joystick.py +-Yaw startup pk250 & s0/s1 check (settle_s=2.0!)
    dur_yaw = 2.5 if fast_mode else 4.5
    r_yp = _sim_scenario(ws, "flat", (0.0, 0.0, 0.05), dur_yaw, settle_s=2.0, track_pk250=True)
    r_ym = _sim_scenario(ws, "flat", (0.0, 0.0, -0.05), dur_yaw, settle_s=2.0, track_pk250=True)
    pk250_max = max(r_yp["pk250"], r_ym["pk250"])
    s01_max = max(abs(r_yp["s0_w"]), abs(r_yp["s1_w"]), abs(r_ym["s0_w"]), abs(r_ym["s1_w"]))
    if not fast_mode and (r_yp["fallen"] or r_ym["fallen"] or pk250_max > 0.0845 or s01_max > 0.073 or r_yp["ss_v"][2] < 0.039 or r_ym["ss_v"][2] > -0.039):
        pen_y = 8000.0 * max(0.0, pk250_max - 0.082) + 4000.0 * max(0.0, s01_max - 0.070) + 4000.0 * (max(0.0, 0.040 - r_yp["ss_v"][2]) + max(0.0, r_ym["ss_v"][2] + 0.040))
        return _fail_dict(cand_id, -2500.0 - pen_y, f"dj_yaw:pk={pk250_max:.4f},s01={s01_max:.4f}", pk250=pk250_max)

    # Exact Official STRICT Gate 6 stress sentinels (matching eval_s10_mujoco.py lines 821-830!)
    min_stress_v = 1.0
    if not fast_mode:
        st_dr = mrp.DRParams(stiction_nm=0.50)
        harsh_dr = mrp.DRParams(friction=0.8, stiction_nm=0.30, payload_kg=3.0, torque_scale=0.90, action_delay_ms=20)
        tq_dr = mrp.DRParams(torque_scale=0.85)
        pl_dr = mrp.DRParams(payload_kg=5.0)
        fr04_dr = mrp.DRParams(friction=0.40)
        g6_checks = [
            ("st_x", (0.05, 0, 0), 0, st_dr), ("st_w", (0, 0, 0.05), 2, st_dr),
            ("hr_x", (0.05, 0, 0), 0, harsh_dr), ("hr_w", (0, 0, 0.05), 2, harsh_dr),
            ("pl_x", (0.05, 0, 0), 0, pl_dr), ("fr04_w", (0, 0, 0.05), 2, fr04_dr),
            ("tq_w", (0, 0, 0.05), 2, tq_dr),
        ]
        if not is_xw_cols:
            # Skip ax==1 (pure-Y) sentinels in cmd_xw_col mode since W_0[:, [6,8]] leaves pure-Y bit-exact unchanged!
            g6_checks.extend([
                ("st_y", (0, 0.05, 0), 1, st_dr),
                ("hr_y", (0, 0.05, 0), 1, harsh_dr),
                ("tq_y", (0, 0.05, 0), 1, tq_dr),
            ])
        for tag, cmd, ax, dr in g6_checks:
            # Exact official 8.0s duration on tq_w & fr04_w (#829: prevents 4s=0.0356 vs 8s=0.0305 mismatch!)
            dur_g6 = 8.0 if tag in ("tq_w", "fr04_w") else 5.0
            v_req = 0.0332 if tag in ("tq_w", "fr04_w") else 0.0325
            rs = _sim_scenario(ws, "flat", cmd, dur_g6, settle_s=1.5, dr=dr)
            v = float(rs["ss_v"][ax])
            min_stress_v = min(min_stress_v, v)
            if rs["fallen"] or v < v_req or (ax == 1 and rs["max_dyaw_deg"] > 7.0):
                return _fail_dict(cand_id, -2000.0 - 8000.0 * max(0.0, v_req + 0.001 - v), f"g6_{tag}:{v:.4f}", pk250=pk250_max, min_sv=min_stress_v)

    # Smooth hard deterministic obstacles at x0=0.0 (step_0.12, step_0.16, slope_25)
    if not fast_mode:
        for name, terr, cmd, dur in (
            ("obs_step_0.12m", "step_0.12", (1.5, 0.0, 0.0), 10.0),
            ("obs_step_0.16m", "step_0.16", (1.5, 0.0, 0.0), 10.0),
            ("obs_slope_25deg", "slope_25", (1.0, 0.0, 0.0), 12.0),
        ):
            r = _sim_scenario(ws, terr, cmd, dur, settle_s=1.5, x0=0.0)
            cand_s2[name] = (r["s2_policy"], r["dur_s"])
            cand_rms2[name] = r["rms2_policy"]
            req_x, req_z = obs_req[name]
            xr, zr = r["max_x"] / max(req_x, 1e-3), r["max_z"] / max(req_z, 1e-3)
            if r["fallen"] or xr < 0.955 or zr < 0.955:
                return _fail_dict(cand_id, -1600.0 - 400.0 * max(0.0, 0.96 - min(xr, zr)), f"{name}:x={xr:.3f},z={zr:.3f}", pk250=pk250_max, min_sv=min_stress_v)

    # -------------------------------------------------------------------------
    # STAGE B: Exact x0=0.0 Active-23 Thermal + Separate Multi-Offset Funnel
    # -------------------------------------------------------------------------
    non_zero_offs = [o for o in offsets if o != 0.0]
    obs_pass_hits = 0
    obs_total_checks = 0
    boxes_pass_hits = 0
    boxes_total_checks = 0
    obs_clearance_sum = 0.0
    x0_boxes_pen = 0.0
    x0_boxes_ok = True

    # (a) Boxes 1.5 & 1.8: strictly use x0=0.0 for Active-23 thermal parity (#551), and ALL offsets for robustness!
    boxes_specs = [("obs_boxes_12cm_1.5", "obs_boxes_12cm", (1.5, 0.0, 0.0), 3.0 if fast_mode else 10.0)]
    if not fast_mode:
        boxes_specs.append(("obs_boxes_12cm_1.8", "obs_boxes_12cm", (1.8, 0.0, 0.0), 10.0))

    for name, terr, cmd, dur in boxes_specs:
        req_x, req_z = obs_req[name]
        for base_off in offsets:
            x0 = base_off + (crn_jitter if base_off != 0.0 else 0.0)
            r = _sim_scenario(ws, terr, cmd, dur, settle_s=1.5, x0=x0)
            if base_off == 0.0:
                cand_s2[name] = (r["s2_policy"], r["dur_s"])
                cand_rms2[name] = r["rms2_policy"]
            if r["fallen"]:
                return _fail_dict(cand_id, -1400.0, f"{name}@{base_off:+.3f}:fall", pk250=pk250_max, min_sv=min_stress_v)
            xr = r["max_x"] / max(req_x, 1e-3)
            zr = r["max_z"] / max(req_z, 1e-3)
            ok = (xr >= 0.96) and (zr >= 0.955)
            if base_off == 0.0 and not fast_mode and not ok:
                x0_boxes_ok = False
                x0_boxes_pen += 60.0 * max(0.0, 0.97 - xr) + 50.0 * max(0.0, 0.96 - zr)
            obs_pass_hits += int(ok)
            obs_total_checks += 1
            boxes_pass_hits += int(ok)
            boxes_total_checks += 1
            obs_clearance_sum += min(xr, 1.15) * 0.65 + min(zr, 1.05) * 0.35

    # (b) Off-zero offsets on step_0.12 & step_0.16 (x0=0.0 already passed Stage A1)
    if not fast_mode:
        for name, terr, cmd, dur in (
            ("obs_step_0.12m", "step_0.12", (1.5, 0.0, 0.0), 10.0),
            ("obs_step_0.16m", "step_0.16", (1.5, 0.0, 0.0), 10.0),
        ):
            req_x, req_z = obs_req[name]
            obs_pass_hits += 1
            obs_total_checks += 1
            obs_clearance_sum += 1.0
            for base_off in non_zero_offs:
                x0 = base_off + crn_jitter
                r = _sim_scenario(ws, terr, cmd, dur, settle_s=1.5, x0=x0)
                if r["fallen"]:
                    return _fail_dict(cand_id, -1350.0, f"{name}@{base_off:+.3f}:fall", pk250=pk250_max, min_sv=min_stress_v)
                xr = r["max_x"] / max(req_x, 1e-3)
                zr = r["max_z"] / max(req_z, 1e-3)
                ok = (xr >= 0.955) and (zr >= 0.955)
                obs_pass_hits += int(ok)
                obs_total_checks += 1
                obs_clearance_sum += min(xr, 1.15) * 0.65 + min(zr, 1.05) * 0.35

    obs_pass_rate = obs_pass_hits / max(obs_total_checks, 1)
    boxes_pass_rate = boxes_pass_hits / max(boxes_total_checks, 1)
    mean_obs_clear = obs_clearance_sum / max(obs_total_checks, 1)

    # (c) Full 45s obs_track_official + step_0.08 + slope_15 + ALL remaining Active-23 flat scenarios (23/23 exact!)
    r_trk = _sim_scenario(ws, "track", (0.8, 0.0, 0.0), 4.0 if fast_mode else 45.0, settle_s=1.5)
    cand_s2["obs_track_official"] = (r_trk["s2_policy"], r_trk["dur_s"])
    cand_rms2["obs_track_official"] = r_trk["rms2_policy"]
    if not fast_mode:
        wp_req = int(fac_refs.get("track_wp_req", 5))
        if r_trk["fallen"] or r_trk["wp_idx"] < wp_req or r_trk["progress_m"] < 0.955 * obs_req["obs_track_official"][0]:
            return _fail_dict(cand_id, -1100.0, f"track:wp={r_trk['wp_idx']}/{wp_req},p={r_trk['progress_m']:.1f}", pk250=pk250_max, min_sv=min_stress_v, obs_rate=obs_pass_rate)

        r_s08 = _sim_scenario(ws, "step_0.08", (1.5, 0.0, 0.0), 10.0, settle_s=1.5)
        r_s15 = _sim_scenario(ws, "slope_15", (1.0, 0.0, 0.0), 12.0, settle_s=1.5)
        cand_s2["obs_step_0.08m"] = (r_s08["s2_policy"], r_s08["dur_s"])
        cand_rms2["obs_step_0.08m"] = r_s08["rms2_policy"]
        cand_s2["obs_slope_15deg"] = (r_s15["s2_policy"], r_s15["dur_s"])
        cand_rms2["obs_slope_15deg"] = r_s15["rms2_policy"]
        xr08 = r_s08["max_x"] / obs_req["obs_step_0.08m"][0]
        xr15 = r_s15["max_x"] / obs_req["obs_slope_15deg"][0]
        if r_s08["fallen"] or r_s15["fallen"] or xr08 < 0.955 or xr15 < 0.955:
            return _fail_dict(cand_id, -1000.0, f"s08={xr08:.3f},s15={xr15:.3f}", pk250=pk250_max, min_sv=min_stress_v, obs_rate=obs_pass_rate)

        # Low X & Y (+ reuse low_x_p005 identically for sweep_x_0.05 to match all 23 Active-23!)
        r_lxp = _sim_scenario(ws, "flat", (0.05, 0, 0), 4.0, settle_s=2.0)
        r_lxm = _sim_scenario(ws, "flat", (-0.05, 0, 0), 4.0, settle_s=2.0)
        cand_s2["low_x_p005"] = (r_lxp["s2_policy"], r_lxp["dur_s"])
        cand_rms2["low_x_p005"] = r_lxp["rms2_policy"]
        cand_s2["sweep_x_0.05"] = (r_lxp["s2_policy"], r_lxp["dur_s"])
        cand_rms2["sweep_x_0.05"] = r_lxp["rms2_policy"]
        cand_s2["low_x_m005"] = (r_lxm["s2_policy"], r_lxm["dur_s"])
        cand_rms2["low_x_m005"] = r_lxm["rms2_policy"]
        if is_xw_cols:
            if r_lxp["ss_v"][0] < 0.040 or r_lxm["ss_v"][0] > -0.040:
                return _fail_dict(cand_id, -900.0, "low_x_guard", pk250=pk250_max, min_sv=min_stress_v, obs_rate=obs_pass_rate)
        else:
            r_lyp = _sim_scenario(ws, "flat", (0, 0.05, 0), 4.0, settle_s=2.0)
            r_lym = _sim_scenario(ws, "flat", (0, -0.05, 0), 4.0, settle_s=2.0)
            if (r_lxp["ss_v"][0] < 0.040 or r_lxm["ss_v"][0] > -0.040 or
                    r_lyp["ss_v"][1] < 0.039 or r_lym["ss_v"][1] > -0.039 or
                    max(r_lyp["max_dyaw_deg"], r_lym["max_dyaw_deg"]) > 4.2):
                return _fail_dict(cand_id, -900.0, "low_xy_guard", pk250=pk250_max, min_sv=min_stress_v, obs_rate=obs_pass_rate)

        # Complete remaining 11 Active-23 sweeps (sweep_x 0.03,0.07,0.10,0.15,0.25,0.50,1.00; sweep_y 0.40,0.50; sweep_yaw 0.50,0.60)
        for sname, cmd, ax, lo, hi, dur_s in (
            ("sweep_x_0.03", (0.03, 0, 0), 0, 0.018, 0.046, 3.5),
            ("sweep_x_0.07", (0.07, 0, 0), 0, 0.052, 0.088, 3.5),
            ("sweep_x_0.10", (0.10, 0, 0), 0, 0.075, 0.125, 3.5),
            ("sweep_x_0.15", (0.15, 0, 0), 0, 0.115, 0.185, 3.5),
            ("sweep_x_0.25", (0.25, 0, 0), 0, 0.200, 0.300, 3.5),
            ("sweep_x_0.50", (0.50, 0, 0), 0, 0.453, 0.545, 4.0),
            ("sweep_x_1.00", (1.00, 0, 0), 0, 0.905, 1.095, 4.0),
            ("sweep_y_0.40", (0, 0.40, 0), 1, 0.362, 0.438, 4.0),
            ("sweep_y_0.50", (0, 0.50, 0), 1, 0.430, 0.560, 4.0),
            ("sweep_yaw_0.50", (0, 0, 0.50), 2, 0.360, 0.545, 4.0),
            ("sweep_yaw_0.60", (0, 0, 0.60), 2, 0.430, 0.655, 4.0),
        ):
            rn = _sim_scenario(ws, "flat", cmd, dur_s, settle_s=2.0)
            cand_s2[sname] = (rn["s2_policy"], rn["dur_s"])
            cand_rms2[sname] = rn["rms2_policy"]
            if rn["fallen"] or not (lo <= float(rn["ss_v"][ax]) <= hi):
                v_cur = float(rn["ss_v"][ax])
                v_miss = max(0.0, lo - v_cur) + max(0.0, v_cur - hi)
                return _fail_dict(cand_id, -850.0 - 2500.0 * v_miss, f"nom_{sname}:{v_cur:.3f}", pk250=pk250_max, min_sv=min_stress_v, obs_rate=obs_pass_rate)

    # Exact 23/23 Active-23 minimax: BOTH duration-normalized sum(tau^2) AND equal-weight RMS!
    c_s2_tot = np.zeros(16, dtype=np.float64)
    f_s2_tot = np.zeros(16, dtype=np.float64)
    c_rms2_sum = np.zeros(16, dtype=np.float64)
    f_rms2_sum = np.zeros(16, dtype=np.float64)
    matched = 0
    matched_rms = 0
    for sname, (c_vec, c_dur) in cand_s2.items():
        if sname in fac_s2:
            scale = float(fac_dur.get(sname, c_dur)) / max(c_dur, 1e-3)
            c_s2_tot += c_vec * scale
            f_s2_tot += fac_s2[sname]
            matched += 1
        if sname in fac_rms2 and sname in cand_rms2:
            c_rms2_sum += cand_rms2[sname]
            f_rms2_sum += fac_rms2[sname]
            matched_rms += 1

    if matched > 0 and float(np.sum(f_s2_tot)) > 1.0:
        per_j_s2_pct = 100.0 * (c_s2_tot - f_s2_tot) / np.maximum(f_s2_tot, 1.0)
        worst_j_idx = int(np.argmax(per_j_s2_pct))
        worst_s2_pct = float(per_j_s2_pct[worst_j_idx])
        worst_j_name = mrp.POLICY_JOINT_ORDER[worst_j_idx]
        all_s2_pct = 100.0 * (float(np.sum(c_s2_tot)) - float(np.sum(f_s2_tot))) / float(np.sum(f_s2_tot))
        hot_s2_excess = float(np.sum(np.maximum(0.0, per_j_s2_pct + 3.5)))
    else:
        worst_s2_pct = float(np.max(c_s2_tot)) * 1e-3
        worst_j_name = "raw"
        all_s2_pct = float(np.sum(c_s2_tot)) * 1e-4
        hot_s2_excess = max(0.0, worst_s2_pct)

    if matched_rms > 0 and float(np.sum(f_rms2_sum)) > 1e-3:
        c_rms = np.sqrt(np.maximum(c_rms2_sum / matched_rms, 1e-12))
        f_rms = np.sqrt(np.maximum(f_rms2_sum / matched_rms, 1e-12))
        per_j_rms_pct = 100.0 * (c_rms - f_rms) / np.maximum(f_rms, 1e-6)
        worst_rms_pct = float(np.max(per_j_rms_pct))
        hot_rms_excess = float(np.sum(np.maximum(0.0, per_j_rms_pct + 2.0)))
    else:
        worst_rms_pct = 0.5 * worst_s2_pct
        hot_rms_excess = 0.0

    # Smooth thermal-first Pareto objective (#551/#558: strong RMS + s2 leverage so fr_knee RMS drives <= -3.5%!)
    l2_pen = l2_anchor * float(np.sum(delta_mat * delta_mat))
    fitness = (
        -25.0 * worst_s2_pct
        - 45.0 * worst_rms_pct
        - 4.5 * hot_s2_excess
        - 7.0 * hot_rms_excess
        - 3.0 * all_s2_pct
        - x0_boxes_pen
        + 24.0 * boxes_pass_rate
        + 18.0 * obs_pass_rate
        + 35.0 * mean_obs_clear
        - 250.0 * max(0.0, pk250_max - 0.078)
        - 600.0 * max(0.0, pk250_max - 0.082)
        - 220.0 * max(0.0, 0.0335 - min_stress_v)
        - l2_pen
    )
    return {
        "id": cand_id,
        "fitness": float(fitness),
        "stage_a_pass": True,
        "worst_s2_pct": worst_s2_pct,
        "worst_rms_pct": worst_rms_pct,
        "worst_joint": worst_j_name,
        "all_s2_pct": all_s2_pct,
        "pk250_max": pk250_max,
        "min_stress_v": min_stress_v,
        "obs_pass_rate": obs_pass_rate,
        "boxes_pass_rate": boxes_pass_rate,
        "x0_boxes_ok": x0_boxes_ok,
        "fail": "",
    }


def _build_full81_cmd(
    eval_script: Path,
    onnx_path: Path,
    baseline_json: Path,
    sdk_dir: Path,
    out_prefix: Path,
    workers: int,
) -> List[str]:
    return [
        sys.executable, "-u", str(eval_script),
        "--policy", str(onnx_path),
        "--baseline", str(baseline_json),
        "--sdk-deploy-dir", str(sdk_dir),
        "--out-json", f"{out_prefix}.json",
        "--out-md", f"{out_prefix}.md",
        "--workers", str(workers),
    ]


def _run_official_full81(
    eval_script: Path,
    onnx_path: Path,
    baseline_json: Path,
    sdk_dir: Path,
    out_prefix: Path,
    workers: int,
) -> Optional[Dict[str, Any]]:
    cmd = _build_full81_cmd(eval_script, onnx_path, baseline_json, sdk_dir, out_prefix, workers)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    jp = Path(f"{out_prefix}.json")
    if proc.returncode != 0 or not jp.is_file():
        print(f"  [es-eval-warn] Full-81 rc={proc.returncode}: {proc.stderr[-300:]}", flush=True)
        return None
    rep = json.loads(jp.read_text(encoding="utf-8"))
    gates = rep.get("comparison", {}).get("gates", {})
    n_pass = sum(1 for g in gates.values() if g.get("pass"))
    th = gates.get("thermal_like_for_like", {})
    g6 = gates.get("sim2real_stress_suite", {})
    obs_g = gates.get("obstacles_all_terrains", {})
    obs_p = sum(1 for tv in obs_g.get("terrains", {}).values() if tv.get("pass"))
    return {
        "gates_passed": n_pass,
        "gates_total": len(gates),
        "all39_pct": float(th.get("total_39_sum_tau2_delta_pct", 99.0)),
        "act23_hot": len(th.get("active_hotter_joints", th.get("active_hotter_sum_tau2_joints", []))),
        "act23_worst_j": str(th.get("active_worst_sum_tau2_joint", "?")),
        "act23_worst_pct": float(th.get("active_worst_sum_tau2_delta_pct", 99.0)),
        "act23_worst_rms_j": str(th.get("active_worst_rms_joint", "?")),
        "act23_worst_rms_pct": float(th.get("active_worst_rms_delta_pct", 99.0)),
        "g6_pass": bool(g6.get("pass", False)),
        "g6_min_v": float(g6.get("min_actual_across_all_stress", 0.0)),
        "obs_pass": obs_p,
        "failed_gates": [k for k, v in gates.items() if not v.get("pass")],
    }


def _full81_rank_score(f81: Dict[str, Any]) -> float:
    """Scalar score for comparing real Official Full-81 evaluations (8/8 dominates, then deepest negative worst_s2/rms)."""
    gate_bonus = 1000.0 if f81["gates_passed"] == f81["gates_total"] else 100.0 * f81["gates_passed"]
    return gate_bonus - 20.0 * f81["act23_worst_pct"] - 15.0 * f81["act23_worst_rms_pct"] - 2.0 * f81["all39_pct"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Closed-loop multi-offset Centered-Rank ARS / (1+lambda)-ES head refiner (#544/#551).")
    p.add_argument("--base-onnx", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sdk-deploy-dir", type=str, default=None)
    p.add_argument("--baseline-json", type=str, default=None)
    p.add_argument("--eval-script", type=str, default=None)
    p.add_argument("--subspace", type=str, default="fr", help="Subspace: fc3 rows ('fr','legs','all',comma idx) OR zero-Y-regression fc0 cols ('cmd_x_col','cmd_xw_col').")
    p.add_argument("--fr-sigma-mult", type=float, default=1.0)
    p.add_argument("--wheel-sigma-mult", type=float, default=0.35)
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--pop-pairs", type=int, default=22, help="Antithetic +-eps pairs per generation (44 perturbed + mean = 45).")
    p.add_argument("--top-k", type=int, default=8, help="Top-K passing candidates for elite centroid.")
    p.add_argument("--sigma", type=float, default=0.0005)
    p.add_argument("--sigma-min", type=float, default=0.00005)
    p.add_argument("--sigma-max", type=float, default=0.0030)
    p.add_argument("--step-size", type=float, default=0.0004, help="Centered-rank ARS gradient step alpha.")
    p.add_argument("--max-delta", type=float, default=0.025, help="L-inf trust-region cap on fc3 parameter delta.")
    p.add_argument("--l2-anchor", type=float, default=20.0, help="Mild L2 anchor penalty to base ONNX.")
    p.add_argument("--offsets", type=str, default="-0.005,0.0,0.005", help="Multi-offset x0 funnel tested on boxes & steps.")
    p.add_argument("--crn-jitter", type=float, default=0.0, help="Per-generation CRN x0 jitter on non-zero offsets.")
    p.add_argument("--zero-ortho", dest="zero_ortho", action="store_true", default=True, help="Project perturbations orthogonal to zero_cmd standing feature (default True).")
    p.add_argument("--no-zero-ortho", dest="zero_ortho", action="store_false")
    p.add_argument("--screen-top-n", type=int, default=1, help="Auto-screen top-N passing perturbed candidates on Official Full-81 every gen (#551).")
    p.add_argument("--workers", type=int, default=46)
    p.add_argument("--eval-workers", type=int, default=48)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fast-mode", action="store_true", help="Short horizons for local unit tests only.")
    args = p.parse_args(argv)

    base_onnx = Path(args.base_onnx).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk_dir = mrp.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = mrp.get_s10_asset_paths(sdk_dir)
    baseline_json = Path(args.baseline_json).resolve() if args.baseline_json else None
    eval_script = Path(args.eval_script).resolve() if args.eval_script else None

    target_rows = parse_subspace_rows(args.subspace)
    fc0_cols = is_fc0_col_subspace(args.subspace)
    offsets = [float(x.strip()) for x in args.offsets.split(",") if x.strip()]
    fac_refs = load_factory_refs(baseline_json)
    base_weights = _extract_onnx_weights_pure_np(base_onnx)
    sigma_mask = build_sigma_mask(target_rows, fr_mult=args.fr_sigma_mult, wheel_mult=args.wheel_sigma_mult, fc0_cols=fc0_cols)
    zero_unit = None if fc0_cols else (compute_zero_standing_feature_unit(base_weights, assets) if args.zero_ortho else None)

    rng = np.random.default_rng(args.seed)
    mu = np.zeros((len(target_rows), 512 if fc0_cols else 129), dtype=np.float64)
    best_delta = mu.copy()
    best_fit = -1e18
    best_f81_score = -1e18
    sigma = float(args.sigma)
    history: List[Dict[str, Any]] = []
    full81_hits: List[Dict[str, Any]] = []

    print(
        f"[es] base={base_onnx.name} subspace={args.subspace}({len(target_rows)}x{mu.shape[1]}={mu.size} params, fc0_cols={fc0_cols}) "
        f"gens={args.generations} pairs={args.pop_pairs} sigma={sigma} step={args.step_size} "
        f"zero_ortho={zero_unit is not None} screen_top_n={args.screen_top_n} offsets={offsets} workers={args.workers}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=args.workers,
        initializer=_init_es_worker,
        initargs=(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]),
                  base_weights, target_rows, fac_refs, offsets, args.l2_anchor, args.fast_mode),
    ) as pool:
        t0 = time.perf_counter()
        base_res = pool.map(_eval_candidate_worker, [(0, mu, 0.0)])[0]
        best_fit = base_res["fitness"]
        best_stage_a_pass = bool(base_res["stage_a_pass"])
        print(
            f"[es] gen=00 (base): fit={best_fit:+.2f} pass={base_res['stage_a_pass']} "
            f"worst={base_res.get('worst_joint','?')}({base_res['worst_s2_pct']:+.2f}%/r{base_res['worst_rms_pct']:+.2f}%) "
            f"all={base_res['all_s2_pct']:+.2f}% pk={base_res['pk250_max']:.4f} "
            f"g6={base_res['min_stress_v']:.4f} box={base_res['boxes_pass_rate']*100:.0f}% "
            f"obs={base_res['obs_pass_rate']*100:.0f}% fail={base_res['fail']}",
            flush=True,
        )
        if eval_script and baseline_json and args.screen_top_n > 0:
            f81_base = _run_official_full81(eval_script, base_onnx, baseline_json, sdk_dir, out_dir / "es_gen00_base_full81", args.eval_workers)
            if f81_base is not None:
                best_f81_score = _full81_rank_score(f81_base)
                print(
                    f"  >>> [FULL-81 gen00/base] {f81_base['gates_passed']}/{f81_base['gates_total']} | "
                    f"obs={f81_base['obs_pass']}/8 g6={f81_base['g6_pass']}({f81_base['g6_min_v']:.4f}) "
                    f"all39={f81_base['all39_pct']:+.2f}% hot={f81_base['act23_hot']}/16 "
                    f"worst_s2={f81_base['act23_worst_j']}({f81_base['act23_worst_pct']:+.2f}%) "
                    f"worst_rms={f81_base['act23_worst_rms_j']}({f81_base['act23_worst_rms_pct']:+.2f}%) score={best_f81_score:+.1f}",
                    flush=True,
                )

        stagnant = 0
        for gen in range(1, int(args.generations) + 1):
            gt0 = time.perf_counter()
            crn_j = float(rng.uniform(-args.crn_jitter, args.crn_jitter)) if args.crn_jitter > 0.0 else 0.0
            eps_list: List[np.ndarray] = []
            jobs: List[Tuple[int, np.ndarray, float]] = [(0, mu, crn_j)]
            cand_deltas: List[np.ndarray] = [mu]
            for i in range(args.pop_pairs):
                raw_eps = rng.standard_normal(mu.shape)
                eff_eps = project_orthogonal_rows(sigma_mask * raw_eps, zero_unit)
                eps_list.append(eff_eps)
                dp = np.clip(mu + sigma * eff_eps, -args.max_delta, args.max_delta)
                dm = np.clip(mu - sigma * eff_eps, -args.max_delta, args.max_delta)
                jobs.append((2 * i + 1, dp, crn_j))
                jobs.append((2 * i + 2, dm, crn_j))
                cand_deltas.extend([dp, dm])

            res_list = pool.map(_eval_candidate_worker, jobs)
            res_map = {r["id"]: r for r in res_list}
            pert_res = [r for r in res_list if r["id"] > 0]
            pass_pert = sorted([r for r in pert_res if r["stage_a_pass"]], key=lambda r: r["fitness"], reverse=True)
            n_pass = sum(1 for r in res_list if r["stage_a_pass"])

            # 1) Centered-Rank Antithetic ARS update (#551 fix: immune to -3000 fail cliffs!)
            pert_fits = np.array([res_map[k]["fitness"] for k in range(1, 2 * args.pop_pairs + 1)], dtype=np.float64)
            pert_ranks = compute_centered_ranks(pert_fits)
            grad = np.zeros_like(mu)
            for i in range(args.pop_pairs):
                rp = float(pert_ranks[2 * i])
                rm = float(pert_ranks[2 * i + 1])
                grad += (rp - rm) * eps_list[i]
            g_norm = float(np.linalg.norm(grad))
            if g_norm > 1e-12:
                # Normalize gradient scale cleanly so step_size directly controls update magnitude
                grad = grad / (args.pop_pairs * 0.25)
                ars_mu = np.clip(mu + args.step_size * project_orthogonal_rows(grad, zero_unit), -args.max_delta, args.max_delta)
            else:
                ars_mu = mu.copy()

            # 2) Top-K passing (or best Stage-A1 climbing when not yet passing) centroid (CMA-ES style recombination)
            all_pert_sorted = sorted(pert_res, key=lambda r: r["fitness"], reverse=True)
            recomb_src = pass_pert if pass_pert else all_pert_sorted
            if recomb_src:
                top_p = recomb_src[: min(args.top_k, len(recomb_src))]
                w_lin = np.arange(len(top_p), 0, -1, dtype=np.float64)
                w_lin /= np.sum(w_lin)
                elite_mu = np.zeros_like(mu)
                for wk, rk in zip(w_lin, top_p):
                    elite_mu += wk * cand_deltas[rk["id"]]
                elite_mu = np.clip(elite_mu, -args.max_delta, args.max_delta)
            else:
                elite_mu = ars_mu.copy()

            # Evaluate BOTH ars_mu and elite_mu in parallel at exact crn_j=0.0!
            step_evals = pool.map(_eval_candidate_worker, [(9999, ars_mu, 0.0), (9998, elite_mu, 0.0)])
            ars_res, elite_res = step_evals[0], step_evals[1]

            # Pool ALL non-base (perturbed / ARS / elite) candidates cleanly (include top-3 pert_res during Stage-A1 climb!)
            pool_cands: List[Tuple[Dict[str, Any], np.ndarray, str]] = [
                (ars_res, ars_mu, "ars"),
                (elite_res, elite_mu, "elite"),
            ]
            for rk in (pass_pert[:3] if pass_pert else all_pert_sorted[:3]):
                pool_cands.append((rk, cand_deltas[rk["id"]], f"p{rk['id']}"))
            pool_cands.sort(key=lambda x: (1 if x[0]["stage_a_pass"] else 0, x[0]["fitness"]), reverse=True)
            best_pert_r, best_pert_d, best_pert_tag = pool_cands[0]

            # Re-verify best individual at exact crn_j=0.0 if crn_j != 0
            if best_pert_tag.startswith("p") and crn_j != 0.0 and best_pert_r["fitness"] > best_fit - 5.0:
                best_pert_r = pool.map(_eval_candidate_worker, [(9997, best_pert_d, 0.0)])[0]

            improved = False
            cand_better = (
                (best_pert_r["stage_a_pass"] and (not best_stage_a_pass or best_pert_r["fitness"] > best_fit + 1e-4))
                or (not best_stage_a_pass and best_pert_r["fitness"] > best_fit + 1e-4)
            )
            if cand_better:
                best_fit = best_pert_r["fitness"]
                best_stage_a_pass = bool(best_pert_r["stage_a_pass"])
                best_delta = best_pert_d.copy()
                mu = best_delta.copy()
                improved = True
                stagnant = 0
                sigma = min(args.sigma_max, sigma * 1.12)
            else:
                # Gently drift mu toward the best passing (or Stage-A1 climbing) recombination even without strict beat
                if (elite_res["stage_a_pass"] or not best_stage_a_pass) and elite_res["fitness"] > best_fit - 20.0:
                    mu = 0.65 * best_delta + 0.35 * elite_mu
                elif (ars_res["stage_a_pass"] or not best_stage_a_pass) and ars_res["fitness"] > best_fit - 20.0:
                    mu = 0.65 * best_delta + 0.35 * ars_mu
                else:
                    mu = best_delta.copy()
                stagnant += 1
                if stagnant >= (3 if not best_stage_a_pass else 2):
                    # Adaptive sigma: shrink if pass_rate low, nudge up if pass_rate super high!
                    pass_frac = len(pass_pert) / max(len(pert_res), 1)
                    if not best_stage_a_pass:
                        sigma = max(args.sigma_min, sigma * 0.85)
                    elif pass_frac < 0.25:
                        sigma = max(args.sigma_min, sigma * 0.78)
                    elif pass_frac > 0.70:
                        sigma = min(args.sigma_max, sigma * 1.18)
                    else:
                        sigma = max(args.sigma_min, sigma * 0.90)
                    stagnant = 0

            dt = time.perf_counter() - gt0
            rec: Dict[str, Any] = {
                "gen": gen, "dt_s": round(dt, 1), "sigma": round(sigma, 6),
                "pass_cnt": f"{n_pass}/{len(res_list)}", "improved": improved,
                "pick_tag": best_pert_tag,
                "best_fit": round(best_fit, 2),
                "cand_fit": round(best_pert_r["fitness"], 2),
                "worst_joint": best_pert_r.get("worst_joint", "?"),
                "worst_s2_pct": round(best_pert_r["worst_s2_pct"], 2),
                "worst_rms_pct": round(best_pert_r["worst_rms_pct"], 2),
                "all_s2_pct": round(best_pert_r["all_s2_pct"], 2),
                "pk250": round(best_pert_r["pk250_max"], 4),
                "g6_min": round(best_pert_r["min_stress_v"], 4),
                "boxes_pass_rate": round(best_pert_r["boxes_pass_rate"], 3),
                "obs_pass_rate": round(best_pert_r["obs_pass_rate"], 3),
                "linf_delta": round(float(np.max(np.abs(best_delta))), 5),
            }
            history.append(rec)
            fail_s = f" fail={best_pert_r['fail']}" if best_pert_r.get("fail") else ""
            print(
                f"[es] gen={gen:02d} ({dt:4.1f}s) pass={n_pass:2d}/{len(res_list)} sig={sigma:.5f} "
                f"pick={best_pert_tag:5s} fit={best_pert_r['fitness']:+6.2f}{'*' if improved else ' '} "
                f"worst={rec['worst_joint']}({rec['worst_s2_pct']:+.2f}%/r{rec['worst_rms_pct']:+.2f}%) "
                f"all={rec['all_s2_pct']:+.2f}% pk={rec['pk250']:.4f} g6={rec['g6_min']:.4f} "
                f"box={rec['boxes_pass_rate']*100:.0f}% obs={rec['obs_pass_rate']*100:.0f}% linf={rec['linf_delta']:.5f}{fail_s}",
                flush=True,
            )

            # Auto-screen top-N strictly passing PERTURBED candidates on 5s Official Full-81 EVERY gen (#551)!
            if eval_script and baseline_json and args.screen_top_n > 0:
                screen_list: List[Tuple[Dict[str, Any], np.ndarray, str]] = []
                for cr, cd, ctag in pool_cands:
                    if not cr["stage_a_pass"]:
                        continue
                    if float(np.max(np.abs(cd))) < 1e-9:
                        continue
                    if any(float(np.max(np.abs(cd - prev_d))) < 1e-8 for _, prev_d, _ in screen_list):
                        continue
                    screen_list.append((cr, cd, ctag))
                    if len(screen_list) >= int(args.screen_top_n):
                        break

                rec["full81_screens"] = []
                for s_idx, (cr, cd, ctag) in enumerate(screen_list):
                    ckpt = out_dir / f"es_gen{gen:02d}_s{s_idx}_{ctag}.onnx"
                    _export_delta_onnx(base_onnx, ckpt, base_weights, target_rows, cd)
                    f81 = _run_official_full81(
                        eval_script, ckpt, baseline_json, sdk_dir,
                        out_dir / f"es_gen{gen:02d}_s{s_idx}_full81", args.eval_workers,
                    )
                    if f81 is None:
                        continue
                    rec["full81_screens"].append({"tag": ctag, "onnx": str(ckpt), **f81})
                    print(
                        f"  >>> [FULL-81 gen{gen:02d}/{ctag}] {f81['gates_passed']}/{f81['gates_total']} | "
                        f"obs={f81['obs_pass']}/8 g6={f81['g6_pass']}({f81['g6_min_v']:.4f}) "
                        f"all39={f81['all39_pct']:+.2f}% hot={f81['act23_hot']}/16 "
                        f"worst_s2={f81['act23_worst_j']}({f81['act23_worst_pct']:+.2f}%) "
                        f"worst_rms={f81['act23_worst_rms_j']}({f81['act23_worst_rms_pct']:+.2f}%) fail={f81['failed_gates']}",
                        flush=True,
                    )
                    sc_val = _full81_rank_score(f81)
                    if f81["gates_passed"] == f81["gates_total"]:
                        stem = (
                            f"es_best_8of8_gen{gen:02d}_{ctag}"
                            f"_w{f81['act23_worst_pct']:+.1f}_r{f81['act23_worst_rms_pct']:+.1f}_a{f81['all39_pct']:+.1f}"
                        ).replace("+", "p").replace("-", "m").replace(".", "d")
                        win_p = out_dir / f"{stem}.onnx"
                        _export_delta_onnx(base_onnx, win_p, base_weights, target_rows, cd)
                        full81_hits.append({"gen": gen, "tag": ctag, "onnx": str(win_p), **f81})
                        print(f"  *** SAVED OFFICIAL 8/8 WINNER: {win_p.name} ***", flush=True)
                    # True Full-81 elitist feedback: re-center ES whenever real Full-81 strictly improves with obs=8/8!
                    if f81["obs_pass"] == 8 and (f81["g6_pass"] or fc0_cols) and sc_val > best_f81_score + 0.5:
                        best_f81_score = sc_val
                        best_delta = cd.copy()
                        mu = best_delta.copy()
                        best_fit = max(best_fit, cr["fitness"])
                        print(f"  >>> [FULL-81 RE-CENTER] new best_f81_score={best_f81_score:+.1f} (linf={float(np.max(np.abs(best_delta))):.5f})", flush=True)

    # Always export final best
    final_onnx = out_dir / "es_final_best.onnx"
    exp_info = _export_delta_onnx(base_onnx, final_onnx, base_weights, target_rows, best_delta)
    summary = {
        "base_onnx": str(base_onnx),
        "args": vars(args),
        "final_onnx": str(final_onnx),
        "final_export": exp_info,
        "best_fit": best_fit,
        "best_f81_score": best_f81_score,
        "full81_8of8_hits": full81_hits,
        "history": history,
    }
    (out_dir / "es_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[es] DONE in {time.perf_counter()-t0:.1f}s | 8/8 hits={len(full81_hits)} | final={final_onnx}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

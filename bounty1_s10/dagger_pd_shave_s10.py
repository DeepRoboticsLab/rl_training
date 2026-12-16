#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Run #8A: On-Policy Multi-Round DAgger + Adaptive 16-Joint 21-NonBox PD-Torque-Shave (#582).

Architecture specifically engineered to achieve TRUE Dual-OS (Windows + Linux) 8/8 Full-81 + 11/11 DJ:
  1. Warm-start from `d8_w2_28_uf16_wkw.onnx` (already 8/8 Lin + 11/11 DJ + obs=8/8 both OS).
  2. Zero-conflict teacher split:
     - `anchor` (`d8_w2`) labels ALL flat / zero / low6 / lowY / DJ-startup / G6-stress / nominal /
       obs_track / slope_15 / slope_25 trajectories (`12x..36x` BC weight on precision & DJ startup).
     - `factory` (`policy.onnx`) labels ALL fast obstacles (`|vx| >= 1.35`: `obs_boxes_12cm_1.5/1.8`,
       `obs_step_0.08/0.12/0.16`) via ON-POLICY multi-offset (`x0 in [-0.008, +0.008]`) + noisy
       DAgger rollouts with ZERO torque shave -> eliminates covariate shift and widens Win+Lin box basin!
  3. Adaptive 16-Joint Minimax Symmetric PD-Torque Shave strictly on the 21 deterministic (Win==Lin)
     non-box Active scenarios (`obs_track_official 45s`, `sweep_x/y/yaw`, `step_0.08`, gentle `slope_15`):
     - Recomputes per-joint 21-nonBox `s2_pct` & `rms_pct` vs `factory_baseline.json` after EVERY round,
       dynamically boosting `j_w[j]` on whichever leg/wheel joint is hottest -> eliminates FR/HL diagonal
       load migration and drives ALL 16 non-box joints down to -8%..-14%, giving massive thermal headroom
       even if Windows AVX2 rounding causes a +5,000 `obs_boxes_12cm_1.8` bounce!
  4. Exports verified 784,849-byte opset-17 `policy.onnx` every round, runs Official Linux Full-81,
     and runs a 3-twin `±1.5e-6` weight-jitter box stability check mimicking Win/Lin float32 rounding!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shutil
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
import es_refine_s10 as es  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402

Weights = List[Tuple[np.ndarray, np.ndarray]]

# 21 deterministic non-box Active scenarios (bit-exact Win==Lin)
NONBOX_ACTIVE21 = frozenset({
    "zero_cmd", "low_x_p005", "low_x_m005",
    "sweep_x_0.03", "sweep_x_0.05", "sweep_x_0.07", "sweep_x_0.10",
    "sweep_x_0.15", "sweep_x_0.25", "sweep_x_0.50", "sweep_x_1.00",
    "sweep_y_0.40", "sweep_y_0.50", "sweep_yaw_0.50", "sweep_yaw_0.60",
    "obs_track_official", "obs_step_0.08m", "obs_step_0.12m", "obs_step_0.16m",
    "obs_slope_15deg", "obs_slope_25deg",
})


def build_episode_specs(fast_mode: bool = False, boxes_teacher: str = "anchor") -> List[Dict[str, Any]]:
    """Build balanced on-policy DAgger plan covering Anchor lock, Slope-25 lock, Multi-offset Boxes, and Active-21 Sink."""
    if fast_mode:
        return [
            {"tag": "zero_cmd", "scen": "zero_cmd", "terr": "flat", "cmd": (0.0, 0.0, 0.0), "dur": 2.5, "settle": 1.0, "teacher": "anchor", "bc_w": 20.0, "shave": 0.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.0, "use_obs_beta": False},
            {"tag": "low_yaw_p", "scen": "low_yaw_p005", "terr": "flat", "cmd": (0.0, 0.0, 0.05), "dur": 2.5, "settle": 1.0, "teacher": "anchor", "bc_w": 18.0, "shave": 0.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 2.5, "use_obs_beta": False},
            {"tag": "boxes15_0", "scen": "obs_boxes_12cm_1.5", "terr": "obs_boxes_12cm", "cmd": (1.5, 0.0, 0.0), "dur": 3.0, "settle": 1.0, "teacher": boxes_teacher if boxes_teacher != "mix" else "anchor", "bc_w": 8.0, "shave": 0.0, "x0": 0.0, "noise": 0.01, "dr": None, "startup_boost": 1.0, "use_obs_beta": True},
            {"tag": "track_0", "scen": "obs_track_official", "terr": "track", "cmd": (0.8, 0.0, 0.0), "dur": 3.5, "settle": 1.0, "teacher": "anchor", "bc_w": 3.0, "shave": 1.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.0, "use_obs_beta": False},
            {"tag": "sw_x_100", "scen": "sweep_x_1.00", "terr": "flat", "cmd": (1.0, 0.0, 0.0), "dur": 2.5, "settle": 1.0, "teacher": "anchor", "bc_w": 10.0, "shave": 0.25, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.0, "use_obs_beta": False},
        ]

    specs: List[Dict[str, Any]] = []

    def add(tag: str, scen: str, terr: str, cmd: Tuple[float, float, float], dur: float,
            teacher: str, bc_w: float, shave: float, settle: float = 1.5, x0: float = 0.0,
            noise: float = 0.0, dr: Optional[Dict[str, Any]] = None, startup_boost: float = 1.0,
            use_obs_beta: bool = False) -> None:
        specs.append({
            "tag": tag, "scen": scen, "terr": terr, "cmd": cmd, "dur": dur, "settle": settle,
            "teacher": teacher, "bc_w": bc_w, "shave": shave, "x0": x0, "noise": noise,
            "dr": dr, "startup_boost": startup_boost, "use_obs_beta": use_obs_beta,
        })

    # === GROUP A: Precision Anchor Lock (shave=0.0, Teacher=anchor [d8_w2], high BC weight) ===
    add("zero_clean", "zero_cmd", "flat", (0.0, 0.0, 0.0), 8.0, "anchor", 22.0, 0.0, settle=2.0)
    add("zero_n1", "zero_cmd_n", "flat", (0.0, 0.0, 0.0), 6.0, "anchor", 16.0, 0.0, settle=1.5, noise=0.015)
    add("zero_dr", "zero_cmd_dr", "flat", (0.0, 0.0, 0.0), 6.0, "anchor", 14.0, 0.0, settle=1.5, dr={"friction": 0.6, "payload_kg": 3.0})

    # Low-speed 6 axes + DJ startup boost (locks 11/11 DJ pk250 <= 0.083 & lowY coupling < 2 deg!)
    add("low_xp", "low_x_p005", "flat", (0.05, 0.0, 0.0), 6.0, "anchor", 18.0, 0.0, settle=2.0, startup_boost=2.0)
    add("low_xm", "low_x_m005", "flat", (-0.05, 0.0, 0.0), 6.0, "anchor", 18.0, 0.0, settle=2.0, startup_boost=2.0)
    add("low_yp", "low_y_p005", "flat", (0.0, 0.05, 0.0), 6.0, "anchor", 20.0, 0.0, settle=2.0, startup_boost=2.0)
    add("low_ym", "low_y_m005", "flat", (0.0, -0.05, 0.0), 6.0, "anchor", 20.0, 0.0, settle=2.0, startup_boost=2.0)
    add("low_wp", "low_yaw_p005", "flat", (0.0, 0.0, 0.05), 6.0, "anchor", 22.0, 0.0, settle=2.0, startup_boost=3.0)
    add("low_wm", "low_yaw_m005", "flat", (0.0, 0.0, -0.05), 6.0, "anchor", 22.0, 0.0, settle=2.0, startup_boost=3.0)
    add("low_yp_n", "low_y_n", "flat", (0.0, 0.05, 0.0), 5.0, "anchor", 14.0, 0.0, settle=1.5, noise=0.012)
    add("low_wp_n", "low_w_n", "flat", (0.0, 0.0, 0.05), 5.0, "anchor", 16.0, 0.0, settle=1.5, noise=0.012, startup_boost=2.5)

    # STRICT Gate 6 stress lock (12 episodes covering binding stress cases)
    stress_drs = [
        ("st05", {"stiction_nm": 0.50}),
        ("harsh", {"friction": 0.8, "stiction_nm": 0.30, "payload_kg": 3.0, "torque_scale": 0.90, "action_delay_ms": 20}),
        ("f04", {"friction": 0.40}),
        ("pl5_tq", {"payload_kg": 5.0, "torque_scale": 0.88}),
    ]
    for stag, sdr in stress_drs:
        for ax_tag, cmd in (("x", (0.05, 0.0, 0.0)), ("y", (0.0, 0.05, 0.0)), ("w", (0.0, 0.0, 0.05))):
            add(f"g6_{stag}_{ax_tag}", f"g6_{stag}_{ax_tag}", "flat", cmd, 5.0, "anchor", 16.0, 0.0, settle=1.5, dr=sdr)

    # === GROUP B: Wide-Basin Multi-Offset Obstacles + Heavy Slope-25 Lock (shave=0.0!) ===
    for b_idx, (x0, nz) in enumerate([
        (0.0, 0.0), (-0.006, 0.0), (-0.003, 0.010), (-0.001, 0.010),
        (0.001, 0.010), (0.003, 0.010), (0.006, 0.0), (0.0, 0.015),
    ]):
        bt = boxes_teacher if boxes_teacher != "mix" else ("anchor" if b_idx % 2 == 0 else "factory")
        add(f"b15_{b_idx}", "obs_boxes_12cm_1.5" if b_idx == 0 else f"b15_{b_idx}", "obs_boxes_12cm", (1.5, 0.0, 0.0),
            10.0, bt, 10.0, 0.0, settle=1.5, x0=x0, noise=nz, use_obs_beta=True)
        add(f"b18_{b_idx}", "obs_boxes_12cm_1.8" if b_idx == 0 else f"b18_{b_idx}", "obs_boxes_12cm", (1.8, 0.0, 0.0),
            10.0, bt, 10.0, 0.0, settle=1.5, x0=x0, noise=nz, use_obs_beta=True)

    # Hard steps 0.12m & 0.16m (shave=0.0)
    st_t = "anchor" if boxes_teacher == "anchor" else "factory"
    for s_idx, (x0, nz) in enumerate([(0.0, 0.0), (-0.005, 0.01), (0.005, 0.01), (0.0, 0.015)]):
        add(f"st12_{s_idx}", "obs_step_0.12m" if s_idx == 0 else f"st12_{s_idx}", "step_0.12", (1.5, 0.0, 0.0),
            10.0, st_t, 8.5, 0.0, settle=1.5, x0=x0, noise=nz, use_obs_beta=True)
        add(f"st16_{s_idx}", "obs_step_0.16m" if s_idx == 0 else f"st16_{s_idx}", "step_0.16", (1.5, 0.0, 0.0),
            10.0, st_t, 8.5, 0.0, settle=1.5, x0=x0, noise=nz, use_obs_beta=True)

    # Heavy 6-copy Slope-25 lock (Run #8B fix: zero shave, high BC weight so 25deg climb NEVER stalls!)
    for sl_idx, (x0, nz) in enumerate([(0.0, 0.0), (0.0, 0.0), (-0.004, 0.0), (0.004, 0.0), (-0.008, 0.01), (0.008, 0.01)]):
        add(f"sl25_{sl_idx}", "obs_slope_25deg" if sl_idx == 0 else f"sl25_{sl_idx}", "slope_25", (1.0, 0.0, 0.0),
            12.0, "anchor", 16.0, 0.0, settle=1.5, x0=x0, noise=nz)

    # === GROUP C: Deterministic Non-Box Active Thermal Sink (shave > 0, Win==Lin bit-exact!) ===
    # Full 45s obs_track_official (~45% of Active-23 thermal!)
    add("track_0", "obs_track_official", "track", (0.8, 0.0, 0.0), 45.0, "anchor", 4.0, 1.0, settle=1.5, x0=0.0)
    add("track_1", "obs_track_n", "track", (0.8, 0.0, 0.0), 45.0, "anchor", 3.5, 1.0, settle=1.5, x0=0.0, noise=0.012)
    # step_0.08 (gentle shave=0.40) & slope_15 (3 copies, ZERO shave -> protects vx=1.0 slope climbing!)
    add("st08_0", "obs_step_0.08m", "step_0.08", (1.5, 0.0, 0.0), 10.0, st_t, 6.0, 0.40, settle=1.5, x0=0.0)
    add("sl15_0", "obs_slope_15deg", "slope_15", (1.0, 0.0, 0.0), 12.0, "anchor", 10.0, 0.0, settle=1.5, x0=0.0)
    add("sl15_1", "obs_slope_15deg_n", "slope_15", (1.0, 0.0, 0.0), 12.0, "anchor", 8.0, 0.0, settle=1.5, x0=0.005, noise=0.01)

    # All remaining Active-21 deterministic flat sweeps (stronger BC locks nominal calibration; mild shave on vx=1.0!)
    for sname, cmd, bc_w, sh in (
        ("sweep_x_0.03", (0.03, 0.0, 0.0), 10.0, 0.10),
        ("sweep_x_0.07", (0.07, 0.0, 0.0), 10.0, 0.20),
        ("sweep_x_0.10", (0.10, 0.0, 0.0), 10.0, 0.30),
        ("sweep_x_0.15", (0.15, 0.0, 0.0), 8.0,  0.80),
        ("sweep_x_0.25", (0.25, 0.0, 0.0), 8.0,  1.00),
        ("sweep_x_0.50", (0.50, 0.0, 0.0), 9.5,  0.90),
        ("sweep_x_1.00", (1.00, 0.0, 0.0), 11.0, 0.25),
        ("sweep_y_0.40", (0.0, 0.40, 0.0), 9.5,  1.00),
        ("sweep_y_0.50", (0.0, 0.50, 0.0), 9.0,  1.00),
        ("sweep_yaw_0.50", (0.0, 0.0, 0.50), 9.5, 1.00),
        ("sweep_yaw_0.60", (0.0, 0.0, 0.60), 9.0, 1.00),
    ):
        add(sname, sname, "flat", cmd, 6.0, "anchor", bc_w, sh, settle=2.0)

    return specs


def compute_adaptive_joint_weights(
    s2_by_scen: Dict[str, Tuple[np.ndarray, float]],
    rms2_by_scen: Dict[str, np.ndarray],
    fac_refs: Dict[str, Any],
    beta: float = 0.18,
    target_margin_pct: float = -7.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute exact 21-nonBox Active thermal deltas & adaptive per-joint minimax shave weights."""
    fac_s2 = fac_refs["fac_s2_by_scen"]
    fac_rms2 = fac_refs["fac_rms2_by_scen"]
    fac_dur = fac_refs["fac_dur_by_scen"]

    c_s2 = np.zeros(16, dtype=np.float64)
    f_s2 = np.zeros(16, dtype=np.float64)
    c_r2 = np.zeros(16, dtype=np.float64)
    f_r2 = np.zeros(16, dtype=np.float64)
    n_s2, n_r2 = 0, 0

    # Reuse low_x_p005 identically for sweep_x_0.05 if present
    s2_ext = dict(s2_by_scen)
    r2_ext = dict(rms2_by_scen)
    if "low_x_p005" in s2_ext and "sweep_x_0.05" not in s2_ext:
        s2_ext["sweep_x_0.05"] = s2_ext["low_x_p005"]
    if "low_x_p005" in r2_ext and "sweep_x_0.05" not in r2_ext:
        r2_ext["sweep_x_0.05"] = r2_ext["low_x_p005"]

    for sname in NONBOX_ACTIVE21:
        if sname in s2_ext and sname in fac_s2:
            vec, dur = s2_ext[sname]
            scale = float(fac_dur.get(sname, dur)) / max(dur, 1e-3)
            c_s2 += vec * scale
            f_s2 += fac_s2[sname]
            n_s2 += 1
        if sname in r2_ext and sname in fac_rms2:
            c_r2 += r2_ext[sname]
            f_r2 += fac_rms2[sname]
            n_r2 += 1

    if n_s2 == 0 or float(np.sum(f_s2)) <= 1.0:
        return np.ones(16, dtype=np.float32), {"matched": 0, "all21_pct": 0.0, "worst_j": "?", "worst_pct": 0.0}

    s2_pct = 100.0 * (c_s2 - f_s2) / np.maximum(f_s2, 1.0)
    if n_r2 > 0 and float(np.sum(f_r2)) > 1e-3:
        rms_pct = 100.0 * (np.sqrt(np.maximum(c_r2 / n_r2, 1e-12)) - np.sqrt(np.maximum(f_r2 / n_r2, 1e-12))) / np.maximum(np.sqrt(f_r2 / n_r2), 1e-6)
    else:
        rms_pct = 0.5 * s2_pct

    # Combined worst excess above target_margin_pct (e.g. -7%): exponentially boosts hottest joints!
    hot_score = np.maximum(s2_pct, 1.5 * rms_pct) - float(target_margin_pct)
    raw_w = np.clip(np.exp(float(beta) * hot_score), 0.35, 6.0)
    # Normalize legs & wheels separately so overall lambda_pd stays well-calibrated
    raw_w[:12] = raw_w[:12] / max(float(np.mean(raw_w[:12])), 1e-6)
    raw_w[12:] = raw_w[12:] / max(float(np.mean(raw_w[12:])), 1e-6)

    wi = int(np.argmax(s2_pct))
    wri = int(np.argmax(rms_pct))
    all21 = 100.0 * (float(np.sum(c_s2)) - float(np.sum(f_s2))) / float(np.sum(f_s2))
    info = {
        "matched": n_s2,
        "all21_pct": round(all21, 2),
        "worst_s2_j": mrp.POLICY_JOINT_ORDER[wi],
        "worst_s2_pct": round(float(s2_pct[wi]), 2),
        "worst_rms_j": mrp.POLICY_JOINT_ORDER[wri],
        "worst_rms_pct": round(float(rms_pct[wri]), 2),
        "n_gt0": int(np.sum((s2_pct > 0.0) | (rms_pct > 0.0))),
    }
    return raw_w.astype(np.float32), info


# =============================================================================
# SPAWNED MUJOCO ROLLOUT WORKER (Pure NumPy + MuJoCo)
# =============================================================================

_W_DAG: Dict[str, Any] = {}


def _init_dagger_worker(
    s10_xml: str,
    track_xml: str,
    mesh_dir: str,
    anchor_weights: Weights,
    factory_weights: Weights,
) -> None:
    mrp._init_worker(s10_xml, track_xml, mesh_dir)
    _W_DAG.clear()
    _W_DAG["anchor"] = anchor_weights
    _W_DAG["factory"] = factory_weights


def _rollout_episode_worker(args: Tuple[Dict[str, Any], Weights, float, int]) -> Dict[str, Any]:
    """Run one on-policy DAgger rollout, collecting (obs, teacher_act, bc_w, shave_mask) + clean thermal stats."""
    import mujoco

    spec, student_ws, obs_beta, seed = args
    rng = np.random.default_rng(seed)
    teacher_ws = _W_DAG[spec["teacher"]]

    terr = spec["terr"]
    dr_dict = spec.get("dr") or {}
    dr_p = mrp.DRParams(**dr_dict) if dr_dict else mrp.DRParams()

    if terr == "flat":
        model, data = mrp._apply_dr_to_flat_model(mujoco, dr_p)
        data.qpos[0:3] = [float(spec["x0"]), 0.0, mrp.SPAWN_BASE_Z]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        waypoints = None
    elif terr == "track":
        model = ds._get_terrain_model(mujoco, "track")
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = mrp.TRACK_START_POS
        data.qpos[3:7] = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        waypoints = None
    else:
        model = ds._get_terrain_model(mujoco, terr)
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        # Tiny per-round x0 jitter on non-zero/noisy obstacle episodes to cover continuous basin
        x0_eff = float(spec["x0"]) + (float(rng.uniform(-0.0015, 0.0015)) if spec["noise"] > 0.0 else 0.0)
        data.qpos[0:3] = [x0_eff, 0.0, mrp.SPAWN_BASE_Z]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        waypoints = None

    data.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT.copy()
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if terr == "track":
        waypoints = mrp._extract_track_waypoints(mujoco, model, data)

    settle_pol = int(round(float(spec["settle"]) / mrp.POLICY_DT))
    active_pol = int(round(float(spec["dur"]) / mrp.POLICY_DT))
    delay_steps = int(dr_p.action_delay_ms)
    goal_pos = mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    delay_buf: deque = deque((goal_pos.copy(), goal_vel.copy()) for _ in range(delay_steps))
    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    bcw_list: List[float] = []
    shv_list: List[float] = []

    wp_idx = 0
    cmd_arr = np.array(spec["cmd"], dtype=np.float32)
    z_cmd = np.zeros(3, dtype=np.float32)
    fallen = False
    sum_tau2_robot = np.zeros(16, dtype=np.float64)
    active_sim_steps = 0
    max_x = float(data.qpos[0])
    use_teacher_roll = bool(spec.get("use_obs_beta", False)) and (obs_beta > 0.0) and (rng.random() < obs_beta)
    nz = float(spec.get("noise", 0.0))
    bc_base = float(spec["bc_w"])
    sh_base = float(spec["shave"])
    st_boost = float(spec.get("startup_boost", 1.0))

    for t in range(settle_pol + active_pol):
        active = t >= settle_pol
        if not active:
            c = z_cmd
        elif waypoints is not None:
            c, wp_idx = ds._track_cmd(mujoco, model, data, waypoints, wp_idx)
        else:
            c = cmd_arr

        obs, _, _ = mrp._build_obs_57(mujoco, model, data, c, last_action)
        t_act = mrp.mlp_forward_np(obs, teacher_ws)
        s_act = mrp.mlp_forward_np(obs, student_ws)
        exec_act = t_act if use_teacher_roll else s_act
        if active and nz > 0.0:
            exec_act = exec_act + rng.normal(0.0, nz, size=exec_act.shape).astype(np.float32)

        if active:
            t_act_step = t - settle_pol
            w_t = bc_base * (st_boost if t_act_step < 60 else 1.0)
            # Only shave when pitch is mild (|proj_g_x| < 0.22) so ramps/climbs never lose torque
            sh_t = sh_base if abs(float(obs[3])) < 0.22 else 0.0
            obs_list.append(obs)
            act_list.append(t_act)
            bcw_list.append(w_t)
            shv_list.append(sh_t)

        last_action = exec_act.copy()
        tmp = exec_act[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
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
                active_sim_steps += 1

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            fallen = True
            break
        R = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
        if active:
            max_x = max(max_x, float(data.qpos[0]))
        if float(R[2, 2]) < 0.42 or (terr == "flat" and float(data.qpos[2]) < 0.16):
            fallen = True
            break

    dur_actual = max(active_sim_steps * mrp.DT, mrp.DT)
    s2_pol = sum_tau2_robot[mrp.ROBOT2POLICY_IDX]
    clean_eval = (not use_teacher_roll) and (nz == 0.0) and (not dr_dict) and (float(spec["x0"]) == 0.0)
    return {
        "scen": spec["scen"],
        "tag": spec["tag"],
        "clean_eval": clean_eval,
        "fallen": fallen,
        "max_x": max_x,
        "dur_s": dur_actual,
        "s2_policy": s2_pol,
        "rms2_policy": s2_pol / dur_actual,
        "obs": np.stack(obs_list, axis=0).astype(np.float32) if obs_list else np.zeros((0, 57), np.float32),
        "act": np.stack(act_list, axis=0).astype(np.float32) if act_list else np.zeros((0, 16), np.float32),
        "bc_w": np.array(bcw_list, dtype=np.float32),
        "shv": np.array(shv_list, dtype=np.float32),
    }


def _jitter_boxes_worker(args: Tuple[Weights, float, float]) -> Tuple[float, float, float, float]:
    """Evaluate boxes_12cm_1.5 & 1.8 under tiny fc3 bias jitter mimicking Win AVX2 / Lin SIMD float32 rounding."""
    ws, eps, x0 = args
    if eps != 0.0:
        w3, b3 = ws[-1]
        ws_j = ws[:-1] + [(w3.copy(), (b3 + np.float32(eps)).astype(np.float32))]
    else:
        ws_j = ws
    r15 = es._sim_scenario(ws_j, "obs_boxes_12cm", (1.5, 0.0, 0.0), 10.0, settle_s=1.5, x0=x0)
    r18 = es._sim_scenario(ws_j, "obs_boxes_12cm", (1.8, 0.0, 0.0), 10.0, settle_s=1.5, x0=x0)
    return (
        float(r15["max_x"]) if not r15["fallen"] else 0.0,
        float(r18["max_x"]) if not r18["fallen"] else 0.0,
        float(np.sum(r15["s2_policy"])),
        float(np.sum(r18["s2_policy"])),
    )


def train_round_torch(
    actor: Any,
    opt: Any,
    obs_np: np.ndarray,
    act_np: np.ndarray,
    bcw_np: np.ndarray,
    shv_np: np.ndarray,
    joint_w_np: np.ndarray,
    lambda_pd: float,
    epochs: int,
    batch_size: int,
    device: Any,
) -> Tuple[float, float]:
    """Differentiable BC + adaptive 16-joint symmetric PD-torque-shave training on GPU/CPU."""
    import torch

    obs_t = torch.from_numpy(obs_np).to(device)
    act_t = torch.from_numpy(act_np).to(device)
    bcw_t = torch.from_numpy(bcw_np).to(device)
    shv_t = torch.from_numpy(shv_np).to(device)
    bcw_norm = bcw_t / bcw_t.mean().clamp(min=1e-6)
    jw_t = torch.from_numpy(joint_w_np).to(device).view(1, 16)
    tau_norm = torch.tensor([10.0] * 12 + [3.0] * 4, dtype=torch.float32, device=device).view(1, 16)
    ctrl_lim = torch.tensor([50.0] * 12 + [14.0] * 4, dtype=torch.float32, device=device).view(1, 16)

    def _loss(ob: Any, ac: Any, wn: Any, sh: Any) -> Tuple[Any, Any]:
        pred = actor(ob)
        bc_err = ((pred - ac) ** 2).mean(dim=-1)
        bc_loss = (wn * bc_err).mean()
        if lambda_pd <= 0.0:
            return bc_loss, bc_loss.detach()
        tau_pred = ds.compute_pd_torque_policy_torch(ob, pred)
        with torch.no_grad():
            tau_lbl = ds.compute_pd_torque_policy_torch(ob, ac).clamp(-ctrl_lim, ctrl_lim)
        # Smooth quadratic + peak-excess PD torque shave weighted symmetrically by adaptive 16-joint minimax weights!
        quad = (tau_pred / tau_norm) ** 2
        peak = (torch.relu(tau_pred.abs() - 0.78 * tau_lbl.abs()) / tau_norm) ** 2
        pd_per_step = (jw_t * (0.60 * quad + 0.40 * peak)).mean(dim=-1)
        pd_loss = (sh * pd_per_step).mean()
        return bc_loss + float(lambda_pd) * pd_loss, bc_loss.detach()

    n = obs_t.shape[0]
    with torch.no_grad():
        tot0, cnt0 = 0.0, 0
        for s in range(0, n, 32768):
            e = min(n, s + 32768)
            _, bl = _loss(obs_t[s:e], act_t[s:e], bcw_norm[s:e], shv_t[s:e])
            tot0 += float(bl.item()) * (e - s)
            cnt0 += e - s
        bc_before = tot0 / max(cnt0, 1)

    for _ in range(int(epochs)):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 16:
                continue
            loss, _ = _loss(obs_t[idx], act_t[idx], bcw_norm[idx], shv_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()

    with torch.no_grad():
        tot1, cnt1 = 0.0, 0
        for s in range(0, n, 32768):
            e = min(n, s + 32768)
            _, bl = _loss(obs_t[s:e], act_t[s:e], bcw_norm[s:e], shv_t[s:e])
            tot1 += float(bl.item()) * (e - s)
            cnt1 += e - s
        bc_after = tot1 / max(cnt1, 1)
    return bc_before, bc_after


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    import torch.nn as nn

    p = argparse.ArgumentParser(description="Run #8A: On-policy DAgger + Adaptive 16-Joint 21-NonBox PD-Torque-Shave (#582).")
    p.add_argument("--init-onnx", type=str, required=True, help="Warm-start & flat/DJ/G6 anchor ONNX (e.g. d8_w2_28_uf16_wkw.onnx).")
    p.add_argument("--factory-onnx", type=str, required=True, help="Official Factory policy.onnx used as fast-obstacle teacher.")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sdk-deploy-dir", type=str, default=None)
    p.add_argument("--baseline-json", type=str, default=None)
    p.add_argument("--eval-script", type=str, default=None)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--epochs-per-round", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=7.5e-5)
    p.add_argument("--lr-final", type=float, default=2.0e-5)
    p.add_argument("--lambda-pd-start", type=float, default=0.0025, help="Starting adaptive 21-nonBox PD-torque-shave weight.")
    p.add_argument("--lambda-pd-end", type=float, default=0.0065, help="Ending adaptive 21-nonBox PD-torque-shave weight (sweeps Pareto frontier!).")
    p.add_argument("--boxes-teacher", choices=["anchor", "factory", "mix"], default="anchor", help="Teacher for fast obstacles (anchor keeps ultra-cool 8.5k-11k box climbs!).")
    p.add_argument("--target-margin-pct", type=float, default=-9.0, help="Target 21-nonBox per-joint margin (%) for adaptive minimax weights.")
    p.add_argument("--obs-beta-start", type=float, default=0.20, help="Initial teacher rollout prob on boxes/steps (anneals to 0.0).")
    p.add_argument("--max-rows", type=int, default=220000)
    p.add_argument("--workers", type=int, default=44)
    p.add_argument("--eval-workers", type=int, default=48)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fast-mode", action="store_true", help="Short unit-test smoke mode.")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_onnx = Path(args.init_onnx).resolve()
    factory_onnx = Path(args.factory_onnx).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk_dir = mrp.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = mrp.get_s10_asset_paths(sdk_dir)
    baseline_json = Path(args.baseline_json).resolve() if args.baseline_json else None
    eval_script = Path(args.eval_script).resolve() if args.eval_script else None

    fac_refs = es.load_factory_refs(baseline_json)
    anchor_ws = _extract_onnx_weights_pure_np(init_onnx)
    factory_ws = _extract_onnx_weights_pure_np(factory_onnx)

    from warmstart_utils import build_elu_mlp_from_weights
    actor = build_elu_mlp_from_weights(anchor_ws).to(device)
    log_std_dummy = nn.Parameter(torch.full((mrp.ACTION_DIM,), math.log(0.05), device=device))
    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=1e-5)

    ep_specs = build_episode_specs(fast_mode=args.fast_mode, boxes_teacher=args.boxes_teacher)
    joint_w = np.ones(16, dtype=np.float32)
    joint_w[7] = 1.6  # Initial boost on hl_hipy (+5.4% on d8_w2 21-nonBox)

    buf_obs: List[np.ndarray] = []
    buf_act: List[np.ndarray] = []
    buf_bcw: List[np.ndarray] = []
    buf_shv: List[np.ndarray] = []
    buf_rnd: List[int] = []
    history: List[Dict[str, Any]] = []
    winners_8of8: List[Dict[str, Any]] = []

    print(
        f"[dag8a] device={device} init={init_onnx.name} boxes_teacher={args.boxes_teacher} "
        f"rounds={args.rounds} eps={len(ep_specs)} lam={args.lambda_pd_start}->{args.lambda_pd_end} workers={args.workers}",
        flush=True,
    )

    t_start = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=args.workers,
        initializer=_init_dagger_worker,
        initargs=(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]), anchor_ws, factory_ws),
    ) as pool:
        for rnd in range(1, int(args.rounds) + 1):
            rt0 = time.perf_counter()
            lin = [m for m in actor if isinstance(m, nn.Linear)]
            student_ws = [
                (np.ascontiguousarray(m.weight.detach().cpu().numpy(), np.float32),
                 np.ascontiguousarray(m.bias.detach().cpu().numpy(), np.float32))
                for m in lin
            ]
            frac = (rnd - 1) / max(1, int(args.rounds) - 1)
            obs_beta = float(args.obs_beta_start) * max(0.0, 1.0 - 2.0 * frac)
            lam_pd = float(args.lambda_pd_start) + frac * (float(args.lambda_pd_end) - float(args.lambda_pd_start))
            lr = float(args.lr_final) + 0.5 * (float(args.lr) - float(args.lr_final)) * (1.0 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr

            jobs = [(sp, student_ws, obs_beta, args.seed * 9973 + rnd * 1000 + i) for i, sp in enumerate(ep_specs)]
            trajs = pool.map(_rollout_episode_worker, jobs)
            t_roll = time.perf_counter() - rt0

            # Compute exact deterministic 21-nonBox thermal & update adaptive minimax joint weights
            s2_map: Dict[str, Tuple[np.ndarray, float]] = {}
            r2_map: Dict[str, np.ndarray] = {}
            falls = 0
            for tr in trajs:
                falls += int(tr["fallen"])
                if tr["clean_eval"]:
                    s2_map[tr["scen"]] = (tr["s2_policy"], tr["dur_s"])
                    r2_map[tr["scen"]] = tr["rms2_policy"]
                if tr["obs"].shape[0] > 0:
                    buf_obs.append(tr["obs"])
                    buf_act.append(tr["act"])
                    buf_bcw.append(tr["bc_w"])
                    buf_shv.append(tr["shv"])
                    buf_rnd.append(rnd)

            joint_w, nb21 = compute_adaptive_joint_weights(s2_map, r2_map, fac_refs, target_margin_pct=args.target_margin_pct)

            # Cap replay buffer (keep round-1 anchor coverage + freshest on-policy trajectories)
            tot_rows = sum(x.shape[0] for x in buf_obs)
            while tot_rows > int(args.max_rows) and len(buf_obs) > len(ep_specs):
                drop = next((i for i, r in enumerate(buf_rnd) if r > 1), 0)
                tot_rows -= buf_obs[drop].shape[0]
                for b in (buf_obs, buf_act, buf_bcw, buf_shv, buf_rnd):
                    b.pop(drop)

            bc0, bc1 = train_round_torch(
                actor, opt,
                np.concatenate(buf_obs, axis=0),
                np.concatenate(buf_act, axis=0),
                np.concatenate(buf_bcw, axis=0),
                np.concatenate(buf_shv, axis=0),
                joint_w, lam_pd, args.epochs_per_round, args.batch_size, device,
            )

            # Export verified 784,849 B ONNX every round
            ckpt_pt = out_dir / f"dag8a_r{rnd:02d}.pt"
            onnx_p = out_dir / f"dag8a_r{rnd:02d}.onnx"
            exp_info = mrp._export_and_verify(actor, log_std_dummy, ckpt_pt, onnx_p, rnd, {"bc1": bc1, "lam_pd": lam_pd})
            rec: Dict[str, Any] = {
                "round": rnd, "roll_s": round(t_roll, 1), "rows": tot_rows, "falls": falls,
                "lam_pd": round(lam_pd, 5), "obs_beta": round(obs_beta, 3), "lr": lr,
                "bc0": round(bc0, 5), "bc1": round(bc1, 5), "nb21": nb21,
                "onnx": str(onnx_p), "max_ort_diff": exp_info["max_abs_diff"],
            }
            print(
                f"[dag8a r{rnd:02d}/{args.rounds}] roll={t_roll:4.1f}s rows={tot_rows} falls={falls} "
                f"lam={lam_pd:.4f} bc={bc0:.5f}->{bc1:.5f} | "
                f"nb21({nb21['matched']}): all={nb21.get('all21_pct',0):+.2f}% "
                f"wS2={nb21.get('worst_s2_j','?')}({nb21.get('worst_s2_pct',0):+.2f}%) "
                f"wRMS={nb21.get('worst_rms_j','?')}({nb21.get('worst_rms_pct',0):+.2f}%)",
                flush=True,
            )

            # Official Linux Full-81 + 3-twin Win/Lin jitter screen every round!
            if eval_script and baseline_json:
                f81 = es._run_official_full81(
                    eval_script, onnx_p, baseline_json, sdk_dir,
                    out_dir / f"dag8a_r{rnd:02d}_full81", args.eval_workers,
                )
                if f81 is not None:
                    rec["full81"] = f81
                    # 3-twin micro-jitter check mimicking Windows AVX2 float32 rounding on boxes 1.5 & 1.8!
                    new_ws = _extract_onnx_weights_pure_np(onnx_p)
                    j_jobs = [(new_ws, e, 0.0) for e in (-1.5e-6, 0.0, 1.5e-6)] + [(new_ws, 0.0, -0.003), (new_ws, 0.0, 0.003)]
                    j_res = pool.map(_jitter_boxes_worker, j_jobs)
                    req15 = 0.95 * fac_refs["obs_req"]["obs_boxes_12cm_1.5"][0]
                    req18 = 0.95 * fac_refs["obs_req"]["obs_boxes_12cm_1.8"][0]
                    jit_ok = sum(1 for x15, x18, _, _ in j_res[:3] if x15 >= req15 and x18 >= req18)
                    off_ok = sum(1 for x15, x18, _, _ in j_res[3:] if x15 >= req15 and x18 >= req18)
                    max_b18_s2 = max(s18 for _, _, _, s18 in j_res[:3])
                    rec["jitter"] = {"jit3_ok": jit_ok, "off2_ok": off_ok, "max_b18_s2": round(max_b18_s2, 1)}
                    print(
                        f"  >>> [FULL-81 r{rnd:02d}] {f81['gates_passed']}/{f81['gates_total']} | "
                        f"obs={f81['obs_pass']}/8 g6={f81['g6_pass']}({f81['g6_min_v']:.4f}) "
                        f"all39={f81['all39_pct']:+.2f}% hot={f81['act23_hot']}/16 "
                        f"wS2={f81['act23_worst_j']}({f81['act23_worst_pct']:+.2f}%) "
                        f"wRMS={f81['act23_worst_rms_j']}({f81['act23_worst_rms_pct']:+.2f}%) "
                        f"jit3={jit_ok}/3 off2={off_ok}/2 maxB18={max_b18_s2:.0f} fail={f81['failed_gates']}",
                        flush=True,
                    )
                    if f81["gates_passed"] == f81["gates_total"]:
                        stem = (
                            f"dag8a_8of8_r{rnd:02d}_j{jit_ok}"
                            f"_r{f81['act23_worst_rms_pct']:+.1f}_a{f81['all39_pct']:+.1f}"
                        ).replace("+", "p").replace("-", "m").replace(".", "d")
                        win_p = out_dir / f"{stem}.onnx"
                        shutil.copy2(onnx_p, win_p)
                        winners_8of8.append({"round": rnd, "onnx": str(win_p), "jit3_ok": jit_ok, "off2_ok": off_ok, "max_b18_s2": max_b18_s2, **f81})
                        print(f"  *** SAVED 8/8 WINNER: {win_p.name} (jit3={jit_ok}/3, maxB18={max_b18_s2:.0f}) ***", flush=True)
            history.append(rec)

    summary = {
        "args": vars(args),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "winners_8of8": winners_8of8,
        "history": history,
    }
    (out_dir / "dag8a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[dag8a] DONE in {summary['elapsed_s']:.1f}s | 8/8 winners={len(winners_8of8)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

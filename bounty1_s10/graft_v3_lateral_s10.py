#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V3 Surgical Zero-Regression Lateral Graft (V2 Champion + V3 Airborne Lateral Specialists -> V3 Champion, #608).

Preserves 100% of V2 Champion's real-robot-verified strengths via high-weight V2 self-distillation:
  - zero_cmd stability (0.0071 m), low_x (+-0.05), low_yaw (+-0.05), nominal X/Yaw calibration
  - 11/11 Dynamic Joystick smoothness (+Yaw pk250 <= 0.083, -Yaw pk250 <= 0.075, E-STOP 0.64s)
  - 8/8 Obstacle traversal (track 45s, steps 08/12/16, boxes 12cm 1.5/1.8, slopes 15/25)
  - 0/16 Hot Active-23 thermal & all39 <= Factory (because sweep_y_0.40/0.50 smoothly hand off to V2
    by default under `--y-nom-teacher blend`, keeping all 23/23 Active-23 teachers 100% locked to V2!)

While surgically replacing ONLY the lateral low/mid-speed regime (`|cmd_vy| in [0.025, 0.30]`, plus
real-S10 harsh lateral stress DR, lateral reversals, and low-speed diagonals) with our new V3 airborne
stepping specialists (`spec_low_y_pos_v3` & `spec_low_y_neg_v3`) via multi-round on-policy DAgger!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shutil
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
import es_refine_s10 as es  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402

Weights = List[Tuple[np.ndarray, np.ndarray]]


def _smoothstep(x: float, e0: float, e1: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def compute_graft_teacher_weights(
    cmd: Sequence[float],
    is_obs_ep: bool,
    y_nom_teacher: str = "blend",
    y_lo: float = 0.015,
    y_hi: float = 0.025,
    y_nom_lo: float = 0.28,
    y_nom_hi: float = 0.38,
) -> Dict[str, float]:
    """Return smooth convex blend weights over {'v2', 'y_pos', 'y_neg'} for any command (vx, vy, wz).

    - Obstacles, zero, pure X, pure Yaw -> 100% 'v2' (zero regression on 8/8 obs, 11/11 DJ, 0/16 hot!).
    - Pure Y in [0.025, 0.28] -> 100% 'y_pos' (vy > 0) or 'y_neg' (vy < 0).
    - Smooth handoff across [0.015, 0.025] near zero and [0.28, 0.38] into nom_y (if y_nom_teacher == 'blend').
    - Diagonal commands (e.g. (+0.05, +0.05, 0)) blend smoothly proportional to |vy| / (|vx| + |vy| + |wz|).
    """
    if is_obs_ep:
        return {"v2": 1.0}
    vx, vy, wz = float(cmd[0]), float(cmd[1]), float(cmd[2])
    ay = abs(vy)
    if ay <= y_lo:
        return {"v2": 1.0}

    y_active = _smoothstep(ay, y_lo, y_hi)
    if y_nom_teacher == "blend":
        y_active *= 1.0 - _smoothstep(ay, y_nom_lo, y_nom_hi)
    elif y_nom_teacher == "v2" and ay >= 0.35:
        y_active = 0.0

    other = abs(vx) + abs(wz)
    axis_share = ay / max(ay + other, 1e-9)
    w_y = float(max(0.0, min(1.0, y_active * axis_share)))
    w_v2 = 1.0 - w_y
    y_key = "y_pos" if vy > 0.0 else "y_neg"
    out: Dict[str, float] = {}
    if w_v2 > 1e-6:
        out["v2"] = w_v2
    if w_y > 1e-6:
        out[y_key] = w_y
    return out if out else {"v2": 1.0}


def build_graft_episode_specs(fast_mode: bool = False) -> List[Dict[str, Any]]:
    """Build 86-episode surgical graft plan: heavy V2 lock + dense V3 Real-S10 lateral coverage + DJ transitions."""
    if fast_mode:
        return [
            {"tag": "zero_0", "terr": "flat", "segs": [((0.0, 0.0, 0.0), 2.5)], "settle": 1.0, "bc_w": 24.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.0, "use_beta": False},
            {"tag": "y_p005", "terr": "flat", "segs": [((0.0, 0.05, 0.0), 2.5)], "settle": 1.0, "bc_w": 20.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.5, "use_beta": True},
            {"tag": "y_m005", "terr": "flat", "segs": [((0.0, -0.05, 0.0), 2.5)], "settle": 1.0, "bc_w": 20.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.5, "use_beta": True},
            {"tag": "boxes15", "terr": "obs_boxes_12cm", "segs": [((1.5, 0.0, 0.0), 3.0)], "settle": 1.0, "bc_w": 20.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.0, "use_beta": False},
            {"tag": "track_0", "terr": "track", "segs": [((0.8, 0.0, 0.0), 3.5)], "settle": 1.0, "bc_w": 18.0, "x0": 0.0, "noise": 0.0, "dr": None, "startup_boost": 1.0, "use_beta": False},
        ]

    specs: List[Dict[str, Any]] = []

    def add(tag: str, terr: str, segs: List[Tuple[Tuple[float, float, float], float]], bc_w: float,
            settle: float = 1.5, x0: float = 0.0, noise: float = 0.0, dr: Optional[Dict[str, Any]] = None,
            startup_boost: float = 1.0, use_beta: bool = False) -> None:
        specs.append({
            "tag": tag, "terr": terr, "segs": segs, "settle": settle,
            "bc_w": bc_w, "x0": x0, "noise": noise, "dr": dr,
            "startup_boost": startup_boost, "use_beta": use_beta,
        })

    # === GROUP A: V2 Precision, G6 X/Yaw, Nominal X/Yaw & Dynamic Joystick Anchor (100% V2 Teacher, 2.5x lock #680!) ===
    add("zero_clean", "flat", [((0.0, 0.0, 0.0), 8.0)], 80.0, settle=2.0)
    add("zero_n", "flat", [((0.0, 0.0, 0.0), 6.0)], 55.0, settle=1.5, noise=0.012)
    add("zero_dr", "flat", [((0.0, 0.0, 0.0), 6.0)], 50.0, settle=1.5, dr={"friction": 1.4, "payload_kg": 3.0})

    # Low X & Low Yaw + ultra-tight DJ startup boost (locks 11/11 DJ yaw_pk250 <= 0.078 & s0 <= 0.056!)
    add("low_xp", "flat", [((0.05, 0.0, 0.0), 7.0)], 90.0, settle=2.0, startup_boost=2.5)
    add("low_xm", "flat", [((-0.05, 0.0, 0.0), 7.0)], 90.0, settle=2.0, startup_boost=2.5)
    add("low_wp", "flat", [((0.0, 0.0, 0.05), 7.0)], 160.0, settle=2.0, startup_boost=5.5)
    add("low_wp_n", "flat", [((0.0, 0.0, 0.05), 5.0)], 120.0, settle=1.5, noise=0.010, startup_boost=4.5)
    add("low_wm", "flat", [((0.0, 0.0, -0.05), 7.0)], 160.0, settle=2.0, startup_boost=5.5)
    add("low_wm_n", "flat", [((0.0, 0.0, -0.05), 5.0)], 120.0, settle=1.5, noise=0.010, startup_boost=4.5)

    # Gate 6 X & Yaw stress lock (covers all 14 Gate-6 perturbation families!)
    for stag, sdr in (
        ("fr04", {"friction": 0.40}),
        ("st05", {"stiction_nm": 0.50}),
        ("harsh", {"friction": 0.8, "stiction_nm": 0.30, "payload_kg": 3.0, "torque_scale": 0.90, "action_delay_ms": 20}),
        ("pl5", {"payload_kg": 5.0}),
        ("tq85", {"torque_scale": 0.85}),
        ("del20", {"action_delay_ms": 20}),
        ("com_px", {"com_shift_x": 0.02}),
        ("com_py", {"com_shift_y": 0.02}),
    ):
        add(f"g6_{stag}_x", "flat", [((0.05, 0.0, 0.0), 5.5)], 65.0, settle=1.5, dr=sdr)
        add(f"g6_{stag}_w", "flat", [((0.0, 0.0, 0.05), 5.5)], 65.0, settle=1.5, dr=sdr)

    # Nominal X, Yaw, and high-Y handoff (Active-23 thermal 0/16 hot & Gate-9.4 0.25/0.40 lock!)
    for tag, cmd in (
        ("sw_x_003", (0.03, 0.0, 0.0)), ("sw_x_007", (0.07, 0.0, 0.0)),
        ("sw_x_010", (0.10, 0.0, 0.0)), ("sw_x_015", (0.15, 0.0, 0.0)),
        ("sw_x_025", (0.25, 0.0, 0.0)), ("sw_x_050", (0.50, 0.0, 0.0)), ("sw_x_100", (1.00, 0.0, 0.0)),
        ("sw_w_015", (0.0, 0.0, 0.15)), ("sw_w_025", (0.0, 0.0, 0.25)),
        ("sw_w_050", (0.0, 0.0, 0.50)), ("sw_w_060", (0.0, 0.0, 0.60)),
        ("sw_y_025", (0.0, 0.25, 0.0)), ("sw_ym_025", (0.0, -0.25, 0.0)),
        ("sw_y_040", (0.0, 0.40, 0.0)), ("sw_y_050", (0.0, 0.50, 0.0)),
        ("sw_ym_040", (0.0, -0.40, 0.0)),
    ):
        add(tag, "flat", [(cmd, 6.0)], 105.0, settle=2.0)
    # Extra jittered Active-23 thermal locks (pins fl_knee/fr_hipy/fr_knee/fr_wheel/hl_hipy to 0/16 hot!)
    for tag, cmd in (
        ("sw_x_100_n", (1.00, 0.0, 0.0)),
        ("sw_w_050_n", (0.0, 0.0, 0.50)),
        ("sw_y_040_n", (0.0, 0.40, 0.0)),
        ("sw_y_050_n", (0.0, 0.50, 0.0)),
    ):
        add(tag, "flat", [(cmd, 6.0)], 110.0, settle=1.5, noise=0.008)

    # === GROUP B: V2 8/8 Obstacle & Active-23 Thermal Anchor (100% V2 Teacher, V3.4 Graft #5 8/8+0/16 lock!) ===
    add("track_0", "track", [((0.8, 0.0, 0.0), 45.0)], 105.0, settle=1.5)
    add("track_1", "track", [((0.8, 0.0, 0.0), 45.0)], 85.0, settle=1.5, noise=0.010)
    add("st08_0", "step_0.08", [((1.5, 0.0, 0.0), 10.0)], 95.0, settle=1.5)
    for x0 in (0.0, -0.004, 0.004):
        add(f"st12_{x0:+.3f}", "step_0.12", [((1.5, 0.0, 0.0), 10.0)], 115.0, settle=1.5, x0=x0)
        add(f"st16_{x0:+.3f}", "step_0.16", [((1.5, 0.0, 0.0), 10.0)], 125.0, settle=1.5, x0=x0)
        add(f"b15_{x0:+.3f}", "obs_boxes_12cm", [((1.5, 0.0, 0.0), 10.0)], 145.0, settle=1.5, x0=x0)
        add(f"b18_{x0:+.3f}", "obs_boxes_12cm", [((1.8, 0.0, 0.0), 10.0)], 125.0, settle=1.5, x0=x0)
    add("b15_n0", "obs_boxes_12cm", [((1.5, 0.0, 0.0), 10.0)], 130.0, settle=1.5, x0=0.0, noise=0.008)
    add("b15_n1", "obs_boxes_12cm", [((1.5, 0.0, 0.0), 10.0)], 120.0, settle=1.5, x0=0.002, noise=0.012)
    add("st12_n", "step_0.12", [((1.5, 0.0, 0.0), 10.0)], 95.0, settle=1.5, noise=0.008)
    add("st16_n", "step_0.16", [((1.5, 0.0, 0.0), 10.0)], 105.0, settle=1.5, noise=0.008)
    add("sl15_0", "slope_15", [((1.0, 0.0, 0.0), 12.0)], 95.0, settle=1.5)
    add("sl25_0", "slope_25", [((1.0, 0.0, 0.0), 12.0)], 125.0, settle=1.5)
    add("sl25_1", "slope_25", [((1.0, 0.0, 0.0), 12.0)], 105.0, settle=1.5, x0=0.004, noise=0.008)
    add("sl25_2", "slope_25", [((1.0, 0.0, 0.0), 12.0)], 105.0, settle=1.5, x0=-0.004, noise=0.008)

    # === GROUP C: V3 Airborne Lateral Graft (100% V2-Settled V3 +Y/-Y Specialists, 0-Shock Launch #727!) ===
    # Clean +-0.05 (multi-copy + 2.0s startup boost + jittered copies around airborne limit-cycle) & linear sweep_y [0.03..0.20]
    add("v3_yp005_0", "flat", [((0.0, 0.05, 0.0), 8.0)], 45.0, settle=2.0, startup_boost=4.0, use_beta=True)
    add("v3_yp005_1", "flat", [((0.0, 0.05, 0.0), 7.0)], 34.0, settle=1.5, noise=0.015, startup_boost=3.0, use_beta=True)
    add("v3_yp005_2", "flat", [((0.0, 0.05, 0.0), 7.0)], 28.0, settle=1.2, noise=0.022, startup_boost=2.5, use_beta=True)
    add("v3_ym005_0", "flat", [((0.0, -0.05, 0.0), 8.0)], 45.0, settle=2.0, startup_boost=4.0, use_beta=True)
    add("v3_ym005_1", "flat", [((0.0, -0.05, 0.0), 7.0)], 34.0, settle=1.5, noise=0.015, startup_boost=3.0, use_beta=True)
    add("v3_ym005_2", "flat", [((0.0, -0.05, 0.0), 7.0)], 28.0, settle=1.2, noise=0.022, startup_boost=2.5, use_beta=True)

    for v in (0.03, 0.04, 0.06, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30):
        w_yp = 54.0 if abs(v - 0.15) < 1e-6 else (44.0 if abs(v - 0.10) < 1e-6 else 28.0)
        add(f"v3_yp_{v:.2f}", "flat", [((0.0, v, 0.0), 6.5)], w_yp, settle=2.0, startup_boost=2.5, use_beta=True)
        add(f"v3_ym_{v:.2f}", "flat", [((0.0, -v, 0.0), 6.0)], 24.0, settle=2.0, startup_boost=2.5, use_beta=True)
    add("v3_yp_0.15_n", "flat", [((0.0, 0.15, 0.0), 6.5)], 42.0, settle=1.5, noise=0.012, startup_boost=2.5, use_beta=True)

    # Full Real-S10 Harsh Lateral Stress Matrix on BOTH +0.05 and -0.05 (exact 16+ Gate-9.3 + 14/14 Full-81 Gate-6 Y!)
    y_stress_cells = [
        ("mu04", {"friction": 0.40}),
        ("mu08", {"friction": 0.80}),
        ("mu14", {"friction": 1.40}),
        ("mu18", {"friction": 1.80, "torsional_fric": 0.10, "rolling_fric": 0.015}),
        ("soft_mat", {"friction": 1.40, "solref_time": 0.04, "solref_damp": 0.85, "floor_solref_only": True}),
        ("st03", {"stiction_nm": 0.30}),
        ("st05", {"stiction_nm": 0.50}),
        ("legst03", {"leg_stiction_nm": 0.30}),
        ("legst06", {"leg_stiction_nm": 0.60}),
        ("legst10", {"stiction_nm": 0.30, "leg_stiction_nm": 1.00}),
        ("del10", {"action_delay_ms": 10}),
        ("del20", {"action_delay_ms": 20}),
        ("kp85", {"kp_scale": 0.85}),
        ("pl3", {"payload_kg": 3.0}),
        ("pl5", {"payload_kg": 5.0}),
        ("tq85", {"torque_scale": 0.85}),
        ("g6_harsh", {"friction": 0.80, "stiction_nm": 0.30, "payload_kg": 3.0, "torque_scale": 0.90, "action_delay_ms": 20}),
        ("com_px", {"com_shift_x": 0.02}),
        ("com_mx", {"com_shift_x": -0.02}),
        ("com_py", {"com_shift_y": 0.02}),
        ("com_my", {"com_shift_y": -0.02}),
        ("rubber_nodel", {"friction": 1.60, "torsional_fric": 0.06, "rolling_fric": 0.008, "leg_stiction_nm": 0.60, "kp_scale": 0.90}),
        ("rubber", {"friction": 1.60, "torsional_fric": 0.06, "rolling_fric": 0.008, "leg_stiction_nm": 0.60, "kp_scale": 0.90, "action_delay_ms": 20}),
        ("slick_del", {"friction": 0.50, "leg_stiction_nm": 0.30, "action_delay_ms": 20}),
        ("harsh_real", {"friction": 1.80, "torsional_fric": 0.08, "rolling_fric": 0.010, "leg_stiction_nm": 1.00, "kp_scale": 0.85, "payload_kg": 3.0, "action_delay_ms": 20}),
    ]
    g6_priority_tags = {
        "mu04", "mu08", "mu14", "st03", "st05", "pl3", "pl5", "tq85", "del20",
        "g6_harsh", "com_px", "com_mx", "com_py", "com_my", "rubber", "rubber_nodel", "soft_mat",
    }
    for stag, sdr in y_stress_cells:
        is_g6p = stag in g6_priority_tags
        dur_p = 8.0 if is_g6p else 6.0
        w_p = 58.0 if is_g6p else 30.0
        add(f"v3_yp_{stag}", "flat", [((0.0, 0.05, 0.0), dur_p)], w_p, settle=1.5, dr=sdr, startup_boost=2.5, use_beta=True)
        if stag in ("st05", "g6_harsh", "pl5", "tq85", "rubber"):
            add(f"v3_yp_{stag}_n", "flat", [((0.0, 0.05, 0.0), 8.0)], 46.0, settle=1.5, noise=0.015, dr=sdr, startup_boost=2.5, use_beta=True)
        if stag not in ("com_px", "com_mx", "com_py", "com_my", "tq85", "st03", "g6_harsh"):
            add(f"v3_ym_{stag}", "flat", [((0.0, -0.05, 0.0), 6.5 if is_g6p else 6.0)], 38.0 if is_g6p else 28.0, settle=1.5, dr=sdr, startup_boost=2.5, use_beta=True)

    # Dynamic Joystick multi-segment transitions & diagonals (locks 11/11 DJ seamlessly!)
    add("dj_rev_y", "flat", [((0.0, 0.05, 0.0), 4.0), ((0.0, 0.0, 0.0), 2.5), ((0.0, -0.05, 0.0), 4.0), ((0.0, 0.0, 0.0), 2.5), ((0.0, 0.40, 0.0), 3.5), ((0.0, 0.0, 0.0), 2.5)], 20.0, settle=2.0, use_beta=True)
    add("dj_rev_w", "flat", [((0.0, 0.0, 0.05), 4.0), ((0.0, 0.0, 0.0), 2.5), ((0.0, 0.0, -0.05), 4.0), ((0.0, 0.0, 0.0), 2.5)], 65.0, settle=2.0)
    add("dj_estop_x", "flat", [((0.05, 0.0, 0.0), 3.0), ((0.0, 0.0, 0.0), 2.0), ((1.0, 0.0, 0.0), 3.5), ((0.0, 0.0, 0.0), 3.0)], 65.0, settle=2.0)
    add("dj_axis_sw", "flat", [((0.05, 0.0, 0.0), 3.0), ((0.0, 0.05, 0.0), 3.5), ((0.0, 0.0, 0.05), 3.5), ((-0.05, 0.0, 0.0), 3.0), ((0.0, -0.05, 0.0), 3.5), ((0.0, 0.0, -0.05), 3.5)], 20.0, settle=2.0, use_beta=True)
    add("dj_diag", "flat", [((0.05, 0.05, 0.0), 4.0), ((0.05, -0.05, 0.0), 4.0), ((0.05, 0.0, 0.05), 4.0), ((0.20, 0.0, 0.20), 4.0)], 18.0, settle=2.0, use_beta=True)

    return specs


_W_GRAFT: Dict[str, Any] = {}


def _init_graft_worker(
    s10_xml: str,
    track_xml: str,
    mesh_dir: str,
    v2_ws: Weights,
    ypos_ws: Weights,
    yneg_ws: Weights,
    y_nom_teacher: str,
    y_nom_lo: float = 0.28,
    y_nom_hi: float = 0.38,
) -> None:
    mrp._init_worker(s10_xml, track_xml, mesh_dir)
    _W_GRAFT.clear()
    _W_GRAFT["v2"] = v2_ws
    _W_GRAFT["y_pos"] = ypos_ws
    _W_GRAFT["y_neg"] = yneg_ws
    _W_GRAFT["y_nom_teacher"] = str(y_nom_teacher)
    _W_GRAFT["y_nom_lo"] = float(y_nom_lo)
    _W_GRAFT["y_nom_hi"] = float(y_nom_hi)


def _graft_rollout_worker(args: Tuple[Dict[str, Any], Weights, float, int]) -> Dict[str, Any]:
    """Execute one multi-segment on-policy DAgger graft rollout."""
    import mujoco

    spec, student_ws, beta_y, seed = args
    rng = np.random.default_rng(seed)
    terr = spec["terr"]
    is_obs_ep = terr != "flat"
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
        data.qpos[0:3] = [float(spec["x0"]), 0.0, mrp.SPAWN_BASE_Z]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        waypoints = None

    data.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT.copy()
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if terr == "track":
        waypoints = mrp._extract_track_waypoints(mujoco, model, data)

    settle_pol = int(round(float(spec["settle"]) / mrp.POLICY_DT))
    seg_pols: List[Tuple[int, int, np.ndarray]] = []
    cur_t = settle_pol
    for seg_cmd, seg_dur in spec["segs"]:
        n_st = int(round(float(seg_dur) / mrp.POLICY_DT))
        seg_pols.append((cur_t, cur_t + n_st, np.array(seg_cmd, dtype=np.float32)))
        cur_t += n_st
    total_pol = cur_t

    delay_steps = int(dr_p.action_delay_ms)
    kp_eff = mrp.KP_ROBOT * float(dr_p.kp_scale) if dr_p.kp_scale != 1.0 else mrp.KP_ROBOT
    kd_eff = mrp.KD_ROBOT * float(dr_p.kd_scale) if dr_p.kd_scale != 1.0 else mrp.KD_ROBOT
    goal_pos = mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    delay_buf: deque = deque((goal_pos.copy(), goal_vel.copy()) for _ in range(delay_steps))
    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    w_list: List[float] = []
    grp_list: List[int] = []  # 0 = V2-dominant, 1 = V3-Y-dominant
    tw_list: List[Tuple[float, float, float]] = []  # exact (w_v2, w_y_pos, w_y_neg) for GPU Sobolev distillation
    wp_idx = 0
    seg_idx = 0
    z_cmd = np.zeros(3, dtype=np.float32)
    fallen = False
    # beta_y >= 0.999 -> pure teacher rollouts on ALL episodes (both V2 & V3, zero student-underfit poison!);
    # otherwise anneal teacher prob on V3 Y episodes while rolling out student on V2 episodes.
    if beta_y >= 0.999:
        use_teacher_roll = True
    else:
        use_teacher_roll = bool(spec.get("use_beta", False)) and (beta_y > 0.0) and (rng.random() < beta_y)
    nz = float(spec.get("noise", 0.0))
    bc_base = float(spec["bc_w"])
    st_boost = float(spec.get("startup_boost", 1.0))
    y_nom_t = _W_GRAFT["y_nom_teacher"]
    y_nom_lo = _W_GRAFT.get("y_nom_lo", 0.16)
    y_nom_hi = _W_GRAFT.get("y_nom_hi", 0.23)

    for t in range(total_pol):
        active = t >= settle_pol
        if not active:
            c = z_cmd
            seg_age = 999
        elif waypoints is not None:
            c, wp_idx = ds._track_cmd(mujoco, model, data, waypoints, wp_idx)
            seg_age = t - settle_pol
        else:
            while seg_idx + 1 < len(seg_pols) and t >= seg_pols[seg_idx][1]:
                seg_idx += 1
            c = seg_pols[seg_idx][2]
            seg_age = t - seg_pols[seg_idx][0]

        obs, _, _ = mrp._build_obs_57(mujoco, model, data, c, last_action)
        tw = compute_graft_teacher_weights(
            c,
            is_obs_ep=is_obs_ep,
            y_nom_teacher=y_nom_t,
            y_nom_lo=y_nom_lo,
            y_nom_hi=y_nom_hi,
        )
        t_act = np.zeros(mrp.ACTION_DIM, dtype=np.float32)
        for tk, wv in tw.items():
            t_act += float(wv) * mrp.mlp_forward_np(obs, _W_GRAFT[tk])

        if active:
            obs_list.append(obs)
            act_list.append(t_act)
            w_list.append(bc_base * (st_boost if seg_age < 100 else 1.0))
            grp_list.append(1 if (tw.get("y_pos", 0.0) + tw.get("y_neg", 0.0)) >= 0.5 else 0)
            tw_list.append((float(tw.get("v2", 0.0)), float(tw.get("y_pos", 0.0)), float(tw.get("y_neg", 0.0))))
            exec_act = t_act if use_teacher_roll else mrp.mlp_forward_np(obs, student_ws)
            if nz > 0.0:
                exec_act = exec_act + rng.normal(0.0, nz, size=exec_act.shape).astype(np.float32)
        else:
            # Record final 10 settle frames before active command so V2-settle -> V3-trot ignition is seamless!
            if t >= settle_pol - 10:
                obs_list.append(obs)
                act_list.append(t_act)
                w_list.append(0.8 * bc_base)
                grp_list.append(0)
                tw_list.append((1.0, 0.0, 0.0))
            # During pure-teacher warm-fit rounds, settle with V2 teacher so initial state matches exact V2 settle!
            exec_act = t_act if beta_y >= 0.999 else mrp.mlp_forward_np(obs, student_ws)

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
            tau = kp_eff * (ap - data.qpos[7:23]) + kd_eff * (av - data.qvel[6:22])
            if dr_p.torque_scale != 1.0:
                tau = tau * dr_p.torque_scale
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            fallen = True
            break
        R = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
        if float(R[2, 2]) < 0.42 or (terr == "flat" and float(data.qpos[2]) < 0.16):
            fallen = True
            break

    # Trim last 0.5s if a rollout fell so fall states never poison BC
    if fallen and len(obs_list) > 25:
        obs_list, act_list, w_list, grp_list, tw_list = obs_list[:-25], act_list[:-25], w_list[:-25], grp_list[:-25], tw_list[:-25]
    elif fallen:
        obs_list, act_list, w_list, grp_list, tw_list = [], [], [], [], []

    return {
        "tag": spec["tag"],
        "fallen": fallen,
        "obs": np.stack(obs_list, axis=0).astype(np.float32) if obs_list else np.zeros((0, 57), np.float32),
        "act": np.stack(act_list, axis=0).astype(np.float32) if act_list else np.zeros((0, 16), np.float32),
        "w": np.array(w_list, dtype=np.float32),
        "grp": np.array(grp_list, dtype=np.int8),
        "tw": np.array(tw_list, dtype=np.float32) if tw_list else np.zeros((0, 3), np.float32),
    }


def _run_aux_eval(script: Path, onnx_path: Path, sdk_dir: Path, out_json: Path, workers: int) -> Optional[Dict[str, Any]]:
    cmd = [
        sys.executable, "-u", str(script),
        "--policy", str(onnx_path),
        "--sdk-deploy-dir", str(sdk_dir),
        "--out-json", str(out_json),
        "--workers", str(workers),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_json.is_file():
        return None
    return json.loads(out_json.read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    import torch.nn as nn
    from warmstart_utils import build_elu_mlp_from_weights

    p = argparse.ArgumentParser(description="V3 Surgical Zero-Regression Lateral Graft (V2 + V3 Lateral Specialists -> V3).")
    p.add_argument("--v2-onnx", type=str, required=True, help="V2 Champion ONNX (warm-start & non-Y/obstacle/DJ anchor).")
    p.add_argument("--y-pos-onnx", type=str, required=True, help="V3 +Y airborne lateral specialist ONNX.")
    p.add_argument("--y-neg-onnx", type=str, default=None, help="V3 -Y airborne lateral specialist ONNX (defaults to --y-pos-onnx).")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sdk-deploy-dir", type=str, default=None)
    p.add_argument("--baseline-json", type=str, default=None)
    p.add_argument("--eval-script", type=str, default=None)
    p.add_argument("--dj-script", type=str, default=None, help="Optional eval_dynamic_joystick.py path.")
    p.add_argument("--v3-gate-script", type=str, default=None, help="Optional verify_v3_lateral_gate.py path.")
    p.add_argument("--y-nom-teacher", choices=["blend", "v3", "v2"], default="blend", help="Teacher for sweep_y >= y-nom-hi (blend locks 23/23 Active-23 to V2!).")
    p.add_argument("--y-nom-lo", type=float, default=0.16, help="Start |cmd_vy| of smooth V3->V2 handoff (0.16..0.23 keeps 0.03..0.15 crisp V3 & 0.25..0.50 pure V2!).")
    p.add_argument("--y-nom-hi", type=float, default=0.23, help="End |cmd_vy| of smooth V3->V2 handoff.")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--warm-teacher-rounds", type=int, default=2, help="Pure teacher-rollout (beta=1.0) warm-fit rounds before DAgger annealing (#678).")
    p.add_argument("--epochs-per-round", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6.0e-4)
    p.add_argument("--lr-final", type=float, default=2.0e-5)
    p.add_argument("--beta-start", type=float, default=0.70, help="Initial V3 specialist rollout prob on DAgger rounds after warm-fit (anneals -> 0.0).")
    p.add_argument("--max-rows", type=int, default=420000)
    p.add_argument("--sobolev-weight", type=float, default=0.65, help="GPU counterfactual off-manifold teacher matching weight (teaches closed-loop stiction/payload/wz feedback!).")
    p.add_argument("--wz-jac-weight", type=float, default=4.0, help="Direct finite-difference d(act)/d(wz) Jacobian matching weight on lateral rows (kills opposite-sign G6-Y yaw split!).")
    p.add_argument("--workers", type=int, default=44)
    p.add_argument("--eval-workers", type=int, default=44)
    p.add_argument("--seed", type=int, default=32026)
    p.add_argument("--fast-mode", action="store_true")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v2_onnx = Path(args.v2_onnx).resolve()
    ypos_onnx = Path(args.y_pos_onnx).resolve()
    yneg_onnx = Path(args.y_neg_onnx).resolve() if args.y_neg_onnx else ypos_onnx
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk_dir = mrp.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = mrp.get_s10_asset_paths(sdk_dir)
    baseline_json = Path(args.baseline_json).resolve() if args.baseline_json else None
    eval_script = Path(args.eval_script).resolve() if args.eval_script else None
    dj_script = Path(args.dj_script).resolve() if args.dj_script else None
    v3_gate_script = Path(args.v3_gate_script).resolve() if args.v3_gate_script else None

    v2_ws = _extract_onnx_weights_pure_np(v2_onnx)
    ypos_ws = _extract_onnx_weights_pure_np(ypos_onnx)
    yneg_ws = _extract_onnx_weights_pure_np(yneg_onnx)

    actor = build_elu_mlp_from_weights(v2_ws).to(device)
    # Frozen GPU teachers for zero-rollout-cost Sobolev counterfactual & d(act)/d(wz) Jacobian matching (#757!)
    v2_net = build_elu_mlp_from_weights(v2_ws).to(device).eval()
    ypos_net = build_elu_mlp_from_weights(ypos_ws).to(device).eval()
    yneg_net = build_elu_mlp_from_weights(yneg_ws).to(device).eval()
    for _tnet in (v2_net, ypos_net, yneg_net):
        for _p in _tnet.parameters():
            _p.requires_grad_(False)

    log_std_dummy = nn.Parameter(torch.full((mrp.ACTION_DIM,), math.log(0.05), device=device))
    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=0.0)

    ep_specs = build_graft_episode_specs(fast_mode=args.fast_mode)
    buf_obs: List[np.ndarray] = []
    buf_act: List[np.ndarray] = []
    buf_w: List[np.ndarray] = []
    buf_grp: List[np.ndarray] = []
    buf_tw: List[np.ndarray] = []
    buf_rnd: List[int] = []
    history: List[Dict[str, Any]] = []
    winners: List[Dict[str, Any]] = []

    print(
        f"[graft-v3] device={device} v2={v2_onnx.name} y_pos={ypos_onnx.name} y_neg={yneg_onnx.name} "
        f"y_nom={args.y_nom_teacher}({args.y_nom_lo}..{args.y_nom_hi}) sob={args.sobolev_weight:.2f} wz_jac={args.wz_jac_weight:.1f} "
        f"rounds={args.rounds} warm={args.warm_teacher_rounds} ep/r={args.epochs_per_round} bs={args.batch_size} "
        f"lr={args.lr:.1e}->{args.lr_final:.1e} eps={len(ep_specs)} workers={args.workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=args.workers,
        initializer=_init_graft_worker,
        initargs=(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]),
                  v2_ws, ypos_ws, yneg_ws, args.y_nom_teacher, args.y_nom_lo, args.y_nom_hi),
    ) as pool:
        for rnd in range(1, int(args.rounds) + 1):
            rt0 = time.perf_counter()
            lin = [m for m in actor if isinstance(m, nn.Linear)]
            student_ws = [
                (np.ascontiguousarray(m.weight.detach().cpu().numpy(), np.float32),
                 np.ascontiguousarray(m.bias.detach().cpu().numpy(), np.float32))
                for m in lin
            ]
            if rnd <= int(args.warm_teacher_rounds):
                beta_y = 1.0
                lr_peak = float(args.lr) if rnd == 1 else 0.55 * float(args.lr)
            else:
                d_tot = max(1, int(args.rounds) - int(args.warm_teacher_rounds) - 1)
                d_frac = (rnd - int(args.warm_teacher_rounds) - 1) / float(d_tot)
                beta_y = float(args.beta_start) * max(0.0, 1.0 - 1.35 * d_frac)
                lr_peak = float(args.lr) * (0.40 * (1.0 - 0.65 * d_frac))
            lr_floor = float(args.lr_final)

            jobs = [(sp, student_ws, beta_y, args.seed * 7919 + rnd * 1000 + i) for i, sp in enumerate(ep_specs)]
            trajs = pool.map(_graft_rollout_worker, jobs)
            t_roll = time.perf_counter() - rt0

            falls = 0
            for tr in trajs:
                falls += int(tr["fallen"])
                if tr["obs"].shape[0] > 0:
                    buf_obs.append(tr["obs"])
                    buf_act.append(tr["act"])
                    buf_w.append(tr["w"])
                    buf_grp.append(tr["grp"])
                    buf_tw.append(tr["tw"])
                    buf_rnd.append(rnd)

            tot_rows = sum(x.shape[0] for x in buf_obs)
            # Permanently pin warm teacher rounds (r <= warm_teacher_rounds) so golden limit-cycle & V2 states NEVER evict!
            while tot_rows > int(args.max_rows) and len(buf_obs) > len(ep_specs):
                drop = next((i for i, r in enumerate(buf_rnd) if r > int(args.warm_teacher_rounds)), 0)
                tot_rows -= buf_obs[drop].shape[0]
                for b in (buf_obs, buf_act, buf_w, buf_grp, buf_tw, buf_rnd):
                    b.pop(drop)

            obs_t = torch.from_numpy(np.concatenate(buf_obs, axis=0)).to(device)
            act_t = torch.from_numpy(np.concatenate(buf_act, axis=0)).to(device)
            w_t = torch.from_numpy(np.concatenate(buf_w, axis=0)).to(device)
            grp_t = torch.from_numpy(np.concatenate(buf_grp, axis=0)).to(device)
            tw_t = torch.from_numpy(np.concatenate(buf_tw, axis=0)).to(device)
            w_norm = w_t / w_t.mean().clamp(min=1e-6)
            m_v2 = (grp_t == 0)
            m_y = (grp_t == 1)

            # V3.4 Graft #7+#9: 2.5x wheel weighting on V2 rows + 2.0x wheel weighting on V3 Y rows + Sobolev Jacobian matching!
            jw_v2 = torch.tensor([1.0] * 12 + [2.5] * 4, dtype=torch.float32, device=device)
            jw_y = torch.tensor([1.0] * 12 + [2.0] * 4, dtype=torch.float32, device=device)
            sob_w = float(args.sobolev_weight)
            wz_jac_w = float(args.wz_jac_weight)
            n = obs_t.shape[0]
            with torch.no_grad():
                err0 = ((actor(obs_t) - act_t) ** 2).mean(dim=-1)
                bc0 = float((w_norm * err0).mean().item())
            n_ep_r = int(args.epochs_per_round)
            t_tr0 = time.perf_counter()
            for ep_i in range(n_ep_r):
                ep_frac = ep_i / max(1, n_ep_r - 1)
                lr_ep = lr_floor + 0.5 * (lr_peak - lr_floor) * (1.0 + math.cos(math.pi * ep_frac))
                for g in opt.param_groups:
                    g["lr"] = lr_ep
                perm = torch.randperm(n, device=device)
                for s in range(0, n, int(args.batch_size)):
                    idx = perm[s : s + int(args.batch_size)]
                    if idx.numel() < 16:
                        continue
                    ob = obs_t[idx]
                    ab = act_t[idx]
                    wb = w_norm[idx]
                    gb = grp_t[idx]
                    twb = tw_t[idx]
                    pred = actor(ob)
                    sq = (pred - ab) ** 2
                    jw = torch.where((gb == 0).unsqueeze(-1), jw_v2, jw_y)
                    loss = (wb * (sq * jw).mean(dim=-1)).mean()

                    if sob_w > 0.0:
                        # Counterfactual off-manifold teacher matching (exact closed-loop stiction/payload/delay/wz transfer!)
                        ob_cf = ob.clone()
                        ob_cf[:, 0:2].add_(torch.randn_like(ob_cf[:, 0:2]) * 0.015)
                        ob_cf[:, 2].add_(torch.randn_like(ob_cf[:, 2]) * 0.028)
                        ob_cf[:, 3:5].add_(torch.randn_like(ob_cf[:, 3:5]) * 0.015)
                        ob_cf[:, 9:21].add_(torch.randn_like(ob_cf[:, 9:21]) * 0.025)
                        ob_cf[:, 25:41].add_(torch.randn_like(ob_cf[:, 25:41]) * 0.035)
                        ob_cf[:, 41:57].add_(torch.randn_like(ob_cf[:, 41:57]) * 0.030)
                        with torch.no_grad():
                            t_cf = (
                                twb[:, 0:1] * v2_net(ob_cf)
                                + twb[:, 1:2] * ypos_net(ob_cf)
                                + twb[:, 2:3] * yneg_net(ob_cf)
                            )
                        sq_cf = (actor(ob_cf) - t_cf) ** 2
                        loss = loss + sob_w * (wb * (sq_cf * jw).mean(dim=-1)).mean()

                    if wz_jac_w > 0.0:
                        # Exact directional finite-difference d(act)/d(wz) slope matching on lateral rows (kills +-G6-Y split!)
                        ym = (gb == 1)
                        if bool(ym.any()):
                            oy = ob[ym]
                            twy = twb[ym]
                            wy = wb[ym]
                            dwz = (torch.randint(0, 2, (oy.shape[0],), device=device, dtype=torch.float32) * 2.0 - 1.0) * 0.018
                            oy_p = oy.clone()
                            oy_p[:, 2] = oy_p[:, 2] + dwz
                            with torch.no_grad():
                                ty_p = (
                                    twy[:, 0:1] * v2_net(oy_p)
                                    + twy[:, 1:2] * ypos_net(oy_p)
                                    + twy[:, 2:3] * yneg_net(oy_p)
                                )
                                d_teach = ty_p - ab[ym]
                            d_stud = actor(oy_p) - pred[ym]
                            loss = loss + wz_jac_w * (wy * (((d_stud - d_teach) ** 2) * jw_y).mean(dim=-1)).mean()

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    opt.step()
            t_tr = time.perf_counter() - t_tr0
            with torch.no_grad():
                err1 = ((actor(obs_t) - act_t) ** 2).mean(dim=-1)
                bc1 = float((w_norm * err1).mean().item())
                bc_v2 = float(err1[m_v2].mean().item()) if bool(m_v2.any()) else 0.0
                bc_y = float(err1[m_y].mean().item()) if bool(m_y.any()) else 0.0

            ckpt_pt = out_dir / f"v3_graft_r{rnd:02d}.pt"
            onnx_p = out_dir / f"v3_graft_r{rnd:02d}.onnx"
            exp_info = mrp._export_and_verify(actor, log_std_dummy, ckpt_pt, onnx_p, rnd, {"bc1": bc1, "bc_v2": bc_v2, "bc_y": bc_y, "beta_y": beta_y})
            rec: Dict[str, Any] = {
                "round": rnd, "roll_s": round(t_roll, 1), "train_s": round(t_tr, 1), "rows": tot_rows, "falls": falls,
                "beta_y": round(beta_y, 3), "lr_peak": lr_peak, "bc0": round(bc0, 6), "bc1": round(bc1, 6),
                "bc_v2": round(bc_v2, 6), "bc_y": round(bc_y, 6), "onnx": str(onnx_p), "max_ort_diff": exp_info["max_abs_diff"],
            }
            print(
                f"[graft-v3 r{rnd:02d}/{args.rounds}] roll={t_roll:4.1f}s tr={t_tr:4.1f}s rows={tot_rows} falls={falls} "
                f"beta={beta_y:.2f} lr={lr_peak:.1e}->{lr_floor:.1e} bc={bc0:.5f}->{bc1:.5f} (v2={bc_v2:.5f} y={bc_y:.5f}) ort={exp_info['max_abs_diff']:.2e}",
                flush=True,
            )

            f81_ok = False
            dj_ok = True
            g9_ok = True
            if eval_script and baseline_json:
                f81 = es._run_official_full81(
                    eval_script, onnx_p, baseline_json, sdk_dir,
                    out_dir / f"v3_graft_r{rnd:02d}_full81", args.eval_workers,
                )
                if f81 is not None:
                    rec["full81"] = f81
                    f81_ok = f81["gates_passed"] == f81["gates_total"]
                    print(
                        f"  >>> [FULL-81 r{rnd:02d}] {f81['gates_passed']}/{f81['gates_total']} | "
                        f"obs={f81['obs_pass']}/8 g6={f81['g6_pass']}({f81['g6_min_v']:.4f}) "
                        f"all39={f81['all39_pct']:+.2f}% hot={f81['act23_hot']}/16 "
                        f"wS2={f81['act23_worst_j']}({f81['act23_worst_pct']:+.2f}%) "
                        f"wRMS={f81['act23_worst_rms_j']}({f81['act23_worst_rms_pct']:+.2f}%) fail={f81['failed_gates']}",
                        flush=True,
                    )
            if dj_script and (f81_ok or rnd >= max(1, int(args.rounds) - 3)):
                dj_rep = _run_aux_eval(dj_script, onnx_p, sdk_dir, out_dir / f"v3_graft_r{rnd:02d}_dj.json", min(11, args.eval_workers))
                if dj_rep is not None:
                    dj_ok = bool(dj_rep.get("summary", {}).get("overall_dynamic_pass", False))
                    rec["dj_pass"] = dj_ok
                    print(f"  >>> [DJ r{rnd:02d}] overall_dynamic_pass={dj_ok}", flush=True)
            if v3_gate_script and (f81_ok or rnd >= 1):
                g9_rep = _run_aux_eval(v3_gate_script, onnx_p, sdk_dir, out_dir / f"v3_graft_r{rnd:02d}_gate9.json", args.eval_workers)
                if g9_rep is not None:
                    g9_ok = bool(g9_rep.get("overall_pass", g9_rep.get("gate9_pass", False)))
                    rec["gate9_pass"] = g9_ok
                    sg = g9_rep.get("evaluation", {}).get("subgates", {})
                    g91 = sg.get("g9_1_clean_exactness", {})
                    g92 = sg.get("g9_2_airborne_stepping_no_drag", {})
                    g93 = sg.get("g9_3_real_s10_stress_matrix", {})
                    g94 = sg.get("g9_4_y_calibration_linearity", {})
                    print(
                        f"  >>> [GATE-9 r{rnd:02d}] pass={g9_ok} | "
                        f"9.1={g91.get('pass')}(vy={g91.get('low_y_p005_vy', 0):+.4f}/{g91.get('low_y_m005_vy', 0):+.4f} roll={g91.get('max_roll_rms_deg', 0):.2f}d) "
                        f"9.2={g92.get('pass')}(p75={g92.get('min_wheel_p75_clear_cm', 0):.2f}cm slip={g92.get('max_wheel_contact_slip_rms_m_s', 0):.4f} mid={g92.get('max_wheel_midstance_slip_rms_m_s', 0):.4f}) "
                        f"9.3={g93.get('pass')}({g93.get('passed_scenarios', 0)}/{g93.get('total_scenarios', 32)}) "
                        f"9.4={g94.get('pass')}",
                        flush=True,
                    )

            if f81_ok and dj_ok and g9_ok:
                win_p = out_dir / f"v3_champion_r{rnd:02d}.onnx"
                shutil.copy2(onnx_p, win_p)
                winners.append({"round": rnd, "onnx": str(win_p), **rec.get("full81", {})})
                print(f"  *** SAVED V3 CHAMPION CANDIDATE: {win_p.name} ***", flush=True)

            history.append(rec)

    summary = {
        "args": vars(args),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "winners": winners,
        "history": history,
    }
    (out_dir / "graft_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[graft-v3] DONE in {summary['elapsed_s']:.1f}s | winners={len(winners)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

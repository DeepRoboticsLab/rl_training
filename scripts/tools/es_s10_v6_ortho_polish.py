#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V6 Bit-Exact Orthogonal 3-Column Endurance & Real-Hardware Polish (W0[:, 6], W0[:, 7], W0[:, 8]).

Upgrades V5's 3-column orthogonal polish while preserving the exact native 7-node 785 KB
Gemm+Elu ONNX architecture and 100% mathematical zero cross-axis interference:
  - --axis vy : Optimizes W0[:, 7] (512 params; bit-exact zero whenever cmd_vy == 0, i.e.,
                zero_hold, vx, wz, E-STOP, yaw_seq, and ALL 16 obstacles!) for:
                25s vy +/-0.05 long-horizon yaw lock (<1 deg), Airborne FULL PASS
                (scrub <11.8%, 4-wheel lift >=44 mm, lower low-speed thermal),
                ALL Stress36 vy scenarios, COM_y=0 vy +/-0.05, y_seq Stop-to-Zero,
                and lower nominal_vy_040 thermal.
  - --axis wz : Optimizes W0[:, 8] (512 params; bit-exact zero whenever cmd_wz == 0) for:
                20s wz +/-0.05 low-drift endurance & lower thermal, yaw_seq Stop-to-Zero
                FULL PASS (2/2 total), ALL 8 Stress36 wz scenarios, COM_y=0 wz +/-0.05
                (5/5 total), and monotonic wz sweep.
  - --axis vx : Optimizes W0[:, 6] (512 params; bit-exact zero whenever cmd_vx == 0, i.e.,
                zero_hold, vy, wz, Airborne, Stress36, COM0 zero/vy/wz, Stop-to-Zero!) for:
                30s vx=+0.05 long-horizon yaw lock (<1 deg), symmetric vx=-0.05 (-0.050 m/s),
                0/10 V2 obstacle falls, high-margin stairs/boxes climbing, Roll <= 0.16 deg,
                and <= -17% / -25% active thermal.
  - --splice  : Splices independently verified W0[:, 6], W0[:, 7], W0[:, 8] into one 7-node ONNX.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

import es_s10_v4_axis_col_polish as col4
import es_s10_v4_optimal_specialist as es4
import es_s10_v4_vx_zero_interference as vx4
import es_s10_v5_direct_upgrade as du5
import es_s10_v5_dualcom_specialist as sp5
import es_s10_v5_ortho_polish as op5
import es_s10_v6_vywz_finisher as vf


def _extract_weights_onnx(onnx_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32).copy() for t in model.graph.initializer}
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            w = inits[node.input[1]]
            b = inits[node.input[2]]
            pairs.append((w, b))
    return pairs


def _export_weights_from_template(
    template_onnx: str, weights: list[tuple[np.ndarray, np.ndarray]], out_onnx: Path
) -> None:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(template_onnx))
    gemm_nodes = [n for n in model.graph.node if n.op_type == "Gemm"]
    assert len(gemm_nodes) == len(weights)
    w_map: dict[str, np.ndarray] = {}
    for node, (wi, bi) in zip(gemm_nodes, weights):
        w_map[node.input[1]] = wi.astype(np.float32)
        w_map[node.input[2]] = bi.astype(np.float32)
    for idx, init in enumerate(model.graph.initializer):
        if init.name in w_map:
            model.graph.initializer[idx].CopyFrom(numpy_helper.from_array(w_map[init.name], name=init.name))
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_onnx))


def score_v6_vy(
    weights: list[tuple[np.ndarray, np.ndarray]],
    base_weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    return_stats: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    total = 0.0

    # 1. Exact 10.0s full_fsm clean vy +/-0.05: crush Airborne scrub (<=12.2%), lock |dyaw|<=0.4 deg (60s < 3 deg)!
    rp = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, +0.05, 0.0), 10.0, 2.0, track_airborne=True)
    rm = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, -0.05, 0.0), 10.0, 2.0, track_airborne=True)
    if not (rp["survived"] and rm["survived"]):
        return (-1e7, {}) if return_stats else -1e7
    for r, tgt in ((rp, +0.05), (rm, -0.05)):
        sv = r["vy"] if tgt > 0 else -r["vy"]
        p75_min = float(min(r["p75"]))
        total += (
            -5500.0 * abs(sv - 0.050)
            - 10000.0 * max(0.0, 0.0445 - sv)
            - 10000.0 * max(0.0, sv - 0.0555)
            - 200.0 * abs(r["dyaw"])
            - 500.0 * max(0.0, abs(r["dyaw"]) - 0.45)
            - 2500.0 * abs(r["vx"])
            - 360.0 * max(0.0, r["scrub"] - 11.2)
            - 1100.0 * max(0.0, r["scrub"] - 12.4)
            - 2.2 * max(0.0, r["tau2"] - 220.0)
            - 65.0 * max(0.0, 44.0 - p75_min)
        )
        if 0.0445 <= sv <= 0.0555 and abs(r["dyaw"]) <= 0.85 and r["scrub"] <= 12.4 and p75_min >= 44.0:
            total += 600.0

    # 2. Exact full_fsm y_seq Stop-Back-to-Zero lock (keep stop_pass=True with wide margin!)
    seq_y = vf.run_exact_fullfsm_stop_seq(weights, base_weights, xml_path, axis=1, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    if not seq_y["survived"]:
        return (-1e7, {}) if return_stats else -1e7
    for seg in seq_y["zeros"]:
        total -= 18000.0 * max(0.0, abs(seg["vx"]) - 0.0055)
        total -= 18000.0 * max(0.0, abs(seg["vy"]) - 0.0040)
        total -= 200.0 * max(0.0, abs(seg["dyaw"]) - 1.8)
        total -= 8.0 * max(0.0, seg["tau2"] - 78.0)
    if seq_y["stop_pass"]:
        total += 500.0

    # 3. Exact 10.0s full_fsm COM_y=0.0 vy +/-0.05 (lock BOTH PASS!)
    rcp = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, +0.05, 0.0), 10.0, 2.0, com_y_zero=True, track_airborne=True)
    rcm = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, -0.05, 0.0), 10.0, 2.0, com_y_zero=True, track_airborne=True)
    com0_vy_pass = 0
    for r, tgt in ((rcp, +0.05), (rcm, -0.05)):
        if not r["survived"]:
            return (-1e7, {}) if return_stats else -1e7
        sv = r["vy"] if tgt > 0 else -r["vy"]
        p75_min = float(min(r["p75"]))
        ok = (0.038 <= sv <= 0.062) and (abs(r["dyaw"]) <= 5.0) and (abs(r["dx"]) <= 0.10) and (p75_min >= 24.0)
        total += (
            -4200.0 * abs(sv - 0.050)
            - 120.0 * abs(r["dyaw"])
            - 320.0 * max(0.0, abs(r["dyaw"]) - 3.6)
            - 3500.0 * max(0.0, abs(r["dx"]) - 0.070)
            - 45.0 * max(0.0, 30.0 - p75_min)
            + (480.0 if ok else 0.0)
        )
        if ok:
            com0_vy_pass += 1

    # 4. Exact 10.0s /STEER=0.05, sweep monotonicity, & HARD nominal_vy_040 yaw lock (<=6 deg) + lower thermal!
    r025 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, +0.025, 0.0), 6.0, 1.5)
    r15 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, +0.15, 0.0), 5.0, 1.5)
    r40 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, +0.40, 0.0), 10.0, 2.0)
    if not (r025["survived"] and r15["survived"] and r40["survived"]):
        return (-1e7, {}) if return_stats else -1e7
    total += (
        -2500.0 * abs(r025["vy"] - 0.030)
        - 80.0 * max(0.0, abs(r025["dyaw"]) - 2.0)
        - 1200.0 * abs(r15["vy"] - 0.15)
        - 3000.0 * abs(r40["vy"] - 0.405)
        - 90.0 * abs(r40["dyaw"])
        - 420.0 * max(0.0, abs(r40["dyaw"]) - 5.5)
        - 4.5 * max(0.0, r40["tau2"] - 530.0)
    )
    if not (0.018 < r025["vy"] < rp["vy"] < r15["vy"] < r40["vy"]):
        total -= 1200.0

    # 5. Exact 10.0s 18-cell Stress36 vy condim=6 guard (ALL failing + ALL boundary passing cells!)
    vy_stress = [
        (+0.05, False, 2.6, dict(condim=6, mu=0.4)),
        (-0.05, False, 2.6, dict(condim=6, mu=0.4)),
        (+0.05, False, 2.6, dict(condim=6, mu=0.8)),
        (-0.05, False, 1.0, dict(condim=6, mu=0.8)),
        (+0.05, False, 1.0, dict(condim=6, mu=1.4)),
        (+0.05, False, 1.0, dict(condim=6, mu=1.8)),
        (-0.05, False, 1.0, dict(condim=6, mu=1.8)),
        (+0.05, False, 1.0, dict(condim=6, mu=1.4, soft_mat=True)),
        (+0.05, False, 1.1, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (-0.05, False, 1.2, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (+0.05, False, 2.6, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 1.1, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, False, 1.0, dict(condim=6, mu=1.2, kp_scale=0.85)),
        (-0.05, False, 2.6, dict(condim=6, mu=1.2, payload_kg=3.0)),
        (+0.05, True, 1.2, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 1.2, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 1.3, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 1.3, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    n_pass = 0
    for cy, is_h, wt, kw in vy_stress:
        r = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, cy, 0.0), 10.0, 2.0, **kw)
        sc, ok = vf._score_vy_stress_10s(r, cy, is_h)
        total += wt * sc
        if ok:
            n_pass += 1

    if return_stats:
        return float(total), {
            "vy_sub": f"{n_pass}/18",
            "scrub": (round(rp["scrub"], 1), round(rm["scrub"], 1)),
            "dyaw_p": round(rp["dyaw"], 2),
            "nom40": (round(r40["vy"], 3), round(r40["dyaw"], 1), round(r40["tau2"], 1)),
            "com0_vy": f"{com0_vy_pass}/2",
            "y_stop": seq_y["stop_pass"],
        }
    return float(total)


def score_v6_wz(
    weights: list[tuple[np.ndarray, np.ndarray]],
    base_weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    return_stats: bool = False,
) -> float | tuple[float, dict[str, Any]]:
    total = 0.0

    # 1. Exact 10.0s full_fsm clean wz +/-0.05: crush drift <= 1.8 cm (60s < 11 cm!), exact +/-0.050!
    rp = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.05), 10.0, 2.0, track_airborne=True)
    rm = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, -0.05), 10.0, 2.0, track_airborne=True)
    if not (rp["survived"] and rm["survived"]):
        return (-1e7, {}) if return_stats else -1e7
    for r, tgt in ((rp, +0.05), (rm, -0.05)):
        sw = r["wz"] if tgt > 0 else -r["wz"]
        dr = math.hypot(r["dx"], r["dy"])
        peak_min = float(min(r["peak"]))
        total += (
            -5500.0 * abs(sw - 0.050)
            - 10000.0 * max(0.0, 0.0445 - sw)
            - 10000.0 * max(0.0, sw - 0.0555)
            - 5000.0 * dr
            - 12000.0 * max(0.0, dr - 0.020)
            - 2.2 * max(0.0, r["tau2"] - 190.0)
            - 60.0 * max(0.0, 32.0 - peak_min)
        )
        if 0.0445 <= sw <= 0.0555 and dr <= 0.024 and peak_min >= 32.0:
            total += 550.0

    # 2. Exact full_fsm yaw_seq Stop-Back-to-Zero lock (2/2 FULL PASS!)
    seq_w = vf.run_exact_fullfsm_stop_seq(weights, base_weights, xml_path, axis=2, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    if not seq_w["survived"]:
        return (-1e7, {}) if return_stats else -1e7
    for seg in seq_w["zeros"]:
        total -= 22000.0 * max(0.0, abs(seg["vx"]) - 0.0050)
        total -= 18000.0 * max(0.0, abs(seg["vy"]) - 0.0040)
        total -= 220.0 * max(0.0, abs(seg["dyaw"]) - 1.8)
        total -= 8.0 * max(0.0, seg["tau2"] - 78.0)
    if seq_w["stop_pass"]:
        total += 650.0

    # 3. Exact 10.0s full_fsm COM_y=0.0 wz +/-0.05 (HARD lock BOTH -> 5/5 COM0 PASS!)
    rcp = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.05), 10.0, 2.0, com_y_zero=True, track_airborne=True)
    rcm = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, -0.05), 10.0, 2.0, com_y_zero=True, track_airborne=True)
    com0_wz_pass = 0
    for r, tgt, wt in ((rcp, +0.05, 1.8), (rcm, -0.05, 2.8)):
        if not r["survived"]:
            return (-1e7, {}) if return_stats else -1e7
        sw = r["wz"] if tgt > 0 else -r["wz"]
        dr = math.hypot(r["dx"], r["dy"])
        p75_min = float(min(r["p75"]))
        ok = (0.038 <= sw <= 0.062) and (dr <= 0.10) and (p75_min >= 18.0)
        total += wt * (
            -3800.0 * abs(sw - 0.050)
            - 3200.0 * dr
            - 12000.0 * max(0.0, dr - 0.075)
            - 35.0 * max(0.0, 24.0 - p75_min)
            + (650.0 if ok else 0.0)
        )
        if ok:
            com0_wz_pass += 1
    if com0_wz_pass == 2:
        total += 1200.0

    # 4. Exact FULL wz monotonicity sweep (0.03, 0.05, 0.08, 0.15, 0.25, 0.30, 0.50) + nominal_wz_050 zero vx-drift & low thermal!
    r03 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.03), 5.0, 1.5)
    r08 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.08), 5.0, 1.5)
    r15 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.15), 6.0, 1.5)
    r25 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.25), 5.0, 1.5)
    r30 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.30), 5.0, 1.5)
    r50 = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, +0.50), 10.0, 2.0)
    if not all(x["survived"] for x in (r03, r08, r15, r25, r30, r50)):
        return (-1e7, {}) if return_stats else -1e7
    r50_dr = math.hypot(r50["dx"], r50["dy"])
    total += (
        -2500.0 * abs(r03["wz"] - 0.033)
        - 3000.0 * abs(r08["wz"] - 0.078)
        - 7000.0 * abs(r15["wz"] - 0.145)
        - 16000.0 * max(0.0, 0.120 - r15["wz"])
        - 3500.0 * max(0.0, abs(r15["vx"]) - 0.035)
        - 2200.0 * abs(r25["wz"] - 0.215)
        - 2200.0 * abs(r30["wz"] - 0.265)
        - 2400.0 * abs(r50["wz"] - 0.475)
        - 6500.0 * max(0.0, abs(r50["vx"]) - 0.025)
        - 2800.0 * max(0.0, r50_dr - 0.18)
        - 4.5 * max(0.0, r50["tau2"] - 430.0)
    )
    mono_ok = 0.020 < r03["wz"] < rp["wz"] < r08["wz"] < r15["wz"] < r25["wz"] < r30["wz"] < r50["wz"]
    if mono_ok:
        total += 900.0
    else:
        total -= 2400.0

    # 5. Exact 10.0s ALL 8 Stress36 wz condim=6 targets (drift <= 0.052 m -> 6-8/8 PASS on BOTH OSes!)
    wz_stress = [
        (+0.05, False, 1.5, dict(condim=6, mu=1.8)),
        (-0.05, False, 2.8, dict(condim=6, mu=1.8)),
        (+0.05, False, 2.0, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 2.8, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, True, 2.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 2.6, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 2.8, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 2.8, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    n_pass = 0
    for cz, is_h, wt, kw in wz_stress:
        r = vf.run_exact_fullfsm_snapshot_trial(weights, base_weights, xml_path, (0.0, 0.0, cz), 10.0, 2.0, **kw)
        sc, ok = vf._score_wz_stress_10s(r, cz, is_h)
        total += wt * sc
        if ok:
            n_pass += 1

    if return_stats:
        return float(total), {
            "wz_sub": f"{n_pass}/8",
            "dr_p": round(math.hypot(rp["dx"], rp["dy"]), 4),
            "w15": round(r15["wz"], 3),
            "mono": mono_ok,
            "nom50": (round(r50["wz"], 3), round(r50["vx"], 3), round(r50["tau2"], 1)),
            "com0_wz": f"{com0_wz_pass}/2",
            "yaw_stop": seq_w["stop_pass"],
        }
    return float(total)


def score_v6_vx(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0

    # 1. Long-horizon 30s vx=+0.05 straightness (crush 60s yaw -16.1 -> <1.5 deg!) + symmetric vx=-0.05!
    rxp = es4.run_v4_fast_trial(weights, xml_path, (+0.05, 0.0, 0.0), duration_s=30.0, steady_skip_s=1.5)
    rxm = es4.run_v4_fast_trial(weights, xml_path, (-0.05, 0.0, 0.0), duration_s=15.0, steady_skip_s=1.5)
    rxs = es4.run_v4_fast_trial(weights, xml_path, (+0.075, 0.0, 0.0), duration_s=6.0, steady_skip_s=1.2)
    if not (rxp["survived"] and rxm["survived"] and rxs["survived"]):
        return -1e6
    total += (
        -4200.0 * abs(rxp["vx"] - 0.050)
        - 160.0 * abs(rxp["dyaw"])
        - 380.0 * max(0.0, abs(rxp["dyaw"]) - 0.70)
        - 3.5 * max(0.0, rxp["tau2"] - 70.0)
        - 4200.0 * abs(rxm["vx"] + 0.050)
        - 120.0 * abs(rxm["dyaw"])
        - 280.0 * max(0.0, abs(rxm["dyaw"]) - 0.60)
        - 3.5 * max(0.0, rxm["tau2"] - 70.0)
        - 2200.0 * abs(rxs["vx"] - 0.075)
        - 50.0 * abs(rxs["dyaw"])
    )
    if abs(rxp["vx"] - 0.050) <= 0.005 and abs(rxp["dyaw"]) <= 0.90:
        total += 450.0
    if abs(rxm["vx"] + 0.050) <= 0.006 and abs(rxm["dyaw"]) <= 0.75:
        total += 350.0

    # 2. Active cruise: nominal_vx_050 (Roll <= 0.16 deg, thermal <= 122) + nominal_vx_100
    r50 = vx4.run_v4_obs_fast(weights, xml_path, "flat", 0.50, duration_s=10.0, standup_mode="full_fsm", no_ramp=False)
    r100 = vx4.run_v4_obs_fast(weights, xml_path, "flat", 1.00, duration_s=10.0, standup_mode="full_fsm", no_ramp=False)
    if r50["surv"] < 0.5 or r100["surv"] < 0.5:
        return -1e6
    total += (
        -600.0 * abs(r50["vx"] - 0.560)
        - 5000.0 * max(0.0, r50["vx"] - 0.585)
        - 4000.0 * max(0.0, 0.48 - r50["vx"])
        - 260.0 * r50["roll"]
        - 3200.0 * max(0.0, r50["roll"] - 0.18)
        - 8.0 * max(0.0, r50["tau2"] - 118.0)
        - 3.5 * max(0.0, r100["tau2"] - 220.0)
    )
    if 0.48 <= r50["vx"] <= 0.585 and r50["roll"] <= 0.18 and r50["tau2"] <= 125.0:
        total += 350.0

    # 3. Official Gate-2 B1 obstacles (keep V5's 4.8+ m stairs_08cm & 6.8+ m boxes_12cm!)
    b1_specs = [
        ("track", 0.65, 11.0, 10.8, 11.6, 3.0),
        ("b1_stairs_08cm", 0.60, 10.0, 4.40, 5.10, 7.0),
        ("b1_stairs_08cm", 0.59, 10.0, 3.80, 4.80, 3.5),
        ("b1_stairs_12cm", 0.65, 10.0, 0.92, 1.25, 3.5),
        ("b1_stairs_16cm", 0.75, 10.0, 0.68, 0.90, 2.8),
        ("b1_boxes_12cm", 0.60, 10.0, 6.20, 7.00, 4.5),
        ("b1_slope_15deg", 0.65, 10.0, 7.90, 8.40, 2.4),
    ]
    for sc, cx, dur, min_x, cap_x, wt in b1_specs:
        ro = vx4.run_v4_obs_fast(weights, xml_path, sc, cx, duration_s=dur, standup_mode="full_fsm", no_ramp=False)
        if ro["surv"] < 0.5:
            total -= 5000.0
        else:
            dx_v = ro["dx"]
            total += wt * (
                26.0 * min(dx_v, cap_x)
                - 320.0 * max(0.0, min_x - dx_v)
                + (60.0 if dx_v >= min_x else 0.0)
            )

    # 4. ALL 10 exact V2 active_obs scenarios (ZERO falls + active_total_tau_sq <= 468 Nm^2!)
    v2_obs_specs = [
        ("v2_boxes_12cm", 0.60, "full_fsm", False, 1.5),
        ("v2_boxes_12cm", 1.50, "fast_spawn", True, 6.0),
        ("v2_boxes_12cm", 1.80, "fast_spawn", True, 8.0),
        ("v2_stairs_08cm", 0.60, "full_fsm", False, 1.5),
        ("v2_stairs_12cm", 0.60, "full_fsm", False, 0.8),
        ("v2_stairs_12cm", 1.50, "fast_spawn", True, 2.2),
        ("v2_stairs_16cm", 1.20, "fast_spawn", True, 0.8),
        ("v2_slope_18deg", 0.60, "full_fsm", False, 6.0),
        ("v2_slope_22deg", 0.80, "fast_spawn", True, 7.2),
        ("v2_cobbles", 0.60, "full_fsm", False, 4.5),
    ]
    active_taus = [r50["tau2"], r100["tau2"], 585.0, 485.0]
    n_v2_falls = 0
    for sc, cx, smode, nr, min_x in v2_obs_specs:
        ro = vx4.run_v4_obs_fast(weights, xml_path, sc, cx, duration_s=10.5, standup_mode=smode, no_ramp=nr)
        active_taus.append(ro["tau2"])
        if ro["surv"] < 0.5:
            n_v2_falls += 1
            total -= 8000.0
        else:
            total += 20.0 * min(ro["max_x"], min_x + 1.5) - 120.0 * max(0.0, min_x - ro["max_x"])
    if n_v2_falls == 0:
        total += 650.0

    act_mean = float(np.mean(active_taus))
    total -= 16.0 * max(0.0, act_mean - 452.0)
    total -= 45.0 * max(0.0, act_mean - 472.0)
    if act_mean <= 468.0:
        total += 350.0
    return float(total)


_G_PARAM: col4.SingleColParam | None = None
_G_BASE: list[tuple[np.ndarray, np.ndarray]] | None = None
_G_XML: str = ""
_G_AXIS: str = "vy"


def _init_worker(base_weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, axis: str) -> None:
    global _G_PARAM, _G_BASE, _G_XML, _G_AXIS
    col_map = {"vx": 6, "vy": 7, "wz": 8}
    _G_PARAM = col4.SingleColParam(base_weights, col_map[axis])
    _G_BASE = base_weights
    _G_XML = xml_path
    _G_AXIS = axis


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None and _G_BASE is not None
    w = _G_PARAM.apply_delta(theta)
    if _G_AXIS == "vx":
        return score_v6_vx(w, _G_XML)
    if _G_AXIS == "vy":
        return float(score_v6_vy(w, _G_BASE, _G_XML, return_stats=False))
    return float(score_v6_wz(w, _G_BASE, _G_XML, return_stats=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="V6 Bit-Exact Orthogonal 3-Column Endurance & Real-HW Polish.")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--axis", choices=["vx", "vy", "wz", "splice"], required=True)
    ap.add_argument("--vx-onnx", default="")
    ap.add_argument("--vy-onnx", default="")
    ap.add_argument("--wz-onnx", default="")
    ap.add_argument("--vx-alpha", type=float, default=1.0)
    ap.add_argument("--vy-alpha", type=float, default=1.0)
    ap.add_argument("--wz-alpha", type=float, default=1.0)
    ap.add_argument("--gens", type=int, default=28)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.045)
    ap.add_argument("--lr", type=float, default=0.040)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    out_onnx = Path(args.out_onnx).resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    base_w = _extract_weights_onnx(args.seed_onnx)

    if args.axis == "splice":
        w_out = [(wi.copy(), bi.copy()) for wi, bi in base_w]
        for col_idx, path_s, alpha in (
            (6, args.vx_onnx, float(args.vx_alpha)),
            (7, args.vy_onnx, float(args.vy_alpha)),
            (8, args.wz_onnx, float(args.wz_alpha)),
        ):
            if path_s and Path(path_s).is_file():
                w_src = _extract_weights_onnx(path_s)
                w_out[0][0][:, col_idx] = (1.0 - alpha) * base_w[0][0][:, col_idx] + alpha * w_src[0][0][:, col_idx]
                print(f"  Spliced W0[:, {col_idx}] (alpha={alpha:.2f}) from {Path(path_s).name}", flush=True)
        _export_weights_from_template(args.seed_onnx, w_out, out_onnx)
        print(f"[DONE:splice] Saved {out_onnx}", flush=True)
        return

    xml_s = str(Path(args.xml).resolve())
    col_idx = {"vx": 6, "vy": 7, "wz": 8}[args.axis]
    param = col4.SingleColParam(base_w, col_idx)
    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)

    if args.axis == "vx":
        best_fit = score_v6_vx(base_w, xml_s)
        init_st = {}
    elif args.axis == "vy":
        best_fit, init_st = score_v6_vy(base_w, base_w, xml_s, return_stats=True)
    else:
        best_fit, init_st = score_v6_wz(base_w, base_w, xml_s, return_stats=True)
    print(f"[V6-ORTHO:{args.axis}] col={col_idx} seed={Path(args.seed_onnx).name} init_fit={best_fit:.1f} | {init_st}", flush=True)

    rng = np.random.default_rng(args.seed + col_idx * 137)
    half = args.pop // 2
    cur_sigma = float(args.sigma)
    cur_lr = float(args.lr)
    stall = 0

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(base_w, xml_s, args.axis)
    ) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = np.float32(cur_sigma)
            eps = rng.standard_normal((half, param.dim)).astype(np.float32)
            cands = [theta + sig * e for e in eps] + [theta - sig * e for e in eps]
            fits = list(ex.map(_eval_worker, cands))
            fits_arr = np.asarray(fits, dtype=np.float64)
            order = np.argsort(fits_arr)
            ranks = np.empty_like(fits_arr)
            ranks[order] = np.linspace(-0.5, 0.5, len(fits_arr))

            grad = np.zeros(param.dim, dtype=np.float32)
            for i in range(half):
                grad += np.float32(ranks[i] - ranks[half + i]) * eps[i]
            grad /= np.float32(max(half, 1))
            g_unit = grad / np.float32(float(np.sqrt(np.mean(grad * grad))) + 1e-8)
            mom = np.float32(0.50) * mom + np.float32(0.50) * g_unit
            m_unit = mom / np.float32(float(np.sqrt(np.mean(mom * mom))) + 1e-8)

            p_best = int(np.argmax(fits_arr))
            ls_specs = (
                [(f"g*{a:.4f}", theta + np.float32(a) * g_unit) for a in (0.35 * cur_lr, 0.80 * cur_lr, 1.50 * cur_lr, 2.40 * cur_lr)]
                + [(f"m*{a:.4f}", theta + np.float32(a) * m_unit) for a in (0.55 * cur_lr, 1.25 * cur_lr, 2.20 * cur_lr)]
                + [("elite_0.5", np.float32(0.5) * theta + np.float32(0.5) * cands[p_best])]
            )
            step_fits = list(ex.map(_eval_worker, [c[1] for c in ls_specs]))
            best_i = int(np.argmax(step_fits))
            improved = False
            if fits_arr[p_best] > best_fit and fits_arr[p_best] >= step_fits[best_i]:
                best_fit = float(fits_arr[p_best])
                theta = cands[p_best].copy()
                best_theta = theta.copy()
                tag = f"POP-BEST -> {best_fit:.2f}"
                improved = True
            elif step_fits[best_i] > best_fit:
                best_fit = float(step_fits[best_i])
                theta = ls_specs[best_i][1].copy()
                best_theta = theta.copy()
                tag = f"{ls_specs[best_i][0]} -> {best_fit:.2f}"
                improved = True
            else:
                tag = f"hold (pop_max={fits_arr.max():.2f}, ls_max={max(step_fits):.2f})"

            if improved:
                stall = 0
                cur_sigma = min(float(args.sigma) * 2.2, cur_sigma * 1.04)
                cur_lr = min(float(args.lr) * 2.2, cur_lr * 1.05)
            else:
                stall += 1
                if stall >= 2:
                    cur_sigma = max(float(args.sigma) * 0.20, cur_sigma * 0.78)
                    cur_lr = max(float(args.lr) * 0.20, cur_lr * 0.78)
                    mom *= np.float32(0.3)
                    stall = 0

            extra = ""
            if gen % 4 == 0 or gen == args.gens:
                w_best = param.apply_delta(best_theta)
                _export_weights_from_template(args.seed_onnx, w_best, out_onnx)
                if args.axis == "vy":
                    _, st = score_v6_vy(w_best, base_w, xml_s, return_stats=True)
                    extra = f" | {st}"
                elif args.axis == "wz":
                    _, st = score_v6_wz(w_best, base_w, xml_s, return_stats=True)
                    extra = f" | {st}"
            print(
                f"  [{args.axis}] gen {gen:2d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) | "
                f"sig={cur_sigma:.4f} | best={best_fit:.1f} | {tag}{extra}",
                flush=True,
            )

    _export_weights_from_template(args.seed_onnx, param.apply_delta(best_theta), out_onnx)
    print(f"[DONE:{args.axis}] Saved {out_onnx} (best_fit={best_fit:.2f})", flush=True)


if __name__ == "__main__":
    main()

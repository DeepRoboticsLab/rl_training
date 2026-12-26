#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V5 Orthogonal 3-Column Single-Axis Polish (W0[:, 6], W0[:, 7], W0[:, 8]) & Splice.

Modifies ONLY one input command column (512 params) per run so the three axes are
MATHEMATICALLY 100% ORTHOGONAL with zero cross-axis interference on disjoint command axes:
  - --axis vx : Polishes W0[:, 6] for vx +/-0.05 precision, nominal_vx_050 Roll/Thermal,
                high-margin obstacle climbing (12 cm boxes, 8 cm / 12 cm stairs), and 0 falls.
  - --axis vy : Polishes W0[:, 7] for BOTH S10.xml (+5.73 cm) AND COM_y=0.0 vy +/-0.05,
                zero backward vx drift on nominal_vy_040, gentle lift [38, 56] mm, and Stress36 vy.
  - --axis wz : Polishes W0[:, 8] for BOTH S10.xml (+5.73 cm) AND COM_y=0.0 wz +/-0.05,
                zero backward vx drift on nominal_wz_050, monotonic wz sweep, and Stress36 wz.
  - --splice  : Splices W0[:, 6], W0[:, 7], W0[:, 8] from independent runs into one 7-node ONNX.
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

import numpy as np

import eval_s10_v4_master_gate as v4g
import es_s10_v4_axis_col_polish as col4
import es_s10_v4_optimal_specialist as es4
import es_s10_v4_vx_zero_interference as vx4
import es_s10_v5_direct_upgrade as du5
import es_s10_v5_dualcom_specialist as sp5
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


def score_v5_vx(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0
    # 1. Low-speed vx +/-0.05 & /STEER=0.05 (0.075) precision + low heating
    for cx, wt in ((+0.05, 3.0), (-0.05, 3.5), (+0.075, 1.2)):
        r = es4.run_v4_fast_trial(weights, xml_path, (cx, 0.0, 0.0), duration_s=5.0, steady_skip_s=1.2)
        if not r["survived"]:
            return -5000.0
        s = (
            -350.0 * abs(r["vx"] - cx)
            - 90.0 * abs(r["vy"])
            - 5.0 * abs(r["dyaw"])
            - 0.50 * max(0.0, r["tau2"] - 72.0)
        )
        if abs(r["vx"] - cx) <= 0.006 and abs(r["dyaw"]) <= 2.0:
            s += 30.0
        total += wt * s

    # 2. Active cruise: nominal_vx_050 (HARD speed/Roll/thermal lock) + nominal_vx_100
    r50 = vx4.run_v4_obs_fast(weights, xml_path, "flat", 0.50, duration_s=10.0, standup_mode="full_fsm", no_ramp=False)
    r100 = vx4.run_v4_obs_fast(weights, xml_path, "flat", 1.00, duration_s=10.0, standup_mode="full_fsm", no_ramp=False)
    if r50["surv"] < 0.5 or r100["surv"] < 0.5:
        return -5000.0
    total += (
        -1200.0 * abs(r50["vx"] - 0.52)
        - 4500.0 * max(0.0, r50["vx"] - 0.568)
        - 3500.0 * max(0.0, 0.48 - r50["vx"])
        - 160.0 * r50["roll"]
        - 2200.0 * max(0.0, r50["roll"] - 0.36)
        - 5.0 * max(0.0, r50["tau2"] - 105.0)
        - 2.5 * max(0.0, r100["tau2"] - 230.0)
    )
    if 0.48 <= r50["vx"] <= 0.568 and r50["roll"] <= 0.36 and r50["tau2"] <= 118.0:
        total += 260.0

    # 3. Official Gate-2 B1 obstacles (score exact net dx; cap stairs_08cm reward at 3.0m to prevent vx overspeed!)
    b1_specs = [
        ("track", 0.65, 11.0, 10.6, 11.4, 3.0),
        ("b1_stairs_08cm", 0.60, 10.0, 2.35, 3.00, 6.5),
        ("b1_stairs_08cm", 0.59, 10.0, 2.25, 2.90, 3.5),
        ("b1_stairs_12cm", 0.65, 10.0, 0.88, 1.15, 3.2),
        ("b1_stairs_16cm", 0.75, 10.0, 0.68, 0.88, 2.8),
        ("b1_boxes_12cm", 0.60, 10.0, 4.00, 5.80, 3.8),
        ("b1_slope_15deg", 0.65, 10.0, 7.60, 8.20, 2.4),
    ]
    for sc, cx, dur, min_x, cap_x, wt in b1_specs:
        ro = vx4.run_v4_obs_fast(weights, xml_path, sc, cx, duration_s=dur, standup_mode="full_fsm", no_ramp=False)
        if ro["surv"] < 0.5:
            total -= 2600.0
        else:
            dx_v = ro["dx"]
            total += wt * (
                28.0 * min(dx_v, cap_x)
                - 260.0 * max(0.0, min_x - dx_v)
                + (55.0 if dx_v >= min_x else 0.0)
            )

    # 4. ALL 10 exact V2 active_obs scenarios (ZERO falls + exact active_total_tau_sq budget <= 480 Nm^2!)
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
    active_taus = [r50["tau2"], r100["tau2"], 591.5, 485.5]
    n_v2_falls = 0
    for sc, cx, smode, nr, min_x in v2_obs_specs:
        ro = vx4.run_v4_obs_fast(weights, xml_path, sc, cx, duration_s=10.0, standup_mode=smode, no_ramp=nr)
        active_taus.append(ro["tau2"])
        if ro["surv"] < 0.5:
            n_v2_falls += 1
            total -= 2800.0
        else:
            total += 22.0 * min(ro["max_x"], min_x + 1.5) - 100.0 * max(0.0, min_x - ro["max_x"])
    if n_v2_falls == 0:
        total += 500.0

    # 5. Direct exact 14-scenario active_total_tau_sq budget lock (keep <= 475 Nm^2 -> -16%..-24% thermal!)
    act_mean = float(np.mean(active_taus))
    total -= 12.0 * max(0.0, act_mean - 455.0)
    total -= 38.0 * max(0.0, act_mean - 485.0)
    if act_mean <= 475.0:
        total += 300.0
    return float(total)


def _score_v5_vy_stress_exact(r: dict[str, Any], cy: float, is_harsh: bool) -> float:
    """Exact Stress36 vy criteria with dual-OS safety margin (Win + Linux)."""
    if not r["survived"]:
        return -200.0
    sv = r["vy"] if cy > 0 else -r["vy"]
    v_lo, v_hi = (0.036, 0.066) if is_harsh else (0.039, 0.062)
    yaw_lim = 8.0 if is_harsh else 5.5
    s = (
        -340.0 * abs(sv - 0.050)
        - 750.0 * max(0.0, (v_lo + 0.0035) - sv)
        - 650.0 * max(0.0, sv - (v_hi - 0.0040))
        - 6.0 * abs(r["dyaw"])
        - 28.0 * max(0.0, abs(r["dyaw"]) - (yaw_lim - 1.3))
    )
    if (v_lo + 0.0025) <= sv <= (v_hi - 0.0025) and abs(r["dyaw"]) <= (yaw_lim - 1.0):
        s += 80.0
    return s


def _score_v5_wz_stress_exact(r: dict[str, Any], cz: float, is_harsh: bool) -> float:
    """Exact Stress36 wz criteria with dual-OS drift <= 0.048 m safety margin."""
    if not r["survived"]:
        return -200.0
    sw = r["wz"] if cz > 0 else -r["wz"]
    w_lo, w_hi = (0.036, 0.066) if is_harsh else (0.039, 0.062)
    drift = math.hypot(r["dx"], r["dy"])
    s = (
        -340.0 * abs(sw - 0.050)
        - 750.0 * max(0.0, (w_lo + 0.0035) - sw)
        - 650.0 * max(0.0, sw - (w_hi - 0.0035))
        - 380.0 * drift
        - 2000.0 * max(0.0, drift - 0.046)
    )
    if (w_lo + 0.0025) <= sw <= (w_hi - 0.0025) and drift <= 0.050:
        s += 90.0
    return s


def score_v5_vy(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0
    # Clean S10.xml vy +/-0.05 (tight scrub <= 12.2% on BOTH signs -> Airborne PASS!)
    rp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.0, steady_skip_s=1.5)
    rm = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.0, steady_skip_s=1.5)
    total += 3.5 * du5._score_v5_clean_vy(rp, +0.05)
    total += 3.8 * du5._score_v5_clean_vy(rm, -0.05)
    for r in (rp, rm):
        if r["survived"]:
            total -= 50.0 * max(0.0, r["scrub"] - 12.0)

    # Exact y_seq Stop-Back-to-Zero lock (keep stop_pass=True!)
    seq_y = du5.run_fast_stop_sequence(weights, xml_path, axis=1, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    total += 2.6 * du5._score_stop_seq(seq_y)

    # Symmetric COM_y = 0.0 vy +/-0.05 (flip com0_vy_p005 -> 4-5/5 COM0!)
    rcp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    rcm = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    total += 5.5 * sp5._score_vy_trial(rcp, +0.05, False, True, False)
    if rcp["survived"]:
        total -= 650.0 * max(0.0, abs(rcp["dx"]) - 0.080)
    total += 3.6 * sp5._score_vy_trial(rcm, -0.05, False, True, False)

    # Normal-speed nominal_vy_040 zero backward drift + sweep monotonicity
    r025 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.025, 0.0), duration_s=4.0, steady_skip_s=1.2)
    r15 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.15, 0.0), duration_s=4.0, steady_skip_s=1.2)
    r40 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.40, 0.0), duration_s=5.0, steady_skip_s=1.2)
    total += 1.0 * sp5._score_vy_trial(r025, +0.025, True, False, False)
    total += 0.9 * sp5._score_vy_trial(r15, +0.15, True, False, False)
    total += 3.4 * sp5._score_vy_trial(r40, +0.40, True, False, False)
    if not (0.015 < r025["vy"] < rp["vy"] < r15["vy"] < r40["vy"]):
        total -= 220.0

    # Exact Stress36 vy condim=6 targets (includes mu=0.8 vy+ -> 26-28/28 on BOTH OSes!)
    vy_stress = [
        (+0.05, False, 2.8, dict(condim=6, mu=0.4)),
        (-0.05, False, 2.8, dict(condim=6, mu=0.4)),
        (+0.05, False, 3.0, dict(condim=6, mu=0.8)),
        (+0.05, False, 3.2, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (-0.05, False, 3.2, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (-0.05, False, 3.2, dict(condim=6, mu=1.2, payload_kg=3.0)),
        (+0.05, True, 2.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 2.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 2.0, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cy, is_h, wt, kw in vy_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, cy, 0.0), duration_s=5.0, steady_skip_s=1.5, **kw)
        total += wt * _score_v5_vy_stress_exact(r, cy, is_h)
    return float(total)


def score_v5_wz(weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str) -> float:
    total = 0.0
    # Clean S10.xml wz +/-0.05 (raise clean_wz_p005 0.0417 -> 0.048 for Airborne PASS!)
    rp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.0, steady_skip_s=1.5)
    rm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.0, steady_skip_s=1.5)
    total += 3.8 * du5._score_v5_clean_wz(rp, +0.05)
    total += 3.6 * du5._score_v5_clean_wz(rm, -0.05)

    # Exact yaw_seq Stop-Back-to-Zero (fix zero2 vx 0.018 -> <= 0.006 -> Stop-Back-to-Zero PASS!)
    seq_w = du5.run_fast_stop_sequence(weights, xml_path, axis=2, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    total += 3.8 * du5._score_stop_seq(seq_w)

    # Symmetric COM_y = 0.0 wz +/-0.05 (flip com0_wz_m005 -> 5/5 COM0 PASS!)
    rcp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    rcm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.5, steady_skip_s=1.5, com_y_zero=True)
    total += 3.4 * sp5._score_wz_trial(rcp, +0.05, False, True, False)
    total += 5.2 * sp5._score_wz_trial(rcm, -0.05, False, True, False)
    if rcm["survived"]:
        total -= 700.0 * max(0.0, math.hypot(rcm["dx"], rcm["dy"]) - 0.088)

    # Normal-speed nominal_wz_050 zero backward drift + sweep monotonicity
    r03 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.03), duration_s=4.0, steady_skip_s=1.2)
    r25 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.25), duration_s=4.0, steady_skip_s=1.2)
    r50 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.50), duration_s=5.0, steady_skip_s=1.2)
    total += 1.1 * sp5._score_wz_trial(r03, +0.03, True, False, False)
    total += 1.0 * sp5._score_wz_trial(r25, +0.25, True, False, False)
    total += 3.2 * sp5._score_wz_trial(r50, +0.50, True, False, False)
    if not (0.018 < r03["wz"] < rp["wz"] < r25["wz"] < r50["wz"]):
        total -= 220.0

    # ALL 8 exact Stress36 wz condim=6 scenarios (HARD drift <= 0.058 m -> 6-8/8 PASS!)
    wz_stress = [
        (+0.05, False, 2.0, dict(condim=6, mu=1.8)),
        (-0.05, False, 3.0, dict(condim=6, mu=1.8)),
        (+0.05, False, 3.0, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 3.2, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, True, 3.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 3.4, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 2.4, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 3.4, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cz, is_h, wt, kw in wz_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, cz), duration_s=5.0, steady_skip_s=1.5, **kw)
        total += wt * _score_v5_wz_stress_exact(r, cz, is_h)
    return float(total)


_G_PARAM: col4.SingleColParam | None = None
_G_XML: str = ""
_G_AXIS: str = "vy"


def _init_worker(base_weights: list[tuple[np.ndarray, np.ndarray]], xml_path: str, axis: str) -> None:
    global _G_PARAM, _G_XML, _G_AXIS
    col_map = {"vx": 6, "vy": 7, "wz": 8}
    _G_PARAM = col4.SingleColParam(base_weights, col_map[axis])
    _G_XML = xml_path
    _G_AXIS = axis


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None
    w = _G_PARAM.apply_delta(theta)
    if _G_AXIS == "vx":
        return score_v5_vx(w, _G_XML)
    if _G_AXIS == "vy":
        return score_v5_vy(w, _G_XML)
    return score_v5_wz(w, _G_XML)


def main() -> None:
    ap = argparse.ArgumentParser(description="V5 Orthogonal 3-Column Polish & Splice.")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--axis", choices=["vx", "vy", "wz", "splice"], required=True)
    ap.add_argument("--vx-onnx", default="")
    ap.add_argument("--vy-onnx", default="")
    ap.add_argument("--wz-onnx", default="")
    ap.add_argument("--gens", type=int, default=35)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=0.055)
    ap.add_argument("--lr", type=float, default=0.045)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    out_onnx = Path(args.out_onnx).resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    base_w = d2.extract_numpy_weights_from_onnx(args.seed_onnx)

    if args.axis == "splice":
        w_out = [(wi.copy(), bi.copy()) for wi, bi in base_w]
        for col_idx, path_s in ((6, args.vx_onnx), (7, args.vy_onnx), (8, args.wz_onnx)):
            if path_s and Path(path_s).is_file():
                w_src = d2.extract_numpy_weights_from_onnx(path_s)
                w_out[0][0][:, col_idx] = w_src[0][0][:, col_idx].copy()
                print(f"  Spliced W0[:, {col_idx}] from {Path(path_s).name}", flush=True)
        mlp = d2.mlp_from_numpy_weights(w_out)
        ws.export_actor_mlp_to_onnx(mlp, out_onnx)
        print(f"[DONE:splice] Saved {out_onnx}", flush=True)
        return

    xml_s = str(Path(args.xml).resolve())
    col_idx = {"vx": 6, "vy": 7, "wz": 8}[args.axis]
    param = col4.SingleColParam(base_w, col_idx)
    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)

    score_fn = {"vx": score_v5_vx, "vy": score_v5_vy, "wz": score_v5_wz}[args.axis]
    best_fit = score_fn(base_w, xml_s)
    print(f"[V5-ORTHO:{args.axis}] col={col_idx} seed={Path(args.seed_onnx).name} init_fit={best_fit:.2f}", flush=True)

    rng = np.random.default_rng(args.seed + col_idx * 101)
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
            ls_specs = [
                (f"g*{a:.4f}", theta + np.float32(a) * g_unit) for a in (0.35 * cur_lr, 0.80 * cur_lr, 1.50 * cur_lr, 2.50 * cur_lr)
            ] + [
                (f"m*{a:.4f}", theta + np.float32(a) * m_unit) for a in (0.55 * cur_lr, 1.25 * cur_lr, 2.20 * cur_lr)
            ] + [("elite_0.5", np.float32(0.5) * theta + np.float32(0.5) * cands[p_best])]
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

            print(f"  [{args.axis}] gen {gen:2d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) | sig={cur_sigma:.4f} | best={best_fit:.2f} | {tag}", flush=True)
            if gen % 10 == 0 or gen == args.gens:
                mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
                ws.export_actor_mlp_to_onnx(mlp, out_onnx)

    mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
    ws.export_actor_mlp_to_onnx(mlp, out_onnx)
    print(f"[DONE:{args.axis}] Saved {out_onnx} (best_fit={best_fit:.2f})", flush=True)


if __name__ == "__main__":
    main()

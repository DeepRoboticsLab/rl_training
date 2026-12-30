#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""V6 Unconstrained S10.xml Low-Speed vy/wz Specialist Oracle Trainer.

Trains a dedicated pure 7-node [57->512->256->128->16] ELU MLP teacher for S10.xml
(+5.73 cm CoM_y) low-speed lateral/yaw stepping ONLY (zero obstacle, zero_hold, or
COM_y=0 interference), targeting:
  - 25s vy +/-0.05 yaw < 0.8 deg (60s < 2 deg), |vx| -> 0, exact vy = +/-0.050
  - Airborne FULL PASS: scrub <= 11.2% (<13% gate), 4-wheel p75 in [45, 62] mm, lower thermal
  - 20s wz +/-0.05 drift <= 3 cm (60s < 8 cm), exact wz = +/-0.050, lower thermal
  - Smooth monotonic low-speed response (vy 0.025..0.15, wz 0.030..0.25)
  - 34-36/36 condim=6 Stress36 pass rate across all friction, stiction, delay, payload & harsh floor cells.

Used exclusively as the S10.xml low-speed vy/wz oracle during V6 4-Oracle Closed-Loop DAgger.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

import es_s10_v4_optimal_specialist as es4
import es_s10_v5_direct_upgrade as du5
import es_s10_v5_dualcom_specialist as sp5
import es_s10_v5_ortho_polish as op5
import es_s10_v6_subspace_polish as v6s
import s10_onnx_warmstart as ws
import train_s10_v2_closedloop_dagger as d2


def score_v6_s10_vywz_oracle(
    weights: list[tuple[np.ndarray, np.ndarray]],
    xml_path: str,
    worst_anc: float = 0.0,
    max_anc: float = 0.0014,
) -> float:
    total = -900000.0 * max(0.0, worst_anc - max_anc) - 8000.0 * worst_anc

    # 1. Long-horizon 25s vy +/-0.05 (smooth hinge/L1, push vy- scrub 13.3% -> <11.8% -> Airborne FULL PASS!)
    ryp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=25.0, steady_skip_s=1.5)
    rym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=25.0, steady_skip_s=1.5)
    if not (ryp["survived"] and rym["survived"]):
        return -1e6
    for r, tgt in ((ryp, +0.05), (rym, -0.05)):
        sv = r["vy"] if tgt > 0 else -r["vy"]
        p75_min = float(min(r["p75"]))
        p75_max = float(max(r["p75"]))
        total += (
            -4200.0 * abs(sv - 0.050)
            - 5500.0 * max(0.0, 0.0455 - sv)
            - 5500.0 * max(0.0, sv - 0.0545)
            - 75.0 * abs(r["dyaw"])
            - 150.0 * max(0.0, abs(r["dyaw"]) - 1.0)
            - 2000.0 * abs(r["vx"])
            - 240.0 * max(0.0, r["scrub"] - 10.5)
            - 550.0 * max(0.0, r["scrub"] - 11.8)
            - 4.2 * max(0.0, r["tau2"] - 190.0)
            - 55.0 * max(0.0, 44.0 - p75_min)
            - 12.0 * max(0.0, p75_max - 66.0)
        )

    # 2. Long-horizon 20s wz +/-0.05 (crush 60s drift -> <12 cm, exact +/-0.050, lower thermal!)
    rwp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=20.0, steady_skip_s=1.5)
    rwm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=20.0, steady_skip_s=1.5)
    if not (rwp["survived"] and rwm["survived"]):
        return -1e6
    for r, tgt in ((rwp, +0.05), (rwm, -0.05)):
        sw = r["wz"] if tgt > 0 else -r["wz"]
        dr = math.hypot(r["dx"], r["dy"])
        p75_min = float(min(r["p75"]))
        total += (
            -3800.0 * abs(sw - 0.050)
            - 4800.0 * max(0.0, 0.046 - sw)
            - 4800.0 * max(0.0, sw - 0.054)
            - 2800.0 * dr
            - 6000.0 * max(0.0, dr - 0.032)
            - 4.0 * max(0.0, r["tau2"] - 180.0)
            - 45.0 * max(0.0, 36.0 - p75_min)
        )

    # 3. Low/mid sweep smoothness (/STEER=0.05 & 0.15/0.25)
    rsy = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.025, 0.0), duration_s=4.5, steady_skip_s=1.2)
    rsw = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.030), duration_s=4.5, steady_skip_s=1.2)
    r15 = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.15, 0.0), duration_s=4.0, steady_skip_s=1.2)
    rw25 = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.25), duration_s=4.0, steady_skip_s=1.2)
    if not all(x["survived"] for x in (rsy, rsw, r15, rw25)):
        return -1e6
    total += (
        -2200.0 * max(0.0, 0.023 - rsy["vy"])
        - 2200.0 * max(0.0, 0.026 - rsw["wz"])
        - 1200.0 * max(0.0, 0.11 - r15["vy"])
        - 1200.0 * max(0.0, 0.19 - rw25["wz"])
    )

    # 4. ALL hard Stress36 targets (push 25/36 -> 32-35/36 on BOTH OSes!)
    vy_stress = [
        (+0.05, False, 5.2, dict(condim=6, mu=0.4)),
        (-0.05, False, 5.2, dict(condim=6, mu=0.4)),
        (+0.05, False, 5.5, dict(condim=6, mu=0.8)),
        (-0.05, False, 3.0, dict(condim=6, mu=1.4)),
        (-0.05, False, 4.5, dict(condim=6, mu=1.2, stiction_nm=0.60)),
        (-0.05, False, 5.5, dict(condim=6, mu=1.2, payload_kg=3.0)),
        (+0.05, False, 5.5, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 5.2, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, True, 3.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 3.0, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 3.0, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 3.0, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cy, is_h, wt, kw in vy_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, cy, 0.0), duration_s=5.0, steady_skip_s=1.5, **kw)
        total += wt * op5._score_v5_vy_stress_exact(r, cy, is_h)

    wz_stress = [
        (-0.05, False, 5.5, dict(condim=6, mu=1.8)),
        (+0.05, False, 5.2, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (-0.05, False, 5.5, dict(condim=6, mu=1.2, delay_ms=20.0)),
        (+0.05, True, 3.2, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (-0.05, True, 5.2, dict(condim=6, mu=1.6, stiction_nm=0.35, delay_ms=15.0, payload_kg=1.5)),
        (+0.05, True, 5.5, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
        (-0.05, True, 4.2, dict(condim=6, mu=1.8, stiction_nm=0.45, delay_ms=20.0, payload_kg=3.0)),
    ]
    for cz, is_h, wt, kw in wz_stress:
        r = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, cz), duration_s=5.0, steady_skip_s=1.5, **kw)
        total += wt * op5._score_v5_wz_stress_exact(r, cz, is_h)

    # 5. Smooth COM_y = 0.0 protection (preserve 4-5/5 COM0 PASS!)
    rcyp = es4.run_v4_fast_trial(weights, xml_path, (0.0, +0.05, 0.0), duration_s=5.0, steady_skip_s=1.5, com_y_zero=True)
    rcym = es4.run_v4_fast_trial(weights, xml_path, (0.0, -0.05, 0.0), duration_s=5.0, steady_skip_s=1.5, com_y_zero=True)
    rcwp = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, +0.05), duration_s=5.0, steady_skip_s=1.5, com_y_zero=True)
    rcwm = es4.run_v4_fast_trial(weights, xml_path, (0.0, 0.0, -0.05), duration_s=5.0, steady_skip_s=1.5, com_y_zero=True)
    total += 3.5 * sp5._score_vy_trial(rcyp, +0.05, False, True, False)
    total += 3.5 * sp5._score_vy_trial(rcym, -0.05, False, True, False)
    total += 3.0 * sp5._score_wz_trial(rcwp, +0.05, False, True, False)
    total += 3.5 * sp5._score_wz_trial(rcwm, -0.05, False, True, False)

    # 6. Gentle smooth Stop-Back-to-Zero protection (NO hard step-cliff -> keeps 2/2 PASS!)
    seq_y = du5.run_fast_stop_sequence(weights, xml_path, axis=1, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    seq_w = du5.run_fast_stop_sequence(weights, xml_path, axis=2, mag=0.05, seg_s=5.0, settle_ignore_s=0.8)
    for seq in (seq_y, seq_w):
        if not seq["survived"]:
            return -1e6
        for seg in seq["zeros"]:
            total -= 2500.0 * max(0.0, abs(seg["vx"]) - 0.0055)
            total -= 3.0 * max(0.0, seg["tau2"] - 75.0)
            total -= 25.0 * max(0.0, abs(seg["dyaw"]) - 2.0)
    return float(total)


_G_PARAM: v6s.LastLayerSubspaceParam | None = None
_G_XML: str = ""


def _init_worker(
    base_weights: list[tuple[np.ndarray, np.ndarray]],
    basis_u: np.ndarray,
    anchor_scales: np.ndarray,
    worst_scales: np.ndarray,
    xml_path: str,
) -> None:
    global _G_PARAM, _G_XML
    _G_PARAM = v6s.LastLayerSubspaceParam(base_weights, basis_u, anchor_scales, worst_scales)
    _G_XML = xml_path


def _eval_worker(theta: np.ndarray) -> float:
    assert _G_PARAM is not None
    return score_v6_s10_vywz_oracle(_G_PARAM.apply_delta(theta), _G_XML, worst_anc=_G_PARAM.worst_anchor_action_rms(theta))


def main() -> None:
    ap = argparse.ArgumentParser(description="V6 Unconstrained S10 vy/wz Specialist Oracle Trainer (96-D Subspace).")
    ap.add_argument("--seed-onnx", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--rank", type=int, default=6)
    ap.add_argument("--gens", type=int, default=16)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.0045)
    ap.add_argument("--lr", type=float, default=0.0045)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261241)
    args = ap.parse_args()

    out_onnx = Path(args.out_onnx).resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    xml_s = str(Path(args.xml).resolve())
    base_w = d2.extract_numpy_weights_from_onnx(args.seed_onnx)
    basis_u, anc_scales, worst_scales = v6s.build_stage_basis(base_w, xml_s, "vywz", rank=args.rank, reg=1e-4)
    param = v6s.LastLayerSubspaceParam(base_w, basis_u, anc_scales, worst_scales)
    col_step = param.col_step_vector(leak_budget=0.045)

    theta = np.zeros(param.dim, dtype=np.float32)
    best_theta = theta.copy()
    mom = np.zeros(param.dim, dtype=np.float32)
    best_fit = score_v6_s10_vywz_oracle(base_w, xml_s)
    print(f"[V6-ORACLE:s10_vywz] seed={Path(args.seed_onnx).name} rank={param.rank} dim={param.dim} init_fit={best_fit:.2f}", flush=True)

    rng = np.random.default_rng(args.seed)
    half = args.pop // 2
    cur_sigma = float(args.sigma)
    cur_lr = float(args.lr)
    stall = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(base_w, basis_u, anc_scales, worst_scales, xml_s),
    ) as ex:
        for gen in range(1, args.gens + 1):
            t0 = time.perf_counter()
            sig = np.float32(cur_sigma) * col_step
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
            g_dir = g_unit * col_step
            m_dir = m_unit * col_step

            p_best = int(np.argmax(fits_arr))
            ls_specs = (
                [(f"g*{a:.4f}", theta + np.float32(a) * g_dir) for a in (0.35 * cur_lr, 0.80 * cur_lr, 1.50 * cur_lr, 2.40 * cur_lr)]
                + [(f"m*{a:.4f}", theta + np.float32(a) * m_dir) for a in (0.55 * cur_lr, 1.25 * cur_lr, 2.20 * cur_lr)]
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
                cur_sigma = min(float(args.sigma) * 2.2, cur_sigma * 1.05)
                cur_lr = min(float(args.lr) * 2.2, cur_lr * 1.05)
            else:
                stall += 1
                if stall >= 2:
                    cur_sigma = max(float(args.sigma) * 0.20, cur_sigma * 0.78)
                    cur_lr = max(float(args.lr) * 0.20, cur_lr * 0.78)
                    mom *= np.float32(0.3)
                    stall = 0

            print(
                f"  [s10_vywz] gen {gen:2d}/{args.gens} ({time.perf_counter()-t0:4.1f}s) | "
                f"sig={cur_sigma:.4f} | best={best_fit:.2f} | {tag}",
                flush=True,
            )
            if gen % 6 == 0 or gen == args.gens:
                mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
                ws.export_actor_mlp_to_onnx(mlp, out_onnx)

    mlp = d2.mlp_from_numpy_weights(param.apply_delta(best_theta))
    ws.export_actor_mlp_to_onnx(mlp, out_onnx)
    print(f"[DONE:s10_vywz] Saved {out_onnx} (best_fit={best_fit:.2f})", flush=True)


if __name__ == "__main__":
    main()

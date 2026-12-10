#!/usr/bin/env python3
"""
Publication-grade Evidence Chart Generator for DeepRobotics Lynx S10 Bounty #1.

Reads official factory_baseline.json + any candidate JSON produced by eval/eval_s10_mujoco.py
and generates 4 high-DPI PNG comparison figures ready for GitHub PR & community submission:
  - 00_executive_summary.png            (2x2 hero dashboard vs Factory, PR #47 & PR #48)
  - 01_lowspeed_and_calibration.png     (6-axis +-0.05, decoupling/zero-drift, nominal calibration)
  - 02_monotonicity_and_sim2real_stress.png (X/Y/Yaw sweeps + 14x3 Sim2Real stress resilience)
  - 03_obstacles_and_16joint_thermal.png (8-terrain obstacles + all 16 named joints RMS torque)

Works identically on Windows and Linux/Colab (Agg backend, crisp ASCII/English labels).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Palette (modern colorblind-friendly engineering palette)
C_FACTORY = "#64748B"   # Slate gray
C_CAND = "#0F766E"      # Deep teal
C_CAND_ALT = "#0284C7"  # Sky blue
C_CAND_YAW = "#7C3AED"  # Violet
C_PR47 = "#D97706"      # Amber
C_PR48 = "#E11D48"      # Rose
C_PASS = "#15803D"      # Forest green
C_FAIL = "#DC2626"      # Crimson
C_BAND = "#CCFBF1"      # Soft mint highlight
C_GRID = "#E2E8F0"

ROBOT_JOINT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint",
]

# Published rival metrics (from COMPETITIVE_AUDIT.md / DeepRobotics community t/362 & t/366)
PR47_PUB = {
    "zero_drift_cm": 5.6,
    "y_p005_yaw_deg_10s": 21.2,  # -0.037 rad/s * 10s * 180/pi
    "vx_1.0_err_pct": +12.5,     # 1.125 vs 1.0
    "vy_0.4_err_pct": +27.0,     # 0.508 vs 0.4
}
PR48_PUB = {
    "low_y_p005": 0.0255,
    "low_yaw_p005": 0.0264,
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
    })


def _scen_map(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {r["name"]: r for r in report.get("scenarios", [])}


def _signed_mag(rec: Dict[str, Any]) -> float:
    cmd = float(rec["primary_cmd"])
    act = float(rec["primary_actual"])
    return act if cmd >= 0 else -act


def _compute_thermal_deltas(cand: Dict[str, Any], fac: Dict[str, Any], bucket: str = "overall_non_stress") -> Dict[str, Any]:
    """Compute matched-scenario per-joint RMS torque and delta % vs Factory."""
    comp = cand.get("comparison", {}).get("thermal_comparison", {}).get(bucket)
    if comp and "per_joint" in comp:
        return comp

    cmap = _scen_map(cand)
    fmap = _scen_map(fac)
    dead = {
        "low_y_p005", "low_y_m005", "low_yaw_p005", "low_yaw_m005",
        "sweep_y_0.03", "sweep_y_0.05", "sweep_y_0.07", "sweep_y_0.10", "sweep_y_0.15", "sweep_y_0.25",
        "sweep_yaw_0.03", "sweep_yaw_0.05", "sweep_yaw_0.07", "sweep_yaw_0.10", "sweep_yaw_0.15", "sweep_yaw_0.25",
    }
    matched = [
        n for n in cmap
        if cmap[n]["group"] != "stress" and n in fmap
        and (bucket != "active_like_for_like" or n not in dead)
    ]
    per_joint: Dict[str, Dict[str, Any]] = {}
    c_tot = sum(cmap[n]["total_sum_tau2"] for n in matched) / max(len(matched), 1)
    f_tot = sum(fmap[n]["total_sum_tau2"] for n in matched) / max(len(matched), 1)
    hotter = []
    for j in ROBOT_JOINT_ORDER:
        c_rms = float(np.sqrt(np.mean([cmap[n]["per_joint_rms_nm"][j] ** 2 for n in matched])))
        f_rms = float(np.sqrt(np.mean([fmap[n]["per_joint_rms_nm"][j] ** 2 for n in matched])))
        c_s2 = float(np.mean([cmap[n]["per_joint_sum_tau2"][j] for n in matched]))
        f_s2 = float(np.mean([fmap[n]["per_joint_sum_tau2"][j] for n in matched]))
        rms_pct = (c_rms - f_rms) / max(f_rms, 1e-6) * 100.0
        s2_pct = (c_s2 - f_s2) / max(f_s2, 1e-6) * 100.0
        exc = (rms_pct > 0.0) or (s2_pct > 0.0)
        if exc:
            hotter.append(j)
        per_joint[j] = {
            "cand_rms_nm": c_rms,
            "factory_rms_nm": f_rms,
            "rms_delta_pct": rms_pct,
            "cand_sum_tau2": c_s2,
            "factory_sum_tau2": f_s2,
            "sum_tau2_delta_pct": s2_pct,
            "exceeds_factory": exc,
        }
    return {
        "total_sum_tau2_delta_pct": (c_tot - f_tot) / max(f_tot, 1e-6) * 100.0,
        "hotter_joints": hotter,
        "per_joint": per_joint,
    }


def _plot_lowspeed_6axis(ax, cmap, fmap, cand_label: str, show_rivals: bool = True) -> None:
    keys = ["low_x_p005", "low_x_m005", "low_y_p005", "low_y_m005", "low_yaw_p005", "low_yaw_m005"]
    labels = ["+X\n+0.05", "-X\n-0.05", "+Y\n+0.05", "-Y\n-0.05", "+Yaw\n+0.05", "-Yaw\n-0.05"]
    x = np.arange(len(keys))
    w = 0.34

    f_vals = [_signed_mag(fmap[k]) if k in fmap else 0.0 for k in keys]
    c_vals = [_signed_mag(cmap[k]) if k in cmap else 0.0 for k in keys]

    ax.axhspan(0.042, 0.058, color=C_BAND, alpha=0.55, zorder=0, label="Ideal Band [0.042, 0.058]")
    ax.axhline(0.050, color="#0F172A", linestyle="--", linewidth=1.0, zorder=1, label="Command Target (0.050)")
    ax.axhline(0.038, color=C_FAIL, linestyle=":", linewidth=0.9, zorder=1, label="Min Gate (0.038)")
    ax.axhline(0.0, color="#334155", linewidth=0.8)

    b1 = ax.bar(x - w / 2, f_vals, w, color=C_FACTORY, alpha=0.85, label="Official Factory")
    b2 = ax.bar(x + w / 2, c_vals, w, color=C_CAND, alpha=0.92, label=cand_label)

    if show_rivals:
        # Plot published PR #48 half-speed points on +Y (idx=2) and +Yaw (idx=4), placed on the Factory slot (open space)
        rx = [2 - w / 2, 4 - w / 2]
        ry = [PR48_PUB["low_y_p005"], PR48_PUB["low_yaw_p005"]]
        ax.scatter(rx, ry, marker="D", s=58, color=C_PR48, edgecolors="white", linewidth=0.8, zorder=5,
                   label="PR #48 (published +Y/+Yaw)")
        for xi, yi in zip(rx, ry):
            ax.annotate(f"PR#48\n{yi:.3f}", (xi, yi), xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.2, color=C_PR48, fontweight="bold")

    for bar, v in zip(b2, c_vals):
        yoff = 3 if v >= 0 else -11
        ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, yoff), textcoords="offset points",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8,
                    color=C_CAND, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Signed Command-Axis Velocity (m/s or rad/s)")
    ax.set_ylim(min(-0.012, min(f_vals + c_vals) - 0.008), max(0.076, max(c_vals) + 0.016))
    ax.set_title("Single-Axis ±0.05 Low-Speed Tracking (10 s, SS 2–10 s)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.3)


def _plot_decoupling_zero(ax, cmap, fmap, cand_label: str, show_rivals: bool = True) -> None:
    metrics = ["Zero-Cmd\n10s Drift (cm)", "Zero-Cmd\n|Yaw| (deg)", "Y=+0.05\n|Yaw| (deg/10s)", "Y=-0.05\n|Yaw| (deg/10s)"]
    x = np.arange(len(metrics))

    f_vals = [
        fmap["zero_cmd"]["drift_xy_m"] * 100.0,
        abs(fmap["zero_cmd"]["dyaw_deg"]),
        fmap["low_y_p005"]["yaw_coupling_deg"],
        fmap["low_y_m005"]["yaw_coupling_deg"],
    ]
    c_vals = [
        cmap["zero_cmd"]["drift_xy_m"] * 100.0,
        abs(cmap["zero_cmd"]["dyaw_deg"]),
        cmap["low_y_p005"]["yaw_coupling_deg"],
        cmap["low_y_m005"]["yaw_coupling_deg"],
    ]

    w = 0.25 if show_rivals else 0.34
    if show_rivals:
        b1 = ax.bar(x - w, f_vals, w, color=C_FACTORY, alpha=0.85, label="Official Factory")
        b2 = ax.bar(x, c_vals, w, color=C_CAND, alpha=0.92, label=cand_label)
        # Published PR #47 on Zero-Cmd Drift (idx 0) and Y=+0.05 Yaw Coupling (idx 2)
        p47_x = np.array([0, 2]) + w
        p47_v = [PR47_PUB["zero_drift_cm"], PR47_PUB["y_p005_yaw_deg_10s"]]
        b3 = ax.bar(p47_x, p47_v, w, color=C_PR47, alpha=0.90, label="PR #47 (published)")
        for bar, v in zip(b3, p47_v):
            ax.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.6, color=C_PR47, fontweight="bold")
    else:
        b1 = ax.bar(x - w / 2, f_vals, w, color=C_FACTORY, alpha=0.85, label="Official Factory")
        b2 = ax.bar(x + w / 2, c_vals, w, color=C_CAND, alpha=0.92, label=cand_label)

    for bar, v in zip(b1, f_vals):
        ax.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.3, color=C_FACTORY)
    for bar, v in zip(b2, c_vals):
        ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.8, color=C_CAND, fontweight="bold")

    # Gate reference ticks
    ax.hlines(1.0, -0.4, 0.4, colors=C_PASS, linestyles="--", linewidth=1.2, label="Zero Drift Gate (<1.0 cm)")
    ax.hlines(3.0, 0.6, 1.4, colors=C_PASS, linestyles="--", linewidth=1.2)
    ax.hlines(5.0, 1.6, 3.4, colors=C_FAIL, linestyles=":", linewidth=1.2, label="Y Yaw Hard Gate (<5.0 deg)")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Drift (cm) / Yaw Coupling (deg/10s) — Lower is Better")
    ymax = max(f_vals + c_vals + ([22.0] if show_rivals else [6.0]))
    ax.set_ylim(0, ymax * 1.38)
    ax.set_title("Zero-Command Stability & Pure-Y Yaw Decoupling")
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)


def _plot_nominal_calibration(ax, cmap, fmap, cand_label: str, show_rivals: bool = True) -> None:
    pts = [
        ("sweep_x_0.50", "vx=0.5"),
        ("sweep_x_1.00", "vx=1.0"),
        ("sweep_y_0.40", "vy=0.4"),
        ("sweep_yaw_0.50", "wz=0.5"),
        ("sweep_yaw_0.60", "wz=0.6"),
    ]
    avail = [(k, lbl) for k, lbl in pts if k in cmap and k in fmap]
    x = np.arange(len(avail))
    f_err = [(fmap[k]["primary_actual"] - fmap[k]["primary_cmd"]) / fmap[k]["primary_cmd"] * 100.0 for k, _ in avail]
    c_err = [(cmap[k]["primary_actual"] - cmap[k]["primary_cmd"]) / cmap[k]["primary_cmd"] * 100.0 for k, _ in avail]

    ax.axhspan(-5.0, 5.0, color=C_BAND, alpha=0.55, zorder=0, label="±5% Calibration Band")
    ax.axhline(0.0, color="#0F172A", linewidth=0.9)
    w = 0.28
    b1 = ax.bar(x - w / 2, f_err, w, color=C_FACTORY, alpha=0.85, label="Official Factory")
    b2 = ax.bar(x + w / 2, c_err, w, color=C_CAND, alpha=0.92, label=cand_label)

    if show_rivals:
        # Mark PR #47 overspeed on vx=1.0 and vy=0.4
        lbls = [l for _, l in avail]
        rx, ry = [], []
        if "vx=1.0" in lbls:
            rx.append(lbls.index("vx=1.0") + 0.25)
            ry.append(PR47_PUB["vx_1.0_err_pct"])
        if "vy=0.4" in lbls:
            rx.append(lbls.index("vy=0.4") + 0.25)
            ry.append(PR47_PUB["vy_0.4_err_pct"])
        if rx:
            ax.scatter(rx, ry, marker="^", s=68, color=C_PR47, edgecolors="white", linewidth=0.8, zorder=5,
                       label="PR #47 Overspeed (published)")
            for xi, yi in zip(rx, ry):
                ax.annotate(f"PR#47\n{yi:+.1f}%", (xi, yi), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.4, color=C_PR47, fontweight="bold")

    for bar, v in zip(b2, c_err):
        va = "bottom" if v >= 0 else "top"
        off = 3 if v >= 0 else -3
        ax.annotate(f"{v:+.1f}%", (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, off), textcoords="offset points", ha="center", va=va,
                    fontsize=7.6, color=C_CAND, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in avail])
    ax.set_ylabel("Speed Error vs Command (%)")
    y_top = max(40.0 if show_rivals else 16.0, max(f_err + c_err) + 14.0)
    y_bot = min(-15.0, min(f_err + c_err) - 10.0)
    ax.set_ylim(y_bot, y_top)
    ax.set_title("Nominal Speed Calibration (Closer to 0% is Better)")
    ax.legend(loc="lower left", fontsize=7.4)


def _plot_obstacles_pct(ax, cmap, fmap, cand_label: str) -> None:
    obs_order = [
        ("obs_track_official", "S10 Track (45s)"),
        ("obs_step_0.08m", "Steps 3×8 cm"),
        ("obs_step_0.12m", "Steps 3×12 cm"),
        ("obs_step_0.16m", "Steps 2×16 cm"),
        ("obs_boxes_12cm_1.5", "Boxes 12cm @1.5"),
        ("obs_boxes_12cm_1.8", "Boxes 12cm @1.8"),
        ("obs_slope_15deg", "Slope 15 deg"),
        ("obs_slope_25deg", "Slope 25 deg"),
    ]
    avail = [(k, lbl) for k, lbl in obs_order if k in cmap and k in fmap]
    y = np.arange(len(avail))
    pcts = []
    annots = []
    colors = []
    for k, _ in avail:
        cr, fr = cmap[k], fmap[k]
        if k == "obs_track_official":
            cv = float(cr.get("track_progress_m") or 0.0)
            fv = float(fr.get("track_progress_m") or 1e-6)
            annot = f"{cv:.1f}m / {fv:.1f}m (WP {cr.get('waypoints_reached',0)}/{fr.get('waypoints_reached',0)})"
        else:
            cv = float(cr["max_x_m"])
            fv = float(fr["max_x_m"])
            annot = f"{cv:.2f}m / {fv:.2f}m (z={cr['max_z_m']:.2f}m)"
        pct = cv / max(fv, 1e-6) * 100.0
        pcts.append(pct)
        annots.append(annot + (" [FALL]" if cr["fallen"] else ""))
        ok = (not cr["fallen"]) and (pct >= 95.0)
        colors.append(C_PASS if pct >= 100.0 and not cr["fallen"] else (C_CAND if ok else C_FAIL))

    ax.axvline(100.0, color="#0F172A", linestyle="--", linewidth=1.0, label="Factory Parity (100%)")
    ax.axvline(95.0, color=C_PR47, linestyle=":", linewidth=1.0, label="Gate Floor (95%)")
    bars = ax.barh(y, pcts, height=0.62, color=colors, alpha=0.90)
    for bar, p, txt in zip(bars, pcts, annots):
        ax.annotate(f"{p:.0f}%  ({txt})", (p, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=7.6, color="#0F172A", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in avail])
    ax.invert_yaxis()
    ax.set_xlabel(f"{cand_label} Progress (% of Official Factory)")
    ax.set_xlim(0, max(165.0, max(pcts) * 1.55))
    ax.set_title("Obstacle & Terrain Traversal Suite (8 Terrains)")
    ax.legend(loc="upper right", fontsize=7.4)


def _plot_16joint_thermal_delta(ax, thermal: Dict[str, Any], cand_label: str, subtitle_prefix: str = "Active-23", all39_delta: Optional[float] = None) -> None:
    pj = thermal["per_joint"]
    joints = list(ROBOT_JOINT_ORDER)
    deltas = [pj[j]["rms_delta_pct"] for j in joints]
    y = np.arange(len(joints))
    colors = [C_FAIL if d > 0.0 else C_PASS for d in deltas]

    ax.axvline(0.0, color="#0F172A", linewidth=1.0)
    bars = ax.barh(y, deltas, height=0.68, color=colors, alpha=0.88)
    for bar, d, j in zip(bars, deltas, joints):
        c_rms = pj[j]["cand_rms_nm"]
        ha = "left" if d >= 0 else "right"
        off = 4 if d >= 0 else -4
        ax.annotate(f"{d:+.1f}% ({c_rms:.2f}Nm)", (d, bar.get_y() + bar.get_height() / 2),
                    xytext=(off, 0), textcoords="offset points", ha=ha, va="center",
                    fontsize=7.3, color=C_FAIL if d > 0 else C_PASS, fontweight="bold")

    short_labels = [j.replace("_joint", "") for j in joints]
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels, fontsize=8.0)
    ax.invert_yaxis()
    lo = min(-18.0, min(deltas) - 18.0)
    hi = max(18.0, max(deltas) + 18.0)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("RMS Torque Change vs Official Factory (%) — <= 0% is Cooler")
    n_cool = sum(1 for d in deltas if d <= 0.0)
    tot_d = thermal["total_sum_tau2_delta_pct"]
    extra = f" | All-39: {all39_delta:+.2f}%" if all39_delta is not None else ""
    ax.set_title(f"16-Joint Thermal ({subtitle_prefix}: {tot_d:+.1f}% sum(tau^2), {n_cool}/16 RMS <= Fac{extra})")

    p_cool = mpatches.Patch(color=C_PASS, label="<= Factory (Cooler/Equal)")
    p_hot = mpatches.Patch(color=C_FAIL, label="> Factory (Hotter)")
    ax.legend(handles=[p_cool, p_hot], loc="lower right", fontsize=7.5)


def make_executive_summary(cand: Dict[str, Any], fac: Dict[str, Any], out_path: Path, cand_label: str, show_rivals: bool) -> None:
    cmap, fmap = _scen_map(cand), _scen_map(fac)
    th_act = _compute_thermal_deltas(cand, fac, bucket="active_like_for_like")
    th_all = _compute_thermal_deltas(cand, fac, bucket="overall_non_stress")
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=220)
    _plot_lowspeed_6axis(axes[0, 0], cmap, fmap, cand_label, show_rivals=show_rivals)
    _plot_decoupling_zero(axes[0, 1], cmap, fmap, cand_label, show_rivals=show_rivals)
    _plot_obstacles_pct(axes[1, 0], cmap, fmap, cand_label)
    _plot_16joint_thermal_delta(
        axes[1, 1], th_act, cand_label,
        subtitle_prefix="Active-23",
        all39_delta=th_all["total_sum_tau2_delta_pct"],
    )

    gates = cand.get("comparison", {}).get("gates", {})
    n_pass = sum(1 for g in gates.values() if g.get("pass"))
    n_tot = len(gates)
    obs_ok = gates.get("obstacles_all_terrains", {}).get("pass", False)
    v_txt = (
        f"{n_pass}/{n_tot} Strict Gates | "
        f"{'8/8' if obs_ok else 'Obs'} Terrains | "
        f"Active-23 Thermal {th_act['total_sum_tau2_delta_pct']:+.1f}%"
    )
    fig.suptitle(
        f"DeepRobotics Lynx S10 Bounty #1 — 1000 Hz MuJoCo Evaluation ({cand_label} | {v_txt})",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.text(
        0.5, 0.008,
        "1000 Hz MuJoCo Physics / 50 Hz Policy / Exact 57D->16D sdk_deploy ONNX Contract (Zero C++ Edits). "
        "PR #47 & PR #48 reference points from published community reports (t/362, t/366).",
        ha="center", fontsize=8.0, color="#64748B",
    )
    fig.tight_layout(rect=[0.0, 0.025, 1.0, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_lowspeed_and_calibration(cand: Dict[str, Any], fac: Dict[str, Any], out_path: Path, cand_label: str, show_rivals: bool) -> None:
    cmap, fmap = _scen_map(cand), _scen_map(fac)
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=220)
    _plot_lowspeed_6axis(axes[0], cmap, fmap, cand_label, show_rivals=show_rivals)
    _plot_decoupling_zero(axes[1], cmap, fmap, cand_label, show_rivals=show_rivals)
    _plot_nominal_calibration(axes[2], cmap, fmap, cand_label, show_rivals=show_rivals)
    fig.suptitle(f"Lynx S10 Low-Speed Precision, Yaw Decoupling & Nominal Speed Calibration ({cand_label})",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_monotonicity_and_stress(cand: Dict[str, Any], fac: Dict[str, Any], out_path: Path, cand_label: str) -> None:
    cmap, fmap = _scen_map(cand), _scen_map(fac)
    fig = plt.figure(figsize=(16.5, 10.5), dpi=220)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25], hspace=0.35, wspace=0.25)

    # Row 1: Monotonicity sweeps
    for col, (grp, title, unit) in enumerate([
        ("sweep_x", "X Forward Sweep", "m/s"),
        ("sweep_y", "Y Lateral Sweep", "m/s"),
        ("sweep_yaw", "Yaw Rotation Sweep", "rad/s"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        f_rows = sorted([r for r in fac["scenarios"] if r["group"] == grp], key=lambda r: r["primary_cmd"])
        c_rows = sorted([r for r in cand["scenarios"] if r["group"] == grp], key=lambda r: r["primary_cmd"])
        if f_rows:
            fx = [r["primary_cmd"] for r in f_rows]
            fy = [r["primary_actual"] for r in f_rows]
            ax.plot(fx, fx, linestyle=":", color="#94A3B8", linewidth=1.1, label="Ideal y = x")
            ax.plot(fx, fy, marker="s", markersize=4.5, linestyle="--", color=C_FACTORY, linewidth=1.6, label="Official Factory")
        if c_rows:
            cx = [r["primary_cmd"] for r in c_rows]
            cy = [r["primary_actual"] for r in c_rows]
            ax.plot(cx, cy, marker="o", markersize=5.2, color=C_CAND, linewidth=2.1, label=cand_label)
        ax.axvline(0.05, color=C_PR47, linestyle=":", linewidth=0.9, alpha=0.8)
        ax.set_xlabel(f"Commanded ({unit})")
        ax.set_ylabel(f"Steady-State Actual ({unit})")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=7.6)

    # Row 2: Full Sim2Real Stress Suite (+0.05 X, Y, Yaw across perturbations)
    ax_s = fig.add_subplot(gs[1, :])
    stress_rows = [r for r in cand["scenarios"] if r["group"] == "stress"]
    tags = list(dict.fromkeys(r["stress_tag"] for r in stress_rows))
    if tags:
        xs = np.arange(len(tags))
        w = 0.25
        vx = [cmap[f"stress_{t}_x"]["primary_actual"] if f"stress_{t}_x" in cmap else 0.0 for t in tags]
        vy = [cmap[f"stress_{t}_y"]["primary_actual"] if f"stress_{t}_y" in cmap else 0.0 for t in tags]
        wz = [cmap[f"stress_{t}_yaw"]["primary_actual"] if f"stress_{t}_yaw" in cmap else 0.0 for t in tags]

        ax_s.axhspan(0.042, 0.058, color=C_BAND, alpha=0.50, zorder=0, label="Ideal Band [0.042, 0.058]")
        ax_s.axhline(0.050, color="#0F172A", linestyle="--", linewidth=1.0, label="Command Target (0.050)")
        ax_s.axhline(0.038, color=C_FAIL, linestyle=":", linewidth=0.9, label="Hard Gate (0.038)")
        ax_s.axhline(0.0, color="#334155", linewidth=0.8)

        ax_s.bar(xs - w, vx, w, color=C_CAND, alpha=0.92, label=f"{cand_label}: X=+0.05")
        ax_s.bar(xs, vy, w, color=C_CAND_ALT, alpha=0.90, label=f"{cand_label}: Y=+0.05")
        ax_s.bar(xs + w, wz, w, color=C_CAND_YAW, alpha=0.88, label=f"{cand_label}: Yaw=+0.05")

        # Overlay Factory X=+0.05 stress line to highlight stiction collapse
        fvx = [fmap[f"stress_{t}_x"]["primary_actual"] if f"stress_{t}_x" in fmap else 0.0 for t in tags]
        ax_s.plot(xs, fvx, marker="x", markersize=5.5, linestyle="--", color=C_FACTORY, linewidth=1.3,
                  label="Factory: X=+0.05 (Y=0.000, Yaw<0)")

        ax_s.set_xticks(xs)
        ax_s.set_xticklabels([t.replace("_", "\n") for t in tags], fontsize=7.8)
        ax_s.set_ylabel("Steady-State Velocity at +0.05 Cmd (m/s or rad/s)")
        ax_s.set_ylim(min(-0.010, min(vx + vy + wz + fvx) - 0.005), max(0.076, max(vx + vy + wz) + 0.016))
        ax_s.set_title(f"Sim2Real Domain-Randomization Stress Suite ({len(tags)} Perturbations × 3 Axes = {len(tags)*3} Runs)")
        ax_s.legend(loc="upper right", ncol=3, fontsize=7.8)
    else:
        ax_s.text(0.5, 0.5, "No stress scenarios in candidate JSON", ha="center", va="center")

    fig.suptitle(f"Lynx S10 Monotonicity Sweeps & Sim2Real Stress Robustness ({cand_label})",
                 fontsize=13.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.06, right=0.98)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_obstacles_and_thermal_detail(cand: Dict[str, Any], fac: Dict[str, Any], out_path: Path, cand_label: str) -> None:
    cmap, fmap = _scen_map(cand), _scen_map(fac)
    thermal = _compute_thermal_deltas(cand, fac, bucket="active_like_for_like")
    th_all = _compute_thermal_deltas(cand, fac, bucket="overall_non_stress")
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 7.6), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Left: Raw obstacle progress (meters) Factory vs Candidate
    ax = axes[0]
    obs_order = [
        ("obs_track_official", "S10 Track\n(45s WP)"),
        ("obs_step_0.08m", "Steps 3×8cm"),
        ("obs_step_0.12m", "Steps 3×12cm"),
        ("obs_step_0.16m", "Steps 2×16cm"),
        ("obs_boxes_12cm_1.5", "Boxes 12cm\n@1.5 m/s"),
        ("obs_boxes_12cm_1.8", "Boxes 12cm\n@1.8 m/s"),
        ("obs_slope_15deg", "Slope 15 deg"),
        ("obs_slope_25deg", "Slope 25 deg"),
    ]
    avail = [(k, lbl) for k, lbl in obs_order if k in cmap and k in fmap]
    y = np.arange(len(avail))
    h = 0.36
    f_m = [float(fmap[k].get("track_progress_m") if k == "obs_track_official" else fmap[k]["max_x_m"]) for k, _ in avail]
    c_m = [float(cmap[k].get("track_progress_m") if k == "obs_track_official" else cmap[k]["max_x_m"]) for k, _ in avail]

    b1 = ax.barh(y - h / 2, f_m, h, color=C_FACTORY, alpha=0.85, label="Official Factory")
    b2 = ax.barh(y + h / 2, c_m, h, color=C_CAND, alpha=0.92, label=cand_label)
    for bar, v in zip(b1, f_m):
        ax.annotate(f"{v:.2f}m", (v, bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7.4, color=C_FACTORY)
    for bar, v, (k, _) in zip(b2, c_m, avail):
        fall_s = " [FALL]" if cmap[k]["fallen"] else ""
        ax.annotate(f"{v:.2f}m{fall_s}", (v, bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=7.6, color=C_FAIL if cmap[k]["fallen"] else C_CAND, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in avail])
    ax.invert_yaxis()
    ax.set_xlabel("Traversal Progress / Max X Distance (m)")
    ax.set_xlim(0, max(f_m + c_m) * 1.22)
    ax.set_title("Obstacle & Terrain Distance Comparison (Raw Meters)")
    ax.legend(loc="lower right")

    # Right: Side-by-side 16-Joint RMS Torque (Nm) + % Delta
    ax2 = axes[1]
    pj = thermal["per_joint"]
    joints = list(ROBOT_JOINT_ORDER)
    y2 = np.arange(len(joints))
    f_rms = [pj[j]["factory_rms_nm"] for j in joints]
    c_rms = [pj[j]["cand_rms_nm"] for j in joints]
    d_pct = [pj[j]["rms_delta_pct"] for j in joints]

    ax2.barh(y2 - h / 2, f_rms, h, color=C_FACTORY, alpha=0.82, label="Official Factory RMS (Nm)")
    c_cols = [C_FAIL if d > 0.0 else C_PASS for d in d_pct]
    ax2.barh(y2 + h / 2, c_rms, h, color=c_cols, alpha=0.90, label=f"{cand_label} RMS (green <= Fac, red > Fac)")
    for yi, cr, d in zip(y2, c_rms, d_pct):
        ax2.annotate(f"{cr:.2f} Nm ({d:+.1f}%)", (max(cr, pj[joints[yi]]["factory_rms_nm"]), yi),
                     xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                     fontsize=7.4, color=C_FAIL if d > 0 else C_PASS, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([j.replace("_joint", "") for j in joints], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("RMS Motor Torque (Nm) — Active-23 Like-for-Like Scenarios")
    ax2.set_xlim(0, max(f_rms + c_rms) * 1.38)
    ax2.set_title(
        f"All 16 Named Joints RMS (Active-23: {thermal['total_sum_tau2_delta_pct']:+.1f}% sum(tau^2) | "
        f"All-39: {th_all['total_sum_tau2_delta_pct']:+.2f}%)"
    )
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.suptitle(f"Lynx S10 Obstacle Mastery & 16-Joint Thermal Load Balance ({cand_label})",
                 fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Bounty #1 comparison PNG charts from eval_s10_mujoco.py JSONs.")
    parser.add_argument("--factory", type=str, required=True, help="Path to eval/factory_baseline.json")
    parser.add_argument("--candidate", type=str, required=True, help="Path to candidate eval JSON")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for PNG charts")
    parser.add_argument("--cand-label", type=str, default="Ours (S10 Bounty #1)", help="Legend label for candidate policy")
    parser.add_argument("--no-rivals", action="store_true", help="Omit published PR #47 / PR #48 reference markers")
    args = parser.parse_args()

    setup_style()
    fac = json.loads(Path(args.factory).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    show_rivals = not args.no_rivals

    files = [
        ("00_executive_summary.png", lambda p: make_executive_summary(cand, fac, p, args.cand_label, show_rivals)),
        ("01_lowspeed_and_calibration.png", lambda p: make_lowspeed_and_calibration(cand, fac, p, args.cand_label, show_rivals)),
        ("02_monotonicity_and_sim2real_stress.png", lambda p: make_monotonicity_and_stress(cand, fac, p, args.cand_label)),
        ("03_obstacles_and_16joint_thermal.png", lambda p: make_obstacles_and_thermal_detail(cand, fac, p, args.cand_label)),
    ]
    for fname, fn in files:
        dest = out_dir / fname
        fn(dest)
        print(f"[plot_bounty1] Wrote {dest} ({dest.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

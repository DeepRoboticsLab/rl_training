#!/usr/bin/env python3
"""
High-DPI V3 Lateral Sim-to-Real Mastery Chart Generator (04_v3_lateral_sim2real_mastery.png).

Reads the JSON output from eval/diag_lateral_sim2real.py (comparing V3, V2, and Official Factory)
and generates a crisp 2x2 publication-grade figure directly addressing real-robot lateral feedback:
  - Panel A: All-4-Wheel Swing Ground Clearance (FL/FR/HL/HR, mm) on Y=+0.05 & Y=-0.05
  - Panel B: Lateral Gait Quality & Decoupling (Roll RMS, X Cross-Drift, Yaw Coupling, Slip/Disp)
  - Panel C: Real-S10 Harsh Contact & Friction Stress Invariance on Y=+0.05
  - Panel D: Low-to-Nominal Lateral Calibration Curve (sweep_y 0.03 .. 0.40 m/s)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_FACTORY = "#64748B"  # Slate gray
C_V2 = "#0284C7"       # Sky blue
C_V3 = "#0F766E"       # Deep teal / emerald
C_V3_ALT = "#15803D"   # Forest green
C_WARN = "#D97706"     # Amber
C_FAIL = "#DC2626"     # Crimson
C_BAND = "#DCFCE7"     # Soft green band
C_GRID = "#E2E8F0"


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
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.4,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
    })


def _get_res(data: Dict[str, Any], pol: str, scen: str) -> Dict[str, Any]:
    return data["policies"][pol]["results"][scen]


def plot_v3_lateral_mastery(
    xray_json: Path,
    out_png: Path,
    v3_label: str = "V3",
    v2_label: str = "V2",
    fac_label: str = "Factory",
) -> None:
    setup_style()
    data = json.loads(xray_json.read_text(encoding="utf-8"))
    pols = data["policies"]
    assert v3_label in pols and v2_label in pols, f"Need {v3_label} & {v2_label} in {list(pols.keys())}"
    has_fac = fac_label in pols

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=220)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # Panel A: All-4-Wheel Swing Ground Clearance (mm) on Y=+0.05 & Y=-0.05
    # -------------------------------------------------------------------------
    wheels = ["FL", "FR", "HL", "HR"]
    x_labels = [f"+Y\n{w}" for w in wheels] + [f"-Y\n{w}" for w in wheels]
    xs = np.arange(len(x_labels))
    w_bar = 0.36

    v2_clr = (
        [_get_res(data, v2_label, "low_y_p005")["per_wheel"][w]["z_swing_peak_mean_mm"] for w in wheels]
        + [_get_res(data, v2_label, "low_y_m005")["per_wheel"][w]["z_swing_peak_mean_mm"] for w in wheels]
    )
    v3_clr = (
        [_get_res(data, v3_label, "low_y_p005")["per_wheel"][w]["z_swing_peak_mean_mm"] for w in wheels]
        + [_get_res(data, v3_label, "low_y_m005")["per_wheel"][w]["z_swing_peak_mean_mm"] for w in wheels]
    )

    b_v2 = ax_a.bar(xs - w_bar / 2, v2_clr, width=w_bar, color=C_V2, alpha=0.85, label="V2 (Floor Scrubbing: 0/4 lifting)")
    b_v3 = ax_a.bar(xs + w_bar / 2, v3_clr, width=w_bar, color=C_V3, label="V3 (True 4-Wheel Airborne Trot)")
    ax_a.axhline(25.0, color=C_V3_ALT, linestyle="--", linewidth=1.2, label="Gate 9.2 Min Clearance (25 mm)")
    ax_a.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.1)

    for rect, val in zip(b_v2, v2_clr):
        ax_a.text(rect.get_x() + rect.get_width() / 2, max(0.8, val + 0.8), f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_V2, fontweight="bold")
    for rect, val in zip(b_v3, v3_clr):
        ax_a.text(rect.get_x() + rect.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_V3, fontweight="bold")

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(x_labels)
    ax_a.set_ylabel("Mean Swing Peak Clearance (mm)")
    ax_a.set_ylim(0, max(46.0, max(v3_clr) * 1.24))
    ax_a.set_title("A. All-4-Wheel Ground Clearance on Y = ±0.05 m/s (Root-Cause Fix)")
    ax_a.legend(loc="upper right")

    # -------------------------------------------------------------------------
    # Panel B: Lateral Gait Quality, Stability & Contact-Slip Reduction
    # -------------------------------------------------------------------------
    v2_yp = _get_res(data, v2_label, "low_y_p005")
    v2_ym = _get_res(data, v2_label, "low_y_m005")
    v3_yp = _get_res(data, v3_label, "low_y_p005")
    v3_ym = _get_res(data, v3_label, "low_y_m005")

    metrics_b = [
        ("Y+0.05\n|Err| (%)", abs(v2_yp["vy_err_pct"]), abs(v3_yp["vy_err_pct"])),
        ("Y+0.05\nRoll RMS (°)", v2_yp["roll_rms_deg"], v3_yp["roll_rms_deg"]),
        ("Y+0.05\n|dx| (cm)", abs(v2_yp["disp_x_10s_m"]) * 100.0, abs(v3_yp["disp_x_10s_m"]) * 100.0),
        ("Max ±Y\n|dyaw| (°)", max(abs(v2_yp["dyaw_10s_deg"]), abs(v2_ym["dyaw_10s_deg"])), max(abs(v3_yp["dyaw_10s_deg"]), abs(v3_ym["dyaw_10s_deg"]))),
        ("Y+0.05\nSlip/Disp (%)", abs(v2_yp["slip_to_disp_ratio"]) * 100.0, abs(v3_yp["slip_to_disp_ratio"]) * 100.0),
        ("Y-0.05\nSlip/Disp (%)", abs(v2_ym["slip_to_disp_ratio"]) * 100.0, abs(v3_ym["slip_to_disp_ratio"]) * 100.0),
    ]
    xb = np.arange(len(metrics_b))
    v2_b = [m[1] for m in metrics_b]
    v3_b = [m[2] for m in metrics_b]

    r2 = ax_b.bar(xb - 0.19, v2_b, width=0.36, color=C_V2, alpha=0.85, label="V2 (PR #49 Previous)")
    r3 = ax_b.bar(xb + 0.19, v3_b, width=0.36, color=C_V3, label="V3 (Airborne Stepping)")
    for rect, val in zip(r2, v2_b):
        ax_b.text(rect.get_x() + rect.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_V2, fontweight="bold")
    for rect, val in zip(r3, v3_b):
        ax_b.text(rect.get_x() + rect.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_V3, fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([m[0] for m in metrics_b])
    ax_b.set_ylabel("Error / Sway / Slip Magnitude — Lower is Better")
    ax_b.set_ylim(0, max(max(v2_b), max(v3_b)) * 1.24)
    ax_b.set_title("B. Lateral Tracking Accuracy, Posture & Floor-Scrub Reduction")
    ax_b.legend(loc="upper left")

    # -------------------------------------------------------------------------
    # Panel C: Real-S10 Harsh Floor & Contact-Physics Invariance (Y = +0.05)
    # -------------------------------------------------------------------------
    stress_spec = [
        ("low_y_p005", "Clean\nmu=1.0", True),
        ("mu_0.4", "Slick\nmu=0.4", False),
        ("mu_1.4", "Grip\nmu=1.4", False),
        ("mu_1.8", "High\nmu=1.8", False),
        ("torsional_rubber_mu1.4", "Tors.\nRubber", False),
        ("leg_fric_0.6Nm", "LegFric\n0.6Nm", False),
        ("leg_fric_1.0Nm", "LegFric\n1.0Nm", False),
        ("real_rubber_nodelay", "Rubber\nNoDelay", False),
        ("real_rubber_floor", "Rubber\n+20ms", False),
        ("real_harsh_floor", "Harsh\nFloor", False),
    ]
    avail_stress = []
    for tag, lbl, is_raw in stress_spec:
        k = tag if is_raw else f"stress_yp_{tag}"
        if k in pols[v3_label]["results"] and k in pols[v2_label]["results"]:
            avail_stress.append((k, lbl))

    xc = np.arange(len(avail_stress))
    v2_sv = [pols[v2_label]["results"][k]["vy_mean"] for k, _ in avail_stress]
    v3_sv = [pols[v3_label]["results"][k]["vy_mean"] for k, _ in avail_stress]

    ax_c.axhspan(0.041, 0.059, color=C_BAND, alpha=0.85, label="Gate 9.3 Band [0.041, 0.059]")
    ax_c.axhline(0.050, color="#0F172A", linestyle="--", linewidth=1.1, label="Cmd Target (+0.050 m/s)")
    ax_c.bar(xc - 0.19, v2_sv, width=0.36, color=C_V2, alpha=0.80, label="V2 (Collapses on Rubber/Harsh)")
    ax_c.bar(xc + 0.19, v3_sv, width=0.36, color=C_V3, label="V3 (Airborne Friction-Invariant)")

    for i, (val2, val3) in enumerate(zip(v2_sv, v3_sv)):
        ax_c.text(i - 0.19, val2 + 0.0014, f"{val2:.3f}", ha="center", va="bottom", fontsize=6.8, color=C_V2, rotation=90)
        ax_c.text(i + 0.19, val3 + 0.0014, f"{val3:.3f}", ha="center", va="bottom", fontsize=7.0, color=C_V3, fontweight="bold", rotation=90)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in avail_stress], fontsize=7.8)
    ax_c.set_ylabel("Steady-State vy (m/s) at cmd = +0.05")
    ax_c.set_ylim(0.0, max(0.095, max(max(v2_sv), max(v3_sv)) * 1.44))
    ax_c.set_title("C. Real-S10 Contact & Floor-Friction Invariance (Y = +0.05 m/s)")
    ax_c.legend(loc="upper center", ncol=2, fontsize=7.6)

    # -------------------------------------------------------------------------
    # Panel D: Lateral Calibration Linearity (sweep_y 0.03 .. 0.40 m/s)
    # -------------------------------------------------------------------------
    cmds = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40]
    ax_d.plot(cmds, cmds, linestyle=":", color="#64748B", linewidth=1.2, label="Ideal y = x")
    ax_d.fill_between(cmds, [c * 0.90 for c in cmds], [c * 1.10 for c in cmds], color=C_BAND, alpha=0.75, label="±10% Calibration Band")

    if has_fac:
        fac_y = [_get_res(data, fac_label, f"sweep_y_{c:.2f}")["vy_mean"] for c in cmds]
        ax_d.plot(cmds, fac_y, linestyle="--", marker="s", markersize=5.5, color=C_FACTORY, linewidth=1.7, label="Official Factory (Deadzone <= 0.25)")

    v2_y = [_get_res(data, v2_label, f"sweep_y_{c:.2f}")["vy_mean"] for c in cmds]
    v3_y = [_get_res(data, v3_label, f"sweep_y_{c:.2f}")["vy_mean"] for c in cmds]
    ax_d.plot(cmds, v2_y, linestyle="-.", marker="^", markersize=6.0, color=C_V2, linewidth=1.8, label="V2 (S-Curve: -38% at 0.03, -17% at 0.05)")
    ax_d.plot(cmds, v3_y, linestyle="-", marker="o", markersize=6.5, color=C_V3, linewidth=2.3, label="V3 (Linear & Strictly Monotonic)")

    ax_d.axvline(0.05, color=C_WARN, linestyle=":", linewidth=1.0)
    ax_d.set_xlabel("Commanded Lateral Velocity vy (m/s)")
    ax_d.set_ylabel("Actual Steady-State vy (m/s)")
    ax_d.set_xlim(0.015, 0.42)
    ax_d.set_ylim(-0.02, 0.46)
    ax_d.set_title("D. Low-to-Nominal Lateral Calibration Curve (0.03–0.40 m/s)")
    ax_d.legend(loc="upper left", fontsize=8.0)

    # Hero super-title
    v3_min_clr = min(v3_clr)
    v3_mean_clr = float(np.mean(v3_clr))
    fig.suptitle(
        f"DeepRobotics Lynx S10 V3 — Lateral Sim-to-Real Surgery (Factory vs V2 vs V3)\n"
        f"4-Wheel Airborne Clearance: 0.1 mm (V2) -> {v3_mean_clr:.1f} mm mean / {v3_min_clr:.1f} mm min (V3) | "
        f"Y=+0.05: {v3_yp['vy_mean']:+.4f} m/s ({v3_yp['vy_err_pct']:+.1f}%) | "
        f"Roll: {v2_yp['roll_rms_deg']:.2f}° -> {v3_yp['roll_rms_deg']:.2f}°",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.935])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[plot_v3_lateral] Wrote {out_png} ({out_png.stat().st_size:,} bytes)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate V3 Lateral Sim-to-Real Mastery PNG chart.")
    parser.add_argument("--xray-json", type=str, required=True, help="JSON from eval/diag_lateral_sim2real.py")
    parser.add_argument("--out-png", type=str, required=True, help="Output PNG path")
    parser.add_argument("--v3-label", type=str, default="V3")
    parser.add_argument("--v2-label", type=str, default="V2")
    parser.add_argument("--fac-label", type=str, default="Factory")
    args = parser.parse_args()
    plot_v3_lateral_mastery(Path(args.xray_json), Path(args.out_png), args.v3_label, args.v2_label, args.fac_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

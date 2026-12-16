#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Unit & End-to-End Smoke Tests for Closed-Loop Multi-Offset ES Refiner (patches/es_refine_s10.py)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
BOUNTY_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import es_refine_s10 as es  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402


def _find_base_onnx() -> Path:
    for p in (
        BOUNTY_DIR / "infra" / "candidates" / "stage3_v2_run6e_G4_round21.onnx",
        BOUNTY_DIR / "repos" / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx",
    ):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not find base ONNX policy for testing.")


def test_subspace_and_sigma_mask() -> None:
    assert es.parse_subspace_rows("fr") == [4, 5]
    assert es.parse_subspace_rows("legs") == list(range(12))
    assert es.parse_subspace_rows("all") == list(range(16))
    assert es.parse_subspace_rows("4, 5, 13") == [4, 5, 13]

    m_all = es.build_sigma_mask(list(range(16)), fr_mult=2.5, wheel_mult=0.35)
    assert m_all.shape == (16, 129)
    assert np.allclose(m_all[4], 2.5) and np.allclose(m_all[5], 2.5)
    assert np.allclose(m_all[0], 1.0) and np.allclose(m_all[11], 1.0)
    assert np.allclose(m_all[12:], 0.35)
    print("[PASS] test_subspace_and_sigma_mask")


def test_load_factory_refs() -> None:
    bj = BOUNTY_DIR / "eval" / "factory_baseline.json"
    refs = es.load_factory_refs(bj if bj.is_file() else None)
    for k in (
        "obs_step_0.08m", "obs_step_0.12m", "obs_step_0.16m",
        "obs_boxes_12cm_1.5", "obs_boxes_12cm_1.8",
        "obs_slope_15deg", "obs_slope_25deg", "obs_track_official",
    ):
        mx, mz = refs["obs_req"][k]
        assert mx > 4.0 and mz > 0.3, f"Bad ref for {k}: {(mx, mz)}"
    if bj.is_file():
        assert len(refs["fac_s2_by_scen"]) >= 30
        assert len(refs["fac_rms2_by_scen"]) >= 30
        assert refs["fac_s2_by_scen"]["obs_track_official"].shape == (16,)
        assert refs["fac_rms2_by_scen"]["obs_track_official"].shape == (16,)
        assert refs["fac_dur_by_scen"]["obs_track_official"] == 45.0
        assert refs["fac_dur_by_scen"]["zero_cmd"] == 10.0
    print(f"[PASS] test_load_factory_refs (scens={len(refs['fac_s2_by_scen'])}, track_wp={refs['track_wp_req']})")


def test_moving_avg_and_delta_apply() -> None:
    arr = np.arange(10, dtype=np.float64)
    ma = es._moving_avg(arr, 4)
    assert len(ma) == 7
    assert abs(ma[0] - 1.5) < 1e-12 and abs(ma[-1] - 7.5) < 1e-12

    base_onnx = _find_base_onnx()
    ws = _extract_onnx_weights_pure_np(base_onnx)
    target_rows = es.parse_subspace_rows("legs")
    delta = np.full((len(target_rows), 129), 0.005, dtype=np.float64)
    ws_new = es._apply_delta_to_weights(ws, target_rows, delta)
    # Hidden layers unchanged bit-exact
    for i in range(3):
        assert np.array_equal(ws[i][0], ws_new[i][0])
        assert np.array_equal(ws[i][1], ws_new[i][1])
    # Wheel rows 12:16 unchanged bit-exact; leg rows changed
    assert np.array_equal(ws[-1][0][12:], ws_new[-1][0][12:])
    assert np.array_equal(ws[-1][1][12:], ws_new[-1][1][12:])
    assert np.allclose(ws_new[-1][0][:12] - ws[-1][0][:12], 0.005, atol=1e-5)
    print("[PASS] test_moving_avg_and_delta_apply")


def test_centered_ranks_and_zero_ortho() -> None:
    # Cliff outlier (-3000) must NOT explode rank scale
    vals = np.array([-3000.0, -2500.0, 100.0, 105.0, 110.0], dtype=np.float64)
    ranks = es.compute_centered_ranks(vals)
    assert ranks.shape == (5,)
    assert abs(ranks[0] - (-0.5)) < 1e-12 and abs(ranks[-1] - 0.5) < 1e-12
    assert np.all(np.diff(ranks) > 0)

    # Zero-standing orthogonal projection removes 1D standing component to < 1e-12
    base_onnx = _find_base_onnx()
    sdk = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk)
    ws = _extract_onnx_weights_pure_np(base_onnx)
    u = es.compute_zero_standing_feature_unit(ws, assets)
    assert u.shape == (129,) and abs(float(np.linalg.norm(u)) - 1.0) < 1e-9
    rng = np.random.default_rng(42)
    M = rng.standard_normal((12, 129))
    Mp = es.project_orthogonal_rows(M, u)
    assert float(np.max(np.abs(Mp @ u))) < 1e-12

    # Full-81 ranking strictly prioritizes 8/8 and deeper thermal margin
    s7 = es._full81_rank_score({"gates_passed": 7, "gates_total": 8, "act23_worst_pct": -5.0, "act23_worst_rms_pct": -3.0, "all39_pct": -5.0})
    s8_a = es._full81_rank_score({"gates_passed": 8, "gates_total": 8, "act23_worst_pct": -0.5, "act23_worst_rms_pct": -0.3, "all39_pct": -1.0})
    s8_b = es._full81_rank_score({"gates_passed": 8, "gates_total": 8, "act23_worst_pct": -3.5, "act23_worst_rms_pct": -2.0, "all39_pct": -3.0})
    assert s8_b > s8_a > s7
    # Verify exact eval_s10_mujoco.py CLI flags (--policy, --baseline, NOT --candidate/--baseline-json!)
    cmd = es._build_full81_cmd(Path("eval.py"), Path("p.onnx"), Path("b.json"), Path("sdk"), Path("out"), 48)
    assert "--policy" in cmd and "--baseline" in cmd and "--candidate" not in cmd and "--baseline-json" not in cmd
    print("[PASS] test_centered_ranks_and_zero_ortho")


def test_end_to_end_fast_es_export() -> None:
    import onnxruntime as ort

    base_onnx = _find_base_onnx()
    bj = BOUNTY_DIR / "eval" / "factory_baseline.json"
    with tempfile.TemporaryDirectory(prefix="s10_es_test_") as td:
        out_dir = Path(td)
        rc = es.main([
            "--base-onnx", str(base_onnx),
            "--out-dir", str(out_dir),
            "--baseline-json", str(bj),
            "--subspace", "legs",
            "--generations", "2",
            "--pop-pairs", "2",
            "--top-k", "2",
            "--sigma", "0.003",
            "--max-delta", "0.015",
            "--offsets", "0.0",
            "--crn-jitter", "0.0",
            "--workers", "2",
            "--seed", "7",
            "--fast-mode",
        ])
        assert rc == 0
        final_onnx = out_dir / "es_final_best.onnx"
        summary_json = out_dir / "es_summary.json"
        assert final_onnx.is_file(), "es_final_best.onnx missing"
        assert summary_json.is_file(), "es_summary.json missing"
        assert final_onnx.stat().st_size == base_onnx.stat().st_size, "ONNX byte size mismatch!"

        summary = json.loads(summary_json.read_text(encoding="utf-8"))
        assert len(summary["history"]) == 2
        assert all(h["linf_delta"] <= 0.01501 for h in summary["history"])
        assert summary["final_export"]["max_ort_np_diff"] < 1e-5
        assert summary["final_export"]["max_untouched_diff"] == 0.0

        # Verify bit-exact 0.0 diff on untouched wheel outputs 12:16 across 32 random inputs
        s_base = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
        s_new = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(123)
        X = rng.standard_normal((32, 57)).astype(np.float32) * 0.4
        in_name = s_base.get_inputs()[0].name
        out_name = s_base.get_outputs()[0].name
        y_base = np.vstack([s_base.run([out_name], {in_name: X[i : i + 1]})[0] for i in range(32)])
        y_new = np.vstack([s_new.run([out_name], {in_name: X[i : i + 1]})[0] for i in range(32)])
        wheel_diff = float(np.max(np.abs(y_new[:, 12:] - y_base[:, 12:])))
        assert wheel_diff == 0.0, f"Untouched wheel outputs drifted by {wheel_diff}!"
        print(f"[PASS] test_end_to_end_fast_es_export (bytes={final_onnx.stat().st_size}, wheel_diff={wheel_diff})")


def main() -> int:
    test_subspace_and_sigma_mask()
    test_load_factory_refs()
    test_moving_avg_and_delta_apply()
    test_centered_ranks_and_zero_ortho()
    test_end_to_end_fast_es_export()
    print("ALL 5/5 ES REFINER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

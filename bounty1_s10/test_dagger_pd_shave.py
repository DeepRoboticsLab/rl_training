#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Unit tests for Run #8A On-Policy DAgger + Adaptive 16-Joint 21-NonBox PD-Torque-Shave (dagger_pd_shave_s10.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
BOUNTY_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import dagger_pd_shave_s10 as dag  # noqa: E402
import es_refine_s10 as es  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402


def _find_onnx_pair() -> tuple[Path, Path]:
    fac = BOUNTY_DIR / "repos" / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx"
    init = BOUNTY_DIR / "infra" / "candidates" / "d8_w2_28_uf16_wkw.onnx"
    if not init.is_file():
        init = BOUNTY_DIR / "infra" / "candidates" / "stage3_v2_run6e_G4_round21.onnx"
    if not init.is_file():
        init = fac
    return init, fac


def test_episode_plan_structure() -> None:
    specs = dag.build_episode_specs(fast_mode=False, boxes_teacher="anchor")
    assert len(specs) >= 65
    n_sl25 = sum(1 for sp in specs if sp["terr"] == "slope_25")
    assert n_sl25 >= 6, f"Expected >=6 slope_25 lock copies, got {n_sl25}"
    # Verify ZERO torque shave on zero, low6, G6, boxes, step12/16, slope15/25
    for sp in specs:
        if sp["terr"] in ("obs_boxes_12cm", "step_0.12", "step_0.16", "slope_15", "slope_25"):
            assert sp["shave"] == 0.0, f"Forbidden shave on hard obstacle {sp['tag']}"
        if sp["tag"].startswith(("zero", "low_", "g6_")):
            assert sp["shave"] == 0.0, f"Forbidden shave on precision anchor {sp['tag']}"
            assert sp["teacher"] == "anchor"
        if sp["terr"] in ("obs_boxes_12cm", "step_0.12", "step_0.16"):
            assert sp["teacher"] == "anchor"
    # Verify factory mode switches boxes teacher cleanly
    specs_f = dag.build_episode_specs(fast_mode=False, boxes_teacher="factory")
    assert all(sp["teacher"] == "factory" for sp in specs_f if sp["terr"] == "obs_boxes_12cm")
    # Verify all 21 non-box Active scenarios covered (with sweep_x_0.05 == low_x_p005)
    scens = {sp["scen"] for sp in specs} | {"sweep_x_0.05"}
    missing = dag.NONBOX_ACTIVE21 - scens
    assert not missing, f"Missing Active-21 scenarios in plan: {missing}"
    print(f"[PASS] test_episode_plan_structure (n_eps={len(specs)}, sl25={n_sl25}, 21/21 non-box covered)")


def test_adaptive_joint_weights() -> None:
    bj = BOUNTY_DIR / "eval" / "factory_baseline.json"
    refs = es.load_factory_refs(bj)
    # Simulate hot hl_hipy (+10%) and cool fr_hipy (-10%) on obs_track_official
    f_trk = refs["fac_s2_by_scen"]["obs_track_official"].copy()
    f_r2 = refs["fac_rms2_by_scen"]["obs_track_official"].copy()
    c_trk = f_trk * 0.90
    c_r2 = f_r2 * 0.90
    c_trk[7] = f_trk[7] * 1.12  # hl_hipy hot (+12%)
    c_r2[7] = f_r2[7] * 1.12
    w, info = dag.compute_adaptive_joint_weights(
        {"obs_track_official": (c_trk, 45.0)},
        {"obs_track_official": c_r2},
        refs,
        target_margin_pct=-7.0,
    )
    assert w.shape == (16,)
    assert abs(float(np.mean(w[:12])) - 1.0) < 1e-5
    assert abs(float(np.mean(w[12:])) - 1.0) < 1e-5
    assert w[7] > 2.5 * w[4], f"Hot hl_hipy weight {w[7]:.2f} did not spike above cool fr_hipy {w[4]:.2f}!"
    assert info["worst_s2_j"] == "hl_hipy_joint"
    print(f"[PASS] test_adaptive_joint_weights (w[hl_hipy]={w[7]:.2f} vs w[fr_hipy]={w[4]:.2f}, info={info})")


def test_rollout_and_jitter_workers() -> None:
    init_p, fac_p = _find_onnx_pair()
    sdk = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk)
    ws_init = _extract_onnx_weights_pure_np(init_p)
    ws_fac = _extract_onnx_weights_pure_np(fac_p)
    dag._init_dagger_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]), ws_init, ws_fac)

    fast_specs = dag.build_episode_specs(fast_mode=True)
    tr = dag._rollout_episode_worker((fast_specs[3], ws_init, 0.0, 123))  # track_0
    assert tr["obs"].shape[1] == 57 and tr["act"].shape[1] == 16 and tr["obs"].shape[0] > 50
    assert tr["shv"].max() > 0.5 and not tr["fallen"]

    tr_b = dag._rollout_episode_worker((fast_specs[2], ws_init, 0.0, 124))  # boxes15_0
    assert tr_b["shv"].max() == 0.0  # ZERO shave on boxes!
    print(f"[PASS] test_rollout_and_jitter_workers (track rows={tr['obs'].shape[0]}, boxes max_shv={tr_b['shv'].max()})")


def test_torch_train_step_if_available() -> None:
    try:
        import torch
    except ImportError:
        print("[SKIP] test_torch_train_step_if_available (torch not in eval/.venv; run with ComfyUI venv)")
        return
    from warmstart_utils import build_elu_mlp_from_weights

    init_p, _ = _find_onnx_pair()
    ws = _extract_onnx_weights_pure_np(init_p)
    actor = build_elu_mlp_from_weights(ws)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    rng = np.random.default_rng(7)
    obs = rng.normal(0.0, 0.3, size=(256, 57)).astype(np.float32)
    obs[:, 5] = -1.0
    act = np.stack([mrp.mlp_forward_np(obs[i], ws) for i in range(256)], axis=0).astype(np.float32)
    bcw = np.ones(256, dtype=np.float32)
    shv = np.ones(256, dtype=np.float32)
    jw = np.ones(16, dtype=np.float32)
    jw[7] = 3.0
    b0, b1 = dag.train_round_torch(actor, opt, obs, act, bcw, shv, jw, lambda_pd=0.01, epochs=2, batch_size=64, device=torch.device("cpu"))
    assert np.isfinite(b0) and np.isfinite(b1)
    # Verify parameters updated cleanly and stayed finite
    for p in actor.parameters():
        assert torch.all(torch.isfinite(p))
    print(f"[PASS] test_torch_train_step_if_available (bc: {b0:.6f} -> {b1:.6f})")


def main() -> int:
    test_episode_plan_structure()
    test_adaptive_joint_weights()
    test_rollout_and_jitter_workers()
    test_torch_train_step_if_available()
    print("ALL DAGGER PD-SHAVE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

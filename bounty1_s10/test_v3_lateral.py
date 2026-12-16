#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Unit & Physics Verification Suite for V3 Real-S10 Lateral Stepping & Surgical Graft (#608)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
BOUNTY_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import es_gate9_specialist as esg9  # noqa: E402
import es_refine_s10 as esref  # noqa: E402
import es_unified_v3_polish as esuni  # noqa: E402
import graft_v3_lateral_s10 as graft  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402
import preseed_trot_v3 as preseed  # noqa: E402
import surgical_yband_patch_s10 as syb  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402


def _find_v2_onnx() -> Path:
    for p in (
        BOUNTY_DIR / "release" / "s10_bounty1_v2" / "policy.onnx",
        BOUNTY_DIR / "infra" / "candidates" / "d8_w2_28_uf16_wkw.onnx",
        BOUNTY_DIR / "repos" / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx",
    ):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not find V2 or Factory ONNX for testing.")


def test_v3_real_lateral_dr_and_restore() -> None:
    import mujoco

    sdk = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk)
    mrp._init_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))

    # Apply harsh real rubber floor DR
    dr_rubber = mrp.DRParams(
        friction=1.80,
        stiction_nm=0.35,
        leg_stiction_nm=1.10,
        kp_scale=0.85,
        kd_scale=1.15,
        torsional_fric=0.15,
        rolling_fric=0.025,
        solref_time=0.018,
        payload_kg=3.0,
        action_delay_ms=20,
    )
    assert dr_rubber.as_normalized_vec().shape == (7,)
    model, _ = mrp._apply_dr_to_flat_model(mujoco, dr_rubber)
    wf = mrp._W_STATE["wheel_floor_geoms"]
    assert len(wf) == 5, f"Expected floor + 4 wheel geoms, got {len(wf)}"
    assert np.all(model.geom_condim[wf] == 6)
    assert np.allclose(model.geom_friction[wf, 0], 1.80)
    assert np.allclose(model.geom_friction[wf, 1], 0.15)
    assert np.allclose(model.geom_friction[wf, 2], 0.025)
    assert np.allclose(model.geom_solref[wf, 0], 0.018)
    leg_dofs = [6 + i for i in range(16) if not mrp.IS_WHEEL_ROBOT[i]]
    whl_dofs = [6 + i for i in range(16) if mrp.IS_WHEEL_ROBOT[i]]
    assert np.allclose(model.dof_frictionloss[leg_dofs], 1.10)
    assert np.allclose(model.dof_frictionloss[whl_dofs], 0.35)

    # Now restore clean DRParams() and verify bit-exact restoration of condim, solref, friction, frictionloss!
    model_c, _ = mrp._apply_dr_to_flat_model(mujoco, mrp.DRParams())
    assert np.array_equal(model_c.geom_condim, mrp._W_STATE["orig_geom_condim"])
    assert np.array_equal(model_c.geom_solref, mrp._W_STATE["orig_geom_solref"])
    assert np.array_equal(model_c.geom_friction, mrp._W_STATE["orig_geom_friction"])
    assert np.array_equal(model_c.dof_frictionloss, mrp._W_STATE["orig_dof_frictionloss"])
    print("[PASS] test_v3_real_lateral_dr_and_restore")


def test_v3_dr_sampler_and_command_linearity() -> None:
    rng = np.random.default_rng(2026)
    drs = [mrp.sample_continuous_dr(rng, dr_prob=1.0, dr_mode="real_lateral_v3") for _ in range(300)]
    assert any(d.friction is not None and d.friction >= 1.7 for d in drs)
    assert any(d.friction is not None and d.friction <= 0.5 for d in drs)
    assert any(d.leg_stiction_nm >= 1.0 for d in drs)
    assert any(d.torsional_fric >= 0.10 for d in drs)
    assert any(d.kp_scale <= 0.85 for d in drs)
    assert any(d.action_delay_ms >= 20 for d in drs)
    assert all(d.as_normalized_vec().shape == (7,) for d in drs)

    cmds = [mrp.sample_continuous_command(rng, forced_regime="low_y", forced_sign=1.0, dr_mode="real_lateral_v3")[0] for _ in range(400)]
    vys = [float(c[1]) for c in cmds]
    assert min(vys) < 0.030 and max(vys) > 0.35
    near_005 = sum(1 for v in vys if 0.042 <= v <= 0.062)
    assert near_005 >= 150, f"Expected dense +-0.05 coverage, got {near_005}/400"
    print(f"[PASS] test_v3_dr_sampler_and_command_linearity (near_005={near_005}/400, range=[{min(vys):.3f},{max(vys):.3f}])")


def test_v3_lateral_rollout_metrics_on_v2() -> None:
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    rcfg = mrp.RewardConfig(
        dr_mode="real_lateral_v3",
        lateral_v3=True,
        lat_clear_weight=16.0,
        lat_slip_weight=14.0,
        lat_roll_weight=60.0,
        lat_target_clear_m=0.042,
    )
    ep = mrp._rollout_episode_worker((
        ws, np.full(16, 0.01, np.float32), 160, 77, 1.0, rcfg, "low_y", 1.0, 0.5, 0.005,
    ))
    assert not ep["fallen"], "V2 fell during V3 lateral rollout smoke test!"
    assert np.all(np.isfinite(ep["rew"])) and np.all(np.isfinite(ep["cobs"]))
    assert ep["cobs"].shape[1] == mrp.CRITIC_DIM == 72
    assert ep["min_peak_clear_m"] >= 0.0 and ep["stance_slip_rms"] >= 0.0 and ep["roll_rms_deg"] >= 0.0
    print(
        f"[PASS] test_v3_lateral_rollout_metrics_on_v2 "
        f"(ratio={ep['track_ratio']:.2f}, min_clr={ep['min_peak_clear_m']*100:.2f}cm, "
        f"mean_clr={ep['mean_peak_clear_m']*100:.2f}cm, slip={ep['stance_slip_rms']:.4f}, roll={ep['roll_rms_deg']:.2f}d)"
    )


def test_graft_teacher_blend_and_plan() -> None:
    # Obstacles, zero, pure X, pure Yaw, and sweep_y>=0.40 (blend mode) MUST be 100% V2!
    assert graft.compute_graft_teacher_weights((1.5, 0.0, 0.0), is_obs_ep=True) == {"v2": 1.0}
    assert graft.compute_graft_teacher_weights((0.0, 0.0, 0.0), is_obs_ep=False) == {"v2": 1.0}
    assert graft.compute_graft_teacher_weights((0.05, 0.0, 0.0), is_obs_ep=False) == {"v2": 1.0}
    assert graft.compute_graft_teacher_weights((0.0, 0.0, 0.05), is_obs_ep=False) == {"v2": 1.0}
    assert graft.compute_graft_teacher_weights((0.0, 0.40, 0.0), is_obs_ep=False, y_nom_teacher="blend") == {"v2": 1.0}
    assert graft.compute_graft_teacher_weights((0.0, 0.50, 0.0), is_obs_ep=False, y_nom_teacher="blend") == {"v2": 1.0}

    # Pure Y in [0.025, 0.28] MUST be 100% y_pos / y_neg!
    for v in (0.03, 0.05, 0.07, 0.10, 0.15, 0.25):
        assert graft.compute_graft_teacher_weights((0.0, v, 0.0), is_obs_ep=False) == {"y_pos": 1.0}
        assert graft.compute_graft_teacher_weights((0.0, -v, 0.0), is_obs_ep=False) == {"y_neg": 1.0}

    # Smooth diagonal blend
    wd = graft.compute_graft_teacher_weights((0.05, 0.05, 0.0), is_obs_ep=False)
    assert abs(wd["v2"] - 0.5) < 1e-6 and abs(wd["y_pos"] - 0.5) < 1e-6

    specs = graft.build_graft_episode_specs(fast_mode=False)
    assert len(specs) >= 75
    assert any("rubber_nodel" in s["tag"] for s in specs)
    assert any("soft_mat" in s["tag"] for s in specs)
    assert any("slick_del" in s["tag"] for s in specs)
    assert any("harsh_real" in s["tag"] for s in specs)
    assert any("dj_rev_y" in s["tag"] for s in specs)

    # Smoke-run graft rollout worker on V2
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    sdk = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk)
    graft._init_graft_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]), ws, ws, ws, "blend")
    fast_specs = graft.build_graft_episode_specs(fast_mode=True)
    tr = graft._graft_rollout_worker((fast_specs[1], ws, 0.0, 99))
    assert not tr["fallen"] and tr["obs"].shape[1] == 57 and tr["act"].shape[1] == 16 and tr["obs"].shape[0] > 50
    print(f"[PASS] test_graft_teacher_blend_and_plan (n_specs={len(specs)}, rollout_rows={tr['obs'].shape[0]})")


def test_v3_recipes_parse() -> None:
    for rname in ("spec_low_y_pos_v3.json", "spec_low_y_neg_v3.json"):
        rp = THIS_DIR / "recipes" / rname
        assert rp.is_file(), f"Missing {rp}"
        args = mrp.parse_args(["--recipe-json", str(rp)])
        assert args.lateral_v3 is True
        assert args.dr_mode == "real_lateral_v3"
        assert args.lat_clear_weight == 22.0
        assert args.lat_slip_weight == 18.0
        assert args.lat_roll_weight == 60.0
        assert abs(args.lat_target_clear_m - 0.032) < 1e-6
    for rname in ("spec_low_y_pos_v32.json", "spec_low_y_neg_v32.json"):
        rp = THIS_DIR / "recipes" / rname
        assert rp.is_file(), f"Missing {rp}"
        args = mrp.parse_args(["--recipe-json", str(rp)])
        assert args.lateral_v3 is True
        assert args.dr_mode == "real_lateral_v3"
        assert args.lat_clear_weight == 24.0
        assert args.lat_slip_weight == 28.0
        assert abs(args.lat_target_clear_m - 0.038) < 1e-6
        assert abs(args.overspeed_thresh - 1.03) < 1e-6
        assert abs(args.underspeed_thresh - 0.97) < 1e-6
    print("[PASS] test_v3_recipes_parse (pos & neg V3.1 + V3.2 recipes valid)")


def test_v31_preseed_and_antirelapse() -> None:
    # 1) Verify kinematic_trot_action produces finite, bounded, distinct +Y and -Y diagonal patterns
    a_pos = preseed.kinematic_trot_action(0.30, +0.05, 0.0, 0.0, 0.0, 0.0, np.zeros(3))
    a_neg = preseed.kinematic_trot_action(0.30, -0.05, 0.0, 0.0, 0.0, 0.0, np.zeros(3))
    assert a_pos.shape == (16,) and np.all(np.isfinite(a_pos))
    assert a_neg.shape == (16,) and np.all(np.isfinite(a_neg))
    assert float(np.max(np.abs(a_pos[:12]))) > 1.0 and float(np.max(np.abs(a_neg[:12]))) > 1.0
    # 2) Verify V3.1 relaxed low_y thermal ceiling (1.25x vs non-lateral_v3)
    c_v2, _ = mrp.compute_regime_thermal_ceilings("low_y", 0.05, 0.0, mrp.RewardConfig(lateral_v3=False), mrp.DRParams())
    c_v3, _ = mrp.compute_regime_thermal_ceilings("low_y", 0.05, 0.0, mrp.RewardConfig(lateral_v3=True), mrp.DRParams())
    leg_mask = ~mrp.IS_WHEEL_ROBOT
    assert np.allclose(c_v3[leg_mask], c_v2[leg_mask] * 1.25)
    assert np.allclose(c_v3[mrp.IS_WHEEL_ROBOT], c_v2[mrp.IS_WHEEL_ROBOT])
    # 3) Verify V3.1 grounded 0mm scrubbing earns strongly negative mean step reward on V2!
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    rcfg = mrp.RewardConfig(lateral_v3=True, lat_clear_weight=22.0, lat_slip_weight=18.0, lat_roll_weight=60.0)
    ep_v2 = mrp._rollout_episode_worker((ws, np.zeros(16, np.float32), 200, 77, 0.0, rcfg, "low_y", 1.0, 0.0, 0.0))
    v2_mean_rew = float(ep_v2["rew"].mean())
    assert v2_mean_rew < 0.0, f"Expected V3.1 anti-relapse reward to penalize 0mm scrubbing (<0), got {v2_mean_rew:.2f}"
    print(f"[PASS] test_v31_preseed_and_antirelapse (V2 0mm scrub mean_rew={v2_mean_rew:.1f} < 0, ceiling=1.25x)")


def test_v32_es_gate9_contract() -> None:
    sc_pos = esg9.build_gate9_scenarios(sign="pos", duration_s=6.0, include_zero=True)
    sc_neg = esg9.build_gate9_scenarios(sign="neg", duration_s=6.0, include_zero=True)
    sc_both = esg9.build_gate9_scenarios(sign="both", duration_s=10.0, include_zero=False)
    sc_pos_lo = esg9.build_gate9_scenarios(sign="pos", duration_s=6.0, include_zero=True, include_high_sweep=False)
    sc_pos_fg6 = esg9.build_gate9_scenarios(sign="pos", duration_s=10.0, include_zero=True, include_high_sweep=False, include_full_g6y=True)
    assert len(sc_pos) == 25 and len(sc_neg) == 25 and len(sc_both) == 42 and len(sc_pos_lo) == 23 and len(sc_pos_fg6) == 31
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    for lmode in ("fc3", "io_head", "io_delay", "io_all", "fc2_fc3", "full"):
        theta, scales, meta = esg9._pack_theta(ws, esg9._active_layer_spec(lmode))
        ws_rt = esg9._unpack_theta(ws, theta, meta)
        assert scales.shape == theta.shape and np.all(scales > 0.0)
        for (W0, b0), (W1, b1) in zip(ws, ws_rt):
            assert np.array_equal(W0, W1) and np.array_equal(b0, b1)
    print(f"[PASS] test_v32_es_gate9_contract (scens={len(sc_pos)}/{len(sc_neg)}/{len(sc_both)}/lo={len(sc_pos_lo)}, fc3/io_head/io_delay/io_all/fc2_fc3/full roundtrip exact)")


def test_v33_gate93_stratified_and_clean_anchor() -> None:
    import mujoco

    # 1) Exact 16 core + 1 bonus Gate-9.3 cells
    assert len(mrp.GATE93_STRESS_CELLS) == 17
    rng = np.random.default_rng(3301)
    plan_pos = mrp.build_gate93_stratified_plan(48, rng, focus=["low_y_pos"], low_noise_scale=0.50)
    plan_both = mrp.build_gate93_stratified_plan(48, rng, focus=["low_y_pos", "low_y_neg"], low_noise_scale=0.50)
    assert len(plan_pos) == 48 and len(plan_both) == 48
    n_zero = sum(1 for r, _, _, _, _ in plan_pos if r == "zero")
    n_y = sum(1 for r, _, _, _, _ in plan_pos if r == "low_y")
    assert n_zero == 1 and n_y == 47
    # Verify soft_mat floor_solref_only applies ONLY to floor_geom_id (bit-exact match with verify_v3_lateral_gate.py!)
    dr_soft = mrp.sample_gate93_stress_dr(4, rng, jitter=0.0)
    assert dr_soft.floor_solref_only is True and abs(dr_soft.solref_time - 0.04) < 1e-9
    model_s, _ = mrp._apply_dr_to_flat_model(mujoco, dr_soft)
    fg = int(mrp._W_STATE["floor_geom_id"])
    assert np.allclose(model_s.geom_solref[fg], [0.04, 0.85])
    for wg in mrp._W_STATE["foot_geom_ids"]:
        assert np.allclose(model_s.geom_solref[int(wg)], mrp._W_STATE["orig_geom_solref"][int(wg)])
    mrp._apply_dr_to_flat_model(mujoco, mrp.DRParams())  # clean restore

    # 2) Verify 12-tuple rollout worker + clean anchor collector on V2
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    rcfg = mrp.RewardConfig(dr_mode="gate93_stratified", lateral_v3=True, y_stress_yaw_boost=2.1)
    ep = mrp._rollout_episode_worker((
        ws, np.full(16, 0.01, np.float32), 140, 33, 1.0, rcfg, "low_y", 1.0, 0.5, 0.005, dr_soft, 0.05,
    ))
    assert not ep["fallen"] and np.all(np.isfinite(ep["rew"]))
    anc = mrp._collect_clean_anchor_worker((ws, (0.0, 0.05, 0.0), 2.0, 0.01, 101))
    assert anc["obs"].shape[1] == 57 and anc["act"].shape[1] == 16 and anc["obs"].shape[0] >= 100

    # 3) Verify V3.3 recipes parse cleanly & score_gate9_report works
    for rname, exp_sign in (("spec_low_y_pos_v33_stress.json", "pos"), ("spec_low_y_neg_v33_stress.json", "neg")):
        rp = THIS_DIR / "recipes" / rname
        assert rp.is_file(), f"Missing {rp}"
        a = mrp.parse_args(["--recipe-json", str(rp)])
        assert a.dr_mode == "gate93_stratified"
        assert a.clean_anchor_coef > 0.0 and a.gate9_sign == exp_sign

    dummy_payload = {
        "scenarios": [
            {
                "name": "clean_low_y_p005", "group": "clean", "fallen": False,
                "ss_vy": 0.050, "ss_vy_signed": 0.050, "ss_1s_vy_std": 0.005, "ss_1s_vy_min_signed": 0.042,
                "disp_x_m": 0.010, "dyaw_deg": -0.5, "roll_rms_deg": 0.9,
                "wheel_metrics": {
                    "min_wheel_swing_peak_p75_m": 0.032,
                    "min_wheel_step_freq_hz": 1.6,
                    "min_wheel_airborne_frac": 0.22,
                    "max_wheel_midstance_slip_rms_m_s": 0.012,
                    "max_wheel_contact_slip_rms_m_s": 0.045,
                    "slip_to_disp_ratio": 0.14,
                    "net_scrub_ratio": 0.08,
                },
            },
            {
                "name": "stress_mu_0.4_y_p005", "group": "stress_core", "fallen": False,
                "ss_vy": 0.048, "ss_vy_signed": 0.048, "dyaw_deg": -1.2,
            },
        ]
    }
    sc_g9, s_g9 = mrp.score_gate9_report(dummy_payload, sign="pos")
    assert sc_g9 > 3000.0 and "9.1=PASS" in s_g9 and "9.2=PASS" in s_g9 and "str=1/1" in s_g9 and "p75=3.20cm" in s_g9
    print(f"[PASS] test_v33_gate93_stratified_and_clean_anchor ({s_g9})")


def test_v34_cmd_y_col_mathematical_zero_regression() -> None:
    """Prove mathematically that perturbing W_0[:, 7] (cmd_y_col, 512 params) has 0.0000000 effect on cmd_vy==0!"""
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    spec = esuni._active_unified_layer_spec("cmd_y_col")
    theta, scales, meta = esg9._pack_theta(ws, spec)
    assert theta.size == 512, f"Expected 512 params for W_0[:, 7], got {theta.size}"
    rng = np.random.default_rng(3401)
    ws_pert = esg9._unpack_theta(ws, theta + (0.25 * scales) * rng.standard_normal(theta.size).astype(np.float32), meta)

    # 1) On ANY obs with obs[7] == 0.0 (zero, X, Yaw, ALL 8 obstacles, DJ X/Yaw!), output MUST be bit-exact 0.0 diff!
    for _ in range(32):
        obs_non_y = rng.standard_normal(57).astype(np.float32)
        obs_non_y[7] = 0.0
        a0 = mrp.mlp_forward_np(obs_non_y, ws)
        a1 = mrp.mlp_forward_np(obs_non_y, ws_pert)
        assert float(np.max(np.abs(a1 - a0))) == 0.0, "cmd_y_col violated mathematical zero-regression on obs[7]==0!"

    # 2) On obs with obs[7] != 0.0 (lateral Y!), output MUST actively steer!
    obs_y = rng.standard_normal(57).astype(np.float32)
    obs_y[7] = 0.10
    diff_y = float(np.max(np.abs(mrp.mlp_forward_np(obs_y, ws_pert) - mrp.mlp_forward_np(obs_y, ws))))
    assert diff_y > 1e-4, f"Expected active lateral steering on obs[7]=0.10, got {diff_y}"

    uni_specs = esuni.build_unified_y_scenarios(duration_s=10.0)
    assert len(uni_specs) == 57, f"Expected 57 unified Y + 14/14 exact G6-Y (1.5s/8s) + hiY scenarios, got {len(uni_specs)}"
    g6_only = [s for s in uni_specs if s.group == "g6_y"]
    assert len(g6_only) == 14 and all(abs(s.settle_s - 1.5) < 1e-6 and abs(s.duration_s - 8.0) < 1e-6 for s in g6_only)
    # 3) Verify batched pure-NumPy forward matches single-row mlp_forward_np (<1e-5) for fast V2 null-space guard!
    obs_mat = rng.standard_normal((16, 57)).astype(np.float32)
    b_out = esuni._mlp_forward_batch_np(obs_mat, ws)
    s_out = np.stack([mrp.mlp_forward_np(obs_mat[i], ws) for i in range(16)], axis=0)
    b_diff = float(np.max(np.abs(b_out - s_out)))
    assert b_diff < 1e-5, f"Batched MLP mismatch: {b_diff}"

    # 4) Dual orthogonal proof: es_refine_s10 cmd_xw_col (W_0[:, [6,8]]) MUST produce 0.0e+00 change on ALL pure-Y & zero_cmd!
    xw_cols = esref.parse_subspace_rows("cmd_xw_col")
    assert xw_cols == [6, 8] and esref.is_fc0_col_subspace("cmd_xw_col")
    ws_xw = esref._apply_delta_to_weights(ws, xw_cols, 0.15 * rng.standard_normal((2, 512)))
    for _ in range(32):
        obs_pure_y = rng.standard_normal(57).astype(np.float32)
        obs_pure_y[6] = 0.0
        obs_pure_y[8] = 0.0
        assert float(np.max(np.abs(mrp.mlp_forward_np(obs_pure_y, ws_xw) - mrp.mlp_forward_np(obs_pure_y, ws)))) == 0.0
    obs_obs = rng.standard_normal(57).astype(np.float32)
    obs_obs[6] = 3.0
    obs_obs[7] = 0.0
    obs_obs[8] = 0.0
    xw_diff = float(np.max(np.abs(mrp.mlp_forward_np(obs_obs, ws_xw) - mrp.mlp_forward_np(obs_obs, ws))))
    assert xw_diff > 1e-4

    # 5) Verify closed-form V2 manifold projection slashes large io_all V2 action drift >50x while keeping Y active!
    g_obs = rng.standard_normal((256, 57)).astype(np.float32)
    g_obs[:, 7] = 0.0
    g_act = esuni._mlp_forward_batch_np(g_obs, ws)
    g_w = np.ones((256,), dtype=np.float32)
    sp_yf = esuni._active_unified_layer_spec("cmd_y_fc3")
    th_yf, sc_yf, mt_yf = esg9._pack_theta(ws, sp_yf)
    assert th_yf.size == 512 + 2064
    ws_dirty = esg9._unpack_theta(ws, th_yf + (0.08 * sc_yf) * rng.standard_normal(th_yf.size).astype(np.float32), mt_yf)
    mse_dirty = float(np.mean((esuni._mlp_forward_batch_np(g_obs, ws_dirty) - g_act) ** 2))
    ws_proj = esuni.project_ws_onto_v2_manifold(ws_dirty, (g_obs, g_act, g_w), ridge=0.25)
    mse_proj = float(np.mean((esuni._mlp_forward_batch_np(g_obs, ws_proj) - g_act) ** 2))
    assert mse_proj < mse_dirty * 0.02, f"Expected >50x V2 drift reduction, got {mse_dirty:.2e} -> {mse_proj:.2e}"
    # Verify _repack_theta roundtrip on projected weights!
    th_re = esuni._repack_theta(ws_proj, mt_yf)
    ws_re = esg9._unpack_theta(ws, th_re, mt_yf)
    assert float(np.max(np.abs(esuni._mlp_forward_batch_np(g_obs, ws_re) - esuni._mlp_forward_batch_np(g_obs, ws_proj)))) == 0.0
    print(
        f"[PASS] test_v34_cmd_y_col_mathematical_zero_regression "
        f"(cmd_y_col non_y=0.0e+00, cmd_xw_col pure_y=0.0e+00, v2_hard_proj {mse_dirty:.2e}->{mse_proj:.2e} [{mse_dirty/max(mse_proj,1e-12):.0f}x!], scens={len(uni_specs)})"
    )


def test_v38_surgical_yband_patch_contract() -> None:
    """Verify V3.8 calibrated V2 mid-Y command lookup, episode plan, and rollout worker contract."""
    assert abs(syb.calibrated_v2_cmd_vy(0.10) - 0.090) < 1e-6
    assert abs(syb.calibrated_v2_cmd_vy(-0.15) + 0.133) < 1e-6
    assert abs(syb.calibrated_v2_cmd_vy(0.25) - 0.250) < 1e-6
    specs_full = syb.build_yband_episode_specs(fast_mode=False)
    assert len(specs_full) >= 85
    v2_p = _find_v2_onnx()
    ws = _extract_onnx_weights_pure_np(v2_p)
    sdk_dir = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk_dir)
    syb._init_yband_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]), ws, ws)
    fast_specs = syb.build_yband_episode_specs(fast_mode=True)
    tr = syb._yband_rollout_worker((fast_specs[2], ws, 1.0, 3808))
    assert tr["obs"].shape[1] == 57 and tr["act"].shape[1] == 16 and tr["obs"].shape[0] >= 120
    # Student obs[7] MUST preserve true command (+0.15), NOT the calibrated teacher query (+0.133)!
    assert abs(float(tr["obs"][-1, 7]) - 0.15) < 1e-4, f"Expected obs[7]==0.15, got {tr['obs'][-1, 7]}"
    assert int(tr["tid"][-1]) == 2
    print(f"[PASS] test_v38_surgical_yband_patch_contract (eps={len(specs_full)}, mid_obs7={tr['obs'][-1,7]:.3f}, cal015={syb.calibrated_v2_cmd_vy(0.15):.3f})")


def main() -> int:
    test_v3_real_lateral_dr_and_restore()
    test_v3_dr_sampler_and_command_linearity()
    test_v3_lateral_rollout_metrics_on_v2()
    test_graft_teacher_blend_and_plan()
    test_v3_recipes_parse()
    test_v31_preseed_and_antirelapse()
    test_v32_es_gate9_contract()
    test_v33_gate93_stratified_and_clean_anchor()
    test_v34_cmd_y_col_mathematical_zero_regression()
    test_v38_surgical_yband_patch_contract()
    print("ALL 10/10 V3.8 LATERAL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Unit tests for patches/distill_s10_specialists.py (Stage-3 multi-expert DAgger distillation).

  --mode mujoco : smooth teacher-blend math, specialist fallback, stratified plan, and real 1000 Hz
                  MuJoCo worker rollouts (flat DR, settle labels, obstacle + track) - no torch needed.
  --mode torch  : weighted-MSE DAgger training reduces loss, verified ONNX export, CLI/recipe parsing.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PATCHES_DIR = Path(__file__).resolve().parent
REPO_ROOT = PATCHES_DIR.parent
sys.path.insert(0, str(PATCHES_DIR))

import distill_s10_specialists as ds  # noqa: E402
import mujoco_replay_polish as mrp  # noqa: E402

W8A = REPO_ROOT / "infra" / "candidates" / "recipe_W8_A_champion_balanced_iter100.onnx"


def run_mujoco_tests() -> None:
    from test_stage2_mujoco import _extract_onnx_weights_pure_np

    print("=== [1/4] Teacher blend weights: partition of unity, regime purity, smooth boundaries ===", flush=True)
    bc = ds.BlendConfig()
    w = ds.teacher_blend_weights([0.0, 0.0, 0.0], False, bc)
    assert w == {"zero": 1.0}, w
    for cmd, key in (([0.05, 0, 0], "low_x_pos"), ([0, -0.05, 0], "low_y_neg"), ([0, 0, 0.05], "low_yaw_pos"),
                     ([0.5, 0, 0], "nom_x_pos"), ([0, 0.4, 0], "nom_y_pos"), ([0, 0, -0.6], "nom_yaw_neg")):
        w = ds.teacher_blend_weights(cmd, False, bc)
        assert abs(w.get(key, 0.0) - 1.0) < 1e-9, (cmd, w)
    assert ds.teacher_blend_weights([1.0, 0, 0], True, bc) == {"obstacle": 1.0}
    assert ds.teacher_blend_weights([1.5, 0, 0], True, bc) == {"obstacle_fast": 1.0}
    assert ds.teacher_blend_weights([1.8, 0, 0], True, bc) == {"obstacle_fast": 1.0}
    rng = np.random.default_rng(0)
    for _ in range(2000):
        c = rng.uniform(-0.8, 0.8, 3) * (rng.random(3) < 0.6)
        ww = ds.teacher_blend_weights(c, False, bc)
        assert abs(sum(ww.values()) - 1.0) < 1e-9 and min(ww.values()) >= 0.0
    # Continuity: zero -> low -> nom along +Y; smoothstep max slope is 1.5/band, so <= 0.09 per 0.001 m/s here
    prev = None
    for v in np.arange(0.0, 0.40, 0.001):
        ww = ds.teacher_blend_weights([0, v, 0], False, bc)
        vec = np.array([ww.get(k, 0.0) for k in ds.ALL_KEYS])
        if prev is not None:
            assert np.max(np.abs(vec - prev)) < 0.10, (v, vec, prev)
        prev = vec
    wd = ds.teacher_blend_weights([0.10, 0.10, 0.0], False, bc)
    assert abs(wd["low_x_pos"] - wd["low_y_pos"]) < 1e-9 and wd["low_x_pos"] > wd.get("nom_x_pos", 0.0)
    # Sign crossing through zero is continuous (zero specialist owns |c| < zero_lo)
    wn, wp = ds.teacher_blend_weights([0, -0.004, 0], False, bc), ds.teacher_blend_weights([0, 0.004, 0], False, bc)
    assert wn == {"zero": 1.0} and wp == {"zero": 1.0}, (wn, wp)
    print("  PASS: blend weights sum to 1, pure regimes are 1-hot, obstacle flag routes, transitions smooth.", flush=True)

    print("=== [2/4] Specialist fallback chain + 96-slot stratified plan ===", flush=True)
    r = ds.resolve_specialists({"default": "D", "nom_x": "NX", "low_y": "LY", "low_y_neg": [[0.65, "A"], [0.35, "B"]]})
    assert r["obstacle"] == [(1.0, "NX")] and r["obstacle_fast"] == [(1.0, "NX")] and r["low_y"] == [(1.0, "LY")] and r["zero"] == [(1.0, "D")] and set(r) == set(ds.ALL_KEYS)
    r_fast = ds.resolve_specialists({"default": "D", "nom_x": "NX", "obstacle_fast": "FAC"})
    assert r_fast["obstacle"] == [(1.0, "NX")] and r_fast["obstacle_fast"] == [(1.0, "FAC")]
    assert len(r["low_y_neg"]) == 2 and abs(r["low_y_neg"][0][0] - 0.65) < 1e-9 and r["low_y_neg"][1] == (0.35, "B")
    assert r["low_y_pos"] == [(1.0, "LY")] and r["nom_x_pos"] == [(1.0, "NX")] and r["low_yaw_neg"] == [(1.0, "D")]
    try:
        ds.resolve_specialists({"default": "D", "lowy": "typo"})
        raise AssertionError("unknown key must raise")
    except ValueError:
        pass
    try:
        ds.resolve_specialists({"zero": "Z"})
        raise AssertionError("missing default must raise")
    except ValueError:
        pass
    plan = ds.build_distill_plan(112, np.random.default_rng(1))
    regs = [p[0] for p in plan]
    assert regs.count("dyn_trans") == 8, f"Expected 8 dyn_trans slots, got {regs.count('dyn_trans')}"
    plan_ex = ds.build_distill_plan(118, np.random.default_rng(2), extra_boxes18=6)
    assert len(plan_ex) == 118 and [p[0] for p in plan_ex].count("obs_boxes18") == 9
    for reg in ("low_x", "low_y", "low_yaw", "nom_x", "nom_y", "nom_yaw", "sweep"):
        sg = [p[1] for p in plan if p[0] == reg]
        assert sg.count(1.0) == sg.count(-1.0) > 0, (reg, sg)
    for obs_reg in mrp.OBS_REGIME_SPECS:
        min_c = 3 if obs_reg in ds._HARD_OBS_REGIMES else 2
        assert regs.count(obs_reg) >= min_c, (obs_reg, regs.count(obs_reg))
    sw = [abs(float(ds.sample_distill_command(rng, "sweep", 1.0).max())) for _ in range(300)]
    assert min(sw) < 0.035 and max(sw) > 0.9
    print("  PASS: fallback (obstacle->nom_x->default), exact +/- balance, all 8 obstacle specs x2, off-grid sweep range.", flush=True)

    print("=== [3/4] 1000 Hz MuJoCo worker rollouts: labels == blended teacher on visited states ===", flush=True)
    sdk = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk)
    fac = _extract_onnx_weights_pure_np(assets["factory_onnx"])
    w8a = _extract_onnx_weights_pure_np(W8A)
    # Distinct teachers so labels prove routing + weighted ensemble (#339): zero=Factory, low_y_neg=0.65*W8A+0.35*Factory, rest=W8A
    teachers = {k: ([(1.0, fac)] if k == "zero" else ([(0.65, w8a), (0.35, fac)] if k == "low_y_neg" else [(1.0, w8a)])) for k in ds.ALL_KEYS}
    ds._init_distill_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]),
                            teachers, bc, ds.DEFAULT_REGIME_WEIGHTS)
    for reg, sgn, beta in (("low_y", -1.0, 1.0), ("zero", None, 0.0), ("dyn_trans", None, 0.5), ("obs_step12", None, 0.5), ("obs_track", None, 1.0), ("diag_low", None, 0.0)):
        tr = ds._distill_rollout_worker((w8a, beta, 11, 40, reg, sgn, 0.0, 0.6, 0.25, 0.04))
        o, a = tr["obs"], tr["act"]
        assert o.shape[1] == 57 and a.shape == (o.shape[0], 16) and o.shape[0] >= 40, (reg, o.shape)
        assert np.all(np.isfinite(o)) and np.all(np.isfinite(a)) and not tr["fallen"], reg
        settle = np.all(np.abs(o[:, 6:9]) < 1e-9, axis=1)
        assert settle.any(), f"{reg}: no settle states recorded"
        exp_settle = np.stack([ds.blend_teacher_action_np(x, False, teachers, bc) for x in o[settle][:5]])
        assert np.allclose(a[settle][:5], exp_settle, atol=1e-6), f"{reg}: settle labels must be the zero specialist"
        assert np.allclose(exp_settle, np.stack([mrp.mlp_forward_np(x, fac) for x in o[settle][:5]]), atol=1e-6)
        act_mask = ~settle
        if act_mask.any():
            is_obs = reg.startswith("obs_")
            exp_act = np.stack([ds.blend_teacher_action_np(x, is_obs, teachers, bc) for x in o[act_mask][:5]])
            assert np.allclose(a[act_mask][:5], exp_act, atol=1e-6), f"{reg}: active labels mismatch"
        if reg == "obs_track":
            assert int(act_mask.sum()) == 6 * 40, f"obs_track must run 6*horizon active steps (43.2s at h=360), got {int(act_mask.sum())}"
        if beta == 1.0:
            assert tr["teacher_frac"] == 1.0
        if beta == 0.0:
            assert tr["teacher_frac"] == 0.0
        print(f"    {reg:11s} beta={beta:.1f}: rows={o.shape[0]} settle={int(settle.sum())} teacher_frac={tr['teacher_frac']:.2f} max_x={tr['max_x']:.2f}", flush=True)
    print("  PASS: settle -> zero specialist, active -> blended/obstacle specialist, beta mixture exact.", flush=True)
    # #396/#403 Markovian low-yaw startup jump-damper + 6x startup-ramp sample weight check
    bc_d = ds.BlendConfig(yaw_jump_damp_d0=0.20, yaw_jump_damp_lam=0.04)
    c_act = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
    c_w = [(np.zeros((16, 57), dtype=np.float32), c_act)]
    t_const = {k: [(1.0, c_w)] for k in ds.ALL_KEYS}
    o_big = np.zeros(57, dtype=np.float32); o_big[8] = 0.05; o_big[41:57] = 0.0
    a_dmp, dn_big = ds.blend_teacher_action_np(o_big, False, t_const, bc_d, return_damp_dn=True)
    assert np.allclose(a_dmp, 0.04 * c_act, atol=1e-6) and dn_big > 0.20, ("Jump-damper did not damp big t=0 leg snap!", dn_big)
    o_ss = o_big.copy(); o_ss[41:57] = c_act
    a_ss, dn_ss = ds.blend_teacher_action_np(o_ss, False, t_const, bc_d, return_damp_dn=True)
    assert np.allclose(a_ss, c_act, atol=1e-6) and dn_ss < 1e-6, ("Jump-damper must pass steady-state 100%!", dn_ss)
    # Verify worker assigns signed startup-ramp weights: +Yaw 24x/9.5x/1x (<25/<65/>=65), -Yaw 3.5x/1.8x/1x (<20/<40/>=40)
    ds._init_distill_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]),
                            teachers, bc_d, ds.DEFAULT_REGIME_WEIGHTS)
    w_act = ds.DEFAULT_REGIME_WEIGHTS["low_yaw"]
    tr_yp = ds._distill_rollout_worker((w8a, 1.0, 17, 90, "low_yaw", 1.0, 0.0, 0.0, 0.25, 0.04))
    settle_yp = np.all(np.abs(tr_yp["obs"][:, 6:9]) < 1e-9, axis=1)
    assert np.allclose(tr_yp["w"][settle_yp], ds.DEFAULT_REGIME_WEIGHTS["settle"], atol=1e-5)
    aw_p = tr_yp["w"][~settle_yp]
    assert np.allclose(aw_p[:25], 24.0 * w_act, atol=1e-5), aw_p[:25]
    assert np.any(np.isclose(aw_p[25:65], 10.0 * w_act, atol=1e-5)), np.unique(aw_p[25:65])
    assert np.allclose(aw_p[65:], w_act, atol=1e-5), np.unique(aw_p[65:])
    tr_ym = ds._distill_rollout_worker((w8a, 1.0, 19, 60, "low_yaw", -1.0, 0.0, 0.0, 0.25, 0.04))
    settle_ym = np.all(np.abs(tr_ym["obs"][:, 6:9]) < 1e-9, axis=1)
    aw_m = tr_ym["w"][~settle_ym]
    assert np.allclose(aw_m[:20], 3.5 * w_act, atol=1e-5), aw_m[:20]
    assert np.any(np.isclose(aw_m[20:40], 1.8 * w_act, atol=1e-5)), np.unique(aw_m[20:40])
    assert np.allclose(aw_m[40:], w_act, atol=1e-5), np.unique(aw_m[40:])
    # Verify --obs-fast-weight multiplies ONLY active fast obstacles (vx>=1.35: step12/16, boxes15/18), leaving settle & obs_track untouched (#534)
    tr_s12_1 = ds._distill_rollout_worker((w8a, 1.0, 11, 40, "obs_step12", None, 0.0, 0.0, 1.0, 0.0, 1.0))
    tr_s12_3 = ds._distill_rollout_worker((w8a, 1.0, 11, 40, "obs_step12", None, 0.0, 0.0, 1.0, 0.0, 3.5))
    settle_s12 = np.all(np.abs(tr_s12_1["obs"][:, 6:9]) < 1e-9, axis=1)
    assert np.allclose(tr_s12_3["w"][settle_s12], tr_s12_1["w"][settle_s12], atol=1e-5)
    assert np.allclose(tr_s12_3["w"][~settle_s12], 3.5 * tr_s12_1["w"][~settle_s12], atol=1e-4)
    tr_trk_1 = ds._distill_rollout_worker((w8a, 1.0, 11, 15, "obs_track", None, 0.0, 0.0, 1.0, 0.0, 1.0))
    tr_trk_3 = ds._distill_rollout_worker((w8a, 1.0, 11, 15, "obs_track", None, 0.0, 0.0, 1.0, 0.0, 3.5))
    assert np.allclose(tr_trk_3["w"], tr_trk_1["w"], atol=1e-5), "obs_fast_weight must NOT alter obs_track (vx=0.80)!"
    print(f"  PASS: jump-damper dn={dn_big:.2f}->0.00 + signed startup-ramp (+Yaw 24x/10x/1x, -Yaw 3.5x/1.8x/1x) + obs_fast_weight 3.5x exact.", flush=True)

    print("=== [4/4] Regime weights present for every planned regime ===", flush=True)
    for reg in set(regs):
        key = "obstacle" if reg.startswith("obs_") else reg
        assert key in ds.DEFAULT_REGIME_WEIGHTS, key
    print("  PASS", flush=True)
    print("ALL DISTILL MUJOCO TESTS PASSED!", flush=True)


def run_torch_tests() -> None:
    import torch
    from warmstart_utils import build_elu_mlp_from_weights, extract_mlp_weights_from_onnx

    print("=== [1/4] Weighted-MSE DAgger training reduces loss toward teacher labels ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sdk = mrp.resolve_sdk_deploy_dir(None)
    fac_w = extract_mlp_weights_from_onnx(str(mrp.get_s10_asset_paths(sdk)["factory_onnx"]))
    actor = build_elu_mlp_from_weights(extract_mlp_weights_from_onnx(str(W8A))).to(dev)
    rng = np.random.default_rng(3)
    obs = rng.normal(0, 0.3, (8192, 57)).astype(np.float32)
    obs[:, 5] = -1.0
    lbl = np.stack([mrp.mlp_forward_np(x, fac_w) for x in obs]).astype(np.float32)
    w = rng.uniform(0.5, 2.0, 8192).astype(np.float32)
    opt = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-6)
    l0, l1 = ds.train_on_dataset(actor, opt, torch.from_numpy(obs).to(dev), torch.from_numpy(lbl).to(dev),
                                 torch.from_numpy(w).to(dev), epochs=6, batch_size=1024, wheel_smooth_reg=0.004)
    assert l1 < 0.5 * l0, (l0, l1)
    print(f"  PASS: loss {l0:.5f} -> {l1:.5f} on {dev}", flush=True)

    print("=== [2/4] Verified single-file opset-17 ONNX export of the distilled student ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        ls = torch.nn.Parameter(torch.full((16,), -3.0, device=dev))
        info = mrp._export_and_verify(actor, ls, Path(td) / "s.pt", Path(td) / "s.onnx", 1, {"t": 1})
        assert info["max_abs_diff"] < 1e-5, info
        print(f"  PASS: max_abs_diff={info['max_abs_diff']:.2e}", flush=True)

    print("=== [3/4] CLI + recipe parsing, beta schedule ===", flush=True)
    assert ds.parse_beta_schedule("1.0,0.5,0", 5) == [1.0, 0.5, 0.0, 0.0, 0.0]
    assert abs(ds.compute_obs_beta_for_round(0, 24, 0.65, 0.20) - 0.65) < 1e-6
    assert abs(ds.compute_obs_beta_for_round(12, 24, 0.65, 0.20) - 0.65) < 1e-6
    assert abs(ds.compute_obs_beta_for_round(23, 24, 0.65, 0.20) - 0.20) < 1e-6
    assert abs(ds.compute_obs_beta_for_round(23, 24, 0.65, -1.0) - 0.65) < 1e-6
    rp = PATCHES_DIR / "recipes" / "stage3_distill_G4.json"
    assert rp.is_file(), rp
    args = ds.parse_args(["--recipe-json", str(rp)])
    assert args.workers == 40 and args.rounds == 24 and args.episodes_per_round == 112 and abs(args.obs_beta_floor - 0.25) < 1e-6 and abs(args.obs_x0_range - 0.04) < 1e-6 and abs(args.wheel_smooth_reg - 0.004) < 1e-6 and args.specialists_json
    assert abs(args.pd_torque_shave_coef) < 1e-9 and abs(args.pd_torque_shave_frac - 0.88) < 1e-6 and abs(args.pd_torque_shave_min_vx - 1.20) < 1e-6 and args.extra_boxes18 == 0 and args.obs_beta_final < 0.0 and abs(args.obs_fast_weight - 1.0) < 1e-6
    assert abs(args.pd_torque_shave_mid_vx - 0.70) < 1e-6 and abs(args.pd_torque_shave_mid_max_vx - 0.90) < 1e-6 and abs(args.pd_torque_shave_max_pitch_gx - 0.22) < 1e-6 and abs(args.pd_torque_shave_wheel_coef) < 1e-9 and abs(args.pd_torque_shave_fr_boost - 1.0) < 1e-6 and abs(args.pd_torque_shave_fr_frac - 0.78) < 1e-6 and not args.pd_torque_shave_track_turns and abs(args.pd_torque_mid_direct_coef) < 1e-9
    sp = PATCHES_DIR / "recipes" / "stage3_specialists_G4.json"
    spec = json.loads(sp.read_text(encoding="utf-8"))
    res = ds.resolve_specialists({k: v for k, v in spec.items() if not k.startswith("_")})
    assert set(res) == set(ds.ALL_KEYS)
    print(f"  PASS: {rp.name} (rounds={args.rounds}, eps={args.episodes_per_round}, beta={args.beta_schedule})", flush=True)

    print("=== [4/4] Exact PD torque formula + zero-touch below |cmd_vx|<0.40 + high-speed spike shaver (#403) ===", flush=True)
    import copy
    # (a) Bit-exact match against MuJoCo robot-order PD torque (explicitly verifying hipx=0.125, hipy/knee=0.25, wheel=5.0)
    assert np.allclose(ds.ACTION_SCALE_POLICY[[0, 3, 6, 9]], 0.125, atol=1e-7), ds.ACTION_SCALE_POLICY
    assert np.allclose(ds.ACTION_SCALE_POLICY[[1, 2, 4, 5, 7, 8, 10, 11]], 0.25, atol=1e-7), ds.ACTION_SCALE_POLICY
    assert np.allclose(ds.ACTION_SCALE_POLICY[12:16], 5.0, atol=1e-7), ds.ACTION_SCALE_POLICY
    rng2 = np.random.default_rng(42)
    B = 64
    q_r = rng2.uniform(-0.8, 0.8, (B, 16))
    dq_r = rng2.uniform(-8.0, 8.0, (B, 16))
    act_p = rng2.uniform(-1.5, 1.5, (B, 16)).astype(np.float32)
    obs_p = np.zeros((B, 57), dtype=np.float32)
    jpos_rl = q_r[:, mrp.ROBOT2POLICY_IDX].astype(np.float32)
    jpos_rl[:, 12:16] = 0.0
    jpos_rl -= mrp.DOF_DEFAULT_POLICY
    obs_p[:, 9:25] = jpos_rl
    obs_p[:, 25:41] = (dq_r[:, mrp.ROBOT2POLICY_IDX] * mrp.DOF_VEL_SCALE).astype(np.float32)
    tmp_r = act_p[:, mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
    goal_pos_r = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tmp_r)
    goal_vel_r = np.where(mrp.IS_WHEEL_ROBOT, tmp_r, 0.0)
    tau_ref_p = (mrp.KP_ROBOT * (goal_pos_r - q_r) + mrp.KD_ROBOT * (goal_vel_r - dq_r))[:, mrp.ROBOT2POLICY_IDX]
    tau_got_p = ds.compute_pd_torque_policy_torch(torch.from_numpy(obs_p).to(dev), torch.from_numpy(act_p).to(dev)).cpu().numpy()
    max_tau_err = float(np.max(np.abs(tau_got_p - tau_ref_p)))
    assert max_tau_err < 1e-4, f"PD torque mismatch: max_err={max_tau_err}"

    # (b) Bit-exact ZERO effect on: (1) |cmd_vx| < 0.70, (2) vx=1.0 even on flat approach gx=0.0 (spares slope_15/25deg!), (3) steep pitch at vx=0.80
    obs_safe = obs_p.copy()
    obs_safe[:, 3] = 0.0
    obs_safe[:, 6] = rng2.uniform(-0.69, 0.69, B).astype(np.float32)
    obs_safe[0:10, 6] = 1.00; obs_safe[0:10, 3] = 0.0000  # slope_25deg flat approach (vx=1.0 > mid_max_vx=0.90!)
    obs_safe[10:20, 6] = 1.00; obs_safe[10:20, 3] = 0.4226  # slope_25deg ramp
    obs_safe[20:30, 6] = 0.80; obs_safe[20:30, 3] = 0.2588  # pitched curb >= 0.22
    obs_safe[:, 7] = rng2.uniform(-0.40, 0.40, B).astype(np.float32)
    obs_safe[:, 8] = rng2.uniform(-0.60, 0.60, B).astype(np.float32)
    w_one = torch.ones(B, dtype=torch.float32, device=dev)
    a0 = copy.deepcopy(actor)
    a1 = copy.deepcopy(actor)
    torch.manual_seed(123)
    ds.train_on_dataset(a0, torch.optim.AdamW(a0.parameters(), lr=1e-3), torch.from_numpy(obs_safe).to(dev),
                        torch.from_numpy(act_p).to(dev), w_one, epochs=2, batch_size=32, pd_torque_shave_coef=0.0, pd_torque_shave_wheel_coef=0.0)
    torch.manual_seed(123)
    ds.train_on_dataset(a1, torch.optim.AdamW(a1.parameters(), lr=1e-3), torch.from_numpy(obs_safe).to(dev),
                        torch.from_numpy(act_p).to(dev), w_one, epochs=2, batch_size=32,
                        pd_torque_shave_coef=0.5, pd_torque_shave_frac=0.80, pd_torque_shave_min_vx=1.20,
                        pd_torque_shave_mid_vx=0.70, pd_torque_shave_mid_max_vx=0.90, pd_torque_shave_mid_weight=0.45,
                        pd_torque_shave_max_pitch_gx=0.22, pd_torque_shave_wheel_coef=0.2, pd_torque_shave_fr_boost=1.75)
    max_pdiff = max(float((p0 - p1).abs().max().item()) for p0, p1 in zip(a0.parameters(), a1.parameters()))
    assert max_pdiff == 0.0, f"Shaver leaked into low_vx or slope_15/25deg flat approach! max_pdiff={max_pdiff}"

    # (c) Flat mid-speed obs_track (vx=0.80, |proj_g_x|=0.02) shaves FR legs while keeping wheels 0.0; high-speed (vx=1.50) shaves FR leg + FR wheel
    obs_trk = np.zeros((B, 57), dtype=np.float32)
    obs_trk[:, 3] = 0.02; obs_trk[:, 5] = -1.0; obs_trk[:, 6] = 0.80
    obs_trk[:, 9:21] = rng2.uniform(-0.15, 0.15, (B, 12)).astype(np.float32)
    obs_trk[:, 25:41] = (rng2.uniform(-2.0, 2.0, (B, 16)) * mrp.DOF_VEL_SCALE).astype(np.float32)
    obs_trk_t = torch.from_numpy(obs_trk).to(dev)
    a_t0, a_t1 = copy.deepcopy(actor), copy.deepcopy(actor)
    with torch.no_grad():
        lbl_trk_t = a_t0(obs_trk_t).clone()
        fr_leg_t2_0 = float((ds.compute_pd_torque_policy_torch(obs_trk_t, lbl_trk_t)[:, [4, 5]] ** 2).mean().item())
    # Verify wheel shaver has ZERO effect at vx=0.80 (only active at >=1.20)
    torch.manual_seed(7)
    ds.train_on_dataset(a_t0, torch.optim.AdamW(a_t0.parameters(), lr=3e-4), obs_trk_t, lbl_trk_t, w_one, epochs=4, batch_size=32,
                        pd_torque_shave_coef=0.085, pd_torque_shave_frac=0.85, pd_torque_shave_wheel_coef=0.0, pd_torque_shave_fr_boost=2.8)
    torch.manual_seed(7)
    ds.train_on_dataset(a_t1, torch.optim.AdamW(a_t1.parameters(), lr=3e-4), obs_trk_t, lbl_trk_t, w_one, epochs=4, batch_size=32,
                        pd_torque_shave_coef=0.085, pd_torque_shave_frac=0.85, pd_torque_shave_wheel_coef=0.5, pd_torque_shave_fr_boost=2.8)
    assert max(float((p0 - p1).abs().max().item()) for p0, p1 in zip(a_t0.parameters(), a_t1.parameters())) == 0.0, "Wheel shaver leaked into vx=0.80!"
    with torch.no_grad():
        fr_leg_t2_1 = float((ds.compute_pd_torque_policy_torch(obs_trk_t, a_t0(obs_trk_t))[:, [4, 5]] ** 2).mean().item())
    trk_fr_drop = 100.0 * (fr_leg_t2_1 - fr_leg_t2_0) / max(fr_leg_t2_0, 1e-8)
    assert trk_fr_drop < -1.0, f"obs_track FR leg shaver did not cool fr_hipy/fr_knee: {trk_fr_drop:+.2f}%"

    obs_hi = obs_trk.copy(); obs_hi[:, 6] = 1.50
    obs_hi_t = torch.from_numpy(obs_hi).to(dev)
    a_sh = copy.deepcopy(actor)
    with torch.no_grad():
        lbl_hi_t = a_sh(obs_hi_t).clone()
        tau_hi_0 = ds.compute_pd_torque_policy_torch(obs_hi_t, lbl_hi_t)
        leg_t2_0 = float((tau_hi_0[:, :12] ** 2).mean().item())
        frw_t2_0 = float((tau_hi_0[:, 13] ** 2).mean().item())
    ds.train_on_dataset(a_sh, torch.optim.AdamW(a_sh.parameters(), lr=3e-4), obs_hi_t, lbl_hi_t, w_one,
                        epochs=8, batch_size=32, pd_torque_shave_coef=0.085, pd_torque_shave_frac=0.85,
                        pd_torque_shave_min_vx=1.20, pd_torque_shave_wheel_coef=0.05, pd_torque_shave_fr_boost=2.8)
    with torch.no_grad():
        pred_hi_t = a_sh(obs_hi_t)
        tau_hi_1 = ds.compute_pd_torque_policy_torch(obs_hi_t, pred_hi_t)
        leg_t2_1 = float((tau_hi_1[:, :12] ** 2).mean().item())
        frw_t2_1 = float((tau_hi_1[:, 13] ** 2).mean().item())
        leg_shift = float((pred_hi_t[:, :12] - lbl_hi_t[:, :12]).abs().mean().item())
    drop_pct = 100.0 * (leg_t2_1 - leg_t2_0) / max(leg_t2_0, 1e-8)
    frw_drop = 100.0 * (frw_t2_1 - frw_t2_0) / max(frw_t2_0, 1e-8)
    assert -15.0 < drop_pct < -1.0 and frw_drop < -1.0 and leg_shift < 0.06, (drop_pct, frw_drop, leg_shift)
    # Verify track_turns gate: bit-exact 0.0 on single-axis nom_yaw/low6/slope25/boxes15, active on [0.25, 0, 0.75] (#517)
    obs_sa = obs_trk.copy(); obs_sa[:, 6] = 0.0; obs_sa[:, 8] = 0.60  # pure nom_yaw
    obs_sa[:16, 6] = 1.50; obs_sa[:16, 8] = 0.0  # boxes15/step16 with min_vx=9.9
    obs_sa[16:32, 6] = 0.05; obs_sa[16:32, 8] = 0.05  # low diagonal < 0.10
    obs_sa_t = torch.from_numpy(obs_sa).to(dev)
    b0, b1 = copy.deepcopy(actor), copy.deepcopy(actor)
    torch.manual_seed(99)
    ds.train_on_dataset(b0, torch.optim.AdamW(b0.parameters(), lr=1e-3), obs_sa_t, torch.from_numpy(act_p).to(dev), w_one, epochs=2, batch_size=32, pd_torque_shave_coef=0.0)
    torch.manual_seed(99)
    ds.train_on_dataset(b1, torch.optim.AdamW(b1.parameters(), lr=1e-3), obs_sa_t, torch.from_numpy(act_p).to(dev), w_one, epochs=2, batch_size=32,
                        pd_torque_shave_coef=0.5, pd_torque_shave_min_vx=9.9, pd_torque_shave_fr_boost=2.5, pd_torque_shave_fr_frac=0.55, pd_torque_shave_track_turns=True)
    assert max(float((p0 - p1).abs().max().item()) for p0, p1 in zip(b0.parameters(), b1.parameters())) == 0.0, "track_turns leaked into non-track cmds!"
    obs_tt = obs_trk.copy(); obs_tt[:, 6] = 0.25; obs_tt[:, 8] = 0.75; obs_tt[:, 3] = 0.30
    obs_tt_t = torch.from_numpy(obs_tt).to(dev)
    a_tt = copy.deepcopy(actor)
    with torch.no_grad():
        lbl_tt_t = a_tt(obs_tt_t).clone()
        tt_t2_0 = float((ds.compute_pd_torque_policy_torch(obs_tt_t, lbl_tt_t)[:, [4, 5]] ** 2).mean().item())
    ds.train_on_dataset(a_tt, torch.optim.AdamW(a_tt.parameters(), lr=3e-4), obs_tt_t, lbl_tt_t, w_one, epochs=6, batch_size=32,
                        pd_torque_shave_coef=0.09, pd_torque_shave_frac=0.85, pd_torque_shave_min_vx=9.9,
                        pd_torque_shave_mid_weight=1.0, pd_torque_shave_fr_boost=2.6, pd_torque_shave_fr_frac=0.55, pd_torque_shave_track_turns=True)
    with torch.no_grad():
        tt_t2_1 = float((ds.compute_pd_torque_policy_torch(obs_tt_t, a_tt(obs_tt_t))[:, [4, 5]] ** 2).mean().item())
    tt_drop = 100.0 * (tt_t2_1 - tt_t2_0) / max(tt_t2_0, 1e-8)
    assert tt_drop < -3.0, f"track_turns + fr_frac=0.55 did not cool FR legs: {tt_drop:+.2f}%"
    # Verify #519 direct mid-band sink: bit-exact 0.0 on vx=1.50/1.80/1.00/0.05, cleanly cools fr_hipy/fr_knee on vx=0.80
    obs_nodir = obs_trk.copy()
    obs_nodir[0:16, 6] = 1.50; obs_nodir[16:32, 6] = 1.80; obs_nodir[32:48, 6] = 1.00; obs_nodir[48:64, 6] = 0.05
    obs_nodir_t = torch.from_numpy(obs_nodir).to(dev)
    d0, d1 = copy.deepcopy(actor), copy.deepcopy(actor)
    torch.manual_seed(55)
    ds.train_on_dataset(d0, torch.optim.AdamW(d0.parameters(), lr=1e-3), obs_nodir_t, torch.from_numpy(act_p).to(dev), w_one, epochs=2, batch_size=32, pd_torque_mid_direct_coef=0.0)
    torch.manual_seed(55)
    ds.train_on_dataset(d1, torch.optim.AdamW(d1.parameters(), lr=1e-3), obs_nodir_t, torch.from_numpy(act_p).to(dev), w_one, epochs=2, batch_size=32,
                        pd_torque_shave_coef=0.0, pd_torque_shave_mid_vx=0.65, pd_torque_shave_mid_max_vx=0.90, pd_torque_shave_fr_boost=2.5, pd_torque_mid_direct_coef=0.05)
    assert max(float((p0 - p1).abs().max().item()) for p0, p1 in zip(d0.parameters(), d1.parameters())) == 0.0, "mid_direct_coef leaked into vx!=0.65..0.90!"
    a_md = copy.deepcopy(actor)
    ds.train_on_dataset(a_md, torch.optim.AdamW(a_md.parameters(), lr=3e-4), obs_trk_t, lbl_trk_t, w_one, epochs=6, batch_size=32,
                        pd_torque_shave_coef=0.0, pd_torque_shave_mid_vx=0.65, pd_torque_shave_mid_max_vx=0.90, pd_torque_shave_fr_boost=2.5, pd_torque_mid_direct_coef=0.015)
    with torch.no_grad():
        md_t2_1 = float((ds.compute_pd_torque_policy_torch(obs_trk_t, a_md(obs_trk_t))[:, [4, 5]] ** 2).mean().item())
    md_drop = 100.0 * (md_t2_1 - fr_leg_t2_0) / max(fr_leg_t2_0, 1e-8)
    assert md_drop < -5.0, f"mid_direct_coef=0.015 did not cool obs_track FR legs: {md_drop:+.2f}%"
    print(f"  PASS: max_tau_err={max_tau_err:.2e}, safe_pdiff=0.0, trk_fr_leg={trk_fr_drop:+.2f}%, mid_dir_fr={md_drop:+.2f}%, tt_fr_leg={tt_drop:+.2f}%, hi_leg={drop_pct:+.2f}%, hi_fr_whl={frw_drop:+.2f}%.", flush=True)
    print("ALL DISTILL TORCH TESTS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("mujoco", "torch"), required=True)
    m = ap.parse_args().mode
    run_mujoco_tests() if m == "mujoco" else run_torch_tests()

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
    assert ds.teacher_blend_weights([1.5, 0, 0], True, bc) == {"obstacle": 1.0}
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
    assert r["obstacle"] == [(1.0, "NX")] and r["low_y"] == [(1.0, "LY")] and r["zero"] == [(1.0, "D")] and set(r) == set(ds.ALL_KEYS)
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
    plan = ds.build_distill_plan(104, np.random.default_rng(1))
    regs = [p[0] for p in plan]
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
    for reg, sgn, beta in (("low_y", -1.0, 1.0), ("zero", None, 0.0), ("obs_step12", None, 0.5), ("obs_track", None, 1.0), ("diag_low", None, 0.0)):
        tr = ds._distill_rollout_worker((w8a, beta, 11, 40, reg, sgn, 0.0, 0.6, 0.25))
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
        if beta == 1.0:
            assert tr["teacher_frac"] == 1.0
        if beta == 0.0:
            assert tr["teacher_frac"] == 0.0
        print(f"    {reg:11s} beta={beta:.1f}: rows={o.shape[0]} settle={int(settle.sum())} teacher_frac={tr['teacher_frac']:.2f} max_x={tr['max_x']:.2f}", flush=True)
    print("  PASS: settle -> zero specialist, active -> blended/obstacle specialist, beta mixture exact.", flush=True)

    print("=== [4/4] Regime weights present for every planned regime ===", flush=True)
    for reg in set(regs):
        key = "obstacle" if reg.startswith("obs_") else reg
        assert key in ds.DEFAULT_REGIME_WEIGHTS, key
    print("  PASS", flush=True)
    print("ALL DISTILL MUJOCO TESTS PASSED!", flush=True)


def run_torch_tests() -> None:
    import torch
    from warmstart_utils import build_elu_mlp_from_weights, extract_mlp_weights_from_onnx

    print("=== [1/3] Weighted-MSE DAgger training reduces loss toward teacher labels ===", flush=True)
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
                                 torch.from_numpy(w).to(dev), epochs=6, batch_size=1024)
    assert l1 < 0.5 * l0, (l0, l1)
    print(f"  PASS: loss {l0:.5f} -> {l1:.5f} on {dev}", flush=True)

    print("=== [2/3] Verified single-file opset-17 ONNX export of the distilled student ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        ls = torch.nn.Parameter(torch.full((16,), -3.0, device=dev))
        info = mrp._export_and_verify(actor, ls, Path(td) / "s.pt", Path(td) / "s.onnx", 1, {"t": 1})
        assert info["max_abs_diff"] < 1e-5, info
        print(f"  PASS: max_abs_diff={info['max_abs_diff']:.2e}", flush=True)

    print("=== [3/3] CLI + recipe parsing, beta schedule ===", flush=True)
    assert ds.parse_beta_schedule("1.0,0.5,0", 5) == [1.0, 0.5, 0.0, 0.0, 0.0]
    rp = PATCHES_DIR / "recipes" / "stage3_distill_G4.json"
    assert rp.is_file(), rp
    args = ds.parse_args(["--recipe-json", str(rp)])
    assert args.workers == 40 and args.rounds == 24 and args.episodes_per_round == 104 and abs(args.obs_beta_floor - 0.25) < 1e-6 and args.specialists_json
    sp = PATCHES_DIR / "recipes" / "stage3_specialists_G4.json"
    spec = json.loads(sp.read_text(encoding="utf-8"))
    res = ds.resolve_specialists({k: v for k, v in spec.items() if not k.startswith("_")})
    assert set(res) == set(ds.ALL_KEYS)
    print(f"  PASS: {rp.name} (rounds={args.rounds}, eps={args.episodes_per_round}, beta={args.beta_schedule})", flush=True)
    print("ALL DISTILL TORCH TESTS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("mujoco", "torch"), required=True)
    m = ap.parse_args().mode
    run_mujoco_tests() if m == "mujoco" else run_torch_tests()

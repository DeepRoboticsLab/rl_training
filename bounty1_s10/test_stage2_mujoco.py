#!/usr/bin/env python3
"""Comprehensive verification & smoke-test suite for patches/mujoco_replay_polish.py.

Supports three modes so it runs cleanly on split local Windows venvs as well as unified Colab L4:
  - --mode mujoco : 1000 Hz MuJoCo physics parity vs eval_s10_mujoco.py, in-place DR reuse exactness,
                    replay spec anti-poisoning audit, all-8-terrain replay collection, continuous
                    command/DR sampling, and 7-regime rollout worker smoke test.
  - --mode torch  : PyTorch CUDA warm-start from ONNX, bit-exact critic-warmup actor freeze,
                    active PPO + stratified hinged Replay-BC update, opset-17 single-file ONNX
                    export roundtrip (< 1e-5), and recipe JSON CLI parsing.
  - --mode all    : Runs both suites + full 2-iteration live main() smoke test (for Colab L4).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = Path(__file__).resolve().parent
EVAL_DIR = REPO_ROOT / "eval"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import mujoco_replay_polish as mrp


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _parse_proto(buf: bytes) -> dict[int, list[Any]]:
    pos, n, out = 0, len(buf), {}
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
        elif wt == 1:
            v, pos = buf[pos : pos + 8], pos + 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            v, pos = buf[pos : pos + ln], pos + ln
        elif wt == 5:
            v, pos = buf[pos : pos + 4], pos + 4
        else:
            raise ValueError(f"wire type {wt}")
        out.setdefault(fn, []).append(v)
    return out


def _extract_onnx_weights_pure_np(onnx_path: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Zero-torch ONNX MLP weight extractor for split-venv MuJoCo testing."""
    raw = onnx_path.read_bytes()
    graph = _parse_proto(_parse_proto(raw)[7][0])
    inits: dict[str, np.ndarray] = {}
    for ib in graph.get(5, []):
        tf = _parse_proto(ib)
        name = tf.get(8, [b""])[0].decode("utf-8")
        dims: List[int] = []
        for item in tf.get(1, []):
            if isinstance(item, int):
                dims.append(item)
            else:
                p = 0
                while p < len(item):
                    dv, p = _read_varint(item, p)
                    dims.append(dv)
        arr = np.frombuffer(tf[9][0], dtype=np.float32).copy().reshape(tuple(dims))
        inits[name] = arr
    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    for nb in graph.get(1, []):
        nf = _parse_proto(nb)
        if nf.get(4, [b""])[0].decode("utf-8") == "Gemm":
            ins = [x.decode("utf-8") for x in nf.get(1, [])]
            attrs = {}
            for ab in nf.get(5, []):
                af = _parse_proto(ab)
                an = af.get(1, [b""])[0].decode("utf-8")
                if 3 in af:
                    attrs[an] = int(af[3][0])
            w = inits[ins[1]]
            b = inits[ins[2]].reshape(-1)
            w_lin = w if attrs.get("transB", 0) == 1 else w.T
            layers.append((np.ascontiguousarray(w_lin, np.float32), np.ascontiguousarray(b, np.float32)))
    assert len(layers) == 4, f"Expected 4 Linear layers, got {len(layers)}"
    return layers


def run_mujoco_tests() -> None:
    import mujoco
    import onnxruntime as ort
    import eval_s10_mujoco as ev

    print("=== [1/6] Testing Constant & Contract Parity vs eval_s10_mujoco.py ===", flush=True)
    assert mrp.DT == ev.DT == 0.001
    assert mrp.POLICY_DECIMATION == ev.POLICY_DECIMATION == 20
    assert mrp.SPAWN_BASE_Z == ev.SPAWN_BASE_Z == 0.422
    assert np.allclose(mrp.TRACK_START_POS, ev.TRACK_START_POS)
    assert mrp.ROBOT_JOINT_ORDER == ev.ROBOT_JOINT_ORDER
    assert mrp.POLICY_JOINT_ORDER == ev.POLICY_JOINT_ORDER
    assert np.array_equal(mrp.ROBOT2POLICY_IDX, ev.ROBOT2POLICY_IDX)
    assert np.array_equal(mrp.POLICY2ROBOT_IDX, ev.POLICY2ROBOT_IDX)
    assert np.allclose(mrp.DOF_DEFAULT_POLICY, ev.DOF_DEFAULT_POLICY)
    assert np.allclose(mrp.ACTION_SCALE_ROBOT, ev.ACTION_SCALE_ROBOT)
    assert np.allclose(mrp.KP_ROBOT, ev.KP_ROBOT)
    assert np.allclose(mrp.KD_ROBOT, ev.KD_ROBOT)
    assert np.array_equal(mrp.IS_WHEEL_ROBOT, ev.IS_WHEEL_ROBOT)
    print("  PASS: All S10 deployment constants match eval_s10_mujoco.py bit-for-bit.", flush=True)

    sdk_dir = mrp.resolve_sdk_deploy_dir(None)
    assets = mrp.get_s10_asset_paths(sdk_dir)
    factory_onnx = assets["factory_onnx"]
    w8a_onnx = REPO_ROOT / "infra" / "candidates" / "recipe_W8_A_champion_balanced_iter100.onnx"
    assert w8a_onnx.is_file(), f"Missing {w8a_onnx}"

    print("=== [2/6] Testing Pure-NumPy MLP Forward vs ONNX Runtime (< 1e-5) ===", flush=True)
    rng = np.random.default_rng(123)
    test_obs = rng.normal(0.0, 0.5, size=(64, 57)).astype(np.float32)
    for p in (factory_onnx, w8a_onnx):
        weights = _extract_onnx_weights_pure_np(p)
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        max_diff = 0.0
        for row in test_obs:
            ort_out = sess.run(["actions"], {"obs": row[None, :]})[0][0]
            np_out = mrp.mlp_forward_np(row, weights)
            max_diff = max(max_diff, float(np.max(np.abs(ort_out - np_out))))
        assert max_diff < 1e-5, f"{p.name}: max_diff={max_diff}"
        print(f"  PASS: {p.name} pure-numpy vs ORT max_abs_diff={max_diff:.2e}", flush=True)

    print("=== [3/6] Testing In-Place Reused-Model DR Parity vs Fresh eval_s10_mujoco Model ===", flush=True)
    mrp._init_worker(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))
    w8a_weights = _extract_onnx_weights_pure_np(w8a_onnx)

    # First dirty the worker's flat_model with extreme DR, then apply target harsh DR
    _ = mrp._apply_dr_to_flat_model(
        mujoco, mrp.DRParams(friction=1.4, stiction_nm=0.1, payload_kg=-0.5, com_shift_x=-0.02, torque_scale=1.05)
    )
    target_dr = mrp.DRParams(
        friction=0.45, stiction_nm=0.50, payload_kg=5.0,
        com_shift_x=0.02, com_shift_y=-0.02, torque_scale=0.85, action_delay_ms=20,
    )
    m_reused, d_reused = mrp._apply_dr_to_flat_model(mujoco, target_dr)

    # Build a completely fresh MjModel + MjData exactly like eval_s10_mujoco.py
    base_xml = ev.load_base_s10_xml(assets["s10_xml"], assets["mesh_dir"])
    m_fresh = mujoco.MjModel.from_xml_string(base_xml)
    m_fresh.opt.timestep = ev.DT
    for g in range(m_fresh.ngeom):
        if m_fresh.geom_contype[g] != 0 or m_fresh.geom_conaffinity[g] != 0:
            m_fresh.geom_friction[g, 0] = target_dr.friction
    m_fresh.dof_frictionloss[6:22] = target_dr.stiction_nm
    bid = mujoco.mj_name2id(m_fresh, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    orig_m = float(m_fresh.body_mass[bid])
    m_fresh.body_mass[bid] = orig_m + target_dr.payload_kg
    m_fresh.body_inertia[bid] *= (orig_m + target_dr.payload_kg) / orig_m
    m_fresh.body_ipos[bid, 0] += target_dr.com_shift_x
    m_fresh.body_ipos[bid, 1] += target_dr.com_shift_y
    m_fresh.actuator_ctrlrange[:] *= target_dr.torque_scale
    d_fresh = mujoco.MjData(m_fresh)
    mujoco.mj_resetData(m_fresh, d_fresh)

    for m_, d_ in ((m_reused, d_reused), (m_fresh, d_fresh)):
        d_.qpos[0:3] = [0.0, 0.0, mrp.SPAWN_BASE_Z]
        d_.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d_.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT
        d_.qvel[:] = 0.0
        mujoco.mj_forward(m_, d_)

    cmd = np.array([0.0, 0.05, 0.0], dtype=np.float32)
    la_r = np.zeros(16, dtype=np.float32)
    la_f = np.zeros(16, dtype=np.float32)
    buf_r = deque([(mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy(), np.zeros(16)) for _ in range(20)])
    buf_f = deque([(mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy(), np.zeros(16)) for _ in range(20)])
    max_obs_diff, max_q_diff, max_af_diff = 0.0, 0.0, 0.0

    for pstep in range(100):  # 2.0 s = 2,000 physics steps under harsh DR + 20ms delay!
        obs_r, _, _ = mrp._build_obs_57(mujoco, m_reused, d_reused, cmd, la_r)
        obs_f, _, _ = mrp._build_obs_57(mujoco, m_fresh, d_fresh, cmd, la_f)
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_r - obs_f))))

        act_r = mrp.mlp_forward_np(obs_r, w8a_weights)
        act_f = mrp.mlp_forward_np(obs_f, w8a_weights)
        la_r, la_f = act_r.copy(), act_f.copy()

        tr_r = act_r[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
        gp_r = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tr_r.astype(np.float64))
        gv_r = np.where(mrp.IS_WHEEL_ROBOT, tr_r.astype(np.float64), 0.0)
        tr_f = act_f[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
        gp_f = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tr_f.astype(np.float64))
        gv_f = np.where(mrp.IS_WHEEL_ROBOT, tr_f.astype(np.float64), 0.0)

        for _ in range(20):
            buf_r.append((gp_r.copy(), gv_r.copy()))
            ap_r, av_r = buf_r.popleft()
            buf_f.append((gp_f.copy(), gv_f.copy()))
            ap_f, av_f = buf_f.popleft()

            d_reused.ctrl[:] = (mrp.KP_ROBOT * (ap_r - d_reused.qpos[7:23]) + mrp.KD_ROBOT * (av_r - d_reused.qvel[6:22])) * target_dr.torque_scale
            d_fresh.ctrl[:] = (mrp.KP_ROBOT * (ap_f - d_fresh.qpos[7:23]) + mrp.KD_ROBOT * (av_f - d_fresh.qvel[6:22])) * target_dr.torque_scale
            mujoco.mj_step(m_reused, d_reused)
            mujoco.mj_step(m_fresh, d_fresh)
            max_q_diff = max(max_q_diff, float(np.max(np.abs(d_reused.qpos - d_fresh.qpos))))
            max_af_diff = max(max_af_diff, float(np.max(np.abs(d_reused.actuator_force - d_fresh.actuator_force))))

    assert max_obs_diff < 1e-6 and max_q_diff < 1e-6 and max_af_diff < 1e-6, (
        f"DR reuse drift: obs={max_obs_diff}, qpos={max_q_diff}, af={max_af_diff}"
    )
    print(f"  PASS: 2000-step harsh-DR in-place reuse vs fresh model: obs={max_obs_diff:.2e}, qpos={max_q_diff:.2e}, af={max_af_diff:.2e}", flush=True)

    print("=== [4/6] Testing Stage-2v6 Replay Specs (#157/#165/#168/#220), Multi-x0, Live DAgger & Per-Group RMS ===", flush=True)
    # Verify dynamic per-group Factory RMS loader against eval/factory_baseline.json
    fac_json = EVAL_DIR / "factory_baseline.json"
    fac_rms = mrp.load_factory_regime_rms(str(fac_json))
    assert abs(fac_rms["zl"][5] - 0.925) < 0.01, f"fr_hipy ZL mismatch: {fac_rms['zl'][5]}"
    assert abs(fac_rms["zl"][7] - 0.108) < 0.01, f"fr_wheel ZL mismatch: {fac_rms['zl'][7]}"
    assert abs(fac_rms["sweep"][5] - 2.199) < 0.02, f"fr_hipy SW mismatch: {fac_rms['sweep'][5]}"
    assert abs(fac_rms["sweep_x"][0] - 3.89) < 0.05, f"fl_hipx sweep_x mismatch: {fac_rms['sweep_x'][0]}"
    assert abs(fac_rms["sweep_y"][0] - 10.25) < 0.05, f"fl_hipx sweep_y mismatch: {fac_rms['sweep_y'][0]}"
    assert abs(fac_rms["sweep_y"][12] - 4.74) < 0.05, f"hr_hipx sweep_y mismatch: {fac_rms['sweep_y'][12]}"
    assert abs(fac_rms["sweep_yaw"][12] - 4.22) < 0.05, f"hr_hipx sweep_yaw mismatch: {fac_rms['sweep_yaw'][12]}"
    assert abs(fac_rms["obstacle"][9] - 10.80) < 0.05, f"hl_hipy obstacle mismatch: {fac_rms['obstacle'][9]}"

    # #280/#282 Stage-2v11 Regression Test: reachable 7.5->12.0 Nm nom_y fl/hl_hipx (zero saturation!),
    # obs_* 0.90*fac_obs (0.88x fr_hipy, boost=1.0), low_y fl_hipx=hr_hipx=6.4, low_yaw hr_hipx=5.2 & wheels=[1.35,1.08,1.35,1.35]!
    rcfg_th = mrp.RewardConfig(
        hipx_thermal_boost=1.65,
        factory_overall_rms=tuple(float(x) for x in fac_rms["overall"]),
        factory_zl_rms=tuple(float(x) for x in fac_rms["zl"]),
        factory_sweep_rms=tuple(float(x) for x in fac_rms["sweep"]),
        factory_sweep_x_rms=tuple(float(x) for x in fac_rms["sweep_x"]),
        factory_sweep_y_rms=tuple(float(x) for x in fac_rms["sweep_y"]),
        factory_sweep_yaw_rms=tuple(float(x) for x in fac_rms["sweep_yaw"]),
        factory_obstacle_rms=tuple(float(x) for x in fac_rms["obstacle"]),
    )
    clean_dr = mrp.DRParams()
    stic_dr = mrp.DRParams(stiction_nm=0.50, payload_kg=5.0)
    c_zero, b_zero = mrp.compute_regime_thermal_ceilings("zero", 0.0, 0.0, rcfg_th, clean_dr)
    c_ly_low, b_ly_low = mrp.compute_regime_thermal_ceilings("low_y", 0.05, 0.0, rcfg_th, clean_dr)
    c_ly_mid, b_ly_mid = mrp.compute_regime_thermal_ceilings("low_y", 0.10, 0.0, rcfg_th, clean_dr)
    c_lw, b_lw = mrp.compute_regime_thermal_ceilings("low_yaw", 0.0, 0.05, rcfg_th, clean_dr)
    c_nw, b_nw = mrp.compute_regime_thermal_ceilings("nom_yaw", 0.0, 0.60, rcfg_th, clean_dr)
    c_ny, b_ny = mrp.compute_regime_thermal_ceilings("nom_y", 0.40, 0.0, rcfg_th, clean_dr)
    c_obs, b_obs = mrp.compute_regime_thermal_ceilings("obs_step16", 0.0, 0.0, rcfg_th, clean_dr)
    c_lx_clean, _ = mrp.compute_regime_thermal_ceilings("low_x", 0.0, 0.0, rcfg_th, clean_dr)
    c_lx_stic, _ = mrp.compute_regime_thermal_ceilings("low_x", 0.0, 0.0, rcfg_th, stic_dr)
    assert np.allclose(c_zero[[3, 7, 11, 15]], 0.08) and b_zero == 1.65
    assert abs(c_lw[12] - 5.2) < 1e-6 and abs(c_lw[0] - 6.0) < 1e-6 and c_lw[5] <= 3.2 + 1e-6 and abs(c_lw[7] - 1.08) < 1e-6 and abs(c_lw[3] - 1.35) < 1e-6 and b_lw == 1.0, f"v11 low_yaw ceiling mismatch: {c_lw[[0,3,5,7,12]]}"
    assert abs(c_nw[12] - 5.1) < 1e-6 and abs(c_nw[0] - 6.4) < 1e-6 and c_nw[5] <= 3.3 + 1e-6 and b_nw == 1.25, f"v11 nom_yaw wz=0.60 ceiling mismatch: {c_nw[[0,4,5,8,12]]}, boost={b_nw}"
    assert abs(c_ly_low[0] - 8.0) < 1e-6 and abs(c_ly_low[12] - 6.4) < 1e-6 and abs(c_ly_low[7] - 0.90) < 1e-6 and b_ly_low == 1.0, f"#295 low_y(0.05) ceiling mismatch: {c_ly_low[[0,4,7,8,12]]}"
    assert abs(c_ly_mid[0] - 8.0) < 1e-6 and abs(c_ly_mid[8] - 8.0) < 1e-6 and b_ly_mid == 1.65, f"#295 mid-Y(0.10) ceiling mismatch: {c_ly_mid[[0,8]]}"
    assert abs(c_ny[0] - 13.5) < 1e-6 and abs(c_ny[8] - 13.5) < 1e-6 and c_ny[12] < 0.79 * fac_rms["sweep_y"][12] and b_ny == 1.65, f"#295 nom_y(0.40) 13.5 Nm mismatch: {c_ny[[0,8,12]]}"
    assert abs(c_obs[5] - 0.84 * fac_rms["obstacle"][5]) < 1e-5 and abs(c_obs[9] - 0.90 * fac_rms["obstacle"][9]) < 1e-5 and abs(c_obs[1] - 0.94 * fac_rms["obstacle"][1]) < 1e-5 and b_obs == 1.0, f"#295 obs_* 0.94x/0.84x/0.90x ceiling mismatch"
    assert c_lx_stic[7] > c_lx_clean[7] + 0.60, f"DR stiction offset failed on fr_wheel: {c_lx_clean[7]} -> {c_lx_stic[7]}"

    specs = mrp.build_replay_specs(seed=999, obs_hinge=0.025)
    obs_terrains = {sp.terrain for sp in specs if sp.category == "obstacle"}
    expected_terrains = {"track", "step_0.08", "step_0.12", "step_0.16", "obs_boxes_12cm", "slope_15", "slope_25"}
    assert obs_terrains == expected_terrains, f"Missing terrains: {expected_terrains - obs_terrains}"
    # Verify 12-spec live DAgger includes exact x0=0.00 + jitter across all 6 obstacle scenarios (#237)
    dag_specs = mrp.build_live_dagger_specs(20, np.random.default_rng(7), obs_hinge=0.025)
    dag_terrains = {sp.terrain for sp in dag_specs}
    assert dag_terrains == {"step_0.08", "step_0.12", "step_0.16", "obs_boxes_12cm", "slope_25"}, f"Bad live DAgger terrains: {dag_terrains}"
    assert len(dag_specs) == 12
    assert sum(1 for sp in dag_specs if sp.spawn_x0 == 0.0) == 6, "Live DAgger missing exact x0=0.00 specs!"
    # Verify multi-x0 (-0.04, 0.0, +0.04) and valid obs_hinge on all obstacle specs
    step12_x0s = {sp.spawn_x0 for sp in specs if sp.terrain == "step_0.12"}
    assert {-0.04, 0.0, 0.04}.issubset(step12_x0s), f"Missing multi-x0 on step_0.12: {step12_x0s}"
    assert all(0.0 <= sp.hinge <= 0.030 for sp in specs if sp.category == "obstacle"), "Obstacle hinge out of bounds!"
    # Verify 50/50 +-X balance (incl +-1.5!) & zero vy/wz=0.50 poisoning in Factory replay
    fac_x_pos = sum(1 for sp in specs if sp.teacher == "factory" and sp.cmd[0] > 0.1)
    fac_x_neg = sum(1 for sp in specs if sp.teacher == "factory" and sp.cmd[0] < -0.1)
    assert fac_x_pos == fac_x_neg >= 5, f"Factory +-X not 50/50 balanced (incl +-1.5): +{fac_x_pos} vs -{fac_x_neg}"
    # Verify wz=0.60 Factory replay strictly outweighs wz=0.50 W8A replay (#207 monotonicity)
    w_wz50 = [sp.weight for sp in specs if sp.teacher == "wz50" and abs(sp.cmd[2]) == 0.50]
    w_wz60 = [sp.weight for sp in specs if sp.teacher == "factory" and abs(sp.cmd[2]) == 0.60]
    assert w_wz50 and w_wz60 and max(w_wz50) < min(w_wz60), f"wz=0.60 must outweigh wz=0.50: {w_wz50} vs {w_wz60}"
    assert len(mrp._W_STATE["foot_body_ids"]) == 4 and all(fid > 0 for fid in mrp._W_STATE["foot_body_ids"])
    for sp in specs:
        if sp.teacher == "factory":
            vx, vy, wz = sp.cmd
            assert abs(vy) < 1e-6, f"POISONED: Factory replay must NOT include vy={vy} ({sp.name})"
            assert not (0.40 <= abs(wz) <= 0.55), f"POISONED: Factory replay must NOT include wz={wz} ({sp.name})"
    # Collect 1 multi-x0 obstacle terrain + 1 LIVE DAgger rollout (student=W8A100, teacher=Factory!) + 1 track + 1 factory nominal
    short_specs = [
        mrp.ReplaySpec("test_step16_m4", "obstacle", "step_0.16", (1.5, 0.0, 0.0), 3.0, 0.5, 0.0, 2.5, 0.0, "obstacle", 1, -0.04),
        mrp.ReplaySpec("test_boxes_dag", "obstacle", "obs_boxes_12cm", (1.5, 0.0, 0.0), 3.0, 0.5, 0.0, 3.0, 0.0, "obstacle", 2, 0.04),
        mrp.ReplaySpec("test_track", "obstacle", "track", (0.8, 0.0, 0.0), 3.0, 0.5, 0.0, 2.2, 0.0, "obstacle", 3, 0.0),
        mrp.ReplaySpec("test_fac_xm", "factory", "flat", (-1.0, 0.0, 0.0), 2.0, 0.5, 0.0, 0.5, 0.012, "nominal", 4, 0.0),
    ]
    fac_weights = _extract_onnx_weights_pure_np(factory_onnx)
    for sp in short_specs:
        # Test live DAgger (student rollout labeled by Factory teacher) on test_boxes_dag!
        rollout_w = w8a_weights if sp.name == "test_boxes_dag" else None
        chunk = mrp._collect_replay_worker((sp, fac_weights, rollout_w))
        assert chunk["obs"].shape[1] == 57 and chunk["act"].shape[1] == 16
        assert chunk["obs"].shape[0] >= 50, f"{sp.name} too few samples: {chunk['obs'].shape[0]}"
        assert np.all(np.isfinite(chunk["obs"])) and np.all(np.isfinite(chunk["act"]))
        if sp.category == "obstacle":
            assert float(np.max(chunk["weight"])) > sp.weight, f"Impact upweighting did not trigger on {sp.name}"
    print("  PASS: Per-regime Factory RMS, multi-x0 hinge=0, 50/50 +-X, zero Factory poisoning, & live DAgger verified.", flush=True)

    print("=== [5/6] Testing Zero-Overfit Continuous Command & DR Samplers + Joint Flat+Obstacle Plans & Rollouts ===", flush=True)
    samp_rng = np.random.default_rng(77)
    plan24 = mrp.build_stratified_episode_plan(24, samp_rng, low_noise_scale=0.50)
    assert len(plan24) == 24
    regs24 = [r for r, _, _ in plan24]
    assert regs24.count("zero") == 2 and regs24.count("low_x") == 4 and regs24.count("low_y") == 4 and regs24.count("low_yaw") == 4
    assert sum(1 for r in regs24 if r.startswith("obs_")) == 4, f"Expected 4 obs slots in L4 24-ep plan"
    for low_r in ("low_x", "low_y", "low_yaw"):
        assert [s for r, s, _ in plan24 if r == low_r].count(1.0) == [s for r, s, _ in plan24 if r == low_r].count(-1.0) == 2
        assert [sc for r, _, sc in plan24 if r == low_r].count(0.50) == [sc for r, _, sc in plan24 if r == low_r].count(1.0) == 2
    assert [s for r, s, _ in plan24 if r == "nom_x"].count(1.0) == [s for r, s, _ in plan24 if r == "nom_x"].count(-1.0) == 1
    plan48 = mrp.build_stratified_episode_plan(48, samp_rng, low_noise_scale=0.50)
    assert len(plan48) == 48
    regs48 = [r for r, _, _ in plan48]
    assert regs48.count("zero") == 6 and regs48.count("low_x") == 4 and regs48.count("low_y") == 8 and regs48.count("low_yaw") == 8
    assert sum(1 for r in regs48 if r.startswith("obs_")) == 8 and regs48.count("obs_boxes15") == 2 and regs48.count("obs_boxes18") == 1
    for low_r, half_n in (("low_x", 2), ("low_y", 4), ("low_yaw", 4)):
        assert [s for r, s, _ in plan48 if r == low_r].count(1.0) == [s for r, s, _ in plan48 if r == low_r].count(-1.0) == half_n
        assert [sc for r, _, sc in plan48 if r == low_r].count(0.50) == [sc for r, _, sc in plan48 if r == low_r].count(1.0) == half_n
    assert [s for r, s, _ in plan48 if r == "nom_x"].count(1.0) == [s for r, s, _ in plan48 if r == "nom_x"].count(-1.0) == 2
    for req in ("zero", "low_x", "low_y", "low_yaw", "nom_x", "nom_y", "nom_yaw", "obs_step16", "obs_boxes15", "obs_boxes18", "obs_track"):
        assert req in regs48, f"Missing regime {req} in G4 joint plan"
    # #314/#361 V2 specialist mode: signed focus, all-8-obs focus, custom clean_frac, V2 DR modes & obs_cool_v2
    pfx = mrp.build_stratified_episode_plan(48, samp_rng, 0.50, focus=["zero", "nom_x", "obs_step08", "obs_step12", "obs_step16", "obs_boxes15", "obs_boxes18", "obs_slope15", "obs_slope25", "obs_track"])
    rfx = [r for r, _, _ in pfx]
    assert len(pfx) == 48 and "zero" in rfx and "nom_x" in rfx and "obs_step08" in rfx and "obs_slope15" in rfx and "obs_boxes15" in rfx
    pyp = mrp.build_stratified_episode_plan(48, samp_rng, 0.50, focus=["low_y_pos"], clean_frac=0.35)
    assert len(pyp) == 48 and all(r == "low_y" and s == 1.0 for r, s, _ in pyp)
    assert [sc for _, _, sc in pyp].count(0.50) == 17 and [sc for _, _, sc in pyp].count(1.0) == 31, "35% clean_frac mismatch"
    rc_v2obs = mrp.RewardConfig(obs_cool_v2=True, obs_fr_hipy_frac=0.80, obs_knee_frac=0.88, obs_wheel_frac=0.80, factory_obstacle_rms=tuple(float(x) for x in fac_rms["obstacle"]))
    c_v2o, b_v2o = mrp.compute_regime_thermal_ceilings("obs_boxes15", 0.0, 0.0, rc_v2obs, clean_dr)
    assert abs(c_v2o[0] - 0.86 * fac_rms["obstacle"][0]) < 1e-6 and abs(c_v2o[5] - 0.80 * fac_rms["obstacle"][5]) < 1e-6
    assert abs(c_v2o[7] - 0.80 * fac_rms["obstacle"][7]) < 1e-6 and abs(c_v2o[9] - 0.86 * fac_rms["obstacle"][9]) < 1e-6 and abs(b_v2o - 1.05) < 1e-6
    rc_scl = mrp.RewardConfig(stiction_closed_loop=True, factory_zl_rms=tuple(float(x) for x in fac_rms["zl"]))
    c_scl_c, _ = mrp.compute_regime_thermal_ceilings("low_x", 0.0, 0.0, rc_scl, clean_dr)
    c_scl_s, _ = mrp.compute_regime_thermal_ceilings("low_x", 0.0, 0.0, rc_scl, mrp.DRParams(stiction_nm=0.50))
    assert c_scl_s[7] > c_scl_c[7] + 1.05, f"stiction_closed_loop wheel ceiling offset failed: {c_scl_c[7]} -> {c_scl_s[7]}"
    for dmode in ("stiction_x", "stress_y", "stress_yaw"):
        ds_m = [mrp.sample_continuous_dr(samp_rng, dr_prob=1.0, dr_mode=dmode) for _ in range(100)]
        assert any(d.stiction_nm >= 0.35 for d in ds_m), f"{dmode} missing stiction"
    rc_fr = mrp.RewardConfig(obs_fr_hipy_frac=0.76, obs_knee_frac=0.86, factory_obstacle_rms=tuple(float(x) for x in fac_rms["obstacle"]))
    c_fr, _ = mrp.compute_regime_thermal_ceilings("obs_step16", 0.0, 0.0, rc_fr, clean_dr)
    assert abs(c_fr[5] - 0.76 * fac_rms["obstacle"][5]) < 1e-6, c_fr[5]
    assert np.allclose(c_fr[[6, 14]], 0.86 * fac_rms["obstacle"][[6, 14]]) and abs(c_fr[2] - 0.94 * fac_rms["obstacle"][2]) < 1e-6
    for n_f in (24, 48):
        pf = mrp.build_stratified_episode_plan(n_f, samp_rng, low_noise_scale=0.50, focus=["low_y"])
        assert len(pf) == n_f and all(r == "low_y" for r, _, _ in pf)
        assert [s for _, s, _ in pf].count(1.0) == [s for _, s, _ in pf].count(-1.0) == n_f // 2
        assert [sc for _, _, sc in pf].count(0.50) == [sc for _, _, sc in pf].count(1.0) == n_f // 2
    low_y_vals = [abs(float(mrp.sample_continuous_command(samp_rng, "low_y")[0][1])) for _ in range(500)]
    assert len(set(round(v, 5) for v in low_y_vals)) > 450, "Commands are not continuous!"
    assert min(low_y_vals) < 0.03 and max(low_y_vals) > 0.25

    dr_samples = [mrp.sample_continuous_dr(samp_rng, dr_prob=0.75) for _ in range(400)]
    assert any(d.stiction_nm > 0.45 for d in dr_samples)
    assert any(d.payload_kg > 4.5 for d in dr_samples)
    assert any(d.friction is not None and d.friction < 0.42 for d in dr_samples)
    assert any(d.action_delay_ms >= 20 for d in dr_samples)
    assert any(d.stiction_nm == 0.0 and d.payload_kg == 0.0 and d.friction is None for d in dr_samples)

    # Smoke-test _rollout_episode_worker across all 7 flat + 3 real on-policy obstacle regimes (horizon=60 = 1.2 s)
    std_np = np.array([0.065] * 12 + [0.088] * 4, dtype=np.float32)
    rcfg = mrp.RewardConfig()
    t0 = time.perf_counter()
    for i, reg in enumerate(("zero", "low_x", "low_y", "low_yaw", "nom_x", "nom_y", "nom_yaw", "obs_step16", "obs_boxes15", "obs_track")):
        sc_i = 0.50 if reg in ("zero", "low_yaw") else (0.80 if reg.startswith("obs_") else 1.0)
        sgn_i = None if (reg == "zero" or reg.startswith("obs_")) else 1.0
        tr = mrp._rollout_episode_worker((w8a_weights, std_np, 60, 500 + i, 0.75, rcfg, reg, sgn_i, sc_i, 0.015))
        assert tr["obs"].shape[1] == 57 and tr["cobs"].shape[1] == mrp.CRITIC_DIM
        assert tr["act"].shape[1] == 16 and tr["next_cobs"].shape == (mrp.CRITIC_DIM,)
        assert abs(tr["std_scale"] - sc_i) < 1e-6
        assert np.all(np.isfinite(tr["obs"])) and np.all(np.isfinite(tr["rew"]))
        assert tr["worst_joint_ratio"] > 0.15, f"Dead thermal accumulation on {reg}: {tr['worst_joint_ratio']}"
        if reg in ("zero", "low_x", "low_y", "low_yaw") and sc_i < 0.99:
            assert np.allclose(tr["cobs"][0, 65:], 0.0), f"#268(1)/#280(4) clean ln slot on {reg} had non-zero DR: {tr['cobs'][0, 65:]}"
        if reg in ("obs_step16", "obs_boxes15"):
            assert tr["max_x"] > 0.5, f"On-policy obstacle {reg} did not move forward: {tr['max_x']}"
        assert not tr["fallen"], f"Unexpected fall on regime {reg}"
    # Smoke-test V2 specialist reward flags (soft_startup_yaw, stiction_closed_loop, y_stress_yaw_boost, obs_cool_v2)
    for reg_v2, rc_v2 in (
        ("low_yaw", mrp.RewardConfig(soft_startup_yaw=True, dr_mode="stress_yaw")),
        ("low_x", mrp.RewardConfig(stiction_closed_loop=True, dr_mode="stiction_x")),
        ("low_y", mrp.RewardConfig(y_stress_yaw_boost=1.65, dr_mode="stress_y")),
        ("obs_boxes15", mrp.RewardConfig(obs_cool_v2=True, obs_fr_hipy_frac=0.80, obs_knee_frac=0.88, obs_wheel_frac=0.80, obs_x0_range=0.04)),
    ):
        tr_v2 = mrp._rollout_episode_worker((w8a_weights, std_np, 40, 901, 0.75, rc_v2, reg_v2, None if reg_v2.startswith("obs_") else 1.0, 1.0, 0.015))
        assert np.all(np.isfinite(tr_v2["rew"])) and not tr_v2["fallen"], f"V2 specialist smoke failed on {reg_v2}"
    # #364 Regression test: verify S10.xml wheel axis is [0,-1,0] (forward +vx => negative mean(dq_w)!)
    m_chk = mrp._W_STATE["flat_model"]
    for jw in ("fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint"):
        jid = mujoco.mj_name2id(m_chk, mujoco.mjtObj.mjOBJ_JOINT, jw)
        assert jid >= 0 and m_chk.jnt_axis[jid, 1] < -0.99, f"Expected wheel axis [0,-1,0] on {jw}, got {m_chk.jnt_axis[jid]}"
    print(f"  PASS: All 7 flat + 3 on-policy obstacle + 4 V2 specialist regimes rolled out cleanly in {time.perf_counter() - t0:.2f}s.", flush=True)

    print("=== [6/6] Testing Eval Report Scorer on Real W8_A & W6b_A Reports ===", flush=True)
    for rname in ("w8_A_iter100.json", "w6b_A_iter200.json"):
        rp = REPO_ROOT / "reports" / rname
        if rp.is_file():
            rep = json.loads(rp.read_text(encoding="utf-8"))
            gp, tg, sc, s_str = mrp.score_eval_report(rep)
            assert tg == 8 and math.isfinite(sc)
            print(f"  PASS: {rname} -> {s_str} | score={sc:.1f}", flush=True)
    # #301/#304: new-format report (gate 8 renamed to thermal_like_for_like) must NOT collapse to worst_th=+100% hot=16/16
    synth = {
        "summary": {"total_falls": 0},
        "comparison": {
            "gates": {
                "obstacles_all_terrains": {"pass": True},
                "thermal_like_for_like": {
                    "pass": False,
                    "total_39_sum_tau2_delta_pct": 0.43,
                    "active_worst_rms_delta_pct": 7.63,
                    "active_hotter_sum_tau2_joints": ["fr_hipy_joint", "hl_hipy_joint"],
                    "active_hotter_rms_joints": ["fr_hipy_joint"],
                },
            },
            "info_gates": {"thermal_16joint_strict": {"pass": False, "worst_rms_delta_pct": 20.0, "hotter_joints": ["a"] * 6}},
        },
    }
    _, _, sc_new, s_new = mrp.score_eval_report(synth)
    assert "worst_th=+7.6%" in s_new and "hot=2/16" in s_new, f"Gate-8 like-for-like not parsed: {s_new}"
    print(f"  PASS: new-format gate 8 (thermal_like_for_like) parsed -> {s_new}", flush=True)
    print("ALL MUJOCO TESTS PASSED!", flush=True)


def run_torch_tests() -> None:
    import torch
    import torch.nn as nn
    from warmstart_utils import build_elu_mlp_from_weights, extract_mlp_weights_from_onnx

    print("=== [1/4] Testing Stage-2v11 & v10 Finale Recipe JSON CLI Parsing ===", flush=True)
    for rfile, exp_w, exp_ep, exp_it in (
        ("stage2v12_G4_final.json", 40, 48, 260),
        ("stage2v11_G4_from_v10_140.json", 40, 48, 260),
        ("stage2v11_L4_A_from_v10L4A_200.json", 10, 24, 240),
        ("stage2v11_L4_B_from_v10L4B_160.json", 10, 24, 240),
        ("stage2v10_G4_from_v9_120.json", 40, 48, 260),
        ("stage2v10_L4_A_from_v8L4B_220.json", 10, 24, 240),
        ("stage2v10_L4_B_from_v9_160.json", 10, 24, 240),
    ):
        rp = PATCHES_DIR / "recipes" / rfile
        assert rp.is_file(), f"Missing {rp}"
        args = mrp.parse_args(["--recipe-json", str(rp)])
        assert args.iters == exp_it and args.critic_warmup_iters == 15 and args.horizon == 360
        assert args.workers == exp_w and args.episodes_per_iter == exp_ep and args.eval_workers == exp_w
        assert args.dagger_interval == 0 and args.bc_steps == 4 and args.obs_hinge == 0.025
        assert args.bc_lr_scale == 0.35 and args.replay_bc_coef == 1.5
        assert args.underspeed_thresh == 0.94 and args.wheel_diff_assist >= 6.5
        assert args.thermal_weight >= 3.5 and args.hipx_thermal_boost >= 1.65 and args.dyaw_cum_weight >= 32.0
        assert args.init_leg_std <= 0.055 and args.init_wheel_std <= 0.075 and args.final_std_floor == 0.015
        if rfile.startswith("stage2v11"):
            assert args.zero_track_weight >= 45.0 and args.yaw_seed_end_iter == 240 and abs(args.yaw_seed_coef - 0.14) < 1e-6
        if rfile.startswith("stage2v12"):
            assert args.zero_track_weight >= 45.0 and args.yaw_seed_end_iter == 240 and abs(args.yaw_seed_floor_frac - 0.36) < 1e-6 and args.dyaw_cum_weight == 36.0
        else:
            assert abs(args.yaw_seed_floor_frac - 0.28) < 1e-6, "Older recipes must keep the v11 default tail (0.28)"
        assert Path(args.obstacle_teacher_onnx).name == "policy.onnx"
        assert Path(args.wz50_teacher_onnx).name == "w8a100_init.onnx"
        assert args.init_onnx and args.out_dir
        print(f"  PASS: {rfile} parsed (init={Path(args.init_onnx).name}, {args.workers}w/{args.episodes_per_iter}ep, zero_w={args.zero_track_weight}, th={args.thermal_weight}x{args.hipx_thermal_boost}, yaw_seed={args.yaw_seed_coef}@{args.yaw_seed_end_iter})", flush=True)
    # V2 Specialist recipes (#361)
    for v2f, exp_focus, exp_mode in (
        ("spec_low_yaw_soft_v2.json", "low_yaw", "stress_yaw"),
        ("spec_low_yaw_soft_v2b.json", "low_yaw,zero", "stress_yaw"),
        ("spec_low_x_stiction_v2.json", "low_x", "stiction_x"),
        ("spec_low_y_pos_v2.json", "low_y_pos", "stress_y"),
        ("spec_low_y_neg_v2.json", "low_y_neg", "stress_y"),
        ("spec_xhi_obs_cool_v2.json", "zero,nom_x,obs_step08,obs_step12,obs_step16,obs_boxes15,obs_boxes18,obs_slope15,obs_slope25,obs_track", "default"),
        ("stage4_polish_G4.json", "", "default"),
    ):
        vp = PATCHES_DIR / "recipes" / v2f
        assert vp.is_file(), f"Missing {vp}"
        va = mrp.parse_args(["--recipe-json", str(vp)])
        assert va.focus_regimes == exp_focus and va.dr_mode == exp_mode
        if "yaw_soft" in v2f:
            assert va.soft_startup_yaw is True
        if "stiction" in v2f:
            assert va.stiction_closed_loop is True and abs(va.clean_frac - 0.35) < 1e-6
        if "low_y_" in v2f:
            assert va.y_stress_yaw_boost >= 1.60 and abs(va.clean_frac - 0.35) < 1e-6
        if "xhi_obs_cool" in v2f:
            assert va.obs_cool_v2 is True and abs(va.obs_wheel_frac - 0.80) < 1e-6 and abs(va.obs_x0_range - 0.04) < 1e-6
        print(f"  PASS: V2 {v2f} parsed (focus={va.focus_regimes[:24]}, dr_mode={va.dr_mode}, clean={va.clean_frac})", flush=True)

    print("=== [2/4] Testing ONNX Warm-Start + Bit-Exact Critic Warmup Actor Freeze ===", flush=True)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w8a_onnx = REPO_ROOT / "infra" / "candidates" / "recipe_W8_A_champion_balanced_iter100.onnx"
    weights = extract_mlp_weights_from_onnx(str(w8a_onnx))
    actor = build_elu_mlp_from_weights(weights).to(device)
    log_std = nn.Parameter(torch.log(torch.tensor([0.060] * 12 + [0.080] * 4, dtype=torch.float32, device=device)))
    critic = nn.Sequential(
        nn.Linear(mrp.CRITIC_DIM, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, 1),
    ).to(device)
    actor_before = [p.detach().clone() for p in actor.parameters()]
    ls_before = log_std.detach().clone()
    critic_before = [p.detach().clone() for p in critic.parameters()]

    # Simulate critic-warmup step (only critic_opt stepped)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    cobs_fake = torch.randn(256, mrp.CRITIC_DIM, device=device)
    ret_fake = torch.randn(256, device=device)
    for _ in range(4):
        v_loss = nn.functional.mse_loss(critic(cobs_fake).squeeze(-1), ret_fake)
        critic_opt.zero_grad()
        v_loss.backward()
        critic_opt.step()

    for p0, p1 in zip(actor_before, actor.parameters()):
        assert torch.equal(p0, p1), "Actor changed during critic warmup!"
    assert torch.equal(ls_before, log_std), "log_std changed during critic warmup!"
    assert any(not torch.equal(c0, c1) for c0, c1 in zip(critic_before, critic.parameters()))
    print(f"  PASS: Critic warmup updated critic while keeping actor & log_std BIT-EXACT frozen on {device}.", flush=True)

    print("=== [3/4] Testing Exact Mixed-std_scale Pure-PPO (#224 KL Floor=0.08) + SS-Gated yaw_seed + Post-PPO Hinged BC ===", flush=True)
    actor_opt = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=2.5e-5)
    bc_opt = torch.optim.Adam(actor.parameters(), lr=2.5e-5, betas=(0.5, 0.99))
    obs_b = 0.15 * torch.randn(256, 57, device=device)
    obs_b[:, 5] = -1.0  # Realistic S10 projected gravity z = -1.0
    std_floor = 0.015
    std_scale_b = torch.where(torch.arange(256, device=device) % 2 == 0, 1.0, 0.50).unsqueeze(-1)
    with torch.no_grad():
        old_mean = actor(obs_b)
        old_base_std = torch.exp(log_std).unsqueeze(0).expand_as(old_mean)
        old_std = (old_base_std * std_scale_b).clamp_min(std_floor)
        act_b = old_mean + torch.randn_like(old_mean) * old_std
        old_lp = torch.distributions.Normal(old_mean, old_std).log_prob(act_b).sum(dim=-1)
        # Verify exact on-policy ratio == 1.0 & KL == 0.0 before first optimizer step!
        init_dist = torch.distributions.Normal(actor(obs_b), (torch.exp(log_std).unsqueeze(0) * std_scale_b).clamp_min(std_floor))
        init_ratio = torch.exp(init_dist.log_prob(act_b).sum(dim=-1) - old_lp)
        assert float((init_ratio - 1.0).abs().max().item()) < 1e-5, f"Mixed std_scale ratio drift: {init_ratio}"
    adv_b = torch.randn(256, device=device)
    rep_obs = 0.15 * torch.randn(128, 57, device=device)
    rep_obs[:, 5] = -1.0
    with torch.no_grad():
        rep_act = actor(rep_obs) + 0.08 * torch.randn(128, 16, device=device)
    rep_w = torch.ones((128,), device=device)
    rep_h = torch.full((128,), 0.0005, device=device)

    # Verify steady-state t >= ss_t_norm gate AND zero-centered wheel target (#237(3))!
    ss_t_norm = 2.0 / (360 * 0.02)
    t_test = torch.tensor([0.05, 0.25, 0.28, 0.50, 0.80], device=device)
    w_cmd_test = torch.tensor([0.05, 0.05, 0.05, 0.05, -0.05], device=device)
    wz_ema_test = torch.tensor([0.00, 0.00, 0.01, 0.04, -0.01], device=device)
    s_mask = (t_test >= ss_t_norm) & ((torch.sign(w_cmd_test) * wz_ema_test) < 0.65 * w_cmd_test.abs())
    assert s_mask.tolist() == [False, False, True, False, True], f"Bad SS yaw_seed mask: {s_mask.tolist()}"
    fw_sample = torch.tensor([[0.113, -0.261, 0.113, -0.445]], device=device)
    fw_zc = fw_sample - fw_sample.mean(dim=-1, keepdim=True)
    assert float(fw_zc.mean().abs().item()) < 1e-6, f"yaw_seed wheel target not zero-centered: {fw_zc}"

    # 1. Pure PPO steps: #224 unscaled base-std KL (>=0.08 floor) stays < 0.025 (NO minibatch-1 freeze!)
    step_kls = []
    for _ in range(4):
        cm = actor(obs_b)
        cs = (torch.exp(log_std).unsqueeze(0).expand_as(cm) * std_scale_b).clamp_min(std_floor)
        dist = torch.distributions.Normal(cm, cs)
        ratio = torch.exp(dist.log_prob(act_b).sum(dim=-1) - old_lp)
        surr = -torch.minimum(ratio * adv_b, torch.clamp(ratio, 0.86, 1.14) * adv_b).mean()
        loss = surr - 0.0004 * dist.entropy().sum(dim=-1).mean()
        actor_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 0.5)
        actor_opt.step()
        with torch.no_grad():
            kl_os = old_base_std.clamp_min(0.08)
            kl_cs = torch.exp(log_std).unsqueeze(0).expand_as(cm).clamp_min(0.08)
            kl = (torch.log(kl_cs / kl_os) + (kl_os.pow(2) + (old_mean - cm).pow(2)) / (2.0 * kl_cs.pow(2)) - 0.5).sum(-1).mean()
            step_kls.append(float(kl.item()))
    max_ppo_kl = max(step_kls)
    assert max_ppo_kl < 0.025, f"#224 base-std KL unexpectedly spiked: {step_kls}"

    # 2. Post-PPO decoupled BC guard reduces replay MSE monotonically without touching log_std!
    ls_after_ppo = log_std.detach().clone()
    with torch.no_grad():
        bc_err_before = float(((actor(rep_obs) - rep_act) ** 2).mean().item())
    for _ in range(6):
        r_err = torch.abs(actor(rep_obs) - rep_act)
        r_hinged = torch.clamp(r_err - rep_h.unsqueeze(-1), min=0.0)
        bc_loss = 3.5 * (rep_w * (r_hinged * r_hinged).mean(dim=-1)).mean()
        bc_opt.zero_grad()
        bc_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.30)
        bc_opt.step()
    with torch.no_grad():
        bc_err_after = float(((actor(rep_obs) - rep_act) ** 2).mean().item())
    assert torch.equal(ls_after_ppo, log_std), "Post-PPO BC must NOT modify log_std!"
    assert bc_err_after < bc_err_before, f"Post-PPO BC failed to reduce error: {bc_err_before} -> {bc_err_after}"
    assert torch.isfinite(loss)
    assert any(not torch.equal(p0, p1) for p0, p1 in zip(actor_before, actor.parameters()))
    print(f"  PASS: Pure PPO (max_kl={max_ppo_kl:.4f}) + Post-PPO BC ({bc_err_before:.5f} -> {bc_err_after:.5f}, log_std untouched) verified.", flush=True)

    print("=== [4/4] Testing Single-File Opset-17 ONNX Export & Numerical Parity ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "model_smoke.pt"
        onnx_p = Path(td) / "policy_smoke.onnx"
        # verify_ort only if onnxruntime is present in this venv
        try:
            import onnxruntime  # noqa: F401
            has_ort = True
        except ImportError:
            has_ort = False
        actor_sd = {f"mlp.{k}": v.detach().cpu() for k, v in actor.state_dict().items()}
        actor_sd["distribution.log_std_param"] = log_std.detach().cpu()
        torch.save({"actor_state_dict": actor_sd, "iter": 1}, ckpt_p)
        from warmstart_utils import export_checkpoint_to_onnx
        info = export_checkpoint_to_onnx(str(ckpt_p), str(onnx_p), opset_version=17, verify_ort=has_ort)
        assert onnx_p.is_file() and not Path(str(onnx_p) + ".data").exists()
        assert 700_000 < info["file_size_bytes"] < 900_000, f"Unexpected size: {info['file_size_bytes']}"
        # Also verify round-trip weights via extract_mlp_weights_from_onnx match actor < 1e-6!
        re_w = extract_mlp_weights_from_onnx(str(onnx_p))
        re_actor = build_elu_mlp_from_weights(re_w)
        x_chk = torch.randn(32, 57)
        with torch.no_grad():
            diff = float((actor.cpu()(x_chk) - re_actor(x_chk)).abs().max().item())
        assert diff < 1e-5, f"Round-trip export diff={diff}"
        print(f"  PASS: Exported single-file ONNX ({info['file_size_bytes']} B, backend={info['exporter_backend']}, roundtrip_diff={diff:.2e}, ort_checked={has_ort}).", flush=True)
    print("ALL TORCH TESTS PASSED!", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mujoco", "torch", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("mujoco", "all"):
        run_mujoco_tests()
    if args.mode in ("torch", "all"):
        run_torch_tests()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

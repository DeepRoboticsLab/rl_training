#!/usr/bin/env python3
"""Unit tests for patches/nullspace_head_polish.py (#506)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

PATCHES_DIR = Path(__file__).resolve().parent
REPO_ROOT = PATCHES_DIR.parent
sys.path.insert(0, str(PATCHES_DIR))

import mujoco_replay_polish as mrp  # noqa: E402
import nullspace_head_polish as nhp  # noqa: E402
from test_stage2_mujoco import _extract_onnx_weights_pure_np  # noqa: E402

BASE_ONNX = REPO_ROOT / "infra" / "candidates" / "stage3_v2_run6e_G4_round21.onnx"


def main() -> int:
    assert BASE_ONNX.is_file(), BASE_ONNX
    ws = _extract_onnx_weights_pure_np(BASE_ONNX)
    rng = np.random.default_rng(2026)

    print("=== [1/4] forward_penultimate_np matches ONNX Runtime bit-close ===", flush=True)
    x = rng.normal(0.0, 0.35, (64, 57)).astype(np.float32)
    x[:, 5] = -1.0
    h, act_np = nhp.forward_penultimate_np(x, ws)
    sess = ort.InferenceSession(str(BASE_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    act_ort = np.stack([sess.run([out_name], {in_name: x[i:i + 1]})[0][0] for i in range(len(x))])
    err = float(np.max(np.abs(act_np - act_ort)))
    assert h.shape == (64, 128) and err < 1e-5, (h.shape, err)
    print(f"  PASS: max_ort_np_diff={err:.2e}", flush=True)

    print("=== [2/4] exact_pd_torque_policy_np matches robot-order MuJoCo PD torque ===", flush=True)
    B = 32
    q_r = rng.uniform(-0.5, 0.5, (B, 16))
    dq_r = rng.uniform(-5.0, 5.0, (B, 16))
    act_p = rng.uniform(-1.0, 1.0, (B, 16)).astype(np.float32)
    obs_p = np.zeros((B, 57), dtype=np.float32)
    jpos_rl = q_r[:, mrp.ROBOT2POLICY_IDX].astype(np.float32)
    jpos_rl[:, 12:16] = 0.0
    jpos_rl -= mrp.DOF_DEFAULT_POLICY
    obs_p[:, 9:25] = jpos_rl
    obs_p[:, 25:41] = (dq_r[:, mrp.ROBOT2POLICY_IDX] * mrp.DOF_VEL_SCALE).astype(np.float32)
    tmp_r = act_p[:, mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
    gp = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tmp_r)
    gv = np.where(mrp.IS_WHEEL_ROBOT, tmp_r, 0.0)
    tau_ref = (mrp.KP_ROBOT * (gp - q_r) + mrp.KD_ROBOT * (gv - dq_r))[:, mrp.ROBOT2POLICY_IDX]
    tau_got = nhp.exact_pd_torque_policy_np(obs_p, act_p)
    terr = float(np.max(np.abs(tau_got - tau_ref)))
    assert terr < 1e-4, terr
    print(f"  PASS: max_tau_err={terr:.2e} Nm", flush=True)

    print("=== [3/4] solve_nullspace_qp exact global optimality & orthogonal nullspace invariance ===", flush=True)
    # Construct orthogonal anchor (dims 0..63) and shave (dims 64..127) features -> exact zero anchor shift!
    phi_anc = np.zeros((100, 129), dtype=np.float64)
    phi_anc[:, :64] = rng.normal(0.0, 1.0, (100, 64))
    phi_shv = np.zeros((100, 129), dtype=np.float64)
    phi_shv[:, 64:128] = rng.normal(0.0, 1.0, (100, 64))
    tau0 = rng.normal(0.0, 10.0, (100, 16))
    dt_map, stats = nhp.solve_nullspace_qp(phi_anc, np.ones(100), phi_shv, tau0, [4, 5], lam=1.0, reg=1e-9, target_frac=0.80)
    for j, name in ((4, "fr_hipy_joint"), (5, "fr_knee_joint")):
        assert stats["rows"][name]["anchor_rmse"] < 1e-10, stats["rows"][name]
        assert -40.0 < stats["rows"][name]["shave_tau2_pred_delta_pct"] < -15.0, stats["rows"][name]
    print(f"  PASS: orthogonal anchor_rmse={stats['rows']['fr_hipy_joint']['anchor_rmse']:.1e}, shave={stats['rows']['fr_hipy_joint']['shave_tau2_pred_delta_pct']:+.1f}%", flush=True)

    print("=== [4/4] patch_onnx_head_rows preserves size, ORT parity, & bit-exact 0.0 on 14 untouched joints ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "patched.onnx"
        d_map = {4: rng.normal(0.0, 0.01, 129), 5: rng.normal(0.0, 0.01, 129)}
        info = nhp.patch_onnx_head_rows(BASE_ONNX, dst, [4, 5], d_map)
        assert info["size_bytes"] == BASE_ONNX.stat().st_size
        assert info["max_ort_np_diff"] < 1e-5
        assert info["max_untouched_diff"] == 0.0
        assert info["max_target_diff"] > 1e-4
        print(f"  PASS: size={info['size_bytes']}B ort_diff={info['max_ort_np_diff']:.2e} untouched={info['max_untouched_diff']:.1e} target_diff={info['max_target_diff']:.4f}", flush=True)

    print("ALL NULLSPACE HEAD POLISH TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

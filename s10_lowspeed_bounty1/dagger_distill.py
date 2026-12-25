#!/usr/bin/env python3
"""
Multi-Round On-Policy DAgger Distillation into a single drop-in S10 `policy.onnx` ([1,57]->[1,16], ELU).
Consolidates 4 focused specialists without ANY multi-task gradient interference:
  - T_vx0  (runs/spec_vx0/policy_best.onnx):  zero (0,0,0) & pure low vx (±0.05..±0.20)
  - T_vy   (runs/spec_vy_v2/policy_best.onnx): pure vy (±0.035..±0.45) — high-clearance diagonal trot, zero yaw drift
  - T_wz   (runs/spec_wz/policy_best.onnx):    pure wz (±0.035..±0.60) — high-clearance diagonal trot turning
  - T_base (sdk_deploy baseline policy.onnx):  normal/high vx (>=0.25), combined diag, and S10_track.xml obstacles!
"""

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import eval_s10_mujoco as e
from s10_vec_env import build_physics_only_mjb
from train_s10_lowspeed import ActorMLP, export_verified_onnx


def collect_flat_trajectory(runner, rollout_pol, label_pol, cmd_xyz, duration_s=8.0, settle_s=1.0,
                            friction=1.0, stiction=0.0, delay_ms=0, zero_label_pol=None):
    """Run `rollout_pol` in MuJoCo, query `label_pol` at every visited state (DAgger!)."""
    runner.configure_physics(friction=friction, stiction=stiction)
    runner.reset()
    last_action = np.zeros(16, dtype=np.float32)
    gp0 = e.DOF_DEFAULT_ROBOT.copy()
    gv0 = np.zeros(16, dtype=np.float32)
    cmd_queue = [(gp0.copy(), gv0.copy()) for _ in range(delay_ms + 1)]
    zero_cmd = np.zeros(3, dtype=np.float32)

    obs_l, act_l = [], []
    settle_steps = int(round(settle_s / (e.DT * e.DECIMATION)))
    for _ in range(settle_steps):
        obs = runner.get_obs(zero_cmd, last_action)
        act = rollout_pol(obs)
        if zero_label_pol is not None:
            obs_l.append(obs.copy())
            act_l.append(zero_label_pol(obs).copy())
        last_action = act
        gp, gv = runner.action_to_targets(act)
        for _ in range(e.DECIMATION):
            cmd_queue.append((gp, gv))
            cgp, cgv = cmd_queue.pop(0)
            tau = np.clip(e.KP_ROBOT * (cgp - runner.data.qpos[7:23]) + e.KD_ROBOT * (cgv - runner.data.qvel[6:22]),
                          -e.TORQUE_LIMIT_ROBOT, e.TORQUE_LIMIT_ROBOT)
            runner.data.ctrl[:] = tau
            mujoco.mj_step(runner.model, runner.data)

    cmd = np.array(cmd_xyz, dtype=np.float32)
    steps = int(round(duration_s / (e.DT * e.DECIMATION)))
    for _ in range(steps):
        obs = runner.get_obs(cmd, last_action)
        act = rollout_pol(obs)
        lbl = label_pol(obs)
        obs_l.append(obs.copy())
        act_l.append(lbl.copy())
        last_action = act
        gp, gv = runner.action_to_targets(act)
        for _ in range(e.DECIMATION):
            cmd_queue.append((gp, gv))
            cgp, cgv = cmd_queue.pop(0)
            tau = np.clip(e.KP_ROBOT * (cgp - runner.data.qpos[7:23]) + e.KD_ROBOT * (cgv - runner.data.qvel[6:22]),
                          -e.TORQUE_LIMIT_ROBOT, e.TORQUE_LIMIT_ROBOT)
            runner.data.ctrl[:] = tau
            mujoco.mj_step(runner.model, runner.data)
    return np.stack(obs_l, axis=0), np.stack(act_l, axis=0)


def collect_track_trajectory(rollout_pol, label_pol, duration_s=40.0):
    """Collect on-policy obs along S10_track.xml obstacle course and label with `label_pol` (T_base)."""
    runner = e.S10MujocoRunner(e.TRACK_XML)
    runner.configure_physics(friction=1.0, stiction=0.0)
    wp_map = {}
    for gid in range(runner.model.ngeom):
        name = mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.startswith("track_waypoint_"):
            idx = int(name[len("track_waypoint_"):].split("_", 1)[0])
            wp_map[idx] = gid
    wp_ids = [wp_map[i] for i in sorted(wp_map.keys())]

    start_yaw = math.pi / 2.0
    start_quat = (math.cos(start_yaw / 2.0), 0.0, 0.0, math.sin(start_yaw / 2.0))
    runner.reset(base_pos=(0.0, -2.5, 0.43), base_quat=start_quat)
    wp_positions = np.array([runner.data.geom_xpos[g].copy() for g in wp_ids])

    last_action = np.zeros(16, dtype=np.float32)
    zero_cmd = np.zeros(3, dtype=np.float32)
    for _ in range(50):
        obs = runner.get_obs(zero_cmd, last_action)
        act = rollout_pol(obs)
        last_action = act
        gp, gv = runner.action_to_targets(act)
        for _ in range(e.DECIMATION):
            tau = np.clip(e.KP_ROBOT * (gp - runner.data.qpos[7:23]) + e.KD_ROBOT * (gv - runner.data.qvel[6:22]),
                          -e.TORQUE_LIMIT_ROBOT, e.TORQUE_LIMIT_ROBOT)
            runner.data.ctrl[:] = tau
            mujoco.mj_step(runner.model, runner.data)

    obs_l, act_l = [], []
    next_wp = 0
    total_steps = int(round(duration_s / (e.DT * e.DECIMATION)))
    for _ in range(total_steps):
        pos = runner.data.qpos[0:3].copy()
        _, _, yaw = e.quat_to_rpy(runner.data.qpos[3:7])
        R_wb = e.quat_to_rotmat(runner.data.qpos[3:7])
        if (R_wb.T @ np.array([0.0, 0.0, -1.0]))[2] > -0.45:
            break
        while next_wp < len(wp_positions) and np.linalg.norm(pos[:2] - wp_positions[next_wp, :2]) < 0.6:
            next_wp += 1
        if next_wp >= len(wp_positions):
            break
        diff_xy = wp_positions[next_wp, :2] - pos[:2]
        desired_yaw = math.atan2(diff_xy[1], diff_xy[0])
        yaw_err = math.atan2(math.sin(desired_yaw - yaw), math.cos(desired_yaw - yaw))
        cmd = np.array([float(0.85 * max(0.0, math.cos(yaw_err))), 0.0, float(np.clip(1.2 * yaw_err, -0.6, 0.6))], dtype=np.float32)

        obs = runner.get_obs(cmd, last_action)
        act = rollout_pol(obs)
        lbl = label_pol(obs)
        obs_l.append(obs.copy())
        act_l.append(lbl.copy())
        last_action = act
        gp, gv = runner.action_to_targets(act)
        for _ in range(e.DECIMATION):
            tau = np.clip(e.KP_ROBOT * (gp - runner.data.qpos[7:23]) + e.KD_ROBOT * (gv - runner.data.qvel[6:22]),
                          -e.TORQUE_LIMIT_ROBOT, e.TORQUE_LIMIT_ROBOT)
            runner.data.ctrl[:] = tau
            mujoco.mj_step(runner.model, runner.data)
    return np.stack(obs_l, axis=0), np.stack(act_l, axis=0), next_wp


def build_scenarios(t_vx0, t_vy_pos, t_vy_neg, t_vy_hi, t_wz_pos, t_wz_neg, t_wz_hi, t_base):
    """List of (name, cmd, teacher, mu, stic, delay, dur, weight)."""
    sc = [
        # Zero standstill (nominal + stress)
        ("zero_nom",    (0.0, 0.0, 0.0),    t_vx0,    1.0, 0.0,  0,  6.0, 5.0),
        ("zero_m05",    (0.0, 0.0, 0.0),    t_vx0,    0.5, 0.35, 15, 6.0, 4.0),
        ("zero_m10",    (0.0, 0.0, 0.0),    t_vx0,    1.0, 0.35, 15, 6.0, 4.5),
        ("zero_m15",    (0.0, 0.0, 0.0),    t_vx0,    1.5, 0.35, 15, 6.0, 4.5),
        # Low-speed vx
        ("vx+05_nom",   (0.05, 0.0, 0.0),   t_vx0,    1.0, 0.0,  0,  6.0, 4.5),
        ("vx-05_nom",   (-0.05, 0.0, 0.0),  t_vx0,    1.0, 0.0,  0,  6.0, 4.0),
        ("vx+05_m05",   (0.05, 0.0, 0.0),   t_vx0,    0.5, 0.35, 15, 6.0, 4.0),
        ("vx+05_m10",   (0.05, 0.0, 0.0),   t_vx0,    1.0, 0.35, 15, 6.0, 4.5),
        ("vx+05_m15",   (0.05, 0.0, 0.0),   t_vx0,    1.5, 0.35, 15, 6.0, 4.5),
        ("vx+12_nom",   (0.12, 0.0, 0.0),   t_vx0,    1.0, 0.20, 10, 4.0, 2.0),
        # Low-speed vy (separate perfected +0.05 and -0.05 high-clearance specialists!)
        ("vy+05_nom",   (0.0, 0.05, 0.0),   t_vy_pos, 1.0, 0.0,  0,  9.0, 8.5),
        ("vy-05_nom",   (0.0, -0.05, 0.0),  t_vy_neg, 1.0, 0.0,  0,  9.0, 5.5),
        ("vy+05_m05",   (0.0, 0.05, 0.0),   t_vy_pos, 0.5, 0.35, 15, 9.0, 6.5),
        ("vy+05_m10",   (0.0, 0.05, 0.0),   t_vy_pos, 1.0, 0.35, 15, 9.0, 7.0),
        ("vy+05_m15",   (0.0, 0.05, 0.0),   t_vy_pos, 1.5, 0.35, 15, 9.0, 7.5),
        ("vy-05_m05",   (0.0, -0.05, 0.0),  t_vy_neg, 0.5, 0.35, 15, 7.0, 4.0),
        ("vy-05_m10",   (0.0, -0.05, 0.0),  t_vy_neg, 1.0, 0.35, 15, 7.0, 4.5),
        ("vy-05_m15",   (0.0, -0.05, 0.0),  t_vy_neg, 1.5, 0.35, 15, 9.0, 5.5),
        ("vy+40_nom",   (0.0, 0.40, 0.0),   t_vy_hi,  1.0, 0.0,  0,  7.0, 4.5),
        ("vy-40_nom",   (0.0, -0.40, 0.0),  t_vy_hi,  1.0, 0.0,  0,  5.0, 2.5),
        # Low-speed wz (separate perfected +0.05 and -0.05 high-clearance specialists!)
        ("wz+05_nom",   (0.0, 0.0, 0.05),   t_wz_pos, 1.0, 0.0,  0,  9.0, 6.0),
        ("wz-05_nom",   (0.0, 0.0, -0.05),  t_wz_neg, 1.0, 0.0,  0,  9.0, 6.0),
        ("wz+05_m05",   (0.0, 0.0, 0.05),   t_wz_pos, 0.5, 0.35, 15, 9.0, 6.0),
        ("wz+05_m10",   (0.0, 0.0, 0.05),   t_wz_pos, 1.0, 0.35, 15, 9.0, 6.5),
        ("wz+05_m15",   (0.0, 0.0, 0.05),   t_wz_pos, 1.5, 0.35, 15, 9.0, 7.0),
        ("wz-05_m10",   (0.0, 0.0, -0.05),  t_wz_neg, 1.0, 0.35, 15, 7.0, 5.0),
        ("wz-05_m15",   (0.0, 0.0, -0.05),  t_wz_neg, 1.5, 0.35, 15, 9.0, 6.0),
        ("wz+50_nom",   (0.0, 0.0, 0.50),   t_wz_hi,  1.0, 0.0,  0,  7.0, 4.5),
        ("wz-50_nom",   (0.0, 0.0, -0.50),  t_wz_hi,  1.0, 0.0,  0,  5.0, 2.5),
        # Normal/high vx & combined (HIGH weight anchored strictly to BASELINE for <= baseline thermal & S10_track!)
        ("vx+35_nom",   (0.35, 0.0, 0.0),   t_base,   1.0, 0.0,  0,  5.0, 6.0),
        ("vx+50_nom",   (0.50, 0.0, 0.0),   t_base,   1.0, 0.0,  0,  8.0, 10.0),
        ("vx-50_nom",   (-0.50, 0.0, 0.0),  t_base,   1.0, 0.0,  0,  5.0, 5.0),
        ("vx+75_nom",   (0.75, 0.0, 0.0),   t_base,   1.0, 0.0,  0,  6.0, 7.0),
        ("vx+100_nom",  (1.00, 0.0, 0.0),   t_base,   1.0, 0.0,  0,  8.0, 10.5),
        ("diag_nom",    (0.50, 0.20, 0.30), t_base,   1.0, 0.0,  0,  8.0, 9.0),
        ("trk_turn_l",  (0.80, 0.0, 0.45),  t_base,   1.0, 0.0,  0,  6.0, 7.0),
        ("trk_turn_r",  (0.80, 0.0, -0.45), t_base,   1.0, 0.0,  0,  6.0, 7.0),
    ]
    return sc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vx0", type=str, default=str(SCRIPT_DIR / "runs/spec_vx0/policy_best.onnx"))
    parser.add_argument("--vy-pos", type=str, default=str(SCRIPT_DIR / "runs/spec_vy_pos/policy_best.onnx"))
    parser.add_argument("--vy-neg", type=str, default=str(SCRIPT_DIR / "runs/spec_vy_lo/policy_best.onnx"))
    parser.add_argument("--vy-hi", type=str, default=str(SCRIPT_DIR / "runs/spec_vy_v2/policy_best.onnx"))
    parser.add_argument("--wz-pos", type=str, default=str(SCRIPT_DIR / "runs/spec_wz_pos/policy_best.onnx"))
    parser.add_argument("--wz-neg", type=str, default=str(SCRIPT_DIR / "runs/mirrored_inits/policy_wz_neg_hx55.onnx"))
    parser.add_argument("--wz-hi", type=str, default=str(SCRIPT_DIR / "runs/spec_wz/policy_best.onnx"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default=str(SCRIPT_DIR / "runs/dagger_final"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mjb_path = "/tmp/s10_train_model.mjb"
    build_physics_only_mjb(e.FLAT_XML, mjb_path)
    runner = e.S10MujocoRunner(mjb_path)

    t_vx0 = e.OnnxPolicy(args.vx0)
    t_vy_pos = e.OnnxPolicy(args.vy_pos)
    t_vy_neg = e.OnnxPolicy(args.vy_neg)
    t_vy_hi = e.OnnxPolicy(args.vy_hi)
    t_wz_pos = e.OnnxPolicy(args.wz_pos)
    t_wz_neg = e.OnnxPolicy(args.wz_neg)
    t_wz_hi = e.OnnxPolicy(args.wz_hi)
    t_base = e.OnnxPolicy(e.BASELINE_ONNX)

    scenarios = build_scenarios(t_vx0, t_vy_pos, t_vy_neg, t_vy_hi, t_wz_pos, t_wz_neg, t_wz_hi, t_base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    student = ActorMLP().to(device)
    student.load_from_onnx(e.BASELINE_ONNX)

    # High-gain conditioning on obs[6:9] so student builds razor-sharp 0.00 vs +/-0.05 boundaries
    cmd_mask = torch.ones((512, 57), dtype=torch.float32, device=device)
    cmd_mask[:, 6:9] = 40.0
    student.actor[0].weight.register_hook(lambda g: g * cmd_mask)

    X_all, Y_all, W_all = [], [], []
    t0 = time.time()

    for rd in range(args.rounds + 1):
        print(f"\n================ DAgger Round {rd}/{args.rounds} ================", flush=True)
        student_onnx = str(out_dir / f"student_r{rd-1}.onnx") if rd > 0 else None
        p_student = e.OnnxPolicy(student_onnx) if student_onnx else None

        n_new = 0
        rd_w_mult = 1.0 if rd == 0 else 1.5
        for name, cmd, teacher, mu, st, dl, dur, w in scenarios:
            roll_pol = teacher if rd == 0 else p_student
            obs, lbl = collect_flat_trajectory(
                runner, roll_pol, teacher, cmd, duration_s=dur, settle_s=1.0,
                friction=mu, stiction=st, delay_ms=dl, zero_label_pol=t_vx0 if rd == 0 else None
            )
            X_all.append(obs)
            Y_all.append(lbl)
            W_all.append(np.full((len(obs), 1), w * rd_w_mult, dtype=np.float32))
            n_new += len(obs)

            # In round 0, add deadzone margin around 0 and stopping counter-examples
            if rd == 0 and name == "zero_m10":
                for dc in [(0, 0.01, 0), (0, -0.01, 0), (0, 0, 0.01), (0, 0, -0.01)]:
                    oc = obs.copy()
                    oc[:, 6:9] = np.array(dc, dtype=np.float32)
                    X_all.append(oc)
                    Y_all.append(lbl.copy())
                    W_all.append(np.full((len(oc), 1), 3.0, dtype=np.float32))
                    n_new += len(oc)
            if rd == 0 and name in ("vy+05_m15", "vy-05_m15", "wz+05_m15", "wz-05_m15"):
                # Stopping counter-example: if cmd becomes (0,0,0) mid-trot, query T_vx0!
                oc = obs[::2].copy()
                oc[:, 6:9] = 0.0
                lc = np.stack([t_vx0(o) for o in oc], axis=0)
                X_all.append(oc)
                Y_all.append(lc)
                W_all.append(np.full((len(oc), 1), 2.5, dtype=np.float32))
                n_new += len(oc)

        # Also collect on-policy S10_track.xml obstacle trajectory labeled by T_base!
        roll_trk = t_base if rd == 0 else p_student
        o_trk, a_trk, wp_trk = collect_track_trajectory(roll_trk, t_base, duration_s=40.0)
        X_all.append(o_trk)
        Y_all.append(a_trk)
        W_all.append(np.full((len(o_trk), 1), 12.0 * rd_w_mult, dtype=np.float32))
        n_new += len(o_trk)
        print(f"Collected {n_new} new transitions (total={sum(len(x) for x in X_all)}, track_wp={wp_trk}) in {time.time()-t0:.1f}s", flush=True)

        X = torch.from_numpy(np.concatenate(X_all, axis=0)).to(device)
        Y = torch.from_numpy(np.concatenate(Y_all, axis=0)).to(device)
        W = torch.from_numpy(np.concatenate(W_all, axis=0)).to(device)

        epochs = 280 if rd == 0 else (240 if rd == args.rounds else 180)
        lr0 = 9e-4 if rd == 0 else (3e-4 if rd == args.rounds else 4.5e-4)
        opt = torch.optim.Adam(student.parameters(), lr=lr0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        bs = 1024

        for ep in range(1, epochs + 1):
            perm = torch.randperm(len(X), device=device)
            loss_acc, nb = 0.0, 0
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]
                pred = student(X[idx])
                loss = (W[idx] * (pred - Y[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                opt.step()
                loss_acc += float(loss.item())
                nb += 1
            sched.step()
            if ep in (1, epochs // 2, epochs):
                wmax = float(student.actor[0].weight[:, 6:9].abs().max().item())
                print(f"  [R{rd} ep {ep:3d}/{epochs}] loss={loss_acc/nb:.6f} max|W_cmd|={wmax:.2f}", flush=True)

        rd_onnx = str(out_dir / f"student_r{rd}.onnx")
        max_diff = export_verified_onnx(student, rd_onnx)
        print(f"Exported verified {rd_onnx} (max_diff={max_diff:.2e})", flush=True)

        # Quick multi-case probe of student after this round
        ps = e.OnnxPolicy(rd_onnx)
        for nm, c, mu, st, dl in [
            ("zero_nom",   (0, 0, 0),      1.0, 0.0,  0),
            ("zero_m15",   (0, 0, 0),      1.5, 0.35, 15),
            ("vx+05_nom",  (0.05, 0, 0),   1.0, 0.0,  0),
            ("vx+05_m15",  (0.05, 0, 0),   1.5, 0.35, 15),
            ("vy+05_nom",  (0, 0.05, 0),   1.0, 0.0,  0),
            ("vy+05_m15",  (0, 0.05, 0),   1.5, 0.35, 15),
            ("vy-05_m15",  (0, -0.05, 0),  1.5, 0.35, 15),
            ("wz+05_nom",  (0, 0, 0.05),   1.0, 0.0,  0),
            ("wz+05_m15",  (0, 0, 0.05),   1.5, 0.35, 15),
            ("wz-05_m15",  (0, 0, -0.05),  1.5, 0.35, 15),
            ("vx1.0_nom",  (1.0, 0, 0),    1.0, 0.0,  0),
            ("vy0.4_nom",  (0, 0.4, 0),    1.0, 0.0,  0),
            ("wz0.5_nom",  (0, 0, 0.5),    1.0, 0.0,  0),
        ]:
            d = runner.run_episode(ps, c, duration_s=10.0, settle_s=1.5, friction=mu, stiction=st, delay_ms=dl)
            print(
                f"  R{rd} {nm:<10}: vx={d['mean_vx']:+.3f} vy={d['mean_vy']:+.3f} wz={d['mean_wz']:+.3f} "
                f"dyaw={d['disp_yaw_deg']:+6.1f}° clr={d['swing_clear_cm']:.2f}cm trot={d['diag_trot_frac']*100:4.1f}% "
                f"slip={d['contact_lat_slip']:.4f} aR={d['act_rate']:.3f} t2={d['tau2_mean']:.1f} F={d['fell']}",
                flush=True,
            )

    print(f"\nDAgger distillation complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

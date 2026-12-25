#!/usr/bin/env python3
"""
Warm-start Multi-Process MuJoCo + GPU PPO fine-tuning for DEEP Robotics S10 Bounty #1.
Uses torch-free `spawn` MuJoCo workers (`s10_vec_env.py`) + RTX 5060 GPU PPO.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_s10_mujoco import (
    BASELINE_ONNX,
    DECIMATION,
    DT,
    FLAT_XML,
    OnnxPolicy,
    S10MujocoRunner,
)
from s10_vec_env import CRITIC_DIM, VecS10Env


class ActorMLP(nn.Module):
    """Exact architecture matching S10 baseline policy.onnx: 57->512->256->128->16 (ELU)."""
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(57, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def load_from_onnx(self, onnx_path: str):
        model = onnx.load(onnx_path)
        inits = {init.name: onnx.numpy_helper.to_array(init) for init in model.graph.initializer}
        sd = self.state_dict()
        for k in sd.keys():
            assert k in inits, f"Missing weight {k} in {onnx_path}"
            sd[k] = torch.from_numpy(inits[k].copy())
        self.load_state_dict(sd)


class ActorCritic(nn.Module):
    def __init__(self, init_std: float = 0.22):
        super().__init__()
        self.actor_net = ActorMLP()
        self.log_std = nn.Parameter(torch.full((16,), math.log(init_std), dtype=torch.float32))
        self.critic = nn.Sequential(
            nn.Linear(CRITIC_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def get_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_net(obs)

    def get_value(self, c_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(c_obs).squeeze(-1)

    def act(self, obs: torch.Tensor, c_obs: torch.Tensor, std_override: float | None = None):
        mu = self.actor_net(obs)
        if std_override is not None:
            std = torch.full_like(mu, std_override)
        else:
            std = torch.exp(torch.clamp(self.log_std, math.log(0.04), math.log(0.45))).expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        val = self.critic(c_obs).squeeze(-1)
        return action, logp, val, mu

    def evaluate(self, obs: torch.Tensor, c_obs: torch.Tensor, actions: torch.Tensor):
        mu = self.actor_net(obs)
        std = torch.exp(torch.clamp(self.log_std, math.log(0.04), math.log(0.45))).expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(actions).sum(-1)
        ent = dist.entropy().sum(-1)
        val = self.critic(c_obs).squeeze(-1)
        return logp, ent, val, mu


def export_verified_onnx(actor_net: ActorMLP, out_path: str):
    """Export ActorMLP to ONNX compatible with onnxruntime 1.22.0 (opset 13, IR <= 9) and verify bit-exact."""
    actor_cpu = ActorMLP()
    actor_cpu.load_state_dict({k: v.detach().cpu() for k, v in actor_net.state_dict().items()})
    actor_cpu.eval()
    dummy = torch.zeros(1, 57, dtype=torch.float32)

    torch.onnx.export(
        actor_cpu,
        dummy,
        out_path,
        input_names=["obs"],
        output_names=["actions"],
        opset_version=13,
        do_constant_folding=True,
    )
    m = onnx.load(out_path)
    if m.ir_version > 9:
        m.ir_version = 9
        onnx.save(m, out_path)
    onnx.checker.check_model(m)

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    test_x = np.random.randn(1, 57).astype(np.float32)
    with torch.no_grad():
        pt_y = actor_cpu(torch.from_numpy(test_x)).numpy()
    ort_y = sess.run(["actions"], {"obs": test_x})[0]
    max_diff = float(np.max(np.abs(pt_y - ort_y)))
    assert max_diff < 1e-4, f"ONNX mismatch: {max_diff}"
    return max_diff


def quick_eval_checkpoint(onnx_path: str, runner: S10MujocoRunner, mode: str = "all"):
    policy = OnnxPolicy(onnx_path)
    if mode in ("vy", "vy_lo", "vy_pos"):
        cases = [
            ("vy+05_m05", (0.0, 0.05, 0.0),  0.5, 0.35, 15),
            ("vy+05_m10", (0.0, 0.05, 0.0),  1.0, 0.35, 15),
            ("vy+05_m15", (0.0, 0.05, 0.0),  1.5, 0.35, 15),
            ("vy+05_nom", (0.0, 0.05, 0.0),  1.0, 0.0,  0),
        ]
        if mode != "vy_pos":
            cases.extend([
                ("vy-05_m15", (0.0, -0.05, 0.0), 1.5, 0.35, 15),
                ("vy-05_nom", (0.0, -0.05, 0.0), 1.0, 0.0,  0),
            ])
        res = {n: runner.run_episode(policy, c, duration_s=8.0, settle_s=1.0, friction=mu, stiction=st, delay_ms=dl) for n, c, mu, st, dl in cases}
        score = 0.0
        for n, c, *_ in cases:
            r = res[n]
            tgt = c[1]
            score -= 70.0 * abs(r["mean_vy"] - tgt) + 25.0 * abs(r["mean_vx"]) + 1.5 * abs(r["disp_yaw_deg"])
            score += 2.5 * min(r["swing_clear_cm"], 4.2) - 25.0 * r["contact_lat_slip"] + 3.0 * r["diag_trot_frac"]
            score -= 0.12 * r["tau2_mean"]
            if r["swing_clear_cm"] < 2.5 or r["diag_trot_frac"] < 0.20:
                score -= 15.0
            if r["fell"]:
                score -= 100.0
        a, b, c_, e_ = res["vy+05_m05"], res["vy+05_m10"], res["vy+05_m15"], res["vy+05_nom"]
        summary = (
            f"VY score={score:+.2f} | "
            f"m05({a['mean_vy']:+.3f},vx={a['mean_vx']:+.3f},y={a['disp_yaw_deg']:+.1f}°,clr={a['swing_clear_cm']:.2f},tr={a['diag_trot_frac']*100:.0f}%,t2={a['tau2_mean']:.1f}) | "
            f"m10({b['mean_vy']:+.3f},y={b['disp_yaw_deg']:+.1f}°,clr={b['swing_clear_cm']:.2f},tr={b['diag_trot_frac']*100:.0f}%,t2={b['tau2_mean']:.1f}) | "
            f"m15({c_['mean_vy']:+.3f},y={c_['disp_yaw_deg']:+.1f}°,clr={c_['swing_clear_cm']:.2f},tr={c_['diag_trot_frac']*100:.0f}%,sl={c_['contact_lat_slip']:.4f},t2={c_['tau2_mean']:.1f}) | "
            f"nom({e_['mean_vy']:+.3f},y={e_['disp_yaw_deg']:+.1f}°,clr={e_['swing_clear_cm']:.2f},t2={e_['tau2_mean']:.1f})"
        )
        return score, summary, res
    if mode in ("wz", "wz_lo", "wz_pos"):
        cases = [
            ("wz+05_m05", (0.0, 0.0, 0.05),  0.5, 0.35, 15),
            ("wz+05_m10", (0.0, 0.0, 0.05),  1.0, 0.35, 15),
            ("wz+05_m15", (0.0, 0.0, 0.05),  1.5, 0.35, 15),
            ("wz+05_nom", (0.0, 0.0, 0.05),  1.0, 0.0,  0),
        ]
        if mode != "wz_pos":
            cases.extend([
                ("wz-05_m15", (0.0, 0.0, -0.05), 1.5, 0.35, 15),
                ("wz-05_nom", (0.0, 0.0, -0.05), 1.0, 0.0,  0),
            ])
        res = {n: runner.run_episode(policy, c, duration_s=8.0, settle_s=1.0, friction=mu, stiction=st, delay_ms=dl) for n, c, mu, st, dl in cases}
        score = 0.0
        for n, c, *_ in cases:
            r = res[n]
            tgt = c[2]
            score -= 70.0 * abs(r["mean_wz"] - tgt) + 25.0 * abs(r["mean_vx"]) + 25.0 * abs(r["mean_vy"])
            score += 2.5 * min(r["swing_clear_cm"], 4.2) - 25.0 * r["contact_lat_slip"] + 3.0 * r["diag_trot_frac"]
            score -= 0.12 * r["tau2_mean"]
            if r["swing_clear_cm"] < 2.5 or r["diag_trot_frac"] < 0.20:
                score -= 15.0
            if r["fell"]:
                score -= 100.0
        a, b, c_, e_ = res["wz+05_m05"], res["wz+05_m10"], res["wz+05_m15"], res["wz+05_nom"]
        summary = (
            f"WZ score={score:+.2f} | "
            f"m05({a['mean_wz']:+.3f},clr={a['swing_clear_cm']:.2f},tr={a['diag_trot_frac']*100:.0f}%,t2={a['tau2_mean']:.1f}) | "
            f"m10({b['mean_wz']:+.3f},clr={b['swing_clear_cm']:.2f},tr={b['diag_trot_frac']*100:.0f}%,t2={b['tau2_mean']:.1f}) | "
            f"m15({c_['mean_wz']:+.3f},clr={c_['swing_clear_cm']:.2f},tr={c_['diag_trot_frac']*100:.0f}%,sl={c_['contact_lat_slip']:.4f},t2={c_['tau2_mean']:.1f}) | "
            f"nom({e_['mean_wz']:+.3f},clr={e_['swing_clear_cm']:.2f},t2={e_['tau2_mean']:.1f})"
        )
        return score, summary, res
    if mode == "vx0":
        cases = [
            ("zero_nom",  (0.0, 0.0, 0.0),   1.0, 0.0,  0),
            ("zero_s",    (0.0, 0.0, 0.0),   1.0, 0.35, 15),
            ("vx+05_nom", (0.05, 0.0, 0.0),  1.0, 0.0,  0),
            ("vx+05_s",   (0.05, 0.0, 0.0),  1.0, 0.35, 15),
            ("vx-05_nom", (-0.05, 0.0, 0.0), 1.0, 0.0,  0),
            ("vx-05_s",   (-0.05, 0.0, 0.0), 1.0, 0.35, 15),
        ]
        res = {n: runner.run_episode(policy, c, duration_s=8.0, settle_s=1.0, friction=mu, stiction=st, delay_ms=dl) for n, c, mu, st, dl in cases}
        score = 0.0
        for n, c, *_ in cases:
            r = res[n]
            score -= 60.0 * abs(r["mean_vx"] - c[0]) + 25.0 * abs(r["mean_vy"]) + 0.8 * abs(r["disp_yaw_deg"]) + 0.6 * r["rp_rms_deg"] + 15.0 * r["air_duty"] + 0.15 * r["tau2_mean"]
            if r["fell"]:
                score -= 100.0
        z0, zs, p0, ps, m0 = res["zero_nom"], res["zero_s"], res["vx+05_nom"], res["vx+05_s"], res["vx-05_nom"]
        summary = (
            f"VX0 score={score:+.2f} | "
            f"z0({z0['mean_vx']:+.3f},y={z0['disp_yaw_deg']:+.1f}°,rp={z0['rp_rms_deg']:.1f}°,t2={z0['tau2_mean']:.1f}) | "
            f"zs({zs['mean_vx']:+.3f},t2={zs['tau2_mean']:.1f}) | "
            f"vx+0({p0['mean_vx']:+.3f},y={p0['disp_yaw_deg']:+.1f}°,t2={p0['tau2_mean']:.1f}) | "
            f"vx+s({ps['mean_vx']:+.3f},t2={ps['tau2_mean']:.1f}) | "
            f"vx-0({m0['mean_vx']:+.3f},t2={m0['tau2_mean']:.1f})"
        )
        return score, summary, res
    cases = [
        ("zero",       (0.0, 0.0, 0.0),   1.0, 0.35, 15),
        ("vx0.05_s",   (0.05, 0.0, 0.0),  1.0, 0.35, 15),
        ("vy0.05_m15", (0.0, 0.05, 0.0),  1.5, 0.35, 15),
        ("vy-05_m15",  (0.0, -0.05, 0.0), 1.5, 0.35, 15),
        ("wz0.05_m15", (0.0, 0.0, 0.05),  1.5, 0.35, 15),
        ("wz-05_m15",  (0.0, 0.0, -0.05), 1.5, 0.35, 15),
        ("vx1.0",      (1.0, 0.0, 0.0),   1.0, 0.0,  0),
        ("vy0.4",      (0.0, 0.4, 0.0),   1.0, 0.0,  0),
    ]
    res = {}
    for name, cmd, mu, st, dly in cases:
        res[name] = runner.run_episode(policy, cmd, duration_s=8.0, settle_s=1.0, friction=mu, stiction=st, delay_ms=dly)

    z = res["zero"]
    vx = res["vx0.05_s"]
    vy = res["vy0.05_m15"]
    vyn = res["vy-05_m15"]
    wz = res["wz0.05_m15"]
    wzn = res["wz-05_m15"]
    v1 = res["vx1.0"]
    v4 = res["vy0.4"]

    fell_any = any(r["fell"] for r in res.values())
    score = 0.0
    score -= 25.0 * abs(z["mean_vx"]) + 25.0 * abs(z["mean_vy"]) + 25.0 * abs(z["mean_wz"]) + 12.0 * z["air_duty"]
    score -= 35.0 * abs(vx["mean_vx"] - 0.05) + 15.0 * abs(vx["mean_vy"]) + 10.0 * abs(vx["mean_wz"])
    for r_y, tgt in [(vy, 0.05), (vyn, -0.05)]:
        score -= 40.0 * abs(r_y["mean_vy"] - tgt) + 15.0 * abs(r_y["mean_vx"]) + 0.7 * abs(r_y["disp_yaw_deg"])
        score += 1.2 * min(r_y["swing_clear_cm"], 4.5) - 25.0 * r_y["contact_lat_slip"] + 2.5 * r_y["diag_trot_frac"]
        if r_y["swing_clear_cm"] < 2.2 or r_y["diag_trot_frac"] < 0.15:
            score -= 12.0
    for r_w, tgt in [(wz, 0.05), (wzn, -0.05)]:
        score -= 40.0 * abs(r_w["mean_wz"] - tgt) + 15.0 * abs(r_w["mean_vx"]) + 15.0 * abs(r_w["mean_vy"])
        score += 1.0 * min(r_w["swing_clear_cm"], 4.5) - 20.0 * r_w["contact_lat_slip"] + 2.0 * r_w["diag_trot_frac"]
        if r_w["swing_clear_cm"] < 2.0 or r_w["diag_trot_frac"] < 0.15:
            score -= 12.0
    score -= 5.0 * abs(v1["mean_vx"] - 1.0) + 4.0 * abs(v4["mean_vy"] - 0.4)
    score -= 0.05 * (z["tau2_mean"] + vx["tau2_mean"] + vy["tau2_mean"] + wz["tau2_mean"])
    if fell_any:
        score -= 100.0

    summary = (
        f"EVAL score={score:+.2f} | "
        f"z({z['mean_vx']:+.3f},t2={z['tau2_mean']:.1f}) | "
        f"vx05({vx['mean_vx']:+.3f},t2={vx['tau2_mean']:.1f}) | "
        f"vy+({vy['mean_vy']:+.3f},yaw={vy['disp_yaw_deg']:+.1f}°,clr={vy['swing_clear_cm']:.1f},tr={vy['diag_trot_frac']*100:.0f}%,t2={vy['tau2_mean']:.1f}) | "
        f"vy-({vyn['mean_vy']:+.3f},yaw={vyn['disp_yaw_deg']:+.1f}°,clr={vyn['swing_clear_cm']:.1f},tr={vyn['diag_trot_frac']*100:.0f}%) | "
        f"wz+({wz['mean_wz']:+.3f},clr={wz['swing_clear_cm']:.1f},tr={wz['diag_trot_frac']*100:.0f}%,t2={wz['tau2_mean']:.1f}) | "
        f"wz-({wzn['mean_wz']:+.3f},clr={wzn['swing_clear_cm']:.1f},tr={wzn['diag_trot_frac']*100:.0f}%) | "
        f"vx1={v1['mean_vx']:+.2f} vy4={v4['mean_vy']:+.2f}"
    )
    return score, summary, res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=450)
    parser.add_argument("--warmup-iters", type=int, default=15)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--envs-per-worker", type=int, default=8)
    parser.add_argument("--steps-per-iter", type=int, default=48)
    parser.add_argument("--lr-actor", type=float, default=1.5e-4)
    parser.add_argument("--lr-critic", type=float, default=8.0e-4)
    parser.add_argument("--bc-weight", type=float, default=0.08)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--init-std", type=float, default=0.22)
    parser.add_argument("--mode", type=str, default="all", choices=["all", "vy", "wz", "vx0", "vy_lo", "wz_lo", "vy_pos", "wz_pos"])
    parser.add_argument("--tau-w", type=float, default=0.0022)
    parser.add_argument("--tau-w-low", type=float, default=0.0035)
    parser.add_argument("--cmd-grad-boost", type=float, default=4.0)
    parser.add_argument("--reset-std", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=30)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--run-dir", type=str, default=str(SCRIPT_DIR / "runs/run1"))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vec_env = VecS10Env(
        FLAT_XML,
        num_workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        seed=303,
        reward_cfg={"tau_w": args.tau_w, "tau_w_low": args.tau_w_low, "mode": args.mode},
    )
    num_envs = vec_env.num_envs
    T = args.steps_per_iter
    print(f"Training on device={device}, workers={args.workers}x{args.envs_per_worker}={num_envs} envs, steps/iter={T}", flush=True)

    # Single reusable lightweight eval runner (loaded from 811 KB MJB, never reloads visual STL!)
    eval_runner = S10MujocoRunner("/tmp/s10_train_model.mjb")

    ac = ActorCritic(init_std=args.init_std).to(device)
    ac.actor_net.load_from_onnx(BASELINE_ONNX)

    baseline_actor = ActorMLP().to(device)
    baseline_actor.load_from_onnx(BASELINE_ONNX)
    baseline_actor.eval()
    for p in baseline_actor.parameters():
        p.requires_grad_(False)

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        # Load actor_net (and log_std unless reset); load critic only if input dim matches
        sd_cur = ac.state_dict()
        sd_load = {k: v for k, v in ckpt["model"].items() if k in sd_cur and v.shape == sd_cur[k].shape}
        ac.load_state_dict(sd_load, strict=False)
        if args.reset_std:
            with torch.no_grad():
                ac.log_std.fill_(math.log(args.init_std))
        print(f"Resumed {len(sd_load)}/{len(sd_cur)} tensors from {args.resume} (reset_std={args.reset_std})", flush=True)
    else:
        test_x = np.random.randn(1, 57).astype(np.float32)
        b_ort = OnnxPolicy(BASELINE_ONNX)(test_x)
        with torch.no_grad():
            b_pt = ac.actor_net(torch.from_numpy(test_x).to(device)).cpu().numpy().reshape(16)
        print(f"Warm-start exact weight verification max_diff = {np.max(np.abs(b_ort - b_pt)):.2e}", flush=True)

    # Boost gradient conditioning on the 3 command input columns (obs[6:9]) so MLP cleanly separates 0.00 vs +/-0.05
    if args.cmd_grad_boost != 1.0:
        cmd_mask = torch.ones((512, 57), dtype=torch.float32, device=device)
        cmd_mask[:, 6:9] = args.cmd_grad_boost
        ac.actor_net.actor[0].weight.register_hook(lambda g: g * cmd_mask)

    opt_actor = torch.optim.Adam([
        {"params": ac.actor_net.parameters(), "lr": args.lr_actor},
        {"params": [ac.log_std], "lr": args.lr_actor * 2.0},
    ])
    opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=args.lr_critic)

    obs_buf = torch.zeros((T, num_envs, 57), dtype=torch.float32, device=device)
    cobs_buf = torch.zeros((T, num_envs, CRITIC_DIM), dtype=torch.float32, device=device)
    act_buf = torch.zeros((T, num_envs, 16), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((T, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((T, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((T, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((T, num_envs), dtype=torch.float32, device=device)
    trunc_buf = torch.zeros((T, num_envs), dtype=torch.float32, device=device)

    obs_np, cobs_np = vec_env.reset()
    gamma = 0.99
    lam = 0.95
    clip_eps = 0.2
    best_score = -1e9
    t_start = time.time()

    try:
        for it in range(1, args.iters + 1):
            t_it = time.time()
            is_warmup = it <= args.warmup_iters
            std_ov = 0.12 if is_warmup else None

            tau2_acc, fell_acc, air_acc, slip_acc = 0.0, 0.0, 0.0, 0.0

            with torch.no_grad():
                for t in range(T):
                    obs_t = torch.from_numpy(obs_np).to(device)
                    cobs_t = torch.from_numpy(cobs_np).to(device)
                    act_t, logp_t, val_t, _ = ac.act(obs_t, cobs_t, std_override=std_ov)

                    obs_buf[t] = obs_t
                    cobs_buf[t] = cobs_t
                    act_buf[t] = act_t
                    logp_buf[t] = logp_t
                    val_buf[t] = val_t

                    next_obs_np, next_cobs_np, rew_np, term_np, trunc_np, stats = vec_env.step(act_t.cpu().numpy())
                    rew_buf[t] = torch.from_numpy(rew_np).to(device)
                    done_buf[t] = torch.from_numpy((term_np | trunc_np).astype(np.float32)).to(device)
                    trunc_buf[t] = torch.from_numpy(trunc_np.astype(np.float32)).to(device)

                    tau2_acc += stats["tau2"]
                    fell_acc += stats["fell"]
                    air_acc += stats["step_air"]
                    slip_acc += stats["step_slip"]

                    obs_np, cobs_np = next_obs_np, next_cobs_np

                next_val = ac.get_value(torch.from_numpy(cobs_np).to(device))

                adv_buf = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(num_envs, dtype=torch.float32, device=device)
                for t in reversed(range(T)):
                    nv = next_val if t == T - 1 else val_buf[t + 1]
                    non_term = 1.0 - (done_buf[t] * (1.0 - trunc_buf[t]))
                    non_done = 1.0 - done_buf[t]
                    delta = rew_buf[t] + gamma * nv * non_term - val_buf[t]
                    last_gae = delta + gamma * lam * non_done * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf

            B = T * num_envs
            b_obs = obs_buf.reshape(B, 57)
            b_cobs = cobs_buf.reshape(B, CRITIC_DIM)
            b_act = act_buf.reshape(B, 16)
            b_logp = logp_buf.reshape(B)
            b_adv = adv_buf.reshape(B)
            b_ret = ret_buf.reshape(B)
            b_val = val_buf.reshape(B)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            with torch.no_grad():
                b_base_mu = baseline_actor(b_obs)
                b_anchor_mask = (torch.abs(b_obs[:, 6]) >= 0.25).float().unsqueeze(-1)

            # Adaptive KL learning rate schedule (RSL-RL style) after warmup
            if not is_warmup and it > args.warmup_iters + 1:
                pass  # updated right after PPO epochs below

            mb_size = B // 4
            pg_loss_m, v_loss_m, bc_loss_m, kl_m = 0.0, 0.0, 0.0, 0.0
            n_upd = 0
            epochs = 4 if is_warmup else 5
            for _ in range(epochs):
                perm = torch.randperm(B, device=device)
                for start in range(0, B, mb_size):
                    idx = perm[start:start + mb_size]
                    new_logp, ent, new_val, mu = ac.evaluate(b_obs[idx], b_cobs[idx], b_act[idx])

                    # Robust Huber (Smooth L1) critic loss — prevents value spikes on mid-episode command switches
                    v_loss = F.smooth_l1_loss(new_val, b_ret[idx], beta=2.0)

                    opt_critic.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(ac.critic.parameters(), 1.0)
                    opt_critic.step()
                    v_loss_m += float(v_loss.item())

                    if not is_warmup:
                        log_ratio = new_logp - b_logp[idx]
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        kl_m += approx_kl

                        adv_mb = b_adv[idx]
                        pg1 = -adv_mb * ratio
                        pg2 = -adv_mb * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                        pg_loss = torch.max(pg1, pg2).mean()

                        bc_loss = ((mu - b_base_mu[idx]) ** 2 * b_anchor_mask[idx]).mean()
                        actor_loss = pg_loss - args.ent_coef * ent.mean() + args.bc_weight * bc_loss

                        opt_actor.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(list(ac.actor_net.parameters()) + [ac.log_std], 1.0)
                        opt_actor.step()

                        pg_loss_m += float(pg_loss.item())
                        bc_loss_m += float(bc_loss.item())
                    n_upd += 1

            if not is_warmup:
                mean_kl = kl_m / max(1, n_upd)
                cur_lr = opt_actor.param_groups[0]["lr"]
                if mean_kl > 0.025:
                    cur_lr = max(2e-5, cur_lr / 1.4)
                elif mean_kl < 0.008:
                    cur_lr = min(3.5e-4, cur_lr * 1.2)
                opt_actor.param_groups[0]["lr"] = cur_lr
                opt_actor.param_groups[1]["lr"] = cur_lr * 2.0

            mean_rew = float(rew_buf.mean().item()) / (DT * DECIMATION)
            cur_std = float(torch.exp(torch.clamp(ac.log_std, math.log(0.04), math.log(0.45))).mean().item())
            dt_it = time.time() - t_it

            if it == 1 or it % 10 == 0 or it == args.warmup_iters:
                tag = "WARM" if is_warmup else "PPO "
                print(
                    f"[{tag} {it:4d}/{args.iters}] r/s={mean_rew:+6.2f} vL={v_loss_m/n_upd:5.2f} "
                    f"kl={kl_m/max(1,n_upd):.4f} bc={bc_loss_m/max(1,n_upd):.4f} std={cur_std:.3f} "
                    f"tau2={tau2_acc/T:5.1f} air={air_acc/T*100:4.1f}% slip={slip_acc/T:.3f} "
                    f"fell={int(fell_acc):2d} ({dt_it:.2f}s, tot={time.time()-t_start:.0f}s)",
                    flush=True,
                )

            if it % args.eval_interval == 0 or it == args.iters:
                ckpt_onnx = str(run_dir / f"policy_it{it:04d}.onnx")
                export_verified_onnx(ac.actor_net, ckpt_onnx)
                torch.save({"model": ac.state_dict(), "it": it}, str(run_dir / f"ckpt_it{it:04d}.pt"))
                score, summary, _ = quick_eval_checkpoint(ckpt_onnx, eval_runner, mode=args.mode)
                print(f"  >> it {it:4d}: {summary}", flush=True)
                if score > best_score:
                    best_score = score
                    best_onnx = str(run_dir / "policy_best.onnx")
                    export_verified_onnx(ac.actor_net, best_onnx)
                    torch.save({"model": ac.state_dict(), "it": it, "score": score}, str(run_dir / "ckpt_best.pt"))
                    print(f"  ** NEW BEST (score={best_score:+.2f}) saved to {best_onnx}", flush=True)
    finally:
        vec_env.close()

    print(f"\nTraining complete in {time.time() - t_start:.1f}s. Best score = {best_score:+.2f}", flush=True)


if __name__ == "__main__":
    main()

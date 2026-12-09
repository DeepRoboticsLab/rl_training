#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Stage-3 Multi-Expert DAgger Distillation for DeepRobotics Lynx S10 (Bounty #1).

Fuses several regime-specialist policies (all 57 -> 512 -> 256 -> 128 -> 16 ELU ONNX, same deploy
contract) into ONE student `policy.onnx` that drops into `sdk_deploy` unchanged.

Why: PPO with 48 stochastic episodes/iter trades gates 2-7 against each other from one checkpoint
to the next (#307). The regimes live in disjoint regions of the command input `obs[6:9]`, and we
already have checkpoints that are individually strong on each regime. DAgger distillation lets one
MLP copy each specialist on the student's OWN visited states, with no reward trade-off.

Pipeline (1000 Hz MuJoCo, bit-exact with eval/eval_s10_mujoco.py via mujoco_replay_polish helpers):
  1. Student warm-start from a base ONNX.
  2. K DAgger rounds. Each round rolls out N episodes across:
       zero / low_x / low_y / low_yaw / nom_x / nom_y / nom_yaw (continuous), off-grid sweeps,
       diagonal (vx, vy) commands, continuous Sim2Real DR, and all 8 on-policy obstacle terrains
       (x0 in [-0.03, +0.03], track waypoint controller).
     Executed action = teacher with prob beta (schedule 1.0 -> 0), else student.
     EVERY visited state (incl. zero-command settle) is labeled with the regime-blended teacher.
  3. Teacher blend is a smooth function of the command (no hard switch => monotonic speed curves):
       w_zero  = 1 - smoothstep(max|cmd|, zero_lo, zero_hi)
       axis share p_i = |c_i| / sum|c|,  low->nom alpha_i = smoothstep(|c_i|, nom_lo, nom_hi)
       teacher = w_zero*zero + (1-w_zero) * sum_i p_i * [(1-alpha_i)*low_i + alpha_i*nom_i]
     Obstacle episodes (post-settle) are labeled by the obstacle specialist.
  4. Aggregated-dataset weighted MSE, AdamW + cosine LR across rounds.
  5. Per-round verified opset-17 single-file ONNX export (max_abs_diff < 1e-5), optional quick eval
     + automatic full-81 confirmation on a quick 8/8, best-checkpoint tracking.

Specialists JSON (any missing key falls back to "default", obstacle falls back to nom_x then default):
  {"default": "...", "zero": "...", "low_x": "...", "low_y": "...", "low_yaw": "...",
   "nom_x": "...", "nom_y": "...", "nom_yaw": "...", "obstacle": "..."}
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import mujoco_replay_polish as mrp  # noqa: E402

REGIME_KEYS: Tuple[str, ...] = ("zero", "low_x", "low_y", "low_yaw", "nom_x", "nom_y", "nom_yaw", "obstacle")
_LOW_KEYS = ("low_x", "low_y", "low_yaw")
_NOM_KEYS = ("nom_x", "nom_y", "nom_yaw")
# #314: optional sign-specific teachers (obs[6:9] sign halves are disjoint). Each falls back to its unsigned key.
SIGNED_KEYS: Tuple[str, ...] = tuple(f"{k}_{s}" for k in _LOW_KEYS + _NOM_KEYS for s in ("pos", "neg"))
ALL_KEYS: Tuple[str, ...] = REGIME_KEYS + SIGNED_KEYS

Weights = List[Tuple[np.ndarray, np.ndarray]]


# =============================================================================
# SPECIALIST RESOLUTION + SMOOTH COMMAND-SPACE TEACHER BLEND (pure numpy)
# =============================================================================

@dataclass(frozen=True)
class BlendConfig:
    zero_lo: float = 0.008   # max|cmd| below this => 100% zero specialist
    zero_hi: float = 0.025   # max|cmd| above this => 0% zero specialist
    nom_lo: float = 0.12     # per-axis |c| below this => 100% low specialist
    nom_hi: float = 0.25     # per-axis |c| above this => 100% nominal specialist
    scale_x: float = 1.0
    scale_y: float = 1.0
    scale_w: float = 1.0


TeacherEntry = List[Tuple[float, str]]


def _normalize_spec_entry(val: Any, key: str) -> TeacherEntry:
    """Accept either a single ONNX path string or a list of [weight, path] pairs (#339)."""
    if isinstance(val, str) and val.strip():
        return [(1.0, val)]
    if isinstance(val, (list, tuple)) and len(val) > 0:
        pairs: TeacherEntry = []
        for item in val:
            if not (isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str)):
                raise ValueError(f"Specialist '{key}' ensemble item must be [weight, path], got {item!r}")
            w = float(item[0])
            if w <= 0.0:
                raise ValueError(f"Specialist '{key}' weight must be > 0, got {w}")
            pairs.append((w, item[1]))
        tot = sum(w for w, _ in pairs)
        return [(w / tot, p) for w, p in pairs]
    raise ValueError(f"Invalid specialist entry for '{key}': {val!r}")


def resolve_specialists(spec_map: Dict[str, Any]) -> Dict[str, TeacherEntry]:
    """Map every key in ALL_KEYS to a normalized [(weight, onnx_path), ...] list using the fallback chain.

    unsigned regime -> default; obstacle -> nom_x -> default; signed (e.g. low_y_neg) -> unsigned (low_y).
    """
    out: Dict[str, TeacherEntry] = {}
    default = _normalize_spec_entry(spec_map["default"], "default") if spec_map.get("default") else None
    for k in REGIME_KEYS:
        if spec_map.get(k):
            out[k] = _normalize_spec_entry(spec_map[k], k)
        elif k == "obstacle" and spec_map.get("nom_x"):
            out[k] = _normalize_spec_entry(spec_map["nom_x"], "nom_x")
        elif default is not None:
            out[k] = default
        else:
            raise ValueError(f"Specialist '{k}' missing and no 'default' provided.")
    for sk in SIGNED_KEYS:
        out[sk] = _normalize_spec_entry(spec_map[sk], sk) if spec_map.get(sk) else out[sk.rsplit("_", 1)[0]]
    unknown = set(spec_map) - set(ALL_KEYS) - {"default"}
    if unknown:
        raise ValueError(f"Unknown specialist keys: {sorted(unknown)}")
    return out


def _smoothstep(x: float, e0: float, e1: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def teacher_blend_weights(cmd: Sequence[float], is_obs_ep: bool, bc: BlendConfig) -> Dict[str, float]:
    """Return non-negative weights (over ALL_KEYS, signed per axis) summing to 1.0 for a command (vx, vy, wz).

    Sign switches are continuous: near c_i = 0 the zero specialist (or the other axes) carry all weight.
    """
    if is_obs_ep:
        return {"obstacle": 1.0}
    raw = [float(cmd[0]), float(cmd[1]), float(cmd[2])]
    c = [abs(x) for x in raw]
    m = max(c)
    w_zero = 1.0 - _smoothstep(m, bc.zero_lo, bc.zero_hi)
    a = [c[0] / bc.scale_x, c[1] / bc.scale_y, c[2] / bc.scale_w]
    s = sum(a)
    out: Dict[str, float] = {}
    if w_zero > 0.0:
        out["zero"] = w_zero
    if s > 1e-9 and w_zero < 1.0:
        for i in range(3):
            if a[i] <= 0.0:
                continue
            p = a[i] / s
            al = _smoothstep(c[i], bc.nom_lo, bc.nom_hi)
            lw = (1.0 - w_zero) * p * (1.0 - al)
            nw = (1.0 - w_zero) * p * al
            sfx = "_pos" if raw[i] > 0.0 else "_neg"
            lk, nk = _LOW_KEYS[i] + sfx, _NOM_KEYS[i] + sfx
            if lw > 1e-9:
                out[lk] = out.get(lk, 0.0) + lw
            if nw > 1e-9:
                out[nk] = out.get(nk, 0.0) + nw
    if not out:
        out["zero"] = 1.0
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def blend_teacher_action_np(
    obs: np.ndarray,
    is_obs_ep: bool,
    teachers: Dict[str, List[Tuple[float, Weights]]],
    bc: BlendConfig,
) -> np.ndarray:
    """Regime-blended teacher action for one 57D observation (supports weighted teacher ensembles; forwards each unique net once)."""
    wts = teacher_blend_weights(obs[6:9], is_obs_ep, bc)
    acc = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    cache: Dict[int, np.ndarray] = {}
    for k, w in wts.items():
        for sub_w, tw in teachers[k]:
            key = id(tw)
            if key not in cache:
                cache[key] = mrp.mlp_forward_np(obs, tw)
            acc += (w * sub_w) * cache[key]
    return acc.astype(np.float32)


# =============================================================================
# CONTINUOUS DISTILLATION COMMAND SAMPLER + STRATIFIED EPISODE PLAN
# =============================================================================

OFFGRID_MAGS = (0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.25, 0.35, 0.40, 0.50, 0.60, 0.75, 1.00)
_AXIS_MAX = (1.15, 0.55, 0.70)


def sample_distill_command(rng: np.random.Generator, regime: str, sign: Optional[float]) -> np.ndarray:
    if regime in ("zero", "low_x", "low_y", "low_yaw", "nom_x", "nom_y", "nom_yaw"):
        cmd, _ = mrp.sample_continuous_command(rng, forced_regime=regime, forced_sign=sign)
        return cmd.astype(np.float32)
    if regime == "sweep":
        axis = int(rng.integers(0, 3))
        mags = [m for m in OFFGRID_MAGS if m <= _AXIS_MAX[axis]]
        mag = float(mags[int(rng.integers(0, len(mags)))]) * float(rng.uniform(0.93, 1.07))
        s = sign if sign is not None else (1.0 if rng.random() < 0.5 else -1.0)
        cmd = np.zeros(3, dtype=np.float32)
        cmd[axis] = s * min(mag, _AXIS_MAX[axis])
        return cmd
    if regime == "diag_low":
        return np.array([
            (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.03, 0.15)),
            (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.03, 0.15)),
            0.0,
        ], dtype=np.float32)
    if regime == "diag_nom":
        return np.array([
            (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.10, 0.60)),
            (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.10, 0.40)),
            0.0,
        ], dtype=np.float32)
    raise ValueError(f"Unknown distill regime: {regime}")


_HARD_OBS_REGIMES = ("obs_step12", "obs_step16", "obs_boxes15", "obs_boxes18", "obs_slope25")


def build_distill_plan(n: int, rng: np.random.Generator) -> List[Tuple[str, Optional[float], float]]:
    """(regime, sign, action_noise_std). 104-slot base plan with exact +/- balance & 3x hard-obstacle coverage (#335)."""
    base: List[Tuple[str, Optional[float], float]] = []
    base += [("zero", None, 0.0)] * 5 + [("zero", None, 0.02)] * 5
    for reg, k in (("low_x", 4), ("low_y", 7), ("low_yaw", 6), ("nom_x", 4), ("nom_y", 4), ("nom_yaw", 4)):
        for s in (1.0, -1.0):
            base += [(reg, s, 0.0)] * (k - k // 2) + [(reg, s, 0.02)] * (k // 2)
    for s in (1.0, -1.0):
        base += [("sweep", s, 0.0)] * 5
    base += [("diag_low", None, 0.0)] * 2 + [("diag_nom", None, 0.0)] * 2
    for obs_reg in mrp.OBS_REGIME_SPECS:
        if obs_reg in _HARD_OBS_REGIMES:
            base += [(obs_reg, None, 0.0), (obs_reg, None, 0.0), (obs_reg, None, 0.02)]
        else:
            base += [(obs_reg, None, 0.0), (obs_reg, None, 0.02)]
    base += [("obs_boxes15", None, 0.0)]  # Extra boxes_1.5 slot (#335)
    assert len(base) == 104, len(base)
    reps = (n + len(base) - 1) // len(base)
    plan = (base * reps)[:n]
    idx = rng.permutation(len(plan))
    return [plan[int(i)] for i in idx]


DEFAULT_REGIME_WEIGHTS: Dict[str, float] = {
    "settle": 4.5, "zero": 5.0, "low_x": 2.0, "low_y": 3.5, "low_yaw": 2.0,
    "nom_x": 1.0, "nom_y": 1.0, "nom_yaw": 1.0, "sweep": 1.2, "diag_low": 0.6, "diag_nom": 0.6, "obstacle": 3.0,
}


# =============================================================================
# SPAWNED WORKER: STUDENT/TEACHER-MIXTURE ROLLOUT, TEACHER LABELING ON VISITED STATES
# =============================================================================

_D_STATE: Dict[str, Any] = {}


def _init_distill_worker(
    s10_xml: str, track_xml: str, mesh_dir: str,
    teachers: Dict[str, List[Tuple[float, Weights]]], blend: BlendConfig, regime_weights: Dict[str, float],
) -> None:
    mrp._init_worker(s10_xml, track_xml, mesh_dir)
    # Pickle preserves shared references inside one initargs tuple, so keys mapped to the same ONNX
    # keep pointing at one weight list and the blend forwards each unique network once.
    _D_STATE.clear()
    _D_STATE["teachers"] = dict(teachers)
    _D_STATE["blend"] = blend
    _D_STATE["regime_weights"] = dict(regime_weights)


def _get_terrain_model(mujoco: Any, terrain: str) -> Any:
    tm = mrp._W_STATE["terrain_models"]
    if terrain not in tm:
        if terrain == "track":
            m = mujoco.MjModel.from_xml_path(mrp._W_STATE["track_xml_path"])
        else:
            m = mujoco.MjModel.from_xml_string(mrp.build_terrain_xml(mrp._W_STATE["base_xml"], terrain))
        m.opt.timestep = mrp.DT
        tm[terrain] = m
    return tm[terrain]


def _track_cmd(mujoco: Any, model: Any, data: Any, waypoints: np.ndarray, wp_idx: int) -> Tuple[np.ndarray, int]:
    pos_xy = data.qpos[0:2]
    while wp_idx < len(waypoints) and float(np.linalg.norm(pos_xy - waypoints[wp_idx, :2])) < 0.6:
        wp_idx += 1
    if wp_idx >= len(waypoints):
        return np.zeros(3, dtype=np.float32), wp_idx
    diff = waypoints[wp_idx, :2] - pos_xy
    des_yaw = math.atan2(float(diff[1]), float(diff[0]))
    mujoco.mj_kinematics(model, data)
    mujoco.mj_sensorPos(model, data)
    R = mrp._quat_to_rotmat(mujoco, data.sensordata[0:4])
    cur_yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    err = (des_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
    return np.array([0.8 if abs(err) < 0.5 else 0.25, 0.0, max(-0.8, min(0.8, 1.5 * err))], dtype=np.float32), wp_idx


def _distill_rollout_worker(args: Tuple[Weights, float, int, int, str, Optional[float], float, float, float]) -> Dict[str, Any]:
    import mujoco

    student_w, beta, seed, horizon, regime, sign, act_noise, dr_prob, obs_beta_floor = args
    teachers: Dict[str, Weights] = _D_STATE["teachers"]
    bc: BlendConfig = _D_STATE["blend"]
    rw: Dict[str, float] = _D_STATE["regime_weights"]
    rng = np.random.default_rng(seed)

    is_obs = regime in mrp.OBS_REGIME_SPECS
    ep_beta = max(float(beta), float(obs_beta_floor)) if is_obs else float(beta)
    waypoints: Optional[np.ndarray] = None
    wp_idx = 0
    terrain = "flat"
    if is_obs:
        terrain, cmd_fixed = mrp.OBS_REGIME_SPECS[regime]
        cmd_active = np.array(cmd_fixed, dtype=np.float32)
        dr = mrp.DRParams()
        model = _get_terrain_model(mujoco, terrain)
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        if terrain == "track":
            data.qpos[0:3] = mrp.TRACK_START_POS
            data.qpos[3:7] = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        else:
            if seed % 2 == 0:
                data.qpos[0:3] = [0.0, 0.0, mrp.SPAWN_BASE_Z]
                jit = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
            else:
                data.qpos[0:3] = [float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.015, 0.015)), mrp.SPAWN_BASE_Z]
                jit = rng.uniform(-0.01, 0.01, size=mrp.ACTION_DIM)
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        if terrain == "track":
            jit = rng.uniform(-0.01, 0.01, size=mrp.ACTION_DIM)
        settle_s = 1.5
        steps_active = 2 * horizon if terrain == "track" else horizon
    else:
        cmd_active = sample_distill_command(rng, regime, sign)
        dr = mrp.sample_continuous_dr(rng, dr_prob=dr_prob)
        model, data = mrp._apply_dr_to_flat_model(mujoco, dr)
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        data.qpos[0:3] = [0.0, 0.0, mrp.SPAWN_BASE_Z]
        data.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        jit = rng.uniform(-0.02, 0.02, size=mrp.ACTION_DIM)
        settle_s = float(rng.uniform(0.8, 1.5))
        steps_active = horizon
    jit[mrp.IS_WHEEL_ROBOT] = 0.0
    data.qpos[7:23] = mrp.DOF_DEFAULT_ROBOT + jit
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if is_obs and terrain == "track":
        waypoints = mrp._extract_track_waypoints(mujoco, model, data)

    settle_pol = int(round(settle_s / mrp.POLICY_DT))
    total_pol = settle_pol + steps_active
    delay_steps = int(dr.action_delay_ms)
    goal_pos = mrp.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    goal_vel = np.zeros(mrp.ACTION_DIM, dtype=np.float64)
    delay_buf: deque = deque((goal_pos.copy(), goal_vel.copy()) for _ in range(delay_steps))
    last_action = np.zeros(mrp.ACTION_DIM, dtype=np.float32)

    obs_l: List[np.ndarray] = []
    act_l: List[np.ndarray] = []
    w_l: List[float] = []
    fallen = False
    teacher_steps = 0
    pos_settle = None
    ss_sum = np.zeros(3, dtype=np.float64)
    ss_n = 0
    max_x = float(data.qpos[0])
    w_active = rw.get("obstacle" if is_obs else regime, 1.0)
    w_settle = rw.get("settle", 0.6)
    stall_steps = 0

    for t in range(total_pol):
        active = t >= settle_pol
        if active and pos_settle is None:
            pos_settle = data.qpos[0:2].copy()
        if not active:
            cmd = np.zeros(3, dtype=np.float32)
        elif waypoints is not None:
            cmd, wp_idx = _track_cmd(mujoco, model, data, waypoints, wp_idx)
        else:
            cmd = cmd_active
        obs, R_wb, _ = mrp._build_obs_57(mujoco, model, data, cmd, last_action)
        a_teacher = blend_teacher_action_np(obs, is_obs and active, teachers, bc)
        if rng.random() < ep_beta:
            a_exec = a_teacher.copy()
            teacher_steps += 1
        else:
            a_exec = mrp.mlp_forward_np(obs, student_w)
        if active and act_noise > 0.0:
            a_exec = a_exec + rng.normal(0.0, act_noise, size=mrp.ACTION_DIM).astype(np.float32)
        # Anti-stall trim + impact-zone 3.5x upweighting on non-track obstacles (#335)
        w_step = w_active if active else w_settle
        if is_obs and active and terrain != "track":
            bx, bz, vx_c = float(data.qpos[0]), float(data.qpos[2]), float(data.qvel[0])
            if 0.8 < bx < 2.5 and vx_c < 0.08:
                stall_steps += 1
            else:
                stall_steps = 0
            if stall_steps >= 25:
                trim = min(len(obs_l), 20)
                if trim > 0:
                    del obs_l[-trim:], act_l[-trim:], w_l[-trim:]
                break
            pitch = abs(math.asin(max(-1.0, min(1.0, -float(R_wb[2, 0])))))
            if 0.9 <= bx <= 3.5 or pitch > 0.045 or bz > 0.46:
                w_step *= 3.5
        obs_l.append(obs.copy())
        act_l.append(a_teacher)
        w_l.append(w_step)

        last_action = a_exec.astype(np.float32).copy()
        tmp = a_exec[mrp.POLICY2ROBOT_IDX] * mrp.ACTION_SCALE_ROBOT + mrp.DOF_DEFAULT_ROBOT
        goal_pos = np.where(mrp.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
        goal_vel = np.where(mrp.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)
        bad = False
        for _ in range(mrp.POLICY_DECIMATION):
            if delay_steps > 0:
                delay_buf.append((goal_pos.copy(), goal_vel.copy()))
                ap, av = delay_buf.popleft()
            else:
                ap, av = goal_pos, goal_vel
            tau = mrp.KP_ROBOT * (ap - data.qpos[7:23]) + mrp.KD_ROBOT * (av - data.qvel[6:22])
            if dr.torque_scale != 1.0:
                tau = tau * dr.torque_scale
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                bad = True
                break
        if bad:
            fallen = True
            break
        max_x = max(max_x, float(data.qpos[0]))
        R = mrp._quat_to_rotmat(mujoco, data.qpos[3:7])
        if active and t - settle_pol >= int(round(2.0 / mrp.POLICY_DT)):
            vb = R.T @ data.qvel[0:3]
            ss_sum += np.array([vb[0], vb[1], data.qvel[5]])
            ss_n += 1
        if float(R[2, 2]) < 0.42 or ((not is_obs) and float(data.qpos[2]) < 0.16):
            fallen = True
            break

    ss = ss_sum / max(ss_n, 1)
    disp = float(np.linalg.norm(data.qpos[0:2] - pos_settle)) if pos_settle is not None else 0.0
    return {
        "obs": np.stack(obs_l).astype(np.float32) if obs_l else np.zeros((0, mrp.OBS_DIM), np.float32),
        "act": np.stack(act_l).astype(np.float32) if act_l else np.zeros((0, mrp.ACTION_DIM), np.float32),
        "w": np.asarray(w_l, dtype=np.float32),
        "regime": regime,
        "cmd": cmd_active,
        "fallen": fallen,
        "teacher_frac": teacher_steps / max(len(obs_l), 1),
        "ss_vel": ss.astype(np.float32),
        "disp": disp,
        "max_x": max_x,
    }


# =============================================================================
# TRAINING (torch, main process only)
# =============================================================================

def train_on_dataset(actor: Any, opt: Any, obs_t: Any, act_t: Any, w_t: Any, epochs: int, batch_size: int) -> Tuple[float, float]:
    """Weighted-MSE epochs over the aggregated DAgger dataset. Returns (loss_before, loss_after)."""
    import torch

    n = int(obs_t.shape[0])
    w_norm = w_t / w_t.mean().clamp_min(1e-8)

    def _full_loss() -> float:
        with torch.no_grad():
            tot = 0.0
            for s in range(0, n, 65536):
                e = min(n, s + 65536)
                err = ((actor(obs_t[s:e]) - act_t[s:e]) ** 2).mean(dim=-1)
                tot += float((w_norm[s:e] * err).sum().item())
            return tot / max(n, 1)

    before = _full_loss()
    for _ in range(int(epochs)):
        perm = torch.randperm(n, device=obs_t.device)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            if idx.numel() < 32:
                continue
            err = ((actor(obs_t[idx]) - act_t[idx]) ** 2).mean(dim=-1)
            loss = (w_norm[idx] * err).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
    return before, _full_loss()


def parse_beta_schedule(spec: str, rounds: int) -> List[float]:
    vals = [float(x) for x in spec.split(",") if x.strip()]
    if not vals:
        vals = [0.0]
    return [vals[i] if i < len(vals) else vals[-1] for i in range(rounds)]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--recipe-json", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)

    p = argparse.ArgumentParser(description="Stage-3 multi-expert DAgger distillation for Lynx S10.")
    p.add_argument("--recipe-json", type=str, default=None)
    p.add_argument("--specialists-json", type=str, default=None, help="JSON file mapping regime -> specialist ONNX.")
    p.add_argument("--student-init", type=str, default=None, help="Student warm-start ONNX.")
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--sdk-deploy-dir", type=str, default=None)
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--episodes-per-round", type=int, default=96)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--horizon", type=int, default=360)
    p.add_argument("--dr-prob", type=float, default=0.6)
    p.add_argument("--beta-schedule", type=str, default="1.0,0.6,0.35,0.2,0.1,0.0")
    p.add_argument("--obs-beta-floor", type=float, default=0.25, help="Minimum teacher-execution beta on obstacle episodes (#335).")
    p.add_argument("--epochs-per-round", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--lr-final", type=float, default=2.0e-5)
    p.add_argument("--weight-decay", type=float, default=1.0e-6)
    p.add_argument("--max-rows", type=int, default=2_000_000, help="Aggregated dataset cap (oldest non-round-0 rows dropped first).")
    p.add_argument("--blend-zero-lo", type=float, default=0.008)
    p.add_argument("--blend-zero-hi", type=float, default=0.025)
    p.add_argument("--blend-nom-lo", type=float, default=0.12)
    p.add_argument("--blend-nom-hi", type=float, default=0.25)
    p.add_argument("--eval-script", type=str, default=None)
    p.add_argument("--baseline-json", type=str, default=None)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-workers", type=int, default=40)
    p.add_argument("--seed", type=int, default=2026)
    if pre_args.recipe_json:
        data = json.loads(Path(pre_args.recipe_json).read_text(encoding="utf-8"))
        p.set_defaults(**{k.replace("-", "_"): v for k, v in data.items() if not k.startswith("_")})
    args = p.parse_args(argv)
    if not args.specialists_json or not args.student_init or not args.out_dir:
        p.error("--specialists-json, --student-init and --out-dir are required (via CLI or --recipe-json).")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch
    import torch.nn as nn
    from warmstart_utils import build_elu_mlp_from_weights, extract_mlp_weights_from_onnx

    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sdk_dir = mrp.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = mrp.get_s10_asset_paths(sdk_dir)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_raw = json.loads(Path(args.specialists_json).read_text(encoding="utf-8"))
    spec_map = resolve_specialists({k: v for k, v in spec_raw.items() if not k.startswith("_")})
    path_cache: Dict[str, Weights] = {}
    teachers: Dict[str, List[Tuple[float, Weights]]] = {}
    for k, entries in spec_map.items():
        loaded: List[Tuple[float, Weights]] = []
        for sub_w, pth in entries:
            rp = str(Path(pth).resolve())
            if rp not in path_cache:
                path_cache[rp] = extract_mlp_weights_from_onnx(rp)
                shapes = [w.shape for w, _ in path_cache[rp]]
                if shapes[0][1] != mrp.OBS_DIM or shapes[-1][0] != mrp.ACTION_DIM:
                    raise ValueError(f"Specialist {k} ({rp}) is not a 57->16 MLP: {shapes}")
            loaded.append((sub_w, path_cache[rp]))
        teachers[k] = loaded

    bc = BlendConfig(args.blend_zero_lo, args.blend_zero_hi, args.blend_nom_lo, args.blend_nom_hi)
    obs_paths = [(round(w, 4), str(Path(p).resolve())) for w, p in spec_map["obstacle"]]
    nx_paths = [(round(w, 4), str(Path(p).resolve())) for w, p in spec_map["nom_x_pos"]]
    if obs_paths != nx_paths:
        # #311: obstacles run at vx=0.8..1.8, the same command region as flat nom_x, and the 57D obs is
        # terrain-blind. Two different teachers there give conflicting labels for near-identical inputs.
        print("[distill-warn] obstacle and nom_x specialists differ; the terrain-blind student will average them. "
              "Prefer one ONNX for both.", flush=True)
    (out_dir / "distill_config.json").write_text(json.dumps({
        "args": vars(args), "specialists_resolved": spec_map, "blend": asdict(bc),
        "regime_weights": DEFAULT_REGIME_WEIGHTS,
    }, indent=2), encoding="utf-8")

    actor = build_elu_mlp_from_weights(extract_mlp_weights_from_onnx(str(Path(args.student_init).resolve()))).to(device)
    log_std_dummy = nn.Parameter(torch.full((mrp.ACTION_DIM,), math.log(0.05), device=device))
    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    betas = parse_beta_schedule(args.beta_schedule, args.rounds)
    spec_disp = {k: (Path(v[0][1]).name if len(v) == 1 else [(round(w, 2), Path(p).name) for w, p in v]) for k, v in spec_map.items()}
    print(f"[distill] device={device} specialists={spec_disp} "
          f"rounds={args.rounds} eps/round={args.episodes_per_round} beta={betas}", flush=True)

    ds_obs: List[np.ndarray] = []
    ds_act: List[np.ndarray] = []
    ds_w: List[np.ndarray] = []
    ds_round: List[int] = []
    plan_rng = np.random.default_rng(args.seed + 1)
    best_score, best_round = -1e18, -1

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=args.workers,
        initializer=_init_distill_worker,
        initargs=(str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]), teachers, bc, DEFAULT_REGIME_WEIGHTS),
    ) as pool:
        for rnd in range(args.rounds):
            t0 = time.perf_counter()
            lin = [m for m in actor if isinstance(m, nn.Linear)]
            student_np = [(np.ascontiguousarray(m.weight.detach().cpu().numpy(), np.float32),
                           np.ascontiguousarray(m.bias.detach().cpu().numpy(), np.float32)) for m in lin]
            plan = build_distill_plan(args.episodes_per_round, plan_rng)
            jobs = [(student_np, betas[rnd], args.seed * 7919 + rnd * 1000 + i, args.horizon, reg, sgn, noise, args.dr_prob, args.obs_beta_floor)
                    for i, (reg, sgn, noise) in enumerate(plan)]
            trajs = pool.map(_distill_rollout_worker, jobs)
            t_roll = time.perf_counter() - t0

            for tr in trajs:
                if tr["obs"].shape[0] > 0:
                    ds_obs.append(tr["obs"])
                    ds_act.append(tr["act"])
                    ds_w.append(tr["w"])
                    ds_round.append(rnd)
            total = sum(x.shape[0] for x in ds_obs)
            while total > args.max_rows and len(ds_obs) > 1:
                drop = next((i for i, r in enumerate(ds_round) if r > 0), 0)
                total -= ds_obs[drop].shape[0]
                for lst in (ds_obs, ds_act, ds_w, ds_round):
                    lst.pop(drop)

            obs_t = torch.from_numpy(np.concatenate(ds_obs)).to(device)
            act_t = torch.from_numpy(np.concatenate(ds_act)).to(device)
            w_t = torch.from_numpy(np.concatenate(ds_w)).to(device)
            frac = rnd / max(1, args.rounds - 1)
            lr = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1.0 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr
            l0, l1 = train_on_dataset(actor, opt, obs_t, act_t, w_t, args.epochs_per_round, args.batch_size)

            falls = sum(1 for tr in trajs if tr["fallen"])
            def _reg_ratio(reg: str, axis: int) -> float:
                v = [float(tr["ss_vel"][axis] / tr["cmd"][axis]) for tr in trajs if tr["regime"] == reg and abs(float(tr["cmd"][axis])) > 1e-4]
                return float(np.mean(v)) if v else float("nan")
            zero_d = [tr["disp"] for tr in trajs if tr["regime"] == "zero"]
            obs_x = [tr["max_x"] for tr in trajs if tr["regime"].startswith("obs_") and tr["regime"] != "obs_track"]
            print(f"[distill {rnd + 1:02d}/{args.rounds}] beta={betas[rnd]:.2f} rows={total} roll={t_roll:.1f}s "
                  f"loss {l0:.5f}->{l1:.5f} lr={lr:.1e} falls={falls}/{len(trajs)} "
                  f"zero={np.mean(zero_d) if zero_d else float('nan'):.4f}m lX={_reg_ratio('low_x', 0):.2f} "
                  f"lY={_reg_ratio('low_y', 1):.2f} lW={_reg_ratio('low_yaw', 2):.2f} obsX={np.mean(obs_x) if obs_x else float('nan'):.2f}m "
                  f"t={time.perf_counter() - t0:.1f}s", flush=True)

            if (rnd + 1) % max(1, args.eval_every) == 0 or rnd == args.rounds - 1:
                ckpt = out_dir / f"distill_round_{rnd + 1:03d}.pt"
                onnx_p = out_dir / f"policy_distill_round_{rnd + 1:03d}.onnx"
                info = mrp._export_and_verify(actor, log_std_dummy, ckpt, onnx_p, rnd + 1, {"loss": l1, "beta": betas[rnd]})
                print(f"  [export] {onnx_p.name} max_diff={info['max_abs_diff']:.2e}", flush=True)
                if args.eval_script and args.baseline_json:
                    ej, em = out_dir / f"eval_quick_round_{rnd + 1:03d}.json", out_dir / f"eval_quick_round_{rnd + 1:03d}.md"
                    rep = mrp.run_eval_subprocess(args.eval_script, str(onnx_p), args.baseline_json, str(sdk_dir),
                                                  str(ej), str(em), workers=args.eval_workers, quick=True)
                    if rep is not None:
                        gp, tg, sc, s = mrp.score_eval_report(rep)
                        print(f"  [quick-eval round {rnd + 1}] {s} | score={sc:.1f}", flush=True)
                        if sc > best_score:
                            best_score, best_round = sc, rnd + 1
                            shutil.copy2(onnx_p, out_dir / "policy_best.onnx")
                            shutil.copy2(ej, out_dir / "eval_best_quick.json")
                        if gp == tg and tg >= 8:
                            fj, fm = out_dir / f"eval_full81_round_{rnd + 1:03d}.json", out_dir / f"eval_full81_round_{rnd + 1:03d}.md"
                            frep = mrp.run_eval_subprocess(args.eval_script, str(onnx_p), args.baseline_json, str(sdk_dir),
                                                           str(fj), str(fm), workers=args.eval_workers, quick=False)
                            if frep is not None:
                                fgp, ftg, _, fs = mrp.score_eval_report(frep)
                                print(f"  [FULL-81 round {rnd + 1}] {fs}", flush=True)
                                if fgp == ftg and ftg >= 8:
                                    shutil.copy2(onnx_p, out_dir / "policy_best_8of8.onnx")

    print(f"[distill] done | best_round={best_round} best_score={best_score:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

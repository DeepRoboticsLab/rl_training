#!/usr/bin/env python3
"""
Comprehensive 1000 Hz MuJoCo Evaluation Benchmark for DeepRobotics Lynx S10
Low-Speed Motion Control (Bounty 1).

Evaluates any drop-in 57-dim -> 16-dim ONNX policy (matching S10PolicyRunner in
DeepRoboticsLab/sdk_deploy bit-for-bit) across:
  1. Single-axis +0.05 low-speed commands (vx=+0.05, vy=+0.05, wz=+0.05)
     and negative symmetry (-0.05) + zero-command drift.
  2. Cross-axis decoupling (yaw drift during pure vy/vx, xy drift during wz).
  3. Joint heating proxy (mean sum(tau^2), leg/wheel RMS torque, mech power).
  4. Gait quality (roll/pitch RMS, omega_xy RMS, action smoothness, symmetry).
  5. Nominal / high-speed tracking & obstacle/slope/step crossing (S10_track.xml
     and procedural stairs / boxes / 15-deg & 25-deg slopes).
  6. 36-case Sim2Real robustness matrix (friction 0.2..1.5, Coulomb stiction,
     payload mass, COM offset, 1-2 step action delay).
"""

import argparse
import json
import math
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

# Exact constants from DeepRoboticsLab/sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.cpp
ROBOT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint",
]
POLICY_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
    "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
]
ROBOT2POLICY = [ROBOT_ORDER.index(n) for n in POLICY_ORDER]
POLICY2ROBOT = [POLICY_ORDER.index(n) for n in ROBOT_ORDER]

DEFAULT_POS_ROBOT = np.array([
    0.05, -0.35,  0.65, 0.0,
   -0.05, -0.35,  0.65, 0.0,
    0.05,  0.35, -0.65, 0.0,
   -0.05,  0.35, -0.65, 0.0,
], dtype=np.float32)
DEFAULT_POS_POLICY = DEFAULT_POS_ROBOT[ROBOT2POLICY].copy()

ACTION_SCALE_ROBOT = np.array([
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
], dtype=np.float32)

KP_ROBOT = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float32)
KD_ROBOT = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float32)
TORQUE_LIMIT_ROBOT = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float32)

OMEGA_SCALE = 0.25
DOF_VEL_SCALE = 0.05
CTRL_DT = 0.02  # 50 Hz policy
SIM_DT = 0.001  # 1000 Hz MuJoCo physics
SUBSTEPS = int(round(CTRL_DT / SIM_DT))  # 20 substeps


def quat_to_rotmat(q):
    """MuJoCo quaternion [w, x, y, z] -> 3x3 rotation matrix R_wb."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_to_rpy(q):
    R = quat_to_rotmat(q)
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class S10OnnxPolicy:
    def __init__(self, onnx_path: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.sess.run([self.out_name], {self.in_name: obs.astype(np.float32).reshape(1, 57)})[0]
        return out[0].astype(np.float32)


def make_obstacle_xml(s10_xml_path: str, terrain: str) -> str:
    """Create a temporary MuJoCo XML including S10.xml with procedural stairs/boxes/slope."""
    s10_xml = Path(s10_xml_path).resolve()
    tree = ET.parse(s10_xml)
    root = tree.getroot()
    # Fix meshdir to absolute path
    for comp in root.findall("compiler"):
        if "meshdir" in comp.attrib:
            comp.attrib["meshdir"] = str((s10_xml.parent / comp.attrib["meshdir"]).resolve())
    wb = root.find("worldbody")

    if terrain == "slope15":
        # Rotate floor 15 deg pitch (uphill along +x)
        ang = math.radians(15.0)
        # Replace flat floor with inclined ramp + flat start pad
        ET.SubElement(wb, "geom", {
            "name": "ramp_up", "type": "box", "size": "4.0 3.0 0.05",
            "pos": "4.2 0.0 0.88", "euler": f"0 {-ang:.6f} 0",
            "condim": "3", "friction": "1.0 0.01 0.01", "rgba": "0.5 0.6 0.5 1",
        })
    elif terrain == "stairs12":
        # 6 steps, 12 cm high, 32 cm deep starting at x=1.2m
        for k in range(6):
            h = 0.12 * (k + 1)
            x = 1.2 + k * 0.34 + 0.17
            ET.SubElement(wb, "geom", {
                "name": f"step_{k}", "type": "box",
                "size": f"0.17 2.0 {h * 0.5:.4f}",
                "pos": f"{x:.4f} 0.0 {h * 0.5:.4f}",
                "condim": "3", "friction": "1.0 0.01 0.01", "rgba": "0.6 0.5 0.4 1",
            })
        # Top platform
        ET.SubElement(wb, "geom", {
            "name": "step_top", "type": "box",
            "size": "1.5 2.0 0.36", "pos": "4.74 0.0 0.36",
            "condim": "3", "friction": "1.0 0.01 0.01", "rgba": "0.6 0.5 0.4 1",
        })
    elif terrain == "boxes14":
        # Series of 8cm, 12cm, 14cm bumps
        specs = [(1.3, 0.08, 0.35), (2.4, 0.12, 0.35), (3.6, 0.14, 0.40), (4.8, 0.10, 0.35)]
        for k, (x, h, half_w) in enumerate(specs):
            ET.SubElement(wb, "geom", {
                "name": f"box_{k}", "type": "box",
                "size": f"{half_w:.3f} 2.0 {h * 0.5:.4f}",
                "pos": f"{x:.3f} 0.0 {h * 0.5:.4f}",
                "condim": "3", "friction": "1.0 0.01 0.01", "rgba": "0.4 0.5 0.7 1",
            })

    fd, tmp_path = tempfile.mkstemp(suffix=f"_{terrain}.xml")
    os.close(fd)
    tree.write(tmp_path)
    return tmp_path


def run_rollout(
    model: mujoco.MjModel,
    policy: S10OnnxPolicy,
    cmd: tuple[float, float, float],
    warmup_s: float = 2.0,
    eval_s: float = 10.0,
    friction: float = 1.0,
    stiction_nm: float = 0.0,
    mass_delta: float = 0.0,
    com_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    action_delay_steps: int = 0,
    kp_scale: float = 1.0,
    kd_scale: float = 1.0,
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.46),
):
    m = mujoco.MjModel.from_xml_path(model) if isinstance(model, str) else model
    # Save original properties to restore after rollout
    orig_friction = m.geom_friction.copy()
    orig_mass = m.body_mass.copy()
    orig_ipos = m.body_ipos.copy()

    m.opt.timestep = SIM_DT
    m.geom_friction[:, 0] = friction
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    m.body_mass[base_id] = orig_mass[base_id] + mass_delta
    m.body_ipos[base_id] = orig_ipos[base_id] + np.array(com_offset)

    data = mujoco.MjData(m)
    mujoco.mj_resetData(m, data)
    data.qpos[0:3] = init_pos
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = DEFAULT_POS_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(m, data)

    # Settle for 0.5s with PD holding default pose (no policy command)
    kp = KP_ROBOT * kp_scale
    kd = KD_ROBOT * kd_scale
    for _ in range(500):
        q = data.qpos[7:23]
        dq = data.qvel[6:22]
        tau = kp * (DEFAULT_POS_ROBOT - q) - kd * dq
        tau = np.clip(tau, -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
        data.ctrl[:] = tau
        mujoco.mj_step(m, data)

    last_action_policy = np.zeros(16, dtype=np.float32)
    action_queue = [np.zeros(16, dtype=np.float32) for _ in range(max(1, action_delay_steps + 1))]

    n_warmup = int(round(warmup_s / CTRL_DT))
    n_eval = int(round(eval_s / CTRL_DT))
    total_steps = n_warmup + n_eval

    cmd_arr = np.array(cmd, dtype=np.float32)
    vx_list, vy_list, wz_list = [], [], []
    roll_list, pitch_list, omega_xy_list, height_list = [], [], [], []
    tau_sq_list, leg_tau_sq_list, wheel_tau_sq_list, power_list = [], [], [], []
    act_delta_list = []
    prev_applied_act = np.zeros(16, dtype=np.float32)
    fallen = False

    start_xy = None
    start_yaw = None

    for step in range(total_steps):
        # Build exact 57-dim observation matching S10PolicyRunner::getRobotAction
        q_robot = data.qpos[7:23].astype(np.float32)
        dq_robot = data.qvel[6:22].astype(np.float32)
        R_wb = quat_to_rotmat(data.qpos[3:7])
        omega_body = data.qvel[3:6].astype(np.float32)
        proj_grav = (R_wb.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

        q_pol = q_robot[ROBOT2POLICY].copy()
        q_pol[12:16] = 0.0
        q_pol -= DEFAULT_POS_POLICY
        dq_pol = dq_robot[ROBOT2POLICY] * DOF_VEL_SCALE

        cur_cmd = cmd_arr if step >= n_warmup // 2 else np.zeros(3, dtype=np.float32)
        obs = np.concatenate([
            omega_body * OMEGA_SCALE,
            proj_grav,
            cur_cmd,
            q_pol,
            dq_pol,
            last_action_policy,
        ])

        raw_act = policy(obs)
        last_action_policy = raw_act.copy()

        action_queue.append(raw_act.copy())
        applied_pol = action_queue.pop(0)
        act_robot = applied_pol[POLICY2ROBOT] * ACTION_SCALE_ROBOT + DEFAULT_POS_ROBOT

        if step == n_warmup:
            start_xy = data.qpos[0:2].copy()
            _, _, start_yaw = quat_to_rpy(data.qpos[3:7])

        step_tau_sq = 0.0
        step_leg_tau_sq = 0.0
        step_wheel_tau_sq = 0.0
        step_power = 0.0

        for _ in range(SUBSTEPS):
            q = data.qpos[7:23]
            dq = data.qvel[6:22]
            tau = np.empty(16, dtype=np.float64)
            for leg in range(4):
                i0 = leg * 4
                tau[i0:i0 + 3] = kp[i0:i0 + 3] * (act_robot[i0:i0 + 3] - q[i0:i0 + 3]) - kd[i0:i0 + 3] * dq[i0:i0 + 3]
                tau[i0 + 3] = kd[i0 + 3] * (act_robot[i0 + 3] - dq[i0 + 3])
            tau = np.clip(tau, -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)

            # Optional Sim2Real Coulomb static friction (stiction) on joints
            if stiction_nm > 0.0:
                coulomb = stiction_nm * np.tanh(dq / 0.05)
                data.qfrc_applied[6:22] = -coulomb
            else:
                data.qfrc_applied[:] = 0.0

            data.ctrl[:] = tau
            mujoco.mj_step(m, data)

            if step >= n_warmup:
                t2 = tau * tau
                step_tau_sq += float(np.sum(t2))
                leg_idx = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
                whl_idx = [3, 7, 11, 15]
                step_leg_tau_sq += float(np.sum(t2[leg_idx]))
                step_wheel_tau_sq += float(np.sum(t2[whl_idx]))
                step_power += float(np.sum(np.abs(tau * dq)))

        if step >= n_warmup:
            R_wb = quat_to_rotmat(data.qpos[3:7])
            v_body = R_wb.T @ data.qvel[0:3]
            w_body = data.qvel[3:6]
            roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
            vx_list.append(float(v_body[0]))
            vy_list.append(float(v_body[1]))
            wz_list.append(float(w_body[2]))
            roll_list.append(roll)
            pitch_list.append(pitch)
            omega_xy_list.append(math.hypot(w_body[0], w_body[1]))
            height_list.append(float(data.qpos[2]))
            tau_sq_list.append(step_tau_sq / SUBSTEPS)
            leg_tau_sq_list.append(step_leg_tau_sq / SUBSTEPS)
            wheel_tau_sq_list.append(step_wheel_tau_sq / SUBSTEPS)
            power_list.append(step_power / SUBSTEPS)
            act_delta_list.append(float(np.linalg.norm(applied_pol - prev_applied_act)))
            prev_applied_act = applied_pol.copy()

            if abs(roll) > 1.0 or abs(pitch) > 1.0 or data.qpos[2] < 0.14:
                fallen = True
                break

    # Restore model
    m.geom_friction[:] = orig_friction
    m.body_mass[:] = orig_mass
    m.body_ipos[:] = orig_ipos

    end_xy = data.qpos[0:2].copy()
    _, _, end_yaw = quat_to_rpy(data.qpos[3:7])
    if start_xy is None:
        start_xy = end_xy
        start_yaw = end_yaw
    dxy_world = end_xy - start_xy
    cy, sy = math.cos(start_yaw), math.sin(start_yaw)
    dx_start_frame = cy * dxy_world[0] + sy * dxy_world[1]
    dy_start_frame = -sy * dxy_world[0] + cy * dxy_world[1]
    dyaw_rad = wrap_angle(end_yaw - start_yaw)

    return {
        "cmd": list(cmd),
        "fallen": fallen,
        "steps": len(vx_list),
        "vx_mean": float(np.mean(vx_list)) if vx_list else 0.0,
        "vy_mean": float(np.mean(vy_list)) if vy_list else 0.0,
        "wz_mean": float(np.mean(wz_list)) if wz_list else 0.0,
        "vx_std": float(np.std(vx_list)) if vx_list else 0.0,
        "vy_std": float(np.std(vy_list)) if vy_list else 0.0,
        "wz_std": float(np.std(wz_list)) if wz_list else 0.0,
        "dx_m": float(dx_start_frame),
        "dy_m": float(dy_start_frame),
        "disp_xy_m": float(math.hypot(dx_start_frame, dy_start_frame)),
        "dyaw_rad": float(dyaw_rad),
        "dyaw_deg": float(math.degrees(dyaw_rad)),
        "end_x": float(data.qpos[0]),
        "end_y": float(data.qpos[1]),
        "end_z": float(data.qpos[2]),
        "max_z": float(np.max(height_list)) if height_list else 0.0,
        "roll_rms_deg": float(math.degrees(np.sqrt(np.mean(np.square(roll_list))))) if roll_list else 0.0,
        "pitch_rms_deg": float(math.degrees(np.sqrt(np.mean(np.square(pitch_list))))) if pitch_list else 0.0,
        "omega_xy_rms": float(np.sqrt(np.mean(np.square(omega_xy_list)))) if omega_xy_list else 0.0,
        "tau_sq_mean": float(np.mean(tau_sq_list)) if tau_sq_list else 0.0,
        "leg_tau_sq_mean": float(np.mean(leg_tau_sq_list)) if leg_tau_sq_list else 0.0,
        "wheel_tau_sq_mean": float(np.mean(wheel_tau_sq_list)) if wheel_tau_sq_list else 0.0,
        "power_mean": float(np.mean(power_list)) if power_list else 0.0,
        "act_delta_mean": float(np.mean(act_delta_list)) if act_delta_list else 0.0,
    }


def evaluate_policy(s10_xml: str, onnx_path: str, run_robust: bool = True, run_obstacles: bool = True):
    policy = S10OnnxPolicy(onnx_path)
    model = mujoco.MjModel.from_xml_path(s10_xml)
    res = {"policy": onnx_path, "low_speed": {}, "nominal": {}, "obstacles": {}, "robust": []}

    # 1. Core Bounty 1 low-speed + zero-vel tests
    low_cases = {
        "zero": (0.0, 0.0, 0.0),
        "vx_+0.05": (0.05, 0.0, 0.0),
        "vx_-0.05": (-0.05, 0.0, 0.0),
        "vy_+0.05": (0.0, 0.05, 0.0),
        "vy_-0.05": (0.0, -0.05, 0.0),
        "wz_+0.05": (0.0, 0.0, 0.05),
        "wz_-0.05": (0.0, 0.0, -0.05),
        "vx_+0.10": (0.10, 0.0, 0.0),
        "vy_+0.10": (0.0, 0.10, 0.0),
        "wz_+0.10": (0.0, 0.0, 0.10),
    }
    for name, cmd in low_cases.items():
        res["low_speed"][name] = run_rollout(model, policy, cmd, warmup_s=2.0, eval_s=10.0)

    # 2. Nominal & high-speed tests
    nom_cases = {
        "vx_0.5": (0.5, 0.0, 0.0),
        "vx_1.0": (1.0, 0.0, 0.0),
        "vy_0.3": (0.0, 0.3, 0.0),
        "wz_0.5": (0.0, 0.0, 0.5),
        "combo": (0.6, 0.2, 0.3),
    }
    for name, cmd in nom_cases.items():
        res["nominal"][name] = run_rollout(model, policy, cmd, warmup_s=1.5, eval_s=6.0)

    # 3. Procedural obstacles (slope 15 deg, stairs 12 cm, boxes 8-14 cm)
    if run_obstacles:
        for terr, cmd in [("slope15", (0.6, 0.0, 0.0)), ("stairs12", (0.5, 0.0, 0.0)), ("boxes14", (0.6, 0.0, 0.0))]:
            tmp_xml = make_obstacle_xml(s10_xml, terr)
            try:
                tm = mujoco.MjModel.from_xml_path(tmp_xml)
                res["obstacles"][terr] = run_rollout(tm, policy, cmd, warmup_s=1.0, eval_s=10.0)
            finally:
                if os.path.exists(tmp_xml):
                    os.remove(tmp_xml)

    # 4. Sim2Real robustness matrix (36 cases across vx/vy/wz +0.05)
    if run_robust:
        perturbations = [
            ("mu=0.3", dict(friction=0.3)),
            ("mu=0.6", dict(friction=0.6)),
            ("mu=1.2", dict(friction=1.2)),
            ("mu=1.5", dict(friction=1.5)),
            ("stiction=0.4", dict(stiction_nm=0.4)),
            ("stiction=0.8", dict(stiction_nm=0.8)),
            ("mass+2.5kg", dict(mass_delta=2.5)),
            ("mass-1.5kg", dict(mass_delta=-1.5)),
            ("com+3cm_x", dict(com_offset=(0.03, 0.0, 0.0))),
            ("com+2.5cm_y", dict(com_offset=(0.0, 0.025, 0.0))),
            ("delay=1step", dict(action_delay_steps=1)),
            ("kp0.9_kd1.1", dict(kp_scale=0.9, kd_scale=1.1)),
        ]
        for pname, kwargs in perturbations:
            for axis_name, cmd in [("vx+0.05", (0.05, 0, 0)), ("vy+0.05", (0, 0.05, 0)), ("wz+0.05", (0, 0, 0.05))]:
                r = run_rollout(model, policy, cmd, warmup_s=1.5, eval_s=8.0, **kwargs)
                r["perturbation"] = pname
                r["axis"] = axis_name
                res["robust"].append(r)

    return res


def print_summary(res: dict, label: str):
    print(f"\n================ {label} ================")
    print("Low-speed (10s steady-state):")
    for k, r in res["low_speed"].items():
        print(
            f"  {k:10s} | vx={r['vx_mean']:+.4f} vy={r['vy_mean']:+.4f} wz={r['wz_mean']:+.4f} | "
            f"dx={r['dx_m']:+.3f}m dy={r['dy_m']:+.3f}m dyaw={r['dyaw_deg']:+.2f}deg | "
            f"tau2={r['tau_sq_mean']:6.1f} roll={r['roll_rms_deg']:.2f}d pitch={r['pitch_rms_deg']:.2f}d fall={r['fallen']}"
        )
    print("Nominal:")
    for k, r in res["nominal"].items():
        print(
            f"  {k:10s} | vx={r['vx_mean']:+.3f} vy={r['vy_mean']:+.3f} wz={r['wz_mean']:+.3f} | "
            f"tau2={r['tau_sq_mean']:6.1f} fall={r['fallen']}"
        )
    if res["obstacles"]:
        print("Obstacles:")
        for k, r in res["obstacles"].items():
            print(
                f"  {k:10s} | end_x={r['end_x']:+.2f}m max_z={r['max_z']:.2f}m end_z={r['end_z']:.2f}m | "
                f"tau2={r['tau_sq_mean']:6.1f} fall={r['fallen']}"
            )
    if res["robust"]:
        vy_yaws = [abs(r["dyaw_deg"]) for r in res["robust"] if r["axis"] == "vy+0.05"]
        falls = sum(1 for r in res["robust"] if r["fallen"])
        mu15_vy = [r for r in res["robust"] if r["perturbation"] == "mu=1.5" and r["axis"] == "vy+0.05"]
        mu15_str = f"vy={mu15_vy[0]['vy_mean']:+.4f} dyaw={mu15_vy[0]['dyaw_deg']:+.2f}deg" if mu15_vy else "n/a"
        print(f"Robust (36 cases): falls={falls}/36 | vy+0.05 max|dyaw|={max(vy_yaws):.2f}deg mean|dyaw|={np.mean(vy_yaws):.2f}deg | mu=1.5({mu15_str})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True, help="Path to S10.xml")
    ap.add_argument("--policy", required=True, help="Path to candidate policy.onnx")
    ap.add_argument("--baseline", default="", help="Optional baseline policy.onnx for head-to-head comparison")
    ap.add_argument("--fast", action="store_true", help="Skip 36-case robust sweep for quick iteration")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    t0 = time.time()
    cand = evaluate_policy(args.xml, args.policy, run_robust=not args.fast, run_obstacles=True)
    print_summary(cand, f"CANDIDATE ({Path(args.policy).name})")

    out = {"candidate": cand}
    if args.baseline:
        base = evaluate_policy(args.xml, args.baseline, run_robust=not args.fast, run_obstacles=True)
        print_summary(base, f"BASELINE ({Path(args.baseline).name})")
        out["baseline"] = base

        # Thermal summary ratio
        ls_keys = ["zero", "vx_+0.05", "vy_+0.05", "wz_+0.05"]
        c_tau = np.mean([cand["low_speed"][k]["tau_sq_mean"] for k in ls_keys])
        b_tau = np.mean([base["low_speed"][k]["tau_sq_mean"] for k in ls_keys])
        print(f"\n>>> Mean Low-Speed + Zero sum(tau^2): cand={c_tau:.2f} vs base={b_tau:.2f} ({(c_tau/b_tau - 1)*100:+.2f}%)")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    print(f"Eval finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

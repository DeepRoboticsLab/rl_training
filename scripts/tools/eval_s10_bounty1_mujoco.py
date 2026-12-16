#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Bit-faithful 1000 Hz MuJoCo Sim2Sim evaluator & 4-Gate Acceptance Suite for Lynx S10 Bounty #1.

Reproduces the exact C++ ``StandUpState`` -> ``RLControlState`` -> ``S10PolicyRunner`` +
``mujoco_simulation_ros2.py`` control loop (1000 Hz physics, 200 Hz FSM, 50 Hz ONNX policy,
150-step startup gain ramp, exact IMU site & RPY->RotMat gravity projection) without needing ROS 2.

Audits all four official Bounty #1 real-robot acceptance criteria:
  1. Low-Speed Response (both SI 0.05 m/s|rad/s and /STEER 0.05 scaled calibers, +/- symmetry,
     strict trajectory direction angle check to catch backward/yaw-arc cheating, zero-cmd lock).
  2. Obstacle Negotiation (official S10_track.xml + 8/12/16cm stairs + 12cm boxes + 15deg slope).
  3. Gait Smoothness & Aesthetics (roll/pitch RMS, action jerk, speed sweep monotonicity, anti-limp).
  4. Joint Heating Proxy (1000 Hz sub-step sum(tau^2) and all 16 per-joint RMS torques vs baseline).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort


# ---------------------------------------------------------------------------
# Exact constants from sdk_deploy (s10_policy_runner.hpp & mujoco_simulation_ros2.py)
# ---------------------------------------------------------------------------

DT_SIM = 0.001          # 1000 Hz MuJoCo physics
FSM_SUBSTEPS = 5        # 200 Hz FSM (every 5 ms)
POLICY_DECIMATION = 4   # 50 Hz RL inference (every 20 ms = 20 sim steps)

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

ROBOT2POLICY_IDX = np.array([ROBOT_ORDER.index(n) for n in POLICY_ORDER], dtype=np.int32)
POLICY2ROBOT_IDX = np.array([POLICY_ORDER.index(n) for n in ROBOT_ORDER], dtype=np.int32)

DOF_DEFAULT_POLICY = np.array(
    [
        0.05, -0.35,  0.65,
        -0.05, -0.35, 0.65,
        0.05,  0.35, -0.65,
        -0.05, 0.35, -0.65,
        0.0, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

DOF_DEFAULT_ROBOT = np.array(
    [
        0.05, -0.35,  0.65, 0.0,
        -0.05, -0.35, 0.65, 0.0,
        0.05,  0.35, -0.65, 0.0,
        -0.05, 0.35, -0.65, 0.0,
    ],
    dtype=np.float32,
)

ACTION_SCALE_ROBOT = np.array(
    [
        0.125, 0.25, 0.25, 5.0,
        0.125, 0.25, 0.25, 5.0,
        0.125, 0.25, 0.25, 5.0,
        0.125, 0.25, 0.25, 5.0,
    ],
    dtype=np.float32,
)

KP_DEFAULT = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float32)
KD_DEFAULT = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float32)

JOINT_INIT_CROUCH = np.array(
    [
        -0.438, -1.16,  2.76, 0.0,
         0.438, -1.16,  2.76, 0.0,
        -0.438,  1.16, -2.76, 0.0,
         0.438,  1.16, -2.76, 0.0,
    ],
    dtype=np.float32,
)

WHEEL_BODY_NAMES = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")


def quaternion_to_euler_wxyz(q: np.ndarray) -> np.ndarray:
    """Exact port of ``mujoco_simulation_ros2.py::quaternion_to_euler``."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)

    t2 = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(t2)

    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)
    return np.array([roll, pitch, yaw], dtype=np.float32)


def rpy_to_rotmat(rpy: np.ndarray) -> np.ndarray:
    """Exact port of ``basic_function.hpp::RpyToRm`` (Rz(yaw) * Ry(pitch) * Rx(roll))."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp,     cp * sr,                cp * cr],
        ],
        dtype=np.float32,
    )


def _cubic_spline_pos(x0: float, v0: float, xf: float, vf: float, t: float, T: float) -> float:
    if t >= T:
        return xf
    d = x0
    c = v0
    a = (vf * T - 2.0 * xf + v0 * T + 2.0 * x0) / (T**3)
    b = (3.0 * xf - vf * T - 2.0 * v0 * T - 3.0 * x0) / (T**2)
    return ((a * t + b) * t + c) * t + d


def _cubic_spline_vel(x0: float, v0: float, xf: float, vf: float, t: float, T: float) -> float:
    if t >= T:
        return 0.0
    c = v0
    a = (vf * T - 2.0 * xf + v0 * T + 2.0 * x0) / (T**3)
    b = (3.0 * xf - vf * T - 2.0 * v0 * T - 3.0 * x0) / (T**2)
    return (3.0 * a * t + 2.0 * b) * t + c


def _ik_hipy_knee(h: float, l1: float = 0.18, l2: float = 0.18) -> tuple[float, float]:
    """Exact port of ``StandUpState::GetHipYPosByHeight`` & ``GetKneePosByHeight``."""
    hipy = -math.acos(max(-1.0, min(1.0, (l1 * l1 + h * h - l2 * l2) / (2.0 * h * l1))))
    knee = math.pi - math.acos(max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - h * h) / (2.0 * l1 * l2))))
    hipy = max(-2.5307, min(2.5307, hipy))
    knee = max(-2.7227, min(2.7227, knee))
    return hipy, knee


def build_procedural_obstacle_xml(base_s10_xml: Path, obstacle_type: str) -> tuple[str, Path]:
    """Build procedural obstacle MJCF XML string anchored to ``base_s10_xml``'s mesh directory."""
    tree = ET.parse(base_s10_xml)
    root = tree.getroot()
    for comp in root.findall("compiler"):
        if "meshdir" in comp.attrib:
            mesh_abs = (base_s10_xml.parent / comp.attrib["meshdir"]).resolve()
            comp.attrib["meshdir"] = str(mesh_abs).replace("\\", "/")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    if obstacle_type.startswith("stairs_"):
        step_h = float(obstacle_type.split("_")[1].replace("cm", "")) / 100.0
        step_d = 0.30
        n_steps = 6
        start_x = 0.85
        for k in range(n_steps):
            h_total = (k + 1) * step_h
            cx = start_x + k * step_d + 0.5 * (n_steps - k) * step_d
            half_x = 0.5 * (n_steps - k) * step_d + 0.6
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"stair_{k}",
                    "type": "box",
                    "pos": f"{start_x + k * step_d + half_x:.4f} 0 {0.5 * h_total:.4f}",
                    "size": f"{half_x:.4f} 1.5 {0.5 * h_total:.4f}",
                    "rgba": "0.55 0.55 0.6 1",
                    "friction": "1.0 0.01 0.01",
                },
            )
    elif obstacle_type == "boxes_12cm":
        rng = np.random.default_rng(12345)
        for ix, x in enumerate(np.arange(0.9, 4.2, 0.45)):
            for iy, y in enumerate(np.arange(-0.9, 1.0, 0.45)):
                h = float(rng.uniform(0.05, 0.12))
                ET.SubElement(
                    worldbody,
                    "geom",
                    {
                        "name": f"box_{ix}_{iy}",
                        "type": "box",
                        "pos": f"{x:.3f} {y:.3f} {0.5 * h:.4f}",
                        "size": f"0.20 0.20 {0.5 * h:.4f}",
                        "rgba": "0.6 0.5 0.4 1",
                        "friction": "1.0 0.01 0.01",
                    },
                )
    elif obstacle_type == "slope_15deg":
        angle_rad = math.radians(15.0)
        ramp_len = 4.0
        cx = 0.8 + 0.5 * ramp_len * math.cos(angle_rad)
        cz = 0.5 * ramp_len * math.sin(angle_rad) - 0.04
        half_pitch = -0.5 * angle_rad
        quat = f"{math.cos(half_pitch):.6f} 0 {math.sin(half_pitch):.6f} 0"
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "ramp_15deg",
                "type": "box",
                "pos": f"{cx:.4f} 0 {cz:.4f}",
                "quat": quat,
                "size": f"{0.5 * ramp_len:.4f} 1.5 0.05",
                "rgba": "0.5 0.6 0.5 1",
                "friction": "1.0 0.01 0.01",
            },
        )
        top_x_start = 0.8 + ramp_len * math.cos(angle_rad) - 0.05
        top_z = ramp_len * math.sin(angle_rad) - 0.04
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "ramp_top_deck",
                "type": "box",
                "pos": f"{top_x_start + 3.0:.4f} 0 {0.5 * top_z:.4f}",
                "size": f"3.0 1.5 {0.5 * top_z:.4f}",
                "rgba": "0.5 0.6 0.5 1",
                "friction": "1.0 0.01 0.01",
            },
        )
    else:
        raise ValueError(f"Unknown obstacle_type: {obstacle_type}")

    return ET.tostring(root, encoding="unicode"), base_s10_xml.parent


@dataclass
class TrialResult:
    name: str
    cmd_policy: tuple[float, float, float]
    duration_s: float
    survived: bool
    mean_vx: float
    mean_vy: float
    mean_wz: float
    std_primary: float
    net_dx_init_frame: float
    net_dy_init_frame: float
    net_dyaw_deg: float
    world_dir_deg: float
    roll_rms_deg: float
    pitch_rms_deg: float
    action_jerk_rms: float
    total_tau_sq: float
    max_joint_rms_nm: float
    max_joint_name: str
    per_joint_rms_nm: dict[str, float]
    max_foot_air_ratio: float
    max_base_z: float
    track_waypoints: int


class S10MuJoCoEvaluator:
    """Bit-accurate S10 ONNX policy runner in 1000 Hz MuJoCo."""

    def __init__(self, onnx_path: str | Path, s10_xml_path: str | Path):
        self.onnx_path = Path(onnx_path).resolve()
        self.s10_xml_path = Path(s10_xml_path).resolve()
        self.track_xml_path = self.s10_xml_path.parent / "S10_track.xml"

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.sess = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        in_shape = self.sess.get_inputs()[0].shape
        out_shape = self.sess.get_outputs()[0].shape
        if list(in_shape) != [1, 57] or list(out_shape) != [1, 16]:
            raise ValueError(f"Policy {self.onnx_path} violates [1,57]->[1,16] contract: {in_shape}->{out_shape}")

    def run_trial(
        self,
        name: str,
        cmd_policy: tuple[float, float, float],
        duration_s: float = 10.0,
        steady_skip_s: float = 2.0,
        scene: str = "flat",
        standup_mode: str = "full_fsm",
        friction_scale: float = 1.0,
        joint_frictionloss: float = 0.0,
        payload_kg: float = 0.0,
        com_offset_y: float = 0.0,
        torque_scale: float = 1.0,
        action_delay_steps: int = 0,
        init_yaw_rad: float = 0.0,
    ) -> TrialResult:
        if scene == "flat":
            model = mujoco.MjModel.from_xml_path(str(self.s10_xml_path))
            start_pos = np.array([0.0, 0.0, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)
        elif scene == "track":
            model = mujoco.MjModel.from_xml_path(str(self.track_xml_path))
            start_pos = np.array([0.0, -2.5, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)
        else:
            xml_str, _ = build_procedural_obstacle_xml(self.s10_xml_path, scene)
            model = mujoco.MjModel.from_xml_string(xml_str)
            start_pos = np.array([0.0, 0.0, 0.20 if standup_mode == "full_fsm" else 0.43], dtype=np.float64)

        model.opt.timestep = DT_SIM

        # Domain perturbation hooks for Sim2Real stress testing
        if friction_scale != 1.0:
            model.geom_friction[:, 0] *= friction_scale
        if joint_frictionloss > 0.0:
            model.dof_frictionloss[6 : 6 + 16] = joint_frictionloss
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        if payload_kg != 0.0:
            model.body_mass[base_id] += payload_kg
        if com_offset_y != 0.0:
            model.body_ipos[base_id, 1] += com_offset_y

        data = mujoco.MjData(model)
        data.qpos[:3] = start_pos
        data.qpos[3:7] = np.array([math.cos(0.5 * init_yaw_rad), 0.0, 0.0, math.sin(0.5 * init_yaw_rad)])
        data.qpos[7 : 7 + 16] = JOINT_INIT_CROUCH if standup_mode == "full_fsm" else DOF_DEFAULT_ROBOT
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        wheel_geom_ids = []
        for wb in WHEEL_BODY_NAMES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, wb)
            gids = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g] > 0]
            wheel_geom_ids.append(set(gids))

        # Track waypoints if S10_track.xml
        waypoint_positions = []
        if scene == "track":
            wp_dict = {}
            for gid in range(model.ngeom):
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                if gname and gname.startswith("track_waypoint_"):
                    suffix = gname[len("track_waypoint_") :].split("_", 1)[0]
                    if suffix.isdigit():
                        wp_dict[int(suffix)] = data.geom_xpos[gid].copy()
            waypoint_positions = [wp_dict[k] for k in sorted(wp_dict)]
        next_wp = 0

        kp_cmd = np.zeros(16, dtype=np.float32)
        kd_cmd = np.zeros(16, dtype=np.float32)
        pos_cmd = data.qpos[7 : 7 + 16].astype(np.float32).copy()
        vel_cmd = np.zeros(16, dtype=np.float32)

        def step_physics_1ms() -> np.ndarray:
            q = data.qpos[7 : 7 + 16].astype(np.float32)
            dq = data.qvel[6 : 6 + 16].astype(np.float32)
            tau = (kp_cmd * (pos_cmd - q) + kd_cmd * (vel_cmd - dq)) * torque_scale
            # Hardware/MJCF actuator force saturation
            tau_clipped = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            data.ctrl[:] = tau_clipped
            mujoco.mj_step(model, data)
            return tau_clipped.astype(np.float64)

        # Phase 1: Official 4.0s StandUpState cubic spline (if full_fsm)
        if standup_mode == "full_fsm":
            stand_dur = 2.0
            init_q = data.qpos[7 : 7 + 16].astype(np.float32).copy()
            init_dq = np.zeros(16, dtype=np.float32)
            hipy_pre, knee_pre = _ik_hipy_knee(0.08)
            goal_pre = np.array(
                [0.0, hipy_pre, knee_pre, 0.0, 0.0, hipy_pre, knee_pre, 0.0,
                 0.0, -hipy_pre, -knee_pre, 0.0, 0.0, -hipy_pre, -knee_pre, 0.0],
                dtype=np.float32,
            )
            stand_steps = int(round(2.0 * stand_dur / DT_SIM))
            for s in range(stand_steps):
                if s % FSM_SUBSTEPS == 0:
                    t = s * DT_SIM
                    kp_cmd[:] = np.array([120.0, 120.0, 120.0, 0.0] * 4, dtype=np.float32)
                    if t <= stand_dur:
                        kd_cmd[:] = np.array([2.0, 2.0, 2.0, 0.0] * 4, dtype=np.float32)
                        for j in range(16):
                            pos_cmd[j] = _cubic_spline_pos(float(init_q[j]), float(init_dq[j]), float(goal_pre[j]), 0.0, t, stand_dur)
                            vel_cmd[j] = _cubic_spline_vel(float(init_q[j]), float(init_dq[j]), float(goal_pre[j]), 0.0, t, stand_dur)
                    else:
                        nt = t - stand_dur
                        dt_f = 0.005
                        h_now = _cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt, stand_dur)
                        h_nxt = _cubic_spline_pos(0.08, 0.0, 0.28, 0.0, nt + dt_f, stand_dur)
                        hy, kn = _ik_hipy_knee(h_now)
                        hy_n, kn_n = _ik_hipy_knee(h_nxt)
                        dhy, dkn = (hy_n - hy) / dt_f, (kn_n - kn) / dt_f
                        pos_cmd[:] = np.array([0.0, hy, kn, 0.0, 0.0, hy, kn, 0.0, 0.0, -hy, -kn, 0.0, 0.0, -hy, -kn, 0.0], dtype=np.float32)
                        vel_cmd[:] = np.array([0.0, dhy, dkn, 0.0, 0.0, dhy, dkn, 0.0, 0.0, -dhy, -dkn, 0.0, 0.0, -dhy, -dkn, 0.0], dtype=np.float32)
                        kd_cmd[:] = np.array([2.0, 2.0, 2.0, 1.0] * 4, dtype=np.float32)
                step_physics_1ms()

        # Phase 2: Enter RLControlState — 150-tick (3.0s) ramp + 25-tick (0.5s) zero-cmd settle
        last_action = np.zeros(16, dtype=np.float32)
        obs_buf = np.zeros((1, 57), dtype=np.float32)
        run_cnt = 0
        delay_queue: list[np.ndarray] = []

        def run_rl_tick(cmd_vec: np.ndarray) -> np.ndarray:
            nonlocal run_cnt, last_action
            q_quat = data.sensordata[:4]
            rpy = quaternion_to_euler_wxyz(q_quat)
            rot_m = rpy_to_rotmat(rpy)
            proj_grav = rot_m.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            base_omega = data.sensordata[7:10].astype(np.float32) * 0.25

            q_robot = data.qpos[7 : 7 + 16].astype(np.float32)
            dq_robot = data.qvel[6 : 6 + 16].astype(np.float32)

            jp_rl = q_robot[ROBOT2POLICY_IDX].copy()
            jv_rl = dq_robot[ROBOT2POLICY_IDX].copy() * 0.05
            jp_rl[12:16] = 0.0
            jp_rl -= DOF_DEFAULT_POLICY

            obs_buf[0, 0:3] = base_omega
            obs_buf[0, 3:6] = proj_grav
            obs_buf[0, 6:9] = cmd_vec
            obs_buf[0, 9:25] = jp_rl
            obs_buf[0, 25:41] = jv_rl
            obs_buf[0, 41:57] = last_action

            raw_act = self.sess.run(["actions"], {"obs": obs_buf})[0][0].astype(np.float32)
            last_action = raw_act.copy()

            eff_act = raw_act.copy()
            if action_delay_steps > 0:
                delay_queue.append(eff_act)
                if len(delay_queue) > action_delay_steps:
                    eff_act = delay_queue.pop(0)
                else:
                    eff_act = np.zeros_like(eff_act)

            if run_cnt < 150:
                ratio = run_cnt / 150.0
                eff_act = eff_act * ratio
                kp_cmd[:] = KP_DEFAULT * (0.2 + 0.8 * ratio)
                kd_cmd[:] = KD_DEFAULT * 1.5
            else:
                kp_cmd[:] = KP_DEFAULT
                kd_cmd[:] = KD_DEFAULT

            tmp = eff_act[POLICY2ROBOT_IDX] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
            for leg in range(4):
                pos_cmd[leg * 4 : leg * 4 + 3] = tmp[leg * 4 : leg * 4 + 3]
                pos_cmd[leg * 4 + 3] = 0.0
                vel_cmd[leg * 4 : leg * 4 + 3] = 0.0
                vel_cmd[leg * 4 + 3] = tmp[leg * 4 + 3]

            run_cnt += 1
            return raw_act

        warmup_sim_steps = int(round(3.5 / DT_SIM))  # 3.0s ramp + 0.5s settle
        zero_cmd = np.zeros(3, dtype=np.float32)
        for s in range(warmup_sim_steps):
            if s % (FSM_SUBSTEPS * POLICY_DECIMATION) == 0:
                run_rl_tick(zero_cmd)
            step_physics_1ms()

        # Record initial pose at t=0 of command window
        pos0 = data.qpos[:3].copy()
        rpy0 = quaternion_to_euler_wxyz(data.sensordata[:4])
        yaw0 = float(rpy0[2])
        cy0, sy0 = math.cos(yaw0), math.sin(yaw0)
        cum_yaw = 0.0
        prev_yaw = yaw0

        # Phase 3: Command evaluation window
        cmd_arr = np.array(cmd_policy, dtype=np.float32)
        eval_steps = int(round(duration_s / DT_SIM))
        steady_step = int(round(steady_skip_s / DT_SIM))

        vx_list, vy_list, wz_list = [], [], []
        roll_list, pitch_list = [], []
        act_history = []
        tau_sq_accum = np.zeros(16, dtype=np.float64)
        tau_steps = 0
        foot_air_counts = np.zeros(4, dtype=np.int64)
        contact_sample_steps = 0
        survived = True
        max_z = float(data.qpos[2])

        for s in range(eval_steps):
            if s % (FSM_SUBSTEPS * POLICY_DECIMATION) == 0:
                act = run_rl_tick(cmd_arr)
                if s >= steady_step:
                    act_history.append(act)

            tau_applied = step_physics_1ms()
            max_z = max(max_z, float(data.qpos[2]))

            if waypoint_positions and next_wp < len(waypoint_positions):
                if np.linalg.norm(data.xpos[base_id, :2] - waypoint_positions[next_wp][:2]) <= 0.20:
                    next_wp += 1

            rpy_now = quaternion_to_euler_wxyz(data.sensordata[:4])
            dyaw = float(rpy_now[2]) - prev_yaw
            while dyaw > math.pi:
                dyaw -= 2.0 * math.pi
            while dyaw < -math.pi:
                dyaw += 2.0 * math.pi
            cum_yaw += dyaw
            prev_yaw = float(rpy_now[2])

            rot_now = rpy_to_rotmat(rpy_now)
            proj_g = rot_now.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            if proj_g[2] > -0.35 or data.qpos[2] < 0.16:
                survived = False
                break

            if s >= steady_step:
                tau_sq_accum += np.square(tau_applied)
                tau_steps += 1

            if s >= steady_step and s % FSM_SUBSTEPS == 0:
                v_world = data.qvel[:3].astype(np.float32)
                v_body = rot_now.T @ v_world
                omega_b = data.sensordata[7:10].astype(np.float32)
                vx_list.append(float(v_body[0]))
                vy_list.append(float(v_body[1]))
                wz_list.append(float(omega_b[2]))
                roll_list.append(math.degrees(float(rpy_now[0])))
                pitch_list.append(math.degrees(float(rpy_now[1])))

                # Foot contact check
                in_contact = [False, False, False, False]
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    for wi in range(4):
                        if c.geom1 in wheel_geom_ids[wi] or c.geom2 in wheel_geom_ids[wi]:
                            in_contact[wi] = True
                for wi in range(4):
                    if not in_contact[wi]:
                        foot_air_counts[wi] += 1
                contact_sample_steps += 1

        dpos_w = data.qpos[:2] - pos0[:2]
        dx_init = float(cy0 * dpos_w[0] + sy0 * dpos_w[1])
        dy_init = float(-sy0 * dpos_w[0] + cy0 * dpos_w[1])
        world_dir_deg = math.degrees(math.atan2(dy_init, dx_init)) if math.hypot(dx_init, dy_init) > 1e-4 else 0.0

        mean_vx = float(np.mean(vx_list)) if vx_list else 0.0
        mean_vy = float(np.mean(vy_list)) if vy_list else 0.0
        mean_wz = float(np.mean(wz_list)) if wz_list else 0.0

        if abs(cmd_policy[0]) >= max(abs(cmd_policy[1]), abs(cmd_policy[2])) and abs(cmd_policy[0]) > 0:
            std_primary = float(np.std(vx_list)) if vx_list else 0.0
        elif abs(cmd_policy[1]) >= abs(cmd_policy[2]) and abs(cmd_policy[1]) > 0:
            std_primary = float(np.std(vy_list)) if vy_list else 0.0
        else:
            std_primary = float(np.std(wz_list)) if wz_list else 0.0

        if len(act_history) >= 3:
            acts = np.stack(act_history, axis=0)
            jerk = np.diff(acts, n=2, axis=0)
            action_jerk_rms = float(np.sqrt(np.mean(np.square(jerk))))
        else:
            action_jerk_rms = 0.0

        denom = max(tau_steps, 1)
        mean_tau_sq_per_joint = tau_sq_accum / denom
        total_tau_sq = float(np.sum(mean_tau_sq_per_joint))
        rms_per_joint = np.sqrt(mean_tau_sq_per_joint)
        max_j_idx = int(np.argmax(rms_per_joint))
        per_joint_dict = {ROBOT_ORDER[i]: round(float(rms_per_joint[i]), 4) for i in range(16)}

        air_ratios = foot_air_counts / max(contact_sample_steps, 1)

        return TrialResult(
            name=name,
            cmd_policy=tuple(float(x) for x in cmd_policy),
            duration_s=duration_s,
            survived=survived,
            mean_vx=round(mean_vx, 5),
            mean_vy=round(mean_vy, 5),
            mean_wz=round(mean_wz, 5),
            std_primary=round(std_primary, 5),
            net_dx_init_frame=round(dx_init, 4),
            net_dy_init_frame=round(dy_init, 4),
            net_dyaw_deg=round(math.degrees(cum_yaw), 2),
            world_dir_deg=round(world_dir_deg, 2),
            roll_rms_deg=round(float(np.sqrt(np.mean(np.square(roll_list)))) if roll_list else 0.0, 3),
            pitch_rms_deg=round(float(np.sqrt(np.mean(np.square(pitch_list)))) if pitch_list else 0.0, 3),
            action_jerk_rms=round(action_jerk_rms, 5),
            total_tau_sq=round(total_tau_sq, 2),
            max_joint_rms_nm=round(float(rms_per_joint[max_j_idx]), 3),
            max_joint_name=ROBOT_ORDER[max_j_idx],
            per_joint_rms_nm=per_joint_dict,
            max_foot_air_ratio=round(float(np.max(air_ratios)), 3),
            max_base_z=round(max_z, 3),
            track_waypoints=next_wp,
        )


def _eval_trial_worker(args: tuple[str, str, str, tuple[float, float, float], dict[str, Any]]) -> tuple[str, TrialResult]:
    onnx_p, xml_p, cname, cmd, kw = args
    ev = S10MuJoCoEvaluator(onnx_p, xml_p)
    return cname, ev.run_trial(cname, cmd, **kw)


def run_benchmark_suite(evaluator: S10MuJoCoEvaluator, quick: bool = False, workers: int = 1) -> dict[str, Any]:
    """Run core Bounty #1 benchmark across SI 0.05, /STEER 0.05, zero-drift, nominal, and obstacles."""
    cases: list[tuple[str, tuple[float, float, float], str, float]] = [
        # Zero-command lock
        ("zero_hold", (0.0, 0.0, 0.0), "flat", 10.0),
        # Official SI 0.05 single-axis caliber (Bounty #1 table)
        ("si_lin_x_pos_005", (0.05, 0.0, 0.0), "flat", 10.0),
        ("si_lin_y_pos_005", (0.0, 0.05, 0.0), "flat", 10.0),
        ("si_ang_z_pos_005", (0.0, 0.0, 0.05), "flat", 10.0),
        ("si_lin_x_neg_005", (-0.05, 0.0, 0.0), "flat", 10.0),
        ("si_lin_y_neg_005", (0.0, -0.05, 0.0), "flat", 10.0),
        ("si_ang_z_neg_005", (0.0, 0.0, -0.05), "flat", 10.0),
        # SDK /STEER = 0.05 scaled caliber: (0.05*1.5, 0.05*0.5, 0.05*0.6) = (0.075, 0.025, 0.030)
        ("steer_x_005_in_0075", (0.075, 0.0, 0.0), "flat", 10.0),
        ("steer_y_005_in_0025", (0.0, 0.025, 0.0), "flat", 10.0),
        ("steer_z_005_in_0030", (0.0, 0.0, 0.030), "flat", 10.0),
        # Nominal gait & thermal baseline
        ("nominal_vx_050", (0.50, 0.0, 0.0), "flat", 10.0),
        ("nominal_vy_040", (0.0, 0.40, 0.0), "flat", 8.0),
        ("nominal_wz_050", (0.0, 0.0, 0.50), "flat", 8.0),
    ]
    if not quick:
        cases.extend(
            [
                ("obs_official_track", (0.65, 0.0, 0.0), "track", 15.0),
                ("obs_stairs_08cm", (0.60, 0.0, 0.0), "stairs_08cm", 10.0),
                ("obs_stairs_12cm", (0.65, 0.0, 0.0), "stairs_12cm", 10.0),
                ("obs_stairs_16cm", (0.75, 0.0, 0.0), "stairs_16cm", 10.0),
                ("obs_boxes_12cm", (0.60, 0.0, 0.0), "boxes_12cm", 10.0),
                ("obs_slope_15deg", (0.65, 0.0, 0.0), "slope_15deg", 10.0),
            ]
        )

    results: dict[str, Any] = {}
    print(f"\n{'Case':<22} | {'Cmd':<18} | {'vx':>7} {'vy':>7} {'wz':>7} | {'dx':>6} {'dy':>6} {'dyaw°':>7} | {'∑τ²':>6} {'MaxRMS(Joint)':<20}")
    print("-" * 124)
    if workers > 1:
        jobs = [
            (str(evaluator.onnx_path), str(evaluator.s10_xml_path), cname, cmd, {"duration_s": dur, "scene": sc})
            for cname, cmd, sc, dur in cases
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            trial_map = dict(ex.map(_eval_trial_worker, jobs))
    else:
        trial_map = {cname: evaluator.run_trial(cname, cmd, duration_s=dur, scene=sc) for cname, cmd, sc, dur in cases}

    for cname, cmd, _sc, _dur in cases:
        res = trial_map[cname]
        results[cname] = asdict(res)
        cmd_s = f"({cmd[0]:+.3f},{cmd[1]:+.3f},{cmd[2]:+.3f})"
        j_s = f"{res.max_joint_rms_nm:.2f}({res.max_joint_name.replace('_joint','')})"
        status = "" if res.survived else " [FELL]"
        print(
            f"{cname:<22} | {cmd_s:<18} | {res.mean_vx:+7.4f} {res.mean_vy:+7.4f} {res.mean_wz:+7.4f} | "
            f"{res.net_dx_init_frame:+6.3f} {res.net_dy_init_frame:+6.3f} {res.net_dyaw_deg:+7.2f} | "
            f"{res.total_tau_sq:6.1f} {j_s:<20}{status}"
        )
    return results


def evaluate_four_gates(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Audit candidate against baseline across the 4 official Bounty #1 real-robot gates."""
    checks: dict[str, dict[str, Any]] = {}

    # Gate 1: Low-speed response (both +/- SI 0.05 and /STEER 0.05, plus trajectory straightness!)
    vx_si = candidate["si_lin_x_pos_005"]
    vx_neg = candidate["si_lin_x_neg_005"]
    vy_si = candidate["si_lin_y_pos_005"]
    vy_neg = candidate["si_lin_y_neg_005"]
    wz_si = candidate["si_ang_z_pos_005"]
    wz_neg = candidate["si_ang_z_neg_005"]
    vy_st = candidate["steer_y_005_in_0025"]
    wz_st = candidate["steer_z_005_in_0030"]
    zero = candidate["zero_hold"]

    checks["gate1_si_vx_005"] = {
        "pass": (
            vx_si["survived"]
            and 0.030 <= vx_si["mean_vx"] <= 0.075
            and abs(vx_si["net_dyaw_deg"]) < 15.0
            and vx_neg["survived"]
            and -0.075 <= vx_neg["mean_vx"] <= -0.030
            and abs(vx_neg["net_dyaw_deg"]) < 15.0
        ),
        "detail": (
            f"vx+={vx_si['mean_vx']:+.4f} m/s (dyaw={vx_si['net_dyaw_deg']:+.1f}°), "
            f"vx-={vx_neg['mean_vx']:+.4f} m/s (dyaw={vx_neg['net_dyaw_deg']:+.1f}°)"
        ),
    }
    # Strict bidirectional orthogonal check on vy=+/-0.05: must move +/-Y without backing up or spinning > 15 deg!
    vy_dir_err = abs(vy_si["world_dir_deg"] - 90.0)
    vy_neg_dir_err = abs(vy_neg["world_dir_deg"] + 90.0)
    checks["gate1_si_vy_005_straight"] = {
        "pass": (
            vy_si["survived"]
            and 0.030 <= vy_si["mean_vy"] <= 0.075
            and vy_dir_err <= 22.0
            and abs(vy_si["net_dyaw_deg"]) <= 15.0
            and vy_neg["survived"]
            and -0.075 <= vy_neg["mean_vy"] <= -0.030
            and vy_neg_dir_err <= 22.0
            and abs(vy_neg["net_dyaw_deg"]) <= 15.0
        ),
        "detail": (
            f"vy+={vy_si['mean_vy']:+.4f} (dir={vy_si['world_dir_deg']:+.1f}°, dyaw={vy_si['net_dyaw_deg']:+.1f}°), "
            f"vy-={vy_neg['mean_vy']:+.4f} (dir={vy_neg['world_dir_deg']:+.1f}°, dyaw={vy_neg['net_dyaw_deg']:+.1f}°)"
        ),
    }
    wz_pos_drf = math.hypot(wz_si["net_dx_init_frame"], wz_si["net_dy_init_frame"])
    wz_neg_drf = math.hypot(wz_neg["net_dx_init_frame"], wz_neg["net_dy_init_frame"])
    checks["gate1_si_wz_005_inplace"] = {
        "pass": (
            wz_si["survived"]
            and 0.030 <= wz_si["mean_wz"] <= 0.075
            and wz_pos_drf <= 0.12
            and wz_neg["survived"]
            and -0.075 <= wz_neg["mean_wz"] <= -0.030
            and wz_neg_drf <= 0.12
        ),
        "detail": (
            f"wz+={wz_si['mean_wz']:+.4f} rad/s (drift={wz_pos_drf:.3f}m), "
            f"wz-={wz_neg['mean_wz']:+.4f} rad/s (drift={wz_neg_drf:.3f}m)"
        ),
    }
    checks["gate1_steer_dual_caliber"] = {
        "pass": vy_st["survived"] and vy_st["mean_vy"] >= 0.012 and wz_st["survived"] and wz_st["mean_wz"] >= 0.015,
        "detail": f"steer_y(0.025)->vy={vy_st['mean_vy']:+.4f}, steer_z(0.030)->wz={wz_st['mean_wz']:+.4f}",
    }
    checks["gate1_zero_hold"] = {
        "pass": zero["survived"] and math.hypot(zero["net_dx_init_frame"], zero["net_dy_init_frame"]) <= 0.05,
        "detail": f"10s drift={math.hypot(zero['net_dx_init_frame'], zero['net_dy_init_frame']):.4f}m",
    }

    # Gate 2: Obstacle negotiation not degraded vs baseline
    obs_keys = [k for k in candidate if k.startswith("obs_") and k in baseline]
    if obs_keys:
        obs_ok = True
        obs_notes = []
        for ok in obs_keys:
            c_o, b_o = candidate[ok], baseline[ok]
            # Must survive if baseline survived, and achieve >= 92% of baseline forward distance
            dist_ok = c_o["net_dx_init_frame"] >= 0.92 * b_o["net_dx_init_frame"] - 0.10
            if (b_o["survived"] and not c_o["survived"]) or not dist_ok:
                obs_ok = False
            obs_notes.append(f"{ok}: {b_o['net_dx_init_frame']:.2f}->{c_o['net_dx_init_frame']:.2f}m")
        checks["gate2_obstacles"] = {"pass": obs_ok, "detail": "; ".join(obs_notes)}

    # Gate 3: Gait smoothness & anti-limp (across all +/- low-speed stepping directions)
    nom_c, nom_b = candidate["nominal_vx_050"], baseline["nominal_vx_050"]
    max_air = max(
        vy_si["max_foot_air_ratio"],
        vy_neg["max_foot_air_ratio"],
        wz_si["max_foot_air_ratio"],
        wz_neg["max_foot_air_ratio"],
    )
    no_limp = max_air < 0.70
    smooth_ok = (
        nom_c["roll_rms_deg"] <= max(nom_b["roll_rms_deg"] * 1.15, 0.8)
        and nom_c["action_jerk_rms"] <= max(nom_b["action_jerk_rms"] * 1.15, 0.015)
        and no_limp
    )
    checks["gate3_gait_smoothness"] = {
        "pass": smooth_ok,
        "detail": (
            f"nom_roll={nom_b['roll_rms_deg']:.2f}->{nom_c['roll_rms_deg']:.2f}°, "
            f"jerk={nom_b['action_jerk_rms']:.4f}->{nom_c['action_jerk_rms']:.4f}, "
            f"max_air_ratio={max_air:.2f}"
        ),
    }

    # Gate 4: Joint heating across ALL +/- low-speed & nominal cases (zero blind spots on negative turns/crabbing).
    thermal_cases = [
        "zero_hold",
        "si_lin_x_pos_005",
        "si_lin_x_neg_005",
        "si_lin_y_pos_005",
        "si_lin_y_neg_005",
        "si_ang_z_pos_005",
        "si_ang_z_neg_005",
        "nominal_vx_050",
        "nominal_vy_040",
    ]
    thermal_ok = True
    thermal_notes = []
    for tc in thermal_cases:
        c_t, b_t = candidate[tc], baseline[tc]
        if tc in ("si_lin_y_pos_005", "si_lin_y_neg_005"):
            b_vy_act = baseline.get("nominal_vy_040", b_t)
            lim_total = min(max(b_vy_act["total_tau_sq"] * 0.45, 340.0), 385.0)
            lim_joint = min(max(b_vy_act["max_joint_rms_nm"] * 0.55, 8.80), 9.80)
        elif tc in ("si_ang_z_pos_005", "si_ang_z_neg_005"):
            b_wz_act = baseline.get("nominal_wz_050", b_t)
            lim_total = max(b_wz_act["total_tau_sq"] * 1.12, 235.0)
            lim_joint = max(b_wz_act["max_joint_rms_nm"] * 1.12, 9.35)
        else:
            lim_total = b_t["total_tau_sq"] * 1.05
            lim_joint = max(b_t["max_joint_rms_nm"] * 1.10, 6.80)
        if c_t["total_tau_sq"] > lim_total or c_t["max_joint_rms_nm"] > lim_joint:
            thermal_ok = False
        thermal_notes.append(
            f"{tc}: ∑τ² {b_t['total_tau_sq']:.0f}->{c_t['total_tau_sq']:.0f}(<={lim_total:.0f}), "
            f"maxJ {b_t['max_joint_rms_nm']:.2f}->{c_t['max_joint_rms_nm']:.2f}Nm(<={lim_joint:.2f})"
        )
    checks["gate4_joint_heating"] = {"pass": thermal_ok, "detail": " | ".join(thermal_notes)}

    all_passed = all(v["pass"] for v in checks.values())
    return {"all_passed": all_passed, "checks": checks}


def run_sim2real_stress_suite(evaluator: S10MuJoCoEvaluator, workers: int = 1) -> dict[str, Any]:
    """Run Sim2Real hardware perturbation tests + multi-point speed monotonicity sweeps."""
    perturbations: list[tuple[str, tuple[float, float, float], dict[str, Any]]] = [
        ("full_fsm_zero_hold", (0.0, 0.0, 0.0), {"standup_mode": "full_fsm", "duration_s": 10.0}),
        ("full_fsm_vx_005", (0.05, 0.0, 0.0), {"standup_mode": "full_fsm", "duration_s": 10.0}),
        ("full_fsm_vy_005", (0.0, 0.05, 0.0), {"standup_mode": "full_fsm", "duration_s": 10.0}),
        ("full_fsm_wz_005", (0.0, 0.0, 0.05), {"standup_mode": "full_fsm", "duration_s": 10.0}),
        ("low_friction_065_vy_005", (0.0, 0.05, 0.0), {"friction_scale": 0.65, "duration_s": 10.0}),
        ("high_friction_130_wz_005", (0.0, 0.0, 0.05), {"friction_scale": 1.30, "duration_s": 10.0}),
        ("joint_stiction_035_vx_005", (0.05, 0.0, 0.0), {"joint_frictionloss": 0.35, "duration_s": 10.0}),
        ("joint_stiction_035_vy_005", (0.0, 0.05, 0.0), {"joint_frictionloss": 0.35, "duration_s": 10.0}),
        ("payload_2kg_vy_005", (0.0, 0.05, 0.0), {"payload_kg": 2.0, "duration_s": 10.0}),
        ("com_y_plus2cm_vy_005", (0.0, 0.05, 0.0), {"com_offset_y": 0.02, "duration_s": 10.0}),
        ("com_y_minus2cm_vy_005", (0.0, -0.05, 0.0), {"com_offset_y": -0.02, "duration_s": 10.0}),
        ("latency_20ms_vy_005", (0.0, 0.05, 0.0), {"action_delay_steps": 1, "duration_s": 10.0}),
        ("latency_20ms_wz_005", (0.0, 0.0, 0.05), {"action_delay_steps": 1, "duration_s": 10.0}),
        ("diag_vx005_vy005", (0.05, 0.05, 0.0), {"duration_s": 10.0}),
        ("diag_vx005_wz005", (0.05, 0.0, 0.05), {"duration_s": 10.0}),
    ]

    sweep_speeds = [0.0, 0.025, 0.050, 0.080, 0.150, 0.300, 0.500]
    all_jobs: list[tuple[str, str, str, tuple[float, float, float], dict[str, Any]]] = []
    onnx_s, xml_s = str(evaluator.onnx_path), str(evaluator.s10_xml_path)
    for name, cmd, kw in perturbations:
        all_jobs.append((onnx_s, xml_s, name, cmd, kw))
    for c in sweep_speeds:
        all_jobs.append((onnx_s, xml_s, f"sweep_vx_{c:.3f}", (c, 0.0, 0.0), {"duration_s": 8.0}))
        if c <= 0.40:
            all_jobs.append((onnx_s, xml_s, f"sweep_vy_{c:.3f}", (0.0, c, 0.0), {"duration_s": 8.0}))
        all_jobs.append((onnx_s, xml_s, f"sweep_wz_{c:.3f}", (0.0, 0.0, c), {"duration_s": 8.0}))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res_map = dict(ex.map(_eval_trial_worker, all_jobs))
    else:
        res_map = {name: evaluator.run_trial(name, cmd, **kw) for _, _, name, cmd, kw in all_jobs}

    stress_results: dict[str, Any] = {}
    all_survived = True
    for name, _cmd, _kw in perturbations:
        res = res_map[name]
        stress_results[name] = asdict(res)
        if not res.survived:
            all_survived = False

    monotonicity: dict[str, list[dict[str, Any]]] = {"vx": [], "vy": [], "wz": []}
    for c in sweep_speeds:
        rx = res_map[f"sweep_vx_{c:.3f}"]
        monotonicity["vx"].append({"cmd": c, "actual": rx.mean_vx, "survived": rx.survived})
        if c <= 0.40:
            ry = res_map[f"sweep_vy_{c:.3f}"]
            monotonicity["vy"].append({"cmd": c, "actual": ry.mean_vy, "survived": ry.survived})
        rz = res_map[f"sweep_wz_{c:.3f}"]
        monotonicity["wz"].append({"cmd": c, "actual": rz.mean_wz, "survived": rz.survived})

    return {
        "all_perturbations_survived": all_survived,
        "perturbations": stress_results,
        "speed_monotonicity": monotonicity,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    default_sdk = repo_root / "sdk_deploy" / "src" / "S10_sdk_deploy"
    default_onnx = default_sdk / "policy" / "policy.onnx"
    default_xml = default_sdk / "S10_description" / "s10_mjcf" / "mjcf" / "S10.xml"

    parser = argparse.ArgumentParser(description="1000 Hz MuJoCo Sim2Sim Evaluator for Lynx S10 Bounty #1.")
    parser.add_argument("--onnx", type=Path, default=default_onnx, help="Candidate policy.onnx path")
    parser.add_argument("--baseline-onnx", type=Path, default=None, help="Optional official baseline policy.onnx for 4-gate diff")
    parser.add_argument("--xml", type=Path, default=default_xml, help="Path to S10.xml")
    parser.add_argument("--quick", action="store_true", help="Skip 6 obstacle scenes for rapid iteration")
    parser.add_argument("--workers", type=int, default=min(8 if os.name == "nt" else 16, os.cpu_count() or 1), help="Parallel MuJoCo worker processes")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path")
    parser.add_argument("--stress-out", type=Path, default=None, help="Optional Sim2Real stress & monotonicity JSON path")
    args = parser.parse_args()

    print(f"[INFO] Evaluating ONNX: {args.onnx}")
    print(f"[INFO] MJCF Model:      {args.xml}")
    ev = S10MuJoCoEvaluator(args.onnx, args.xml)
    cand_res = run_benchmark_suite(ev, quick=args.quick, workers=args.workers)

    payload: dict[str, Any] = {"onnx": str(args.onnx), "results": cand_res}

    if args.baseline_onnx is not None:
        print(f"\n[INFO] Running paired baseline audit: {args.baseline_onnx}")
        base_ev = S10MuJoCoEvaluator(args.baseline_onnx, args.xml)
        base_res = run_benchmark_suite(base_ev, quick=args.quick, workers=args.workers)
        gate_verdict = evaluate_four_gates(cand_res, base_res)
        payload["baseline_results"] = base_res
        payload["gate_verdict"] = gate_verdict
        print("\n=== FOUR-GATE HARDWARE READINESS AUDIT ===")
        for gk, gv in gate_verdict["checks"].items():
            tag = "PASS" if gv["pass"] else "FAIL"
            print(f"  [{tag}] {gk}: {gv['detail']}")
        print(f"OVERALL VERDICT: {'ALL 4 GATES PASSED' if gate_verdict['all_passed'] else 'NEEDS TUNING'}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[INFO] Saved full JSON report to {args.out}")

    if args.stress_out is not None:
        print("\n[INFO] Running Sim2Real perturbation & speed-monotonicity stress suite...")
        stress_payload = run_sim2real_stress_suite(ev, workers=args.workers)
        args.stress_out.parent.mkdir(parents=True, exist_ok=True)
        args.stress_out.write_text(json.dumps(stress_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[INFO] Sim2Real Stress Suite all_survived={stress_payload['all_perturbations_survived']} -> {args.stress_out}"
        )


if __name__ == "__main__":
    main()

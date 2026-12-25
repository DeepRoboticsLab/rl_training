#!/usr/bin/env python3
"""
Exact 1000 Hz MuJoCo / 50 Hz policy benchmark harness for DEEP Robotics S10 (Bounty #1).
Matches S10_sdk_deploy (s10_policy_runner.hpp + s10_interface.hpp + mujoco_simulation_ros2.py).
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort


# Exact constants from s10_policy_runner.hpp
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

ROBOT2POLICY_IDX = np.array([ROBOT_ORDER.index(n) for n in POLICY_ORDER], dtype=np.int64)
POLICY2ROBOT_IDX = np.array([POLICY_ORDER.index(n) for n in ROBOT_ORDER], dtype=np.int64)

DOF_DEFAULT_POLICY = np.array([
     0.05, -0.35,  0.65,
    -0.05, -0.35,  0.65,
     0.05,  0.35, -0.65,
    -0.05,  0.35, -0.65,
     0.0,   0.0,   0.0,  0.0,
], dtype=np.float32)

DOF_DEFAULT_ROBOT = np.array([
     0.05, -0.35,  0.65, 0.0,
    -0.05, -0.35,  0.65, 0.0,
     0.05,  0.35, -0.65, 0.0,
    -0.05,  0.35, -0.65, 0.0,
], dtype=np.float32)

ACTION_SCALE_ROBOT = np.array([
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
    0.125, 0.25, 0.25, 5.0,
], dtype=np.float32)

KP_ROBOT = np.array([80., 80., 80., 0.] * 4, dtype=np.float32)
KD_ROBOT = np.array([2., 2., 2., 0.8] * 4, dtype=np.float32)
TORQUE_LIMIT_ROBOT = np.array([50., 50., 50., 14.] * 4, dtype=np.float32)

OMEGA_SCALE = 0.25
DOF_VEL_SCALE = 0.05
WHEEL_RADIUS = 0.081

DT = 0.001
DECIMATION = 20  # 50 Hz policy

SDK_ROOT = Path("/mnt/d/file_neicun/contest/deepRobotics/repos/sdk_deploy/src/S10_sdk_deploy")
FLAT_XML = str(SDK_ROOT / "S10_description/s10_mjcf/mjcf/S10.xml")
TRACK_XML = str(SDK_ROOT / "S10_description/s10_mjcf/mjcf/S10_track.xml")
BASELINE_ONNX = str(SDK_ROOT / "policy/policy.onnx")


def quat_to_rotmat(q):
    """MuJoCo quaternion [w, x, y, z] -> 3x3 rotation matrix R_wb."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def quat_to_rpy(q):
    w, x, y, z = q
    t0 = 2.0 * (w * x + y * z)
    t1 = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)
    t2 = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(t2)
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)
    return roll, pitch, yaw


def unwrap_angle(prev_a, curr_a):
    diff = curr_a - prev_a
    while diff > math.pi:
        diff -= 2.0 * math.pi
    while diff < -math.pi:
        diff += 2.0 * math.pi
    return prev_a + diff


class OnnxPolicy:
    def __init__(self, path: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.sess.run([self.out_name], {self.in_name: obs.reshape(1, 57).astype(np.float32)})[0]
        return out.reshape(16).astype(np.float32)


class S10MujocoRunner:
    def __init__(self, xml_path: str):
        self.xml_path = xml_path
        if xml_path.endswith(".mjb"):
            self.model = mujoco.MjModel.from_binary_path(xml_path)
        else:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)

        # Cache wheel body/geom IDs
        self.wheel_names = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
        self.wheel_body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.wheel_names]
        self.wheel_geom_ids = []
        for bid in self.wheel_body_ids:
            gids = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid and self.model.geom_contype[g] > 0]
            self.wheel_geom_ids.append(gids[0])
        self.wheel_geom_set = set(self.wheel_geom_ids)
        self.wheel_geom_to_idx = {gid: i for i, gid in enumerate(self.wheel_geom_ids)}
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        # Identify robot non-wheel collision geoms
        self.robot_body_ids = set()
        for b in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name == "base_link" or any(name.startswith(p) for p in ("fl_", "fr_", "hl_", "hr_")):
                self.robot_body_ids.add(b)
        self.non_wheel_robot_geoms = set(
            g for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] in self.robot_body_ids
            and g not in self.wheel_geom_set
            and self.model.geom_contype[g] > 0
        )

        # Save default friction/frictionloss
        self.orig_geom_friction = self.model.geom_friction.copy()
        self.orig_dof_frictionloss = self.model.dof_frictionloss.copy()

    def configure_physics(self, friction: float = 1.0, stiction: float = 0.0):
        self.model.geom_friction[:] = self.orig_geom_friction
        if self.floor_geom_id >= 0:
            self.model.geom_friction[self.floor_geom_id, 0] = friction
        for gid in self.wheel_geom_ids:
            self.model.geom_friction[gid, 0] = friction
        # For track meshes too if any
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] not in self.robot_body_ids and self.model.geom_contype[g] > 0:
                self.model.geom_friction[g, 0] = friction

        self.model.dof_frictionloss[:] = self.orig_dof_frictionloss
        self.model.dof_frictionloss[6:22] = stiction

    def reset(self, base_pos=(0.0, 0.0, 0.42), base_quat=(1.0, 0.0, 0.0, 0.0)):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = base_pos
        self.data.qpos[3:7] = base_quat
        self.data.qpos[7:23] = DOF_DEFAULT_ROBOT
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_obs(self, cmd: np.ndarray, last_action: np.ndarray) -> np.ndarray:
        q_world = self.data.sensordata[0:4]
        R_wb = quat_to_rotmat(q_world)
        omega_b = self.data.sensordata[7:10] * OMEGA_SCALE
        proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        q_robot = self.data.qpos[7:23]
        dq_robot = self.data.qvel[6:22]

        q_pol = q_robot[ROBOT2POLICY_IDX].astype(np.float32)
        dq_pol = (dq_robot[ROBOT2POLICY_IDX] * DOF_VEL_SCALE).astype(np.float32)
        q_pol[12:16] = 0.0
        q_pol = q_pol - DOF_DEFAULT_POLICY

        obs = np.concatenate([
            omega_b.astype(np.float32),
            proj_g.astype(np.float32),
            cmd.astype(np.float32),
            q_pol,
            dq_pol,
            last_action.astype(np.float32),
        ])
        return obs

    def action_to_targets(self, action_pol: np.ndarray):
        tmp = action_pol[POLICY2ROBOT_IDX] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
        goal_pos = np.zeros(16, dtype=np.float32)
        goal_vel = np.zeros(16, dtype=np.float32)
        for i in range(4):
            goal_pos[i*4:i*4+3] = tmp[i*4:i*4+3]
            goal_vel[i*4+3] = tmp[i*4+3]
        return goal_pos, goal_vel

    def get_contact_and_slip(self):
        """Return wheel_in_contact[4], wheel_normal_force[4], wheel_lat_slip[4], undesired_contact."""
        in_contact = np.zeros(4, dtype=bool)
        normal_f = np.zeros(4, dtype=np.float64)
        lat_slip = np.zeros(4, dtype=np.float64)
        undesired = False

        cforce = np.zeros(6, dtype=np.float64)
        vel6 = np.zeros(6, dtype=np.float64)

        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            w_idx = self.wheel_geom_to_idx.get(g1, self.wheel_geom_to_idx.get(g2, -1))
            if w_idx >= 0:
                mujoco.mj_contactForce(self.model, self.data, ci, cforce)
                fn = abs(cforce[0])
                if fn > 1.0:
                    in_contact[w_idx] = True
                    normal_f[w_idx] += fn
                    bid = self.wheel_body_ids[w_idx]
                    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0)
                    ang_w = vel6[0:3]
                    lin_w = vel6[3:6]
                    r = con.pos - self.data.xipos[bid]
                    v_contact = lin_w + np.cross(ang_w, r)
                    # Wheel axle axis in world frame (local Y axis of wheel body)
                    R_w = self.data.xmat[bid].reshape(3, 3)
                    axle_w = R_w[:, 1]
                    lat_slip[w_idx] = max(lat_slip[w_idx], abs(float(np.dot(v_contact, axle_w))))
            else:
                if g1 in self.non_wheel_robot_geoms or g2 in self.non_wheel_robot_geoms:
                    mujoco.mj_contactForce(self.model, self.data, ci, cforce)
                    if abs(cforce[0]) > 5.0:
                        undesired = True

        return in_contact, normal_f, lat_slip, undesired

    def run_episode(
        self,
        policy: OnnxPolicy,
        cmd_xyz,
        duration_s: float = 10.0,
        settle_s: float = 1.5,
        friction: float = 1.0,
        stiction: float = 0.0,
        delay_ms: int = 0,
    ):
        self.configure_physics(friction=friction, stiction=stiction)
        self.reset()

        last_action = np.zeros(16, dtype=np.float32)
        goal_pos = DOF_DEFAULT_ROBOT.copy()
        goal_vel = np.zeros(16, dtype=np.float32)

        delay_steps = max(0, int(delay_ms))
        cmd_queue = [(goal_pos.copy(), goal_vel.copy()) for _ in range(delay_steps + 1)]

        # 1) Settle phase with cmd = (0, 0, 0)
        zero_cmd = np.zeros(3, dtype=np.float32)
        settle_policy_steps = int(round(settle_s / (DT * DECIMATION)))
        for _ in range(settle_policy_steps):
            obs = self.get_obs(zero_cmd, last_action)
            act = policy(obs)
            last_action = act
            gp, gv = self.action_to_targets(act)
            for _ in range(DECIMATION):
                cmd_queue.append((gp, gv))
                cur_gp, cur_gv = cmd_queue.pop(0)
                q = self.data.qpos[7:23]
                dq = self.data.qvel[6:22]
                tau = KP_ROBOT * (cur_gp - q) + KD_ROBOT * (cur_gv - dq)
                tau = np.clip(tau, -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
                self.data.ctrl[:] = tau
                mujoco.mj_step(self.model, self.data)

        # Record start pose after settle
        start_pos = self.data.qpos[0:3].copy()
        _, _, start_yaw = quat_to_rpy(self.data.qpos[3:7])
        unwrapped_yaw = start_yaw
        prev_yaw = start_yaw

        cmd = np.array(cmd_xyz, dtype=np.float32)
        total_policy_steps = int(round(duration_s / (DT * DECIMATION)))
        warmup_steps = int(round(0.5 / (DT * DECIMATION)))

        lin_vels_b = []
        ang_vels_b = []
        yaw_hist = []
        rp_list = []
        act_diffs = []
        tau2_list = []
        lat_slip_samples = []
        contacts_hist = []
        wheel_z_hist = []
        fell = False
        undesired_cnt = 0

        # Track per-swing peak clearances
        in_air_now = np.zeros(4, dtype=bool)
        cur_swing_peak = np.zeros(4, dtype=np.float64)
        swing_peaks = []

        prev_act = last_action.copy()

        for step in range(total_policy_steps):
            obs = self.get_obs(cmd, last_action)
            act = policy(obs)
            if step >= warmup_steps:
                act_diffs.append(np.sqrt(np.mean((act - prev_act) ** 2)))
            prev_act = act.copy()
            last_action = act
            gp, gv = self.action_to_targets(act)

            step_tau2 = 0.0
            for _ in range(DECIMATION):
                cmd_queue.append((gp, gv))
                cur_gp, cur_gv = cmd_queue.pop(0)
                q = self.data.qpos[7:23]
                dq = self.data.qvel[6:22]
                tau = KP_ROBOT * (cur_gp - q) + KD_ROBOT * (cur_gv - dq)
                tau = np.clip(tau, -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
                self.data.ctrl[:] = tau
                mujoco.mj_step(self.model, self.data)
                step_tau2 += float(np.mean(tau ** 2))
            step_tau2 /= DECIMATION

            # State telemetry at 50 Hz
            q_w = self.data.qpos[3:7]
            R_wb = quat_to_rotmat(q_w)
            roll, pitch, yaw = quat_to_rpy(q_w)
            unwrapped_yaw = unwrap_angle(unwrapped_yaw, yaw)
            v_b = R_wb.T @ self.data.qvel[0:3]
            w_b = self.data.sensordata[7:10].copy()
            proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0])

            in_c, fn, lslip, undes = self.get_contact_and_slip()
            wz = np.array([self.data.xpos[bid, 2] - WHEEL_RADIUS for bid in self.wheel_body_ids])

            if proj_g[2] > -0.5 or self.data.qpos[2] < 0.18:
                fell = True

            if step >= warmup_steps:
                lin_vels_b.append(v_b)
                ang_vels_b.append(w_b)
                yaw_hist.append(unwrapped_yaw - start_yaw)
                rp_list.append([roll, pitch])
                tau2_list.append(step_tau2)
                contacts_hist.append(in_c.copy())
                wheel_z_hist.append(wz.copy())
                if undes:
                    undesired_cnt += 1
                for wi in range(4):
                    if in_c[wi]:
                        lat_slip_samples.append(lslip[wi])
                        if in_air_now[wi]:
                            if cur_swing_peak[wi] > 0.005:
                                swing_peaks.append(cur_swing_peak[wi])
                            in_air_now[wi] = False
                            cur_swing_peak[wi] = 0.0
                    else:
                        in_air_now[wi] = True
                        cur_swing_peak[wi] = max(cur_swing_peak[wi], float(wz[wi]))

        # Total displacement in starting yaw frame
        end_pos = self.data.qpos[0:3].copy()
        d_world = end_pos - start_pos
        cy, sy = math.cos(start_yaw), math.sin(start_yaw)
        disp_x = float(cy * d_world[0] + sy * d_world[1])
        disp_y = float(-sy * d_world[0] + cy * d_world[1])
        disp_yaw = float(unwrapped_yaw - start_yaw)

        lin_vels_b = np.array(lin_vels_b)
        ang_vels_b = np.array(ang_vels_b)
        rp_arr = np.array(rp_list)
        contacts_arr = np.array(contacts_hist, dtype=np.float64)
        wheel_z_arr = np.array(wheel_z_hist, dtype=np.float64)

        mean_vx = float(np.mean(lin_vels_b[:, 0]))
        mean_vy = float(np.mean(lin_vels_b[:, 1]))
        mean_wz = float(np.mean(ang_vels_b[:, 2]))

        # Airborne metrics
        air_duty = float(np.mean(1.0 - contacts_arr))
        # Diagonal trot metric: fraction of steps where (FL&HR contact, FR&HL air) or vice versa
        diag_a = (contacts_arr[:, 0] > 0.5) & (contacts_arr[:, 3] > 0.5) & (contacts_arr[:, 1] < 0.5) & (contacts_arr[:, 2] < 0.5)
        diag_b = (contacts_arr[:, 1] > 0.5) & (contacts_arr[:, 2] > 0.5) & (contacts_arr[:, 0] < 0.5) & (contacts_arr[:, 3] < 0.5)
        diag_trot_frac = float(np.mean(diag_a | diag_b))

        mean_swing_clear_cm = float(np.mean(swing_peaks) * 100.0) if swing_peaks else 0.0
        p90_wheel_z_cm = float(np.percentile(wheel_z_arr, 95) * 100.0)
        mean_lat_slip = float(np.mean(lat_slip_samples)) if lat_slip_samples else 0.0
        tau2_mean = float(np.mean(tau2_list))
        tau_rms = math.sqrt(tau2_mean)
        act_rate = float(np.mean(act_diffs))
        rp_rms_deg = float(np.sqrt(np.mean(rp_arr ** 2)) * 180.0 / math.pi)

        return {
            "cmd": list(map(float, cmd_xyz)),
            "friction": friction,
            "stiction": stiction,
            "delay_ms": delay_ms,
            "disp_x": disp_x,
            "disp_y": disp_y,
            "disp_yaw_rad": disp_yaw,
            "disp_yaw_deg": math.degrees(disp_yaw),
            "max_yaw_deg": math.degrees(float(np.max(np.abs(yaw_hist)))) if yaw_hist else 0.0,
            "mean_vx": mean_vx,
            "mean_vy": mean_vy,
            "mean_wz": mean_wz,
            "air_duty": air_duty,
            "diag_trot_frac": diag_trot_frac,
            "num_swings": len(swing_peaks),
            "swing_clear_cm": mean_swing_clear_cm,
            "p95_clear_cm": p90_wheel_z_cm,
            "contact_lat_slip": mean_lat_slip,
            "act_rate": act_rate,
            "tau_rms": tau_rms,
            "tau2_mean": tau2_mean,
            "rp_rms_deg": rp_rms_deg,
            "undesired_cnt": undesired_cnt,
            "fell": fell,
        }


def run_track_eval(policy: OnnxPolicy, duration_s: float = 40.0):
    """Run S10_track.xml obstacle traversal using a fixed deterministic waypoint follower."""
    runner = S10MujocoRunner(TRACK_XML)
    runner.configure_physics(friction=1.0, stiction=0.0)

    # Find waypoints in order
    wp_map = {}
    for gid in range(runner.model.ngeom):
        name = mujoco.mj_id2name(runner.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.startswith("track_waypoint_"):
            idx = int(name[len("track_waypoint_"):].split("_", 1)[0])
            wp_map[idx] = gid
    wp_ids = [wp_map[i] for i in sorted(wp_map.keys())]

    # Start standing cleanly facing waypoint 0 -> 1 (+Y direction, yaw = +pi/2)
    start_yaw = math.pi / 2.0
    start_quat = (math.cos(start_yaw / 2.0), 0.0, 0.0, math.sin(start_yaw / 2.0))
    runner.reset(base_pos=(0.0, -2.5, 0.43), base_quat=start_quat)
    wp_positions = np.array([runner.data.geom_xpos[g].copy() for g in wp_ids])

    last_action = np.zeros(16, dtype=np.float32)
    zero_cmd = np.zeros(3, dtype=np.float32)

    # Settle 1.0 s
    for _ in range(50):
        obs = runner.get_obs(zero_cmd, last_action)
        act = policy(obs)
        last_action = act
        gp, gv = runner.action_to_targets(act)
        for _ in range(DECIMATION):
            q = runner.data.qpos[7:23]
            dq = runner.data.qvel[6:22]
            tau = np.clip(KP_ROBOT * (gp - q) + KD_ROBOT * (gv - dq), -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
            runner.data.ctrl[:] = tau
            mujoco.mj_step(runner.model, runner.data)

    next_wp = 0
    total_steps = int(round(duration_s / (DT * DECIMATION)))
    tau2_list = []
    rp_list = []
    act_diffs = []
    prev_act = last_action.copy()
    fell = False
    dist_traveled = 0.0
    prev_pos = runner.data.qpos[0:3].copy()
    max_z = float(prev_pos[2])

    for step in range(total_steps):
        pos = runner.data.qpos[0:3].copy()
        dist_traveled += float(np.linalg.norm(pos[:2] - prev_pos[:2]))
        prev_pos = pos
        max_z = max(max_z, float(pos[2]))

        roll, pitch, yaw = quat_to_rpy(runner.data.qpos[3:7])
        R_wb = quat_to_rotmat(runner.data.qpos[3:7])
        proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0])
        if proj_g[2] > -0.45:
            fell = True
            break

        # Advance waypoint if within 0.6 m
        while next_wp < len(wp_positions) and np.linalg.norm(pos[:2] - wp_positions[next_wp, :2]) < 0.6:
            next_wp += 1
        if next_wp >= len(wp_positions):
            break

        target = wp_positions[next_wp]
        diff_xy = target[:2] - pos[:2]
        desired_yaw = math.atan2(diff_xy[1], diff_xy[0])
        yaw_err = math.atan2(math.sin(desired_yaw - yaw), math.cos(desired_yaw - yaw))
        wz_cmd = float(np.clip(1.2 * yaw_err, -0.6, 0.6))
        vx_cmd = float(0.85 * max(0.0, math.cos(yaw_err)))
        cmd = np.array([vx_cmd, 0.0, wz_cmd], dtype=np.float32)

        obs = runner.get_obs(cmd, last_action)
        act = policy(obs)
        act_diffs.append(float(np.sqrt(np.mean((act - prev_act) ** 2))))
        prev_act = act.copy()
        last_action = act
        gp, gv = runner.action_to_targets(act)

        step_tau2 = 0.0
        for _ in range(DECIMATION):
            q = runner.data.qpos[7:23]
            dq = runner.data.qvel[6:22]
            tau = np.clip(KP_ROBOT * (gp - q) + KD_ROBOT * (gv - dq), -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
            runner.data.ctrl[:] = tau
            mujoco.mj_step(runner.model, runner.data)
            step_tau2 += float(np.mean(tau ** 2))
        tau2_list.append(step_tau2 / DECIMATION)
        rp_list.append([roll, pitch])

    # Progress along track segments (meters)
    progress_m = 0.0
    for i in range(1, min(next_wp, len(wp_positions))):
        progress_m += float(np.linalg.norm(wp_positions[i, :2] - wp_positions[i - 1, :2]))
    if next_wp < len(wp_positions) and next_wp > 0:
        seg = wp_positions[next_wp, :2] - wp_positions[next_wp - 1, :2]
        seg_len = float(np.linalg.norm(seg)) + 1e-8
        proj = float(np.dot(runner.data.qpos[0:2] - wp_positions[next_wp - 1, :2], seg / seg_len))
        progress_m += max(0.0, min(seg_len, proj))

    tau2_mean = float(np.mean(tau2_list)) if tau2_list else 0.0
    return {
        "waypoints_reached": int(next_wp),
        "total_waypoints": len(wp_positions),
        "track_progress_m": progress_m,
        "dist_traveled_m": dist_traveled,
        "max_z_m": max_z,
        "end_pos": runner.data.qpos[0:3].tolist(),
        "tau_rms": math.sqrt(tau2_mean),
        "tau2_mean": tau2_mean,
        "act_rate": float(np.mean(act_diffs)) if act_diffs else 0.0,
        "rp_rms_deg": float(np.sqrt(np.mean(np.array(rp_list) ** 2)) * 180.0 / math.pi) if rp_list else 0.0,
        "fell": fell,
        "sim_time_s": len(tau2_list) * DT * DECIMATION,
    }


def build_suite(quick: bool = False):
    tests = [
        # Nominal flat ground (mu=1.0, stiction=0, delay=0)
        ("zero_nom",    (0.0, 0.0, 0.0),    1.0, 0.0, 0),
        ("vx+0.05_nom", (0.05, 0.0, 0.0),   1.0, 0.0, 0),
        ("vx-0.05_nom", (-0.05, 0.0, 0.0),  1.0, 0.0, 0),
        ("vy+0.05_nom", (0.0, 0.05, 0.0),   1.0, 0.0, 0),
        ("vy-0.05_nom", (0.0, -0.05, 0.0),  1.0, 0.0, 0),
        ("wz+0.05_nom", (0.0, 0.0, 0.05),   1.0, 0.0, 0),
        ("wz-0.05_nom", (0.0, 0.0, -0.05),  1.0, 0.0, 0),
    ]
    # Real-robot stress tests: high/low friction + 0.35 Nm stiction + 15 ms delay
    stress_mus = [1.0, 1.5] if quick else [0.5, 1.0, 1.5]
    for mu in stress_mus:
        tests.extend([
            (f"zero_m{mu}_s",    (0.0, 0.0, 0.0),  mu, 0.35, 15),
            (f"vx0.05_m{mu}_s",  (0.05, 0.0, 0.0), mu, 0.35, 15),
            (f"vy0.05_m{mu}_s",  (0.0, 0.05, 0.0), mu, 0.35, 15),
            (f"wz0.05_m{mu}_s",  (0.0, 0.0, 0.05), mu, 0.35, 15),
        ])
    # Normal & High-speed parity
    tests.extend([
        ("vx0.5_nom",  (0.5, 0.0, 0.0),  1.0, 0.0, 0),
        ("vx1.0_nom",  (1.0, 0.0, 0.0),  1.0, 0.0, 0),
        ("vy0.4_nom",  (0.0, 0.4, 0.0),  1.0, 0.0, 0),
        ("wz0.5_nom",  (0.0, 0.0, 0.5),  1.0, 0.0, 0),
        ("diag_nom",   (0.5, 0.2, 0.3),  1.0, 0.0, 0),
    ])
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=str, default=BASELINE_ONNX)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-track", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    policy = OnnxPolicy(args.policy)
    runner = S10MujocoRunner(FLAT_XML)
    suite = build_suite(quick=args.quick)

    print(f"=== S10 MuJoCo Benchmark: {args.policy} ===")
    hdr = (
        f"{'Case':<16} {'Cmd':<18} {'dx(m)':>7} {'dy(m)':>7} {'dyaw°':>7} "
        f"{'vx':>6} {'vy':>6} {'wz':>6} {'clrCm':>6} {'air%':>5} {'trot%':>5} "
        f"{'lSlip':>6} {'aRate':>6} {'tau2':>7} {'rp°':>5} {'F':>2}"
    )
    print(hdr)
    print("-" * len(hdr))

    results = {"policy": args.policy, "flat": {}, "track": None}
    for name, cmd, mu, stic, dly in suite:
        r = runner.run_episode(policy, cmd, duration_s=10.0, settle_s=1.5, friction=mu, stiction=stic, delay_ms=dly)
        results["flat"][name] = r
        cmd_s = f"({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f})"
        print(
            f"{name:<16} {cmd_s:<18} {r['disp_x']:+7.3f} {r['disp_y']:+7.3f} {r['disp_yaw_deg']:+7.2f} "
            f"{r['mean_vx']:+6.3f} {r['mean_vy']:+6.3f} {r['mean_wz']:+6.3f} "
            f"{r['swing_clear_cm']:6.2f} {r['air_duty']*100:5.1f} {r['diag_trot_frac']*100:5.1f} "
            f"{r['contact_lat_slip']:6.4f} {r['act_rate']:6.3f} {r['tau2_mean']:7.2f} {r['rp_rms_deg']:5.2f} "
            f"{'Y' if r['fell'] else 'N':>2}"
        )

    if not args.no_track:
        print("\nRunning S10_track.xml obstacle track (40s)...")
        tr = run_track_eval(policy, duration_s=40.0)
        results["track"] = tr
        print(
            f"TRACK: waypoints={tr['waypoints_reached']}/{tr['total_waypoints']} "
            f"progress={tr['track_progress_m']:.2f}m dist={tr['dist_traveled_m']:.2f}m "
            f"max_z={tr['max_z_m']:.2f}m tau2={tr['tau2_mean']:.2f} tau_rms={tr['tau_rms']:.2f} "
            f"aRate={tr['act_rate']:.3f} rp={tr['rp_rms_deg']:.2f}° fell={tr['fell']}"
        )

    print(f"\nDone in {time.time() - t0:.1f}s")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved JSON to {args.out}")


if __name__ == "__main__":
    main()

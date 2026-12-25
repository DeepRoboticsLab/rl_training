#!/usr/bin/env python3
"""
Lightweight torch-free Multi-Process MuJoCo vectorized environment for S10 Bounty #1.
Using `spawn` with zero torch imports keeps each worker < 40 MB RAM and 100% CUDA-safe on WSL2.
"""

import math
import multiprocessing as mp
import mujoco
import numpy as np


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
DECIMATION = 20
CRITIC_DIM = 78  # 75 + 3 (v_ema_x, v_ema_y, w_ema_z)

LEG_IDX = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
WHEEL_IDX = [3, 7, 11, 15]


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


class SingleS10Env:
    def __init__(self, mjb_path: str, seed: int, reward_cfg: dict | None = None):
        self.rng = np.random.default_rng(seed)
        self.cfg = reward_cfg or {}
        self.model = mujoco.MjModel.from_binary_path(mjb_path)
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)

        self.wheel_names = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
        self.wheel_body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.wheel_names]
        self.wheel_geom_ids = [
            next(g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid and self.model.geom_contype[g] > 0)
            for bid in self.wheel_body_ids
        ]
        self.wheel_geom_to_idx = {gid: i for i, gid in enumerate(self.wheel_geom_ids)}
        self.wheel_geom_set = set(self.wheel_geom_ids)
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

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

        self.orig_geom_friction = self.model.geom_friction.copy()
        self.orig_body_mass = self.model.body_mass.copy()
        self.orig_body_ipos = self.model.body_ipos.copy()
        self.orig_dof_frictionloss = self.model.dof_frictionloss.copy()

        self._cforce = np.zeros(6, dtype=np.float64)
        self._vel6 = np.zeros(6, dtype=np.float64)

        self.max_ep_steps = 300
        self.cmd_resample_steps = 150
        self.mode = str(self.cfg.get("mode", "all"))
        self.reset(stagger=True)

    def _sample_command(self):
        cmd = np.zeros(3, dtype=np.float32)
        if self.mode == "vy_pos":
            cmd[1] = float(self.rng.uniform(0.042, 0.060))
            return cmd
        if self.mode == "wz_pos":
            cmd[2] = float(self.rng.uniform(0.042, 0.060))
            return cmd
        if self.mode == "vy_lo":
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            cmd[1] = sign * float(self.rng.uniform(0.040, 0.065))
            return cmd
        if self.mode == "wz_lo":
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            cmd[2] = sign * float(self.rng.uniform(0.040, 0.065))
            return cmd
        if self.mode == "vy":
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            r = float(self.rng.random())
            if r < 0.72:
                mag = float(self.rng.uniform(0.038, 0.072))
            elif r < 0.88:
                mag = float(self.rng.uniform(0.072, 0.20))
            else:
                mag = float(self.rng.uniform(0.25, 0.45))
            cmd[1] = sign * mag
            return cmd
        if self.mode == "wz":
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            r = float(self.rng.random())
            if r < 0.72:
                mag = float(self.rng.uniform(0.038, 0.072))
            elif r < 0.88:
                mag = float(self.rng.uniform(0.072, 0.25))
            else:
                mag = float(self.rng.uniform(0.35, 0.60))
            cmd[2] = sign * mag
            return cmd
        if self.mode == "vx0":
            r = float(self.rng.random())
            if r < 0.42:
                return cmd  # pure zero
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            mag = float(self.rng.uniform(0.038, 0.072)) if self.rng.random() < 0.75 else float(self.rng.uniform(0.072, 0.22))
            cmd[0] = sign * mag
            return cmd

        u = float(self.rng.random())

        if u < 0.11:
            # Pure zero standstill
            pass
        elif u < 0.24:
            # Pure low-speed vx
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            mag = float(self.rng.uniform(0.035, 0.08)) if self.rng.random() < 0.65 else float(self.rng.uniform(0.08, 0.25))
            cmd[0] = sign * mag
        elif u < 0.48:
            # Pure low-speed + bridge vy
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            r = self.rng.random()
            if r < 0.60:
                mag = float(self.rng.uniform(0.035, 0.08))
            elif r < 0.85:
                mag = float(self.rng.uniform(0.08, 0.25))
            else:
                mag = float(self.rng.uniform(0.25, 0.45))
            cmd[1] = sign * mag
        elif u < 0.62:
            # Combined (vy, wz) bridge! Transfers existing vy diagonal trot directly into wz turning!
            sy = 1.0 if self.rng.random() < 0.5 else -1.0
            sz = 1.0 if self.rng.random() < 0.5 else -1.0
            cmd[1] = sy * float(self.rng.uniform(0.04, 0.22))
            cmd[2] = sz * float(self.rng.uniform(0.04, 0.35))
        elif u < 0.84:
            # Pure low-speed + bridge wz
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            r = self.rng.random()
            if r < 0.60:
                mag = float(self.rng.uniform(0.035, 0.08))
            elif r < 0.85:
                mag = float(self.rng.uniform(0.08, 0.28))
            else:
                mag = float(self.rng.uniform(0.28, 0.55))
            cmd[2] = sign * mag
        else:
            # Normal/high vx & combined (track-like!)
            if self.rng.random() < 0.45:
                cmd[0] = float(self.rng.uniform(-0.8, 1.2))
            else:
                cmd[0] = float(self.rng.uniform(0.25, 1.2))
                if self.rng.random() < 0.5:
                    cmd[1] = float(self.rng.uniform(-0.3, 0.3))
                cmd[2] = float(self.rng.uniform(-0.6, 0.6))
        return cmd

    def _apply_dr(self):
        if self.rng.random() < 0.7:
            self.friction = float(self.rng.uniform(0.85, 1.65))
        else:
            self.friction = float(self.rng.uniform(0.45, 0.85))
        self.model.geom_friction[:] = self.orig_geom_friction
        if self.floor_geom_id >= 0:
            self.model.geom_friction[self.floor_geom_id, 0] = self.friction
        for gid in self.wheel_geom_ids:
            self.model.geom_friction[gid, 0] = self.friction

        if self.rng.random() < 0.40:
            self.stiction = 0.0
        else:
            self.stiction = float(self.rng.uniform(0.15, 0.45))
        self.model.dof_frictionloss[:] = self.orig_dof_frictionloss
        self.model.dof_frictionloss[6:22] = self.stiction

        self.model.body_mass[:] = self.orig_body_mass
        self.model.body_mass[self.base_body_id] = self.orig_body_mass[self.base_body_id] + float(self.rng.uniform(-0.8, 2.0))
        self.model.body_ipos[:] = self.orig_body_ipos
        self.model.body_ipos[self.base_body_id, 0] += float(self.rng.uniform(-0.02, 0.02))
        self.model.body_ipos[self.base_body_id, 1] += float(self.rng.uniform(-0.02, 0.02))

        self.kp_cur = KP_ROBOT * self.rng.uniform(0.88, 1.12, size=16).astype(np.float32)
        self.kd_cur = KD_ROBOT * self.rng.uniform(0.88, 1.12, size=16).astype(np.float32)
        self.delay_steps = int(self.rng.integers(0, 20))

    def reset(self, stagger: bool = False):
        self._apply_dr()
        mujoco.mj_resetData(self.model, self.data)

        roll = float(self.rng.uniform(-0.08, 0.08))
        pitch = float(self.rng.uniform(-0.08, 0.08))
        yaw = float(self.rng.uniform(-math.pi, math.pi))
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        quat = np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=np.float64)

        self.data.qpos[0:3] = [0.0, 0.0, float(self.rng.uniform(0.415, 0.445))]
        self.data.qpos[3:7] = quat
        q_init = DOF_DEFAULT_ROBOT.copy()
        q_init[LEG_IDX] += self.rng.uniform(-0.08, 0.08, size=12).astype(np.float32)
        self.data.qpos[7:23] = q_init
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.step_count = int(self.rng.integers(0, self.max_ep_steps // 2)) if stagger else 0
        self.cmd = self._sample_command()
        self.last_action = np.zeros(16, dtype=np.float32)
        self.prev_action = np.zeros(16, dtype=np.float32)
        self.prev_dq = np.zeros(16, dtype=np.float32)

        gp0 = DOF_DEFAULT_ROBOT.copy()
        gv0 = np.zeros(16, dtype=np.float32)
        self.cmd_queue = [(gp0.copy(), gv0.copy()) for _ in range(self.delay_steps + 1)]

        self.in_contact_prev = np.ones(4, dtype=bool)
        self.air_time = np.zeros(4, dtype=np.float64)
        self.contact_time = np.zeros(4, dtype=np.float64)
        self.max_air_clr = np.zeros(4, dtype=np.float64)
        self.ema_contact = np.full(4, 0.65, dtype=np.float64)
        self.vel_ema = np.zeros(3, dtype=np.float64)  # 0.5s cycle-averaged [vx, vy, wz]

        for _ in range(8):
            for _ in range(DECIMATION):
                q = self.data.qpos[7:23]
                dq = self.data.qvel[6:22]
                tau = np.clip(self.kp_cur * (gp0 - q) + self.kd_cur * (gv0 - dq), -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
                self.data.ctrl[:] = tau
                mujoco.mj_step(self.model, self.data)

        return self._get_obs()

    def _get_contact_info(self):
        in_contact = np.zeros(4, dtype=bool)
        normal_f = np.zeros(4, dtype=np.float64)
        lat_slip = np.zeros(4, dtype=np.float64)
        xy_slip = np.zeros(4, dtype=np.float64)
        undesired = 0.0

        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            w_idx = self.wheel_geom_to_idx.get(g1, self.wheel_geom_to_idx.get(g2, -1))
            if w_idx >= 0:
                mujoco.mj_contactForce(self.model, self.data, ci, self._cforce)
                fn = abs(float(self._cforce[0]))
                if fn > 1.0:
                    in_contact[w_idx] = True
                    normal_f[w_idx] += fn
                    bid = self.wheel_body_ids[w_idx]
                    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, self._vel6, 0)
                    ang_w = self._vel6[0:3]
                    lin_w = self._vel6[3:6]
                    r = con.pos - self.data.xipos[bid]
                    v_c = lin_w + np.cross(ang_w, r)
                    R_w = self.data.xmat[bid].reshape(3, 3)
                    ls = abs(float(np.dot(v_c, R_w[:, 1])))
                    if ls > lat_slip[w_idx]:
                        lat_slip[w_idx] = ls
                    xs = math.hypot(float(v_c[0]), float(v_c[1]))
                    if xs > xy_slip[w_idx]:
                        xy_slip[w_idx] = xs
            else:
                if g1 in self.non_wheel_robot_geoms or g2 in self.non_wheel_robot_geoms:
                    mujoco.mj_contactForce(self.model, self.data, ci, self._cforce)
                    if abs(self._cforce[0]) > 5.0:
                        undesired = 1.0

        return in_contact, normal_f, lat_slip, xy_slip, undesired

    def _get_obs(self, add_noise: bool = True):
        q_w = self.data.sensordata[0:4]
        R_wb = quat_to_rotmat(q_w)
        omega_b = (self.data.sensordata[7:10] * OMEGA_SCALE).astype(np.float32)
        proj_g = (R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)

        q_robot = self.data.qpos[7:23]
        dq_robot = self.data.qvel[6:22]
        q_pol = q_robot[ROBOT2POLICY_IDX].astype(np.float32)
        dq_pol = (dq_robot[ROBOT2POLICY_IDX] * DOF_VEL_SCALE).astype(np.float32)
        q_pol[12:16] = 0.0
        q_pol = q_pol - DOF_DEFAULT_POLICY

        obs_clean = np.concatenate([omega_b, proj_g, self.cmd, q_pol, dq_pol, self.last_action])

        if add_noise:
            obs = obs_clean.copy()
            obs[0:3] += self.rng.uniform(-0.025, 0.025, size=3).astype(np.float32)
            obs[3:6] += self.rng.uniform(-0.015, 0.015, size=3).astype(np.float32)
            obs[9:21] += self.rng.uniform(-0.008, 0.008, size=12).astype(np.float32)
            obs[25:41] += self.rng.uniform(-0.03, 0.03, size=16).astype(np.float32)
        else:
            obs = obs_clean

        v_b = (R_wb.T @ self.data.qvel[0:3]).astype(np.float32)
        base_z = np.array([self.data.qpos[2]], dtype=np.float32)
        clr = np.array([self.data.xpos[bid, 2] - WHEEL_RADIUS for bid in self.wheel_body_ids], dtype=np.float32)
        c_obs = np.concatenate([
            obs_clean,
            v_b,
            base_z,
            self.in_contact_prev.astype(np.float32),
            clr,
            np.array([self.friction, self.stiction], dtype=np.float32),
            self.ema_contact.astype(np.float32),
            self.vel_ema.astype(np.float32),
        ])
        return obs, c_obs

    def step(self, action_pol: np.ndarray):
        action_pol = np.clip(action_pol.astype(np.float32), -15.0, 15.0)
        tmp = action_pol[POLICY2ROBOT_IDX] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
        gp = np.zeros(16, dtype=np.float32)
        gv = np.zeros(16, dtype=np.float32)
        for i in range(4):
            gp[i*4:i*4+3] = tmp[i*4:i*4+3]
            gv[i*4+3] = tmp[i*4+3]

        tau_sq_sum = 0.0
        for _ in range(DECIMATION):
            self.cmd_queue.append((gp, gv))
            cur_gp, cur_gv = self.cmd_queue.pop(0)
            q = self.data.qpos[7:23]
            dq = self.data.qvel[6:22]
            tau = self.kp_cur * (cur_gp - q) + self.kd_cur * (cur_gv - dq)
            tau = np.clip(tau, -TORQUE_LIMIT_ROBOT, TORQUE_LIMIT_ROBOT)
            self.data.ctrl[:] = tau
            mujoco.mj_step(self.model, self.data)
            tau_sq_sum += float(np.sum(tau ** 2))
        tau_sq_mean_step = tau_sq_sum / DECIMATION

        self.step_count += 1
        step_dt = DT * DECIMATION

        if self.step_count % 120 == 60 and self.rng.random() < 0.35:
            self.data.qvel[0] += float(self.rng.uniform(-0.18, 0.18))
            self.data.qvel[1] += float(self.rng.uniform(-0.18, 0.18))

        q_w = self.data.qpos[3:7]
        R_wb = quat_to_rotmat(q_w)
        v_b = R_wb.T @ self.data.qvel[0:3]
        w_b = self.data.sensordata[7:10].copy()
        proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        base_z = float(self.data.qpos[2])

        in_c, fn, lat_slip, xy_slip, undesired = self._get_contact_info()
        clr = np.array([self.data.xpos[bid, 2] - WHEEL_RADIUS for bid in self.wheel_body_ids], dtype=np.float64)

        touchdown_bonus = 0.0
        low_clr_pen = 0.0
        for wi in range(4):
            if in_c[wi]:
                if not self.in_contact_prev[wi]:
                    if 0.08 <= self.air_time[wi] <= 0.48:
                        if self.max_air_clr[wi] >= 0.015:
                            clr_score = min((self.max_air_clr[wi] - 0.012) / 0.028, 1.15)
                            air_score = min(self.air_time[wi] / 0.16, 1.0)
                            touchdown_bonus += clr_score * air_score
                        if self.max_air_clr[wi] < 0.032:
                            low_clr_pen += (0.032 - self.max_air_clr[wi]) / 0.032
                self.contact_time[wi] += step_dt
                self.air_time[wi] = 0.0
                self.max_air_clr[wi] = 0.0
            else:
                self.air_time[wi] += step_dt
                self.contact_time[wi] = 0.0
                if clr[wi] > self.max_air_clr[wi]:
                    self.max_air_clr[wi] = clr[wi]

        alpha_ema = step_dt / 1.2
        self.ema_contact = (1.0 - alpha_ema) * self.ema_contact + alpha_ema * in_c.astype(np.float64)

        cx, cy, cz = float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2])
        vx, vy, vz = float(v_b[0]), float(v_b[1]), float(v_b[2])
        wx, wy, wz = float(w_b[0]), float(w_b[1]), float(w_b[2])

        # 0.5-second cycle-averaged velocity EMA (doesn't punish natural 2 Hz stepping ripple!)
        alpha_v = step_dt / 0.50
        self.vel_ema[0] = (1.0 - alpha_v) * self.vel_ema[0] + alpha_v * vx
        self.vel_ema[1] = (1.0 - alpha_v) * self.vel_ema[1] + alpha_v * vy
        self.vel_ema[2] = (1.0 - alpha_v) * self.vel_ema[2] + alpha_v * wz
        evx, evy, ewz = float(self.vel_ema[0]), float(self.vel_ema[1]), float(self.vel_ema[2])

        cmd_norm = math.sqrt(cx * cx + cy * cy + cz * cz)
        is_zero = cmd_norm < 1e-3
        is_pure_x = (abs(cx) >= 0.02) and (abs(cy) < 0.005) and (abs(cz) < 0.005)
        is_pure_wz = (abs(cz) >= 0.02) and (abs(cx) < 0.005) and (abs(cy) < 0.005)
        need_step = (abs(cy) >= 0.02) or ((abs(cz) >= 0.02) and (abs(cx) < 0.15))

        # 1) Multi-scale unclipped velocity tracking (smooth gradient from err=1.0 all the way down to 0.00!)
        lin_err2_ema = (evx - cx) ** 2 + (evy - cy) ** 2
        ang_err2_ema = (ewz - cz) ** 2

        r_track_lin = (
            3.0 * math.exp(-lin_err2_ema / 0.15)
            + 4.0 * math.exp(-lin_err2_ema / (0.08 ** 2))
            + 6.0 * math.exp(-lin_err2_ema / (0.022 ** 2))
        )
        r_track_ang = (
            3.0 * math.exp(-ang_err2_ema / 0.25)
            + 4.0 * math.exp(-ang_err2_ema / (0.10 ** 2))
            + 6.0 * math.exp(-ang_err2_ema / (0.022 ** 2))
        )

        # Strong L1 error on cycle-averaged velocity (prevents overspeed farming!)
        r_prog = 0.0
        if abs(cx) >= 0.02:
            r_prog -= 24.0 * min(abs(evx - cx), 0.50)
            r_prog += 1.5 if (evx * cx > 0.0 and abs(evx) > 0.01) else -2.0
        if abs(cy) >= 0.02:
            r_prog -= 26.0 * min(abs(evy - cy), 0.50)
            r_prog += 1.5 if (evy * cy > 0.0 and abs(evy) > 0.01) else -2.5
        if abs(cz) >= 0.02:
            r_prog -= 28.0 * min(abs(ewz - cz), 0.60)
            r_prog += 1.5 if (ewz * cz > 0.0 and abs(ewz) > 0.01) else -2.5

        # CRITICAL: Ironclad BOTH-DIAGONAL-PAIRS stepping gate!
        # Prevents BOTH freezing (air=0%) AND the 3-legged tripod hack (air=25%, trot=0%)!
        if need_step:
            air_ema = 1.0 - self.ema_contact  # [FL, FR, HL, HR]
            air_a = float(min(air_ema[0], air_ema[3]))  # FL & HR both must lift
            air_b = float(min(air_ema[1], air_ema[2]))  # FR & HL both must lift
            min_pair_air = min(air_a, air_b)
            max_foot_air = float(np.max(air_ema))
            over_air_pen = max(0.0, (max_foot_air - 0.62) / 0.38)
            step_gate = min(max(min_pair_air / 0.16, 0.0), 1.0) * (1.0 - over_air_pen)
            r_track_lin *= step_gate
            r_track_ang *= step_gate
            if min_pair_air < 0.08:
                r_prog = min(r_prog, 0.0) - 12.0

        # 2) Cycle-averaged cross-axis & yaw-drift lock (allows symmetric stepping ripple, kills net yaw drift!)
        r_cross = 0.0
        if abs(cz) < 0.005:
            r_cross -= 120.0 * (ewz * ewz) + 28.0 * abs(ewz) + 5.0 * (wz * wz)
        if abs(cx) < 0.005:
            r_cross -= 50.0 * (evx * evx) + 12.0 * abs(evx) + 4.0 * (vx * vx)
        if abs(cy) < 0.005:
            r_cross -= 50.0 * (evy * evy) + 12.0 * abs(evy) + 4.0 * (vy * vy)

        r_gait = 0.0
        q_robot = self.data.qpos[7:23]
        dq_robot = self.data.qvel[6:22]
        dq_leg = dq_robot[LEG_IDX]
        dq_wheel = dq_robot[WHEEL_IDX]

        if is_zero:
            r_gait -= 5.0 * float(np.sum(~in_c))
            r_gait -= 0.45 * float(np.sum(dq_leg ** 2)) + 0.18 * float(np.sum(dq_wheel ** 2))
            r_gait -= 30.0 * (vx * vx + vy * vy + wz * wz)
            r_gait -= 0.45 * float(np.sum((q_robot[LEG_IDX] - DOF_DEFAULT_ROBOT[LEG_IDX]) ** 2))
        elif is_pure_x and abs(cx) <= 0.35:
            r_gait -= 3.0 * float(np.sum(~in_c))
            r_gait -= 0.15 * float(np.sum(dq_leg ** 2))
            r_gait -= 0.35 * float(np.sum((q_robot[LEG_IDX] - DOF_DEFAULT_ROBOT[LEG_IDX]) ** 2))
        elif need_step:
            # Anti-scrubbing lateral slip penalty
            slip_dz = 0.004
            slip_w = 16.0 if (cmd_norm <= 0.15) else 8.0
            excess_lat = np.maximum(lat_slip - slip_dz, 0.0)
            r_gait -= slip_w * float(np.sum(in_c * excess_lat))
            r_gait -= 2.5 * float(np.sum(in_c * np.maximum(xy_slip - 0.010, 0.0)))

            # Dense smooth per-wheel lift shaping targeting 3.2-4.2 cm genuine clearance (no cliff!)
            vel_ok = math.exp(-((evx - cx) ** 2 + (evy - cy) ** 2 + (ewz - cz) ** 2) / (0.045 ** 2))
            v_gate = 0.35 + 0.65 * vel_ok
            n_in_c = int(np.sum(in_c))
            if n_in_c >= 2:
                lifts = [min(max(clr[wi] - 0.010, 0.0) / 0.032, 1.0) if (not in_c[wi]) else 0.0 for wi in range(4)]
                r_gait += 3.5 * v_gate * min(sum(lifts), 2.0)

            a_st = in_c[0] and in_c[3] and (not in_c[1]) and (not in_c[2])
            b_st = in_c[1] and in_c[2] and (not in_c[0]) and (not in_c[3])
            clr_a = min(clr[0], clr[3])
            clr_b = min(clr[1], clr[2])
            pat_score = 0.0
            if a_st and clr_b > 0.012:
                pat_score = min((clr_b - 0.012) / 0.028, 1.0)
            elif b_st and clr_a > 0.012:
                pat_score = min((clr_a - 0.012) / 0.028, 1.0)
            r_gait += 9.0 * v_gate * pat_score
            r_gait += 9.5 * v_gate * touchdown_bonus
            r_gait -= 11.0 * low_clr_pen

            # Hard penalty on holding ANY foot permanently up (kills 3-legged tripod!) or permanently down!
            for wi in range(4):
                if self.contact_time[wi] > 0.42:
                    r_gait -= 2.8 * min(self.contact_time[wi] - 0.42, 1.0)
                if self.air_time[wi] > 0.38:
                    r_gait -= 6.0 * min(self.air_time[wi] - 0.38, 1.0)

            duty_err = float(np.mean((self.ema_contact - 0.65) ** 2))
            r_gait += 2.5 * math.exp(-duty_err / 0.020)

            if n_in_c < 2:
                r_gait -= 4.0

            if abs(cx) < 0.005 and abs(cz) < 0.005:
                r_gait -= 0.02 * float(np.sum(dq_wheel ** 2))

        r_reg = 0.0
        r_reg -= 25.0 * (proj_g[0] ** 2 + proj_g[1] ** 2)
        r_reg -= 0.10 * (wx * wx + wy * wy)
        r_reg -= 1.8 * (vz * vz)
        r_reg -= 3.5 * ((base_z - 0.422) ** 2)

        d1 = float(np.sum((action_pol - self.last_action) ** 2))
        d2 = float(np.sum((action_pol - 2.0 * self.last_action + self.prev_action) ** 2))
        rate_w = 0.065 if cmd_norm <= 0.15 else 0.025
        smooth_w = 0.040 if cmd_norm <= 0.15 else 0.015
        r_reg -= rate_w * d1 + smooth_w * d2

        tau_w_hi = float(self.cfg.get("tau_w", 0.0020))
        tau_w_lo = float(self.cfg.get("tau_w_low", 0.0022))
        tau_w = tau_w_lo if cmd_norm <= 0.15 else tau_w_hi
        r_reg -= tau_w * tau_sq_mean_step

        ddq = (dq_robot - self.prev_dq) / step_dt
        r_reg -= 1.5e-7 * float(np.sum(ddq ** 2))

        if undesired > 0.5:
            r_reg -= 5.0

        fell = (proj_g[2] > -0.45) or (base_z < 0.18) or (not np.all(np.isfinite(self.data.qpos)))
        terminated = fell
        truncated = self.step_count >= self.max_ep_steps

        reward = (r_track_lin + r_track_ang + r_prog + r_cross + r_gait + r_reg) * step_dt
        if fell:
            reward -= 15.0

        self.prev_action = self.last_action.copy()
        self.last_action = action_pol.copy()
        self.prev_dq = dq_robot.copy()
        self.in_contact_prev = in_c.copy()

        if (not terminated) and (not truncated) and (self.step_count % self.cmd_resample_steps == 0):
            self.cmd = self._sample_command()

        done = terminated or truncated
        info = (
            tau_sq_mean_step / 16.0,
            1.0 if fell else 0.0,
            float(np.mean(~in_c)) if need_step else 0.0,
            float(np.mean(in_c * lat_slip)) if need_step else 0.0,
            1.0 if need_step else 0.0,
        )

        if done:
            obs, c_obs = self.reset()
        else:
            obs, c_obs = self._get_obs()

        return obs, c_obs, float(reward), terminated, truncated, info


def _worker_fn(pipe, mjb_path: str, envs_per_worker: int, base_seed: int, reward_cfg: dict | None):
    envs = [SingleS10Env(mjb_path, base_seed + i, reward_cfg=reward_cfg) for i in range(envs_per_worker)]
    while True:
        cmd, payload = pipe.recv()
        if cmd == "reset":
            obs_list, cobs_list = [], []
            for e in envs:
                o, co = e.reset()
                obs_list.append(o)
                cobs_list.append(co)
            pipe.send((np.stack(obs_list, axis=0), np.stack(cobs_list, axis=0)))
        elif cmd == "step":
            actions = payload
            obs_l, cobs_l, rew_l, term_l, trunc_l = [], [], [], [], []
            tau2_s, fell_s, air_s, slip_s, nstep_s = 0.0, 0.0, 0.0, 0.0, 0.0
            for i, e in enumerate(envs):
                o, co, r, term, trunc, inf = e.step(actions[i])
                obs_l.append(o)
                cobs_l.append(co)
                rew_l.append(r)
                term_l.append(term)
                trunc_l.append(trunc)
                tau2_s += inf[0]
                fell_s += inf[1]
                air_s += inf[2]
                slip_s += inf[3]
                nstep_s += inf[4]
            pipe.send((
                np.stack(obs_l, axis=0),
                np.stack(cobs_l, axis=0),
                np.array(rew_l, dtype=np.float32),
                np.array(term_l, dtype=np.bool_),
                np.array(trunc_l, dtype=np.bool_),
                (tau2_s / envs_per_worker, fell_s, air_s, slip_s, nstep_s),
            ))
        elif cmd == "close":
            break


def build_physics_only_mjb(xml_path: str, mjb_path: str):
    """Strip visual-only STL meshes (contype=0, conaffinity=0) so each MjModel uses <100 KB RAM instead of ~100 MB."""
    import re
    with open(xml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()
    # Remove <mesh .../> tags and <geom type="mesh" class="visual" .../> tags
    xml_clean = re.sub(r'^\s*<mesh\s+[^>]*/>\s*$', '', xml_text, flags=re.MULTILINE)
    xml_clean = re.sub(r'^\s*<geom\s+type="mesh"\s+class="visual"[^>]*/>\s*$', '', xml_clean, flags=re.MULTILINE)
    base_model = mujoco.MjModel.from_xml_string(xml_clean)
    mujoco.mj_saveModel(base_model, mjb_path, None)
    del base_model


class VecS10Env:
    def __init__(self, xml_path: str, num_workers: int = 16, envs_per_worker: int = 4, seed: int = 42, reward_cfg: dict | None = None):
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        mjb_path = "/tmp/s10_train_model.mjb"
        build_physics_only_mjb(xml_path, mjb_path)
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        for w in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_fn, args=(child_conn, mjb_path, envs_per_worker, seed + w * 1000, reward_cfg))
            p.daemon = True
            p.start()
            child_conn.close()
            self.pipes.append(parent_conn)
            self.procs.append(p)

    def reset(self):
        for pipe in self.pipes:
            pipe.send(("reset", None))
        obs_l, cobs_l = [], []
        for pipe in self.pipes:
            o, co = pipe.recv()
            obs_l.append(o)
            cobs_l.append(co)
        return np.concatenate(obs_l, axis=0), np.concatenate(cobs_l, axis=0)

    def step(self, actions: np.ndarray):
        k = self.envs_per_worker
        for w, pipe in enumerate(self.pipes):
            pipe.send(("step", actions[w * k:(w + 1) * k]))
        obs_l, cobs_l, rew_l, term_l, trunc_l = [], [], [], [], []
        tau2_sum, fell_sum, air_sum, slip_sum, nstep_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        for pipe in self.pipes:
            o, co, r, term, trunc, stats = pipe.recv()
            obs_l.append(o)
            cobs_l.append(co)
            rew_l.append(r)
            term_l.append(term)
            trunc_l.append(trunc)
            tau2_sum += stats[0]
            fell_sum += stats[1]
            air_sum += stats[2]
            slip_sum += stats[3]
            nstep_sum += stats[4]
        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(cobs_l, axis=0),
            np.concatenate(rew_l, axis=0),
            np.concatenate(term_l, axis=0),
            np.concatenate(trunc_l, axis=0),
            {
                "tau2": tau2_sum / self.num_workers,
                "fell": fell_sum,
                "step_air": air_sum / max(nstep_sum, 1.0),
                "step_slip": slip_sum / max(nstep_sum, 1.0),
            },
        )

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)

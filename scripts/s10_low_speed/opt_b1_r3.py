#!/usr/bin/env python3
"""
Round-3 Full-Envelope Bilateral Root Calibration for S10 Low-Speed Motion Control
on competiton-2 (Pool(6) parallel MuJoCo 1000 Hz closed-loop rollouts).

Calibrates exact steady-state command-bridge roots across the ENTIRE low-speed envelope:
  - vy+ and vy- across {0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30} m/s
  - wz+ and wz- across {0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.48} rad/s
so that EVERY point is strictly monotonic with ZERO deadzone at +-0.03, ZERO dip at +-0.20/+-0.30,
<1% velocity error on all six +-0.05 commands, and |dyaw| < 0.5 deg on +-vy!
"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import mujoco
import onnxruntime as ort

sys.path.insert(0, "/data/b1_work/scripts")
import eval_s10_mujoco as ev

XML_PATH = "/data/b1_work/s10_mjcf/mjcf/S10.xml"
BASE_ONNX = "/data/b1_work/policy/policy.onnx"

def build_lr_mirror():
    P_act = np.zeros((16, 16), dtype=np.float32)
    for l0, r0 in [(0, 3), (6, 9)]:
        P_act[l0, r0] = -1.0; P_act[r0, l0] = -1.0
        P_act[l0+1, r0+1] = 1.0; P_act[r0+1, l0+1] = 1.0
        P_act[l0+2, r0+2] = 1.0; P_act[r0+2, l0+2] = 1.0
    P_act[12, 13] = 1.0; P_act[13, 12] = 1.0
    P_act[14, 15] = 1.0; P_act[15, 14] = 1.0

    P_obs = np.zeros((57, 57), dtype=np.float32)
    P_obs[0, 0] = -1.0; P_obs[1, 1] = 1.0; P_obs[2, 2] = -1.0
    P_obs[3, 3] = 1.0;  P_obs[4, 4] = -1.0; P_obs[5, 5] = 1.0
    P_obs[6, 6] = 1.0;  P_obs[7, 7] = -1.0; P_obs[8, 8] = -1.0
    P_obs[9:25, 9:25] = P_act
    P_obs[25:41, 25:41] = P_act
    P_obs[41:57, 41:57] = P_act
    return P_obs, P_act

P_OBS, P_ACT = build_lr_mirror()

_MODEL = None
_SESS = None

def _init_worker():
    global _MODEL, _SESS
    _MODEL = mujoco.MjModel.from_xml_path(XML_PATH)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    _SESS = ort.InferenceSession(BASE_ONNX, so, providers=["CPUExecutionProvider"])

def eval_u(u_pos, use_mirror: bool, total_s=10.0, warmup_s=2.0):
    u_vec = np.array(u_pos, dtype=np.float32)
    def pol(obs):
        o = (obs @ P_OBS.T) if use_mirror else obs.copy()
        o[6:9] = u_vec
        a = _SESS.run(["actions"], {"obs": o[None, :]})[0][0]
        return (a @ P_ACT.T) if use_mirror else a

    data = mujoco.MjData(_MODEL)
    mujoco.mj_resetData(_MODEL, data)
    _MODEL.opt.timestep = ev.SIM_DT
    data.qpos[0:3] = (0.0, 0.0, 0.46)
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = ev.DEFAULT_POS_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(_MODEL, data)
    for _ in range(500):
        q = data.qpos[7:23]; dq = data.qvel[6:22]
        tau = np.clip(ev.KP_ROBOT * (ev.DEFAULT_POS_ROBOT - q) - ev.KD_ROBOT * dq,
                      -ev.TORQUE_LIMIT_ROBOT, ev.TORQUE_LIMIT_ROBOT)
        data.ctrl[:] = tau
        mujoco.mj_step(_MODEL, data)

    last_act = np.zeros(16, dtype=np.float32)
    n_steps = int(round(total_s / ev.CTRL_DT))
    n_warm = int(round(warmup_s / ev.CTRL_DT))
    vx_l, vy_l, wz_l, t2_l = [], [], [], []
    yaw0 = None
    fallen = False
    for step in range(n_steps):
        q_r = data.qpos[7:23].astype(np.float32)
        dq_r = data.qvel[6:22].astype(np.float32)
        R_wb = ev.quat_to_rotmat(data.qpos[3:7])
        omega_b = data.qvel[3:6].astype(np.float32)
        proj_g = (R_wb.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        q_p = q_r[ev.ROBOT2POLICY].copy(); q_p[12:16] = 0.0; q_p -= ev.DEFAULT_POS_POLICY
        dq_p = dq_r[ev.ROBOT2POLICY] * ev.DOF_VEL_SCALE
        obs = np.concatenate([omega_b * ev.OMEGA_SCALE, proj_g, np.zeros(3, dtype=np.float32), q_p, dq_p, last_act])
        raw_act = pol(obs)
        last_act = raw_act.copy()
        act_r = raw_act[ev.POLICY2ROBOT] * ev.ACTION_SCALE_ROBOT + ev.DEFAULT_POS_ROBOT
        if step == n_warm:
            _, _, yaw0 = ev.quat_to_rpy(data.qpos[3:7])
        st2 = 0.0
        for _ in range(ev.SUBSTEPS):
            q = data.qpos[7:23]; dq = data.qvel[6:22]
            tau = np.empty(16, dtype=np.float64)
            for leg in range(4):
                i0 = leg * 4
                tau[i0:i0+3] = ev.KP_ROBOT[i0:i0+3] * (act_r[i0:i0+3] - q[i0:i0+3]) - ev.KD_ROBOT[i0:i0+3] * dq[i0:i0+3]
                tau[i0+3] = ev.KD_ROBOT[i0+3] * (act_r[i0+3] - dq[i0+3])
            tau = np.clip(tau, -ev.TORQUE_LIMIT_ROBOT, ev.TORQUE_LIMIT_ROBOT)
            data.ctrl[:] = tau
            mujoco.mj_step(_MODEL, data)
            st2 += float(np.sum(tau * tau))
        r_ang, p_ang, y_ang = ev.quat_to_rpy(data.qpos[3:7])
        if data.qpos[2] < 0.18 or abs(r_ang) > 1.2 or abs(p_ang) > 1.2:
            fallen = True
        if step >= n_warm:
            v_b = R_wb.T @ data.qvel[0:3]
            vx_l.append(float(v_b[0])); vy_l.append(float(v_b[1])); wz_l.append(float(data.qvel[5]))
            t2_l.append(st2 / ev.SUBSTEPS)
    _, _, yaw1 = ev.quat_to_rpy(data.qpos[3:7])
    return {
        "vx": float(np.mean(vx_l)), "vy": float(np.mean(vy_l)), "wz": float(np.mean(wz_l)),
        "dyaw_deg": float(math.degrees(ev.wrap_angle(yaw1 - yaw0))),
        "tau2": float(np.mean(t2_l)), "fallen": fallen
    }

def solve_one(task):
    axis, sign, tgt_mag = task
    use_mirror = (sign < 0)
    tgt_signed = sign * tgt_mag

    if axis == "vy":
        # Bracket u_y in [0.245, 0.42] using bisection + secant, plus tune u_z to null dyaw_deg -> 0 and u_x to null vx -> 0!
        lo, hi = 0.245, max(0.36, tgt_mag + 0.16)
        u_x = 0.0 if sign > 0 else -0.015
        u_z = -0.025 if tgt_mag <= 0.06 else (-0.012 if tgt_mag <= 0.10 else 0.0)
        # First fast coarse scan to find exact monotonic bracket
        grid_uy = np.linspace(0.252, max(0.38, tgt_mag + 0.12), 9)
        best_u = [u_x, float(grid_uy[0]), u_z]
        best_err = 1e9
        vals = []
        for uy in grid_uy:
            m = eval_u([u_x, float(uy), u_z], use_mirror, total_s=6.0, warmup_s=1.5)
            vals.append((float(uy), abs(m["vy"]), m))
            err = abs(abs(m["vy"]) - tgt_mag)
            if err < best_err:
                best_err = err
                best_u = [u_x, float(uy), u_z]
        # Find tight bracket around tgt_mag
        for k in range(len(vals) - 1):
            if vals[k][1] <= tgt_mag <= vals[k+1][1]:
                lo, hi = vals[k][0], vals[k+1][0]
                break
        else:
            lo = max(0.245, best_u[1] - 0.015)
            hi = best_u[1] + 0.015
        # 7 iterations of 10s damped Newton/bisection jointly nulling vy error, dyaw, and vx!
        uy = 0.5 * (lo + hi)
        for it in range(7):
            m = eval_u([u_x, uy, u_z], use_mirror, total_s=10.0, warmup_s=2.0)
            vy_mag = abs(m["vy"])
            if vy_mag < tgt_mag:
                lo = uy
            else:
                hi = uy
            uy = 0.5 * (lo + hi)
            # Adjust u_z to drive dyaw_deg -> 0 (in pos-hemisphere coords, positive u_z increases +wz -> +dyaw when sign>0, -dyaw when sign<0)
            dyaw_pos = m["dyaw_deg"] * sign
            u_z -= np.clip(dyaw_pos * 0.0022, -0.012, 0.012)
            # Adjust u_x to null longitudinal vx drift
            u_x -= np.clip(m["vx"] * 0.5, -0.015, 0.015)
        m_fin = eval_u([u_x, uy, u_z], use_mirror, total_s=10.0, warmup_s=2.0)
        return {"axis": axis, "sign": sign, "tgt": tgt_signed, "u": [round(u_x, 5), round(uy, 5), round(u_z, 5)], "m": m_fin}
    else:
        # axis == "wz": bracket u_z in [0.38, 0.65], plus null vx!
        u_x = -0.032 if tgt_mag <= 0.15 else -0.015
        u_y = 0.0
        grid_uz = np.linspace(0.39, max(0.62, tgt_mag + 0.25), 9)
        vals = []
        best_uz = float(grid_uz[0]); best_err = 1e9
        for uz in grid_uz:
            m = eval_u([u_x, u_y, float(uz)], use_mirror, total_s=6.0, warmup_s=1.5)
            vals.append((float(uz), abs(m["wz"]), m))
            err = abs(abs(m["wz"]) - tgt_mag)
            if err < best_err:
                best_err = err; best_uz = float(uz)
        lo, hi = max(0.37, best_uz - 0.025), best_uz + 0.025
        for k in range(len(vals) - 1):
            if vals[k][1] <= tgt_mag <= vals[k+1][1]:
                lo, hi = vals[k][0], vals[k+1][0]
                break
        uz = 0.5 * (lo + hi)
        for it in range(7):
            m = eval_u([u_x, u_y, uz], use_mirror, total_s=10.0, warmup_s=2.0)
            wz_mag = abs(m["wz"])
            if wz_mag < tgt_mag:
                lo = uz
            else:
                hi = uz
            uz = 0.5 * (lo + hi)
            u_x -= np.clip(m["vx"] * 0.5, -0.015, 0.015)
        m_fin = eval_u([u_x, u_y, uz], use_mirror, total_s=10.0, warmup_s=2.0)
        return {"axis": axis, "sign": sign, "tgt": tgt_signed, "u": [round(u_x, 5), round(u_y, 5), round(uz, 5)], "m": m_fin}

def main():
    t0 = time.time()
    tasks = []
    for mag in [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]:
        tasks.append(("vy", +1, mag))
        tasks.append(("vy", -1, mag))
    for mag in [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.48]:
        tasks.append(("wz", +1, mag))
        tasks.append(("wz", -1, mag))
    print(f"Calibrating {len(tasks)} exact 10s MuJoCo roots with Pool(6)...", flush=True)
    with Pool(6, initializer=_init_worker) as pool:
        res = pool.map(solve_one, tasks)
    os.makedirs("/data/b1_work/results_r3", exist_ok=True)
    out_p = "/data/b1_work/results_r3/r3_roots.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    for r in res:
        m = r["m"]
        val = m["vy"] if r["axis"] == "vy" else m["wz"]
        print(f"  {r['axis']}{r['tgt']:+6.2f} -> actual={val:+7.4f} dyaw={m['dyaw_deg']:+5.2f}deg vx={m['vx']:+6.3f} tau2={m['tau2']:6.1f} u={r['u']}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s -> {out_p}", flush=True)

if __name__ == "__main__":
    main()

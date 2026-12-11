#!/usr/bin/env python3
"""1000 Hz MuJoCo Sim2Sim Evaluator for DeepRobotics S10.

Replicates the exact observation construction, joint index mapping, JOINT_DIR /
POS_OFFSET_RAD coordinate conversions, 50 Hz ONNX inference, 150-step OnEnter
soft startup ramp, and 1000 Hz PD torque control from:
  - sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp
  - sdk_deploy/src/S10_sdk_deploy/interface/robot/simulation/mujoco_simulation_ros2.py

Runs purely on CPU (`CUDA_VISIBLE_DEVICES=""`) to avoid affecting GPU workloads.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

# Exact constants from sdk_deploy/src/S10_sdk_deploy/interface/robot/simulation/mujoco_simulation_ros2.py
# Note: In the ROS2 stack, mujoco_simulation_ros2.py and hardware/s10_interface.hpp
# apply exact inverse JOINT_DIR and POS_OFFSET_RAD transforms on the wire, so
# S10PolicyRunner operates directly in raw MJCF joint coordinates (q_raw, dq_raw).
DT = 0.001
POLICY_DECIMATION = 20  # 50 Hz policy (200 Hz state * 4 decimation)
WARMUP_STEPS = 150  # 3.0 s OnEnter ramp

# Exact constants from sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp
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

NAME_TO_ROBOT_IDX = {n: i for i, n in enumerate(ROBOT_ORDER)}
NAME_TO_POLICY_IDX = {n: i for i, n in enumerate(POLICY_ORDER)}
ROBOT2POLICY_IDX = np.array([NAME_TO_ROBOT_IDX[n] for n in POLICY_ORDER], dtype=np.int64)
POLICY2ROBOT_IDX = np.array([NAME_TO_POLICY_IDX[n] for n in ROBOT_ORDER], dtype=np.int64)

DOF_DEFAULT_POLICY = np.array(
    [
        0.05, -0.35, 0.65,
        -0.05, -0.35, 0.65,
        0.05, 0.35, -0.65,
        -0.05, 0.35, -0.65,
        0.0, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)
DOF_DEFAULT_ROBOT = np.array(
    [
        0.05, -0.35, 0.65, 0.0,
        -0.05, -0.35, 0.65, 0.0,
        0.05, 0.35, -0.65, 0.0,
        -0.05, 0.35, -0.65, 0.0,
    ],
    dtype=np.float64,
)
ACTION_SCALE_ROBOT = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float64)
KP_BASE = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float64)
KD_BASE = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float64)
EFFORT_LIMIT_ROBOT = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float64)
LEG_ROBOT_INDICES = [i for i in range(16) if i % 4 != 3]


@dataclass
class TrialSpec:
    name: str
    cmd: tuple[float, float, float]
    duration_s: float = 10.0
    friction: float | None = None
    joint_coulomb_friction: float = 0.0
    extra_base_mass_kg: float = 0.0
    is_track: bool = False


def make_ort_session(onnx_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def quat_wxyz_to_euler(q_wxyz: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q_wxyz
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    t2 = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(t2)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def load_track_waypoints(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    wp_geoms: dict[int, int] = {}
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name and name.startswith("track_waypoint_"):
            suffix = name[len("track_waypoint_") :]
            idx_str = suffix.split("_", 1)[0]
            if idx_str.isdigit():
                wp_geoms[int(idx_str)] = geom_id
    if not wp_geoms:
        return np.empty((0, 3), dtype=np.float64)
    return np.array([data.geom_xpos[wp_geoms[i]].copy() for i in sorted(wp_geoms)], dtype=np.float64)


def run_trial(
    session: ort.InferenceSession,
    mjcf_dir: Path,
    spec: TrialSpec,
) -> tuple[dict, dict[str, float]]:
    xml_name = "S10_track.xml" if spec.is_track else "S10.xml"
    model = mujoco.MjModel.from_xml_path(str(mjcf_dir / xml_name))
    model.opt.timestep = DT

    if spec.friction is not None:
        model.geom_friction[:, 0] = spec.friction
    if spec.joint_coulomb_friction > 0.0:
        for j_idx in range(1, 17):
            dof_adr = model.jnt_dofadr[j_idx]
            model.dof_frictionloss[dof_adr] = spec.joint_coulomb_friction
    if spec.extra_base_mass_kg != 0.0:
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        model.body_mass[base_id] += spec.extra_base_mass_kg

    data = mujoco.MjData(model)
    qpos0 = data.qpos.copy()
    qpos0[7:23] = DOF_DEFAULT_ROBOT
    if spec.is_track:
        qpos0[0:3] = np.array([0.0, -2.5, 0.43], dtype=np.float64)
        # Face +Y toward waypoint 001 at (-0.71, 11.65)
        qpos0[3:7] = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=np.float64)
    else:
        qpos0[0:3] = np.array([0.0, 0.0, 0.43], dtype=np.float64)
        qpos0[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qpos[:] = qpos0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    waypoints = load_track_waypoints(model, data) if spec.is_track else np.empty((0, 3))
    wp_next = 0

    last_action = np.zeros(16, dtype=np.float64)
    prev_action = np.zeros(16, dtype=np.float64)
    prev_prev_action = np.zeros(16, dtype=np.float64)

    kp = KP_BASE.copy()
    kd = KD_BASE.copy()
    goal_pos_raw = np.zeros(16, dtype=np.float64)
    goal_vel_raw = np.zeros(16, dtype=np.float64)

    total_policy_steps = WARMUP_STEPS + int(round(spec.duration_s / 0.02))
    fell = False

    # Measurement buffers (post-warmup)
    pos_start: np.ndarray | None = None
    yaw_start: float | None = None
    unwrapped_yaw = 0.0
    prev_raw_yaw: float | None = None

    vel_b_all: list[np.ndarray] = []
    vel_b_steady: list[np.ndarray] = []
    rp_deg_all: list[tuple[float, float]] = []
    action_jerks: list[float] = []
    tau_sq_sum_substeps = np.zeros(16, dtype=np.float64)
    n_measure_substeps = 0
    substep_dt = DT

    for policy_step in range(total_policy_steps):
        measuring = policy_step >= WARMUP_STEPS
        t_meas = (policy_step - WARMUP_STEPS) * 0.02

        q_raw = data.qpos[7:23]
        dq_raw = data.qvel[6:22]
        pub_pos = q_raw
        pub_vel = dq_raw

        q_world = data.sensordata[0:4].copy()
        roll, pitch, yaw = quat_wxyz_to_euler(q_world)
        rot = Rotation.from_quat([q_world[1], q_world[2], q_world[3], q_world[0]])
        rot_mat = rot.as_matrix()
        projected_gravity = rot_mat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        base_omega = data.sensordata[7:10].copy()

        if measuring:
            if pos_start is None:
                pos_start = data.qpos[0:3].copy()
                yaw_start = yaw
                prev_raw_yaw = yaw
                unwrapped_yaw = yaw
            else:
                assert prev_raw_yaw is not None
                unwrapped_yaw += wrap_to_pi(yaw - prev_raw_yaw)
                prev_raw_yaw = yaw

            lin_vel_b = rot_mat.T @ data.qvel[0:3]
            vel_b_sample = np.array([lin_vel_b[0], lin_vel_b[1], base_omega[2]], dtype=np.float64)
            vel_b_all.append(vel_b_sample)
            if t_meas >= 2.0:
                vel_b_steady.append(vel_b_sample)
            rp_deg_all.append((math.degrees(roll), math.degrees(pitch)))

        if data.qpos[2] < 0.14 or abs(roll) > 1.0 or abs(pitch) > 1.0:
            if measuring:
                fell = True

        # Determine active command
        if not measuring:
            cmd = np.zeros(3, dtype=np.float64)
        elif spec.is_track and len(waypoints) > 0:
            while wp_next < len(waypoints):
                dist_xy = float(np.linalg.norm(data.qpos[0:2] - waypoints[wp_next, :2]))
                if dist_xy <= 0.45:
                    wp_next += 1
                else:
                    break
            target_wp = waypoints[min(wp_next, len(waypoints) - 1)]
            dx_w = float(target_wp[0] - data.qpos[0])
            dy_w = float(target_wp[1] - data.qpos[1])
            desired_yaw = math.atan2(dy_w, dx_w)
            yaw_err = wrap_to_pi(desired_yaw - yaw)
            cmd = np.array([spec.cmd[0], 0.0, float(np.clip(1.2 * yaw_err, -0.7, 0.7))], dtype=np.float64)
        else:
            cmd = np.array(spec.cmd, dtype=np.float64)

        joint_pos_rl = pub_pos[ROBOT2POLICY_IDX].copy()
        joint_pos_rl[12:16] = 0.0
        joint_pos_rl -= DOF_DEFAULT_POLICY
        joint_vel_rl = pub_vel[ROBOT2POLICY_IDX] * 0.05

        obs = np.concatenate(
            [
                base_omega * 0.25,
                projected_gravity,
                cmd,
                joint_pos_rl,
                joint_vel_rl,
                last_action,
            ]
        ).astype(np.float32)

        action = session.run(["actions"], {"obs": obs.reshape(1, 57)})[0][0].astype(np.float64)

        if measuring and (policy_step - WARMUP_STEPS) >= 2:
            jerk = float(np.mean((action + prev_prev_action - 2.0 * prev_action) ** 2))
            action_jerks.append(jerk)
        prev_prev_action = prev_action.copy()
        prev_action = action.copy()
        last_action = action.copy()

        # OnEnter ramp (exact match to S10PolicyRunner)
        if policy_step < WARMUP_STEPS:
            ratio = policy_step / float(WARMUP_STEPS)
            scaled_action = action * ratio
            kp = KP_BASE * (0.2 + 0.8 * ratio)
            kd = KD_BASE * 1.5
        else:
            scaled_action = action
            kp = KP_BASE.copy()
            kd = KD_BASE.copy()

        tmp_robot = scaled_action[POLICY2ROBOT_IDX] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
        goal_pos_pub = np.zeros(16, dtype=np.float64)
        goal_vel_pub = np.zeros(16, dtype=np.float64)
        for leg in range(4):
            base = leg * 4
            goal_pos_pub[base : base + 3] = tmp_robot[base : base + 3]
            goal_vel_pub[base + 3] = tmp_robot[base + 3]

        goal_pos_raw = goal_pos_pub
        goal_vel_raw = goal_vel_pub

        for _ in range(POLICY_DECIMATION):
            q_sub = data.qpos[7:23]
            dq_sub = data.qvel[6:22]
            tau_cmd = kp * (goal_pos_raw - q_sub) + kd * (goal_vel_raw - dq_sub)
            data.ctrl[:] = tau_cmd
            mujoco.mj_step(model, data)

            if measuring:
                tau_applied = np.clip(tau_cmd, -EFFORT_LIMIT_ROBOT, EFFORT_LIMIT_ROBOT)
                tau_sq_sum_substeps += tau_applied**2
                n_measure_substeps += 1

    # Post-process metrics
    assert pos_start is not None and yaw_start is not None
    pos_end = data.qpos[0:3].copy()
    disp_w = pos_end[:2] - pos_start[:2]
    # Body-frame net displacement using initial yaw
    c0, s0 = math.cos(yaw_start), math.sin(yaw_start)
    dx_b = c0 * disp_w[0] + s0 * disp_w[1]
    dy_b = -s0 * disp_w[0] + c0 * disp_w[1]
    dyaw_deg = math.degrees(unwrapped_yaw - yaw_start)

    vel_steady_arr = np.array(vel_b_steady if vel_b_steady else vel_b_all, dtype=np.float64)
    mean_vel = vel_steady_arr.mean(axis=0)
    std_vel = vel_steady_arr.std(axis=0)

    # Identify active axis
    abs_cmd = np.abs(spec.cmd)
    if spec.is_track or abs_cmd.max() < 1e-6:
        target_axis = 0
        target_val = spec.cmd[0]
    else:
        target_axis = int(np.argmax(abs_cmd))
        target_val = spec.cmd[target_axis]

    target_mean = float(mean_vel[target_axis])
    target_std = float(std_vel[target_axis])
    other_axes = [i for i in range(3) if i != target_axis]
    cross_drift = float(np.sqrt(np.mean(mean_vel[other_axes] ** 2))) if abs(target_val) > 1e-6 else float(
        np.linalg.norm(disp_w)
    )

    if spec.is_track:
        dir_ok = (wp_next >= 2) and (not fell)
    elif abs(target_val) < 1e-6:
        dir_ok = (not fell) and (float(np.linalg.norm(disp_w)) < 0.05)
    else:
        # Must move in exact commanded direction and achieve >= 20% of commanded speed
        dir_ok = (not fell) and (target_mean * target_val > 0.0) and (abs(target_mean) >= 0.20 * abs(target_val))

    rp_arr = np.array(rp_deg_all, dtype=np.float64)
    roll_rms = float(np.sqrt(np.mean(rp_arr[:, 0] ** 2)))
    pitch_rms = float(np.sqrt(np.mean(rp_arr[:, 1] ** 2)))
    jerk_mean = float(np.mean(action_jerks)) if action_jerks else 0.0

    # Thermal proxies over measurement window
    n_sub = max(n_measure_substeps, 1)
    # Time-integrated tau^2 (Nm^2 * s) matching integral tau^2 dt
    tau_sq_int = tau_sq_sum_substeps * substep_dt
    total_tau_sq_int = float(np.sum(tau_sq_int))
    rms_tau_per_joint = np.sqrt(tau_sq_sum_substeps / n_sub)
    hottest_leg_idx = max(LEG_ROBOT_INDICES, key=lambda idx: float(rms_tau_per_joint[idx]))
    hottest_any_idx = int(np.argmax(rms_tau_per_joint))

    norm_heat = (rms_tau_per_joint / EFFORT_LIMIT_ROBOT) ** 2
    beta = 10.0
    lse_thermal = float((np.log(np.mean(np.exp(beta * norm_heat)))) / beta)

    row = {
        "scenario": spec.name,
        "cmd_vx": spec.cmd[0],
        "cmd_vy": spec.cmd[1],
        "cmd_wz": spec.cmd[2],
        "target_axis": ["vx", "vy", "wz"][target_axis],
        "steady_mean": round(target_mean, 5),
        "steady_std": round(target_std, 5),
        "dx_m": round(float(dx_b), 4),
        "dy_m": round(float(dy_b), 4),
        "dyaw_deg": round(dyaw_deg, 2),
        "cross_drift": round(cross_drift, 5),
        "pass": bool(dir_ok),
        "fell": bool(fell),
        "roll_rms_deg": round(roll_rms, 3),
        "pitch_rms_deg": round(pitch_rms, 3),
        "action_jerk": round(jerk_mean, 5),
        "sum_tau2_nms": round(total_tau_sq_int, 2),
        "hottest_leg": ROBOT_ORDER[hottest_leg_idx],
        "hottest_leg_rms_nm": round(float(rms_tau_per_joint[hottest_leg_idx]), 3),
        "hottest_joint": ROBOT_ORDER[hottest_any_idx],
        "hottest_joint_rms_nm": round(float(rms_tau_per_joint[hottest_any_idx]), 3),
        "lse_thermal_idx": round(lse_thermal, 5),
        "waypoints_reached": int(wp_next) if spec.is_track else 0,
        "waypoints_total": int(len(waypoints)) if spec.is_track else 0,
    }
    thermal_dict = {ROBOT_ORDER[i]: round(float(rms_tau_per_joint[i]), 4) for i in range(16)}
    return row, thermal_dict


def default_suite(include_track: bool = True) -> list[TrialSpec]:
    trials = [
        # Core bounty 1 positive single-axis
        TrialSpec("low_vx_pos_005", (+0.05, 0.0, 0.0)),
        TrialSpec("low_vy_pos_005", (0.0, +0.05, 0.0)),
        TrialSpec("low_wz_pos_005", (0.0, 0.0, +0.05)),
        # Negative single-axis symmetry
        TrialSpec("low_vx_neg_005", (-0.05, 0.0, 0.0)),
        TrialSpec("low_vy_neg_005", (0.0, -0.05, 0.0)),
        TrialSpec("low_wz_neg_005", (0.0, 0.0, -0.05)),
        # Zero-command drift
        TrialSpec("zero_cmd", (0.0, 0.0, 0.0)),
        # Low-speed sweep continuity check (0.03, 0.10, 0.20)
        TrialSpec("low_vx_003", (+0.03, 0.0, 0.0)),
        TrialSpec("low_vy_003", (0.0, +0.03, 0.0)),
        TrialSpec("low_wz_003", (0.0, 0.0, +0.03)),
        TrialSpec("mid_vx_010", (+0.10, 0.0, 0.0)),
        TrialSpec("mid_vy_010", (0.0, +0.10, 0.0)),
        TrialSpec("mid_wz_010", (0.0, 0.0, +0.10)),
        # Nominal speeds (gait + thermal reference)
        TrialSpec("nominal_vx_050", (+0.50, 0.0, 0.0)),
        TrialSpec("nominal_vx_100", (+1.00, 0.0, 0.0)),
        TrialSpec("nominal_vy_030", (0.0, +0.30, 0.0)),
        TrialSpec("nominal_wz_050", (0.0, 0.0, +0.50)),
        # High friction + joint coulomb dry friction Sim2Real stress
        TrialSpec("stress_vx_005_hf", (+0.05, 0.0, 0.0), friction=1.4, joint_coulomb_friction=0.35),
        TrialSpec("stress_vy_005_hf", (0.0, +0.05, 0.0), friction=1.4, joint_coulomb_friction=0.35),
        TrialSpec("stress_wz_005_hf", (0.0, 0.0, +0.05), friction=1.4, joint_coulomb_friction=0.35),
    ]
    if include_track:
        trials.append(TrialSpec("track_s10_050", (+0.50, 0.0, 0.0), duration_s=45.0, is_track=True))
    return trials


def write_outputs(out_dir: Path, policy_path: Path, rows: list[dict], thermals: list[dict[str, float]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    thermal_csv = out_dir / "per_joint_thermal.csv"
    with thermal_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["scenario"] + ROBOT_ORDER
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row, th in zip(rows, thermals):
            writer.writerow({"scenario": row["scenario"], **th})

    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps({"policy": str(policy_path), "rows": rows}, indent=2), encoding="utf-8")

    md_lines = [
        f"# S10 1000 Hz MuJoCo Evaluation Report",
        f"",
        f"- Policy: `{policy_path}`",
        f"- Pass count: **{sum(r['pass'] for r in rows)} / {len(rows)}**",
        f"",
        "| Scenario | Cmd (vx, vy, wz) | Steady Mean | dx / dy (m) | dyaw (°) | Cross Drift | Pass | Roll/Pitch RMS (°) | ∑τ² dt (Nm²s) | Hottest Leg (RMS Nm) |",
        "|---|---|---:|---:|---:|---:|:---:|---:|---:|---|",
    ]
    for r in rows:
        cmd_str = f"({r['cmd_vx']:+.2f}, {r['cmd_vy']:+.2f}, {r['cmd_wz']:+.2f})"
        disp_str = f"{r['dx_m']:+.3f} / {r['dy_m']:+.3f}"
        rp_str = f"{r['roll_rms_deg']:.2f} / {r['pitch_rms_deg']:.2f}"
        hot_str = f"{r['hottest_leg']} ({r['hottest_leg_rms_nm']:.2f})"
        mark = "PASS" if r["pass"] else "FAIL"
        md_lines.append(
            f"| `{r['scenario']}` | `{cmd_str}` | `{r['steady_mean']:+.4f}` | `{disp_str}` | "
            f"`{r['dyaw_deg']:+.2f}` | `{r['cross_drift']:.4f}` | **{mark}** | `{rp_str}` | "
            f"`{r['sum_tau2_nms']:.1f}` | `{hot_str}` |"
        )
    (out_dir / "baseline_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def _resolve_default_mjcf_dir(script_dir: Path) -> Path:
    env_dir = os.environ.get("S10_MJCF_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    repo_root = script_dir.parents[1]
    for cand in (
        repo_root.parent / "sdk_deploy" / "src" / "S10_sdk_deploy" / "S10_description" / "s10_mjcf" / "mjcf",
        repo_root / "deep_robotics_model" / "S10" / "mjcf",
    ):
        if cand.is_dir():
            return cand
    return repo_root / "deep_robotics_model" / "S10" / "mjcf"


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate S10 ONNX policy in 1000 Hz MuJoCo.")
    parser.add_argument(
        "--policy",
        type=Path,
        default=script_dir / "weights" / "best_s10_policy.onnx",
    )
    parser.add_argument(
        "--mjcf-dir",
        type=Path,
        default=_resolve_default_mjcf_dir(script_dir),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=script_dir / "eval_out",
    )
    parser.add_argument("--skip-track", action="store_true")
    args = parser.parse_args()

    session = make_ort_session(str(args.policy))
    trials = default_suite(include_track=not args.skip_track)
    rows: list[dict] = []
    thermals: list[dict[str, float]] = []
    for spec in trials:
        row, th = run_trial(session, args.mjcf_dir, spec)
        rows.append(row)
        thermals.append(th)
        status = "PASS" if row["pass"] else "FAIL"
        print(
            f"[{status}] {spec.name:18s} steady={row['steady_mean']:+.4f} "
            f"dx={row['dx_m']:+.3f} dy={row['dy_m']:+.3f} dyaw={row['dyaw_deg']:+.2f}° "
            f"tau2={row['sum_tau2_nms']:7.1f} hot={row['hottest_leg']}({row['hottest_leg_rms_nm']:.2f})"
        )

    write_outputs(args.out_dir, args.policy, rows, thermals)
    print(f"Saved report to {args.out_dir / 'baseline_report.md'}")


if __name__ == "__main__":
    main()

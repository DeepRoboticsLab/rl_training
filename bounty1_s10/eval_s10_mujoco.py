#!/usr/bin/env python3
"""
1000 Hz MuJoCo Sim2Sim & Sim2Real Evaluation Suite for DeepRobotics Lynx S10 (Bounty #1).

Faithfully mirrors the exact C++ deployment contract in:
  - sdk_deploy/src/S10_sdk_deploy/run_policy/s10_policy_runner.hpp
  - sdk_deploy/src/S10_sdk_deploy/interface/robot/simulation/mujoco_simulation_ros2.py
  - sdk_deploy/src/S10_sdk_deploy/state_machine/state_machine_base.h
  - sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml & S10_track.xml

Exact Control & Observation Contract:
  - Physics: 1000 Hz (DT = 0.001 s)
  - Policy:  50 Hz (DECIMATION = 20 physics steps = 0.020 s, matching 200 Hz FSM * decimation 4)
  - ONNX:    input "obs" [1, 57] float32 -> output "actions" [1, 16] float32
  - Obs[0:3]:   base_omega (body-frame gyro) * 0.25
  - Obs[3:6]:   projected_gravity = R_wb^T @ [0, 0, -1]
  - Obs[6:9]:   velocity command [cmd_vx, cmd_vy, cmd_wz] (m/s, m/s, rad/s)
  - Obs[9:25]:  joint_pos_rl (policy order) - dof_default_policy, with wheel indices 12:16 zeroed
  - Obs[25:41]: joint_vel_rl (policy order) * 0.05
  - Obs[41:57]: last_action (raw unscaled ONNX output in policy order)
  - PD Law (1000 Hz, robot order):
      leg joints (i%4 != 3): goal_pos = action * scale + default, goal_vel = 0, Kp = 80, Kd = 2
      wheel joints (i%4 == 3): goal_pos = 0, goal_vel = action * 5.0, Kp = 0, Kd = 0.8
      torque = Kp * (goal_pos - q) + Kd * (goal_vel - dq), clipped by MJCF ctrlrange (±50 / ±14 Nm)

Portable across Windows and Linux/Colab L4 (uses only stdlib + numpy + mujoco + onnxruntime).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import onnxruntime as ort

# =============================================================================
# EXACT S10 DEPLOYMENT CONTRACT CONSTANTS (from s10_policy_runner.hpp)
# =============================================================================

DT = 0.001  # 1000 Hz MuJoCo physics
POLICY_DECIMATION = 20  # 50 Hz policy (0.02 s)
POLICY_DT = DT * POLICY_DECIMATION

OBS_DIM = 57
ACTION_DIM = 16
ONNX_INPUT_NAME = "obs"
ONNX_OUTPUT_NAME = "actions"

OMEGA_SCALE = 0.25
DOF_VEL_SCALE = 0.05

ROBOT_JOINT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint",
]

POLICY_JOINT_ORDER = [
    "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
    "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
    "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
    "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
    "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
]

ROBOT2POLICY_IDX = np.array([ROBOT_JOINT_ORDER.index(j) for j in POLICY_JOINT_ORDER], dtype=np.int32)
POLICY2ROBOT_IDX = np.array([POLICY_JOINT_ORDER.index(j) for j in ROBOT_JOINT_ORDER], dtype=np.int32)

DOF_DEFAULT_POLICY = np.array([
     0.05, -0.35,  0.65,
    -0.05, -0.35,  0.65,
     0.05,  0.35, -0.65,
    -0.05,  0.35, -0.65,
     0.0,   0.0,   0.0,   0.0,
], dtype=np.float32)

DOF_DEFAULT_ROBOT = DOF_DEFAULT_POLICY[POLICY2ROBOT_IDX].copy()

ACTION_SCALE_ROBOT = np.array(
    [0.125, 0.25, 0.25, 5.0] * 4,
    dtype=np.float32,
)

KP_ROBOT = np.array([80.0, 80.0, 80.0, 0.0] * 4, dtype=np.float64)
KD_ROBOT = np.array([2.0, 2.0, 2.0, 0.8] * 4, dtype=np.float64)
IS_WHEEL_ROBOT = np.array([False, False, False, True] * 4, dtype=bool)
CTRL_LIMIT_ROBOT = np.array([50.0, 50.0, 50.0, 14.0] * 4, dtype=np.float64)

# Standing spawn height where wheels touch z=0 at DOF_DEFAULT_ROBOT:
# thigh(0.18)*cos(0.35) + shank(0.18)*cos(0.30) + wheel_r(0.081) = 0.422 m
SPAWN_BASE_Z = 0.422
TRACK_START_POS = np.array([0.0, -2.5, SPAWN_BASE_Z], dtype=np.float64)


# =============================================================================
# PATH RESOLUTION & ONNX CONTRACT VALIDATION
# =============================================================================

def resolve_sdk_deploy_dir(cli_dir: Optional[str]) -> Path:
    """Locate sdk_deploy repository across Windows local workspace or Linux/Colab."""
    candidates: List[Path] = []
    if cli_dir:
        candidates.append(Path(cli_dir))
    script_dir = Path(__file__).resolve().parent
    candidates.extend([
        script_dir.parent / "repos" / "sdk_deploy",
        Path.cwd() / "repos" / "sdk_deploy",
        Path.cwd() / "sdk_deploy",
        Path("/content/work/sdk_deploy"),
    ])
    for c in candidates:
        s10_xml = c / "src" / "S10_sdk_deploy" / "S10_description" / "s10_mjcf" / "mjcf" / "S10.xml"
        if s10_xml.is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate sdk_deploy/src/S10_sdk_deploy/.../S10.xml. "
        "Pass --sdk-deploy-dir <path> explicitly."
    )


def get_s10_asset_paths(sdk_deploy_dir: Path) -> Dict[str, Path]:
    s10_root = sdk_deploy_dir / "src" / "S10_sdk_deploy"
    mjcf_dir = s10_root / "S10_description" / "s10_mjcf" / "mjcf"
    return {
        "s10_xml": (mjcf_dir / "S10.xml").resolve(),
        "track_xml": (mjcf_dir / "S10_track.xml").resolve(),
        "mesh_dir": (mjcf_dir.parent / "meshes").resolve(),
        "factory_onnx": (s10_root / "policy" / "policy.onnx").resolve(),
    }


def create_ort_session(onnx_path: str, intra_threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def validate_onnx_contract(onnx_path: Path) -> Dict[str, Any]:
    """Verify exact [1,57] -> [1,16] float32 ONNX deployment contract and latency."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX policy not found: {onnx_path}")

    sess = create_ort_session(str(onnx_path), intra_threads=1)
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()

    errors: List[str] = []
    if len(inputs) != 1:
        errors.append(f"Expected 1 input tensor, got {len(inputs)}")
    if len(outputs) != 1:
        errors.append(f"Expected 1 output tensor, got {len(outputs)}")

    in_meta = inputs[0]
    out_meta = outputs[0]
    if in_meta.name != ONNX_INPUT_NAME:
        errors.append(f"Input name mismatch: expected '{ONNX_INPUT_NAME}', got '{in_meta.name}'")
    if out_meta.name != ONNX_OUTPUT_NAME:
        errors.append(f"Output name mismatch: expected '{ONNX_OUTPUT_NAME}', got '{out_meta.name}'")
    if in_meta.type != "tensor(float)":
        errors.append(f"Input dtype mismatch: expected tensor(float), got {in_meta.type}")
    if out_meta.type != "tensor(float)":
        errors.append(f"Output dtype mismatch: expected tensor(float), got {out_meta.type}")
    if len(in_meta.shape) != 2 or in_meta.shape[1] != OBS_DIM:
        errors.append(f"Input shape mismatch: expected [1,{OBS_DIM}], got {in_meta.shape}")
    if len(out_meta.shape) != 2 or out_meta.shape[1] != ACTION_DIM:
        errors.append(f"Output shape mismatch: expected [1,{ACTION_DIM}], got {out_meta.shape}")

    dummy = np.zeros((1, OBS_DIM), dtype=np.float32)
    # Warmup + timing
    for _ in range(10):
        out = sess.run([out_meta.name], {in_meta.name: dummy})[0]
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        out = sess.run([out_meta.name], {in_meta.name: dummy})[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0 / iters

    if out.shape != (1, ACTION_DIM):
        errors.append(f"Runtime output shape mismatch: expected (1,{ACTION_DIM}), got {out.shape}")
    if not np.all(np.isfinite(out)):
        errors.append("Non-finite output on zero observation!")

    return {
        "policy_path": str(onnx_path.resolve()),
        "file_size_bytes": onnx_path.stat().st_size,
        "input_name": in_meta.name,
        "input_shape": [int(x) if isinstance(x, int) else str(x) for x in in_meta.shape],
        "input_type": in_meta.type,
        "output_name": out_meta.name,
        "output_shape": [int(x) if isinstance(x, int) else str(x) for x in out_meta.shape],
        "output_type": out_meta.type,
        "cpu_latency_ms": round(latency_ms, 4),
        "contract_ok": len(errors) == 0,
        "errors": errors,
    }


# =============================================================================
# TERRAIN / OBSTACLE XML GENERATORS (in-memory, portable MuJoCo 3.x & 4.x)
# =============================================================================

def load_base_s10_xml(s10_xml_path: Path, mesh_dir: Path) -> str:
    raw = s10_xml_path.read_text(encoding="utf-8")
    mesh_posix = mesh_dir.resolve().as_posix().rstrip("/") + "/"
    return re.sub(r'meshdir="[^"]*"', f'meshdir="{mesh_posix}"', raw)


def inject_world_geoms(base_xml: str, extra_geoms: str) -> str:
    if not extra_geoms.strip():
        return base_xml
    return base_xml.replace("</worldbody>", f"{extra_geoms}\n  </worldbody>")


def build_steps_xml(step_height: float, num_steps: int = 3, tread: float = 0.35) -> str:
    """Ascending staircase starting at x=1.5m with wide lateral clearance (y in [-6, 6])."""
    geoms: List[str] = []
    for k in range(num_steps):
        z_top = (k + 1) * step_height
        x_start = 1.5 + k * tread
        x_end = 15.0 if k == num_steps - 1 else 1.5 + (k + 1) * tread
        cx = 0.5 * (x_start + x_end)
        hx = 0.5 * (x_end - x_start)
        geoms.append(
            f'<geom name="step_{k}" type="box" pos="{cx:.4f} 0.0 {z_top / 2.0:.4f}" '
            f'size="{hx:.4f} 6.0 {z_top / 2.0:.4f}" condim="3" friction="1 0.01 0.01" '
            f'rgba="0.50 0.52 0.60 1"/>'
        )
    return "\n".join(geoms)


def build_boxes_12cm_xml() -> str:
    """
    Deterministic field of staggered discrete 12 cm & 5 cm blocks (0.44m x 0.44m footprint,
    matching IsaacLab MeshRandomGridTerrainCfg grid_width=0.45m), forcing asymmetric per-wheel
    impacts and drops along x in [1.5, 10.6] m.
    """
    geoms: List[str] = []
    idx = 0
    for ix in range(14):
        x = 1.5 + ix * 0.65
        for iy in range(-5, 6):
            y = iy * 0.50
            h = 0.12 if (ix + iy) % 2 == 0 else 0.05
            geoms.append(
                f'<geom name="box_{idx}" type="box" pos="{x:.4f} {y:.4f} {h / 2.0:.4f}" '
                f'size="0.22 0.22 {h / 2.0:.4f}" condim="3" friction="1 0.01 0.01" '
                f'rgba="0.60 0.45 0.35 1"/>'
            )
            idx += 1
    return "\n".join(geoms)


def build_slope_xml(deg: float, length: float = 6.0) -> str:
    """Wide inclined ramp starting cleanly at (x=1.5, z=0) + flat top landing."""
    rad = math.radians(deg)
    thick = 0.10
    cx = 1.5 + 0.5 * length * math.cos(rad) + 0.5 * thick * math.sin(rad)
    cz = 0.5 * length * math.sin(rad) - 0.5 * thick * math.cos(rad)
    qw = math.cos(-rad / 2.0)
    qy = math.sin(-rad / 2.0)
    x_top = 1.5 + length * math.cos(rad)
    z_top = length * math.sin(rad)
    return (
        f'<geom name="ramp" type="box" pos="{cx:.5f} 0.0 {cz:.5f}" quat="{qw:.6f} 0 {qy:.6f} 0" '
        f'size="{length / 2.0:.4f} 8.0 {thick / 2.0:.4f}" condim="3" friction="1 0.01 0.01" '
        f'rgba="0.45 0.55 0.45 1"/>\n'
        f'<geom name="landing" type="box" pos="{x_top + 4.0:.5f} 0.0 {z_top / 2.0:.5f}" '
        f'size="4.0 8.0 {z_top / 2.0:.5f}" condim="3" friction="1 0.01 0.01" '
        f'rgba="0.45 0.55 0.45 1"/>'
    )


# =============================================================================
# SCENARIO SPECIFICATION & PHYSICS KERNEL
# =============================================================================

@dataclass
class ScenarioSpec:
    name: str
    group: str  # "zero", "low_speed", "sweep_x", "sweep_y", "sweep_yaw", "stress", "obstacle"
    cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    settle_s: float = 2.0
    duration_s: float = 10.0
    ss_start_s: float = 2.0
    # Terrain
    terrain: str = "flat"  # flat, track, step_0.08, step_0.12, step_0.16, obs_boxes_12cm, slope_15, slope_25
    # Sim2Real perturbations
    friction: Optional[float] = None
    stiction_nm: float = 0.0
    payload_kg: float = 0.0
    com_shift_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_scale: float = 1.0
    action_delay_ms: int = 0
    # Metadata
    axis: Optional[str] = None  # "x", "y", "yaw", None
    stress_tag: Optional[str] = None


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    R = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def rotmat_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    """Intrinsic ZYX Euler angles (roll, pitch, yaw) matching mujoco_simulation_ros2.py."""
    pitch = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


# Per-process worker caches so multiprocessing avoids reloading XML/ONNX repeatedly
_WORKER_CACHE: Dict[str, Any] = {}


def _get_worker_resources(onnx_path: str, s10_xml_path: str, track_xml_path: str, mesh_dir: str):
    key = (onnx_path, s10_xml_path, track_xml_path)
    if _WORKER_CACHE.get("key") != key:
        _WORKER_CACHE.clear()
        _WORKER_CACHE["key"] = key
        _WORKER_CACHE["sess"] = create_ort_session(onnx_path, intra_threads=1)
        _WORKER_CACHE["base_xml"] = load_base_s10_xml(Path(s10_xml_path), Path(mesh_dir))
        _WORKER_CACHE["track_xml_path"] = track_xml_path
        _WORKER_CACHE["models"] = {}
    return _WORKER_CACHE


def _get_terrain_model(cache: Dict[str, Any], terrain: str, has_perturb: bool) -> mujoco.MjModel:
    """Return a clean MjModel (fresh copy when perturbed so base cache stays pristine)."""
    if terrain == "track":
        if "track" not in cache["models"]:
            m = mujoco.MjModel.from_xml_path(cache["track_xml_path"])
            m.opt.timestep = DT
            cache["models"]["track"] = m
        return mujoco.MjModel.from_xml_path(cache["track_xml_path"]) if has_perturb else cache["models"]["track"]

    if terrain not in cache["models"]:
        base_xml = cache["base_xml"]
        if terrain == "flat":
            xml_str = base_xml
        elif terrain == "step_0.08":
            xml_str = inject_world_geoms(base_xml, build_steps_xml(0.08, num_steps=3, tread=0.35))
        elif terrain == "step_0.12":
            xml_str = inject_world_geoms(base_xml, build_steps_xml(0.12, num_steps=3, tread=0.35))
        elif terrain == "step_0.16":
            xml_str = inject_world_geoms(base_xml, build_steps_xml(0.16, num_steps=2, tread=0.45))
        elif terrain == "obs_boxes_12cm":
            xml_str = inject_world_geoms(base_xml, build_boxes_12cm_xml())
        elif terrain == "slope_15":
            xml_str = inject_world_geoms(base_xml, build_slope_xml(15.0, length=6.0))
        elif terrain == "slope_25":
            xml_str = inject_world_geoms(base_xml, build_slope_xml(25.0, length=6.0))
        else:
            raise ValueError(f"Unknown terrain: {terrain}")
        cache["models"][terrain] = xml_str

    if has_perturb:
        m = mujoco.MjModel.from_xml_string(cache["models"][terrain])
        m.opt.timestep = DT
        return m

    compiled_key = f"_mj_{terrain}"
    if compiled_key not in cache["models"]:
        m = mujoco.MjModel.from_xml_string(cache["models"][terrain])
        m.opt.timestep = DT
        cache["models"][compiled_key] = m
    return cache["models"][compiled_key]


def _extract_track_waypoints(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    wps: List[Tuple[int, np.ndarray]] = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name and name.startswith("track_waypoint_"):
            parts = name.split("_")
            if len(parts) >= 3 and parts[2].isdigit():
                wps.append((int(parts[2]), data.geom_xpos[geom_id].copy()))
    wps.sort(key=lambda x: x[0])
    return np.array([p for _, p in wps], dtype=np.float64)


def run_single_scenario(args: Tuple[ScenarioSpec, str, str, str, str]) -> Dict[str, Any]:
    spec, onnx_path, s10_xml_path, track_xml_path, mesh_dir = args
    cache = _get_worker_resources(onnx_path, s10_xml_path, track_xml_path, mesh_dir)
    sess: ort.InferenceSession = cache["sess"]

    has_perturb = (
        spec.friction is not None
        or spec.stiction_nm > 0.0
        or spec.payload_kg != 0.0
        or spec.com_shift_xyz != (0.0, 0.0, 0.0)
        or spec.torque_scale != 1.0
    )
    model = _get_terrain_model(cache, spec.terrain, has_perturb)
    model.opt.timestep = DT

    # Apply Sim2Real perturbations directly to MuJoCo model parameters
    if spec.friction is not None:
        for g in range(model.ngeom):
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
                model.geom_friction[g, 0] = float(spec.friction)
    if spec.stiction_nm > 0.0:
        model.dof_frictionloss[6:22] = float(spec.stiction_nm)
    if spec.payload_kg != 0.0:
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        orig_mass = float(model.body_mass[base_id])
        new_mass = orig_mass + float(spec.payload_kg)
        ratio = new_mass / orig_mass
        model.body_mass[base_id] = new_mass
        model.body_inertia[base_id] *= ratio
    if spec.com_shift_xyz != (0.0, 0.0, 0.0):
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        model.body_ipos[base_id, 0] += float(spec.com_shift_xyz[0])
        model.body_ipos[base_id, 1] += float(spec.com_shift_xyz[1])
        model.body_ipos[base_id, 2] += float(spec.com_shift_xyz[2])
    if spec.torque_scale != 1.0:
        model.actuator_ctrlrange[:] *= float(spec.torque_scale)

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Initial pose
    if spec.terrain == "track":
        data.qpos[0:3] = TRACK_START_POS
        # Face +Y (towards WP 0 -> WP 1): yaw = +pi/2
        data.qpos[3:7] = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
    else:
        data.qpos[0:3] = [0.0, 0.0, SPAWN_BASE_Z]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:23] = DOF_DEFAULT_ROBOT
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    waypoints = _extract_track_waypoints(model, data) if spec.terrain == "track" else None
    wp_idx = 0
    track_seg_lengths = (
        np.linalg.norm(np.diff(waypoints[:, :2], axis=0), axis=1)
        if waypoints is not None and len(waypoints) > 1
        else None
    )

    settle_steps = int(round(spec.settle_s / DT))
    eval_steps = int(round(spec.duration_s / DT))
    total_steps = settle_steps + eval_steps
    ss_start_step = settle_steps + int(round(spec.ss_start_s / DT))

    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    cur_goal_pos = DOF_DEFAULT_ROBOT.astype(np.float64).copy()
    cur_goal_vel = np.zeros(ACTION_DIM, dtype=np.float64)

    # Action delay FIFO at 1000 Hz (1 step = 1 ms)
    delay_steps = int(round(spec.action_delay_ms))
    delay_buf: deque[Tuple[np.ndarray, np.ndarray]] = deque()
    for _ in range(delay_steps):
        delay_buf.append((cur_goal_pos.copy(), cur_goal_vel.copy()))

    # Accumulators (computed over eval window [settle_steps, total_steps))
    tau_sq_sum = np.zeros(ACTION_DIM, dtype=np.float64)
    tau_samples = 0

    roll_sq_sum = 0.0
    pitch_sq_sum = 0.0
    z_samples: List[float] = []
    yaw_samples: List[float] = []

    ss_vx_sum = 0.0
    ss_vy_sum = 0.0
    ss_wz_sum = 0.0
    ss_samples = 0

    action_hist: List[np.ndarray] = []

    fallen = False
    nan_detected = False
    pos_start = None
    R0_yaw = None
    max_x = -1e9
    max_z = -1e9
    min_z = 1e9

    for step in range(total_steps):
        # 50 Hz policy step
        if step % POLICY_DECIMATION == 0:
            # Refresh kinematics & body velocities after mj_step so site_xmat/cvel
            # (and thus base_quat & gyro sensordata) are exact at the current step.
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_sensorPos(model, data)
            mujoco.mj_sensorVel(model, data)
            q_world = data.sensordata[0:4]
            R_wb = quat_to_rotmat(q_world)
            proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            omega = data.sensordata[7:10]

            q_j = data.qpos[7:23]
            dq_j = data.qvel[6:22]
            jpos_rl = q_j[ROBOT2POLICY_IDX].astype(np.float32)
            jpos_rl[12:16] = 0.0
            jpos_rl -= DOF_DEFAULT_POLICY
            jvel_rl = (dq_j[ROBOT2POLICY_IDX] * DOF_VEL_SCALE).astype(np.float32)

            if step < settle_steps:
                cmd_vec = np.zeros(3, dtype=np.float32)
            elif spec.terrain == "track" and waypoints is not None:
                pos_xy = data.qpos[0:2]
                while wp_idx < len(waypoints) and float(np.linalg.norm(pos_xy - waypoints[wp_idx, :2])) < 0.6:
                    wp_idx += 1
                if wp_idx < len(waypoints):
                    diff = waypoints[wp_idx, :2] - pos_xy
                    des_yaw = math.atan2(float(diff[1]), float(diff[0]))
                    cur_yaw = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
                    err = (des_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
                    wz_cmd = max(-0.8, min(0.8, 1.5 * err))
                    vx_cmd = 0.8 if abs(err) < 0.5 else 0.25
                    cmd_vec = np.array([vx_cmd, 0.0, wz_cmd], dtype=np.float32)
                else:
                    cmd_vec = np.zeros(3, dtype=np.float32)
            else:
                cmd_vec = np.array(spec.cmd, dtype=np.float32)

            obs = np.concatenate([
                (omega * OMEGA_SCALE).astype(np.float32),
                proj_g.astype(np.float32),
                cmd_vec,
                jpos_rl,
                jvel_rl,
                last_action,
            ])[None, :]

            action = sess.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: obs})[0][0].astype(np.float32)
            if not np.all(np.isfinite(action)):
                nan_detected = True
                action = np.zeros(ACTION_DIM, dtype=np.float32)
            last_action = action.copy()
            if step >= settle_steps:
                action_hist.append(action.copy())

            tmp_robot = action[POLICY2ROBOT_IDX] * ACTION_SCALE_ROBOT + DOF_DEFAULT_ROBOT
            cur_goal_pos = np.where(IS_WHEEL_ROBOT, 0.0, tmp_robot.astype(np.float64))
            cur_goal_vel = np.where(IS_WHEEL_ROBOT, tmp_robot.astype(np.float64), 0.0)

        # Apply optional delay buffer at 1000 Hz
        if delay_steps > 0:
            delay_buf.append((cur_goal_pos.copy(), cur_goal_vel.copy()))
            applied_pos, applied_vel = delay_buf.popleft()
        else:
            applied_pos, applied_vel = cur_goal_pos, cur_goal_vel

        # 1000 Hz PD law matching mujoco_simulation_ros2.py
        q_j = data.qpos[7:23]
        dq_j = data.qvel[6:22]
        tau_cmd = KP_ROBOT * (applied_pos - q_j) + KD_ROBOT * (applied_vel - dq_j)
        if spec.torque_scale != 1.0:
            tau_cmd = tau_cmd * float(spec.torque_scale)
        data.ctrl[:] = tau_cmd
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            nan_detected = True
            fallen = True
            break

        # Capture start-of-eval reference frame right at step == settle_steps
        if step == settle_steps:
            pos_start = data.qpos[0:3].copy()
            R0 = quat_to_rotmat(data.qpos[3:7])
            yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
            R0_yaw = np.array(
                [[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]],
                dtype=np.float64,
            )

        if step >= settle_steps:
            af = data.actuator_force  # Exact applied motor torque after ctrlrange clipping
            tau_sq_sum += af * af
            tau_samples += 1

            R_cur = quat_to_rotmat(data.qpos[3:7])
            roll, pitch, yaw = rotmat_to_rpy(R_cur)
            roll_sq_sum += roll * roll
            pitch_sq_sum += pitch * pitch
            z_val = float(data.qpos[2])
            z_samples.append(z_val)
            yaw_samples.append(yaw)

            max_x = max(max_x, float(data.qpos[0]))
            max_z = max(max_z, z_val)
            min_z = min(min_z, z_val)

            # Fall criterion: body tilt > ~65 deg (R[2,2] < 0.42) or severe collapse (flat ground z < 0.16)
            if float(R_cur[2, 2]) < 0.42 or (spec.terrain == "flat" and z_val < 0.16):
                fallen = True

            if step >= ss_start_step:
                v_body = R_cur.T @ data.qvel[0:3]
                ss_vx_sum += float(v_body[0])
                ss_vy_sum += float(v_body[1])
                ss_wz_sum += float(data.qvel[5])
                ss_samples += 1

    # Aggregate metrics
    if pos_start is None:
        pos_start = np.zeros(3)
        R0_yaw = np.eye(2)

    pos_end = data.qpos[0:3].copy()
    dxy_world = pos_end[:2] - pos_start[:2]
    dxy_local = R0_yaw.T @ dxy_world
    disp_x = float(dxy_local[0])
    disp_y = float(dxy_local[1])
    drift_xy = float(np.linalg.norm(dxy_world))

    if len(yaw_samples) >= 2:
        yaws_u = np.unwrap(np.array(yaw_samples, dtype=np.float64))
        dyaw_rad = float(yaws_u[-1] - yaws_u[0])
    else:
        dyaw_rad = 0.0
    dyaw_deg = math.degrees(dyaw_rad)

    ss_vx = ss_vx_sum / max(ss_samples, 1)
    ss_vy = ss_vy_sum / max(ss_samples, 1)
    ss_wz = ss_wz_sum / max(ss_samples, 1)

    roll_rms_deg = math.degrees(math.sqrt(roll_sq_sum / max(tau_samples, 1)))
    pitch_rms_deg = math.degrees(math.sqrt(pitch_sq_sum / max(tau_samples, 1)))
    base_z_mean = float(np.mean(z_samples)) if z_samples else 0.0
    base_z_std = float(np.std(z_samples)) if z_samples else 0.0

    # Action smoothness (rate & jerk in policy space)
    if len(action_hist) >= 3:
        A = np.stack(action_hist, axis=0)  # [T, 16]
        da = np.diff(A, axis=0) / POLICY_DT
        dda = np.diff(A, n=2, axis=0) / (POLICY_DT ** 2)
        action_rate_rms = float(np.sqrt(np.mean(da * da)))
        action_jerk_rms = float(np.sqrt(np.mean(dda * dda)))
    else:
        action_rate_rms = 0.0
        action_jerk_rms = 0.0

    # Per-joint thermal metrics (all 16 named joints in ROBOT_JOINT_ORDER)
    n_t = max(tau_samples, 1)
    per_joint_rms_arr = np.sqrt(tau_sq_sum / n_t)
    per_joint_sum_tau2_arr = tau_sq_sum * DT  # integral tau^2 dt (N^2 m^2 s)
    per_joint_rms = {ROBOT_JOINT_ORDER[i]: round(float(per_joint_rms_arr[i]), 5) for i in range(ACTION_DIM)}
    per_joint_sum_tau2 = {ROBOT_JOINT_ORDER[i]: round(float(per_joint_sum_tau2_arr[i]), 4) for i in range(ACTION_DIM)}
    total_sum_tau2 = float(per_joint_sum_tau2_arr.sum())
    mean_power_proxy = float(tau_sq_sum.sum() / n_t)  # mean sum(tau_j^2) (N^2 m^2)

    # Primary & cross-axis metrics
    primary_actual = None
    primary_cmd = None
    tracking_ratio = None
    cross_axis_drift_m = None
    yaw_coupling_deg = abs(dyaw_deg)
    yaw_coupling_rad_s = abs(ss_wz)

    if spec.axis == "x":
        primary_cmd = spec.cmd[0]
        primary_actual = ss_vx
        tracking_ratio = ss_vx / primary_cmd if abs(primary_cmd) > 1e-9 else None
        cross_axis_drift_m = abs(disp_y)
    elif spec.axis == "y":
        primary_cmd = spec.cmd[1]
        primary_actual = ss_vy
        tracking_ratio = ss_vy / primary_cmd if abs(primary_cmd) > 1e-9 else None
        cross_axis_drift_m = abs(disp_x)
    elif spec.axis == "yaw":
        primary_cmd = spec.cmd[2]
        primary_actual = ss_wz
        tracking_ratio = ss_wz / primary_cmd if abs(primary_cmd) > 1e-9 else None
        cross_axis_drift_m = drift_xy

    # Track-specific progress
    track_progress_m = None
    if spec.terrain == "track" and waypoints is not None and track_seg_lengths is not None:
        completed = float(track_seg_lengths[: max(0, wp_idx - 1)].sum()) if wp_idx > 1 else 0.0
        if wp_idx < len(waypoints) and wp_idx >= 1:
            prev_wp = waypoints[wp_idx - 1, :2]
            next_wp = waypoints[wp_idx, :2]
            seg = next_wp - prev_wp
            seg_len = float(np.linalg.norm(seg))
            if seg_len > 1e-6:
                proj = float(np.dot(data.qpos[0:2] - prev_wp, seg) / seg_len)
                completed += max(0.0, min(seg_len, proj))
        track_progress_m = round(completed, 4)

    result: Dict[str, Any] = {
        "name": spec.name,
        "group": spec.group,
        "terrain": spec.terrain,
        "cmd": [float(c) for c in spec.cmd],
        "axis": spec.axis,
        "stress_tag": spec.stress_tag,
        "duration_s": spec.duration_s,
        "ss_window_s": [spec.ss_start_s, spec.duration_s],
        "fallen": bool(fallen),
        "nan_detected": bool(nan_detected),
        "ss_vx": round(ss_vx, 5),
        "ss_vy": round(ss_vy, 5),
        "ss_wz": round(ss_wz, 5),
        "primary_cmd": primary_cmd,
        "primary_actual": round(primary_actual, 5) if primary_actual is not None else None,
        "tracking_ratio": round(tracking_ratio, 4) if tracking_ratio is not None else None,
        "disp_x_m": round(disp_x, 5),
        "disp_y_m": round(disp_y, 5),
        "drift_xy_m": round(drift_xy, 5),
        "dyaw_deg": round(dyaw_deg, 4),
        "cross_axis_drift_m": round(cross_axis_drift_m, 5) if cross_axis_drift_m is not None else None,
        "yaw_coupling_deg": round(yaw_coupling_deg, 4),
        "yaw_coupling_rad_s": round(yaw_coupling_rad_s, 5),
        "end_pos": [round(float(x), 4) for x in pos_end],
        "max_x_m": round(max_x, 4),
        "max_z_m": round(max_z, 4),
        "min_z_m": round(min_z, 4),
        "roll_rms_deg": round(roll_rms_deg, 4),
        "pitch_rms_deg": round(pitch_rms_deg, 4),
        "base_z_mean_m": round(base_z_mean, 5),
        "base_z_std_m": round(base_z_std, 5),
        "action_rate_rms": round(action_rate_rms, 4),
        "action_jerk_rms": round(action_jerk_rms, 4),
        "total_sum_tau2": round(total_sum_tau2, 3),
        "mean_sum_tau2": round(mean_power_proxy, 3),
        "per_joint_rms_nm": per_joint_rms,
        "per_joint_sum_tau2": per_joint_sum_tau2,
    }
    if spec.terrain == "track":
        result["waypoints_reached"] = int(wp_idx)
        result["waypoints_total"] = int(len(waypoints)) if waypoints is not None else 0
        result["track_progress_m"] = track_progress_m

    return result


# =============================================================================
# FULL BENCHMARK SUITE DEFINITIONS
# =============================================================================

def build_scenarios(suite: str = "all", quick: bool = False) -> List[ScenarioSpec]:
    scenarios: List[ScenarioSpec] = []

    include_core = suite in ("all", "core")
    include_sweep = suite in ("all", "sweep")
    include_stress = suite in ("all", "stress")
    include_obstacles = suite in ("all", "obstacles")

    # (a) Zero command (10s)
    if include_core:
        scenarios.append(ScenarioSpec(
            name="zero_cmd", group="zero", cmd=(0.0, 0.0, 0.0),
            settle_s=2.0, duration_s=10.0, ss_start_s=2.0, axis=None,
        ))

        # (b) Single-axis +0.05 and -0.05 for X, Y, Yaw (10s, ss 2-10s)
        for name, cmd, axis in [
            ("low_x_p005", (0.05, 0.0, 0.0), "x"),
            ("low_x_m005", (-0.05, 0.0, 0.0), "x"),
            ("low_y_p005", (0.0, 0.05, 0.0), "y"),
            ("low_y_m005", (0.0, -0.05, 0.0), "y"),
            ("low_yaw_p005", (0.0, 0.0, 0.05), "yaw"),
            ("low_yaw_m005", (0.0, 0.0, -0.05), "yaw"),
        ]:
            scenarios.append(ScenarioSpec(
                name=name, group="low_speed", cmd=cmd,
                settle_s=2.0, duration_s=10.0, ss_start_s=2.0, axis=axis,
            ))

    # (c) Monotonicity & Nominal Speed Calibration Sweep
    if include_sweep:
        x_vals = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.50, 1.00]
        y_vals = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.40, 0.50]
        yaw_vals = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25, 0.50, 0.60]
        if quick:
            x_vals = [0.05, 0.10, 0.50, 1.00]
            y_vals = [0.05, 0.10, 0.40, 0.50]
            yaw_vals = [0.05, 0.10, 0.50, 0.60]

        for v in x_vals:
            dur = 10.0 if v in (0.05, 0.50, 1.00) else 6.0
            scenarios.append(ScenarioSpec(
                name=f"sweep_x_{v:.2f}", group="sweep_x", cmd=(v, 0.0, 0.0),
                settle_s=2.0, duration_s=dur, ss_start_s=2.0, axis="x",
            ))
        for v in y_vals:
            dur = 10.0 if v in (0.05, 0.40, 0.50) else 6.0
            scenarios.append(ScenarioSpec(
                name=f"sweep_y_{v:.2f}", group="sweep_y", cmd=(0.0, v, 0.0),
                settle_s=2.0, duration_s=dur, ss_start_s=2.0, axis="y",
            ))
        for v in yaw_vals:
            dur = 10.0 if v in (0.05, 0.50, 0.60) else 6.0
            scenarios.append(ScenarioSpec(
                name=f"sweep_yaw_{v:.2f}", group="sweep_yaw", cmd=(0.0, 0.0, v),
                settle_s=2.0, duration_s=dur, ss_start_s=2.0, axis="yaw",
            ))

    # (d) Sim2Real Stress Suite on +0.05 X, Y, Yaw
    if include_stress:
        stress_configs = [
            ("friction_0.4", dict(friction=0.4)),
            ("friction_0.8", dict(friction=0.8)),
            ("friction_1.4", dict(friction=1.4)),
            ("stiction_0.3Nm", dict(stiction_nm=0.3)),
            ("stiction_0.5Nm", dict(stiction_nm=0.5)),
            ("payload_3kg", dict(payload_kg=3.0)),
            ("payload_5kg", dict(payload_kg=5.0)),
            ("com_x_p2cm", dict(com_shift_xyz=(0.02, 0.0, 0.0))),
            ("com_x_m2cm", dict(com_shift_xyz=(-0.02, 0.0, 0.0))),
            ("com_y_p2cm", dict(com_shift_xyz=(0.0, 0.02, 0.0))),
            ("com_y_m2cm", dict(com_shift_xyz=(0.0, -0.02, 0.0))),
            ("torque_m15pct", dict(torque_scale=0.85)),
            ("delay_20ms", dict(action_delay_ms=20)),
            ("combined_harsh", dict(friction=0.8, stiction_nm=0.3, payload_kg=3.0, torque_scale=0.90, action_delay_ms=20)),
        ]
        if quick:
            stress_configs = [
                ("friction_0.4", dict(friction=0.4)),
                ("stiction_0.5Nm", dict(stiction_nm=0.5)),
                ("payload_5kg", dict(payload_kg=5.0)),
                ("torque_m15pct", dict(torque_scale=0.85)),
                ("delay_20ms", dict(action_delay_ms=20)),
                ("combined_harsh", dict(friction=0.8, stiction_nm=0.3, payload_kg=3.0, torque_scale=0.90, action_delay_ms=20)),
            ]

        for tag, kwargs in stress_configs:
            for axis, cmd in [("x", (0.05, 0.0, 0.0)), ("y", (0.0, 0.05, 0.0)), ("yaw", (0.0, 0.0, 0.05))]:
                scenarios.append(ScenarioSpec(
                    name=f"stress_{tag}_{axis}",
                    group="stress",
                    cmd=cmd,
                    settle_s=1.5,
                    duration_s=8.0,
                    ss_start_s=2.0,
                    axis=axis,
                    stress_tag=tag,
                    **kwargs,
                ))

    # (e) Obstacle & Terrain Suite
    if include_obstacles:
        obs_specs = [
            ScenarioSpec(
                name="obs_track_official", group="obstacle", terrain="track",
                cmd=(0.8, 0.0, 0.0), settle_s=1.5, duration_s=45.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_step_0.08m", group="obstacle", terrain="step_0.08",
                cmd=(1.5, 0.0, 0.0), settle_s=1.5, duration_s=10.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_step_0.12m", group="obstacle", terrain="step_0.12",
                cmd=(1.5, 0.0, 0.0), settle_s=1.5, duration_s=10.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_step_0.16m", group="obstacle", terrain="step_0.16",
                cmd=(1.5, 0.0, 0.0), settle_s=1.5, duration_s=10.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_boxes_12cm_1.5", group="obstacle", terrain="obs_boxes_12cm",
                cmd=(1.5, 0.0, 0.0), settle_s=1.5, duration_s=10.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_boxes_12cm_1.8", group="obstacle", terrain="obs_boxes_12cm",
                cmd=(1.8, 0.0, 0.0), settle_s=1.5, duration_s=10.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_slope_15deg", group="obstacle", terrain="slope_15",
                cmd=(1.0, 0.0, 0.0), settle_s=1.5, duration_s=12.0, ss_start_s=2.0, axis="x",
            ),
            ScenarioSpec(
                name="obs_slope_25deg", group="obstacle", terrain="slope_25",
                cmd=(1.0, 0.0, 0.0), settle_s=1.5, duration_s=12.0, ss_start_s=2.0, axis="x",
            ),
        ]
        if quick:
            obs_specs = [s for s in obs_specs if s.name in (
                "obs_track_official", "obs_step_0.12m", "obs_step_0.16m", "obs_boxes_12cm_1.5", "obs_slope_25deg"
            )]
        scenarios.extend(obs_specs)

    return scenarios


# =============================================================================
# AGGREGATION, THERMAL AUDIT & COMPETITIVE SCORECARD
# =============================================================================

def aggregate_per_joint_metrics(results_map: Dict[str, Dict[str, Any]], names: List[str]) -> Dict[str, Any]:
    """Compute RMS-across-scenarios per joint and mean sum_tau2 per joint for a set of scenarios."""
    valid = [results_map[n] for n in names if n in results_map]
    if not valid:
        return {}
    rms_per_joint: Dict[str, float] = {}
    sum_tau2_per_joint: Dict[str, float] = {}
    for j in ROBOT_JOINT_ORDER:
        # Root-mean-square across scenarios (weighted equally per scenario)
        rms_vals = [r["per_joint_rms_nm"][j] for r in valid]
        s2_vals = [r["per_joint_sum_tau2"][j] for r in valid]
        rms_per_joint[j] = round(float(math.sqrt(sum(v * v for v in rms_vals) / len(rms_vals))), 5)
        sum_tau2_per_joint[j] = round(float(sum(s2_vals) / len(s2_vals)), 4)

    return {
        "scenario_count": len(valid),
        "scenario_names": [r["name"] for r in valid],
        "mean_total_sum_tau2": round(float(sum(r["total_sum_tau2"] for r in valid) / len(valid)), 3),
        "mean_roll_rms_deg": round(float(sum(r["roll_rms_deg"] for r in valid) / len(valid)), 4),
        "mean_pitch_rms_deg": round(float(sum(r["pitch_rms_deg"] for r in valid) / len(valid)), 4),
        "mean_base_z_std_m": round(float(sum(r["base_z_std_m"] for r in valid) / len(valid)), 5),
        "mean_action_rate_rms": round(float(sum(r["action_rate_rms"] for r in valid) / len(valid)), 4),
        "mean_action_jerk_rms": round(float(sum(r["action_jerk_rms"] for r in valid) / len(valid)), 4),
        "per_joint_rms_nm": rms_per_joint,
        "per_joint_mean_sum_tau2": sum_tau2_per_joint,
    }


def compute_monotonicity(results: List[Dict[str, Any]], group: str) -> Dict[str, Any]:
    rows = [r for r in results if r["group"] == group]
    if not rows:
        return {}
    rows.sort(key=lambda r: float(r["primary_cmd"]))
    cmds = [float(r["primary_cmd"]) for r in rows]
    acts = [float(r["primary_actual"]) for r in rows]
    drops = [acts[i] - acts[i + 1] for i in range(len(acts) - 1)]
    max_drop = max(drops) if drops else 0.0
    strictly_monotonic = all(d <= 0.003 for d in drops)
    return {
        "cmds": cmds,
        "actuals": acts,
        "strictly_monotonic": strictly_monotonic,
        "max_drop": round(float(max_drop), 5),
    }


def compare_thermal(cand_agg: Dict[str, Any], base_agg: Dict[str, Any]) -> Dict[str, Any]:
    """Compare all 16 individual joints RMS torque & sum_tau2 vs factory baseline."""
    if not cand_agg or not base_agg:
        return {}
    joint_deltas: Dict[str, Dict[str, Any]] = {}
    worst_rms_pct = -1e9
    worst_rms_joint = ""
    worst_s2_pct = -1e9
    worst_s2_joint = ""
    hotter_joints: List[str] = []

    for j in ROBOT_JOINT_ORDER:
        c_rms = cand_agg["per_joint_rms_nm"][j]
        b_rms = base_agg["per_joint_rms_nm"][j]
        c_s2 = cand_agg["per_joint_mean_sum_tau2"][j]
        b_s2 = base_agg["per_joint_mean_sum_tau2"][j]
        rms_pct = ((c_rms - b_rms) / b_rms * 100.0) if b_rms > 1e-6 else 0.0
        s2_pct = ((c_s2 - b_s2) / b_s2 * 100.0) if b_s2 > 1e-6 else 0.0
        exceeds = (rms_pct > 0.0) or (s2_pct > 0.0)
        if exceeds:
            hotter_joints.append(j)
        if rms_pct > worst_rms_pct:
            worst_rms_pct = rms_pct
            worst_rms_joint = j
        if s2_pct > worst_s2_pct:
            worst_s2_pct = s2_pct
            worst_s2_joint = j
        joint_deltas[j] = {
            "cand_rms_nm": c_rms,
            "factory_rms_nm": b_rms,
            "rms_delta_pct": round(rms_pct, 2),
            "cand_sum_tau2": c_s2,
            "factory_sum_tau2": b_s2,
            "sum_tau2_delta_pct": round(s2_pct, 2),
            "exceeds_factory": exceeds,
        }

    total_s2_pct = (
        (cand_agg["mean_total_sum_tau2"] - base_agg["mean_total_sum_tau2"])
        / max(base_agg["mean_total_sum_tau2"], 1e-6)
        * 100.0
    )
    return {
        "total_sum_tau2_delta_pct": round(total_s2_pct, 2),
        "worst_rms_joint": worst_rms_joint,
        "worst_rms_delta_pct": round(worst_rms_pct, 2),
        "worst_sum_tau2_joint": worst_s2_joint,
        "worst_sum_tau2_delta_pct": round(worst_s2_pct, 2),
        "any_joint_exceeds_factory": len(hotter_joints) > 0,
        "hotter_joints": hotter_joints,
        "per_joint": joint_deltas,
    }


# 16 non-stress scenarios where official Factory policy is stuck in its deadzone (~0 m/s or ~0 rad/s).
# Excluding these yields the 23 "active_like_for_like" scenarios where Factory actually performs the commanded motion.
FACTORY_DEADZONE_SCENARIOS = frozenset({
    "low_y_p005", "low_y_m005", "low_yaw_p005", "low_yaw_m005",
    "sweep_y_0.03", "sweep_y_0.05", "sweep_y_0.07", "sweep_y_0.10", "sweep_y_0.15", "sweep_y_0.25",
    "sweep_yaw_0.03", "sweep_yaw_0.05", "sweep_yaw_0.07", "sweep_yaw_0.10", "sweep_yaw_0.15", "sweep_yaw_0.25",
})


def build_summary(results: List[Dict[str, Any]], contract: Dict[str, Any]) -> Dict[str, Any]:
    rmap = {r["name"]: r for r in results}

    # Thermal & smoothness groupings
    zero_low_names = ["zero_cmd", "low_x_p005", "low_x_m005", "low_y_p005", "low_y_m005", "low_yaw_p005", "low_yaw_m005"]
    nominal_names = ["sweep_x_0.50", "sweep_x_1.00", "sweep_y_0.40", "sweep_yaw_0.50", "sweep_yaw_0.60"]
    obstacle_names = [r["name"] for r in results if r["group"] == "obstacle"]
    all_non_stress_names = [r["name"] for r in results if r["group"] != "stress"]
    active_lfl_names = [n for n in all_non_stress_names if n not in FACTORY_DEADZONE_SCENARIOS]

    monotonicity = {
        "x": compute_monotonicity(results, "sweep_x"),
        "y": compute_monotonicity(results, "sweep_y"),
        "yaw": compute_monotonicity(results, "sweep_yaw"),
    }

    # Stress summary per axis
    stress_rows = [r for r in results if r["group"] == "stress"]
    stress_summary: Dict[str, Any] = {}
    for axis in ("x", "y", "yaw"):
        arows = [r for r in stress_rows if r["axis"] == axis]
        if arows:
            acts = [r["primary_actual"] for r in arows]
            stress_summary[axis] = {
                "count": len(arows),
                "falls": sum(1 for r in arows if r["fallen"]),
                "min_actual": round(min(acts), 5),
                "max_actual": round(max(acts), 5),
                "mean_actual": round(sum(acts) / len(acts), 5),
                "min_case": min(arows, key=lambda r: r["primary_actual"])["name"],
                "max_yaw_coupling_deg": round(max(r["yaw_coupling_deg"] for r in arows), 3),
                "pass_ge_0.038": sum(1 for v in acts if v >= 0.038),
                "pass_in_0.042_0.058": sum(1 for v in acts if 0.042 <= v <= 0.058),
            }

    return {
        "contract_ok": contract["contract_ok"],
        "total_scenarios": len(results),
        "total_falls": sum(1 for r in results if r["fallen"]),
        "total_nans": sum(1 for r in results if r["nan_detected"]),
        "monotonicity": monotonicity,
        "stress_summary": stress_summary,
        "thermal_and_smoothness": {
            "zero_and_low_speed": aggregate_per_joint_metrics(rmap, zero_low_names),
            "nominal_speeds": aggregate_per_joint_metrics(rmap, nominal_names),
            "obstacles": aggregate_per_joint_metrics(rmap, obstacle_names),
            "active_like_for_like": aggregate_per_joint_metrics(rmap, active_lfl_names),
            "overall_non_stress": aggregate_per_joint_metrics(rmap, all_non_stress_names),
        },
    }


def build_comparison(cand_report: Dict[str, Any], base_report: Dict[str, Any]) -> Dict[str, Any]:
    """Build ruthless Bounty #1 + anti-PR#47 + anti-PR#48 comparison scorecard."""
    c_map = {r["name"]: r for r in cand_report["scenarios"]}
    b_map = {r["name"]: r for r in base_report["scenarios"]}

    gates: Dict[str, Dict[str, Any]] = {}

    # Gate 1: ONNX contract
    gates["onnx_contract"] = {
        "pass": bool(cand_report["contract"]["contract_ok"]),
        "detail": "Exact [1,57]->[1,16] float32 obs/actions contract",
    }

    # Gate 2: Zero command stability (< 0.01m drift, < 3 deg yaw drift, no fall)
    if "zero_cmd" in c_map:
        z = c_map["zero_cmd"]
        zb = b_map.get("zero_cmd")
        ok = (not z["fallen"]) and (z["drift_xy_m"] < 0.01) and (abs(z["dyaw_deg"]) < 3.0)
        gates["zero_cmd_stability"] = {
            "pass": ok,
            "cand_drift_m": z["drift_xy_m"],
            "factory_drift_m": zb["drift_xy_m"] if zb else None,
            "cand_yaw_drift_deg": abs(z["dyaw_deg"]),
            "threshold": "drift < 0.01 m, |dyaw| < 3.0 deg (beats PR#47 0.056m & factory)",
        }

    # Gate 3: Low-speed +-0.05 responsiveness (all 6 axes in [0.038, 0.062], ideal [0.042, 0.058])
    low_keys = ["low_x_p005", "low_x_m005", "low_y_p005", "low_y_m005", "low_yaw_p005", "low_yaw_m005"]
    if all(k in c_map for k in low_keys):
        low_details = {}
        all_ok = True
        all_ideal = True
        for k in low_keys:
            r = c_map[k]
            mag_signed = r["primary_actual"] * (1.0 if r["primary_cmd"] > 0 else -1.0)
            ok_axis = (not r["fallen"]) and (0.038 <= mag_signed <= 0.062)
            ideal_axis = (not r["fallen"]) and (0.042 <= mag_signed <= 0.058)
            all_ok = all_ok and ok_axis
            all_ideal = all_ideal and ideal_axis
            low_details[k] = {
                "cmd": r["primary_cmd"],
                "actual": r["primary_actual"],
                "signed_mag": round(mag_signed, 5),
                "yaw_coupling_deg": r["yaw_coupling_deg"],
                "pass": ok_axis,
                "ideal": ideal_axis,
            }
        gates["low_speed_005_all6"] = {
            "pass": all_ok,
            "ideal_042_058": all_ideal,
            "threshold": "0.038 <= signed_mag <= 0.062 on all 6 axes (ideal 0.042~0.058; crushes PR#48 0.0255)",
            "axes": low_details,
        }

        # Gate 4: Pure Y +-0.05 yaw coupling (< 3.0 deg/10s target, hard fail > 5.0 deg/10s)
        y_yaw_deg = max(c_map["low_y_p005"]["yaw_coupling_deg"], c_map["low_y_m005"]["yaw_coupling_deg"])
        y_yaw_rad_s = max(c_map["low_y_p005"]["yaw_coupling_rad_s"], c_map["low_y_m005"]["yaw_coupling_rad_s"])
        gates["low_y_yaw_coupling"] = {
            "pass": (y_yaw_deg < 5.0) and (y_yaw_rad_s < 0.009),
            "ideal_lt_3deg": (y_yaw_deg < 3.0) and (y_yaw_rad_s < 0.005),
            "max_yaw_deg_10s": round(y_yaw_deg, 3),
            "max_wz_rad_s": round(y_yaw_rad_s, 5),
            "threshold": "< 5.0 deg/10s hard gate (< 3.0 deg/10s & < 0.005 rad/s ideal; crushes PR#47 21 deg/10s)",
        }

    # Gate 5: Monotonicity & Nominal Speed Calibration (vx=0.5, vx=1.0, vy=0.4 within +-6% vs factory & cmd)
    nom_checks = {}
    nom_ok = True
    for k, label in [
        ("sweep_x_0.50", "vx=0.5"),
        ("sweep_x_1.00", "vx=1.0"),
        ("sweep_y_0.40", "vy=0.4"),
        ("sweep_yaw_0.50", "wz=0.5"),
        ("sweep_yaw_0.60", "wz=0.6"),
    ]:
        if k in c_map and k in b_map:
            ca = c_map[k]["primary_actual"]
            ba = b_map[k]["primary_actual"]
            cmd = c_map[k]["primary_cmd"]
            err_cmd_pct = (ca - cmd) / cmd * 100.0
            diff_fac_pct = (ca - ba) / ba * 100.0 if abs(ba) > 1e-4 else 0.0
            # For vx=0.5, vx=1.0, vy=0.4: must stay within +-6% of factory (and <=10% vs cmd) OR within +-5% of cmd
            # (passes factory itself and accurately calibrated candidates; rejects PR#47's +12.5%/+27% overspeed)
            if k in ("sweep_x_0.50", "sweep_x_1.00", "sweep_y_0.40"):
                ok_k = ((abs(diff_fac_pct) <= 6.0) and (abs(err_cmd_pct) <= 10.0)) or (abs(err_cmd_pct) <= 5.0)
                nom_ok = nom_ok and ok_k
            else:
                # For wz=0.5/0.6, factory has deadzone drag (0.111 at 0.5); candidate should track cleanly without >10% overshoot
                ok_k = (ca >= ba - 0.02) and (err_cmd_pct <= 10.0)
                nom_ok = nom_ok and ok_k
            nom_checks[label] = {
                "cmd": cmd,
                "cand": ca,
                "factory": ba,
                "err_vs_cmd_pct": round(err_cmd_pct, 2),
                "diff_vs_factory_pct": round(diff_fac_pct, 2),
                "pass": ok_k,
            }
    mono = cand_report["summary"]["monotonicity"]
    mono_ok = all(m.get("strictly_monotonic", True) for m in mono.values() if m)
    if nom_checks:
        gates["nominal_calibration_and_monotonicity"] = {
            "pass": nom_ok and mono_ok,
            "monotonic_all_axes": mono_ok,
            "nominal_points": nom_checks,
            "threshold": "Strict monotonicity + no nominal overspeed > +6% (crushes PR#47 +12.5%/+27%)",
        }

    # Gate 6: Sim2Real Stress Suite (+0.05 X/Y/Yaw under stiction, payload, friction, delay, torque)
    ss = cand_report["summary"]["stress_summary"]
    if ss:
        total_stress_falls = sum(v["falls"] for v in ss.values())
        min_stress_val = min(v["min_actual"] for v in ss.values())
        max_y_stress_yaw = ss.get("y", {}).get("max_yaw_coupling_deg", 0.0)
        gates["sim2real_stress_suite"] = {
            "pass": (total_stress_falls == 0) and (min_stress_val >= 0.032) and (max_y_stress_yaw < 8.0),
            "ideal": (total_stress_falls == 0) and (min_stress_val >= 0.038) and (max_y_stress_yaw < 5.0),
            "falls": total_stress_falls,
            "min_actual_across_all_stress": min_stress_val,
            "max_y_yaw_coupling_deg": max_y_stress_yaw,
            "by_axis": ss,
        }

    # Gate 7: Obstacle & Terrain Suite (every terrain >= factory, zero falls)
    obs_keys = [k for k in c_map if c_map[k]["group"] == "obstacle" and k in b_map]
    if obs_keys:
        obs_details = {}
        obs_ok = True
        for k in obs_keys:
            cr = c_map[k]
            br = b_map[k]
            if k == "obs_track_official":
                c_prog = cr.get("track_progress_m", 0.0) or 0.0
                b_prog = br.get("track_progress_m", 0.0) or 0.0
                c_wp = cr.get("waypoints_reached", 0)
                b_wp = br.get("waypoints_reached", 0)
                ok_k = (not cr["fallen"]) and (c_prog >= 0.95 * b_prog) and (c_wp >= b_wp)
                obs_details[k] = {
                    "cand_wp": c_wp, "factory_wp": b_wp,
                    "cand_progress_m": c_prog, "factory_progress_m": b_prog,
                    "cand_max_z": cr["max_z_m"], "factory_max_z": br["max_z_m"],
                    "cand_fallen": cr["fallen"], "factory_fallen": br["fallen"],
                    "pass": ok_k,
                }
            else:
                ok_k = (
                    (not cr["fallen"])
                    and (cr["max_x_m"] >= 0.95 * br["max_x_m"])
                    and (cr["max_z_m"] >= 0.95 * br["max_z_m"])
                )
                obs_details[k] = {
                    "cand_max_x": cr["max_x_m"], "factory_max_x": br["max_x_m"],
                    "cand_max_z": cr["max_z_m"], "factory_max_z": br["max_z_m"],
                    "cand_fallen": cr["fallen"], "factory_fallen": br["fallen"],
                    "pass": ok_k,
                }
            obs_ok = obs_ok and ok_k
        gates["obstacles_all_terrains"] = {
            "pass": obs_ok,
            "terrains": obs_details,
            "threshold": "Zero falls and >= 95% of factory max_x, max_z, waypoints on ALL terrains including obs_boxes_12cm",
        }

    # Gate 8: Thermal Like-for-Like (#295 Option B) + Strict All-39 Info Row
    # Always aggregate both candidate and baseline over the EXACT matched scenario subset (apples-to-apples for --quick/--suite).
    thermal_comp: Dict[str, Any] = {}
    for bucket in ("zero_and_low_speed", "nominal_speeds", "obstacles", "active_like_for_like", "overall_non_stress"):
        c_agg_raw = cand_report["summary"]["thermal_and_smoothness"].get(bucket, {})
        if not c_agg_raw and bucket == "active_like_for_like":
            # Backwards-compat for reports created before active_like_for_like was added to summary
            non_stress = [n for n in c_map if c_map[n]["group"] != "stress" and n not in FACTORY_DEADZONE_SCENARIOS]
            matched_names = [n for n in non_stress if n in b_map]
        elif c_agg_raw:
            matched_names = [n for n in c_agg_raw.get("scenario_names", []) if n in c_map and n in b_map]
        else:
            continue
        if not matched_names:
            continue
        c_agg = aggregate_per_joint_metrics(c_map, matched_names)
        b_agg = aggregate_per_joint_metrics(b_map, matched_names)
        thermal_comp[bucket] = compare_thermal(c_agg, b_agg)

    info_gates: Dict[str, Dict[str, Any]] = {}
    if "overall_non_stress" in thermal_comp:
        ov = thermal_comp["overall_non_stress"]
        act = thermal_comp.get("active_like_for_like")
        if act is not None:
            # Like-for-like Gate 8: total 39-scenario sum(tau^2) <= Factory AND all 16 joints <= Factory on active-23
            act_hot_s2 = [j for j, jd in act["per_joint"].items() if jd["sum_tau2_delta_pct"] > 0.0]
            act_hot_rms = [j for j, jd in act["per_joint"].items() if jd["rms_delta_pct"] > 0.0]
            lfl_pass = (ov["total_sum_tau2_delta_pct"] <= 0.0) and (len(act_hot_s2) == 0) and (len(act_hot_rms) == 0)
            gates["thermal_like_for_like"] = {
                "pass": lfl_pass,
                "total_39_sum_tau2_delta_pct": ov["total_sum_tau2_delta_pct"],
                "active_sum_tau2_delta_pct": act["total_sum_tau2_delta_pct"],
                "active_worst_sum_tau2_joint": act["worst_sum_tau2_joint"],
                "active_worst_sum_tau2_delta_pct": act["worst_sum_tau2_delta_pct"],
                "active_worst_rms_joint": act["worst_rms_joint"],
                "active_worst_rms_delta_pct": act["worst_rms_delta_pct"],
                "active_hotter_joints": act["hotter_joints"],
                "active_hotter_sum_tau2_joints": act_hot_s2,
                "active_hotter_rms_joints": act_hot_rms,
                "threshold": "All-39 total sum(tau^2) <= Factory AND all 16/16 joints <= Factory on active-23 (where Factory moves)",
            }
        info_gates["thermal_16joint_strict"] = {
            "pass": not ov["any_joint_exceeds_factory"],
            "total_sum_tau2_delta_pct": ov["total_sum_tau2_delta_pct"],
            "worst_rms_joint": ov["worst_rms_joint"],
            "worst_rms_delta_pct": ov["worst_rms_delta_pct"],
            "worst_sum_tau2_joint": ov["worst_sum_tau2_joint"],
            "worst_sum_tau2_delta_pct": ov["worst_sum_tau2_delta_pct"],
            "hotter_joints": ov["hotter_joints"],
            "threshold": "Info-only: NO single joint exceeds Factory over all 39 scenarios (incl. 16 Factory-deadzone scenarios)",
        }

    overall_pass = all(g["pass"] for g in gates.values())
    return {
        "baseline_policy": base_report["contract"]["policy_path"],
        "overall_pass": overall_pass,
        "gates": gates,
        "info_gates": info_gates,
        "thermal_comparison": thermal_comp,
    }


# =============================================================================
# MARKDOWN SCORECARD RENDERER
# =============================================================================

def render_markdown(report: Dict[str, Any], base_report: Optional[Dict[str, Any]] = None) -> str:
    lines: List[str] = []
    c = report["contract"]
    s = report["summary"]
    comp = report.get("comparison")
    rmap = {r["name"]: r for r in report["scenarios"]}
    bmap = {r["name"]: r for r in base_report["scenarios"]} if base_report else {}

    title = "DeepRobotics Lynx S10 — 1000 Hz MuJoCo Sim2Sim & Sim2Real Scorecard"
    lines.append(f"# {title}\n")
    lines.append(f"- **Policy ONNX**: `{c['policy_path']}` ({c['file_size_bytes']:,} bytes)")
    lines.append(f"- **Contract**: `{c['input_name']} {c['input_shape']} -> {c['output_name']} {c['output_shape']}` "
                 f"(`{'PASS' if c['contract_ok'] else 'FAIL'}`, CPU latency `{c['cpu_latency_ms']:.3f} ms`)")
    lines.append(f"- **Runtime**: MuJoCo `{report['env']['mujoco_version']}`, ORT `{report['env']['onnxruntime_version']}`, "
                 f"`{report['env']['platform']}`, `{s['total_scenarios']}` scenarios in `{report['elapsed_s']:.1f}s`")
    lines.append(f"- **Safety**: Falls = `{s['total_falls']}`, NaNs = `{s['total_nans']}`")
    if comp:
        verdict = "PASS — READY TO CRUSH BOUNTY #1" if comp["overall_pass"] else "FAIL — GATE VIOLATIONS DETECTED"
        lines.append(f"- **Overall Competitive Verdict**: **{verdict}**")
    lines.append("")

    # Competitive Gate Summary Table (when comparing against factory baseline)
    if comp:
        lines.append("## 0. Competitive Hard-Gate Summary (vs Official Factory, PR #47 & PR #48)\n")
        lines.append("| Gate | Status | Key Metrics | Criterion |")
        lines.append("| --- | --- | --- | --- |")
        for gname, g in comp["gates"].items():
            st = "PASS" if g["pass"] else "FAIL"
            if gname == "zero_cmd_stability":
                metric = f"drift={g['cand_drift_m']:.4f}m (fac {g['factory_drift_m']:.4f}m), dyaw={g['cand_yaw_drift_deg']:.2f} deg"
            elif gname == "low_y_yaw_coupling":
                metric = f"max |dyaw|={g['max_yaw_deg_10s']:.2f} deg/10s, |wz|={g['max_wz_rad_s']:.4f} rad/s"
            elif gname == "low_speed_005_all6":
                vals = [f"{k.replace('low_','')}:{v['actual']:+.4f}" for k, v in g["axes"].items()]
                metric = ", ".join(vals)
            elif gname == "sim2real_stress_suite":
                metric = f"falls={g['falls']}, min_v={g['min_actual_across_all_stress']:.4f}, max_y_yaw={g['max_y_yaw_coupling_deg']:.2f} deg"
            elif gname == "thermal_like_for_like":
                metric = (f"all39_sum_tau2={g['total_39_sum_tau2_delta_pct']:+.2f}%, "
                          f"active23_worst_s2={g['active_worst_sum_tau2_joint']} ({g['active_worst_sum_tau2_delta_pct']:+.2f}%), "
                          f"active23_hotter={len(g['active_hotter_joints'])}/16")
            elif gname == "thermal_16joint_strict":
                metric = (f"total_sum_tau2={g['total_sum_tau2_delta_pct']:+.2f}%, "
                          f"worst_rms={g['worst_rms_joint']} ({g['worst_rms_delta_pct']:+.2f}%), "
                          f"hotter={len(g['hotter_joints'])}/16")
            elif gname == "nominal_calibration_and_monotonicity":
                pts = [f"{k}:{v['cand']:.3f}({v['err_vs_cmd_pct']:+.1f}%)" for k, v in g["nominal_points"].items()]
                metric = f"mono={g['monotonic_all_axes']}; " + ", ".join(pts)
            elif gname == "obstacles_all_terrains":
                passed = sum(1 for v in g["terrains"].values() if v["pass"])
                metric = f"{passed}/{len(g['terrains'])} terrains passed"
            else:
                metric = g.get("detail", "")
            lines.append(f"| `{gname}` | **{st}** | {metric} | {g.get('threshold', g.get('detail', ''))} |")
        for gname, g in comp.get("info_gates", {}).items():
            st = "INFO (PASS)" if g["pass"] else "INFO (FAIL)"
            metric = (f"total_sum_tau2={g['total_sum_tau2_delta_pct']:+.2f}%, "
                      f"worst_rms={g['worst_rms_joint']} ({g['worst_rms_delta_pct']:+.2f}%), "
                      f"hotter={len(g['hotter_joints'])}/16")
            lines.append(f"| `{gname}` | {st} | {metric} | {g.get('threshold', '')} |")
        lines.append("")

    # (a) & (b) Core Zero + Single-Axis +-0.05
    core_names = ["zero_cmd", "low_x_p005", "low_x_m005", "low_y_p005", "low_y_m005", "low_yaw_p005", "low_yaw_m005"]
    if any(n in rmap for n in core_names):
        lines.append("## 1. Zero-Command & Single-Axis Low-Speed `±0.05` (10 s, Steady-State 2–10 s)\n")
        lines.append("| Scenario | Cmd (vx,vy,wz) | SS vx | SS vy | SS wz | 10s dx (m) | 10s dy (m) | 10s dyaw (deg) | Cross Drift (m) | Roll/Pitch RMS (deg) | sum(tau^2) | Fallen |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for n in core_names:
            if n not in rmap:
                continue
            r = rmap[n]
            cmd_s = f"({r['cmd'][0]:+.2f},{r['cmd'][1]:+.2f},{r['cmd'][2]:+.2f})"
            cd = f"{r['cross_axis_drift_m']:.4f}" if r["cross_axis_drift_m"] is not None else f"{r['drift_xy_m']:.4f}"
            lines.append(
                f"| `{n}` | `{cmd_s}` | {r['ss_vx']:+.4f} | {r['ss_vy']:+.4f} | {r['ss_wz']:+.4f} | "
                f"{r['disp_x_m']:+.4f} | {r['disp_y_m']:+.4f} | {r['dyaw_deg']:+.2f} | {cd} | "
                f"{r['roll_rms_deg']:.2f}/{r['pitch_rms_deg']:.2f} | {r['total_sum_tau2']:.1f} | {r['fallen']} |"
            )
        lines.append("")

    # (c) Monotonicity & Nominal Calibration
    for axis, grp, unit in [("X", "sweep_x", "m/s"), ("Y", "sweep_y", "m/s"), ("Yaw", "sweep_yaw", "rad/s")]:
        rows = [r for r in report["scenarios"] if r["group"] == grp]
        if not rows:
            continue
        rows.sort(key=lambda r: float(r["primary_cmd"]))
        m_info = s["monotonicity"].get(axis.lower(), {})
        lines.append(f"## 2.{axis}. Monotonicity & Calibration Sweep — {axis} ({unit}) "
                     f"[monotonic=`{m_info.get('strictly_monotonic')}`, max_drop=`{m_info.get('max_drop')}`]\n")
        hdr = "| Cmd | Actual SS | Ratio | Err vs Cmd | Yaw Coupling (deg) | Cross Drift (m) | sum(tau^2) |"
        sep = "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        if bmap:
            hdr += " Factory SS | Delta vs Factory |"
            sep += " ---: | ---: |"
        lines.append(hdr)
        lines.append(sep)
        for r in rows:
            cmd = r["primary_cmd"]
            act = r["primary_actual"]
            err_pct = (act - cmd) / cmd * 100.0
            row_s = (
                f"| {cmd:.2f} | {act:+.4f} | {r['tracking_ratio']:+.3f} | {err_pct:+.1f}% | "
                f"{r['yaw_coupling_deg']:.2f} | {r['cross_axis_drift_m']:.4f} | {r['total_sum_tau2']:.1f} |"
            )
            if bmap and r["name"] in bmap:
                ba = bmap[r["name"]]["primary_actual"]
                df = (act - ba) / ba * 100.0 if abs(ba) > 1e-4 else 0.0
                row_s += f" {ba:+.4f} | {df:+.1f}% |"
            elif bmap:
                row_s += " - | - |"
            lines.append(row_s)
        lines.append("")

    # (d) Sim2Real Stress Suite
    stress_rows = [r for r in report["scenarios"] if r["group"] == "stress"]
    if stress_rows:
        lines.append("## 3. Sim2Real Stress Suite (`+0.05` X, Y, Yaw; 8 s, SS 2–8 s)\n")
        tags = list(dict.fromkeys(r["stress_tag"] for r in stress_rows))
        lines.append("| Perturbation | X=+0.05 vx (m/s) | Y=+0.05 vy (m/s) | Y=+0.05 dyaw (deg) | Yaw=+0.05 wz (rad/s) | Any Fall |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for tag in tags:
            rx = rmap.get(f"stress_{tag}_x")
            ry = rmap.get(f"stress_{tag}_y")
            rz = rmap.get(f"stress_{tag}_yaw")
            any_fall = any(r and r["fallen"] for r in (rx, ry, rz))
            vx_s = f"{rx['ss_vx']:+.4f}" if rx else "-"
            vy_s = f"{ry['ss_vy']:+.4f}" if ry else "-"
            yw_s = f"{ry['dyaw_deg']:+.2f}" if ry else "-"
            wz_s = f"{rz['ss_wz']:+.4f}" if rz else "-"
            lines.append(f"| `{tag}` | {vx_s} | {vy_s} | {yw_s} | {wz_s} | {any_fall} |")
        lines.append("")

    # (e) Obstacle & Terrain Suite
    obs_rows = [r for r in report["scenarios"] if r["group"] == "obstacle"]
    if obs_rows:
        lines.append("## 4. Obstacle & Terrain Traversal Suite\n")
        hdr = "| Terrain | Cmd vx | Max X / Progress (m) | Max Z (m) | Waypoints | Roll/Pitch RMS (deg) | sum(tau^2) | Fallen |"
        sep = "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |"
        if bmap:
            hdr += " Factory Max X/Prog | Factory Max Z |"
            sep += " ---: | ---: |"
        lines.append(hdr)
        lines.append(sep)
        for r in obs_rows:
            is_track = r["terrain"] == "track"
            prog = r["track_progress_m"] if is_track else r["max_x_m"]
            wp_s = f"{r['waypoints_reached']}/{r['waypoints_total']}" if is_track else "-"
            row_s = (
                f"| `{r['name']}` | {r['cmd'][0]:.1f} | {prog:.2f} | {r['max_z_m']:.2f} | {wp_s} | "
                f"{r['roll_rms_deg']:.2f}/{r['pitch_rms_deg']:.2f} | {r['total_sum_tau2']:.1f} | {r['fallen']} |"
            )
            if bmap and r["name"] in bmap:
                br = bmap[r["name"]]
                bprog = br["track_progress_m"] if is_track else br["max_x_m"]
                row_s += f" {bprog:.2f} | {br['max_z_m']:.2f} |"
            elif bmap:
                row_s += " - | - |"
            lines.append(row_s)
        lines.append("")

    # (f) Gait Smoothness & ALL 16 Individual Named Joints Thermal Audit
    ts = s["thermal_and_smoothness"]
    ov = ts.get("overall_non_stress") or next((v for v in ts.values() if v), None)
    if ov:
        lines.append("## 5. Gait Smoothness & 16-Joint Individual Thermal Audit (RMS Torque & `sum(tau^2)`)\n")
        lines.append("### 5.1 Smoothness & Aggregate Energy by Regime\n")
        lines.append("| Regime | Scenarios | Roll RMS (deg) | Pitch RMS (deg) | Base Z Std (m) | Action Rate RMS | Action Jerk RMS | Mean sum(tau^2) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for bname, bagg in ts.items():
            if not bagg:
                continue
            lines.append(
                f"| `{bname}` | {bagg['scenario_count']} | {bagg['mean_roll_rms_deg']:.3f} | "
                f"{bagg['mean_pitch_rms_deg']:.3f} | {bagg['mean_base_z_std_m']:.5f} | "
                f"{bagg['mean_action_rate_rms']:.2f} | {bagg['mean_action_jerk_rms']:.1f} | "
                f"{bagg['mean_total_sum_tau2']:.1f} |"
            )
        lines.append("")

        if comp and "active_like_for_like" in comp.get("thermal_comparison", {}):
            lines.append("### 5.2a All 16 Named Joints — Active-23 Like-for-Like (Where Factory Actually Moves)\n")
            tc_act = comp["thermal_comparison"]["active_like_for_like"]
            lines.append("| Joint | Cand RMS (Nm) | Factory RMS (Nm) | RMS Delta | Cand sum(tau^2) | Factory sum(tau^2) | sum(tau^2) Delta | Flag (>0%) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for j in ROBOT_JOINT_ORDER:
                jd = tc_act["per_joint"][j]
                flag = "**HOTTER**" if jd["exceeds_factory"] else "OK"
                lines.append(
                    f"| `{j}` | {jd['cand_rms_nm']:.3f} | {jd['factory_rms_nm']:.3f} | {jd['rms_delta_pct']:+.2f}% | "
                    f"{jd['cand_sum_tau2']:.2f} | {jd['factory_sum_tau2']:.2f} | {jd['sum_tau2_delta_pct']:+.2f}% | {flag} |"
                )
            lines.append("")

        lines.append("### 5.2b All 16 Named Joints — All-39 Non-Stress (Full Disclosure Incl. 16 Factory-Deadzone Scenarios)\n")
        if comp and "overall_non_stress" in comp.get("thermal_comparison", {}):
            tc = comp["thermal_comparison"]["overall_non_stress"]
            lines.append("| Joint | Cand RMS (Nm) | Factory RMS (Nm) | RMS Delta | Cand sum(tau^2) | Factory sum(tau^2) | sum(tau^2) Delta | Flag (>0%) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for j in ROBOT_JOINT_ORDER:
                jd = tc["per_joint"][j]
                flag = "**HOTTER**" if jd["exceeds_factory"] else "OK"
                lines.append(
                    f"| `{j}` | {jd['cand_rms_nm']:.3f} | {jd['factory_rms_nm']:.3f} | {jd['rms_delta_pct']:+.2f}% | "
                    f"{jd['cand_sum_tau2']:.2f} | {jd['factory_sum_tau2']:.2f} | {jd['sum_tau2_delta_pct']:+.2f}% | {flag} |"
                )
        else:
            lines.append("| Joint | Zero+Low RMS (Nm) | Nominal RMS (Nm) | Obstacles RMS (Nm) | Overall RMS (Nm) | Overall Mean sum(tau^2) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            zl = ts.get("zero_and_low_speed", {}).get("per_joint_rms_nm", {})
            nm = ts.get("nominal_speeds", {}).get("per_joint_rms_nm", {})
            ob = ts.get("obstacles", {}).get("per_joint_rms_nm", {})
            for j in ROBOT_JOINT_ORDER:
                z_s = f"{zl[j]:.3f}" if j in zl else "-"
                n_s = f"{nm[j]:.3f}" if j in nm else "-"
                o_s = f"{ob[j]:.3f}" if j in ob else "-"
                lines.append(
                    f"| `{j}` | {z_s} | {n_s} | {o_s} | {ov['per_joint_rms_nm'][j]:.3f} | "
                    f"{ov['per_joint_mean_sum_tau2'][j]:.2f} |"
                )
        lines.append("")

    return "\n".join(lines)


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="1000 Hz MuJoCo Sim2Sim & Sim2Real Evaluation Suite for DeepRobotics Lynx S10."
    )
    parser.add_argument("--policy", type=str, default=None, help="Path to candidate policy.onnx (default: official factory).")
    parser.add_argument("--baseline", type=str, default=None, help="Path to factory_baseline.json for side-by-side comparison.")
    parser.add_argument("--sdk-deploy-dir", type=str, default=None, help="Path to DeepRoboticsLab/sdk_deploy repo.")
    parser.add_argument("--out-json", type=str, default=None, help="Output path for JSON results.")
    parser.add_argument("--out-md", type=str, default=None, help="Output path for Markdown scorecard.")
    parser.add_argument("--suite", choices=["all", "core", "sweep", "stress", "obstacles"], default="all", help="Scenario suite subset.")
    parser.add_argument("--quick", action="store_true", help="Run reduced scenario set for rapid checkpoint screening.")
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)), help="Parallel CPU workers (1=serial).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    sdk_dir = resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = get_s10_asset_paths(sdk_dir)

    policy_path = Path(args.policy).resolve() if args.policy else assets["factory_onnx"]
    contract = validate_onnx_contract(policy_path)
    if not contract["contract_ok"]:
        print(f"[ERROR] ONNX contract check FAILED: {contract['errors']}", file=sys.stderr)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps({"contract": contract}, indent=2), encoding="utf-8")
        return 2

    scenarios = build_scenarios(suite=args.suite, quick=args.quick)
    print(
        f"[eval_s10_mujoco] Policy: {policy_path.name} | Contract OK ({contract['cpu_latency_ms']:.3f} ms) | "
        f"{len(scenarios)} scenarios | workers={args.workers}",
        flush=True,
    )

    task_args = [
        (spec, str(policy_path), str(assets["s10_xml"]), str(assets["track_xml"]), str(assets["mesh_dir"]))
        for spec in scenarios
    ]

    results: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for i, ta in enumerate(task_args, 1):
            res = run_single_scenario(ta)
            results.append(res)
            if i % 10 == 0 or i == len(task_args):
                print(f"  [{i}/{len(task_args)}] {res['name']} done (fallen={res['fallen']})", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, res in enumerate(pool.map(run_single_scenario, task_args), 1):
                results.append(res)
                if i % 10 == 0 or i == len(task_args):
                    print(f"  [{i}/{len(task_args)}] {res['name']} done (fallen={res['fallen']})", flush=True)

    elapsed_s = time.perf_counter() - t_start
    summary = build_summary(results, contract)

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "elapsed_s": round(elapsed_s, 2),
        "suite": args.suite,
        "quick": bool(args.quick),
        "env": {
            "python_version": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "mujoco_version": mujoco.__version__,
            "onnxruntime_version": ort.__version__,
            "numpy_version": np.__version__,
            "dt_s": DT,
            "policy_hz": round(1.0 / POLICY_DT, 1),
        },
        "contract": contract,
        "summary": summary,
        "scenarios": results,
    }

    base_report = None
    if args.baseline:
        base_path = Path(args.baseline).resolve()
        base_report = json.loads(base_path.read_text(encoding="utf-8"))
        report["comparison"] = build_comparison(report, base_report)

    md_text = render_markdown(report, base_report)

    if args.out_json:
        p_json = Path(args.out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval_s10_mujoco] Saved JSON -> {p_json}", flush=True)

    if args.out_md:
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(md_text, encoding="utf-8")
        print(f"[eval_s10_mujoco] Saved Markdown -> {p_md}", flush=True)

    if not args.out_md:
        print("\n" + md_text)

    if base_report is not None:
        verdict = report["comparison"]["overall_pass"]
        print(f"[eval_s10_mujoco] Overall Verdict: {'PASS' if verdict else 'FAIL'} ({elapsed_s:.1f}s)", flush=True)
    else:
        print(f"[eval_s10_mujoco] Baseline complete in {elapsed_s:.1f}s.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

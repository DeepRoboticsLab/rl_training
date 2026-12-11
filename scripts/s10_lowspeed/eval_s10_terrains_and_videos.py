#!/usr/bin/env python3
"""1000 Hz MuJoCo Multi-Terrain A/B Benchmark & Side-by-Side Video Recorder for S10.

Compares Official policy.onnx vs Ours (best_s10_policy.onnx) using the exact same
1000 Hz PD + 50 Hz ONNX observation/action runner as eval_s10_mujoco.py.

Usage:
  MUJOCO_GL=egl python scripts/s10_lowspeed/eval_s10_terrains_and_videos.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure MUJOCO_GL=egl before importing mujoco when rendering is enabled
if "--no-videos" not in sys.argv and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]


def _resolve_sdk_mjcf_dir() -> Path:
    env_dir = os.environ.get("S10_MJCF_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        REPO_ROOT.parent / "sdk_deploy" / "src" / "S10_sdk_deploy" / "S10_description" / "s10_mjcf" / "mjcf",
        REPO_ROOT / "deep_robotics_model" / "S10" / "mjcf",
    ):
        if cand.is_dir():
            return cand
    return REPO_ROOT / "deep_robotics_model" / "S10" / "mjcf"


def _resolve_official_onnx() -> Path:
    env_onnx = os.environ.get("S10_OFFICIAL_ONNX", "").strip()
    if env_onnx:
        return Path(env_onnx)
    return REPO_ROOT.parent / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx"


def _resolve_ffmpeg_bin() -> str:
    env_bin = os.environ.get("FFMPEG_BIN", "").strip()
    if env_bin:
        return env_bin
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


SDK_MJCF_DIR = _resolve_sdk_mjcf_dir()
SDK_MESHES_DIR = SDK_MJCF_DIR.parent / "meshes"
TERRAINS_DIR = EVAL_DIR / "eval_out" / "terrains"
VIDEOS_DIR = EVAL_DIR / "eval_out" / "videos"

OFFICIAL_ONNX = _resolve_official_onnx()
OURS_ONNX = EVAL_DIR / "weights" / "best_s10_policy.onnx"
FFMPEG_BIN = _resolve_ffmpeg_bin()

sys.path.insert(0, str(EVAL_DIR))
import eval_s10_mujoco as base_eval  # noqa: E402

DT = base_eval.DT
POLICY_DECIMATION = base_eval.POLICY_DECIMATION
WARMUP_STEPS = base_eval.WARMUP_STEPS
ROBOT_ORDER = base_eval.ROBOT_ORDER
ROBOT2POLICY_IDX = base_eval.ROBOT2POLICY_IDX
POLICY2ROBOT_IDX = base_eval.POLICY2ROBOT_IDX
DOF_DEFAULT_POLICY = base_eval.DOF_DEFAULT_POLICY
DOF_DEFAULT_ROBOT = base_eval.DOF_DEFAULT_ROBOT
ACTION_SCALE_ROBOT = base_eval.ACTION_SCALE_ROBOT
KP_BASE = base_eval.KP_BASE
KD_BASE = base_eval.KD_BASE
EFFORT_LIMIT_ROBOT = base_eval.EFFORT_LIMIT_ROBOT
LEG_ROBOT_INDICES = base_eval.LEG_ROBOT_INDICES

# Crisp 5x7 uppercase/ASCII bitmap glyphs for zero-dependency HUD overlay
FONT_5X7: dict[str, list[str]] = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "00110", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
}


def draw_text(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = (240, 240, 240),
    scale: int = 2,
) -> None:
    h, w, _ = img.shape
    cx = x
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            py0 = y + row_idx * scale
            if py0 >= h or py0 + scale <= 0:
                continue
            for col_idx, bit in enumerate(bits):
                if bit == "1":
                    px0 = cx + col_idx * scale
                    if px0 >= w or px0 + scale <= 0:
                        continue
                    img[max(0, py0) : min(h, py0 + scale), max(0, px0) : min(w, px0 + scale)] = color
        cx += 6 * scale


@dataclass
class TerrainScenario:
    name: str
    label: str
    xml_path: Path
    cmd: tuple[float, float, float]
    duration_s: float
    is_track: bool = False
    target_dx_m: float = 0.0
    target_max_z_m: float = 0.0
    cam_dist: float = 2.4
    cam_azim: float = 132.0
    cam_elev: float = -22.0


def ensure_meshes_symlink() -> None:
    TERRAINS_DIR.parent.mkdir(parents=True, exist_ok=True)
    meshes_link = TERRAINS_DIR.parent / "meshes"
    if not meshes_link.exists() and not meshes_link.is_symlink():
        meshes_link.symlink_to(SDK_MESHES_DIR)


def _wrap_terrain_xml(model_name: str, body_xml: str) -> str:
    s10_xml = SDK_MJCF_DIR / "S10.xml"
    return (
        f'<mujoco model="{model_name}">\n'
        f'  <include file="{s10_xml}"/>\n'
        f'  <worldbody>\n'
        f'    <body name="eval_terrain" pos="0 0 0">\n'
        f'{body_xml}\n'
        f'    </body>\n'
        f'  </worldbody>\n'
        f'</mujoco>\n'
    )


def _stair_xml(
    model_name: str,
    n_steps: int,
    rise: float,
    tread: float,
    platform_len: float = 2.4,
    x_start: float = 1.2,
    width: float = 4.0,
) -> str:
    geoms: list[str] = []
    half_y = width / 2.0
    # Steps ascending
    for k in range(1, n_steps + 1):
        h = k * rise
        cx = x_start + (k - 0.5) * tread
        color = "0.62 0.45 0.30 1" if k % 2 == 1 else "0.52 0.38 0.25 1"
        geoms.append(
            f'      <geom name="step_up_{k}" type="box" pos="{cx:.4f} 0 {h / 2:.4f}" '
            f'size="{tread / 2:.4f} {half_y:.4f} {h / 2:.4f}" condim="3" '
            f'friction="1 0.01 0.01" rgba="{color}" group="0"/>'
        )
    # Top platform
    top_h = n_steps * rise
    x_plat_start = x_start + n_steps * tread
    cx_plat = x_plat_start + platform_len / 2.0
    geoms.append(
        f'      <geom name="stair_platform" type="box" pos="{cx_plat:.4f} 0 {top_h / 2:.4f}" '
        f'size="{platform_len / 2:.4f} {half_y:.4f} {top_h / 2:.4f}" condim="3" '
        f'friction="1 0.01 0.01" rgba="0.45 0.52 0.58 1" group="0"/>'
    )
    # Steps descending
    x_down_start = x_plat_start + platform_len
    for idx, k in enumerate(range(n_steps - 1, 0, -1)):
        h = k * rise
        cx = x_down_start + (idx + 0.5) * tread
        color = "0.62 0.45 0.30 1" if k % 2 == 1 else "0.52 0.38 0.25 1"
        geoms.append(
            f'      <geom name="step_dn_{k}" type="box" pos="{cx:.4f} 0 {h / 2:.4f}" '
            f'size="{tread / 2:.4f} {half_y:.4f} {h / 2:.4f}" condim="3" '
            f'friction="1 0.01 0.01" rgba="{color}" group="0"/>'
        )
    return _wrap_terrain_xml(model_name, "\n".join(geoms))


def _slope_xml(
    model_name: str,
    angle_deg: float,
    ramp_len: float,
    platform_len: float = 2.4,
    x_start: float = 1.2,
    width: float = 4.0,
) -> str:
    theta = math.radians(angle_deg)
    hx = ramp_len / 2.0
    hz = 0.08
    half_y = width / 2.0

    # Ascending slab: euler="0 -theta 0", top-left corner at (x_start, 0)
    up_cx = x_start + hx * math.cos(theta) + hz * math.sin(theta)
    up_cz = hx * math.sin(theta) - hz * math.cos(theta)
    x_top = x_start + 2.0 * hx * math.cos(theta)
    z_top = 2.0 * hx * math.sin(theta)

    # Top platform flush from x_top to x_top + platform_len at height z_top
    plat_cx = x_top + platform_len / 2.0

    # Descending slab: euler="0 +theta 0", top-left corner at (x_top + platform_len, z_top)
    x_dn_start = x_top + platform_len
    dn_cx = x_dn_start + hx * math.cos(theta) - hz * math.sin(theta)
    dn_cz = z_top - hx * math.sin(theta) - hz * math.cos(theta)

    geoms = [
        (
            f'      <geom name="ramp_up" type="box" pos="{up_cx:.5f} 0 {up_cz:.5f}" '
            f'euler="0 {-theta:.6f} 0" size="{hx:.5f} {half_y:.4f} {hz:.4f}" '
            f'condim="3" friction="1 0.01 0.01" rgba="0.32 0.56 0.44 1" group="0"/>'
        ),
        (
            f'      <geom name="ramp_plat" type="box" pos="{plat_cx:.5f} 0 {z_top / 2:.5f}" '
            f'size="{platform_len / 2:.5f} {half_y:.4f} {z_top / 2:.5f}" '
            f'condim="3" friction="1 0.01 0.01" rgba="0.38 0.48 0.56 1" group="0"/>'
        ),
        (
            f'      <geom name="ramp_dn" type="box" pos="{dn_cx:.5f} 0 {dn_cz:.5f}" '
            f'euler="0 {theta:.6f} 0" size="{hx:.5f} {half_y:.4f} {hz:.4f}" '
            f'condim="3" friction="1 0.01 0.01" rgba="0.32 0.56 0.44 1" group="0"/>'
        ),
    ]
    return _wrap_terrain_xml(model_name, "\n".join(geoms))


def _curbs_and_boxes_xml(model_name: str = "curbs_and_boxes") -> str:
    # Alternating full-width curbs and left/right/center offset step boxes over x = 1.2..11.2 m
    blocks = [
        # (cx, cy, hx, hy, height, rgba)
        (1.45, 0.0, 0.25, 2.0, 0.08, "0.65 0.42 0.28 1"),
        (2.45, 0.45, 0.35, 0.55, 0.10, "0.52 0.56 0.32 1"),
        (3.25, -0.45, 0.35, 0.55, 0.10, "0.52 0.56 0.32 1"),
        (4.25, 0.0, 0.30, 2.0, 0.12, "0.68 0.36 0.26 1"),
        (5.30, 0.35, 0.40, 0.45, 0.11, "0.48 0.52 0.62 1"),
        (5.30, -0.55, 0.40, 0.40, 0.07, "0.42 0.48 0.58 1"),
        (6.45, 0.0, 0.30, 2.0, 0.14, "0.70 0.32 0.24 1"),
        (7.55, -0.35, 0.40, 0.48, 0.12, "0.52 0.56 0.32 1"),
        (8.45, 0.35, 0.40, 0.48, 0.12, "0.52 0.56 0.32 1"),
        (9.50, 0.0, 0.35, 2.0, 0.10, "0.65 0.42 0.28 1"),
        (10.50, 0.0, 0.30, 0.70, 0.13, "0.58 0.44 0.32 1"),
    ]
    geoms = []
    for idx, (cx, cy, hx, hy, h, rgba) in enumerate(blocks):
        geoms.append(
            f'      <geom name="curb_{idx}" type="box" pos="{cx:.3f} {cy:.3f} {h / 2:.4f}" '
            f'size="{hx:.3f} {hy:.3f} {h / 2:.4f}" condim="3" friction="1 0.01 0.01" '
            f'rgba="{rgba}" group="0"/>'
        )
    return _wrap_terrain_xml(model_name, "\n".join(geoms))


def _rough_cobbles_xml(model_name: str = "rough_cobbles") -> str:
    rng = np.random.default_rng(42)
    geoms = []
    # Dense 0.34 m grid over x in [1.2, 11.4], y in [-1.87, 1.87]
    xs = np.arange(1.37, 11.3, 0.34)
    ys = np.arange(-1.70, 1.71, 0.34)
    idx = 0
    for cx in xs:
        for cy in ys:
            h = float(rng.uniform(0.015, 0.065))
            shade = 0.28 + 0.45 * ((h - 0.015) / 0.050)
            rgba = f"{shade:.2f} {0.42 + 0.2 * shade:.2f} {0.34:.2f} 1"
            geoms.append(
                f'      <geom name="cobble_{idx}" type="box" pos="{cx:.3f} {cy:.3f} {h / 2:.4f}" '
                f'size="0.170 0.170 {h / 2:.4f}" condim="3" friction="1 0.01 0.01" '
                f'rgba="{rgba}" group="0"/>'
            )
            idx += 1
    return _wrap_terrain_xml(model_name, "\n".join(geoms))


def generate_all_terrains() -> dict[str, Path]:
    ensure_meshes_symlink()
    TERRAINS_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "stairs_10cm": _stair_xml("stairs_10cm", n_steps=6, rise=0.10, tread=0.30, platform_len=2.4),
        "stairs_15cm": _stair_xml("stairs_15cm", n_steps=5, rise=0.15, tread=0.32, platform_len=2.4),
        "stairs_18cm": _stair_xml("stairs_18cm", n_steps=4, rise=0.18, tread=0.32, platform_len=2.4),
        "slope_15deg": _slope_xml("slope_15deg", angle_deg=15.0, ramp_len=4.0, platform_len=2.4),
        "slope_22deg": _slope_xml("slope_22deg", angle_deg=22.0, ramp_len=3.6, platform_len=2.4),
        "curbs_and_boxes": _curbs_and_boxes_xml(),
        "rough_cobbles": _rough_cobbles_xml(),
    }
    paths: dict[str, Path] = {}
    for name, content in specs.items():
        p = TERRAINS_DIR / f"{name}.xml"
        p.write_text(content, encoding="utf-8")
        paths[name] = p
    return paths


def _init_sim(scenario: TerrainScenario) -> tuple[mujoco.MjModel, mujoco.MjData, np.ndarray, int, list[int]]:
    model = mujoco.MjModel.from_xml_path(str(scenario.xml_path))
    model.opt.timestep = DT
    data = mujoco.MjData(model)

    qpos0 = data.qpos.copy()
    qpos0[7:23] = DOF_DEFAULT_ROBOT
    if scenario.is_track:
        qpos0[0:3] = np.array([0.0, -2.5, 0.43], dtype=np.float64)
        qpos0[3:7] = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=np.float64)
    else:
        qpos0[0:3] = np.array([0.0, 0.0, 0.43], dtype=np.float64)
        qpos0[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    data.qpos[:] = qpos0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    waypoints = base_eval.load_track_waypoints(model, data) if scenario.is_track else np.empty((0, 3))
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    wheel_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")
    ]
    return model, data, waypoints, base_id, wheel_ids


@dataclass
class SimRunnerState:
    session: ort.InferenceSession
    model: mujoco.MjModel
    data: mujoco.MjData
    waypoints: np.ndarray
    base_id: int
    wheel_ids: list[int]
    wp_next: int = 0
    last_action: np.ndarray | None = None
    fell: bool = False
    fell_time: float | None = None
    pos_start: np.ndarray | None = None
    yaw_start: float | None = None
    prev_raw_yaw: float | None = None
    unwrapped_yaw: float = 0.0
    prev_xy: np.ndarray | None = None
    path_len: float = 0.0
    max_z: float = -1e9
    max_xy_x: float = -1e9
    vel_b_all: list[np.ndarray] | None = None
    vel_b_steady: list[np.ndarray] | None = None
    rp_deg_all: list[tuple[float, float]] | None = None
    tau_sq_sum_substeps: np.ndarray | None = None
    n_measure_substeps: int = 0
    last_cmd: np.ndarray | None = None
    last_vel_b: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.last_action = np.zeros(16, dtype=np.float64)
        self.vel_b_all = []
        self.vel_b_steady = []
        self.rp_deg_all = []
        self.tau_sq_sum_substeps = np.zeros(16, dtype=np.float64)
        self.last_cmd = np.zeros(3, dtype=np.float64)
        self.last_vel_b = np.zeros(3, dtype=np.float64)


def step_policy_once(state: SimRunnerState, scenario: TerrainScenario, policy_step: int) -> None:
    measuring = policy_step >= WARMUP_STEPS
    t_meas = (policy_step - WARMUP_STEPS) * 0.02

    q_raw = state.data.qpos[7:23]
    dq_raw = state.data.qvel[6:22]

    q_world = state.data.sensordata[0:4].copy()
    roll, pitch, yaw = base_eval.quat_wxyz_to_euler(q_world)
    rot = Rotation.from_quat([q_world[1], q_world[2], q_world[3], q_world[0]])
    rot_mat = rot.as_matrix()
    projected_gravity = rot_mat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    base_omega = state.data.sensordata[7:10].copy()

    lin_vel_b = rot_mat.T @ state.data.qvel[0:3]
    vel_b_sample = np.array([lin_vel_b[0], lin_vel_b[1], base_omega[2]], dtype=np.float64)
    state.last_vel_b = vel_b_sample

    if measuring:
        if state.pos_start is None:
            state.pos_start = state.data.qpos[0:3].copy()
            state.prev_xy = state.data.qpos[0:2].copy()
            state.yaw_start = yaw
            state.prev_raw_yaw = yaw
            state.unwrapped_yaw = yaw
            state.max_z = float(state.data.qpos[2])
            state.max_xy_x = float(state.data.qpos[0])
        else:
            assert state.prev_raw_yaw is not None and state.prev_xy is not None
            state.unwrapped_yaw += base_eval.wrap_to_pi(yaw - state.prev_raw_yaw)
            state.prev_raw_yaw = yaw
            cur_xy = state.data.qpos[0:2].copy()
            state.path_len += float(np.linalg.norm(cur_xy - state.prev_xy))
            state.prev_xy = cur_xy
            state.max_z = max(state.max_z, float(state.data.qpos[2]))
            state.max_xy_x = max(state.max_xy_x, float(state.data.qpos[0]))

        state.vel_b_all.append(vel_b_sample)
        if t_meas >= 2.0:
            state.vel_b_steady.append(vel_b_sample)
        state.rp_deg_all.append((math.degrees(roll), math.degrees(pitch)))

    min_wheel_z = min(float(state.data.xpos[wid, 2]) for wid in state.wheel_ids)
    body_clearance = float(state.data.qpos[2]) - min_wheel_z
    is_fallen_now = abs(roll) > 1.05 or abs(pitch) > 1.05 or body_clearance < 0.09 or float(state.data.qpos[2]) < 0.14
    if measuring and is_fallen_now and not state.fell:
        state.fell = True
        state.fell_time = t_meas

    if not measuring:
        cmd = np.zeros(3, dtype=np.float64)
    elif scenario.is_track and len(state.waypoints) > 0:
        while state.wp_next < len(state.waypoints):
            dist_xy = float(np.linalg.norm(state.data.qpos[0:2] - state.waypoints[state.wp_next, :2]))
            if dist_xy <= 0.45:
                state.wp_next += 1
            else:
                break
        target_wp = state.waypoints[min(state.wp_next, len(state.waypoints) - 1)]
        dx_w = float(target_wp[0] - state.data.qpos[0])
        dy_w = float(target_wp[1] - state.data.qpos[1])
        desired_yaw = math.atan2(dy_w, dx_w)
        yaw_err = base_eval.wrap_to_pi(desired_yaw - yaw)
        cmd = np.array([scenario.cmd[0], 0.0, float(np.clip(1.2 * yaw_err, -0.7, 0.7))], dtype=np.float64)
    else:
        cmd = np.array(scenario.cmd, dtype=np.float64)

    state.last_cmd = cmd
    joint_pos_rl = q_raw[ROBOT2POLICY_IDX].copy()
    joint_pos_rl[12:16] = 0.0
    joint_pos_rl -= DOF_DEFAULT_POLICY
    joint_vel_rl = dq_raw[ROBOT2POLICY_IDX] * 0.05

    obs = np.concatenate(
        [
            base_omega * 0.25,
            projected_gravity,
            cmd,
            joint_pos_rl,
            joint_vel_rl,
            state.last_action,
        ]
    ).astype(np.float32)

    action = state.session.run(["actions"], {"obs": obs.reshape(1, 57)})[0][0].astype(np.float64)
    state.last_action = action.copy()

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
    goal_pos_raw = np.zeros(16, dtype=np.float64)
    goal_vel_raw = np.zeros(16, dtype=np.float64)
    for leg in range(4):
        b = leg * 4
        goal_pos_raw[b : b + 3] = tmp_robot[b : b + 3]
        goal_vel_raw[b + 3] = tmp_robot[b + 3]

    for _ in range(POLICY_DECIMATION):
        q_sub = state.data.qpos[7:23]
        dq_sub = state.data.qvel[6:22]
        tau_cmd = kp * (goal_pos_raw - q_sub) + kd * (goal_vel_raw - dq_sub)
        state.data.ctrl[:] = tau_cmd
        mujoco.mj_step(state.model, state.data)
        if measuring:
            tau_applied = np.clip(tau_cmd, -EFFORT_LIMIT_ROBOT, EFFORT_LIMIT_ROBOT)
            state.tau_sq_sum_substeps += tau_applied**2
            state.n_measure_substeps += 1


def summarize_state(state: SimRunnerState, scenario: TerrainScenario, policy_label: str) -> dict[str, Any]:
    assert state.pos_start is not None and state.yaw_start is not None
    pos_end = state.data.qpos[0:3].copy()
    disp_w = pos_end[:2] - state.pos_start[:2]
    c0, s0 = math.cos(state.yaw_start), math.sin(state.yaw_start)
    dx_b = c0 * disp_w[0] + s0 * disp_w[1]
    dy_b = -s0 * disp_w[0] + c0 * disp_w[1]
    dyaw_deg = math.degrees(state.unwrapped_yaw - state.yaw_start)

    vel_arr = np.array(state.vel_b_steady if state.vel_b_steady else state.vel_b_all, dtype=np.float64)
    mean_vel = vel_arr.mean(axis=0)
    rp_arr = np.array(state.rp_deg_all, dtype=np.float64)
    rp_rms = float(np.sqrt(np.mean(rp_arr[:, 0] ** 2 + rp_arr[:, 1] ** 2)))

    n_sub = max(state.n_measure_substeps, 1)
    tau_sq_int = float(np.sum(state.tau_sq_sum_substeps * DT))
    rms_per_joint = np.sqrt(state.tau_sq_sum_substeps / n_sub)
    hottest_leg_idx = max(LEG_ROBOT_INDICES, key=lambda idx: float(rms_per_joint[idx]))

    if scenario.is_track:
        passed = (not state.fell) and (state.wp_next >= 2)
    else:
        passed = (
            (not state.fell)
            and (float(dx_b) >= scenario.target_dx_m)
            and (float(state.max_z) >= scenario.target_max_z_m)
        )

    return {
        "policy": policy_label,
        "scenario": scenario.name,
        "pass": bool(passed),
        "fell": bool(state.fell),
        "fell_time_s": None if state.fell_time is None else round(state.fell_time, 2),
        "dx_m": round(float(dx_b), 3),
        "path_len_m": round(float(state.path_len), 3),
        "final_y_m": round(float(dy_b), 3),
        "dyaw_deg": round(float(dyaw_deg), 2),
        "max_z_m": round(float(state.max_z), 3),
        "end_z_m": round(float(pos_end[2]), 3),
        "vx_mean": round(float(mean_vel[0]), 3),
        "rp_rms_deg": round(rp_rms, 2),
        "sum_tau2_nms": round(tau_sq_int, 1),
        "hottest_leg": ROBOT_ORDER[hottest_leg_idx],
        "hottest_leg_rms_nm": round(float(rms_per_joint[hottest_leg_idx]), 2),
        "waypoints_reached": int(state.wp_next) if scenario.is_track else None,
        "waypoints_total": int(len(state.waypoints)) if scenario.is_track else None,
    }


def evaluate_all_terrains(
    scenarios: list[TerrainScenario],
    sess_official: ort.InferenceSession,
    sess_ours: ort.InferenceSession,
    ours_policy_key: str = "ours",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for sc in scenarios:
        for label, sess in [("official", sess_official), (ours_policy_key, sess_ours)]:
            model, data, waypoints, base_id, wheel_ids = _init_sim(sc)
            state = SimRunnerState(
                session=sess,
                model=model,
                data=data,
                waypoints=waypoints,
                base_id=base_id,
                wheel_ids=wheel_ids,
            )
            total_steps = WARMUP_STEPS + int(round(sc.duration_s / 0.02))
            for step in range(total_steps):
                step_policy_once(state, sc, step)
            row = summarize_state(state, sc, label)
            results.append(row)
            print(
                f"[{label:8s}] {sc.name:24s} pass={row['pass']} fell={row['fell']} "
                f"dx={row['dx_m']:.2f}m max_z={row['max_z_m']:.2f}m vx={row['vx_mean']:.2f} "
                f"tau2={row['sum_tau2_nms']:.0f} wp={row['waypoints_reached']}",
                flush=True,
            )
    return results


def write_terrain_report(
    results: list[dict[str, Any]],
    out_dir: Path = EVAL_DIR,
    ours_onnx: Path = OURS_ONNX,
    ours_label: str = "OURS V11",
    ours_policy_key: str = "ours",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "terrain_ab_summary.json"
    summary_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    by_key = {(r["scenario"], r["policy"]): r for r in results}
    scenarios_order = []
    for r in results:
        if r["scenario"] not in scenarios_order:
            scenarios_order.append(r["scenario"])

    lines = [
        "# DeepRobotics S10 多地形 Sim2Sim A/B 对比评测报告 (1000 Hz MuJoCo)",
        "",
        f"- Official: `{OFFICIAL_ONNX}`",
        f"- Ours (`{ours_label}`): `{ours_onnx}`",
        "- 说明：全部非循迹地形均采用纯开环前向指令（不加外部航向纠偏），与官方评测同条件对比。",
        "",
        f"| 地形场景 | Official 结果 | Official dx / path | Official maxZ | Official Στ² (腿RMS) | {ours_label} 结果 | Ours dx / path | Ours maxZ | Ours Στ² (腿RMS) | 对比结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sc_name in scenarios_order:
        off = by_key[(sc_name, "official")]
        our = by_key[(sc_name, ours_policy_key)]
        off_res = "FALL" if off["fell"] else ("PASS" if off["pass"] else "FAIL")
        our_res = "FALL" if our["fell"] else ("PASS" if our["pass"] else "FAIL")
        if off["waypoints_reached"] is not None:
            off_res += f" (wp {off['waypoints_reached']}/{off['waypoints_total']})"
            our_res += f" (wp {our['waypoints_reached']}/{our['waypoints_total']})"

        delta_pct = ((our["sum_tau2_nms"] - off["sum_tau2_nms"]) / max(off["sum_tau2_nms"], 1e-6)) * 100.0
        if our["pass"] and not off["pass"]:
            verdict = "Ours 独胜"
        elif off["pass"] and not our["pass"]:
            verdict = "Ours 退化"
        elif our["fell"] and not off["fell"]:
            verdict = "Ours 摔倒"
        elif not our["fell"] and off["fell"]:
            verdict = "Ours 更稳"
        elif sc_name.startswith("track_"):
            verdict = f"wp {our['waypoints_reached']} vs {off['waypoints_reached']}, Στ² {delta_pct:+.1f}%"
        else:
            verdict = f"dx {our['dx_m'] - off['dx_m']:+.2f}m, Στ² {delta_pct:+.1f}%"

        lines.append(
            f"| `{sc_name}` | {off_res} | {off['dx_m']:.2f} / {off['path_len_m']:.2f} m | {off['max_z_m']:.2f} m | "
            f"{off['sum_tau2_nms']:.0f} ({off['hottest_leg_rms_nm']:.1f} Nm) | "
            f"{our_res} | {our['dx_m']:.2f} / {our['path_len_m']:.2f} m | {our['max_z_m']:.2f} m | "
            f"{our['sum_tau2_nms']:.0f} ({our['hottest_leg_rms_nm']:.1f} Nm) | {verdict} |"
        )

    (out_dir / "terrain_ab_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_hud_pane(
    frame_rgb: np.ndarray,
    header_bg: tuple[int, int, int],
    accent_color: tuple[int, int, int],
    title_line: str,
    stats_line: str,
    fell: bool,
) -> np.ndarray:
    h, w, _ = frame_rgb.shape
    banner_h = 48
    pane = np.empty((h + banner_h, w, 3), dtype=np.uint8)
    pane[:banner_h, :, :] = header_bg
    pane[:6, :, :] = accent_color
    pane[banner_h:, :, :] = frame_rgb
    draw_text(pane, title_line, x=10, y=10, color=(245, 245, 245), scale=2)
    stat_color = (255, 110, 110) if fell else (200, 235, 210)
    draw_text(pane, stats_line, x=10, y=28, color=stat_color, scale=2)
    return pane


def record_side_by_side_video(
    out_mp4: Path,
    clips: list[TerrainScenario],
    sess_official: ort.InferenceSession,
    sess_ours: ort.InferenceSession,
    ours_label: str = "OURS V11",
    width: int = 640,
    height: int = 480,
) -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    pane_w = width
    pane_h = height + 48
    full_w = pane_w * 2
    full_h = pane_h

    ffmpeg_cmd = [
        str(FFMPEG_BIN),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{full_w}x{full_h}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[1] = 0  # hide semi-transparent collision capsules

    try:
        for sc in clips:
            m_off, d_off, wp_off, base_off, wh_off = _init_sim(sc)
            m_our, d_our, wp_our, base_our, wh_our = _init_sim(sc)
            st_off = SimRunnerState(sess_official, m_off, d_off, wp_off, base_off, wh_off)
            st_our = SimRunnerState(sess_ours, m_our, d_our, wp_our, base_our, wh_our)

            ren_off = mujoco.Renderer(m_off, height=height, width=width)
            ren_our = mujoco.Renderer(m_our, height=height, width=width)

            cam_off = mujoco.MjvCamera()
            cam_off.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam_off.trackbodyid = base_off
            cam_off.distance = sc.cam_dist
            cam_off.azimuth = sc.cam_azim
            cam_off.elevation = sc.cam_elev

            cam_our = mujoco.MjvCamera()
            cam_our.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam_our.trackbodyid = base_our
            cam_our.distance = sc.cam_dist
            cam_our.azimuth = sc.cam_azim
            cam_our.elevation = sc.cam_elev

            total_steps = WARMUP_STEPS + int(round(sc.duration_s / 0.02))
            for step in range(total_steps):
                step_policy_once(st_off, sc, step)
                step_policy_once(st_our, sc, step)

                # Record post-warmup at 25 fps (1 frame every 2 policy steps = 0.04 s)
                if step >= WARMUP_STEPS and ((step - WARMUP_STEPS) % 2 == 0):
                    t_s = (step - WARMUP_STEPS) * 0.02
                    ren_off.update_scene(d_off, camera=cam_off, scene_option=scene_opt)
                    ren_our.update_scene(d_our, camera=cam_our, scene_option=scene_opt)
                    rgb_off = ren_off.render()
                    rgb_our = ren_our.render()

                    cmd_str = f"{sc.cmd[0]:+.2f},{sc.cmd[1]:+.2f},{sc.cmd[2]:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
                    off_rms = float(
                        np.sqrt(np.mean(st_off.tau_sq_sum_substeps[LEG_ROBOT_INDICES] / max(st_off.n_measure_substeps, 1)))
                    )
                    our_rms = float(
                        np.sqrt(np.mean(st_our.tau_sq_sum_substeps[LEG_ROBOT_INDICES] / max(st_our.n_measure_substeps, 1)))
                    )

                    v_off = st_off.last_vel_b
                    v_our = st_our.last_vel_b
                    assert v_off is not None and v_our is not None

                    off_tag = f"FELL@{st_off.fell_time:.1f}S" if st_off.fell else f"Z={d_off.qpos[2]:.2f}"
                    our_tag = f"FELL@{st_our.fell_time:.1f}S" if st_our.fell else f"Z={d_our.qpos[2]:.2f}"
                    if sc.is_track:
                        off_tag += f" WP={st_off.wp_next}"
                        our_tag += f" WP={st_our.wp_next}"

                    left_pane = _make_hud_pane(
                        rgb_off,
                        header_bg=(34, 28, 24),
                        accent_color=(230, 140, 40),
                        title_line=f"OFFICIAL|{sc.label}|T={t_s:4.1f}S C=({cmd_str})",
                        stats_line=f"V=({v_off[0]:+.2f},{v_off[1]:+.2f},{v_off[2]:+.2f}) X={d_off.qpos[0]:+.2f} {off_tag} T={off_rms:.1f}",
                        fell=st_off.fell,
                    )
                    right_pane = _make_hud_pane(
                        rgb_our,
                        header_bg=(22, 34, 28),
                        accent_color=(45, 195, 105),
                        title_line=f"{ours_label}|{sc.label}|T={t_s:4.1f}S C=({cmd_str})",
                        stats_line=f"V=({v_our[0]:+.2f},{v_our[1]:+.2f},{v_our[2]:+.2f}) X={d_our.qpos[0]:+.2f} {our_tag} T={our_rms:.1f}",
                        fell=st_our.fell,
                    )
                    combined = np.hstack([left_pane, right_pane])
                    proc.stdin.write(combined.tobytes())

            ren_off.close()
            ren_our.close()
    finally:
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
    print(f"Saved video: {out_mp4}", flush=True)


def build_scenarios(terrain_paths: dict[str, Path]) -> tuple[list[TerrainScenario], dict[str, list[TerrainScenario]]]:
    s10_flat = SDK_MJCF_DIR / "S10.xml"
    s10_track = SDK_MJCF_DIR / "S10_track.xml"

    eval_scenarios = [
        TerrainScenario("stairs_10cm_up_down", "STAIRS 10CM", terrain_paths["stairs_10cm"], (0.60, 0.0, 0.0), 18.0, target_dx_m=6.0, target_max_z_m=0.85, cam_dist=2.5, cam_azim=128, cam_elev=-22),
        TerrainScenario("stairs_15cm_up_down", "STAIRS 15CM", terrain_paths["stairs_15cm"], (0.60, 0.0, 0.0), 18.0, target_dx_m=6.0, target_max_z_m=1.00, cam_dist=2.6, cam_azim=128, cam_elev=-22),
        TerrainScenario("stairs_18cm_up_down", "STAIRS 18CM", terrain_paths["stairs_18cm"], (0.60, 0.0, 0.0), 18.0, target_dx_m=5.5, target_max_z_m=0.95, cam_dist=2.6, cam_azim=128, cam_elev=-22),
        TerrainScenario("slope_15deg_up_down", "SLOPE 15DEG", terrain_paths["slope_15deg"], (0.60, 0.0, 0.0), 22.0, target_dx_m=8.0, target_max_z_m=1.25, cam_dist=2.7, cam_azim=125, cam_elev=-20),
        TerrainScenario("slope_22deg_up_down", "SLOPE 22DEG", terrain_paths["slope_22deg"], (0.60, 0.0, 0.0), 20.0, target_dx_m=7.5, target_max_z_m=1.55, cam_dist=2.7, cam_azim=125, cam_elev=-20),
        TerrainScenario("curbs_and_boxes", "CURBS/BOXES", terrain_paths["curbs_and_boxes"], (0.60, 0.0, 0.0), 18.0, target_dx_m=7.0, target_max_z_m=0.40, cam_dist=2.5, cam_azim=132, cam_elev=-25),
        TerrainScenario("rough_cobbles", "ROUGH COBBLES", terrain_paths["rough_cobbles"], (0.60, 0.0, 0.0), 18.0, target_dx_m=7.0, target_max_z_m=0.35, cam_dist=2.5, cam_azim=132, cam_elev=-25),
        TerrainScenario("track_s10_050_60s", "S10 TRACK 0.5", s10_track, (0.50, 0.0, 0.0), 60.0, is_track=True, cam_dist=2.8, cam_azim=140, cam_elev=-24),
        TerrainScenario("track_s10_080_60s", "S10 TRACK 0.8", s10_track, (0.80, 0.0, 0.0), 60.0, is_track=True, cam_dist=2.8, cam_azim=140, cam_elev=-24),
    ]

    video_groups = {
        "01_lowspeed_005_ab.mp4": [
            TerrainScenario("low_vx_005", "VX +0.05", s10_flat, (0.05, 0.0, 0.0), 8.0, cam_dist=2.0, cam_azim=135, cam_elev=-30),
            TerrainScenario("low_vy_005", "VY +0.05", s10_flat, (0.0, 0.05, 0.0), 8.0, cam_dist=2.0, cam_azim=135, cam_elev=-30),
            TerrainScenario("low_wz_005", "WZ +0.05", s10_flat, (0.0, 0.0, 0.05), 8.0, cam_dist=2.0, cam_azim=135, cam_elev=-30),
            TerrainScenario("zero_cmd", "ZERO CMD", s10_flat, (0.0, 0.0, 0.0), 8.0, cam_dist=2.0, cam_azim=135, cam_elev=-30),
        ],
        "02_stairs_ab.mp4": [
            TerrainScenario("stairs_10cm", "STAIRS 10CM", terrain_paths["stairs_10cm"], (0.60, 0.0, 0.0), 16.0, cam_dist=2.5, cam_azim=128, cam_elev=-22),
            TerrainScenario("stairs_15cm", "STAIRS 15CM", terrain_paths["stairs_15cm"], (0.60, 0.0, 0.0), 16.0, cam_dist=2.6, cam_azim=128, cam_elev=-22),
            TerrainScenario("stairs_18cm", "STAIRS 18CM", terrain_paths["stairs_18cm"], (0.60, 0.0, 0.0), 16.0, cam_dist=2.6, cam_azim=128, cam_elev=-22),
        ],
        "03_slopes_curbs_rough_ab.mp4": [
            TerrainScenario("slope_15deg", "SLOPE 15DEG", terrain_paths["slope_15deg"], (0.60, 0.0, 0.0), 16.0, cam_dist=2.7, cam_azim=125, cam_elev=-20),
            TerrainScenario("slope_22deg", "SLOPE 22DEG", terrain_paths["slope_22deg"], (0.60, 0.0, 0.0), 18.0, cam_dist=2.7, cam_azim=125, cam_elev=-20),
            TerrainScenario("curbs_and_boxes", "CURBS/BOXES", terrain_paths["curbs_and_boxes"], (0.60, 0.0, 0.0), 16.0, cam_dist=2.5, cam_azim=132, cam_elev=-25),
            TerrainScenario("rough_cobbles", "ROUGH COBBLES", terrain_paths["rough_cobbles"], (0.60, 0.0, 0.0), 16.0, cam_dist=2.5, cam_azim=132, cam_elev=-25),
        ],
        "04_official_track_ab.mp4": [
            TerrainScenario("track_s10_080", "S10 TRACK 0.8", s10_track, (0.80, 0.0, 0.0), 35.0, is_track=True, cam_dist=2.8, cam_azim=140, cam_elev=-24),
        ],
    }
    return eval_scenarios, video_groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--official-onnx", type=Path, default=OFFICIAL_ONNX)
    parser.add_argument("--ours-onnx", type=Path, default=OURS_ONNX)
    parser.add_argument("--ours-label", type=str, default="OURS S10")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR / "eval_out")
    args = parser.parse_args()

    terrain_paths = generate_all_terrains()
    eval_scenarios, video_groups = build_scenarios(terrain_paths)

    sess_official = base_eval.make_ort_session(str(args.official_onnx))
    sess_ours = base_eval.make_ort_session(str(args.ours_onnx))
    policy_key = args.ours_label.lower().replace(" ", "_")

    if not args.no_eval:
        results = evaluate_all_terrains(eval_scenarios, sess_official, sess_ours, ours_policy_key=policy_key)
        write_terrain_report(
            results,
            out_dir=args.out_dir,
            ours_onnx=args.ours_onnx,
            ours_label=args.ours_label,
            ours_policy_key=policy_key,
        )
        print(f"Wrote {args.out_dir / 'terrain_ab_summary.json'} and {args.out_dir / 'terrain_ab_report.md'}", flush=True)

    if not args.no_videos:
        out_videos_dir = args.out_dir / "videos"
        for fname, clips in video_groups.items():
            record_side_by_side_video(out_videos_dir / fname, clips, sess_official, sess_ours, ours_label=args.ours_label)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
1000 Hz MuJoCo Side-by-Side Comparison Video & GIF Renderer for DeepRobotics Lynx S10.

Renders synchronized 2-panel or N-panel (e.g. Factory vs V1 vs V2) offscreen MuJoCo
comparison videos (H.264 MP4 + optional compact GIF + mid-clip PNG keyframe) with a
live telemetry HUD (velocity, displacement, unwrapped yaw, sum(tau^2), and top-down
XY trajectory + heading mini-map).

Uses exact s10_policy_runner.hpp 50 Hz policy / 1000 Hz PD physics and exact sensor sync
imported from eval/eval_s10_mujoco.py. Portable across Windows & Linux/Colab
(on headless Linux set MUJOCO_GL=egl or MUJOCO_GL=osmesa).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_s10_mujoco as ev


# -----------------------------------------------------------------------------
# Clip definitions
# -----------------------------------------------------------------------------

@dataclass
class ClipSegment:
    label: str
    cmd: Tuple[float, float, float]
    duration_s: float


@dataclass
class ClipPreset:
    name: str
    title: str
    terrain: str
    segments: List[ClipSegment]
    primary_axis: Optional[str] = None  # "x", "y", "yaw", None
    settle_s: float = 1.5
    track_camera: bool = False
    cam_lookat: Tuple[float, float, float] = (0.0, 0.0, 0.30)
    cam_distance: float = 1.75
    cam_azimuth: float = 135.0
    cam_elevation: float = -26.0
    map_half_extent_m: float = 0.65
    # Optional Sim2Real perturbations
    friction: float = 1.0
    condim6: bool = False
    fric_torsional: Optional[float] = None
    fric_rolling: Optional[float] = None
    dof_frictionloss: float = 0.0
    leg_frictionloss: float = 0.0
    kp_scale: float = 1.0
    payload_kg: float = 0.0
    com_shift: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_scale: float = 1.0
    action_delay_steps: int = 0


def build_clip_presets() -> Dict[str, ClipPreset]:
    return {
        "low_y_p005": ClipPreset(
            name="low_y_p005",
            title="Low-Speed Lateral +0.05: cmd = (0.00, +0.05, 0.00)",
            terrain="flat",
            segments=[ClipSegment("Y +0.05 m/s", (0.0, 0.05, 0.0), 10.0)],
            primary_axis="y",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.0, 0.22, 0.30),
            cam_distance=1.65,
            cam_azimuth=160.0,
            cam_elevation=-24.0,
            map_half_extent_m=0.65,
        ),
        "low_y_m005": ClipPreset(
            name="low_y_m005",
            title="Low-Speed Lateral -0.05: cmd = (0.00, -0.05, 0.00)",
            terrain="flat",
            segments=[ClipSegment("Y -0.05 m/s", (0.0, -0.05, 0.0), 10.0)],
            primary_axis="y",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.0, -0.22, 0.30),
            cam_distance=1.65,
            cam_azimuth=200.0,
            cam_elevation=-24.0,
            map_half_extent_m=0.65,
        ),
        "real_rubber_nodelay": ClipPreset(
            name="real_rubber_nodelay",
            title="Real-S10 Rubber Floor (mu=1.6, Torsional, LegFric 0.6Nm, Kp-10%): cmd = (0, +0.05, 0)",
            terrain="flat",
            segments=[ClipSegment("Y +0.05 Rubber Floor", (0.0, 0.05, 0.0), 10.0)],
            primary_axis="y",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.0, 0.22, 0.30),
            cam_distance=1.65,
            cam_azimuth=160.0,
            cam_elevation=-24.0,
            map_half_extent_m=0.65,
            friction=1.6,
            condim6=True,
            fric_torsional=0.06,
            fric_rolling=0.008,
            leg_frictionloss=0.6,
            kp_scale=0.90,
        ),
        "high_fric_y_p005": ClipPreset(
            name="high_fric_y_p005",
            title="High-Friction Floor Stress (mu=1.8): cmd = (0.00, +0.05, 0.00)",
            terrain="flat",
            segments=[ClipSegment("Y +0.05 (mu=1.8)", (0.0, 0.05, 0.0), 10.0)],
            primary_axis="y",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.0, 0.22, 0.30),
            cam_distance=1.65,
            cam_azimuth=160.0,
            cam_elevation=-24.0,
            map_half_extent_m=0.65,
            friction=1.8,
        ),
        "low_yaw_p005": ClipPreset(
            name="low_yaw_p005",
            title="Low-Speed Yaw +0.05: cmd = (0.00, 0.00, +0.05)",
            terrain="flat",
            segments=[ClipSegment("Yaw +0.05 rad/s", (0.0, 0.0, 0.05), 10.0)],
            primary_axis="yaw",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.0, 0.0, 0.30),
            cam_distance=1.55,
            cam_azimuth=135.0,
            cam_elevation=-32.0,
            map_half_extent_m=0.50,
        ),
        "low_yaw_m005": ClipPreset(
            name="low_yaw_m005",
            title="Low-Speed Yaw -0.05 (Startup Audit): cmd = (0.00, 0.00, -0.05)",
            terrain="flat",
            segments=[ClipSegment("Yaw -0.05 rad/s", (0.0, 0.0, -0.05), 10.0)],
            primary_axis="yaw",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.0, 0.0, 0.30),
            cam_distance=1.55,
            cam_azimuth=135.0,
            cam_elevation=-32.0,
            map_half_extent_m=0.50,
        ),
        "low_x_stiction": ClipPreset(
            name="low_x_stiction",
            title="Sim2Real Stress: cmd = (+0.05, 0, 0) @ Joint Stiction 0.5 Nm",
            terrain="flat",
            segments=[ClipSegment("X +0.05 (0.5 Nm stiction)", (0.05, 0.0, 0.0), 8.0)],
            primary_axis="x",
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.18, 0.0, 0.30),
            cam_distance=1.65,
            cam_azimuth=120.0,
            cam_elevation=-24.0,
            map_half_extent_m=0.60,
            dof_frictionloss=0.5,
        ),
        "obs_boxes_12cm": ClipPreset(
            name="obs_boxes_12cm",
            title="Discrete 12 cm Obstacles (obs_boxes_12cm): cmd = (+1.50, 0, 0)",
            terrain="obs_boxes_12cm",
            segments=[ClipSegment("Obs 12cm @ vx=1.5", (1.50, 0.0, 0.0), 10.0)],
            primary_axis="x",
            settle_s=1.5,
            track_camera=True,
            cam_lookat=(0.25, 0.0, 0.34),
            cam_distance=2.35,
            cam_azimuth=128.0,
            cam_elevation=-22.0,
            map_half_extent_m=5.0,
        ),
        "obs_step_016": ClipPreset(
            name="obs_step_016",
            title="16 cm Staircase Climb (step_0.16): cmd = (+1.50, 0, 0)",
            terrain="step_0.16",
            segments=[ClipSegment("16cm Steps @ vx=1.5", (1.50, 0.0, 0.0), 8.0)],
            primary_axis="x",
            settle_s=1.5,
            track_camera=True,
            cam_lookat=(0.25, 0.0, 0.34),
            cam_distance=2.35,
            cam_azimuth=128.0,
            cam_elevation=-22.0,
            map_half_extent_m=5.0,
        ),
        "dyn_teleop": ClipPreset(
            name="dyn_teleop",
            title="Dynamic Joystick: X+0.05 -> Y+0.05 -> Yaw+0.05 -> STOP",
            terrain="flat",
            segments=[
                ClipSegment("X +0.05", (0.05, 0.0, 0.0), 3.5),
                ClipSegment("Y +0.05", (0.0, 0.05, 0.0), 3.5),
                ClipSegment("Yaw +0.05", (0.0, 0.0, 0.05), 4.0),
                ClipSegment("STOP (0,0,0)", (0.0, 0.0, 0.0), 3.0),
            ],
            primary_axis=None,
            settle_s=1.5,
            track_camera=False,
            cam_lookat=(0.12, 0.12, 0.30),
            cam_distance=1.70,
            cam_azimuth=138.0,
            cam_elevation=-28.0,
            map_half_extent_m=0.55,
        ),
    }


# -----------------------------------------------------------------------------
# Portable font loader (prefers matplotlib's bundled DejaVu fonts)
# -----------------------------------------------------------------------------

def _find_font_path(bold: bool = False, mono: bool = False) -> Optional[str]:
    candidates: List[Path] = []
    try:
        import matplotlib
        ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        if mono:
            candidates.append(ttf_dir / ("DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"))
        else:
            candidates.append(ttf_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except Exception:
        pass

    # Windows & Linux fallbacks
    if mono:
        candidates += [
            Path("C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        ]
    else:
        candidates += [
            Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


class FontPack:
    def __init__(self, scale: float = 1.0):
        def load(size: int, bold: bool = False, mono: bool = False):
            sz = max(10, int(round(size * scale)))
            fp = _find_font_path(bold=bold, mono=mono)
            if fp:
                return ImageFont.truetype(fp, sz)
            return ImageFont.load_default()

        self.title = load(17, bold=True)
        self.banner_sub = load(13, bold=False, mono=True)
        self.badge = load(14, bold=True)
        self.hud_main = load(13, bold=True, mono=True)
        self.hud_sub = load(12, bold=False, mono=True)
        self.mini = load(10, bold=True, mono=True)


# -----------------------------------------------------------------------------
# Per-policy live simulator
# -----------------------------------------------------------------------------

class PolicySimRunner:
    def __init__(
        self,
        label: str,
        onnx_path: Path,
        assets: Dict[str, Path],
        clip: ClipPreset,
        panel_w: int,
        panel_h: int,
        accent_rgb: Tuple[int, int, int],
    ):
        self.label = label
        self.onnx_path = onnx_path
        self.clip = clip
        self.accent_rgb = accent_rgb
        self.sess = ev.create_ort_session(onnx_path)

        # Build MuJoCo model with matching terrain & perturbations (100% identical to eval_s10_mujoco.py)
        cache = {
            "base_xml": ev.load_base_s10_xml(assets["s10_xml"], assets["mesh_dir"]),
            "track_xml_path": str(assets["track_xml"]),
            "models": {},
        }
        self.model = ev._get_terrain_model(cache, clip.terrain, has_perturb=True)
        self.model.opt.timestep = ev.DT

        if abs(clip.friction - 1.0) > 1e-6:
            for g in range(self.model.ngeom):
                if self.model.geom_contype[g] != 0 or self.model.geom_conaffinity[g] != 0:
                    self.model.geom_friction[g, 0] = float(clip.friction)
        if clip.condim6 or clip.fric_torsional is not None or clip.fric_rolling is not None:
            for g in range(self.model.ngeom):
                if self.model.geom_contype[g] != 0 or self.model.geom_conaffinity[g] != 0:
                    if clip.condim6:
                        self.model.geom_condim[g] = 6
                    if clip.fric_torsional is not None:
                        self.model.geom_friction[g, 1] = float(clip.fric_torsional)
                    if clip.fric_rolling is not None:
                        self.model.geom_friction[g, 2] = float(clip.fric_rolling)
        if clip.dof_frictionloss > 0.0:
            self.model.dof_frictionloss[6:22] = float(clip.dof_frictionloss)
        if clip.leg_frictionloss > 0.0:
            for d in [6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]:
                self.model.dof_frictionloss[d] = float(clip.leg_frictionloss)
        self.kp_vec = ev.KP_ROBOT * float(clip.kp_scale)
        if abs(clip.payload_kg) > 1e-6:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            orig_m = float(self.model.body_mass[bid])
            new_m = orig_m + float(clip.payload_kg)
            self.model.body_mass[bid] = new_m
            self.model.body_inertia[bid] *= (new_m / orig_m)
        if any(abs(c) > 1e-6 for c in clip.com_shift):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            self.model.body_ipos[bid] += np.array(clip.com_shift, dtype=np.float64)
        if abs(clip.torque_scale - 1.0) > 1e-6:
            self.model.actuator_ctrlrange[:] *= float(clip.torque_scale)

        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, ev.SPAWN_BASE_Z]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:23] = ev.DOF_DEFAULT_ROBOT
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.renderer = mujoco.Renderer(self.model, height=panel_h, width=panel_w)
        self.scene_option = mujoco.MjvOption()
        # Hide group-1 collision primitives so only crisp visual meshes (group 2) & floor/obstacles (group 0) render
        self.scene_option.geomgroup[0] = True
        self.scene_option.geomgroup[1] = False
        self.scene_option.geomgroup[2] = True
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = clip.cam_distance
        self.camera.azimuth = clip.cam_azimuth
        self.camera.elevation = clip.cam_elevation
        self.camera.lookat[:] = clip.cam_lookat

        self.last_action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
        self.goal_pos = ev.DOF_DEFAULT_ROBOT.astype(np.float64).copy()
        self.goal_vel = np.zeros(ev.ACTION_DIM, dtype=np.float64)
        self.action_queue: List[np.ndarray] = [
            np.zeros(ev.ACTION_DIM, dtype=np.float32) for _ in range(clip.action_delay_steps)
        ]

        # Telemetry state (reset right after settle_s)
        self.origin_xy = np.zeros(2, dtype=np.float64)
        self.yaw_prev = 0.0
        self.yaw_unwrapped = 0.0
        self.yaw_origin = 0.0
        self.sum_tau2 = 0.0
        self.fallen = False
        self.vx_buf: List[float] = []
        self.vy_buf: List[float] = []
        self.wz_buf: List[float] = []
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self.rms_tau = 0.0
        self.trail_xy: List[Tuple[float, float]] = []
        self._step_counter = 0

    def reset_telemetry_origin(self) -> None:
        R_cur = ev.quat_to_rotmat(self.data.qpos[3:7])
        _, _, y_ang = ev.rotmat_to_rpy(R_cur)
        self.origin_xy = self.data.qpos[0:2].copy()
        self.yaw_prev = y_ang
        self.yaw_unwrapped = y_ang
        self.yaw_origin = y_ang
        self.sum_tau2 = 0.0
        self.fallen = False
        self.vx_buf.clear()
        self.vy_buf.clear()
        self.wz_buf.clear()
        self.trail_xy = [(0.0, 0.0)]

    def step_physics(self, cmd: Tuple[float, float, float], record: bool) -> None:
        if self._step_counter % ev.POLICY_DECIMATION == 0:
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_comVel(self.model, self.data)
            mujoco.mj_sensorPos(self.model, self.data)
            mujoco.mj_sensorVel(self.model, self.data)

            R_wb = ev.quat_to_rotmat(self.data.sensordata[0:4])
            proj_g = R_wb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            omega = self.data.sensordata[7:10]
            q_j = self.data.qpos[7:23]
            dq_j = self.data.qvel[6:22]
            jpos_rl = q_j[ev.ROBOT2POLICY_IDX].astype(np.float32)
            jpos_rl[12:16] = 0.0
            jpos_rl -= ev.DOF_DEFAULT_POLICY
            jvel_rl = (dq_j[ev.ROBOT2POLICY_IDX] * ev.DOF_VEL_SCALE).astype(np.float32)

            obs = np.concatenate([
                (omega * ev.OMEGA_SCALE).astype(np.float32),
                proj_g.astype(np.float32),
                np.array(cmd, dtype=np.float32),
                jpos_rl,
                jvel_rl,
                self.last_action,
            ])[None, :]
            action = self.sess.run([ev.ONNX_OUTPUT_NAME], {ev.ONNX_INPUT_NAME: obs})[0][0].astype(np.float32)
            if not np.all(np.isfinite(action)):
                action = np.zeros(ev.ACTION_DIM, dtype=np.float32)
            self.last_action = action.copy()
            self.action_queue.append(action)
            applied = self.action_queue.pop(0)

            tmp = applied[ev.POLICY2ROBOT_IDX] * ev.ACTION_SCALE_ROBOT + ev.DOF_DEFAULT_ROBOT
            self.goal_pos = np.where(ev.IS_WHEEL_ROBOT, 0.0, tmp.astype(np.float64))
            self.goal_vel = np.where(ev.IS_WHEEL_ROBOT, tmp.astype(np.float64), 0.0)

        tau_cmd = self.kp_vec * (self.goal_pos - self.data.qpos[7:23]) + ev.KD_ROBOT * (self.goal_vel - self.data.qvel[6:22])
        self.data.ctrl[:] = tau_cmd
        mujoco.mj_step(self.model, self.data)
        self._step_counter += 1

        if record:
            R_cur = ev.quat_to_rotmat(self.data.qpos[3:7])
            v_b = R_cur.T @ self.data.qvel[0:3]
            r_ang, p_ang, y_ang = ev.rotmat_to_rpy(R_cur)
            # Incremental yaw unwrap
            dy = y_ang - self.yaw_prev
            while dy > math.pi:
                dy -= 2.0 * math.pi
            while dy < -math.pi:
                dy += 2.0 * math.pi
            self.yaw_unwrapped += dy
            self.yaw_prev = y_ang

            self.vx_buf.append(float(v_b[0]))
            self.vy_buf.append(float(v_b[1]))
            self.wz_buf.append(float(self.data.qvel[5]))
            if len(self.vx_buf) > 1000:
                self.vx_buf.pop(0)
                self.vy_buf.pop(0)
                self.wz_buf.pop(0)

            self.roll_deg = math.degrees(r_ang)
            self.pitch_deg = math.degrees(p_ang)
            af = self.data.actuator_force
            tau2 = float(np.dot(af, af))
            self.sum_tau2 += tau2 * ev.DT
            self.rms_tau = math.sqrt(tau2 / 16.0)
            if float(R_cur[2, 2]) < 0.42 or float(self.data.qpos[2]) < 0.16:
                self.fallen = True

    def render_frame(self) -> np.ndarray:
        if self.clip.track_camera:
            bx, by, bz = self.data.qpos[0:3]
            self.camera.lookat[0] = float(bx) + self.clip.cam_lookat[0]
            self.camera.lookat[1] = float(by) + self.clip.cam_lookat[1]
            self.camera.lookat[2] = max(0.30, float(bz) * 0.85)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.scene_option)
        rgb = self.renderer.render()

        rel_xy = self.data.qpos[0:2] - self.origin_xy
        self.trail_xy.append((float(rel_xy[0]), float(rel_xy[1])))
        return rgb

    def telemetry(self) -> Dict[str, Any]:
        rel_xy = self.data.qpos[0:2] - self.origin_xy
        return {
            "vx": float(np.mean(self.vx_buf)) if self.vx_buf else 0.0,
            "vy": float(np.mean(self.vy_buf)) if self.vy_buf else 0.0,
            "wz": float(np.mean(self.wz_buf)) if self.wz_buf else 0.0,
            "dx": float(rel_xy[0]),
            "dy": float(rel_xy[1]),
            "dyaw_deg": math.degrees(self.yaw_unwrapped - self.yaw_origin),
            "yaw_rel_rad": self.yaw_unwrapped - self.yaw_origin,
            "roll_deg": self.roll_deg,
            "pitch_deg": self.pitch_deg,
            "sum_tau2": self.sum_tau2,
            "rms_tau": self.rms_tau,
            "fallen": self.fallen,
            "trail_xy": self.trail_xy,
        }

    def close(self) -> None:
        self.renderer.close()


# -----------------------------------------------------------------------------
# Frame compositor & HUD drawer
# -----------------------------------------------------------------------------

PALETTE = [
    (245, 158, 11),   # Amber (Factory)
    (56, 189, 248),   # Sky Blue (V1)
    (34, 197, 94),    # Emerald (V2)
    (192, 132, 252),  # Purple (extra)
]


def _pick_accent(label: str, idx: int, total: int = 3) -> Tuple[int, int, int]:
    low = label.lower()
    if "factory" in low or "base" in low:
        return (245, 158, 11)   # Amber
    if "v3" in low or "champ" in low:
        return (34, 197, 94)    # Emerald
    if "v2" in low:
        return (56, 189, 248) if idx < total - 1 else (34, 197, 94)
    if "v1" in low:
        return (56, 189, 248)   # Sky Blue
    return PALETTE[idx % len(PALETTE)]


def _draw_minimap(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    size: int,
    tel: Dict[str, Any],
    half_extent_m: float,
    accent: Tuple[int, int, int],
    fonts: FontPack,
) -> None:
    # Semi-dark crisp map box (drawn directly onto RGB canvas)
    draw.rounded_rectangle([x0, y0, x0 + size, y0 + size], radius=6, fill=(15, 23, 42), outline=(71, 85, 105), width=1)
    cx = x0 + size // 2
    cy = y0 + size // 2
    # Crosshair axes (+X up, +Y left in robot top-down view)
    draw.line([(x0 + 6, cy), (x0 + size - 6, cy)], fill=(51, 65, 85), width=1)
    draw.line([(cx, y0 + 6), (cx, y0 + size - 6)], fill=(51, 65, 85), width=1)

    scale = (size * 0.42) / max(0.20, half_extent_m)

    def to_px(rx: float, ry: float) -> Tuple[int, int]:
        # +X is UP, +Y is LEFT (standard robotics top-down right-handed frame)
        px = int(round(cx - ry * scale))
        py = int(round(cy - rx * scale))
        px = max(x0 + 4, min(x0 + size - 4, px))
        py = max(y0 + 4, min(y0 + size - 4, py))
        return (px, py)

    # Start dot
    draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(148, 163, 184))

    trail = tel["trail_xy"]
    if len(trail) >= 2:
        pts = [to_px(tx, ty) for tx, ty in trail[::2]]
        pts.append(to_px(trail[-1][0], trail[-1][1]))
        draw.line(pts, fill=accent, width=2)

    cur_x, cur_y = to_px(tel["dx"], tel["dy"])
    # Robot heading arrow (initial yaw = 0 points UP along +X; +yaw turns CCW / left)
    ang = tel["yaw_rel_rad"]
    arr_len = 13.0
    hx = cur_x - int(round(math.sin(ang) * arr_len))
    hy = cur_y - int(round(math.cos(ang) * arr_len))
    draw.line([(cur_x, cur_y), (hx, hy)], fill=(248, 250, 252), width=2)
    draw.ellipse([cur_x - 3, cur_y - 3, cur_x + 3, cur_y + 3], fill=accent, outline=(255, 255, 255))
    draw.text((x0 + 4, y0 + 2), "+X", fill=(148, 163, 184), font=fonts.mini)
    draw.text((x0 + 4, y0 + size - 13), f"±{half_extent_m:.1f}m", fill=(148, 163, 184), font=fonts.mini)


def compose_frame(
    runners: List[PolicySimRunner],
    rgbs: List[np.ndarray],
    clip: ClipPreset,
    seg_label: str,
    cmd: Tuple[float, float, float],
    t_sim: float,
    t_total: float,
    fonts: FontPack,
) -> np.ndarray:
    n = len(runners)
    panel_h, panel_w = rgbs[0].shape[0], rgbs[0].shape[1]
    div_w = 4
    top_h = 54
    hud_h = 104
    total_w = n * panel_w + (n - 1) * div_w
    total_h = top_h + panel_h + hud_h

    canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    # Top banner
    draw.rectangle([0, 0, total_w, top_h], fill=(15, 23, 42))
    draw.line([(0, top_h - 1), (total_w, top_h - 1)], fill=(51, 65, 85), width=2)
    draw.text((16, 8), clip.title, fill=(248, 250, 252), font=fonts.title)
    cmd_txt = f"Stage: {seg_label}   |   Cmd: vx={cmd[0]:+.2f}  vy={cmd[1]:+.2f}  wz={cmd[2]:+.2f}"
    draw.text((16, 31), cmd_txt, fill=(148, 163, 184), font=fonts.banner_sub)

    time_txt = f"t = {t_sim:5.2f}s / {t_total:4.1f}s"
    tb = draw.textbbox((0, 0), time_txt, font=fonts.title)
    draw.text((total_w - (tb[2] - tb[0]) - 16, 15), time_txt, fill=(226, 232, 240), font=fonts.title)

    # Paste 3D panels & draw per-panel badges, minimap, and telemetry HUD
    for idx, (runner, rgb) in enumerate(zip(runners, rgbs)):
        px0 = idx * (panel_w + div_w)
        if idx > 0:
            draw.rectangle([px0 - div_w, top_h, px0, total_h], fill=(51, 65, 85))

        panel_img = Image.fromarray(rgb)
        canvas.paste(panel_img, (px0, top_h))

        tel = runner.telemetry()
        acc = runner.accent_rgb

        # Policy label badge (top-left of 3D panel)
        badge_txt = runner.label
        bb = draw.textbbox((0, 0), badge_txt, font=fonts.badge)
        bw = (bb[2] - bb[0]) + 24
        bh = 28
        draw.rounded_rectangle([px0 + 10, top_h + 10, px0 + 10 + bw, top_h + 10 + bh], radius=6, fill=(15, 23, 42), outline=acc, width=2)
        draw.rectangle([px0 + 14, top_h + 15, px0 + 19, top_h + 10 + bh - 5], fill=acc)
        draw.text((px0 + 25, top_h + 15), badge_txt, fill=(248, 250, 252), font=fonts.badge)

        if tel["fallen"]:
            draw.rounded_rectangle([px0 + 10, top_h + 44, px0 + 96, top_h + 68], radius=5, fill=(185, 28, 28))
            draw.text((px0 + 18, top_h + 48), "FALLEN!", fill=(255, 255, 255), font=fonts.badge)

        # Mini top-down XY + heading inset (top-right of 3D panel)
        msize = 88
        _draw_minimap(
            draw,
            px0 + panel_w - msize - 10,
            top_h + 10,
            msize,
            tel,
            clip.map_half_extent_m,
            acc,
            fonts,
        )

        # Bottom HUD area
        hy0 = top_h + panel_h
        draw.rectangle([px0, hy0, px0 + panel_w, total_h], fill=(15, 23, 42))
        draw.rectangle([px0, hy0, px0 + panel_w, hy0 + 4], fill=acc)

        # Row 1: Velocities
        v_txt = f"vx:{tel['vx']:+.3f} m/s   vy:{tel['vy']:+.3f} m/s   wz:{tel['wz']:+.3f} rad/s"
        draw.text((px0 + 12, hy0 + 12), v_txt, fill=(248, 250, 252), font=fonts.hud_main)

        # Row 2: Displacement & Yaw
        d_txt = f"dx:{tel['dx']*100:+6.1f} cm  dy:{tel['dy']*100:+6.1f} cm   dyaw:{tel['dyaw_deg']:+6.1f} deg"
        draw.text((px0 + 12, hy0 + 34), d_txt, fill=(203, 213, 225), font=fonts.hud_sub)

        # Row 3: Thermal & Stability
        t_txt = f"sum(tau2): {tel['sum_tau2']:6.1f}  RMS:{tel['rms_tau']:4.1f}Nm  R/P:{tel['roll_deg']:+4.1f}/{tel['pitch_deg']:+4.1f}d"
        draw.text((px0 + 12, hy0 + 54), t_txt, fill=(148, 163, 184), font=fonts.hud_sub)

        # Row 4: Commanded-axis speed bar (visual instant readability!)
        bar_x0 = px0 + 12
        bar_x1 = px0 + panel_w - 12
        bar_y0 = hy0 + 78
        bar_y1 = hy0 + 92
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4, fill=(30, 41, 59), outline=(71, 85, 105), width=1)

        # Pick active axis from current cmd
        axis_idx = int(np.argmax(np.abs(cmd)))
        cmd_mag = abs(cmd[axis_idx])
        if cmd_mag > 1e-4:
            actual_val = [tel["vx"], tel["vy"], tel["wz"]][axis_idx]
            sgn = 1.0 if cmd[axis_idx] >= 0 else -1.0
            ratio = (actual_val * sgn) / cmd_mag
            # Map [0 .. 1.5] onto bar width, with target tick at 1.0 (66.7% of bar)
            max_r = 1.5
            frac = max(0.0, min(1.0, ratio / max_r))
            fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * frac))
            bar_col = acc if 0.60 <= ratio <= 1.35 else ((239, 68, 68) if ratio < 0.30 or ratio > 1.5 else (234, 179, 8))
            if fill_x > bar_x0 + 2:
                draw.rounded_rectangle([bar_x0 + 1, bar_y0 + 1, fill_x, bar_y1 - 1], radius=3, fill=bar_col)
            # 100% target tick
            tick_x = bar_x0 + int(round((bar_x1 - bar_x0) * (1.0 / max_r)))
            draw.line([(tick_x, bar_y0 - 2), (tick_x, bar_y1 + 2)], fill=(248, 250, 252), width=2)
            ax_name = ["vx", "vy", "wz"][axis_idx]
            lbl = f"{ax_name} track: {ratio*100:5.0f}% of cmd"
        else:
            lbl = "HOLD / STOP (0,0,0)"
        draw.text((bar_x0 + 6, bar_y0 + 1), lbl, fill=(248, 250, 252), font=fonts.mini)

    return np.asarray(canvas, dtype=np.uint8)


# -----------------------------------------------------------------------------
# Render pipeline
# -----------------------------------------------------------------------------

def render_clip(
    clip: ClipPreset,
    policies: List[Tuple[str, Path]],
    assets: Dict[str, Path],
    out_dir: Path,
    fps: int,
    panel_w: int,
    panel_h: int,
    save_gif: bool,
    save_keyframe: bool,
    duration_override: Optional[float],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Apply optional duration override cleanly
    segments = list(clip.segments)
    if duration_override is not None and duration_override > 0:
        scaled: List[ClipSegment] = []
        rem = float(duration_override)
        for seg in segments:
            if rem <= 1e-6:
                break
            d = min(seg.duration_s, rem)
            scaled.append(ClipSegment(seg.label, seg.cmd, d))
            rem -= d
        segments = scaled

    total_dur = sum(s.duration_s for s in segments)
    settle_steps = int(round(clip.settle_s / ev.DT))
    seg_bounds: List[Tuple[int, int, ClipSegment]] = []
    cur = 0
    for seg in segments:
        n_st = int(round(seg.duration_s / ev.DT))
        seg_bounds.append((cur, cur + n_st, seg))
        cur += n_st
    eval_steps = cur

    runners = [
        PolicySimRunner(lbl, path, assets, clip, panel_w, panel_h, _pick_accent(lbl, i, len(policies)))
        for i, (lbl, path) in enumerate(policies)
    ]
    fonts = FontPack(scale=max(0.85, panel_w / 540.0))

    # 1. Settle phase under zero command
    for _ in range(settle_steps):
        for r in runners:
            r.step_physics((0.0, 0.0, 0.0), record=False)
    for r in runners:
        r.reset_telemetry_origin()

    # 2. Active simulation + frame capture
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"{clip.name}.mp4"
    gif_path = out_dir / f"{clip.name}.gif"
    png_path = out_dir / f"{clip.name}_keyframe.png"

    n_frames = max(1, int(round(total_dur * fps)))
    frame_steps = [min(eval_steps - 1, int(round(k * (1.0 / fps) / ev.DT))) for k in range(n_frames)]
    keyframe_idx = int(round(n_frames * 0.65))
    gif_stride = max(1, int(round(fps / 12.0)))  # ~12 fps compact GIF
    gif_frames: List[Image.Image] = []

    writer = imageio.get_writer(
        str(mp4_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_params=["-crf", "20", "-movflags", "+faststart"],
    )

    seg_idx = 0
    next_f = 0
    try:
        for step in range(eval_steps):
            while seg_idx < len(seg_bounds) and step >= seg_bounds[seg_idx][1]:
                seg_idx += 1
            cur_seg = seg_bounds[min(seg_idx, len(seg_bounds) - 1)][2]
            for r in runners:
                r.step_physics(cur_seg.cmd, record=True)

            while next_f < len(frame_steps) and step == frame_steps[next_f]:
                rgbs = [r.render_frame() for r in runners]
                frame = compose_frame(
                    runners,
                    rgbs,
                    clip,
                    cur_seg.label,
                    cur_seg.cmd,
                    t_sim=(step + 1) * ev.DT,
                    t_total=total_dur,
                    fonts=fonts,
                )
                writer.append_data(frame)

                if save_keyframe and next_f == keyframe_idx:
                    Image.fromarray(frame).save(str(png_path))

                if save_gif and (next_f % gif_stride == 0):
                    pil_f = Image.fromarray(frame)
                    # Resize GIF gracefully to max width 960px for crisp & compact web uploads
                    if pil_f.width > 960:
                        ratio = 960.0 / pil_f.width
                        pil_f = pil_f.resize((960, int(round(pil_f.height * ratio))), Image.Resampling.LANCZOS)
                    gif_frames.append(pil_f.convert("P", palette=Image.Palette.ADAPTIVE, colors=192))

                next_f += 1
    finally:
        writer.close()
        final_tels = {r.label: r.telemetry() for r in runners}
        for r in runners:
            r.close()

    if save_gif and gif_frames:
        gif_dur_ms = int(round(1000.0 * gif_stride / fps))
        gif_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=gif_frames[1:],
            duration=gif_dur_ms,
            loop=0,
            optimize=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "clip": clip.name,
        "duration_s": round(total_dur, 2),
        "frames": n_frames,
        "elapsed_s": elapsed,
        "mp4": str(mp4_path),
        "mp4_kb": round(mp4_path.stat().st_size / 1024.0, 1),
        "gif": str(gif_path) if (save_gif and gif_path.exists()) else None,
        "gif_kb": round(gif_path.stat().st_size / 1024.0, 1) if (save_gif and gif_path.exists()) else None,
        "keyframe_png": str(png_path) if (save_keyframe and png_path.exists()) else None,
        "final_telemetry": {
            lbl: {
                "dx_cm": round(t["dx"] * 100.0, 1),
                "dy_cm": round(t["dy"] * 100.0, 1),
                "dyaw_deg": round(t["dyaw_deg"], 2),
                "sum_tau2": round(t["sum_tau2"], 1),
                "fallen": t["fallen"],
            }
            for lbl, t in final_tels.items()
        },
    }


def main() -> int:
    presets = build_clip_presets()
    parser = argparse.ArgumentParser(description="1000 Hz MuJoCo Side-by-Side Comparison Video Renderer for Lynx S10.")
    parser.add_argument(
        "--policies",
        type=str,
        nargs="+",
        required=True,
        help="List of Label=path_to_onnx pairs (use 'FACTORY' as path to auto-resolve official factory ONNX).",
    )
    parser.add_argument(
        "--clips",
        type=str,
        nargs="+",
        default=["low_y_p005", "low_yaw_p005", "low_x_stiction", "obs_boxes_12cm", "dyn_teleop"],
        choices=list(presets.keys()),
        help="Clip presets to render.",
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for MP4/GIF/PNG files.")
    parser.add_argument("--sdk-deploy-dir", type=str, default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=540, help="Per-panel 3D viewport width (px).")
    parser.add_argument("--height", type=int, default=380, help="Per-panel 3D viewport height (px).")
    parser.add_argument("--gif", action="store_true", help="Also generate compact animated GIF.")
    parser.add_argument("--no-keyframe", action="store_true", help="Skip saving mid-clip keyframe PNG.")
    parser.add_argument("--duration-override", type=float, default=None, help="Cap clip duration (seconds) for fast smoke tests.")
    args = parser.parse_args()

    sdk_dir = ev.resolve_sdk_deploy_dir(args.sdk_deploy_dir)
    assets = ev.get_s10_asset_paths(sdk_dir)

    policies: List[Tuple[str, Path]] = []
    for item in args.policies:
        if "=" not in item:
            raise ValueError(f"Expected Label=path, got: {item}")
        lbl, pstr = item.split("=", 1)
        ppath = assets["factory_onnx"] if pstr.upper() == "FACTORY" else Path(pstr).resolve()
        contract = ev.validate_onnx_contract(ppath)
        if not contract["contract_ok"]:
            raise RuntimeError(f"ONNX contract failed for {lbl} ({ppath}): {contract['errors']}")
        policies.append((lbl, ppath))

    out_dir = Path(args.out_dir).resolve()
    for clip_name in args.clips:
        clip = presets[clip_name]
        print(f"[render] Starting {clip_name} ({len(policies)} panels, {args.width}x{args.height} @ {args.fps}fps)...", flush=True)
        info = render_clip(
            clip=clip,
            policies=policies,
            assets=assets,
            out_dir=out_dir,
            fps=args.fps,
            panel_w=args.width,
            panel_h=args.height,
            save_gif=args.gif,
            save_keyframe=(not args.no_keyframe),
            duration_override=args.duration_override,
        )
        print(
            f"[render] Done {clip_name} in {info['elapsed_s']}s | MP4={info['mp4_kb']} KB"
            + (f" | GIF={info['gif_kb']} KB" if info["gif_kb"] else "")
            + f" | final={info['final_telemetry']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

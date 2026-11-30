# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Depth-image observations with per-environment frame delay."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _camera_output_tensor(sensor, data_type: str) -> torch.Tensor:
    output = sensor.data.output[data_type]
    return output.torch if hasattr(output, "torch") else output


def _debug_visualize_image(image: torch.Tensor, scale_up_vis: int = 5, window_name: str = "depth_image") -> None:
    maximum = image.max().clamp_min(1e-6)
    img = (image * 255.0 / maximum).detach().cpu().numpy().astype("uint8")
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img.squeeze(-1)

    import cv2

    try:
        resized = cv2.resize(
            img, (img.shape[1] * scale_up_vis, img.shape[0] * scale_up_vis), interpolation=cv2.INTER_AREA
        )
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, resized)
        cv2.waitKey(1)
        return
    except cv2.error as exc:
        if "The function is not implemented" not in str(exc):
            raise

    # Some Isaac Sim environments install opencv-python-headless. Fall back to
    # Matplotlib instead of requiring a different OpenCV installation.
    import matplotlib.pyplot as plt

    figures = getattr(_debug_visualize_image, "_figures", {})
    if window_name not in figures or not plt.fignum_exists(figures[window_name][0].number):
        plt.ion()
        fig, ax = plt.subplots(num=window_name)
        artist = ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="auto")
        ax.set_title(window_name)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.set_size_inches(max(2.0, img.shape[1] * scale_up_vis / 100), max(2.0, img.shape[0] * scale_up_vis / 100))
        figures[window_name] = (fig, artist)
        _debug_visualize_image._figures = figures
    else:
        figures[window_name][1].set_data(img)
    fig = figures[window_name][0]
    fig.canvas.draw_idle()
    fig.canvas.flush_events()


def visualizable_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera"),
    data_type: str = "distance_to_image_plane",
    debug_vis: bool = False,
    scale_up_vis: int = 5,
    history_skip_frames: int = 0,
) -> torch.Tensor:
    """Return camera images as NCHW, or sampled history as (N, T, H, W)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    images = _camera_output_tensor(sensor, data_type).clone()
    if "history" in data_type:
        if images.shape[-1] != 1:
            raise ValueError("History image observations currently require a single channel.")
        images = images.squeeze(-1)
        if history_skip_frames > 0:
            images = images[:, ::history_skip_frames]
    else:
        images = images.permute(0, 3, 1, 2)
    if debug_vis:
        canvas = images.permute(1, 2, 0, 3).flatten(0, 1).flatten(1, 2)
        _debug_visualize_image(canvas, scale_up_vis)
    return images


def quantize_normalized_depth(images: torch.Tensor) -> torch.Tensor:
    """Quantize normalized depth exactly once at the policy observation boundary."""
    if images.dtype == torch.uint8:
        return images
    if not images.is_floating_point():
        raise TypeError(f"Depth observations must be floating point or uint8, got {images.dtype}")
    return images.mul(255.0).round().to(torch.uint8)


class delayed_visualizable_image(ManagerTermBase):
    """Sample an oldest-to-latest depth history with independent per-environment delays."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("depth_camera"))
        self.data_type = cfg.params["data_type"]
        if "history" not in self.data_type:
            raise ValueError("data_type must refer to a camera history buffer")
        self.sensor = env.scene.sensors[self.sensor_cfg.name]
        self.delayed_frame_ranges = cfg.params.get("delayed_frame_ranges", (0, 0))
        self.delayed_frame_distribution: Literal["uniform", "log_uniform"] = cfg.params.get(
            "delayed_frame_distribution", "uniform"
        )
        if self.delayed_frame_distribution != "uniform":
            raise ValueError("Only uniform integer frame-delay sampling is supported.")
        self._num_delayed_frames = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.history_skip_frames = max(cfg.params.get("history_skip_frames", 1), 1)
        self.num_output_frames = max(cfg.params.get("num_output_frames", 1), 1)
        output_shape = _camera_output_tensor(self.sensor, self.data_type).shape
        if len(output_shape) != 5 or output_shape[-1] != 1:
            raise ValueError(f"Expected (N, history, H, W, 1) sensor history, received {output_shape}")
        self.sensor_history_length = output_shape[1]
        self.frame_offset = torch.flip(
            torch.arange(0, self.num_output_frames * self.history_skip_frames, self.history_skip_frames, device=env.device),
            dims=(0,),
        )
        self.quantize_uint8 = cfg.params.get("quantize_uint8", False)
        self.check_delay_bounds()

    def check_delay_bounds(self) -> None:
        frames_needed = (self.num_output_frames - 1) * self.history_skip_frames + 1
        required = frames_needed + self.delayed_frame_ranges[1]
        if required > self.sensor_history_length:
            raise ValueError(
                f"Depth history length {self.sensor_history_length} is insufficient: {required} frames are required "
                f"for {self.num_output_frames} outputs, skip {self.history_skip_frames}, delay {self.delayed_frame_ranges}."
            )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Sample inclusive integer frame delays independently for each resetting environment."""
        if env_ids is None:
            env_ids = slice(None)
        min_delay, max_delay = self.delayed_frame_ranges
        self._num_delayed_frames[env_ids] = torch.randint(
            low=min_delay,
            high=max_delay + 1,
            size=self._num_delayed_frames[env_ids].shape,
            device=self._num_delayed_frames.device,
        )

    def __call__(
        self,
        env: ManagerBasedEnv,
        data_type: str,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera"),
        history_skip_frames: int = 0,
        num_output_frames: int = 0,
        delayed_frame_ranges: tuple[int, int] = (0, 0),
        delayed_frame_distribution: Literal["uniform", "log_uniform"] = "uniform",
        quantize_uint8: bool = False,
        debug_vis: bool = False,
        scale_up_vis: int = 5,
    ) -> torch.Tensor:
        images = _camera_output_tensor(self.sensor, self.data_type).squeeze(-1)
        frame_indices = (
            self.sensor_history_length - self.frame_offset.unsqueeze(0) - self._num_delayed_frames.unsqueeze(1) - 1
        ).long()
        if torch.any(frame_indices < 0) or torch.any(frame_indices >= self.sensor_history_length):
            raise RuntimeError("Delayed depth frame indices exceed the sensor history bounds.")
        batch_indices = torch.arange(images.shape[0], device=images.device).unsqueeze(1).expand_as(frame_indices)
        delayed_frames = images[batch_indices, frame_indices]
        if debug_vis:
            canvas = delayed_frames.permute(1, 2, 0, 3).flatten(0, 1).flatten(1, 2)
            _debug_visualize_image(canvas, scale_up_vis)
        if self.quantize_uint8:
            delayed_frames = quantize_normalized_depth(delayed_frames)
        return delayed_frames

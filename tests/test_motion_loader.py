import json
import math
import sys
import tempfile
import torch
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

# Load just the AMP package without registering Isaac Lab environments.
amp = ModuleType("amp")
amp.__path__ = [str(Path(__file__).resolve().parents[1] / "source/rl_training/rl_training/rsl_rl")]
with patch.dict(sys.modules, {"amp": amp}):
    from amp.datasets.motion_loader import Dataset_Loader
    from amp.utils import quaternion_slerp


class MotionLoaderTest(unittest.TestCase):
    def load_clip(self, angles):
        frames = []
        for i, angle in enumerate(angles):
            frame = [0.0] * Dataset_Loader.HAND_AND_FOOT_POS_END_IDX
            frame[0] = float(i)
            frame[3:7] = [0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]
            frame[-1] = 10.0 * i
            frames.append(frame)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.json"
            path.write_text(json.dumps({"Frames": frames, "fps": 2, "MotionWeight": 1.0}))
            return Dataset_Loader(device="cpu", time_between_frames=0.5, motion_files=[str(path)])

    def test_frame_times_include_both_endpoints(self):
        loader = self.load_clip([0.0, 0.0, 0.0])
        times = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
        frames = loader.get_full_frame_at_time_batch(torch.zeros_like(times, dtype=torch.long), times)
        torch.testing.assert_close(frames[:, 0], times * 2)
        torch.testing.assert_close(frames[:, -1], times * 20)

    def test_single_frame(self):
        loader = self.load_clip([0.0])
        frames = loader.get_full_frame_at_time_batch(torch.tensor([0]), torch.tensor([0.0]))
        torch.testing.assert_close(frames, loader.trajectories_full[0])

    def test_interpolated_rotations_preserve_singleton_batch_axes(self):
        start = torch.tensor([0., 0., 0., 1.]).repeat(2, 1, 3, 1)
        end = torch.tensor([0., 0., 1., 0.]).repeat(2, 1, 3, 1)
        fraction = torch.tensor([0., 0.5, 1.]).reshape(1, 1, 3, 1).repeat(2, 1, 1, 1)
        end[1] = start[1]

        result = quaternion_slerp(start, end, fraction)

        self.assertEqual(result.shape, start.shape)
        torch.testing.assert_close(result[0, 0, 0], start[0, 0, 0])
        torch.testing.assert_close(result[0, 0, 2], end[0, 0, 2])
        torch.testing.assert_close(result[1], start[1])
        expected = torch.tensor([0., 0., math.sqrt(0.5), math.sqrt(0.5)])
        torch.testing.assert_close(result[0, 0, 1], expected)

    def test_interpolated_rotation(self):
        loader = self.load_clip([0.0, math.pi])
        frames = loader.get_full_frame_at_time_batch(torch.tensor([0]), torch.tensor([0.25]))
        expected = torch.tensor([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
        torch.testing.assert_close(frames[0, 3:7], expected)

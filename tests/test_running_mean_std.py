import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

# Import the AMP utilities without registering Isaac Lab environments.
amp = ModuleType("amp")
amp.__path__ = [str(Path(__file__).resolve().parents[1] / "source/rl_training/rl_training/rsl_rl")]
with patch.dict(sys.modules, {"amp": amp}):
    from amp.utils import Normalizer, RunningMeanStd


class RunningMeanStdTest(unittest.TestCase):
    def test_default_scalar_shape(self):
        stats = RunningMeanStd(device="cpu")
        stats.update(torch.tensor([1.0, 3.0]))
        self.assertEqual(stats.mean.shape, ())
        self.assertEqual(stats.mean.item(), 2.0)
        self.assertEqual(stats.var.item(), 2.0)

    def test_tensor_features_wrap_the_window(self):
        stats = RunningMeanStd(device="cpu", shape=(2, 3), window_size=2)
        grid = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        for offset in (100, 0, 4):
            stats.update(torch.stack([grid + offset, grid + offset + 2]))
        torch.testing.assert_close(stats.mean, grid + 3)
        # Sample variance of each batch is 2, variance of the two means is 4.
        torch.testing.assert_close(stats.var, torch.full_like(grid, 6))

    def test_single_observation_does_not_poison_later_updates(self):
        stats = Normalizer(2, device="cpu")
        sample = torch.tensor([[1.0, 3.0]])
        stats.update(sample)
        torch.testing.assert_close(stats.normalize(sample), torch.zeros_like(sample))
        stats.update(sample + 2)
        torch.testing.assert_close(stats.var, torch.ones(2, dtype=torch.float64))

    def test_empty_batch_does_not_evict_an_update(self):
        stats = Normalizer(2, device="cpu", window_size=1)
        stats.update(torch.tensor([[1.0, 3.0], [3.0, 5.0]]))
        stats.update(torch.empty(0, 2))
        self.assertEqual(stats.total_updates, 1)
        self.assertEqual(stats.mean.tolist(), [2.0, 4.0])
        self.assertEqual(stats.var.tolist(), [2.0, 2.0])

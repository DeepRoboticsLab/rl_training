import argparse
import unittest
from types import SimpleNamespace

from scripts.reinforcement_learning.rsl_rl.cli_args import add_rsl_rl_args, update_rsl_rl_cfg


class RunOverridesTest(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_rsl_rl_args(self.parser)
        self.cfg = SimpleNamespace(experiment_name="preset", resume=True, logger="tensorboard")

    def test_omitted_flags_preserve_configured_run(self):
        updated = update_rsl_rl_cfg(self.cfg, self.parser.parse_args([]))
        self.assertTrue(updated.resume)
        self.assertEqual(updated.experiment_name, "preset")

    def test_explicit_flags_select_the_experiment_and_checkpoint(self):
        self.cfg.resume = False
        args = self.parser.parse_args([
            "--experiment_name", "alternate", "--resume", "--load_run", "previous",
            "--checkpoint", "model_50.pt", "--run_name", "continued",
        ])
        updated = update_rsl_rl_cfg(self.cfg, args)
        self.assertEqual(updated.experiment_name, "alternate")
        self.assertTrue(updated.resume)
        self.assertEqual(updated.load_run, "previous")
        self.assertEqual(updated.load_checkpoint, "model_50.pt")
        self.assertEqual(updated.run_name, "continued")

    def test_run_suffix_does_not_enable_resume_or_rename_experiment(self):
        self.cfg.resume = False
        updated = update_rsl_rl_cfg(self.cfg, self.parser.parse_args(["--run_name", "demo"]))
        self.assertFalse(updated.resume)
        self.assertEqual(updated.experiment_name, "preset")
        self.assertEqual(updated.run_name, "demo")


if __name__ == "__main__":
    unittest.main()

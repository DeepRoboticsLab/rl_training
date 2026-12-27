"""Compare Isaac Lab's tagged YAML without importing the referenced classes."""

import tempfile
import unittest
from pathlib import Path

from scripts.tools.compare_runs import _load_yaml


class TestTaggedArguments(unittest.TestCase):
    def test_nested_arguments_are_ready_before_formatting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.yaml"
            for tag in ("apply", "new"):
                with self.subTest(tag=tag):
                    path.write_text(
                        f"schedule: !!python/object/{tag}:example.Schedule\n"
                        "- [10, 20]\n"
                        "- {options: {steps: [1, 2]}}\n",
                        encoding="utf-8",
                    )
                    self.assertEqual(
                        _load_yaml(path)["schedule"],
                        "example.Schedule([10, 20], {'options': {'steps': [1, 2]}})",
                    )

    def test_scalar_arguments_still_compare_as_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "env.yaml"
            path.write_text("axis: !!python/object/apply:builtins.slice [0, 4, 2]\n", encoding="utf-8")
            self.assertEqual(_load_yaml(path)["axis"], "builtins.slice(0, 4, 2)")

import unittest

from scripts.tools.compare_runs import _flatten


class CompareRunsTest(unittest.TestCase):
    def test_empty_settings_are_not_missing(self):
        flat = _flatten({"rewards": {"params": {"group_a_body_names": []}}, "events": {}})
        self.assertEqual(flat, {"rewards.params.group_a_body_names": [], "events": {}})
        self.assertNotEqual(flat, _flatten({"rewards": {"params": {}}}))
        self.assertNotEqual(_flatten({"events": []}), _flatten({"events": {}}))

    def test_sequence_indices_and_scalar_values_are_preserved(self):
        flat = _flatten({"groups": [(), {"names": []}, ["leg"]], "enabled": False})
        self.assertEqual(flat, {"groups[0]": (), "groups[1].names": [], "groups[2][0]": "leg", "enabled": False})
        self.assertEqual(_flatten({}), {})

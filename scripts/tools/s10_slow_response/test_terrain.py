"""Synthetic steps and 100 mm wide rails. This is not a robot acceptance test."""
import os
import unittest

import numpy as np
import model_io as m
import trial_runner as tr
import terrain


class TestGeometry(unittest.TestCase):
    def test_size(self):
        xml = '<worldbody></worldbody>'
        self.assertEqual(terrain.box(xml, 1., 0, 'rail'), xml)
        self.assertIn('size="0.05 4 0.005"', terrain.box(xml, 1., 10, 'rail'))
        self.assertIn('size="8.0 4 0.005"', terrain.box(xml, 1., 10, 'step'))
        for kind, h in [('unknown', 5), ('rail', -1), ('rail', 500)]:
            with self.assertRaises(ValueError):
                terrain.box(xml, 1., h, kind)


@unittest.skipUnless(os.environ.get("S10_SOURCE"), "set S10_SOURCE for model tests")
class TestContacts(unittest.TestCase):
    def test_transfer_and_fallback(self):
        root = os.environ["S10_SOURCE"]
        xml, meshes = m.source(root)
        start = m.prepare(m.compile_model(xml, meshes), m.policy(root))
        old = start.data.qpos.copy()
        restored = terrain.rebuild(start, m.compile_model(xml, meshes), 0)
        a = tr.replay(start, [.05, 0., 0.], 'candidate', 90, 25)
        b = tr.replay(restored, [.05, 0., 0.], 'candidate', 90, 25)
        np.testing.assert_array_equal(a.values, b.values)
        row = terrain.one(xml, meshes, start, .50, 6, 'step', 5)
        self.assertTrue(row['same_torque'] and row['same_trajectory'])
        self.assertEqual(row['candidate']['mode'], 'stock:outside-scope')
        self.assertTrue(row['candidate']['touch_ms'] > 0)
        self.assertTrue(row['candidate']['crossed'])
        np.testing.assert_array_equal(old, start.data.qpos)

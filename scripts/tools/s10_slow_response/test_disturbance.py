import os
import unittest

import numpy as np

import disturbance as ds
import model_io as m
import trial_runner as tr


class TestDelay(unittest.TestCase):
    def test_fractional_hold(self):
        tick = ds.Delay("A", 7)
        self.assertEqual(tick.step("B"), (("A", 2), ("A", 3)))
        self.assertEqual(tick.step("C"), (("A", 2), ("B", 3)))
        self.assertEqual(tick.step("D"), (("B", 2), ("C", 3)))
        self.assertEqual(ds.Delay("Z", 0).step("A"), (("A", 5),))
        self.assertEqual(ds.Delay("Z", 5).step("A"), (("Z", 5),))
        with self.assertRaises(ValueError):
            ds.Delay("Z", -1)


@unittest.skipUnless(os.getenv("S10_SOURCE"), "set S10_SOURCE to the local SDK directory")
class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ["S10_SOURCE"]
        cls.start = m.prepare(m.model(root), m.policy(root))

    def test_zero_delay_identical(self):
        command = np.array([0., .05, 0.])
        for mode in ("baseline", "candidate"):
            a = tr.replay(self.start, command, mode, 140, 30)
            b = ds.simulate(self.start, command, mode, ds.SCENARIOS[0], 713, 140, 30)
            for lhs, rhs in ((a.values, b.values), (a.loads.torque, b.loads.torque),
                             (a.loads.speed, b.loads.speed)):
                np.testing.assert_array_equal(lhs, rhs)

    def test_repeatable_and_isolated(self):
        base = self.start.model
        before = base.body_mass.copy()
        heavier = ds.loaded(base, -1)
        np.testing.assert_array_equal(base.body_mass, before)
        self.assertAlmostEqual(heavier.body_mass.sum() - before.sum(), .8)
        args = self.start, np.array([0., 0., .05]), "candidate", ds.NOISY
        a, b, c = [ds.simulate(*args, seed, 15, 4).values for seed in (7, 7, 8)]
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))


if __name__ == "__main__":
    unittest.main()

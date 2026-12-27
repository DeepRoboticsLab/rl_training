"""Run with python -m unittest -v test_low_speed (NumPy is the only dependency)."""
import unittest

import numpy as np

from low_speed import Offsets, Profile, sample


class TestProfile(unittest.TestCase):
    def setUp(self):
        self.q = np.array([0., -.35, .7, 0.]*2 + [0., .35, -.7, 0.]*2)
        self.dq = np.zeros(16)
        self.pd = (self.q.copy(), self.dq.copy(),
                   np.tile([80., 80., 80., 0.], 4), np.tile([2., 2., 2., .8], 4))

    def profile(self, v=(0., .05, 0.), dt=5):
        return Profile(v, self.q, self.dq, self.pd, Offsets(), dt)

    def step(self, profile, active=True):
        return profile.step(self.q, self.dq, np.zeros(3), active)

    def test_turn_calibration_is_local_to_positive_yaw(self):
        command = np.array([0., 0., .05])
        p = self.profile(command)
        self.assertFalse(p.rolling)
        self.assertAlmostEqual(p.trim - p.offsets.trim, .003)
        self.assertAlmostEqual(p.kd[3], .520622)
        self.assertAlmostEqual(p.ramp, .628427)
        for i in range(22):
            self.step(p, i < 20)
        np.testing.assert_array_equal(p.drive, [0., 0., .05])
        np.testing.assert_array_equal(command, p.drive)
        for v in ([0., 0., -.05], [0., .05, 0.], [0., -.05, 0.], [.05, 0., 0.]):
            other = self.profile(v)
            self.assertEqual(other.trim, other.offsets.trim)
            self.assertEqual(other.kd[3], .8)

    def test_reject_other_regimes(self):
        for v in ([0.]*3, [.02, .05, 0.], [.5, 0., 0.], [np.nan, 0., 0.], [0.]):
            with self.subTest(v=v), self.assertRaises(ValueError):
                self.profile(v)
        with self.assertRaises(ValueError):
            self.profile(dt=0)

    def test_finite_and_timed(self):
        for i in range(3):
            for sign in (-1., 1.):
                for dt in (5, 10, 20):
                    p = self.profile(np.eye(3)[i]*sign*.05, dt)
                    for k in range(1000//dt):
                        target = self.step(p, k < 500//dt)
                        for a in target:
                            self.assertEqual(a.shape, (16,))
                            self.assertTrue(np.all(np.isfinite(a)))
                        self.assertTrue(np.all(target[2][3::4] == 0.))
                    self.assertAlmostEqual(p.stop, .5)
                    self.assertEqual(p.elapsed, 1000)

    def test_rolling_has_no_leg_oscillation(self):
        for sign in (-1., 1.):
            p = self.profile([.05*sign, 0., 0.])
            for _ in range(100):
                a = self.step(p)
            b = self.step(p)
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_allclose(b[1][3::4], -.05*sign/.081, atol=1.e-12)
            for _ in range(45):
                hold = self.step(p, False)
            np.testing.assert_allclose(hold[1], 0., atol=1.e-12)

    def test_no_future_command_and_latched_stop(self):
        a, b = self.profile(), self.profile()
        original = self.q.copy()
        for _ in range(37):
            np.testing.assert_array_equal(self.step(a), self.step(b))
        self.step(a, False)
        with self.assertRaises(ValueError):
            self.step(a, True)
        np.testing.assert_array_equal(original, self.q)

    def test_invalid_sample_is_not_used(self):
        p = self.profile()
        with self.assertRaises(ValueError):
            p.step(self.q, self.dq, [0., 0., float("inf")])
        self.assertEqual(p.elapsed, 0)
        with self.assertRaises(ValueError):
            sample(np.zeros(16), self.dq, self.pd)
        for observations in ([(0., 0., 1.)]*24, [(0., .05, .2)]*25,
                             [(0., np.nan, 1.)]*25):
            with self.assertRaises(ValueError):
                Offsets.from_samples(observations)

    def test_stationary_deadband_and_bounds(self):
        offsets = Offsets.from_samples([(.0004, .024, 1.)]*25)
        self.assertAlmostEqual(offsets.forward, 0.)
        self.assertAlmostEqual(offsets.cross, 0.)
        self.assertAlmostEqual(offsets.trim, -.004)
        high = Offsets.from_samples([(.021, .054, 1.)]*25)
        self.assertAlmostEqual(high.forward, 1.25*.013)
        self.assertAlmostEqual(high.cross, .85*.01)

    def test_no_motion_requests_after_coast(self):
        # A short pulse can end before reaching full step width. The active
        # placement ramp and the yaw servo must both latch to a static hold.
        for axis in (1, 2):
            for sign in (1., -1.):
                for dt in (5, 10, 20):
                    for ms in (20, 340, 1560):
                        with self.subTest(axis=axis, sign=sign, dt=dt, ms=ms):
                            p = self.profile(np.eye(3)[axis]*.05*sign, dt)
                            for _ in range(ms//dt):
                                self.step(p)
                            for _ in range(700//dt):
                                steady = self.step(p, False)
                            for _ in range(600//dt):
                                value = p.step(self.q, self.dq, [0., 0., .03], False)
                                # The constant yaw bias is deliberate.
                                if np.max(abs(value[1])) > 1.e-12:
                                    self.fail("nonzero velocity after stop")
                                if not np.array_equal(value[0], steady[0]):
                                    self.fail("placement still changing after stop")

    def test_direction_selects_independent_gains(self):
        y = self.profile((0., .05, 0.))
        right = self.profile((0., -.05, 0.))
        turn = self.profile((0., 0., -.05))
        for p, kp, kd in ((y, 112., 4.037522), (right, 96.58464, 3.967406),
                          (turn, 92.862522, 3.967406)):
            _, _, stiffness, damping = self.step(p)
            np.testing.assert_array_equal(stiffness, np.tile([kp]*3 + [0.], 4))
            np.testing.assert_array_equal(damping, np.tile([kd]*3 + [.8], 4))
        other = self.profile()
        control = self.profile()
        for _ in range(51):
            self.step(right)
            self.step(turn)
            np.testing.assert_array_equal(self.step(other), self.step(control))


if __name__ == "__main__":
    unittest.main()

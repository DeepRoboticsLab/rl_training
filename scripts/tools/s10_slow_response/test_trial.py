"""Actor features, paired metrics and offline regressions.

Run the SDK-dependent tests with S10_SOURCE pointing at src/S10_sdk_deploy.
"""
import os
import unittest

import numpy as np

import model_io as m
import trial_runner as tr


class TestLayout(unittest.TestCase):
    def test_policy_layout(self):
        pos = np.arange(16, dtype=float)
        history = np.arange(16, dtype=np.float32) - 23
        x = m.observe([1., 2., 3.], [1., 0., 0., 0.], [.05, 0., 0.], pos, pos+40., history)
        self.assertEqual((x.shape, x.dtype), ((1, 57), np.float32))
        np.testing.assert_allclose(x[0, :9], [.25, .5, .75, 0., 0., -1., .05, 0., 0.])
        np.testing.assert_array_equal(x[0, 21:25], 0.)
        np.testing.assert_array_equal(x[0, 41:], history)
        np.testing.assert_allclose(x[0, 37:41], np.array([43., 47., 51., 55.])*.05)
        target, vel, kp, kd = m.decode(np.arange(16, dtype=np.float32), 250)
        np.testing.assert_array_equal(vel[3::4], [60, 65, 70, 75])
        np.testing.assert_array_equal(target[3::4], 0.)
        np.testing.assert_allclose(target[4:7], [-.05+3*.125, -.35+4*.25, .65+5*.25])
        np.testing.assert_array_equal(kp[:4], [80, 80, 80, 0])
        np.testing.assert_allclose(kd[:4], [2., 2., 2., .8])

    def test_wrap_and_body_transform(self):
        a = np.zeros((2, 13))
        a[:, 6] = [np.pi-.1, -np.pi+.1]
        a[1, 0] = 1.
        a[1, 1] = -1.
        _, delta, body = tr.segment(a)
        self.assertAlmostEqual(delta[-1, 2], .2)
        np.testing.assert_allclose(body, [1., 0., .2], atol=1.e-10)

    def test_eligibility(self):
        for command in ([0., 0., 0.], [.1, 0., 0.], [.03, .03, 0.], [0., 0., .01]):
            self.assertFalse(tr.eligible(command))
        for command in np.eye(3)*m.ENCODER*.05:
            self.assertTrue(tr.eligible(command))


@unittest.skipUnless(os.environ.get("S10_SOURCE"), "set S10_SOURCE for model tests")
class TestPaired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ["S10_SOURCE"]
        cls.start = m.prepare(m.model(root), m.policy(root))

    def test_fallback_is_the_reference(self):
        for x in ([.25, 0., 0.], [.04, .04, 0.], [0., 0., 0.]):
            a = tr.replay(self.start, x, "baseline", 40, 10)
            b = tr.replay(self.start, x, "candidate", 40, 10)
            np.testing.assert_array_equal(a.values, b.values)
            np.testing.assert_array_equal(a.loads.torque, b.loads.torque)

    def test_long_forward_load(self):
        # A ten-second pulse missed a sustained front hip load increase.
        v = np.array([.05, 0., 0.])
        def load(method):
            run = tr.replay(self.start, v, method, 3000, 100)
            return tr.report(run, v, 3000)
        before, after = load('baseline'), load('candidate')
        self.assertGreater(after['min_window'], .04)
        self.assertLess(after['yaw_error_deg'], 1.)
        self.assertLess(after['stop_distance'], .02)
        rise = np.array(after['joint_rms']) - np.array(before['joint_rms'])
        self.assertLess(np.max(rise), .01)

    def test_three_isolated_commands(self):
        before = self.start.data.qpos.copy()
        self.assertIsNotNone(self.start.offsets)
        for x in np.eye(3)*.05:
            with self.subTest(drive=x):
                run = tr.replay(self.start, x, "candidate", 300, 100)
                result = tr.report(run, x, 300)
                self.assertTrue(result["direction"])
                self.assertGreater(result["min_window"], 0.)
                self.assertLess(result["stop_distance"], .03)
                self.assertLess(result["yaw_error_deg"], 5.)
                self.assertLess(result["peak_tilt_deg"], 10.)
                self.assertLess(result["peak"], 25.)
        np.testing.assert_array_equal(before, self.start.data.qpos)


if __name__ == "__main__":
    unittest.main()

"""Offline sensitivity check, using the same nominal evaluator for both runs.

Inject noise only into the measured quantities available to the outer loop.
Delay the entire reference packet, including the gains. There is no noise on
the inner 1 kHz PD state. No packet loss, clock drift or hardware is modelled.
"""
import argparse
from collections import deque
import copy
from dataclasses import asdict, dataclass
import json

import mujoco as mj
import numpy as np

from low_speed import Profile
import model_io as m
import trial_runner as tr

TICK = 5


@dataclass(frozen=True)
class Scenario:
    name: str
    delay_ms: int = 0
    angle_sd: float = 0.
    velocity_sd: float = 0.
    gyro_sd: float = 0.
    yaw_bias: float = 0.
    load_direction: int = 0


NOISY = Scenario("noisy", 5, .001, .02, .005, .002)
SCENARIOS = (
    Scenario("control"), Scenario("delay2", 2), Scenario("delay5", 5),
    Scenario("delay10", 10), Scenario("delay20", 20),
    Scenario("sensors", 0, .001, .02, .005, .002), NOISY,
    Scenario("front", 5, .001, .02, .005, .002, 1),
    Scenario("rear", 5, .001, .02, .005, .002, -1),
    Scenario("stress", 20, .003, .06, .015, -.008, -1),
)


class Delay:
    """Commands produced on 5 ms boundaries and delivered on 1 ms boundaries."""

    def __init__(self, old, delay_ms):
        if not isinstance(delay_ms, int) or delay_ms < 0:
            raise ValueError("delay must be a nonnegative integer")
        ticks, self.extra = divmod(delay_ms, TICK)
        self.queue = deque([old]*ticks)
        self.previous = old

    def step(self, request):
        self.queue.append(request)
        before, self.previous = self.previous, self.queue.popleft()
        if not self.extra:
            return ((self.previous, TICK),)
        return (before, self.extra), (self.previous, TICK-self.extra)


def loaded(base, sign):
    """Synthetic perturbation to mass, inertia, COM and contact friction together."""
    if sign not in (-1, 1):
        raise ValueError("use -1 for rear or 1 for front")
    model = copy.copy(base)
    b = model.body("base_link").id
    keep = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    model.body_mass[b] += .8
    model.body_inertia[b] *= 1.055
    model.body_ipos[b, :2] += [.012*sign, -.006*sign]
    model.geom_friction[keep, 0] = .74
    mj.mj_setConst(model, mj.MjData(model))
    return model


def simulate(start, drive, mode, case, seed, n=300, tail=100):
    if mode not in ("baseline", "candidate") or not tr.eligible(drive):
        raise ValueError("expected a supported axis and comparison mode")
    d = copy.copy(start.data)
    h = start.history.copy()
    packet = m.decode(h, start.frames-1)
    line = Delay(packet, case.delay_ms)
    frames = n+tail
    repeat = m.FRAME//TICK
    errors = np.random.default_rng(seed).standard_normal((frames*repeat, 35))
    errors[:, :16] *= case.angle_sd
    errors[:, 16:32] *= case.velocity_sd
    errors[:, 32:] *= case.gyro_sd
    errors[:, -1] += case.yaw_bias
    trace = tr.LoadTrace(frames)
    x = np.empty((frames+1, 13))
    x[0] = m.snapshot(d)
    control = None
    for k, delta in enumerate(errors):
        j, sub = divmod(k, repeat)
        q = d.qpos[7:] + delta[:16]
        dq = d.qvel[6:] + delta[16:32]
        gyro = d.sensordata[7:10] + delta[32:]
        if mode == "baseline":
            if sub == 0:
                obs = m.observe(gyro, d.sensordata[:4], drive if j < n else m.ZERO, q, dq, h)
                h = start.net.run(["actions"], {"obs": obs})[0][0]
                packet = m.decode(h, j+start.frames)
        else:
            if control is None:
                if start.offsets is None:
                    raise ValueError("invalid calibration")
                control = Profile(drive, q, dq, packet, start.offsets, TICK)
            packet = control.step(q, dq, gyro, active=j < n)
        for held, ms in line.step(packet):
            m.integrate(start.model, d, held, ms, trace)
        if sub == repeat-1:
            x[j+1] = m.snapshot(d)
            if (not np.isfinite(x[j+1]).all() or d.qpos[2] < .15 or
                    np.max(np.abs(x[j+1, 4:6])) > .8 or
                    abs(d.time-start.data.time - (j+1)*.02) > 1.e-6):
                raise RuntimeError(f"invalid state or fall at frame {j+1}")
    return tr.Replay(x, trace, mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", required=True)
    p.add_argument("--axis", type=int, choices=(0, 1, 2), help="0 x, 1 y, 2 yaw")
    p.add_argument("--seed", type=int, default=27411)
    args = p.parse_args()
    base = m.model(args.sdk)
    actor = m.policy(args.sdk)
    seeds = {}
    rows = []
    for case in SCENARIOS:
        sign = case.load_direction
        if sign not in seeds:
            seeds[sign] = m.prepare(loaded(base, sign) if sign else base, actor)
        start = seeds[sign]
        for i in (range(3) if args.axis is None else [args.axis]):
            for raw in (False, True):
                cmd = np.eye(3)[i]*.05*(m.ENCODER if raw else 1.)
                row = dict(axis=i, raw=raw, scenario=case.name, seed=args.seed+i,
                           target=cmd[i].item())
                for mode in ("baseline", "candidate"):
                    try:
                        replay = simulate(start, cmd, mode, case, args.seed+i)
                        if case.name == "control":
                            normal = tr.replay(start, cmd, mode)
                            np.testing.assert_array_equal(replay.values, normal.values)
                            np.testing.assert_array_equal(replay.loads.torque, normal.loads.torque)
                        row[mode] = tr.report(replay, cmd, 300)
                    except (ValueError, RuntimeError) as exc:
                        row[mode] = dict(error=str(exc))
                rows.append(row)
    print(json.dumps(dict(sdk=m.REV, joint_order=m.JOINTS, seconds=6, stop_seconds=2,
                          scenarios=[asdict(c) for c in SCENARIOS], rows=rows),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

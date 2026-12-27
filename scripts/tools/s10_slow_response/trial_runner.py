"""CPU-only paired S10 comparison. Reads local model assets and writes stdout."""
import argparse
import copy
from dataclasses import dataclass
import json
import sys

import mujoco as mj
import numpy as np
import onnxruntime as ort

from low_speed import Profile, vector
from model_io import (ENCODER, FRAME, JOINTS, REV, ZERO, decode, infer, integrate,
                      model, policy, prepare, snapshot)


class LoadTrace:
    """Record simulated actuator effort at the integrator rate, not the policy rate."""

    def __init__(self, frames):
        self.torque = np.empty((frames*FRAME, 16))
        self.speed = np.empty_like(self.torque)
        self.index = 0

    def before(self, data):
        self.speed[self.index] = data.qvel[6:]

    def after(self, data):
        self.torque[self.index] = data.actuator_force
        self.index += 1

    def stats(self, lo, hi):
        section = slice(lo*FRAME, hi*FRAME)
        tau = self.torque[section]
        if hi*FRAME > self.index or not np.isfinite(tau).all():
            raise ValueError("measurement missing")
        ms = np.mean(np.square(tau), axis=0)
        peak = np.max(np.abs(tau), axis=0)
        mechanical = np.mean(np.abs(tau*self.speed[section]), axis=0)
        return dict(effort=float(ms.sum()), max_rms=float(np.sqrt(ms.max())),
                    peak=float(peak.max()), mechanical=float(mechanical.sum()),
                    joint_rms=np.sqrt(ms).tolist(), joint_peak=peak.tolist(),
                    joint_abs_power=mechanical.tolist())


@dataclass
class Replay:
    values: np.ndarray
    loads: LoadTrace
    mode: str


def eligible(drive):
    """A narrow study of isolated low commands, including both input conventions."""
    return np.count_nonzero(drive) == 1 and .02 <= np.max(np.abs(drive)) <= .08


def replay(start, drive, method, n=300, tail=100, tick_ms=5, *, trace_factory=None):
    """Run one isolated pulse from the same settled state, then remove the command."""
    drive = vector(drive, 3)
    if method not in ("baseline", "candidate") or min(n, tail) <= 0:
        raise ValueError("expected baseline or candidate with nonempty run and stop phases")
    d = copy.copy(start.data)
    h = start.history.copy()
    profile = None
    mode = "baseline"
    if method == "candidate":
        if not eligible(drive):
            mode = "stock:outside-scope"
        elif start.offsets is None:
            mode = "stock:invalid-calibration"
        else:
            mode = "rolling" if drive[0] else "stepping"
            profile = Profile(drive, d.qpos[7:], d.qvel[6:], decode(h, start.frames-1),
                              start.offsets, tick_ms)
    values = np.empty((n+tail+1, 13))
    values[0] = snapshot(d)
    trace = (trace_factory or LoadTrace)(n+tail)
    for j in range(n+tail):
        if profile is None:
            h = infer(start.net, d, drive if j < n else ZERO, h)
            integrate(start.model, d, decode(h, j+start.frames), FRAME, trace)
        else:
            for _ in range(0, FRAME, tick_ms):
                pd = profile.step(d.qpos[7:], d.qvel[6:], d.sensordata[7:10], active=j < n)
                integrate(start.model, d, pd, tick_ms, trace)
        values[j+1] = snapshot(d)
        if (not np.isfinite(values[j+1]).all() or d.qpos[2] < .15 or
                np.max(np.abs(values[j+1, 4:6])) > .8 or
                abs(d.time-start.data.time - (j+1)*.02) > 1.e-6):
            raise RuntimeError(f"{mode} invalid state or fall at frame {j+1}")
    return Replay(values, trace, mode)


def segment(values):
    time = values[:, 0] - values[0, 0]
    yaw = np.unwrap(values[:, 6])
    position = values[:, 1:3] - values[0, 1:3]
    c, s = np.cos(yaw[0]), np.sin(yaw[0])
    x, y = position.T
    local = np.column_stack((x*c + y*s, y*c - x*s, yaw-yaw[0]))
    dx, dy = np.diff(position, axis=0).T
    heading = .5*(yaw[1:] + yaw[:-1])
    c, s = np.cos(heading), np.sin(heading)
    body = np.array([sum(dx*c + dy*s), sum(dy*c - dx*s), yaw[-1]-yaw[0]])
    return time, local, body/time[-1]


def report(run, drive, n):
    a = run.values
    time, local, body = segment(a[:n+1])
    _, coast, _ = segment(a[n:])
    direction = None
    min_window = None
    if np.count_nonzero(drive) == 1:
        i = int(np.argmax(np.abs(drive)))
        sign = float(np.sign(drive[i]))
        direction = bool(sign*body[i] > 0.)
        if n >= 75:
            windows = (local[75:, i] - local[50:-25, i])/.5
            min_window = float(np.min(sign*windows))
    tilt = a[:n+1, 4:6]
    rates = a[:n+1, 10:12]
    return dict(mode=run.mode, direction=direction, min_window=min_window,
                delta=local[-1].tolist(), body_mean=body.tolist(),
                yaw_error_deg=float(np.rad2deg(abs(local[:, 2] - time*drive[2]).max())),
                peak_tilt_deg=float(np.rad2deg(np.abs(tilt).max())),
                rate_rms=float(np.sqrt(np.mean(np.sum(rates**2, axis=1)))),
                height_std=float(np.std(a[:n+1, 3])),
                stop_distance=float(np.max(np.linalg.norm(coast[:, :2], axis=1))),
                stop_yaw_deg=float(np.rad2deg(np.max(np.abs(coast[:, 2])))),
                stop_delta=coast[-1].tolist(),
                stopped=run.loads.stats(n, len(a)-1), **run.loads.stats(0, n))


def cases(start, raw, signed, n, tick):
    for i, label in enumerate(("x", "y", "yaw")):
        for sign in ((1, -1) if signed else (1,)):
            command = np.eye(3)[i]*.05*sign
            drive = command*ENCODER if raw else command
            row = {"axis": label, "input": command.tolist(), "policy_command": drive.tolist()}
            for name in ("baseline", "candidate"):
                run = replay(start, drive, name, n, 100, tick)
                row[name] = report(run, drive, n)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, help="path to src/S10_sdk_deploy")
    parser.add_argument("--raw", action="store_true", help="scale the three .05 inputs as SDK controls")
    parser.add_argument("--signed", action="store_true", help="include negative controls")
    parser.add_argument("--seconds", type=int, default=6, choices=range(1, 61), metavar="1..60")
    parser.add_argument("--tick", type=int, default=5, choices=[5, 10, 20], help="profile interval in ms")
    args = parser.parse_args()
    start = prepare(model(args.sdk), policy(args.sdk))
    rows = list(cases(start, args.raw, args.signed, args.seconds*50, args.tick))
    result = dict(sdk_deploy=REV, python=sys.version.split()[0], numpy=np.__version__,
                  mujoco=mj.__version__, onnxruntime=ort.__version__, joint_order=JOINTS,
                  raw=args.raw, seconds=args.seconds, tick_ms=args.tick, stop_seconds=2,
                  rows=rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

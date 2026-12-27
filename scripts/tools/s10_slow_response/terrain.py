"""Compare a synthetic step/rail after the same flat-ground warm-up.

No terrain data is provided to the controller. Positive-x trials only.
The 'crossed' flag is a local diagnostic and has no official threshold.
"""
import argparse
from functools import partial
import json

import mujoco as mj
import numpy as np

import model_io as m
import trial_runner as tr


GROUPS = ((.5, 6, 'step'), (1., 5, 'rail'), (.2, 9, 'rail'),
          (.05, 20, 'step'), (.05, 20, 'rail'))
HEIGHTS_MM = (0, 5, 12, 25, 40, 60, 80, 100, 120, 150)


class ContactTrace(tr.LoadTrace):
    def __init__(self, frames, *, obstacle, hind):
        super().__init__(frames)
        self.obstacle = obstacle
        self.hind = hind
        self.touch_ms = None
        self.contact_steps = 0
        self.rear = None

    def after(self, data):
        super().after(data)
        if self.obstacle >= 0 and data.ncon and np.any(data.contact.geom == self.obstacle):
            if self.touch_ms is None:
                self.touch_ms = self.index
            self.contact_steps += 1
        if self.index % m.FRAME == 0:
            # Cartesian positions in the last force evaluation of each frame.
            self.rear = float(min(data.xpos[self.hind, 0]))


def box(xml, edge, height, kind):
    if (kind not in ('step', 'rail') or not 0 <= height <= 150 or
            not np.isfinite(edge) or xml.count('</worldbody>') != 1):
        raise ValueError("invalid obstacle or model")
    if not height:
        return xml
    half = .05 if kind == 'rail' else 8.
    dz = height*.001
    geom = (f'<geom name="bench" type="box" size="{half} 4 {dz/2}" '
            f'pos="{edge+half} -2.5 {dz/2}" contype="1" conaffinity="1" '
            'condim="3" friction="1 .005 .0001" solref="0.005 1"/>')
    return xml.replace('</worldbody>', geom+'</worldbody>')


def rebuild(start, model, height):
    """Change only world geometry, without changing the standing transient."""
    sig = mj.mjtState.mjSTATE_INTEGRATION
    n = mj.mj_stateSize(start.model, sig)
    if mj.mj_stateSize(model, sig) != n:
        raise ValueError("state dimensions changed")
    state = np.empty(n)
    d = mj.MjData(model)
    mj.mj_getState(start.model, start.data, state, sig)
    mj.mj_setState(model, d, state, sig)
    mj.mj_forward(model, d)
    if height and np.any(d.contact.geom == model.geom('bench').id):
        raise ValueError("initial contact with new obstacle")
    # Refresh derived transforms but preserve the original integration state,
    # sensor sample latency and previous 50 Hz actor history.
    mj.mj_setState(model, d, state, sig)
    d.sensordata[:] = start.data.sensordata
    actual = np.empty_like(state)
    mj.mj_getState(model, d, actual, sig)
    if not np.array_equal(actual, state):
        raise RuntimeError("failed state transfer")
    return m.Start(model, start.net, d, start.history.copy(), start.offsets, start.frames)


def one(xml, meshes, flat, speed, seconds, kind, height):
    front = [flat.model.body(x+'_wheel').id for x in ['fl', 'fr']]
    edge = float(max(flat.data.xpos[front, 0])+.128)
    goal = edge+(.10 if kind == 'rail' else 0.)+.05
    model = m.compile_model(box(xml, edge, height, kind), meshes)
    start = rebuild(flat, model, height)
    hind = [model.body(x+'_wheel').id for x in ['hl', 'hr']]
    geom = model.geom('bench').id if height else -1
    factory = partial(ContactTrace, obstacle=geom, hind=hind)
    row = dict(height_mm=height, geometry=kind, speed=speed, seconds=seconds,
               stop_seconds=1, edge=edge, goal=goal)
    drive, n = np.array([speed, 0., 0.]), seconds*50
    runs = {}
    for method in ('baseline', 'candidate'):
        try:
            replay = tr.replay(start, drive, method, n, 50, trace_factory=factory)
        except (RuntimeError, ValueError) as err:
            row[method] = dict(error=str(err), crossed=False)
            continue
        runs[method] = replay
        trace = replay.loads
        result = tr.report(replay, drive, n)
        row[method] = dict(mode=replay.mode, touch_ms=trace.touch_ms,
                           contact_steps=trace.contact_steps, rear=trace.rear,
                           crossed=trace.rear > goal and bool(trace.contact_steps or not height),
                           forward=result['delta'][0], lateral=result['delta'][1],
                           tilt_deg=result['peak_tilt_deg'], peak=result['peak'])
    if len(runs) == 2:
        a, b = runs.values()
        row['same_trajectory'] = bool(np.array_equal(a.values, b.values))
        row['same_torque'] = bool(np.array_equal(a.loads.torque, b.loads.torque))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdk', required=True)
    p.add_argument('--group', type=int, choices=range(len(GROUPS)))
    args = p.parse_args()
    xml, meshes = m.source(args.sdk)
    flat = m.prepare(m.compile_model(xml, meshes), m.policy(args.sdk))
    cases = GROUPS if args.group is None else [GROUPS[args.group]]
    rows = [one(xml, meshes, flat, *g, h) for g in cases for h in HEIGHTS_MM]
    print(json.dumps(dict(sdk=m.REV, rows=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

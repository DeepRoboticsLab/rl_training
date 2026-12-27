"""Low-speed reference trajectories for an offline S10 simulation.

The inputs are 16 model coordinates (FL, FR, HL, HR; hipx, hipy, knee,
wheel), their velocities, body gyro and the previous PD request. No simulator
state, position tracker, ground contact oracle, ROS, transport or device I/O.
SI units. See the accompanying comparison for the scope of the tests.
"""
from dataclasses import dataclass
from math import acos, atan2, cos, exp, floor, pi, sin, sqrt

import numpy as np


LEGS = ((1, 1), (-1, 1), (1, -1), (-1, -1))  # side, front
RADIUS = .081
HALF_TRACK = .0574
HALF_BASE = .2277
OFFSET = .123791
WEIGHT = 18.987425 * 9.81
COAST = .12
FADE = .50


@dataclass(frozen=True)
class _Gait:
    """One fixed set per direction, chosen before replay (metres, seconds)."""

    period: float = .594992
    duty: float = .687806
    phase: float = .387812
    span: float = .065125
    width: float = .122885
    height: float = .426924
    lift: float = .008627
    lead: float = -.013036
    center: float = .020132
    lean: float = 0.
    pitch: float = 0.
    bias: float = 0.
    transfer: float = .924955
    kp: float = 96.58464
    kd: float = 3.967406


# The nominal model is laterally asymmetric. Mirroring the positive
# lateral fit failed a direction check, so keep a separate negative fit.
_RIGHT = _Gait()
_LEFT = _Gait(
    period=.630804, duty=.658967, phase=.476272, span=.065117,
    width=.118102, height=.433071, lift=.005946, lead=-.001999,
    center=.013572, lean=-.005313, pitch=.000579, bias=.04534,
    transfer=.876593, kp=112., kd=4.037522)
_TURN = _Gait(
    period=.546871, duty=.762493, phase=.416468, span=.059297,
    width=.123301, height=.432608, lift=.005834, lead=-.009413,
    center=.011233, lean=-.001219, pitch=-.000171, bias=.097609,
    transfer=.795, kp=92.862522, kd=3.967406)
_POSITIVE_TURN = _Gait(
    period=.555093, duty=.823044, phase=.45185, span=.059979,
    width=.124037, height=.431691, lift=.005027, lead=-.016722,
    center=-.001313, lean=-.002688, pitch=-.001019, bias=.080406,
    transfer=.816357, kp=92.569081, kd=4.36)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def smooth(u):
    u = clip(u, 0., 1.)
    return u * u * (3. - 2. * u)


def vector(value, size):
    v = np.asarray(value, dtype=float)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"expected {size} finite coordinates")
    return v


def _pose(side, front, y, height, dx):
    """Invert the virtual cylinder contact height, then the two equal links."""
    b = side * OFFSET
    depth = height - .082
    for _ in range(3):
        length = sqrt(max(0., y*y + depth*depth - b*b))
        a = atan2(b, length) - atan2(y, depth)
        depth = height - RADIUS*cos(a) - .0185*abs(sin(a))
    bend = front * acos(min(1., length/.36))
    if not dx:
        return a, -bend, 2*bend
    reach = .36*cos(bend)
    bend = front * acos(min(.9999, sqrt(reach*reach + dx*dx)/.36))
    return a, -bend + atan2(dx, reach), 2*bend


def _support(p, g):
    """Hand over the load smoothly between diagonal pairs during double support."""
    gap = g.duty - .5
    if p < gap:
        return 2*smooth(p/gap)
    if p < .5:
        return 2.
    if p < g.duty:
        return 2*(1. - smooth((p - .5)/gap))
    return 0.


def _moments(a, h, k, side, force):
    """Quasi-static hip, thigh, knee feedforward for the S10 model geometry."""
    sa, ca = sin(a), cos(a)
    xw = .18*(sin(h) + sin(h + k))
    yw = side*OFFSET*ca - sa*.18*(cos(h) + cos(h + k))
    # Blend the contact edge at small camber.
    yc = yw - RADIUS*sa + .0185*ca*clip(a*100., -1., 1.)
    m1, m2, m3, m4 = .6274, .8859, .6403, .588
    yh = .02352*side*ca
    yf = .09634*side*ca - .1297*cos(h)*sa
    yb = .0799*side*ca - (.18*cos(h) + .1563*cos(h+k))*sa
    yg = yw + .00169*side*ca
    g1 = 9.81*(m1*yh + m2*yf + m3*yb + m4*yg)
    g2 = 9.81*ca*(m2*.1297*sin(h) + m3*(.18*sin(h) + .1563*sin(h+k)) + m4*xw)
    g3 = 9.81*ca*sin(h+k)*(m3*.1563 + m4*.18)
    return force*yc - g1, g2 - force*ca*xw, g3 - force*ca*.18*sin(h+k)


def _effort(q, dq, previous):
    angle, speed, kp, kd = previous
    return kp*(angle-q) + kd*(speed-dq)


def sample(q, dq, previous):
    """Estimate fore-aft offset, lateral moment and load near static equilibrium.

    Eliminate longitudinal wheel traction between the hip and knee moment
    equations. A straight leg or a loss of support invalidates the estimate.
    """
    q, dq = vector(q, 16), vector(dq, 16)
    tau = _effort(q, dq, tuple(vector(x, 16) for x in previous))
    loads = []
    for i, (side, _) in enumerate(LEGS):
        j = 4*i
        a, h, k = q[j:j+3]
        _, hip, knee = _moments(a, h, k, side, 0.)
        w = cos(h+k)/max(.1, cos(h) + cos(h+k))
        arm = .18*cos(a)*(sin(h+k) - w*(sin(h) + sin(h+k)))
        if abs(arm) < .018:
            raise ValueError("insufficient support leverage")
        loads.append((knee - tau[j+2] - w*(hip-tau[j+1]) + (1.-w)*tau[j+3])/arm)
    total = sum(loads)
    if not .45*WEIGHT <= total <= 1.55*WEIGHT:
        raise ValueError("outside stationary calibration range")
    fore = HALF_BASE*(sum(loads[:2]) - sum(loads[2:]))/total - sum(tau[1::4])/total
    lateral = HALF_TRACK*(sum(loads[::2]) - sum(loads[1::2])) + sum(tau[::4])
    return fore, lateral/186.27, total/186.27


@dataclass(frozen=True)
class Offsets:
    forward: float = 0.
    cross: float = 0.
    fore_load: float = 0.
    side_load: float = .092029
    trim: float = -.004

    @classmethod
    def from_samples(cls, samples):
        readings = np.asarray(samples, dtype=float)
        if readings.shape != (25, 3) or not np.isfinite(readings).all():
            raise ValueError("need 25 valid samples at 50 Hz")
        x, moment, load = readings.mean(axis=0)
        if not .8 <= load <= 1.2:
            raise ValueError("outside tested load range")
        delta = clip(moment/load, -.006, .034) - .024
        x = clip(x, -.013, .013) if abs(x) >= .0008 else 0.
        return cls(1.25*x, .85*delta, .35*x/HALF_BASE,
                   clip(.092029 + 4.*delta, -.04, .14), -.004 - .23*delta)


def _estimate_y(q, dq, gyro, t, tau, g):
    """Infer body lateral velocity from roll and local leg kinematics.

    A loaded knee makes a better observer than a swinging leg. Fall back
    to scheduled support weights when all knees are too lightly loaded.
    """
    speeds, loads, schedule = [], [], []
    for i, (side, front) in enumerate(LEGS):
        j = i*4
        a, h, k = q[j:j+3]
        ad, hd, kd = dq[j:j+3]
        sa, ca = sin(a), cos(a)
        depth = .18*(cos(h) + cos(h+k))
        bottom = OFFSET*side*sa + depth*ca + (RADIUS*ca + .0185*abs(sa))
        distance = HALF_BASE*front + .18*(sin(h) + sin(h+k))
        vy = bottom*(ad - gyro[0]) - .18*sa*(sin(h)*hd + sin(h+k)*(hd+kd))
        speeds.append(vy - distance*gyro[2])
        phase = t/g.period + g.phase + (.5 if side != front else 0.)
        schedule.append(_support(phase % 1., g))
        arm = .18*ca*sin(h+k)
        gravity = _moments(a, h, k, side, 0.)[2]
        force = (gravity-tau[j+2])/arm if abs(arm) > .018 else 0.
        loads.append(clip(force-20., 0., 120.)/70.)
    weights = loads if sum(loads) > .12 else schedule
    return sum(v*w for v, w in zip(speeds, weights))/max(1.e-6, sum(weights))


def _references(t, vx, vy, yaw, amplitude, offsets, rolling, place, g):
    q, torque = np.empty(16), np.zeros(16)
    for i, (side, front) in enumerate(LEGS):
        j = 4*i
        if rolling:
            y, height, dx = side*.130, .423, 0.
            force = WEIGHT*.25*(1. + side*.145)
        else:
            phase = t/g.period + g.phase + (.5 if side != front else 0.)
            p = phase % 1.
            u = clip((p - g.duty)/(1. - g.duty), 0., 1.)
            load = _support((p + g.lead) % 1., g)
            bias = 1. + side*(offsets.side_load + g.bias) + front*offsets.fore_load
            force = WEIGHT*.25*(1. + amplitude*g.transfer*(load-1.))*bias
            # Each leg changes its footprint only during its own swing.
            contact = place/g.period + g.phase + (.5 if side != front else 0.)
            swing = ((contact % 1.)-g.duty)/(1.-g.duty)
            entry = smooth(max(0., floor(contact) + smooth(swing))/5.)
            initial = side*g.width
            dx = offsets.forward
            slide = .917067*vy + front*HALF_BASE*yaw*.977222
            y = initial + entry*(side*g.span + (g.center + offsets.cross) - initial)
            y += amplitude*slide*g.period*(g.duty*.5 - p + smooth(u))
            height = g.height + side*g.lean + front*g.pitch - amplitude*g.lift*sin(pi*u)**2
        a, h, k = _pose(side, front, y, height, dx)
        q[j:j+3] = a, h, k
        torque[j:j+3] = _moments(a, h, k, side, force)
        q[j+3] = -amplitude*(vx - (HALF_TRACK*side + y)*yaw)/RADIUS
    return q, torque


class Profile:
    """One axis-aligned motion followed by a latched stop in an offline replay.

    Each step consumes one fresh observation, then returns arrays of angle,
    velocity, position gain and damping. Wheel joints are velocity controlled.
    """

    def __init__(self, drive, q, dq, previous, offsets, tick_ms=5):
        if tick_ms not in (5, 10, 20):
            raise ValueError("expected 5, 10 or 20 ms")
        self.drive = vector(drive, 3).copy()
        if np.count_nonzero(self.drive) != 1 or max(abs(self.drive)) > .08:
            raise ValueError("expected one slow axis")
        self.rolling = bool(self.drive[0])
        self.ms, self.dt = tick_ms, tick_ms*.001
        self.offsets = offsets
        self.positive_turn = self.drive[2] > 0.
        if self.drive[2]:
            g = _POSITIVE_TURN if self.positive_turn else _TURN
        else:
            g = _LEFT if self.drive[1] > 0. else _RIGHT
        self.gait = g
        self.kp = np.tile(([100.] if self.rolling else [g.kp])*3 + [0.], 4)
        wheel = .520622 if self.positive_turn else .8
        self.kd = np.tile(([3.] if self.rolling else [g.kd])*3 + [wheel], 4)
        self.ramp, self.brake = (.4, .2) if self.rolling else (.63011, .35)
        if self.positive_turn:
            self.ramp = .628427
        self.poles = np.array([1., -1., 1., -1.])*(HALF_TRACK + g.span)/RADIUS
        self.avg = 1. - exp(-self.dt/.16)
        self.alpha = 1. - exp(-self.dt/.026)
        self.elapsed = 0
        self.stop = None
        self.rate = self.err = self.flow = self.request = 0.
        self.trim = offsets.trim + (.003 if self.positive_turn else 0.)
        self.previous = tuple(vector(x, 16).copy() for x in previous)
        self.last = vector(q, 16).copy()
        self.initial_effort = _effort(self.last, vector(dq, 16), self.previous)
        self.initial = self.last.copy()
        self.initial[3::4] = self.previous[1][3::4]

    def step(self, q, dq, gyro, active=True):
        q, dq, gyro = vector(q, 16), vector(dq, 16), vector(gyro, 3)
        if not active and self.stop is None:
            self.stop = self.elapsed*.001
        if active and self.stop is not None:
            raise ValueError("a stopped profile cannot restart")
        self.elapsed += self.ms
        # Preserve the 20 ms actor time grid at sub-frame samples.
        frame, within = divmod(self.elapsed - self.ms, 20)
        t = frame*.02 + (within+self.ms)*.001
        age = 0. if self.stop is None else t-self.stop
        place = t
        if not active:
            # Integrate 1 - smooth(u) to freeze the step-width ramp.
            # A short stop must not keep playing the unfinished foot placement.
            u = min(1., age/COAST)
            place = self.stop + COAST*u*(1 - u*u + .5*u*u*u)
        f = smooth(t/self.ramp)
        amp = 1. if self.stop is None else 1. - smooth((t-self.stop)/self.brake)
        vx, vy, yaw = self.drive
        if self.positive_turn:
            # Wheel trim for turn drift, without changing the requested body twist.
            vx = .03*yaw
        if not self.rolling:
            tau = _effort(q, dq, self.previous)
            estimate = _estimate_y(q, dq, gyro, t-self.dt, tau, self.gait)
            self.flow += self.avg*(clip(estimate, -.22, .22) - self.flow)
            self.request += self.avg*(f*vy - self.request)
            if active:
                change = self.dt*.8*(self.request - self.flow)*smooth(t/.55)
                adjusted = clip(self.trim + change, -.024, .024)
                # Apply this correction now, retain only a fraction during a turn.
                if self.positive_turn:
                    self.trim += .35*(adjusted - self.trim)
                else:
                    self.trim = adjusted
                vy += adjusted
            else:
                vy += self.trim

        target, feed = _references(t, vx, vy, yaw, amp, self.offsets,
                                   self.rolling, place, self.gait)
        target = self.initial + f*(target - self.initial)
        velocity = (target - self.last)*1000./self.ms
        # Compensate wheel rotation caused by hip and knee pitch.
        velocity[3::4] = target[3::4] - (velocity[1::4] + velocity[2::4])
        if not self.rolling:
            ref = f*amp*yaw
            self.rate += self.alpha*(gyro[2] - self.rate)
            self.err += self.dt*(ref - gyro[2])
            feedback = clip(9.773717*self.err + (ref - self.rate), -.7, .7)
            velocity[3::4] += self.poles*feedback*(1. - smooth(age/FADE))

        target[3::4] = 0.
        self.last = target
        desired = target.copy()
        for i in (0, 1, 2):
            change = (1. - f)*self.initial_effort[i::4] + f*feed[i::4]
            desired[i::4] += change/self.kp[i::4]
        self.previous = desired, velocity, self.kp, self.kd
        return self.previous

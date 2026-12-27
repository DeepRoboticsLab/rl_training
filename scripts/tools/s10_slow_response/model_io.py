"""Offline model and stock ONNX reference for a pinned, user-supplied SDK.

The input to the reference here is the three-element policy command, after
SDK scaling. The --raw option in trial_runner applies the scaling explicitly.
Model joint coordinates are used throughout: no motor sign/offset round-trip.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import acos, asin, atan2
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from low_speed import Offsets, sample, smooth


REV = "603206852b92bdc9c7214ce55c9b5b28efe434b5"
# SHA-256 over binary files as-is and S10.xml with LF line endings.
DIGESTS = {
    "base_link.STL": "394585c0badd48741c72fc57874d0485e123c7ecc76cf9cebe8a0685c0eaf9af",
    "fl_hipx.STL": "72d06cc250037d44013640698a7a54874e4884dd2f5c057323ce55a85fdb78a4",
    "fl_hipy.STL": "03f98411f2d7ce43b270912f44466421bbeaf30173663c15bdd219b674a4855c",
    "fl_knee.STL": "47d0405e3eb4791d7caf342f03bc957cc1051ee7d249631f81c9ecb09bf7a0db",
    "fl_wheel.STL": "ebef6a0bd850f0b7883d46f24233c7e0dacd403caf5f1b8dc18d742d0bfaf2f9",
    "fr_hipx.STL": "ad314bb25f6d33e15b963b5c7dc6a84052dba48e865f634d09dc061051338f73",
    "fr_hipy.STL": "aa844e64649fe0e0d84303f804dfa6a81c755e27c243379b36e2cf78d887815c",
    "fr_knee.STL": "eeb40a8b020990d696d2a3a382e7895cffd23bc862ae23c3ef558f4f00444bc1",
    "fr_wheel.STL": "3ba672f805fb63cfbda409959325d5a17e16985622d5c4dc97cafb64bf3a2784",
    "hl_hipx.STL": "e4e0b5e2dbaaab069a9b3b12e18ad56aa2f03ecb1c9167d9360d16e86fa1f52f",
    "hl_hipy.STL": "d6649a94ca73d931ede00ecf3f741f1f7685e794e811152af1ab5744053b0ae5",
    "hl_knee.STL": "0d393cc959dac947c9e7147aa9150f49a614991f7ba66b7aca679662f29b74fd",
    "hl_wheel.STL": "e57e1e80dd230a2da4f49e439e59c06adf9f23f37e20130e7ec5eb150ba27adc",
    "hr_hipx.STL": "0258c98230264d511011dc97e625b625493797f05f6ae4b8e48f7f5aa0d78a12",
    "hr_hipy.STL": "312c0795118f105279e509baa36e4025d34e263ea2cfd22100e0f5141e63eb50",
    "hr_knee.STL": "a27c78d383457f6cda39eca3b19949a89504bc85a42a1bc750faa150ba03f634",
    "hr_wheel.STL": "9e74e87e07e1c4717f8185d5669fbaacba0a0079c299d45a9a5d5494e0b3b212",
    "S10.xml": "f6ef8e259b7eda9e9e780ec77e97b776332814e4039ce490888125603e2d263b",
    "policy.onnx": "92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d"
}
LEGS = ("fl", "fr", "hl", "hr")
JOINTS = tuple(f"{leg}_{kind}_joint" for leg in LEGS for kind in ("hipx", "hipy", "knee", "wheel"))
ORDER = np.array([i for i in range(16) if i % 4 != 3] + [3, 7, 11, 15])
INVERSE = np.argsort(ORDER)
REST = np.array([.05, -.35, .65, 0, -.05, -.35, .65, 0,
                 .05, .35, -.65, 0, -.05, .35, -.65, 0], np.float32)
SCALE = np.tile(np.array([.125, .25, .25, 5], np.float32), 4)
INIT = np.array([-.438, -1.16, 2.76, 0, .438, -1.16, 2.76, 0,
                 -.438, 1.16, -2.76, 0, .438, 1.16, -2.76, 0])
ENCODER = np.array([1.5, .5, .6])
KP = np.tile([80., 80., 80., 0.], 4)
KD = np.tile([2., 2., 2., .8], 4)
ZERO = np.zeros(3)
STEP = .001
FRAME = 20


def _asset(filename):
    content = filename.read_bytes()
    if filename.suffix == ".xml":
        content = content.replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != DIGESTS[filename.name]:
        raise ValueError(f"unexpected {filename.name}; use sdk_deploy at {REV}")
    return content


def source(root):
    folder = Path(root)/"S10_description"/"s10_mjcf"
    xml = _asset(folder/"mjcf"/"S10.xml").decode("utf-8")
    meshes = {name: _asset(folder/"meshes"/name) for name in DIGESTS if name.endswith(".STL")}
    return xml, meshes


def compile_model(xml, meshes):
    m = mj.MjModel.from_xml_string(xml, meshes)
    m.opt.timestep = STEP
    if (m.nq, m.nv, m.nu, m.nsensordata) != (23, 22, 16, 10):
        raise ValueError("unexpected model dimensions")
    if tuple(m.joint(i+1).name for i in range(16)) != JOINTS:
        raise ValueError("unexpected joint ordering")
    if tuple(m.actuator(i).name for i in range(16)) != JOINTS:
        raise ValueError("unexpected actuator ordering")
    return m


def model(root):
    return compile_model(*source(root))


def policy(root):
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    raw = _asset(Path(root)/"policy"/"policy.onnx")
    return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])


def observe(omega, quat, speed, q, dq, history):
    # Project -z into the IMU frame with the model's wxyz quaternion.
    w, x, y, z = quat
    features = np.empty(57, np.float32)
    features[:3] = omega
    features[:3] *= .25
    features[3:6] = 2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1
    features[6:9] = speed
    features[9:25] = q[ORDER]
    features[21:25] = 0.  # wheel positions are unobservable to the actor
    features[9:25] -= REST[ORDER]
    features[25:41] = dq[ORDER]
    features[25:41] *= .05
    features[41:] = history
    return features[None, :]


def infer(net, d, speed, history):
    obs = observe(d.sensordata[7:10], d.sensordata[:4], speed, d.qpos[7:], d.qvel[6:], history)
    return net.run(["actions"], {"obs": obs})[0][0]


def decode(raw, tick):
    warm = tick < 150
    ratio = tick/150. if warm else 1.
    target = (raw[INVERSE]*np.float32(ratio))*SCALE + REST
    velocity = np.zeros(16)
    velocity[3::4] = target[3::4]
    target[3::4] = 0.
    kp = KP*(.2 + .8*ratio) if warm else KP
    return target.astype(float), velocity, kp, KD*1.5 if warm else KD


def posture(height):
    a = acos(height/.36)
    return np.array([0, -a, 2*a, 0, 0, -a, 2*a, 0, 0, a, -2*a, 0, 0, a, -2*a, 0])


def rise(t, start, speed):
    """Reconstruct two stand-up phases with 5 ms reference samples."""
    if t <= 2.:
        u = t/2
        p = start + (posture(.08)-start)*smooth(u) + speed*2*u*(1-u)**2
        v = (posture(.08)-start)*(3*u*(1-u)) + speed*(1-u)*(1-3*u)
        kd = np.tile([2., 2., 2., 0.], 4)
    else:
        p = posture(.08 + .20*smooth((t-2.)/2))
        v = (posture(.08 + .20*smooth((t+.005-2.)/2)) - p)/.005
        kd = np.tile([2., 2., 2., 1.], 4)
    return p, v, np.tile([120., 120., 120., 0.], 4), kd


def integrate(m, d, target, steps, record=None):
    p, v, kp, kd = target
    q, dq = d.qpos[7:], d.qvel[6:]
    for _ in range(steps):
        d.ctrl[:] = kp*(p-q) + kd*(v-dq)
        if record is not None:
            record.before(d)
        mj.mj_step(m, d)
        if record is not None:
            record.after(d)


def snapshot(d):
    w, x, y, z = d.qpos[3:7]
    angles = (atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
              asin(max(-1., min(1., 2*(w*y-z*x)))),
              atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    return [d.time, *d.qpos[:3], *angles, *d.qvel[:6]]


@dataclass
class Start:
    model: object
    net: object
    data: object
    history: np.ndarray
    offsets: Offsets | None
    frames: int


def stand(m):
    d = mj.MjData(m)
    d.qpos[:3] = 0, -2.5, .2
    d.qpos[3:7] = 1, 0, 0, 0
    d.qpos[7:] = INIT
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=300)
    q, dq = d.qpos[7:].copy(), d.qvel[6:].copy()
    for k in range(801):
        integrate(m, d, rise(k*.005, q, dq), 5)
    return d


def prepare(m, net):
    d = stand(m)
    samples = []
    history = np.zeros(16, np.float32)
    frames = 250
    for k in range(frames):
        history = infer(net, d, ZERO, history)
        pd = decode(history, k)
        integrate(m, d, pd, FRAME)
        if k >= frames-25:
            try:
                samples.append(sample(d.qpos[7:], d.qvel[6:], pd))
            except ValueError:
                continue
    try:
        offsets = Offsets.from_samples(samples)
    except ValueError:
        offsets = None
    return Start(m, net, d, history, offsets, frames)

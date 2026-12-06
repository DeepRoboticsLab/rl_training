"""Print compact, comparable metrics without dumping raw histories."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
print('CPU HOLDOUTS')
for path in sorted((ROOT/'results').glob('round6*_cpu/metrics.json')):
    for r in json.loads(path.read_text()):
        if r['tag']=='original':continue
        m=r['metrics'];print(r['tag'],r['scenario'],
            'mean',np.round(r['steady_mean'],4).tolist(), 'std',np.round(r['steady_std'],4).tolist(),
            'reverse',round(r['reverse_y_fraction'],3),'fall',m['fall_detected'],
            'rms',np.round(m['joint_torque_physics_rms_nm'],2).tolist(),flush=True)
print('OBSTACLE RESULTS')
for path in sorted((ROOT/'results').glob('round6*diag*/metrics.json')):
    d=json.loads(path.read_text());print(path.parent.name, {k:d[k] for k in
       ['velocity_mean','velocity_temporal_std_mean','terminated_fraction','approached_fraction','crossed_first_band_fraction']},flush=True)

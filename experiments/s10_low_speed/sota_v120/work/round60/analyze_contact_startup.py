"""Inspect the measured state and privileged contact labels before failures."""
import argparse
import json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args();folder=Path(a.directory)
d=np.load(folder/'candidate_startup_probes.npz');x=d['observation_and_action'];time=d['time']
forces=d['body_contact_force_w'];names=d['body_names'].tolist();failed=d['post_step_failure']
wheels=[names.index(leg+'_wheel') for leg in ['fl','fr','hl','hr']];base=names.index('base_link')
cases=json.loads((folder/'matrix.json').read_text())['candidate']['cases'];rows=[]
for i,c in enumerate(cases):
    if not c['failed']:continue
    hits=np.flatnonzero(failed[:,i]);first=int(hits[0]) if len(hits) else len(time)-1
    frames=[]
    selected=[int(np.argmin(abs(time-t))) for t in [2.8,4.,5.,6.,7.,max(3.,time[first]-.3),time[first]]]
    for step in sorted(set(selected)):
        torques=(x[step,i,60:72]*50.).reshape(4,3);effort=np.linalg.norm(torques,axis=-1)
        frames.append({'t':round(float(time[step]),2),'gravityXY':x[step,i,3:5].round(4).tolist(),
            'blend':round(float(x[step,i,58]),3),'wheel_force_z':forces[step,i,wheels,2].round(1).tolist(),
            'base_force':round(float(np.linalg.norm(forces[step,i,base])),1),'leg_effort':effort.round(2).tolist()})
    rows.append({'case':i,**{k:c[k] for k in ['terrain','difficulty','command','payload_kg','friction']},
        'first_failure_s':float(time[first]),'frames':frames})
(folder/'contact_startup_summary.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))

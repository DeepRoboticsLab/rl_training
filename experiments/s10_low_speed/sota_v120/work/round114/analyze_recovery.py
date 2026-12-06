"""Print pre-failure measured-state windows; never use future states at runtime."""
import argparse
import json
from pathlib import Path
import numpy as np

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--tags',nargs='*');a=p.parse_args()
    directory=Path(a.directory);rows=json.loads((directory/'metrics.json').read_text())
    for row in rows:
        if a.tags and row['tag'] not in a.tags:continue
        if not row['metrics']['fall_detected']:continue
        data=np.load(directory/(row['tag']+'_'+row['scenario']+'.npz'))
        x=data['inputs'];t=data['actions'][:,0];when=row['metrics']['first_fall_time_s']
        if x.shape[1]==589:x=x[:,-76:]
        samples=[]
        for offset in [-.6,-.4,-.2,-.1,0.]:
            i=int(np.argmin(abs(t-(when+offset))))
            samples.append({'time':float(t[i]),'tilt':float(np.linalg.norm(x[i,3:5])),
                'gyro_xy':(x[i,:2]*4.).tolist(),'phase_blend':float(x[i,58]) if x.shape[1]>57 else None})
        print(row['tag'],row['scenario'],'first_fall',when,json.dumps(samples))

"""Measured-state diagnosis for exposed low-response cases."""
import sys
import numpy as np
for path in sys.argv[1:]:
    data=np.load(path);x=data['inputs'];t=data['actions'][:,0];trace=data['trace']
    print(path)
    for start in range(10,60,10):
        keep=(t>=start)&(t<start+10);observed=(trace[:,0]>=start)&(trace[:,0]<start+10)
        print(start,'body_mean',trace[observed,1:4].mean(0).tolist(),
            'tilt_mean/max',float(np.linalg.norm(x[keep,3:5],axis=-1).mean()),float(np.linalg.norm(x[keep,3:5],axis=-1).max()),
            'phase_blend_mean',float(x[keep,58].mean()),'active_fraction',float((x[keep,58]>.8).mean()))

"""Coordinate-consistent posture fine-tuning of the original factory MLP.

Shifting only the output bias makes the original feedback resist a new stance.
Here position/velocity/previous-action coordinates and the output are transformed
together. Every transformation folds into the first/last layer weights/biases.
"""
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import optimize_factory_commands as search
ROOT=Path(__file__).resolve().parent.parent
POSTURE=np.array([0.,-.5,1.]*2+[0.,.5,-1.]*2)
HIP=np.array([1.,0.,0.,-1.,0.,0.,1.,0.,0.,-1.,0.,0.])
SCALE=np.array([.125,.25,.25]*4)


class AffineFactory:
    def __init__(self,p):self.p=np.array(p)
    def __call__(self,obs,time):
        x=obs.copy();p=self.p
        active=.005<obs[7]<.15 and abs(obs[6])<.01 and abs(obs[8])<.01
        if active:
            delta=p[4]*POSTURE+p[5]*HIP;gain=p[3]
            x[6:9]=p[:3]*obs[7]/.05
            x[9:21]=(x[9:21]-delta*SCALE)/gain
            x[25:37]/=gain
            x[41:53]=(x[41:53]-delta)/gain
        output=search.original().run(None,{'obs':x[None]})[0][0]
        if active:output[:12]=gain*output[:12]+delta
        return output.astype(np.float32)


def trial(p):
    search.NativeFactory=AffineFactory
    return search.trial(p)


if __name__=='__main__':
    initial=json.loads((ROOT/'runs/round74_factory_commands/best.json').read_text())['parameters']
    tasks=[initial+[g,p,h] for g,p,h in itertools.product([.7,.85,1.],[-1.2,-.8,-.4,0.],[-.4,0.,.4])]
    out=ROOT/'runs/round78_factory_affine';out.mkdir(parents=True,exist_ok=True);results=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for i,row in enumerate(pool.map(trial,tasks)):
            results.append(row);results.sort(key=lambda r:r['cost'])
            (out/'all.json').write_text(json.dumps(results,indent=2));(out/'best.json').write_text(json.dumps(results[0],indent=2))
            if i%6==0:print('AFFINE_SEARCH',i,len(tasks),'cost',results[0]['cost'],'p',results[0]['parameters'],flush=True)
    print('AFFINE_BEST',json.dumps(results[0]),flush=True)

"""Fine-tune native output weights/biases to reduce per-motor effort."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import optimize_factory_commands as search
BASE=search.NativeFactory
ROOT=Path(__file__).resolve().parent.parent
POSTURE=np.array([0.,-.5,1.]*2+[0.,.5,-1.]*2)
HIP=np.array([1.,0.,0.,-1.,0.,0.,1.,0.,0.,-1.,0.,0.])


@lru_cache(maxsize=1)
def neutral():
    x=np.zeros((1,57),dtype=np.float32);x[:,5]=-1.
    return search.original().run(None,{'obs':x})[0][0]


class NativeHeadFactory(BASE):
    def __call__(self,obs,time):
        output=super().__call__(obs,time)
        if .005<obs[7]<.15 and abs(obs[6])<.01 and abs(obs[8])<.01:
            output[:12]=neutral()[:12]+self.p[3]*(output[:12]-neutral()[:12])+self.p[4]*POSTURE+self.p[5]*HIP
        return output.astype(np.float32)


def trial(p):
    search.NativeFactory=NativeHeadFactory
    return search.trial(p)


if __name__=='__main__':
    source=json.loads((ROOT/'runs/round74_factory_commands/best.json').read_text())
    initial=source['parameters'];tasks=[]
    for gain,posture,hip in itertools.product([.7,.85,1.],[-1.2,-.8,-.4,0.],[-.4,0.,.4]):
        tasks.append(initial+[gain,posture,hip])
    out=ROOT/'runs/round77_factory_head';out.mkdir(parents=True,exist_ok=True);results=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for i,row in enumerate(pool.map(trial,tasks)):
            results.append(row);results.sort(key=lambda r:r['cost'])
            (out/'all.json').write_text(json.dumps(results,indent=2));(out/'best.json').write_text(json.dumps(results[0],indent=2))
            if i%6==0:print('HEAD_SEARCH',i,len(tasks),'best',results[0]['cost'],'p',results[0]['parameters'],flush=True)
    print('HEAD_BEST',json.dumps(results[0]),flush=True)

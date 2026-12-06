"""Attribute observed v110 jumps using recorded deployment inputs."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round60')]
from support_estimator import ReferenceEligibilityEstimator
from factory_phase_policy import axis_weights

torch.set_num_threads(2)
state=torch.load(ROOT/'runs/round109_eligible/candidate.pt',map_location='cpu',weights_only=False)
guard=ReferenceEligibilityEstimator().eval();guard.load_state_dict(state['eligibility_state_dict'])
result={}
for name in ['nominal','load','push','switch']:
    data=np.load(ROOT/f'results/round112_rate_screen/v110_{name}.npz')
    x=data['inputs'];actions=data['actions'];t=actions[:,0]
    with torch.no_grad():
        obs=torch.from_numpy(x);p=guard(obs).numpy()[:,0]
        w=axis_weights(obs,*state.get('tilt_guard',(.25,.35)))[1].numpy()[:,0]
    total=w*np.clip((p-.2)/.6,0,1)
    step=np.abs(np.diff(actions[:,1:13],axis=0))*np.array([.125,.25,.25]*4)
    magnitude=step.max(1);allowed=np.where(t[1:]>=6)[0]
    top=allowed[np.argsort(magnitude[allowed])[-20:][::-1]]
    rows=[]
    for i in top:
        rows.append({'t':float(t[i+1]),'step':float(magnitude[i]),'joint':int(step[i].argmax()),
            'eligibility':p[i:i+2].tolist(),'clock_blend':x[i:i+2,58].tolist(),
            'weight':total[i:i+2].tolist(),'phase':x[i:i+2,57].tolist(),
            'tilt':np.linalg.norm(x[i:i+2,3:5],axis=1).tolist(),
            'gyro':(np.linalg.norm(x[i:i+2,:2],axis=1)*4).tolist()})
    steady=(t>=10)&(x[:,7]>.04)&(x[:,58]>.99)
    result[name]={'fully_active_samples':int(steady.sum()),
        'eligibility_quantiles':np.quantile(p[steady],[0,.01,.1,.5,1]).tolist(),
        'partial_guard_fraction':float((p[steady]<.8).mean()),'top_steps':rows}
out=ROOT/'results/round112_diagnosis';out.mkdir(exist_ok=True,parents=True)
(out/'gates.json').write_text(json.dumps(result,indent=2))
for name,r in result.items():
    print(name,'eligibility',r['eligibility_quantiles'],'partial',r['partial_guard_fraction'])
    print(json.dumps(r['top_steps'][:5]))

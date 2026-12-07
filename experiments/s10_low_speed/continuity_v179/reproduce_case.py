"""Re-run one documented MuJoCo case with the official XML supplied locally."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'reference'),str(ROOT/'validation')]
from phase_onnx_bridge import PhaseOnnxBridge
from audit_mujoco_validate import simulate
class Schedule:
    def __init__(self,recipe):self.recipe=recipe;self.knots=np.array(recipe.get('knots',[]),dtype=float)
    def __call__(self,t):
        r=self.recipe
        if r['type']=='sine':
            out=np.zeros(3)
            if t>=4.:out[r['axis']]=r['center']+r['amplitude']*np.sin(2.*np.pi*(t-4.)/r['period'])
            return out
        if r['type']=='linear':return np.array([np.interp(t,self.knots[:,0],self.knots[:,i+1]) for i in range(3)])
        return self.knots[max(0,np.searchsorted(self.knots[:,0],t,side='right')-1),1:]
p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);p.add_argument('--suite',choices=['sweep','loaded','transitions','mixed','feedback_band'],required=True);p.add_argument('--case',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
plan=json.loads((ROOT/'validation/plans'/f'{a.suite}.json').read_text());matches=[c for c in plan if c['name']==a.case]
if len(matches)!=1:raise ValueError('Choose one exact case name from validation/plans/'+a.suite+'.json')
c=matches[0];a.output.mkdir(parents=True,exist_ok=True);actor=PhaseOnnxBridge(ROOT/'model/policy.onnx')
schedule=Schedule(c['recipe']) if c['recipe'] else None
m,body=simulate(str(a.xml),'',c['command'],c['duration'],actor=actor,physics=c['physics'],timestep=c['timestep'],command_schedule=schedule,audit_path=a.output/'trace.npz')
w=body[body[:,0]>=max(10.,c['duration']-20.)];m.update(steady_mean=w[:,1:4].mean(0).tolist(),steady_std=w[:,1:4].std(0).tolist(),case=c,robot_operated=False)
(a.output/'metrics.json').write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))

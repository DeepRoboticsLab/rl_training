"""Diagnose startup vs sustained closed-loop errors without claiming success."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge


class Handoff:
    def __init__(self,path):self.teacher=PhaseOnnxBridge(ROOT/'artifacts/phase_v59_full/policy.onnx');self.student=PhaseOnnxBridge(path)
    def set_orientation(self,r):self.teacher.set_orientation(r);self.student.set_orientation(r)
    def set_torques(self,t):self.teacher.set_torques(t);self.student.set_torques(t)
    def __call__(self,obs,time):
        original=self.teacher(obs,time);learned=self.student(obs,time)
        return original if time<12. else learned


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=[]
    scenarios=[('nominal',None),('load3kg',{'seed':36062,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]}),
        ('push3kg',{'seed':36063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]})]
    for name,physics in scenarios:
        r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=60.,actor=Handoff(a.policy),physics=physics)
        s=t[t[:,0]>=20.]
        row={'scenario':name,'mean_after_handoff':s[:,1:4].mean(0).tolist(),'std_after_handoff':s[:,1:4].std(0).tolist(),
             'fall':r['fall_detected'],'note':'Teacher controls until12s; diagnostic only, not autonomous validation.'}
        rows.append(row);np.save(out/f'{name}.npy',t);print('HANDOFF',row,flush=True)
    (out/'diagnostic.json').write_text(json.dumps(rows,indent=2))

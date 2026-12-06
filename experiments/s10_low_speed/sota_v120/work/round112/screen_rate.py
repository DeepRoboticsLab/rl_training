"""Closed-loop screening of step bounds, with v110 under identical physics."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from phase_onnx_bridge import PhaseOnnxBridge
from mujoco_validate import simulate

SCHEDULE=[[4.,[0.,.05,0.]],[18.,[0.,0.,0.]],[23.,[.05,0.,0.]],[38.,[0.,.05,0.]],
    [53.,[0.,0.,.05]],[68.,[0.,.05,0.]],[83.,[0.,-.05,0.]],[98.,[0.,.05,0.]],
    [113.,[0.,0.,0.]],[118.,[0.,.05,0.]]]
SCENARIOS=[('nominal',None,45.,None),
    ('load',{'seed':260112,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]},45.,None),
    ('push',{'seed':260113,'payload_kg':3.,'noise':True,'pushes':[[12.,.12,0.,30.,0.],[27.,.12,30.,0.,0.],[38.,.12,0.,0.,3.]]},45.,None),
    ('switch',{'seed':260114,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
        'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]},140.,SCHEDULE)]


def trial(task):
    tag,path,index,folder=task;name,physics,duration,schedule=SCENARIOS[index]
    class Recording(PhaseOnnxBridge):
        def __init__(self,path):super().__init__(path);self.actions=[];self.inputs=[]
        def __call__(self,obs,t):
            a=super().__call__(obs,t);self.actions.append(np.r_[t,a]);self.inputs.append(self.last_input.copy());return a
    actor=Recording(path)
    metrics,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
        [0.,.05,0.],duration=duration,actor=actor,physics=physics,command_schedule=schedule)
    actions=np.array(actor.actions);delta=np.abs(np.diff(actions[actions[:,0]>=4.,1:],axis=0))
    leg=delta[:,:12]*np.array([.125,.25,.25]*4);wheel=delta[:,12:]*5.;steady=t[t[:,0]>=10.]
    out=Path(folder);np.savez_compressed(out/(tag+'_'+name+'.npz'),trace=t,actions=actions,inputs=np.array(actor.inputs))
    stops=[]
    if schedule:
        for start in [18.,113.]:
            at=int(np.argmin(abs(t[:,0]-start)));end=int(np.argmin(abs(t[:,0]-(start+1.))))
            stops.append(float(np.linalg.norm(t[end,4:6]-t[at,4:6])))
    return {'tag':tag,'scenario':name,'physics':physics,'duration':duration,'metrics':metrics,
        'mean':steady[:,1:4].mean(0).tolist(),'std':steady[:,1:4].std(0).tolist(),
        'leg_step_max':float(leg.max()),'leg_step_p99':float(np.quantile(leg,.99)),
        'wheel_step_max':float(wheel.max()),'wheel_step_p99':float(np.quantile(wheel,.99)),
        'stop_displacement_1s_m':stops}


if __name__=='__main__':
    out=ROOT/'results/round112_rate_screen';out.mkdir(parents=True,exist_ok=True)
    policies=[('v110',str(ROOT/'artifacts/round109_eligible/policy.onnx'))]
    for leg in [.04,.06,.08]:
        for wheel in [.6,.9,1.2]:
            tag=f'rate_l{int(leg*100):02d}_w{int(wheel*10):02d}';directory=ROOT/'artifacts'/('round112_'+tag)
            subprocess.run([sys.executable,str(ROOT/'round112/export_rate_policy.py'),'--leg_step',str(leg),
                '--wheel_step',str(wheel),'--output',str(directory)],check=True,stdout=subprocess.DEVNULL)
            policies.append((tag,str(directory/'policy.onnx')))
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(trial,[(tag,path,i,str(out)) for tag,path in policies for i in range(4)]):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('RATE_SCREEN',row['tag'],row['scenario'],'fall',row['metrics']['fall_detected'],'mean',row['mean'],
                'std',row['std'],'torque2',row['metrics']['torque_squared_sum_physics_mean'],
                'legstep',[row['leg_step_max'],row['leg_step_p99']],'wheelstep',[row['wheel_step_max'],row['wheel_step_p99']],flush=True)

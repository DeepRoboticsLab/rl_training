"""Abrupt command changes, long duration and smaller-step validation."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from phase_onnx_bridge import PhaseOnnxBridge
from mujoco_validate import simulate


def run(case):
    name,path,command,duration,physics,timestep,schedule,out=case
    class RecordingActor(PhaseOnnxBridge):
        def __init__(self,path):super().__init__(path);self.records=[]
        def __call__(self,obs,t):
            actions=super().__call__(obs,t);self.records.append(np.r_[t,actions]);return actions
    actor=RecordingActor(path)
    metrics,trace=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',command,
        duration=duration,actor=actor,physics=physics,timestep=timestep,command_schedule=schedule)
    np.save(Path(out)/(name+'.npy'),trace)
    actions=np.array(actor.records);np.save(Path(out)/(name+'_actions.npy'),actions)
    delta=np.diff(actions[actions[:,0]>=4.,1:],axis=0)
    leg_delta=np.abs(delta[:,:12]*np.array([.125,.25,.25]*4));wheel_delta=np.abs(delta[:,12:]*5.)
    return {'name':name,'physics':physics,'duration':duration,'timestep':timestep,'schedule':schedule,
        'metrics':metrics,'steady_mean':trace[trace[:,0]>=10.,1:4].mean(0).tolist(),
        'steady_std':trace[trace[:,0]>=10.,1:4].std(0).tolist(),
        'leg_target_step_rad':{'maximum':float(leg_delta.max()),'p99':float(np.quantile(leg_delta,.99))},
        'wheel_velocity_target_step_rad_s':{'maximum':float(wheel_delta.max()),'p99':float(np.quantile(wheel_delta,.99))}}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--output',required=True)
    p.add_argument('--long_duration',type=float,default=600.);p.add_argument('--seed',type=int,default=198003)
    p.add_argument('--include_original',action='store_true');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    load={'seed':a.seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
        'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
    schedule=[[4.,[0.,.05,0.]],[18.,[0.,0.,0.]],[23.,[.05,0.,0.]],[38.,[0.,.05,0.]],
        [53.,[0.,0.,.05]],[68.,[0.,.05,0.]],[83.,[0.,-.05,0.]],[98.,[0.,.05,0.]],
        [113.,[0.,0.,0.]],[118.,[0.,.05,0.]]]
    cases=[]
    policies=[('candidate',a.policy),('v59',str(ROOT/'artifacts/phase_v59_full/policy.onnx'))]
    if a.include_original:policies.append(('original',str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')))
    for tag,path in policies:
        for axis,command in [('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]:
            cases.append((tag+'_'+axis+'_dt001',path,command,60.,load,.001,None,str(out)))
        cases.append((tag+'_transitions',path,[0.,.05,0.],140.,load,.002,schedule,str(out)))
        repeated={**load,'pushes':[[t+offset,.12,fx,fy,mz] for offset in np.arange(0.,a.long_duration,60.)
            for t,fx,fy,mz in [(12.,30.,-30.,3.),(27.,-30.,30.,-3.),(43.,30.,30.,3.)] if t+offset<a.long_duration]}
        cases.append((tag+'_long',path,[0.,.05,0.],a.long_duration,repeated,.002,None,str(out)))
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(run,cases):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('TRANSITION_RESULT',row['name'],row['metrics']['fall_detected'],row['steady_mean'],row['steady_std'],flush=True)

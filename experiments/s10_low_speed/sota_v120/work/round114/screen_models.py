"""Paired SOTA model-selection tests, including previously exposed failures.

These seeds are development data, not the final independent holdout.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round60'),str(ROOT/'round112')]
from recovery_bridge import RecoveryBridge
from mujoco_validate import simulate
from validate_final import cases
from screen_rate import SCHEDULE


def run(task):
    tag,path,name,command,physics,duration,schedule,out=task
    class Recording(RecoveryBridge):
        def __init__(self,path):super().__init__(path);self.actions=[];self.inputs=[]
        def __call__(self,obs,t):
            result=super().__call__(obs,t)
            self.actions.append(np.r_[t,result]);self.inputs.append(self.last_input.copy())
            return result
    actor=Recording(path)
    metrics,trace=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
        command,duration=duration,actor=actor,physics=physics,command_schedule=schedule)
    actions=np.asarray(actor.actions);steady=trace[trace[:,0]>=10.]
    differences=np.diff(actions[actions[:,0]>=4.,1:],axis=0)
    physical=np.array([.125,.25,.25]*4+[5.]*4)
    steps=np.abs(differences*physical)
    curvature=np.diff(actions[actions[:,0]>=4.,1:],n=2,axis=0)*physical
    np.savez_compressed(Path(out)/(tag+'_'+name+'.npz'),trace=trace,actions=actions,inputs=np.asarray(actor.inputs))
    row={'tag':tag,'scenario':name,'command':command,'physics':physics,'duration':duration,
        'schedule':schedule,'metrics':metrics,'steady_mean':steady[:,1:4].mean(0).tolist(),
        'steady_std':steady[:,1:4].std(0).tolist(),'leg_step_max':float(steps[:,:12].max()),
        'leg_step_p99':float(np.quantile(steps[:,:12],.99)),
        'wheel_step_max':float(steps[:,12:].max()),'wheel_step_p99':float(np.quantile(steps[:,12:],.99)),
        'leg_curvature_rms':float(np.sqrt(np.mean(curvature[:,:12]**2))),
        'wheel_curvature_rms':float(np.sqrt(np.mean(curvature[:,12:]**2))),
        'model_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    if schedule is None:
        axis=int(np.argmax(np.abs(command)))
        row['requested_axis_mean']=row['steady_mean'][axis]
        row['positive_response']=bool(row['requested_axis_mean']>0.)
        row['engineering_response_above_001']=bool(row['requested_axis_mean']>.01)
        row['abs_cross_mean']=[abs(row['steady_mean'][i]) for i in range(3) if i!=axis]
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--tags',nargs='+',required=True)
    p.add_argument('--include_references',action='store_true')
    p.add_argument('--output',default='round114_screen');p.add_argument('--random_cases',type=int,default=8)
    p.add_argument('--include_new_failures',action='store_true')
    p.add_argument('--include_latest_failures',action='store_true')
    p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    out=ROOT/'results'/a.output;out.mkdir(exist_ok=True,parents=True)
    policies=[(tag,ROOT/'artifacts'/tag/'policy.onnx') for tag in a.tags]
    if a.include_references:
        policies=[('original',ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),
            ('v110',ROOT/'artifacts/round109_eligible/policy.onnx'),
            ('v113',ROOT/'artifacts/round113_period100/policy.onnx')]+policies
    scenarios=[]
    for axis,command in [('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]:
        for name,physics in cases(270000,0):
            scenarios.append((axis+'_'+name,command,physics,60.,None))
    for name,physics in cases(270000,a.random_cases)[3:]:
        scenarios.append(('y_'+name,[0.,.05,0.],physics,60.,None))
    name,physics=next((n,p) for n,p in cases(260000,30) if n=='unseen_307020')
    scenarios.append(('yaw_known_'+name,[0.,0.,.05],physics,60.,None))
    if a.include_new_failures:
        exposed=json.loads((ROOT/'results/round114_final/axes/metrics.json').read_text())
        weak=[r for r in exposed if r['tag']=='candidate' and r['command']==[0.,.05,0.] and r['steady_mean'][1]<.01]
        axes_conditions=dict(cases(290000,30));y_conditions=dict(cases(280000,100))
        for row in weak:
            base=row['scenario'][2:]
            scenarios.append(('y_exposed_'+base,[0.,.05,0.],axes_conditions[base],60.,None))
        scenarios.append(('y_exposed_327045',[0.,.05,0.],y_conditions['unseen_327045'],60.,None))
        scenarios.append(('yaw_exposed_337002',[0.,0.,.05],axes_conditions['unseen_337002'],60.,None))
    if a.include_latest_failures:
        scenarios.append(('y_latest_377048',[0.,.05,0.],dict(cases(330000,100))['unseen_377048'],60.,None))
        scenarios.append(('yaw_latest_387005',[0.,0.,.05],dict(cases(340000,30))['unseen_387005'],60.,None))
    for seed in [264002,264004]:
        physics={'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
            'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
        scenarios.append(('switch_known_'+str(seed),[0.,.05,0.],physics,140.,SCHEDULE))
    hashes={tag:hashlib.sha256(path.read_bytes()).hexdigest() for tag,path in policies}
    receipt={'physics_dt':.002,'policy_dt':.02,'primary_baseline':'original factory',
        'model_hashes':hashes,'scenarios':scenarios,'selection_data_not_final_holdout':True,
        'temperature_measured':False,'publication_hold':True}
    (out/'conditions.json').write_text(json.dumps(receipt,indent=2))
    rows=[];tasks=[]
    for tag,path in policies:
        for name,command,physics,duration,schedule in scenarios:
            saved=out/(tag+'_'+name+'.json')
            if saved.exists():
                r=json.loads(saved.read_text())
                assert r['model_sha256']==hashes[tag],str(saved)+' hash differs'
                rows.append(r)
            else:tasks.append((tag,str(path),name,command,physics,duration,schedule,str(out)))
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(run,task) for task in tasks]):
            r=future.result();rows.append(r)
            (out/(r['tag']+'_'+r['scenario']+'.json')).write_text(json.dumps(r,indent=2))
            (out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('SOTA_SCREEN',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],
                'mean',r['steady_mean'],'std',r['steady_std'],'torque2',r['metrics']['torque_squared_sum_physics_mean'],flush=True)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()

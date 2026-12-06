"""Test recovery metadata against long pushes before changing deployment code."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import onnx
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from recovery_bridge import RecoveryBridge
from mujoco_validate import simulate
from screen_rate import SCHEDULE


VARIANTS=[('f05_10',.5,.10,.06),('f05_12',.5,.12,.07),('f025_10',.25,.10,.06),('f08_10',.8,.10,.06)]


def trial(task):
    tag,path,kind,seed,folder=task
    actor=RecoveryBridge(path);schedule=None;duration=60.
    physics=None if kind=='nominal' else {'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.]}
    if kind=='long':
        duration=600.;physics['pushes']=[[t+offset,.12,fx,fy,mz] for offset in np.arange(0.,600.,60.)
            for t,fx,fy,mz in [(12.,30.,-30.,3.),(27.,-30.,30.,-3.),(43.,30.,30.,3.)]]
    elif kind=='switch':
        duration=140.;schedule=SCHEDULE
        physics['pushes']=[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]
    r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
        [0.,.05,0.],duration=duration,actor=actor,physics=physics,command_schedule=schedule)
    steady=t[t[:,0]>=10.];name=kind+'_'+str(seed)
    np.save(Path(folder)/(tag+'_'+name+'.npy'),t)
    return {'tag':tag,'scenario':name,'physics':physics,'duration':duration,'metrics':r,
        'mean':steady[:,1:4].mean(0).tolist(),'std':steady[:,1:4].std(0).tolist(),'recovery_count':actor.recovery_count}


if __name__=='__main__':
    out=ROOT/'results/round112_recovery_screen';out.mkdir(exist_ok=True,parents=True)
    source=ROOT/'artifacts/round112_rl300_lateral/policy.onnx';policies=[('raw',str(source))]
    for tag,tau,trigger,settle in VARIANTS:
        model=onnx.load(str(source));metadata={m.key:m.value for m in model.metadata_props}
        metadata.update(recovery_tilt_filter_tau_s=str(tau),recovery_filtered_trigger_tilt=str(trigger),
            recovery_filtered_settle_tilt=str(settle),recovery_filter_lateral_only='1')
        onnx.helper.set_model_props(model,metadata);directory=ROOT/'artifacts'/('round112_'+tag);directory.mkdir(exist_ok=True,parents=True)
        onnx.save(model,str(directory/'policy.onnx'));policies.append((tag,str(directory/'policy.onnx')))
    cases=[('nominal',0),('load',265101),('long',267203)]+[('switch',seed) for seed in [262003]+list(range(264001,264013))]
    rows=[]
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(trial,[(tag,path,kind,seed,str(out)) for tag,path in policies for kind,seed in cases]):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('RECOVERY',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],'time',r['metrics']['first_fall_time_s'],
                'count',r['recovery_count'],'mean',r['mean'],'std',r['std'],'load',r['metrics']['torque_squared_sum_physics_mean'],flush=True)

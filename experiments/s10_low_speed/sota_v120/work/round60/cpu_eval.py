"""Evaluate the exact exported ONNX in independent MuJoCo physics."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import multiprocessing as mp
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge


def trial(task):
    tag,policy,name,physics,duration,out,command=task
    bridge=PhaseOnnxBridge(policy)
    r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
        command,duration=duration,actor=bridge,physics=physics)
    np.save(Path(out)/f'{tag}_{name}.npy',t)
    steady=t[t[:,0]>=10.]
    return {'tag':tag,'scenario':name,'command':command,'metrics':r,'steady_mean':steady[:,1:4].mean(0).tolist(),
        'steady_std':steady[:,1:4].std(0).tolist(),'reverse_y_fraction':float((steady[:,2]<0).mean())}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--tag',required=True)
    p.add_argument('--duration',type=float,default=60.);p.add_argument('--output',required=True)
    p.add_argument('--include_references',action='store_true')
    p.add_argument('--axes',choices=['y','all'],default='y')
    p.add_argument('--seed_offset',type=int,default=0)
    p.add_argument('--random_cases',type=int,default=0)
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    scenarios=[('nominal',None),('load3kg',{'seed':36062,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]}),
        ('push3kg',{'seed':36063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]})]
    for name,physics in scenarios:
        if physics is not None:physics['seed']+=a.seed_offset
    rng=np.random.default_rng(47001+a.seed_offset)
    for i in range(a.random_cases):
        seed=47001+a.seed_offset+i
        scenarios.append((f'unseen_{seed}',{'seed':seed,'payload_kg':float(rng.uniform(0.,3.)),
            'noise':True,'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
            'pushes':[[float(t),.12,float(rng.choice([-30.,0.,30.])),float(rng.choice([-30.,0.,30.])),float(rng.choice([-3.,0.,3.]))]
                      for t in [12.,27.,43.]]}))
    policies=[(a.tag,a.policy)]
    if a.include_references:policies += [('original',str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')),('v59',str(ROOT/'artifacts/phase_v59_full/policy.onnx'))]
    commands=[('y',[0.,.05,0.])] if a.axes=='y' else [('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]
    tasks=[(tag,policy,name if a.axes=='y' else axis+'_'+name,physics,a.duration,str(out),command)
           for tag,policy in policies for axis,command in commands for name,physics in scenarios]
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(trial,tasks):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('CPU_RESULT',row['tag'],row['scenario'],row['steady_mean'],row['steady_std'],row['reverse_y_fraction'],row['metrics']['fall_detected'],flush=True)

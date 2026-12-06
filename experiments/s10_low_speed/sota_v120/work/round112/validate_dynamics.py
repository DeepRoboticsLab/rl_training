from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round60'),str(ROOT/'round112')]
from recovery_bridge import RecoveryBridge
import round60.validate_transitions as dynamic
dynamic.PhaseOnnxBridge=RecoveryBridge
run=dynamic.run
from screen_rate import SCHEDULE

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='round112_rl300_lateral')
    p.add_argument('--output',default='round112_final/dynamics');p.add_argument('--seed',type=int,default=267203);a=p.parse_args()
    out=ROOT/'results'/a.output;out.mkdir(parents=True,exist_ok=True)
    load={'seed':a.seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
        'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
    repeated={**load,'pushes':[[t+offset,.12,fx,fy,mz] for offset in np.arange(0.,600.,60.)
        for t,fx,fy,mz in [(12.,30.,-30.,3.),(27.,-30.,30.,-3.),(43.,30.,30.,3.)]]}
    policies=[('candidate',ROOT/'artifacts'/a.tag/'policy.onnx'),
        ('original',ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),('v110',ROOT/'artifacts/round109_eligible/policy.onnx')]
    cases=[]
    for tag,path in policies:
        for axis,cmd in [('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]:
            cases.append((tag+'_'+axis+'_dt001',str(path),cmd,60.,load,.001,None,str(out)))
        cases.append((tag+'_transitions',str(path),[0.,.05,0.],140.,load,.002,SCHEDULE,str(out)))
        cases.append((tag+'_long',str(path),[0.,.05,0.],600.,repeated,.002,None,str(out)))
        for axis,cmd in [('common_x',[.5,0.,0.]),('common_y',[0.,.3,0.])]:
            cases.append((tag+'_'+axis,str(path),cmd,60.,load,.002,None,str(out)))
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(run,cases):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('FINAL_DYNAMICS',row['name'],'fall',row['metrics']['fall_detected'],
                'time',row['metrics']['first_fall_time_s'],'mean',row['steady_mean'],'std',row['steady_std'],flush=True)

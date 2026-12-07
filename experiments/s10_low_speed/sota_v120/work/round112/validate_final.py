"""Frozen candidate, factory, and v110 on new identical physical conditions."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round60')]
import cpu_eval
from recovery_bridge import RecoveryBridge
cpu_eval.PhaseOnnxBridge=RecoveryBridge
trial=cpu_eval.trial


def cases(offset,count):
    result=[('nominal',None),('load3kg',{'seed':36062+offset,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]}),
        ('push3kg',{'seed':36063+offset,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]})]
    rng=np.random.default_rng(47001+offset)
    for i in range(count):
        seed=47001+offset+i
        result.append((f'unseen_{seed}',{'seed':seed,'payload_kg':float(rng.uniform(0.,3.)),
            'noise':True,'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
            'pushes':[[float(t),.12,float(rng.choice([-30.,0.,30.])),float(rng.choice([-30.,0.,30.])),float(rng.choice([-3.,0.,3.]))]
                for t in [12.,27.,43.]]}))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    p.add_argument('--output',default='round112_final');p.add_argument('--y_offset',type=int,default=220000)
    p.add_argument('--axes_offset',type=int,default=230000);a=p.parse_args()
    directory=ROOT/'results'/a.output;directory.mkdir(parents=True,exist_ok=True)
    policies=[('candidate',ROOT/'artifacts'/a.tag/'policy.onnx'),
        ('original',ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),('v110',ROOT/'artifacts/round109_eligible/policy.onnx')]
    hashes={tag:hashlib.sha256(path.read_bytes()).hexdigest() for tag,path in policies}
    (directory/'frozen_selection.json').write_text(json.dumps({'candidate_tag':a.tag,'model_hashes':hashes,
        'selected_before_final_evaluation':True,'official_requirements':'round112/task1_acceptance.json',
        'training_and_model_selection_seeds_not_final_holdout':True,'publication_hold':True},indent=2))
    for folder,offset,count,axes in [('y',a.y_offset,100,[('y',[0.,.05,0.])]),
            ('axes',a.axes_offset,30,[('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])])]:
        out=directory/folder;out.mkdir(exist_ok=True);scenarios=cases(offset,count)
        (out/'conditions.json').write_text(json.dumps({'duration':60.,'physics_dt':.002,
            'scenarios':[{'name':name,'physics':physics} for name,physics in scenarios]},indent=2))
        tasks=[(tag,str(path),name if folder=='y' else axis+'_'+name,physics,60.,str(out),command)
            for tag,path in policies for axis,command in axes for name,physics in scenarios]
        rows=[]
        with ProcessPoolExecutor(min(8,os.cpu_count() or 4),mp_context=mp.get_context('spawn')) as pool:
            for row in pool.map(trial,tasks):
                rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
                if len(rows)%20==0 or len(rows)==len(tasks):
                    print('FINAL_PROGRESS',folder,len(rows),'/',len(tasks),'last',row['tag'],row['scenario'],flush=True)
        print('FINAL_GROUP',folder,{tag:{'n':sum(r['tag']==tag for r in rows),
            'falls':[r['scenario'] for r in rows if r['tag']==tag and r['metrics']['fall_detected']]} for tag,_ in policies},flush=True)

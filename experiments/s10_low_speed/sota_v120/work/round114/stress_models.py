"""Replay all13 exposed loaded switches; retain per-command segment motion."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'round114'))
from screen_models import run
from screen_rate import SCHEDULE


def trial(task):
    row=run(task);trace=np.load(Path(task[-1])/(row['tag']+'_'+row['scenario']+'.npz'))['trace']
    segments=[]
    for i,(start,command) in enumerate(SCHEDULE):
        end=SCHEDULE[i+1][0] if i+1<len(SCHEDULE) else 140.
        if max(command)<=.01:continue
        axis=int(np.argmax(command));window=trace[(trace[:,0]>=start+3.)&(trace[:,0]<end)]
        segments.append({'start_s':start,'end_s':end,'command':command,
            'mean_velocity':window[:,1:4].mean(0).tolist(),
            'requested_axis_mean':float(window[:,1+axis].mean())})
    row['positive_command_segments']=segments
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',nargs='+',required=True)
    p.add_argument('--include_references',action='store_true');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output',default='round114_stress');a=p.parse_args()
    out=ROOT/'results'/a.output;out.mkdir(exist_ok=True,parents=True)
    policies=[(tag,ROOT/'artifacts'/tag/'policy.onnx') for tag in a.tags]
    if a.include_references:
        policies=[('original',ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),
            ('v110',ROOT/'artifacts/round109_eligible/policy.onnx')]+policies
    tasks=[];rows=[];hashes={tag:hashlib.sha256(path.read_bytes()).hexdigest() for tag,path in policies}
    seeds=[262003]+list(range(264001,264013))
    for tag,path in policies:
        for seed in seeds:
            name='switch_'+str(seed);saved=out/(tag+'_'+name+'.json')
            if saved.exists():
                r=json.loads(saved.read_text());assert r['model_sha256']==hashes[tag];rows.append(r);continue
            physics={'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
                'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
            tasks.append((tag,str(path),name,[0.,.05,0.],physics,140.,SCHEDULE,str(out)))
    (out/'conditions.json').write_text(json.dumps({'seeds':seeds,'model_hashes':hashes,'schedule':SCHEDULE,
        'same_exposed_conditions_as':'results/round113_selected/stress',
        'development_data':True,'publication_hold':True},indent=2))
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(trial,task) for task in tasks]):
            r=future.result();rows.append(r)
            (out/(r['tag']+'_'+r['scenario']+'.json')).write_text(json.dumps(r,indent=2))
            (out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('SOTA_STRESS',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],
                'time',r['metrics']['first_fall_time_s'],flush=True)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))
    for tag,_ in policies:
        print('SOTA_STRESS_SUMMARY',tag,[r['scenario'] for r in rows if r['tag']==tag and r['metrics']['fall_detected']],flush=True)

"""Factory is the primary comparison for candidate selection."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from cpu_eval import trial
from validate_weights import scenarios

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=ROOT/'results'/a.output;out.mkdir(exist_ok=True,parents=True)
    policies=[('original',str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')),
        ('v110',str(ROOT/'artifacts/round109_eligible/policy.onnx'))]+[(tag,str(ROOT/'artifacts'/tag/'policy.onnx')) for tag in a.tags]
    conditions=scenarios();(out/'conditions.json').write_text(json.dumps(conditions,indent=2));rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(trial,[(tag,path,name,physics,60.,str(out),[0.,.05,0.])
                for tag,path in policies for name,physics in conditions]):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
    summary={}
    for tag,_ in policies:
        group=[r for r in rows if r['tag']==tag]
        means=np.array([r['steady_mean'] for r in group]);std=np.array([r['steady_std'] for r in group])
        rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in group])
        summary[tag]={'n':len(group),'falls':[r['scenario'] for r in group if r['metrics']['fall_detected']],
            'mean_y':float(means[:,1].mean()),'min_y':float(means[:,1].min()),
            'abs_x_drift':float(abs(means[:,0]).mean()),'y_std':float(std[:,1].mean()),
            'torque2':float(np.square(rms).sum(1).mean()),'pooled_motor_rms_nm':np.sqrt(np.square(rms).mean(0)).tolist()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    for v in summary.values():v.pop('pooled_motor_rms_nm',None)
    print('FINALIST_SCREEN',json.dumps(summary),flush=True)

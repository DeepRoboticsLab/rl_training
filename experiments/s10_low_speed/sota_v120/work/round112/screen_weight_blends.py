"""Conservative native-weight interpolation; no additional network or sensor."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from recovery_bridge import RecoveryBridge
import cpu_eval
cpu_eval.PhaseOnnxBridge=RecoveryBridge
from validate_weights import scenarios
from screen_recovery import trial as dynamic_trial


def run(task):
    tag,path,kind,name,physics,folder=task
    if kind=='regular':return cpu_eval.trial((tag,path,name,physics,60.,folder,[0.,.05,0.]))
    return dynamic_trial((tag,path,kind,int(name),folder))


if __name__=='__main__':
    torch.set_num_threads(1)
    out=ROOT/'results/round113_weight_blends';out.mkdir(exist_ok=True,parents=True)
    policies=[]
    for fraction in [0.,.25,.5,.75]:
        cp=torch.load(ROOT/'runs/round113_filtered_lateral/candidate.pt',map_location='cpu',weights_only=False)
        old=cp['protected_checkpoint_state']['actor_state_dict']
        for name,value in list(cp['actor_state_dict'].items()):
            if name.startswith('mlp.'):cp['actor_state_dict'][name]=old[name]+fraction*(value-old[name])
        cp['continuation_weight_fraction']=fraction
        tag=f'round113_blend{int(fraction*100):03d}';folder=ROOT/'runs'/tag;folder.mkdir(exist_ok=True,parents=True)
        torch.save(cp,folder/'candidate.pt')
        subprocess.run([sys.executable,str(ROOT/'round112/export_lateral.py'),'--checkpoint',str(folder/'candidate.pt'),
            '--tag',tag],check=True,stdout=subprocess.DEVNULL)
        policies.append((tag,str(ROOT/'artifacts'/tag/'policy.onnx')))
    tasks=[]
    for tag,path in policies:
        tasks.extend((tag,path,'regular',name,physics,str(out)) for name,physics in scenarios())
        tasks.extend((tag,path,kind,str(seed),None,str(out)) for kind,seed in [('long',267203),
            ('switch',262003),('switch',264001),('switch',264006)])
    rows=[]
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(run,tasks):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
    summary={}
    for tag,_ in policies:
        regular=[r for r in rows if r['tag']==tag and 'steady_mean' in r]
        dynamic=[r for r in rows if r['tag']==tag and 'steady_mean' not in r]
        means=np.array([r['steady_mean'] for r in regular]);std=np.array([r['steady_std'] for r in regular])
        rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in regular])
        summary[tag]={'n':len(regular),'regular_falls':[r['scenario'] for r in regular if r['metrics']['fall_detected']],
            'mean_y':float(means[:,1].mean()),'min_y':float(means[:,1].min()),
            'abs_x_drift':float(abs(means[:,0]).mean()),'y_std':float(std[:,1].mean()),
            'torque2':float(np.square(rms).sum(1).mean()),
            'dynamic':[{k:r[k] for k in ['scenario','mean','std','recovery_count']}|{'fall':r['metrics']['fall_detected'],
                'fall_time':r['metrics']['first_fall_time_s'],'torque2':r['metrics']['torque_squared_sum_physics_mean']} for r in dynamic]}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('WEIGHT_BLEND_SCREEN',json.dumps(summary),flush=True)

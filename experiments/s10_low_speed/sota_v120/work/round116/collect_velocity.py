"""Velocity labels are training targets only; policy inputs remain measured SDK57."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112')]
from recovery_bridge import RecoveryBridge
from mujoco_validate import simulate


def run(task):
    episode,tag,path,command,physics,folder=task
    actor=RecoveryBridge(path);observations=[];velocities=[];times=[]
    def label(obs,t,velocity):
        observations.append(obs.copy());velocities.append(velocity.copy());times.append(t)
    metrics,trace=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',command,
        duration=60.,actor=actor,physics=physics,state_callback=label)
    valid=np.asarray(times)>=1.
    if metrics['fall_detected']:valid&=np.asarray(times)<metrics['first_fall_time_s']-.1
    filename=f'episode_{episode:03d}.npz';path=Path(folder)/filename
    np.savez_compressed(path,observation=np.asarray(observations,dtype=np.float32),
        velocity=np.asarray(velocities,dtype=np.float32),valid=valid,time=np.asarray(times,dtype=np.float32))
    return {'path':filename,'tag':tag,'command':command,'physics':physics,'samples':len(valid),
        'valid_samples':int(valid.sum()),'split':'validation' if episode%6==5 else 'train',
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'metrics':metrics}


if __name__=='__main__':
    out=ROOT/'datasets/round116_velocity_mujoco';out.mkdir(exist_ok=True,parents=True)
    policies=[('original',ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),
        ('v110',ROOT/'artifacts/round109_eligible/policy.onnx'),
        ('motion',ROOT/'artifacts/round115_motion319/policy.onnx')]
    commands=[[.05,0.,0.],[0.,.05,0.],[0.,0.,.05],[.5,0.,0.],[0.,.3,0.]]
    tasks=[]
    for tag,path in policies:
        for command in commands:
            for repetition in range(6):
                i=len(tasks);seed=368001+i;rng=np.random.default_rng(seed)
                physics={'seed':seed,'payload_kg':float(rng.uniform(0.,3.)),
                    'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
                    'noise':True,'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
                tasks.append((i,tag,str(path),command,physics,str(out)))
    files=[]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(run,task) for task in tasks]):
            row=future.result();files.append(row)
            manifest={'source':'MuJoCo exact before-action measured observation and body-velocity target',
                'input_channels':57,'history_frames':10,'privileged_policy_inputs':[],
                'ground_truth_usage':'Supervised estimator labels only','files':sorted(files,key=lambda f:f['path'])}
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
            print('VELOCITY_COLLECT',len(files),'/',len(tasks),row['tag'],'fall',row['metrics']['fall_detected'],flush=True)

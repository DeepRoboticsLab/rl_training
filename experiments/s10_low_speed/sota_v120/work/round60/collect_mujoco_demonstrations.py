"""Add independent-physics demonstrations for factory MLP fine-tuning."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge


class Recorder:
    def __init__(self,policy):self.actor=PhaseOnnxBridge(policy);self.observations=[];self.actions=[];self.active=[];self.bootstrap=[];self.last_active=False;self.activation=0.
    def set_orientation(self,rotation):self.actor.set_orientation(rotation)
    def set_torques(self,torques):self.actor.set_torques(torques)
    def __call__(self,obs,time):
        action=self.actor(obs,time);active=bool(np.max(np.abs(obs[6:9]))>.01)
        if active and not self.last_active:self.activation=time
        self.last_active=active
        self.observations.append(obs.copy());self.actions.append(action.copy());self.active.append(active);self.bootstrap.append(time-self.activation<6.)
        return action


def episode(task):
    episode_id,axis,seed,out=task
    rng=np.random.default_rng(seed);command=np.zeros(3);command[axis]=.05
    physics={'seed':seed,'payload_kg':float(rng.uniform(0.,3.)), 'noise':True,
        'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
        'pushes':[[12.,.12,0.,30.,0.],[32.,.12,30.,0.,0.],[55.,.12,0.,0.,3.]]}
    actor=Recorder(ROOT/'artifacts/phase_v59_full/policy.onnx')
    schedule=[(4.,command),(24.,[0.,0.,0.]),(27.,command),(47.,[0.,0.,0.]),(50.,command)]
    result,_=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',command,
        duration=70.,actor=actor,physics=physics,command_schedule=schedule)
    active=np.array(actor.active,dtype=np.bool_)
    if result['fall_detected']:active[:]=False
    data={'observation':np.stack(actor.observations),'action':np.stack(actor.actions),'active':active,
        'bootstrap':np.array(actor.bootstrap,dtype=np.bool_),'robot_id':np.full(len(active),episode_id,dtype=np.int64)}
    path=Path(out)/f'episode_{episode_id:03d}.npz';np.savez_compressed(path,**data)
    return {'path':path.name,'samples':len(active),'active_samples':int(active.sum()),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'axis':axis,'physics':physics,'metrics':result}


if __name__=='__main__':
    out=ROOT/'datasets/round84_mujoco_history';out.mkdir(parents=True,exist_ok=True)
    tasks=[(i,i%3,48001+i,str(out)) for i in range(90)]
    files=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for i,row in enumerate(pool.map(episode,tasks)):
            files.append(row)
            if i%9==0:print('MUJOCO_COLLECT',i,len(tasks),'falls',sum(r['metrics']['fall_detected'] for r in files),flush=True)
    manifest={'robots':1,'frame_order':'frame-major all robots; independent episodes with >=4s inactive prefix before labels',
        'student_input_dimension':57,'sample_count':sum(r['samples'] for r in files),
        'source':'Independent MuJoCo; official MJCF and SDK PD/action conventions; v59 teacher labels, not student inputs',
        'files':files}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('MUJOCO_COLLECT_DONE',manifest['sample_count'],flush=True)

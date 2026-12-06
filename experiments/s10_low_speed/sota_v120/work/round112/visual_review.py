"""Render same-condition raw simulation clips; these are not real-robot videos."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from mujoco_validate import simulate
sys.path.insert(0,str(ROOT/'round112'))
from recovery_bridge import RecoveryBridge as PhaseOnnxBridge


def run(task):
    tag,path,name,command,folder=task;out=Path(folder)
    r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',command,
        duration=20.,actor=PhaseOnnxBridge(path),video_path=out/(tag+'_'+name+'.mp4'),
        diagnostics_path=out/(tag+'_'+name+'_states.npz'))
    return {'tag':tag,'case':name,'command':command,'physics':None,'metrics':r,
        'video':tag+'_'+name+'.mp4','still':tag+'_'+name+'.png'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='round112_rl300_lateral')
    p.add_argument('--output',default='round112_final/visual');a=p.parse_args()
    out=ROOT/'results'/a.output;out.mkdir(parents=True,exist_ok=True)
    policies=[('candidate',ROOT/'artifacts'/a.tag/'policy.onnx'),
        ('original',ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')]
    cases=[('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05]),
        ('common_x',[.5,0.,0.]),('common_y',[0.,.3,0.])]
    rows=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(run,[(tag,str(path),name,command,str(out)) for tag,path in policies for name,command in cases]):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('VISUAL_CLIP',r['tag'],r['case'],'fall',r['metrics']['fall_detected'],flush=True)

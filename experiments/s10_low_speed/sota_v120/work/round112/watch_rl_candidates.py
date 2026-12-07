"""Export and screen each saved checkpoint while the GPU continues training."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from cpu_eval import trial
from screen_stops import run as transition_trial

LOAD={'seed':265101,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.]}
COMBO={'seed':262003,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
    'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}


def evaluate(task):
    tag,path,kind,folder=task
    if kind>=5:return transition_trial((tag,path,[262003,264002][kind-5],folder))
    name,physics,command=[('nominal_y',None,[0.,.05,0.]),('load_y',LOAD,[0.,.05,0.]),
        ('combo_y',COMBO,[0.,.05,0.]),('nominal_yaw',None,[0.,0.,.05]),
        ('load_yaw',LOAD,[0.,0.,.05])][kind]
    return trial((tag,path,name,physics,60.,folder,command))


def screen(tag,path,out,pool):
    folder=out/tag;folder.mkdir(exist_ok=True,parents=True)
    rows=list(pool.map(evaluate,[(tag,str(path),i,str(folder)) for i in range(7)]))
    (folder/'metrics.json').write_text(json.dumps(rows,indent=2))
    compact=[{'case':r['scenario'],'fall':r['metrics']['fall_detected'],
        'mean':r.get('steady_mean',r.get('mean')),'std':r.get('steady_std',r.get('std')),
        'torque2':r['metrics']['torque_squared_sum_physics_mean']} for r in rows]
    print('RL_SCREEN',tag,json.dumps(compact),flush=True)
    return compact


if __name__=='__main__':
    out=ROOT/'results/round112_rl_screen';out.mkdir(exist_ok=True,parents=True)
    directory=ROOT/'runs/round112_robust_native_rl';done=set();summary={};start=time.monotonic()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for tag,path in [('v110',ROOT/'artifacts/round109_eligible/policy.onnx'),
                ('v59',ROOT/'artifacts/phase_v59_full/policy.onnx')]:
            summary[tag]=screen(tag,path,out,pool)
        while time.monotonic()-start<7200:
            available=[p for p in directory.glob('model_*.pt') if int(p.stem.split('_')[-1]) in [100,200,300,400,500,519]]
            for checkpoint in sorted(available,key=lambda p:int(p.stem.split('_')[-1])):
                step=int(checkpoint.stem.split('_')[-1])
                if step in done:continue
                if time.time()-checkpoint.stat().st_mtime<5:continue
                tag=f'rl112_{step}';artifact=ROOT/'artifacts'/tag
                subprocess.run([sys.executable,str(ROOT/'round60/export_factory_checkpoint.py'),
                    '--checkpoint',str(checkpoint),'--baseline',str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),
                    '--output',str(artifact)],check=True,stdout=subprocess.DEVNULL)
                summary[tag]=screen(tag,artifact/'policy.onnx',out,pool);done.add(step)
                (out/'summary.json').write_text(json.dumps(summary,indent=2))
            if 519 in done:break
            time.sleep(10)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('RL_SCREEN_FINISHED',sorted(done),flush=True)

"""Holdout abrupt stop checks, including the first 1 s after a zero command."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112')]
from screen_rate import trial,SCENARIOS


def run(task):
    tag,path,seed,out=task
    physics={'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
        'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
    old=SCENARIOS[3];SCENARIOS[3]=('switch_'+str(seed),physics,140.,old[3])
    r=trial((tag,path,3,out));d=np.load(Path(out)/(tag+'_'+r['scenario']+'.npz'))
    actions=d['actions'];delta=np.abs(np.diff(actions[:,1:],axis=0));time=actions[1:,0]
    atstop=((time>=18)&(time<19))|((time>=113)&(time<114))
    r['stop_leg_step_max']=float((delta[atstop,:12]*np.array([.125,.25,.25]*4)).max())
    r['stop_wheel_step_max']=float((delta[atstop,12:]*5.).max())
    return r


if __name__=='__main__':
    out=ROOT/'results/round112_stop_holdout';out.mkdir(parents=True,exist_ok=True)
    policies=[('v110',str(ROOT/'artifacts/round109_eligible/policy.onnx')),
        ('stop10_3',str(ROOT/'artifacts/round112_stop_l10_w3/policy.onnx')),
        ('stop06_1',str(ROOT/'artifacts/round112_stop_l06_w1/policy.onnx'))]
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(run,[(tag,path,seed,str(out)) for tag,path in policies for seed in range(262001,262007)]):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('STOP_HOLDOUT',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],
                'leg',r['stop_leg_step_max'],'wheel',r['stop_wheel_step_max'],
                'distance',r['stop_displacement_1s_m'],'load',r['metrics']['torque_squared_sum_physics_mean'],flush=True)

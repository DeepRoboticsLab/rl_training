"""Independent closed-loop screen of frozen native-weight continuations."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from cpu_eval import trial
from screen_stops import run as transition_trial

POLICIES=[('v110',str(ROOT/'artifacts/round109_eligible/policy.onnx')),
    ('weights112',str(ROOT/'artifacts/round112_weights/policy.onnx')),
    ('weights112_g22',str(ROOT/'artifacts/round112_weights_g22/policy.onnx')),
    ('weights112_g24',str(ROOT/'artifacts/round112_weights_g24/policy.onnx'))]


def scenarios():
    cases=[('nominal',None)]
    rng=np.random.default_rng(263001)
    for seed in range(263001,263021):
        cases.append((f'fresh_{seed}',{'seed':seed,'payload_kg':float(rng.uniform(0,3)),
            'noise':True,'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
            'pushes':[[float(t),.12,float(rng.choice([-30.,0.,30.])),float(rng.choice([-30.,0.,30.])),
                float(rng.choice([-3.,0.,3.]))] for t in [12.,27.,43.]]}))
    # Former validation failures are now explicit regression cases, not holdout.
    rng=np.random.default_rng(87001)
    for seed in range(87001,87101):
        physics={'seed':seed,'payload_kg':float(rng.uniform(0,3)),
            'noise':True,'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
            'pushes':[[float(t),.12,float(rng.choice([-30.,0.,30.])),float(rng.choice([-30.,0.,30.])),
                float(rng.choice([-3.,0.,3.]))] for t in [12.,27.,43.]]}
        if seed in [87018,87021,87025,87083]:cases.append((f'regression_{seed}',physics))
    return cases


if __name__=='__main__':
    out=ROOT/'results/round112_weight_screen';out.mkdir(parents=True,exist_ok=True)
    cases=scenarios();(out/'conditions.json').write_text(json.dumps(cases,indent=2))
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(trial,[(tag,path,name,physics,60.,str(out),[0.,.05,0.])
                for tag,path in POLICIES for name,physics in cases]):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('WEIGHT_SCREEN',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],
                'mean',r['steady_mean'],'std',r['steady_std'],'load',r['metrics']['torque_squared_sum_physics_mean'],flush=True)
    transitions=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(transition_trial,[(tag,path,seed,str(out))
                for tag,path in POLICIES for seed in range(262001,262007)]):
            transitions.append(r);(out/'transitions.json').write_text(json.dumps(transitions,indent=2))
            print('WEIGHT_STRESS',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],
                'legmax',r['leg_step_max'],'wheelmax',r['wheel_step_max'],'load',r['metrics']['torque_squared_sum_physics_mean'],flush=True)

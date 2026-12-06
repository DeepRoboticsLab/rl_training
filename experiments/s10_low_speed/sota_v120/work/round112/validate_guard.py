"""Separate a recovery-boundary change from native pose-weight changes."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from validate_weights import scenarios
from cpu_eval import trial
from screen_stops import run as transition_trial

if __name__=='__main__':
    out=ROOT/'results/round112_guard_screen';out.mkdir(parents=True,exist_ok=True)
    path=str(ROOT/'artifacts/round112_base_g24/policy.onnx');rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(trial,[('base_g24',path,name,physics,60.,str(out),[0.,.05,0.]) for name,physics in scenarios()]):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
    transitions=[]
    policies=[('v110',str(ROOT/'artifacts/round109_eligible/policy.onnx')),('base_g24',path)]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(transition_trial,[(tag,p,seed,str(out)) for tag,p in policies for seed in range(264001,264013)]):
            transitions.append(r);(out/'transitions.json').write_text(json.dumps(transitions,indent=2))
            print('GUARD_FRESH_STRESS',r['tag'],r['scenario'],'fall',r['metrics']['fall_detected'],
                'legmax',r['leg_step_max'],'load',r['metrics']['torque_squared_sum_physics_mean'],flush=True)

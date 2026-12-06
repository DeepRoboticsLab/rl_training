from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from cpu_eval import trial
from screen_stops import run as transition_trial
from watch_rl_candidates import LOAD,COMBO

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);a=p.parse_args()
    path=str(ROOT/'artifacts'/a.tag/'policy.onnx');out=ROOT/'results'/a.tag;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(trial,[(a.tag,path,name,physics,60.,str(out),command) for name,physics,command in
            [('nominal_y',None,[0.,.05,0.]),('load_y',LOAD,[0.,.05,0.]),('combo_y',COMBO,[0.,.05,0.]),
             ('nominal_yaw',None,[0.,0.,.05]),('load_yaw',LOAD,[0.,0.,.05])]]):
            rows.append(row)
        for row in pool.map(transition_trial,[(a.tag,path,seed,str(out)) for seed in [262003]+list(range(264001,264013))]):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('LATERAL_STRESS',a.tag,row['scenario'],'fall',row['metrics']['fall_detected'],
                'fall_time',row['metrics']['first_fall_time_s'],'load',row['metrics']['torque_squared_sum_physics_mean'],flush=True)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))
    print('LATERAL_DONE',a.tag,'falls',[r['scenario'] for r in rows if r['metrics']['fall_detected']],flush=True)

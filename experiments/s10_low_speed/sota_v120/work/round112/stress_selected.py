from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from recovery_bridge import RecoveryBridge
import screen_rate
screen_rate.PhaseOnnxBridge=RecoveryBridge
from screen_stops import run

if __name__=='__main__':
    out=ROOT/'results/round113_selected/stress';out.mkdir(exist_ok=True,parents=True)
    path=str(ROOT/'artifacts/round113_period100/policy.onnx');rows=[]
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(run,[('candidate',path,seed,str(out)) for seed in [262003]+list(range(264001,264013))]):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
    print('SELECTED_STRESS',{'n':len(rows),'falls':[(r['scenario'],r['metrics']['first_fall_time_s']) for r in rows if r['metrics']['fall_detected']]},flush=True)

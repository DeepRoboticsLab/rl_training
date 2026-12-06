from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import argparse
from mujoco_validate import simulate
from probe_recovery_stride import ClockGaitNumpy
from probe_smooth_cycle import SETTINGS
ROOT=Path(__file__).resolve().parent

def trial(task):
    parameters,preserve=task;outcomes=[]
    scenarios=[None,{'seed':9098,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True},
        {'seed':9097,'payload_kg':3.,'noise':True,'pushes':[[float(t),.12,30.*(-1 if i%2 else 1) if i%3==0 else 0.,30.*(-1 if i%2 else 1) if i%3==1 else 0.,3.*(-1 if i%2 else 1) if i%3==2 else 0.] for i,t in enumerate(range(10,596,20))]}]
    for physics in scenarios:
        actor=ClockGaitNumpy(parameters,SETTINGS)
        actor.clock.preserve_heading_on_recovery=preserve
        result,trace=simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=600.,actor=actor,physics=physics)
        cost=1000.*result['fall_detected']+100.*(result['velocity_mean'][1]<.015)
        cost+=((result['velocity_mean'][1]-.05)/.035)**2+result['heading_error_rms_rad']**2*10.
        cost+=(trace[:,2].std()/.05)**2+(trace[:,1].std()/.05)**2+(trace[:,3].std()/.1)**2
        outcomes.append({'physics':physics,'metrics':result,'velocity_std':trace[:,1:4].std(0).tolist(),'cost':float(cost),'recovery_events':actor.clock.recovery_count})
    return {'parameters':parameters,'settings':SETTINGS,'preserve_heading_on_recovery':preserve,'outcomes':outcomes,'cost':float(.5*np.mean([r['cost'] for r in outcomes])+.5*max(r['cost'] for r in outcomes))}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preserve_heading_on_recovery',action='store_true')
    parser.add_argument('--output',default=str(ROOT/'runs/phase_v47_wheel_heading'));args=parser.parse_args()
    initial=json.loads((ROOT/'runs/phase_v46_smooth_snapshot/best.json').read_text())['parameters']
    candidates=[initial+[0.,gain] for gain in [.0,.25,.5,1.,2.,4.]]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        results=[]
        for row in pool.map(trial,[(p,args.preserve_heading_on_recovery) for p in candidates]):
            results.append(row);print('GAIN',row['parameters'][-1],'COST',row['cost'],[(x['metrics']['velocity_mean'],x['metrics']['fall_detected'],x['metrics']['heading_error_final_rad'],x['metrics']['torque_squared_sum_physics_mean']) for x in row['outcomes']],flush=True)
    results.sort(key=lambda r:r['cost']);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'all.json').write_text(json.dumps(results,indent=2));(out/'best.json').write_text(json.dumps(results[0],indent=2))

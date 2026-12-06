"""Independent CPU physics screen of a wider, lower-moment lateral stance."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import itertools
import json
import multiprocessing as mp
import sys
import argparse
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from mujoco_validate import simulate
from probe_recovery_stride import ClockGaitNumpy

SETTINGS={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3}
SCENARIOS=[None,{'seed':16099,'payload_kg':3.,'com_offset':[0.,.02,0.], 'noise':True}]


def rollout(p,physics):
    actor=ClockGaitNumpy(p,SETTINGS)
    actor.clock.preserve_heading_on_recovery=True
    result,trace=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
         [0.,.05,0.],duration=32.,actor=actor,physics=physics)
    steady=trace[trace[:,0]>=10.]
    return result,steady


@lru_cache(maxsize=4)
def reference(index):
    p=json.loads((ROOT/'artifacts/phase_v59_full/phase_parameters.json').read_text())['parameters']
    result,trace=rollout(p,SCENARIOS[index])
    return result,trace


def trial(p):
    rows=[]
    for i,physics in enumerate(SCENARIOS):
        r,t=rollout(p,physics);ref,rt=reference(i)
        mean=t[:,1:4].mean(0);std=t[:,1:4].std(0)
        rms=np.array(r['joint_torque_physics_rms_nm']);oldrms=np.array(ref['joint_torque_physics_rms_nm'])
        reverse=float((t[:,2]<0).mean())
        cost=3.*((mean[1]-.05)/.025)**2+(mean[0]/.012)**2+(mean[2]/.015)**2
        cost+=3.*(std[1]/.05)**2+(std[0]/.04)**2+.5*(std[2]/.09)**2+4.*reverse
        # Penalize individual increases as well as the total. Physical Nm floors
        # avoid enormous ratios against an almost unloaded reference joint.
        cost+=4.*np.square(np.maximum(rms/np.maximum(oldrms,.5)-1.,0.)).sum()
        cost+=.3*np.square(rms[[0,3,6,9]]).sum()
        cost+=1000.*r['fall_detected']+200.*(mean[1]<.02)
        rows.append({'metrics':r,'mean':mean.tolist(),'std':std.tolist(),'reverse':reverse,'cost':float(cost)})
    return {'parameters':p,'cost':float(.5*np.mean([r['cost'] for r in rows])+.5*max(r['cost'] for r in rows)), 'outcomes':rows}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fast',action='store_true');args=parser.parse_args()
    out=ROOT/'runs'/('round63_fast_cycle' if args.fast else 'round61_wide_stance');out.mkdir(parents=True,exist_ok=True)
    seed=json.loads((ROOT/'artifacts/phase_v59_full/phase_parameters.json').read_text())['parameters']
    candidates=[seed]
    if args.fast:
        for period,duty,spread,shift,lift in itertools.product([.55,.8,1.1],[.6,.72],[0.,.5,1.],[0.,.008],[.015,.025]):
            p=seed.copy();p[3]=period;p[4]=duty;p[15]=spread;p[16]=shift;p[5]=lift
            candidates.append(p)
    else:
        for width,height,duty,shift in itertools.product([.13,.17,.205],[.40,.425,.44],[.76,.84],[0.,.008]):
            p=seed.copy();p[1]=width;p[0]=height;p[4]=duty;p[16]=shift
            candidates.append(p)
    results=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for i,row in enumerate(pool.map(trial,candidates)):
            results.append(row)
            (out/'all.json').write_text(json.dumps(sorted(results,key=lambda r:r['cost']),indent=2))
            if i%8==0:print('SEARCH',i,len(candidates),'best',min(r['cost'] for r in results),flush=True)
    results.sort(key=lambda r:r['cost']);(out/'best.json').write_text(json.dumps(results[0],indent=2))
    print('BEST',json.dumps(results[0]),flush=True)

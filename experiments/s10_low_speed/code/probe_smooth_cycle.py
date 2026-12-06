"""Optimize instantaneous response and direction reversals, not just its mean."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from probe_recovery_stride import ClockGaitNumpy

ROOT=Path(__file__).resolve().parent
SETTINGS={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3}
PUSHES=[[float(t),.12,30.*(1 if i%2==0 else -1) if i%3==0 else 0.,
         30.*(1 if i%2==0 else -1) if i%3==1 else 0.,3.*(1 if i%2==0 else -1) if i%3==2 else 0.]
        for i,t in enumerate(range(10,116,20))]
SCENARIOS=[None,{'seed':9098,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True},
           {'seed':9097,'payload_kg':3.,'noise':True,'pushes':PUSHES}]


@lru_cache(maxsize=4)
def original(index):
    return simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),
        str(ROOT.parent/'model/original_policy.onnx'),[0.,.05,0.],duration=120.,physics=SCENARIOS[index])[0]


def trial(parameters):
    outcomes=[]
    for index,physics in enumerate(SCENARIOS):
        reference=original(index)
        actor=ClockGaitNumpy(parameters,SETTINGS)
        result,trace=simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=120.,actor=actor,physics=physics)
        v=np.array(result['velocity_mean']);std=trace[:,1:4].std(0)
        reverse=float(np.mean(trace[:,2]<0.))
        ratio=result['torque_squared_sum_physics_mean']/reference['torque_squared_sum_physics_mean']
        peak=max(result['joint_torque_physics_rms_nm'])/max(reference['joint_torque_physics_rms_nm'])
        cost=((v[1]-.05)/.05)**2+(v[0]/.03)**2+(v[2]/.03)**2
        cost+=2.*(std[1]/.035)**2+.5*(std[2]/.04)**2+8.*reverse
        cost+=1000.*result['fall_detected']+25.*(v[1]<.012)
        cost+=100.*max(0.,ratio-.98)**2+30.*max(0.,peak-.98)**2
        outcomes.append({'scenario':index,'metrics':result,'velocity_std':std.tolist(),
                         'reverse_fraction':reverse,'heat_ratio':ratio,'maximum_joint_ratio':peak,
                         'recovery_events':actor.clock.recovery_count,'cost':float(cost)})
    costs=[r['cost'] for r in outcomes]
    return {'parameters':parameters,'settings':SETTINGS,'cost':float(.5*np.mean(costs)+.5*np.max(costs)),'outcomes':outcomes}


if __name__=='__main__':
    initial=json.loads((ROOT/'runs/phase_v25_recovery_stride/best.json').read_text())['parameters']
    candidates=[initial]
    for period in [2.4,3.4,4.4]:
        for com in [-.006,.01,.025]:
            for shift in [.008,.014,.022]:
                for duty in [.72,.82]:
                    p=initial.copy();p[3]=period;p[2]=com;p[16]=shift;p[4]=duty
                    candidates.append(p)
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(trial,candidates))
    results.sort(key=lambda r:r['cost'])
    out=ROOT/'runs/phase_v29_smooth_cycle';out.mkdir(parents=True,exist_ok=True)
    (out/'best.json').write_text(json.dumps(results[0],indent=2));(out/'all.json').write_text(json.dumps(results,indent=2))
    for r in results[:5]:print(json.dumps(r),flush=True)

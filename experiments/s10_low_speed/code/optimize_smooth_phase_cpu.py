"""Paired-physics search explicitly penalizing instantaneous body oscillation."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from probe_recovery_stride import ClockGaitNumpy
from probe_smooth_cycle import SCENARIOS,SETTINGS

ROOT=Path(__file__).resolve().parent
KEYS=[0,1,2,3,4,5,6,8,9,10,12,14,15,16,17]
LOW=np.array([.43,.085,-.04,1.1,.70,.015,.08,.005,.2,0.,.2,.5,0.,0.,.3])
HIGH=np.array([.455,.12,.05,3.5,.88,.05,.30,.04,1.6,5.,.65,2.,1.,.04,.8])

@lru_cache(maxsize=4)
def original(index):
    return simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),
        str(ROOT.parent/'model/original_policy.onnx'),[0.,.05,0.],duration=50.,physics=SCENARIOS[index])[0]

def trial(p):
    outcomes=[]
    for index,physics in enumerate(SCENARIOS):
        actor=ClockGaitNumpy(p,SETTINGS)
        result,trace=simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=50.,actor=actor,physics=physics)
        ref=original(index);v=np.array(result['velocity_mean']);std=trace[:,1:4].std(0)
        reverse=float((trace[:,2]<0).mean())
        heat=result['torque_squared_sum_physics_mean']/ref['torque_squared_sum_physics_mean']
        maximum=max(result['joint_torque_physics_rms_nm'])/max(ref['joint_torque_physics_rms_nm'])
        cost=3.*((v[1]-.05)/.035)**2+(v[0]/.015)**2+(v[2]/.015)**2
        cost+=2.*(std[1]/.035)**2+.6*(std[0]/.035)**2+.6*(std[2]/.06)**2+6.*reverse
        cost+=100.*(v[1]<.012)+1000.*result['fall_detected']+100.*max(0.,heat-.98)**2+60.*max(0.,maximum-.98)**2
        outcomes.append({'scenario':index,'metrics':result,'velocity_std':std.tolist(),'reverse_fraction':reverse,
            'heat_ratio':heat,'maximum_joint_ratio':maximum,'cost':float(cost)})
    costs=[r['cost'] for r in outcomes]
    return {'parameters':p,'cost':float(.5*np.mean(costs)+.5*max(costs)),'outcomes':outcomes,'settings':SETTINGS}

if __name__=='__main__':
    out=ROOT/'runs/phase_v40_smooth_cem';out.mkdir(parents=True,exist_ok=True)
    seed=json.loads((ROOT/'runs/phase_v25_recovery_stride/best.json').read_text())['parameters']+[0.,.08,0.]
    seed[22]=0.
    mean=(np.array(seed)[KEYS]-LOW)/(HIGH-LOW);sigma=np.full(len(KEYS),.15)
    rng=np.random.default_rng(1445);best=None;history=[]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(14):
            normalized=np.clip(rng.normal(mean,sigma,(48,len(KEYS))),0.,1.)
            normalized[0]=mean
            if best is not None:normalized[1]=(np.array(best['parameters'])[KEYS]-LOW)/(HIGH-LOW)
            candidates=[]
            for vector in normalized:
                p=seed.copy()
                for k,value in zip(KEYS,LOW+vector*(HIGH-LOW)):p[k]=float(value)
                candidates.append(p)
            results=list(pool.map(trial,candidates));order=np.argsort([r['cost'] for r in results]);elite=normalized[order[:8]]
            mean=.25*mean+.75*elite.mean(0);sigma=np.maximum(.025,.25*sigma+.75*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:
                best=results[order[0]];(out/'best.json').write_text(json.dumps(best,indent=2))
            record={'generation':generation,'best_cost':best['cost'],'generation_best':results[order[0]],'mean':mean.tolist(),'sigma':sigma.tolist()}
            history.append(record);(out/'history.json').write_text(json.dumps(history,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            print(json.dumps({'generation':generation,'best_cost':best['cost'],'p':best['parameters'],'outcomes':[
                {'v':x['metrics']['velocity_mean'],'std':x['velocity_std'],'reverse':x['reverse_fraction'],'heat':x['heat_ratio'],'fall':x['metrics']['fall_detected']} for x in best['outcomes']]}),flush=True)

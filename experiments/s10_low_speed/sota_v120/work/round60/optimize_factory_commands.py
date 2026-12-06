"""Physics optimization of factory command columns, folded into MLP weights.

No phase generator/residual model. Starts from the factory's existing lateral
gait. Optimizes cross-axis drift, ripple and each joint's actual effort.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import multiprocessing as mp
import sys
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from mujoco_validate import simulate
SCENARIOS=[None,{'seed':36062,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True},
 {'seed':36063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]}]


@lru_cache(maxsize=1)
def original():
    options=ort.SessionOptions();options.intra_op_num_threads=1
    return ort.InferenceSession(str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])


class NativeFactory:
    def __init__(self,parameters):self.p=np.array(parameters)
    def __call__(self,obs,time):
        x=obs.copy()
        if .005<obs[7]<.15 and abs(obs[6])<.01 and abs(obs[8])<.01:
            x[6:9]=self.p[:3]*obs[7]/.05
        return original().run(None,{'obs':x[None]})[0][0]


@lru_cache(maxsize=1)
def refs():
    rows=json.loads((ROOT/'results/round60_100_cpu/metrics.json').read_text())
    return {r['scenario']:r for r in rows if r['tag']=='v59'}


def trial(p):
    outcomes=[]
    for index,physics in enumerate(SCENARIOS):
        r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=40.,actor=NativeFactory(p),physics=physics)
        steady=t[t[:,0]>=10.];v=steady[:,1:4].mean(0);std=steady[:,1:4].std(0)
        reference=refs()[['nominal','load3kg','push3kg'][index]]
        rms=np.array(r['joint_torque_physics_rms_nm']);oldrms=np.array(reference['metrics']['joint_torque_physics_rms_nm'])
        cost=4.*((v[1]-.05)/.025)**2+3.*(v[0]/.007)**2+4.*(v[2]/.008)**2
        cost+=2.*(std[1]/.05)**2+.5*(std[0]/.04)**2+.4*(std[2]/.08)**2
        cost+=5.*float((steady[:,2]<0).mean())
        cost+=2.*np.square(np.maximum(rms-oldrms,0.)).sum()
        cost+=1000.*r['fall_detected']+100.*(v[1]<.02)
        outcomes.append({'metrics':r,'mean':v.tolist(),'std':std.tolist(),
            'reverse_y_fraction':float((steady[:,2]<0).mean()),'cost':float(cost)})
    return {'parameters':list(p),'cost':float(.5*np.mean([r['cost'] for r in outcomes])+.5*max(r['cost'] for r in outcomes)), 'outcomes':outcomes}


if __name__=='__main__':
    out=ROOT/'runs/round74_factory_commands';out.mkdir(parents=True,exist_ok=True)
    low=np.array([-.04,.265,-.12]);high=np.array([.06,.335,.12]);seed=np.array([0.,.285,0.])
    mean=(seed-low)/(high-low);sigma=np.array([.16,.12,.2]);rng=np.random.default_rng(17401)
    best=None;history=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(9):
            vectors=np.clip(rng.normal(mean,sigma,(32,3)),0.,1.);vectors[0]=mean
            if best:vectors[1]=(np.array(best['parameters'])-low)/(high-low)
            results=list(pool.map(trial,[low+v*(high-low) for v in vectors]))
            order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:6]]
            mean=.25*mean+.75*elite.mean(0);sigma=np.maximum(.015,.25*sigma+.75*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best':best,'sigma':sigma.tolist()})
            (out/'history.json').write_text(json.dumps(history,indent=2))
            print('GENERATION',generation,'cost',best['cost'],'p',best['parameters'],
                'means',[r['mean'] for r in best['outcomes']],'std',[r['std'] for r in best['outcomes']],flush=True)

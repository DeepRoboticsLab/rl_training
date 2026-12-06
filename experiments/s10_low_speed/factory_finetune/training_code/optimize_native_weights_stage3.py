"""Final lateral refinement: require smaller drift in each training scenario.

Uses only network weights on measured IMU, gravity, encoders and command.
Independent unseen cases and official terrain remain held out.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import optimize_native_weights as search
from optimize_native_weights_stage2 import modify_arrays as stage2_arrays
ROOT=Path(__file__).resolve().parent.parent
search.SOURCE=ROOT/'artifacts/round89_1079/policy.onnx';search.DURATION=60.


def modify_arrays(weight,bias,output_bias,p):
    w,b,o=stage2_arrays(weight,bias,output_bias,p[:9])
    w[:,37:41]*=p[9]
    return w,b,o


def trial(p):
    search.modify_arrays=modify_arrays
    row=search.trial(p)
    for name,r in zip(['nominal','load3kg','push3kg'],row['outcomes']):
        old=search.references()[name]
        r['cost']+=15.*(r['mean'][0]/.004)**2
        r['cost']+=40.*max(0.,r['std'][1]/old['steady_std'][1]-1.)**2
        if r['std'][1]>old['steady_std'][1]*1.005:r['cost']+=80.
        if abs(r['mean'][0])>.004:r['cost']+=15.
    values=[r['cost'] for r in row['outcomes']]
    row['cost']=float(.5*np.mean(values)+.5*max(values));return row


if __name__=='__main__':
    parent=ROOT/'runs/round95_native_refine'
    while not (parent/'generation_13.json').exists():time.sleep(15.)
    out=ROOT/'runs/round97_native_drift';out.mkdir(parents=True,exist_ok=True)
    initial=np.array(json.loads((parent/'best.json').read_text())['parameters']+[1.])
    lower=np.array([-.016,.7,.7,.8,.97,.9,.85,.9,.95,.7])
    upper=np.array([.005,1.4,1.2,1.3,1.05,1.15,1.1,1.1,1.3,1.3])
    mean=np.clip((initial-lower)/(upper-lower),0.,1.);sigma=np.full(10,.13)
    rng=np.random.default_rng(19701);best=None;history=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(12):
            vectors=np.clip(rng.normal(mean,sigma,(40,10)),0.,1.);vectors[0]=mean
            if generation==0:
                vectors[1]=vectors[0];vectors[1,0]=(-.009-lower[0])/(upper[0]-lower[0])
            if best:vectors[1]=(np.array(best['parameters'])-lower)/(upper-lower)
            results=list(pool.map(trial,[lower+v*(upper-lower) for v in vectors]))
            order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:7]]
            mean=.35*mean+.65*elite.mean(0);sigma=np.maximum(.015,.35*sigma+.65*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best':best});(out/'history.json').write_text(json.dumps(history,indent=2))
            print('DRIFT_REFINE',generation,best['cost'],'p',best['parameters'],'mean',[r['mean'] for r in best['outcomes']],
                  'std',[r['std'] for r in best['outcomes']],'torque2',[r['torque2_ratio_v59'] for r in best['outcomes']],flush=True)
